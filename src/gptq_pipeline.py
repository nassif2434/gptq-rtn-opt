"""gptq_pipeline.py - load OPT, evaluate perplexity, quantize whole models (RTN, GPTQ), log runs.

Perplexity (as the authors' opt.py `opt_eval`): the held-out token stream is cut into
non-overlapping 2,048-token windows (no extra BOS per window). For each window the loss is the
mean cross-entropy of tokens 2..2048 given the previous tokens, computed from FP16 logits;
ppl = exp(sum_w 2048 * loss_w / (n_windows * 2048)). `ppl_fp32loss` repeats the same with the
loss computed from float32 logits (more precise; reported for transparency).

Model: OPT in FP16 with eager attention (the attention code path of the 2022 reference stack).
Quantized layers: the six nn.Linear layers of every decoder block (q, k, v, out projections, fc1,
fc2), as the authors' find_layers. Embeddings, positional embeddings, LayerNorms, biases and the
(tied) output layer stay in FP16.

GPTQ over the model (as the authors' opt_sequential, NOT the later --true-sequential option):
capture the calibration inputs of block 0; for each block, one forward pass collects H for all six
layers, each layer is quantized with GPTQ, then the calibration inputs are passed through the
QUANTIZED block to become the next block's inputs. The whole model stays on the GPU (it fits);
the reference moves blocks to the CPU to save memory, which does not change any number.
"""
import gc
import hashlib
import json
import math
import os
import time

import torch
import torch.nn as nn

import gptq_core as core

SEQLEN = 2048

# Paper targets (Frantar et al., 2023): Table 3 (WikiText-2) and Table 11 (C4), perplexity.
PAPER = {
    ("OPT-125M", "wikitext2"): {"fp16": 27.65, "rtn4": 37.28, "gptq4": 31.12, "rtn3": 1.3e3, "gptq3": 53.85},
    ("OPT-1.3B", "wikitext2"): {"fp16": 14.63, "rtn4": 48.17, "gptq4": 15.47, "rtn3": 1.3e4, "gptq3": 20.97},
    ("OPT-125M", "c4"): {"fp16": 26.56, "rtn4": 33.91, "gptq4": 29.22, "rtn3": 834, "gptq3": 42.41},
    ("OPT-1.3B", "c4"): {"fp16": 16.07, "rtn4": 24.51, "gptq4": 16.97, "rtn3": 5.2e3, "gptq3": 21.63},
}
# Hypothesis check: compare the same Table 11 values with the authors' later C4 protocol (--new-eval)
PAPER[("OPT-125M", "c4new")] = PAPER[("OPT-125M", "c4")]
PAPER[("OPT-1.3B", "c4new")] = PAPER[("OPT-1.3B", "c4")]


def dataset_key(eval_set):
    """Pinned-revision key of an evaluation set (c4new reads the same C4 files as c4)."""
    return {"c4new": "c4"}.get(eval_set, eval_set)


# ---------------------------------------------------------------- utilities
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def code_fingerprint(code_dir):
    h = hashlib.sha256()
    for f in ("gptq_core.py", "gptq_data.py", "gptq_pipeline.py"):
        p = os.path.join(code_dir, f)
        if os.path.exists(p):
            h.update(open(p, "rb").read())
    return h.hexdigest()[:12]


def load_model(model_id, revision, device, dtype=torch.float16, attn="eager"):
    from transformers import OPTForCausalLM
    try:
        model = OPTForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype,
                                               attn_implementation=attn)
    except TypeError:                                  # older transformers
        model = OPTForCausalLM.from_pretrained(model_id, revision=revision, torch_dtype=dtype,
                                               attn_implementation=attn)
    model.config.use_cache = False
    return model.to(device).eval()


def linear_layers(block):
    """The six nn.Linear layers of an OPT decoder block, by relative name."""
    return {n: m for n, m in block.named_modules() if isinstance(m, nn.Linear)}


def quantized_names(model):
    return [f"model.decoder.layers.{i}.{n}" for i, blk in enumerate(model.model.decoder.layers)
            for n in linear_layers(blk)]


def _block_output(out):
    return out[0] if isinstance(out, (tuple, list)) else out


# ---------------------------------------------------------------- perplexity
@torch.no_grad()
def perplexity(model, ids, device, seqlen=SEQLEN, max_windows=None):
    """Returns (ppl_paper_protocol, ppl_fp32loss, n_windows)."""
    n = ids.shape[1] // seqlen
    if max_windows:
        n = min(n, max_windows)
    nlls16, nll32 = [], 0.0
    for i in range(n):
        x = ids[:, i * seqlen:(i + 1) * seqlen].to(device)
        hidden = model.model.decoder(input_ids=x).last_hidden_state   # incl. final LayerNorm
        logits = model.lm_head(hidden)
        shift = logits[:, :-1, :].contiguous().view(-1, logits.shape[-1])
        labels = x[:, 1:].reshape(-1)
        nlls16.append(nn.functional.cross_entropy(shift, labels).float() * seqlen)
        nll32 += nn.functional.cross_entropy(shift.float(), labels).item()
        del logits, shift, hidden
    ppl16 = torch.exp(torch.stack(nlls16).sum() / (n * seqlen)).item()
    return ppl16, math.exp(nll32 / n), n


# ---------------------------------------------------------------- held-out layer inputs
@torch.no_grad()
def capture_layer_inputs(model, ids, device, targets, n_windows=4, seqlen=SEQLEN):
    """Inputs X (d_col x tokens, FP16, CPU) of selected layers in the CURRENT (FP16) model on the
    first n_windows held-out windows. targets: list of full module names."""
    modules = dict(model.named_modules())
    store = {t: [] for t in targets}
    hooks = [modules[t].register_forward_hook(
        lambda m, inp, out, t=t: store[t].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).cpu()))
        for t in targets]
    for i in range(n_windows):
        model.model.decoder(input_ids=ids[:, i * seqlen:(i + 1) * seqlen].to(device))
    for h in hooks:
        h.remove()
    return {t: torch.cat(v, dim=0).t().contiguous() for t, v in store.items()}


def default_error_layers(model):
    L = len(model.model.decoder.layers)
    return [f"model.decoder.layers.{b}.{n}" for b in sorted({0, L // 2, L - 1})
            for n in ("self_attn.q_proj", "self_attn.out_proj", "fc1", "fc2")]


@torch.no_grad()
def layer_errors(model, originals, inputs, device):
    modules = dict(model.named_modules())
    rows = []
    for name, W in originals.items():
        Wq = modules[name].weight.data
        e = core.reconstruction_errors(W.to(device), Wq, inputs[name].to(device))
        rows.append(dict(layer=name, **e))
    return rows


# ---------------------------------------------------------------- RTN over the model
@torch.no_grad()
def rtn_quantize_model(model, bits, groupsize=-1):
    device = next(model.parameters()).device
    _sync(device)
    t0 = time.time()
    for blk in model.model.decoder.layers:
        for m in linear_layers(blk).values():
            m.weight.data = core.rtn_quantize_weight(m.weight.data, bits, groupsize).to(m.weight.dtype)
    _sync(device)
    return {"collect_s": 0.0, "solve_s": time.time() - t0, "propagate_s": 0.0}, {}


# ---------------------------------------------------------------- GPTQ over the model
def _layer_seed(order_seed, block_index, name):
    return int(order_seed) * 1_000_003 + block_index * 101 + sum(map(ord, name))


@torch.no_grad()
def gptq_quantize_model(model, calib, bits, groupsize=-1, order="fixed", order_seed=0,
                        blocksize=128, percdamp=0.01, static_groups=False, log=print):
    """calib: LongTensor (n, seqlen). Returns (timings, per-layer GPTQ loss estimates).
    Timing boundaries (all with GPU synchronisation; loading/sampling the calibration data is
    timed separately by run_experiment as calib_load_s and is not part of these):
      collect_s   - forward passes that capture block inputs and accumulate the Hessians
      solve_s     - the GPTQ solves (gptq_quantize_weight) of all linear layers
      propagate_s - forward passes through each QUANTIZED block to produce the next inputs
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    layers = model.model.decoder.layers
    n = calib.shape[0]
    t = {"collect_s": 0.0, "solve_s": 0.0, "propagate_s": 0.0}
    inps = torch.zeros((n, calib.shape[1], model.config.hidden_size), dtype=dtype, device=device)
    cache = {"i": 0, "kwargs": None}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, hidden_states, *args, **kwargs):
            inps[cache["i"]] = hidden_states[0]
            cache["i"] += 1
            cache["kwargs"] = kwargs
            raise ValueError

    _sync(device)
    t0 = time.time()
    layers[0] = Catcher(layers[0])
    for j in range(n):
        try:
            model(calib[j:j + 1].to(device))
        except ValueError:
            pass
    layers[0] = layers[0].module
    kwargs = cache["kwargs"]
    _sync(device)
    t["collect_s"] += time.time() - t0

    outs = torch.zeros_like(inps)
    losses = {}
    for bi, layer in enumerate(layers):
        subset = linear_layers(layer)
        accs = {nm: core.HessianAccumulator(m.weight.shape[1], device) for nm, m in subset.items()}
        hooks = [m.register_forward_hook(lambda mod, inp, out, nm=nm: accs[nm].add_batch(inp[0].data))
                 for nm, m in subset.items()]
        _sync(device)
        t0 = time.time()
        for j in range(n):
            outs[j] = _block_output(layer(inps[j:j + 1], **kwargs))[0]
        _sync(device)
        t["collect_s"] += time.time() - t0
        for h in hooks:
            h.remove()
        for nm, m in subset.items():
            _sync(device)
            t0 = time.time()
            Q, st = core.gptq_quantize_weight(m.weight.data, accs[nm].H, bits, groupsize=groupsize,
                                              blocksize=blocksize, percdamp=percdamp, order=order,
                                              seed=_layer_seed(order_seed, bi, nm),
                                              static_groups=static_groups)
            m.weight.data = Q.to(m.weight.dtype)
            _sync(device)
            t["solve_s"] += time.time() - t0
            losses[f"{bi}.{nm}"] = st["gptq_loss_estimate"]
            del accs[nm], Q
        _sync(device)
        t0 = time.time()
        for j in range(n):
            outs[j] = _block_output(layer(inps[j:j + 1], **kwargs))[0]
        _sync(device)
        t["propagate_s"] += time.time() - t0
        inps, outs = outs, inps
        if log:
            log(f"  block {bi + 1}/{len(layers)} done")
    del inps, outs
    return t, losses


# ---------------------------------------------------------------- run bookkeeping (Drive)
def run_id(cfg):
    rid = _base_run_id(cfg)
    return rid + (f"|{cfg['tag']}" if cfg.get("tag") else "")


def _base_run_id(cfg):
    if cfg["method"] == "fp16":
        return f"{cfg['model']}|fp16"
    rid = f"{cfg['model']}|{cfg['method']}|w{cfg['bits']}|g{cfg.get('groupsize', -1)}"
    if cfg["method"] == "gptq":
        rid += (f"|cal={cfg['calib_source']}:{cfg['calib_n']}:s{cfg['calib_seed']}"
                f"|ord={cfg.get('order', 'fixed')}" +
                (f":s{cfg.get('order_seed', 0)}" if cfg.get("order", "fixed") == "random" else ""))
    return rid


class RunLog:
    """runs.csv (one row per run x evaluation set), layer_errors.csv, status.json, configs/."""

    def __init__(self, results_dir):
        self.dir = results_dir
        os.makedirs(os.path.join(results_dir, "configs"), exist_ok=True)
        self.runs_csv = os.path.join(results_dir, "runs.csv")
        self.err_csv = os.path.join(results_dir, "layer_errors.csv")
        self.status_file = os.path.join(results_dir, "status.json")

    def status(self):
        if os.path.exists(self.status_file):
            with open(self.status_file) as f:
                return json.load(f)
        return {}

    def set_status(self, rid, state, **info):
        st = self.status()
        st[rid] = dict(state=state, time=time.strftime("%Y-%m-%d %H:%M:%S"), **info)
        tmp = self.status_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
        os.replace(tmp, self.status_file)

    def is_done(self, rid):
        return self.status().get(rid, {}).get("state") == "done"

    @staticmethod
    def _append(path, rows):
        """Append rows; if they bring new columns, rewrite the file with the union of columns
        (old rows get blanks), so columns can never shift."""
        import pandas as pd
        if not rows:
            return
        df = pd.DataFrame(rows)
        if not os.path.exists(path):
            df.to_csv(path, index=False)
            return
        header = list(pd.read_csv(path, nrows=0).columns)
        new_cols = [c for c in df.columns if c not in header]
        if new_cols:
            old = pd.read_csv(path)
            merged = pd.concat([old, df], ignore_index=True)[header + new_cols]
            tmp = path + ".tmp"
            merged.to_csv(tmp, index=False)
            os.replace(tmp, path)
        else:
            df.reindex(columns=header).to_csv(path, mode="a", header=False, index=False)

    def add_rows(self, rows):
        self._append(self.runs_csv, rows)

    def add_errors(self, rows):
        self._append(self.err_csv, rows)

    def save_config(self, rid, cfg):
        name = hashlib.sha1(rid.encode()).hexdigest()[:10] + ".json"
        with open(os.path.join(self.dir, "configs", name), "w") as f:
            json.dump(cfg, f, indent=1, default=str)
        return name


# ---------------------------------------------------------------- one experiment run
def run_experiment(cfg, ctx, force=False):
    """cfg keys: stage, model, method ('fp16'|'rtn'|'gptq'), bits, groupsize, eval_sets, and for GPTQ
    calib_source, calib_n, calib_seed, order, order_seed; optional layer_errors (bool),
    max_eval_windows (testing only).
    ctx keys: DIRS, PINS, MODELS, DEV, TOK, ENV, gd (data module), log (RunLog)."""
    import pandas as pd
    log, dev = ctx["log"], ctx["DEV"]
    model = originals = err_inputs = None
    cfg = dict(cfg)
    cfg.setdefault("groupsize", -1)
    cfg.setdefault("bits", 16)
    rid = run_id(cfg)
    if log.is_done(rid) and not force:
        print(f"skip (already done): {rid}")
        return None
    log.set_status(rid, "running")
    print(f"=== {rid}")
    try:
        name = cfg["model"]
        model = load_model(ctx["MODELS"][name], ctx["PINS"]["models"][name], dev)
        cfg.update(model_id=ctx["MODELS"][name], model_revision=ctx["PINS"]["models"][name],
                   attn="eager", dtype="float16", seqlen=SEQLEN, blocksize=128, percdamp=0.01,
                   code=code_fingerprint(ctx["DIRS"]["code"]), env=ctx["ENV"])

        originals, err_inputs = {}, {}
        if cfg.get("layer_errors") and cfg["method"] != "fp16":
            targets = default_error_layers(model)
            wiki = ctx["gd"].get_eval_ids("wikitext2", ctx["TOK"], ctx["DIRS"]["cache"],
                                          ctx["PINS"]["datasets"]["wikitext2"])
            err_inputs = capture_layer_inputs(model, wiki, dev, targets)
            mods = dict(model.named_modules())
            originals = {tn: mods[tn].weight.data.detach().clone() for tn in targets}

        calib, calib_load_s = None, 0.0
        if cfg["method"] == "gptq":        # data loading/sampling is NOT part of the preparation time
            t0 = time.time()
            calib = ctx["gd"].get_calibration(cfg["calib_source"], cfg["calib_n"], cfg["calib_seed"],
                                              ctx["TOK"], ctx["DIRS"]["cache"],
                                              ctx["PINS"]["datasets"][cfg["calib_source"]])
            calib_load_s = time.time() - t0

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        _sync(dev)
        t_all = time.time()
        if cfg["method"] == "fp16":
            timings, losses = {"collect_s": 0.0, "solve_s": 0.0, "propagate_s": 0.0}, {}
        elif cfg["method"] == "rtn":
            timings, losses = rtn_quantize_model(model, cfg["bits"], cfg["groupsize"])
        elif cfg["method"] == "gptq":
            timings, losses = gptq_quantize_model(model, calib, cfg["bits"], cfg["groupsize"],
                                                  cfg.get("order", "fixed"), cfg.get("order_seed", 0),
                                                  log=None)
        else:
            raise ValueError(cfg["method"])
        _sync(dev)
        prep_total = time.time() - t_all
        peak_prep = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else float("nan")

        qn = quantized_names(model) if cfg["method"] != "fp16" else []
        store = (core.storage_estimate(model, qn, cfg["bits"], cfg["groupsize"]) if qn else
                 core.storage_estimate(model, [], 16))
        rows = []
        for es in cfg["eval_sets"]:
            ids = ctx["gd"].get_eval_ids(es, ctx["TOK"], ctx["DIRS"]["cache"],
                                         ctx["PINS"]["datasets"][dataset_key(es)])
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            ppl, ppl32, nw = perplexity(model, ids, dev, max_windows=cfg.get("max_eval_windows"))
            _sync(dev)
            rows.append(dict(
                run_id=rid, stage=cfg.get("stage", ""), model=name, method=cfg["method"],
                bits=cfg["bits"], groupsize=cfg["groupsize"],
                calib_source=cfg.get("calib_source", ""), calib_n=cfg.get("calib_n", ""),
                calib_seed=cfg.get("calib_seed", ""), order=cfg.get("order", ""),
                order_seed=cfg.get("order_seed", ""), eval_set=es, eval_windows=nw,
                ppl=ppl, ppl_fp32loss=ppl32,
                calib_collect_s=round(timings["collect_s"], 2), quant_solve_s=round(timings["solve_s"], 2),
                propagate_s=round(timings["propagate_s"], 2), prep_total_s=round(prep_total, 2),
                calib_load_s=round(calib_load_s, 2),
                eval_s=round(time.time() - t0, 1), peak_mem_prep_GB=round(peak_prep, 3),
                peak_mem_eval_GB=round(torch.cuda.max_memory_allocated() / 1e9, 3) if dev.type == "cuda" else float("nan"),
                bits_per_quantized_weight=round(store["bits_per_quantized_weight"], 4)
                if qn else 16.0,
                bits_per_param_whole_model=round(store["bits_per_param_whole_model"], 4),
                est_size_MB=round(store["estimated_size_MB"], 1),
                gptq_loss_estimate_sum=sum(losses.values()) if losses else "",
                model_revision=cfg["model_revision"][:12], code=cfg["code"],
                gpu=ctx["ENV"].get("gpu", "cpu"), torch=ctx["ENV"]["torch"],
                transformers=ctx["ENV"]["transformers"],
                time=time.strftime("%Y-%m-%d %H:%M:%S")))
            print(f"    {es:<9} ppl {ppl:10.3f}  (fp32 loss {ppl32:10.3f}, {nw} windows)")
        err_rows = []
        if originals:
            err_rows = [dict(run_id=rid, model=name, method=cfg["method"], bits=cfg["bits"],
                             calib_source=cfg.get("calib_source", ""), order=cfg.get("order", ""),
                             **r) for r in layer_errors(model, originals, err_inputs, dev)]
        log.add_rows(rows)
        log.add_errors(err_rows)
        cfg_file = log.save_config(rid, cfg)
        log.set_status(rid, "done", config=cfg_file)
        print(f"    prep {prep_total:.1f}s (collect {timings['collect_s']:.1f}, solve {timings['solve_s']:.1f}, "
              f"propagate {timings['propagate_s']:.1f}) | peak prep {peak_prep:.2f} GB")
        return pd.DataFrame(rows)
    except Exception as e:
        log.set_status(rid, "failed", error=f"{type(e).__name__}: {e}")
        raise
    finally:
        model = originals = err_inputs = None
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- comparison with the paper
def validation_table(runs, model, eval_set, tol=0.05):
    import pandas as pd
    target = PAPER.get((model, eval_set))
    if target is None:
        return pd.DataFrame()
    df = runs[(runs.model == model) & (runs.eval_set == eval_set)]
    out = []
    for key, paper in target.items():
        method, bits = ("fp16", 16) if key == "fp16" else (key[:-1], int(key[-1]))
        sel = df[(df.method == method) & (df.bits == bits)]
        if method == "gptq":                # the paper's setting: 128 C4 segments, seed 0, fixed order
            num = lambda s: pd.to_numeric(s, errors="coerce")
            sel = sel[(sel.calib_source == "c4") & (num(sel.calib_n) == 128) &
                      (num(sel.calib_seed) == 0) & (sel.order == "fixed")]
        if sel.empty:
            out.append(dict(setting=key, paper=paper, ours=None, rel_diff=None, verdict="not run"))
            continue
        ours = float(sel.iloc[-1].ppl)
        rel = ours / paper - 1
        if paper >= 500:     # the paper rounds collapsed results (e.g. 1.3e3): compare magnitude
            verdict = "same order of magnitude" if 0.5 <= ours / paper <= 2 else "DIFFERENT magnitude"
        else:
            verdict = "within 5%" if abs(rel) <= tol else "OUTSIDE 5%"
        out.append(dict(setting=key, paper=paper, ours=round(ours, 2), rel_diff=f"{100 * rel:+.1f}%",
                        verdict=verdict))
    return pd.DataFrame(out)
