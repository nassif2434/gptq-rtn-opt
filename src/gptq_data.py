"""gptq_data.py - calibration segments and held-out evaluation tokens for four text domains.

Protocol (each choice is recorded in a manifest next to the cached tensors):

WikiText-2 (Salesforce/wikitext, wikitext-2-raw-v1) - as the authors' datautils.get_wikitext2
  calibration: train split joined with "\n\n", tokenized once; random 2,048-token windows.
  evaluation : test split joined with "\n\n", tokenized once; all non-overlapping 2,048-token windows.
C4 (allenai/c4, the same two shards as the authors' code) - as datautils.get_c4 (the ORIGINAL eval,
  not the repository's later --new-eval)
  calibration: pick a random train document with at least 2,048 tokens, then a random window in it.
  evaluation : the same procedure on the validation shard with seed 0, 256 windows.
C4-new (evaluation only) - the authors' later --new-eval protocol (datautils.get_c4_new): the first
  1,100 validation documents joined with spaces, first 256 x 2,048 tokens. Used only to check which C4
  protocol the paper's Table 11 reports; all experiments use the original C4 protocol above.
Python code (codeparrot/codeparrot-clean-valid, column "content") - our addition
  calibration: first half of the rows; evaluation: second half of the rows.
PubMed abstracts (parameterlab/scaling_mia_the_pile_00_PubMed_Abstracts, a mirror of the Pile subset)
  - our addition. calibration: validation file; evaluation: test file.
  For code and PubMed (short documents): documents are shuffled with the seed, joined with "\n\n"
  and tokenized as one stream; calibration takes random 2,048-token windows from that stream;
  evaluation takes the first 128 non-overlapping windows of the held-out stream (shuffled with seed 0),
  after removing every evaluation document whose text also appears in the calibration part
  (PubMed's validation and test files share 38 abstracts; code shares none).

Calibration sets are NESTED: for a given domain and seed we build a pool of 512 segments and a run
with n segments uses the first n. Because sampling is sequential, the first 128 are exactly what a
128-segment draw gives, so sizes 8, 32, 128 and 512 differ only in how much data GPTQ sees.
"""
import hashlib
import json
import os
import random
import time

import torch

SEQLEN = 2048
CALIB_POOL = 512             # largest calibration set; smaller sets are its first n segments
C4_EVAL_WINDOWS = 256        # paper
OTHER_EVAL_WINDOWS = 128     # code and PubMed
STREAM_CHARS = 8_000_000     # characters joined for a code/PubMed calibration stream (~2M tokens)

SOURCES = {
    "wikitext2": {"repo": "Salesforce/wikitext", "config": "wikitext-2-raw-v1",
                  "calib": {"split": "train"}, "eval": {"split": "test"}, "column": "text"},
    "c4": {"repo": "allenai/c4",
           "calib": {"split": "train", "file": "en/c4-train.00000-of-01024.json.gz"},
           "eval": {"split": "validation", "file": "en/c4-validation.00000-of-00008.json.gz"},
           "column": "text"},
    # evaluation only: the authors' later "--new-eval" C4 protocol (datautils.get_c4_new), used to
    # check which protocol the paper's Table 11 reports
    "c4new": {"repo": "allenai/c4",
              "eval": {"split": "validation", "file": "en/c4-validation.00000-of-00008.json.gz"},
              "column": "text"},
    "code": {"repo": "codeparrot/codeparrot-clean-valid",
             "calib": {"split": "train", "half": 0}, "eval": {"split": "train", "half": 1},
             "column": "content"},
    "pubmed": {"repo": "parameterlab/scaling_mia_the_pile_00_PubMed_Abstracts",
               "calib": {"split": "validation", "file": "data/validation-00000-of-00001.parquet"},
               "eval": {"split": "test", "file": "data/test-00000-of-00001.parquet"},
               "column": "text"},
}


# ---------------------------------------------------------------- loading documents
def load_documents(source, part, revision=None):
    """Return (docs, info) for `part` in {"calib", "eval"}; docs[i] is the text of document i."""
    from datasets import load_dataset
    spec = SOURCES[source]
    p = spec[part]
    if "config" in spec:
        ds = load_dataset(spec["repo"], spec["config"], split=p["split"], revision=revision)
    elif "file" in p:
        # one file per part on purpose; skip the check that ALL splits listed in the repo's metadata
        # were loaded (PubMed's metadata lists train/validation/test -> ExpectedMoreSplitsError)
        ds = load_dataset(spec["repo"], data_files={p["split"]: p["file"]}, split=p["split"],
                          revision=revision, verification_mode="no_checks")
    else:
        ds = load_dataset(spec["repo"], split=p["split"], revision=revision)
    column = spec["column"]
    if column not in ds.column_names:                       # be explicit if the schema changed
        raise KeyError(f"{source}: column {column!r} not found; columns are {ds.column_names}")
    if "half" in p:
        half = len(ds) // 2
        rows = range(0, half) if p["half"] == 0 else range(half, len(ds))
        ds = ds.select(rows)
    label = p["split"] + (f" ({p['file'].split('/')[-1]})" if "file" in p else "")
    if "half" in p:
        label += " rows, " + ("first half" if p["half"] == 0 else "second half")
    info = {"repo": spec["repo"], "revision": revision, "split": p["split"], "part": label,
            "file": p.get("file"), "half": p.get("half"), "column": column, "n_docs": len(ds)}
    return Docs(ds, column), info


class Docs:
    """Random access to one text column without copying the whole dataset into Python memory."""

    def __init__(self, ds, column):
        self.ds, self.column = ds, column

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[int(i)][self.column]

    def all(self):
        return list(self.ds[self.column])


# ---------------------------------------------------------------- helpers
def _ids(tok, text):
    return tok(text, return_tensors="pt").input_ids


def _joined_stream(texts, tok, rng, max_chars=STREAM_CHARS):
    """Shuffle documents with rng, join with blank lines up to max_chars, tokenize once."""
    order = list(range(len(texts)))
    if rng is not None:
        rng.shuffle(order)
    pieces, total, used = [], 0, 0
    for i in order:
        t = texts[i]
        if not t or not t.strip():
            continue
        pieces.append(t)
        total += len(t) + 2
        used += 1
        if total >= max_chars:
            break
    return _ids(tok, "\n\n".join(pieces)), used


def _md5(text):
    return hashlib.md5(text.encode("utf-8", "ignore")).hexdigest()


def _sha(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


def _save(obj, manifest, path):
    torch.save(obj, path)
    with open(path.replace(".pt", ".json"), "w") as f:
        json.dump(manifest, f, indent=2)


# ---------------------------------------------------------------- calibration
def build_calibration_pool(source, tok, seed=0, revision=None, n=CALIB_POOL, seqlen=SEQLEN):
    """n calibration segments of seqlen tokens, shape (n, seqlen), sampled sequentially."""
    texts, info = load_documents(source, "calib", revision)
    rng = random.Random(seed)            # same generator as the authors' random.seed(seed)
    segs = []
    docs_used = None
    if source == "wikitext2":            # datautils.get_wikitext2
        enc = _ids(tok, "\n\n".join(texts.all()))
        for _ in range(n):
            i = rng.randint(0, enc.shape[1] - seqlen - 1)
            segs.append(enc[:, i:i + seqlen])
        stream_tokens = enc.shape[1]
    elif source == "c4":                 # datautils.get_c4
        tried = 0
        for _ in range(n):
            while True:
                enc = _ids(tok, texts[rng.randint(0, len(texts) - 1)])
                tried += 1
                if enc.shape[1] >= seqlen:
                    break
            # a document of exactly seqlen tokens would make the authors' randint fail; take it whole
            i = rng.randint(0, enc.shape[1] - seqlen - 1) if enc.shape[1] > seqlen else 0
            segs.append(enc[:, i:i + seqlen])
        stream_tokens, docs_used = None, tried
    else:                                # code / PubMed: shuffled joined stream
        enc, docs_used = _joined_stream(texts, tok, rng)
        if enc.shape[1] < 2 * seqlen:
            raise RuntimeError(f"{source}: calibration stream too short ({enc.shape[1]} tokens)")
        for _ in range(n):
            i = rng.randint(0, enc.shape[1] - seqlen - 1)
            segs.append(enc[:, i:i + seqlen])
        stream_tokens = enc.shape[1]
    pool = torch.cat(segs, dim=0)
    manifest = dict(info, kind="calibration", seed=seed, n_segments=n, seqlen=seqlen,
                    stream_tokens=stream_tokens, docs_tokenized_or_used=docs_used,
                    tokenizer=getattr(tok, "name_or_path", str(type(tok))),
                    sha256_16=_sha(pool), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    return pool, manifest


def get_calibration(source, n, seed, tok, cache_dir, revision=None, seqlen=SEQLEN):
    """First n segments of the cached pool for (source, seed). Builds the pool on first use."""
    if n > CALIB_POOL:
        raise ValueError(f"n={n} exceeds the pool size {CALIB_POOL}")
    path = os.path.join(cache_dir, f"calib_{source}_seed{seed}_L{seqlen}_pool{CALIB_POOL}.pt")
    if not os.path.exists(path):
        pool, manifest = build_calibration_pool(source, tok, seed, revision, CALIB_POOL, seqlen)
        _save(pool, manifest, path)
    pool = torch.load(path)
    return pool[:n]


# ---------------------------------------------------------------- evaluation
def build_eval_ids(source, tok, revision=None, seqlen=SEQLEN):
    """Held-out token stream, shape (1, N). Perplexity uses its non-overlapping seqlen windows."""
    texts, info = load_documents(source, "eval", revision)
    docs_used = None
    if source == "wikitext2":            # datautils.get_wikitext2 (test)
        ids = _ids(tok, "\n\n".join(texts.all()))
    elif source == "c4new":              # datautils.get_c4_new: first 1,100 documents joined with spaces
        docs_used = min(1100, len(texts))  # valdata[:1100] in the authors' code
        ids = _ids(tok, " ".join(texts[i] for i in range(docs_used)))[:, :C4_EVAL_WINDOWS * seqlen]
    elif source == "c4":                 # datautils.get_c4 (validation, seed 0, 256 windows)
        rng, chunks, tried = random.Random(0), [], 0
        for _ in range(C4_EVAL_WINDOWS):
            while True:
                t = _ids(tok, texts[rng.randint(0, len(texts) - 1)])
                tried += 1
                if t.shape[1] >= seqlen:
                    break
            i = rng.randint(0, t.shape[1] - seqlen - 1) if t.shape[1] > seqlen else 0
            chunks.append(t[:, i:i + seqlen])
        ids = torch.hstack(chunks)
        docs_used = tried
    else:                                # code / PubMed: held-out stream, first 128 windows
        # drop any evaluation document that also appears (identical text) in the calibration part
        calib_texts, _ = load_documents(source, "calib", revision)
        calib_hashes = {_md5(t) for t in calib_texts.all() if t and t.strip()}
        all_eval = texts.all()
        kept = [t for t in all_eval if not (t and t.strip() and _md5(t) in calib_hashes)]
        removed = len(all_eval) - len(kept)
        enc, docs_used = _joined_stream(kept, tok, random.Random(0))
        need = OTHER_EVAL_WINDOWS * seqlen
        if enc.shape[1] < need:
            raise RuntimeError(f"{source}: held-out stream has {enc.shape[1]} tokens, need {need}")
        ids = enc[:, :need]
        info = dict(info, removed_overlap_docs=removed)
    manifest = dict(info, kind="evaluation", seqlen=seqlen, n_tokens=int(ids.shape[1]),
                    n_windows=int(ids.shape[1] // seqlen), docs_tokenized_or_used=docs_used,
                    tokenizer=getattr(tok, "name_or_path", str(type(tok))),
                    sha256_16=_sha(ids), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    return ids, manifest


def _eval_name(source, seqlen):
    # code/PubMed evaluation streams exclude documents shared with the calibration part ("dedup")
    return f"eval_{source}_L{seqlen}" + ("_dedup" if source in ("code", "pubmed") else "")


def get_eval_ids(source, tok, cache_dir, revision=None, seqlen=SEQLEN):
    path = os.path.join(cache_dir, _eval_name(source, seqlen) + ".pt")
    if not os.path.exists(path):
        ids, manifest = build_eval_ids(source, tok, revision, seqlen)
        _save(ids, manifest, path)
    return torch.load(path)


def read_manifest(cache_dir, kind, source, seed=0, seqlen=SEQLEN):
    name = (f"calib_{source}_seed{seed}_L{seqlen}_pool{CALIB_POOL}.json" if kind == "calib"
            else _eval_name(source, seqlen) + ".json")
    with open(os.path.join(cache_dir, name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- leakage check
def document_overlap(source, revision=None):
    """Number of identical documents shared by the calibration and evaluation parts."""
    a, _ = load_documents(source, "calib", revision)
    b, _ = load_documents(source, "eval", revision)
    sa = {_md5(t) for t in a.all() if t and t.strip()}
    sb = {_md5(t) for t in b.all() if t and t.strip()}
    return len(sa & sb), len(sa), len(sb)
