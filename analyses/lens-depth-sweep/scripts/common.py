"""Shared constants and helpers for the lens depth sweep (see DESIGN.md)."""
import json, os, struct, urllib.request
import numpy as np

ATLAS_REV = "6402b9eb747e285b2809d0c51a1b1b8bc2da27a8"
MODEL_REV = "f19b346615212ff9a6d92c10861a9cdb100cbf97"
BASE = f"hf://datasets/Station-house/marin-32b-neuron-atlas@{ATLAS_REV}/pilot/fineweb-10m-sparse"
REPO = f"https://huggingface.co/marin-community/marin-32b-base/resolve/{MODEL_REV}/"
ATLAS = "data/atlas"            # local copies of the atlas summary tables
WEIGHTS = "out/weights"         # cached unembedding and final norm
DOC, V, NEURONS, HIDDEN = 2048, 128256, 27648, 5120
BIN = 128                       # Deviation 1: 16 position bins of 128 tokens
Q = 65535                       # lens percentiles are stored as uint16: round(fraction * Q)


def pole_name(sign):
    return "+" if sign > 0 else "-"


def pole_rng(seed, layer, neuron, sign, purpose):
    """Independent, reproducible stream per pole and purpose, derived from the study seed."""
    return np.random.default_rng([seed, layer, neuron, 1 if sign > 0 else 0, purpose])


# purposes for pole_rng
FIRINGS, MATCHED, UNIFORM = 1, 2, 3


def layers_arg(s):
    """'0:64:4' -> range, '8,40,60' -> list."""
    if ":" in s:
        a, b, c = (int(x) for x in s.split(":"))
        return list(range(a, b, c))
    return [int(x) for x in s.split(",")]


def load_sample(path):
    with open(path) as f:
        return json.load(f)


# ---- model weights by HTTP range request (no torch) ----
_index, _headers = None, {}


def _get(url, start, end, tries=8):
    """HTTP range read; resumes from where a dropped connection stopped, with retries."""
    import time
    buf, fails = bytearray(), 0
    while len(buf) < end - start:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start + len(buf)}-{end - 1}"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                while chunk := r.read(1 << 24):
                    buf += chunk
        except OSError as e:
            fails += 1
            if fails >= tries:
                raise
            print(f"  retry {fails} after {type(e).__name__} at {len(buf)}/{end - start} bytes", flush=True)
            time.sleep(min(60, 5 * fails))
    assert len(buf) == end - start, (url, start, end, len(buf))
    return bytes(buf)


def tensor(name):
    """One tensor from its safetensors shard, as float32."""
    global _index
    if _index is None:
        _index = json.load(urllib.request.urlopen(REPO + "model.safetensors.index.json"))["weight_map"]
    url = REPO + _index[name]
    if url not in _headers:
        n = struct.unpack("<Q", _get(url, 0, 8))[0]
        _headers[url] = (8 + n, json.loads(_get(url, 8, 8 + n)))
    off, h = _headers[url]
    meta = h[name]
    a, b = meta["data_offsets"]
    buf = _get(url, off + a, off + b)
    if meta["dtype"] == "F32":
        return np.frombuffer(buf, dtype="<f4").reshape(meta["shape"])
    assert meta["dtype"] == "BF16", meta["dtype"]
    raw = np.frombuffer(buf, dtype="<u2")
    return (raw.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])


def cached(name):
    os.makedirs(WEIGHTS, exist_ok=True)
    p = f"{WEIGHTS}/{name}.npy"
    if not os.path.exists(p):
        np.save(p, tensor(name))
    return np.load(p, mmap_mode="r")


def percentiles(v):
    """For every token, the share of the vocabulary ranked strictly below it (0..1), as uint16 (x Q)."""
    s = np.sort(v)
    frac = np.searchsorted(s, v, side="left") / (V - 1)
    return np.rint(frac * Q).astype(np.uint16)
