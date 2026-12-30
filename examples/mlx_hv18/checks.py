"""Local independent NumPy cross-check. No publisher model Python."""

import json

import numpy as np
from tokenizers import Tokenizer

from assets import DEFAULT_ROOT
from engine import Settings, chunk, header
from model import Model, mx

root = DEFAULT_ROOT
if not __debug__:
    raise RuntimeError("Run without -O for numerical checks")
weights = root / "v4.safetensors"
with weights.open("rb") as f:
    meta = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    offset = f.tell()


def w(k):
    s = meta[k]
    assert s["dtype"] == "BF16"
    raw = np.memmap(
        weights,
        mode="r",
        dtype="<u2",
        offset=offset + s["data_offsets"][0],
        shape=tuple(s["shape"]),
    )
    return (raw.astype(np.uint32) << 16).view(np.float32)


def rms(x, key):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + 1e-6) * w(key + ".weight")


def silu(x):
    return x * np.exp(-np.logaddexp(0, -x))


def attention(q, k, v, local=False):
    time = len(q)
    d = 80 if local else 128
    theta = np.outer(np.arange(time), 1000000.0 ** (-np.arange(0, d, 2) / d)).astype(
        np.float32
    )[:, None, :]

    def rotate(x):
        x = x.reshape(time, -1, d)
        a, b = (x[:, :, ::2], x[:, :, 1::2]) if local else np.split(x, 2, -1)
        c, s = np.cos(theta), np.sin(theta)
        parts = (a * c - b * s, b * c + a * s)
        return (
            np.stack(parts, -1).reshape(x.shape) if local else np.concatenate(parts, -1)
        ).transpose(1, 0, 2)

    q, k = rotate(q), rotate(k)
    v = v.reshape(time, -1, d).transpose(1, 0, 2)
    if not local:
        k, v = [a.repeat(4, axis=0) for a in (k, v)]
    scores = (q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(d))
    scores = np.where(np.tri(time), scores, -np.inf)
    probs = np.exp(scores - np.max(scores, -1, keepdims=True))
    return (
        ((probs / probs.sum(-1, keepdims=True)) @ v)
        .transpose(1, 0, 2)
        .reshape(time, -1)
    )


def backbone(ids):
    x = w("transformer.embed_tokens.weight")[ids]
    for i in range(36):
        p = f"transformer.layers.{i}."
        y = rms(x, p + "input_layernorm")
        a = p + "self_attn."
        q, k, v = [y @ w(a + k + "_proj.weight").T for k in "qkv"]
        q, k = [
            rms(val.reshape(len(x), -1, 128), a + s + "_norm")
            for val, s in ((q, "q"), (k, "k"))
        ]
        x = x + attention(q, k, v) @ w(a + "o_proj.weight").T
        y = rms(x, p + "post_attention_layernorm")
        g, u, d = [
            w(p + "mlp." + key + "_proj.weight") for key in ("gate", "up", "down")
        ]
        x = x + (silu(y @ g.T) * (y @ u.T)) @ d.T
    return rms(x[-1], "transformer.norm")


def local(x):
    def layer(x, name):
        key = "local_transformer." + name
        scale = w(key + ".weight")
        bias = w(key + ".bias")
        if scale.ndim == 1:
            return (x - x.mean(-1, keepdims=True)) / np.sqrt(
                x.var(-1, keepdims=True) + 1e-6
            ) * scale + bias
        return x @ scale.T + bias

    y = layer(x, "h.0.ln_1")
    q, k, v = np.split(layer(y, "h.0.attn.c_attn"), 3, axis=-1)
    x = x + layer(attention(q, k, v, True), "h.0.attn.c_proj")
    y = layer(x, "h.0.ln_2")
    return layer(x + layer(silu(layer(y, "h.0.mlp.fc_in")), "h.0.mlp.fc_out"), "ln_f")


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


tok = Tokenizer.from_file(str(root / "tokenizer.json"))
cfg = Settings(instruction="Warm, natural adult voice.")
ids = (
    header(tok, cfg)[:, 0].tolist()
    + chunk(tok, "We finally made it home.", "relieved", True)[:, 0].tolist()
)
start = backbone(ids)
inputs = [start] + [w(f"audio_embeddings.{i}.weight")[i] for i in range(11)]
ref = local(np.stack(inputs))
model = Model(root)
x = model.backbone(model.text[mx.array([ids])], {})


def flat(x):
    return np.asarray(x.astype(mx.float32)).reshape(-1)


backbone_score = cosine(start, flat(x))
print("backbone", backbone_score)
cache = {}
expected = []
scores = []
matches = []
for j in range(12):
    if j:
        x = model.audio[j - 1][j - 1].reshape(1, 1, -1)
    h = model.talk(x, cache)
    if j == 0:
        stop = ref[0] @ w("local_text_lm_head.weight").T
        mlx_stop = flat(model.stop_logits(h))
        print("stop", stop, mlx_stop)
        assert stop.argmax() == mlx_stop.argmax()
    a = ref[j] @ w(f"audio_embeddings.{j}.weight").T
    b = flat(model.code_logits(h, j))
    expected.append(int(a.argmax()))
    scores.append(cosine(a, b))
    matches.append(int(a.argmax() == b.argmax()))
    if not matches[-1]:
        picks = [int(a.argmax()), int(b.argmax())]
        print(
            "disagreement at head",
            j,
            "candidates",
            picks,
            "FP32 logits",
            a[picks],
            "MLX logits",
            b[picks],
            "ranks",
            1 + np.sum(a > a[picks[1]]),
            1 + np.sum(b > b[picks[0]]),
        )
        assert np.sum(a > a[picks[1]]) < 5 and np.sum(b > b[picks[0]]) < 5
print("cosines", scores, "argmax matches", sum(matches))

print("FP32 top codes", expected)

assert backbone_score > 0.99 and min(scores) > 0.99
# Check cached decoding against recomputation including the audio feedback row.
marker = mx.array([[[151656] + list(range(12))]])
frame = model.embed(marker)
prefix = model.text[mx.array([ids])]
global_cache = {}
model.backbone(prefix, global_cache)
mx.eval(global_cache)
inc = flat(model.backbone(frame, global_cache))
full = flat(model.backbone(mx.concatenate([prefix, frame], axis=1), {}))
print("next frame incremental vs full prefix", cosine(inc, full))
assert cosine(inc, full) > 0.99
print("PASS v4")
