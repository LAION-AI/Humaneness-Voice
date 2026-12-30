"""Native MLX implementation of the HV 1.8 GRPO v4 BF16 MOSS Local network."""

import mlx.core as mx
from mlx import nn

PAD = 1024
NQ = 12


class Embeddings:
    """MLX matrices use PyTorch [out, in] storage. Audio heads share embeddings."""

    def __init__(self, weights):
        def require(name, shape):
            tensor = weights[name + ".weight"]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name}: {tensor.shape} != {shape}")
            return tensor

        self.text = require("transformer.embed_tokens", (151936, 2560))
        self.audio = [require(f"audio_embeddings.{i}", (1024, 2560)) for i in range(NQ)]
        self.stop = require("local_text_lm_head", (2, 2560))

    def embed(self, rows):
        if rows.ndim != 3 or rows.shape[-1] != NQ + 1:
            raise ValueError("Expected [batch, time, 13]")
        text = self.text[rows[..., 0]]

        for i, table in enumerate(self.audio, 1):
            ids = rows[..., i]
            valid = ids != PAD
            vectors = table[mx.where(valid, ids, 0)] * valid[..., None]
            text = text + vectors
        return text

    def stop_logits(self, hidden):
        return hidden @ self.stop.T

    def code_logits(self, hidden, index):
        if not 0 <= index < NQ:
            raise IndexError(index)
        return hidden @ self.audio[index].T


def filtered_logits(logits, top_k=50, top_p=0.95):
    """Keep ties at the kth score and the first code crossing the nucleus."""
    order = mx.argsort(-logits)
    sorted_scores = logits[order]
    cutoff = sorted_scores[min(top_k, logits.size) - 1]
    scores = mx.where(sorted_scores >= cutoff, sorted_scores, -mx.inf)
    cumulative = mx.cumsum(mx.softmax(scores))
    remove = mx.concatenate([mx.array([False]), cumulative[:-1] > top_p])
    return order, mx.where(remove, -mx.inf, scores)


def attend(q, k, v, cache, i, dim, local=False):
    # Qwen rotates split halves. The local Talker rotates adjacent pairs.
    n = q.shape[1]
    q, k, v = [
        x.reshape(x.shape[0], n, -1, dim).transpose(0, 2, 1, 3) for x in (q, k, v)
    ]
    old = cache.get(i)
    off = old[0].shape[2] if old else 0

    def rope(x):
        return mx.fast.rope(x, dim, traditional=local, base=1e6, scale=1.0, offset=off)

    q, k = rope(q), rope(k)
    if old:
        k, v = [mx.concatenate([a, b], axis=2) for a, b in zip(old, (k, v))]
    cache[i] = k, v
    z = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=dim**-0.5, mask="causal" if n > 1 else None
    )
    return z.transpose(0, 2, 1, 3).reshape(q.shape[0], n, -1)


class Model(Embeddings):
    def __init__(self, root):
        self.w = mx.load(str(root / "v4.safetensors"))
        if len(self.w) != 425 or any(v.dtype != mx.bfloat16 for v in self.w.values()):
            raise ValueError("Expected the pinned full BF16 checkpoint")
        for layer in range(36):
            prefix = f"transformer.layers.{layer}."
            for key, shape in (
                ("self_attn.q_proj", (4096, 2560)),
                ("self_attn.k_proj", (1024, 2560)),
                ("mlp.up_proj", (9728, 2560)),
            ):
                if self.w[prefix + key + ".weight"].shape != shape:
                    raise ValueError(f"Unexpected shape for {prefix}{key}")
        mx.eval(self.w)
        super().__init__(self.w)

    def linear(self, name, x):
        return x @ self.w[name + ".weight"].T

    def backbone(self, x, cache):
        w = self.w

        def rms(a, key):
            return mx.fast.rms_norm(a, w[key + ".weight"], 1e-6)

        for i in range(36):
            p = f"transformer.layers.{i}."
            a = p + "self_attn."
            y = rms(x, p + "input_layernorm")
            q, k, v = [self.linear(a + s + "_proj", y) for s in "qkv"]

            q = rms(q.reshape(y.shape[0], y.shape[1], -1, 128), a + "q_norm")
            k = rms(k.reshape(y.shape[0], y.shape[1], -1, 128), a + "k_norm")
            z = attend(q, k, v, cache, i, 128)
            x = x + self.linear(a + "o_proj", z)
            y = rms(x, p + "post_attention_layernorm")
            gate = self.linear(p + "mlp.gate_proj", y)
            up = self.linear(p + "mlp.up_proj", y)
            x = x + self.linear(p + "mlp.down_proj", nn.silu(gate) * up)
        return rms(x[:, -1:, :], "transformer.norm")

    def talk(self, x, cache):
        def op(key, z, norm=False):
            p = "local_transformer." + key
            w, b = self.w[p + ".weight"], self.w[p + ".bias"]
            if norm:
                return mx.fast.layer_norm(z, w, b, 1e-6)
            return mx.addmm(b, z, w.T)

        y = op("h.0.ln_1", x, True)
        q, k, v = mx.split(op("h.0.attn.c_attn", y), 3, axis=-1)
        x = x + op("h.0.attn.c_proj", attend(q, k, v, cache, 0, 80, True))
        y = op("h.0.ln_2", x, True)
        x = x + op("h.0.mlp.fc_out", nn.silu(op("h.0.mlp.fc_in", y)))
        return op("ln_f", x, True)
