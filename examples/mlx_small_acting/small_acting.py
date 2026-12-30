"""Independent MLX inference for LAION Humaneness Voice Small Acting, step 1725.
Architecture and prompt fields credited to LAION, CC BY 4.0.
https://huggingface.co/laion/Humaneness-Voice-Small-Acting/tree/95d0bff7da24729d5a7c9c9d88986d52ed8c939c
Only tokenizer data and safetensors are read from the speech checkpoint.
"""

from dataclasses import dataclass

import mlx.core as mx
from mlx import nn
from tokenizers import Tokenizer

PAD = 1024
NQ = 12


@dataclass(frozen=True)
class Take:
    text: str
    instruction: str
    frames: int
    alias: str | None = None
    language: str = "en"
    seed: int = 777

    def __post_init__(self):
        if not self.text.strip() or not self.instruction.strip():
            raise ValueError("Both transcript and direction are required")
        if self.alias is not None and (
            not self.alias.strip()
            or len(self.alias.splitlines()) != 1
            or "\n" in self.alias
            or "\r" in self.alias
        ):
            raise ValueError("Expected one speaker alias")
        if self.language not in ("en", "de") or not 2 <= self.frames <= 500:
            raise ValueError("Expected en/de and 2–500 frames")

        if not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")


class SmallBridge:
    """MLX matrices use PyTorch [out, in] storage. Audio heads share embeddings."""

    def __init__(self, weights):
        def require(name, shape):
            tensor = weights[name + ".weight"]
            if tuple(tensor.shape) != shape:
                raise ValueError(f"{name}: {tensor.shape} != {shape}")
            return tensor

        self.text = require("transformer.embed_tokens", (151936, 1024))
        self.audio = [require(f"audio_embeddings.{i}", (1024, 2560)) for i in range(NQ)]
        self.down = require("proj_in", (1024, 2560))
        self.up = require("proj_out", (2560, 1024))
        self.stop = require("local_text_lm_head", (2, 2560))

    def embed(self, rows):
        if rows.ndim != 3 or rows.shape[-1] != NQ + 1:
            raise ValueError("Expected [batch, time, 13]")
        text = self.text[rows[..., 0]]
        total = None
        for i, table in enumerate(self.audio, 1):
            ids = rows[..., i]
            valid = ids != PAD
            vectors = table[mx.where(valid, ids, 0)] * valid[..., None]
            total = vectors if total is None else total + vectors
        return text + total.astype(text.dtype) @ self.down.T

    def to_local(self, hidden):
        return hidden @ self.up.T

    def stop_logits(self, hidden):
        return hidden @ self.stop.T

    def code_logits(self, hidden, index):
        if not 0 <= index < NQ:
            raise IndexError(index)
        return hidden @ self.audio[index].T


def prompt(t: Take, tok: Tokenizer) -> list[int]:
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    lang = {"en": "English", "de": "German"}[t.language]
    fields = [
        ("Instruction", t.instruction.strip()),
        ("Tokens", t.frames),
        ("Quality", "None"),
        ("Sound Event", "None"),
        ("Ambient Sound", "None"),
        ("Language", lang),
    ]
    suffix = "".join(f"\n- {k}:\n{v}" for k, v in fields) + "\n- Text:\n"
    return (
        [151644]
        + enc("user\n")
        + enc("<user_inst>\n- Reference(s):\n")
        + enc("None" if t.alias is None else f"Speaker: {t.alias}")
        + enc(suffix)
        + enc(t.text)
        + enc("\n</user_inst>")
        + [151645]
        + enc("\n")
        + [151644]
        + enc("assistant\n")
        + [151669]
    )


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
    q, k, v = [x.reshape(1, n, -1, dim).transpose(0, 2, 1, 3) for x in (q, k, v)]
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
    return z.transpose(0, 2, 1, 3).reshape(1, n, -1)


class Model(SmallBridge):
    def __init__(self, root):
        raw = mx.load(str(root / "small.safetensors"))
        if not raw or any(not k.startswith("base.") for k in raw):
            raise ValueError(
                "Expected the complete step 1725 checkpoint with base. prefix"
            )
        # The frozen training score conditioner is absent from the generation graph.
        self.w = {
            k.removeprefix("base."): v.astype(mx.bfloat16)
            for k, v in raw.items()
            if not k.startswith("base.score_conditioner.")
        }
        mx.eval(self.w)
        super().__init__(self.w)

    def backbone(self, x, cache):
        w = self.w

        def rms(a, key):
            return mx.fast.rms_norm(a, w[key + ".weight"], 1e-6)

        for i in range(28):
            p = f"transformer.layers.{i}."
            a = p + "self_attn."
            y = rms(x, p + "input_layernorm")
            q, k, v = [y @ w[a + s + "_proj.weight"].T for s in "qkv"]

            q = rms(q.reshape(1, y.shape[1], -1, 128), a + "q_norm")
            k = rms(k.reshape(1, y.shape[1], -1, 128), a + "k_norm")
            z = attend(q, k, v, cache, i, 128)
            x = x + z @ w[a + "o_proj.weight"].T
            y = rms(x, p + "post_attention_layernorm")
            gate, up, down = [
                w[p + "mlp." + s + "_proj.weight"].T for s in ("gate", "up", "down")
            ]
            x = x + (nn.silu(y @ gate) * (y @ up)) @ down
        return self.to_local(rms(x[:, -1:, :], "transformer.norm"))

    def talk(self, x, cache):
        def op(key, z, norm=False):
            p = "local_transformer." + key
            w, b = self.w[p + ".weight"], self.w[p + ".bias"]
            return mx.fast.layer_norm(z, w, b, 1e-6) if norm else mx.addmm(b, z, w.T)

        y = op("h.0.ln_1", x, True)
        q, k, v = mx.split(op("h.0.attn.c_attn", y), 3, axis=-1)
        x = x + op("h.0.attn.c_proj", attend(q, k, v, cache, 0, 80, True))
        y = op("h.0.ln_2", x, True)
        x = x + op("h.0.mlp.fc_out", nn.silu(op("h.0.mlp.fc_in", y)))
        return op("ln_f", x, True)

    def generate(self, ids, t, greedy=False):
        mx.random.seed(t.seed)
        x = self.text[mx.array([ids])]
        cache, frames = {}, []
        for _ in range(t.frames + 45):
            # Reset the 12-codebook Talker at every frame. Keep the Qwen cache.
            local = {}
            h = self.talk(self.backbone(x, cache), local)
            stop = self.stop_logits(h).astype(mx.float32)
            # Class 0 emits an audio row, class 1 ends the utterance.
            if (mx.argmax(stop) if greedy else mx.random.categorical(stop)).item():
                break
            codes = []
            for j in range(NQ):
                logits = self.code_logits(h, j).reshape(-1).astype(mx.float32)
                if greedy:
                    code = mx.argmax(logits)
                else:
                    order, scores = filtered_logits(logits)
                    code = order[mx.random.categorical(scores)]
                codes.append(code)
                if j + 1 < NQ:
                    h = self.talk(self.audio[j][code].reshape(1, 1, -1), local)
            frame = mx.stack(codes).astype(mx.int32)
            mx.eval(frame)
            frames.append(frame)
            x = self.embed(
                mx.concatenate([mx.array([151656]), frame]).reshape(1, 1, NQ + 1)
            )
        else:
            import warnings

            warnings.warn("Frame limit reached before the model stopped", stacklevel=2)
        if len(frames) < 2:
            raise ValueError("Stopped before producing two frames")
        return mx.stack(frames)
