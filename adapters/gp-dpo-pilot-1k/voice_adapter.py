"""Load a native Humaneness LoRA and merge it into the in-memory BF16 model."""
from pathlib import Path


def apply_native_adapter(model, adapter, revision, original=None):
    import torch
    from safetensors import safe_open

    path = Path(adapter).resolve(strict=True)
    with safe_open(str(path), framework="pt", device="cpu") as source:
        metadata = source.metadata() or {}
        if metadata.get("format") != "humaneness-native-lora" or metadata.get("base_revision") != revision:
            raise ValueError(f"Incompatible Humaneness adapter {path.name}")
        rank = int(metadata["rank"])
        alpha = int(metadata["alpha"])
        if rank < 1 or alpha < 1:
            raise ValueError("Invalid Humaneness adapter rank or alpha")
        names = {
            name for name, layer in model.named_modules()
            if isinstance(layer, torch.nn.Linear) and (
                (name.startswith("transformer.") and name.rsplit(".", 1)[-1] in {"q_proj", "k_proj", "v_proj", "o_proj"})
                or (name.startswith("local_transformer.") and ".attn." in name
                    and name.rsplit(".", 1)[-1] in {"c_attn", "c_proj"})
            )
        }
        if not names or set(source.keys()) != {name + suffix for name in names for suffix in (".a", ".b")}:
            raise ValueError("Adapter tensors do not match the Humaneness attention layers")
        if original and set(original) != names:
            raise ValueError("Saved base layers do not match adapter targets")
        tensors = {}
        for name in sorted(names):
            layer = model.get_submodule(name)
            a, b = source.get_tensor(name + ".a"), source.get_tensor(name + ".b")
            if (
                a.shape != (rank, layer.in_features) or b.shape != (layer.out_features, rank)
                or a.dtype != torch.float32 or b.dtype != torch.float32
                or not a.isfinite().all() or not b.isfinite().all()
            ):
                raise ValueError(f"Invalid Humaneness adapter tensors for {name}")
            tensors[name] = (layer, a, b)

    with torch.no_grad():
        for name, (layer, a, b) in tensors.items():
            weight = layer.weight
            base = weight
            if original is not None:
                if name not in original:
                    original[name] = weight.detach().cpu()
                base = original[name]
            device = weight.device
            weight.copy_(base.to(device, dtype=torch.float32).addmm(b.to(device), a.to(device), alpha=alpha/rank))
    return {"id": path.name, "rank": rank, "base_revision": revision}
