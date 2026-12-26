#!/usr/bin/env python3
DESCRIPTION = (
    """Convert a Hugging Face GPT-2 state dict to InfiniTrain's FP32 LLMC file."""
)

import argparse
import json
from pathlib import Path
import struct

import numpy as np
import torch

MAGIC = 20240326
VERSION_FP32 = 3
HEADER_BYTES = 256 * 4


def load_state_dict(model_dir: Path) -> dict[str, torch.Tensor]:
    safe_file = model_dir / "model.safetensors"
    pytorch_file = model_dir / "pytorch_model.bin"
    if safe_file.is_file():
        from safetensors.torch import load_file

        state = load_file(str(safe_file), device="cpu")
    elif pytorch_file.is_file():
        state = torch.load(pytorch_file, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"Expected model.safetensors or pytorch_model.bin in {model_dir}"
        )
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    convert(**vars(args))


def convert(model_dir: Path, output: Path) -> None:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    block_size = int(config.get("n_ctx", config.get("n_positions", 0)))
    vocab_size = int(config["vocab_size"])
    n_layer = int(config["n_layer"])
    n_head = int(config["n_head"])
    n_embd = int(config["n_embd"])
    if min(block_size, vocab_size, n_layer, n_head, n_embd) <= 0:
        raise ValueError("GPT-2 config contains a non-positive model dimension")
    if n_embd % n_head:
        raise ValueError("n_embd must be divisible by n_head")
    padded_vocab_size = ((vocab_size + 127) // 128) * 128

    state = load_state_dict(model_dir)

    def tensor(name: str) -> np.ndarray:
        candidates = (name, f"transformer.{name}")
        key = next((candidate for candidate in candidates if candidate in state), None)
        if key is None:
            raise KeyError(f"Required GPT-2 tensor not found: {name}")
        value = state[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Expected a tensor for {key}, got {type(value).__name__}")
        return value.detach().cpu().to(torch.float32).numpy()

    def write_tensor(
        stream, name: str, shape: tuple[int, ...], transpose=False
    ) -> None:
        value = tensor(name)
        if transpose:
            if value.ndim != 2:
                raise ValueError(f"Expected a matrix for {name}, got {value.shape}")
            value = value.T
        if value.shape != shape:
            raise ValueError(f"{name}: expected {shape}, found {value.shape}")
        stream.write(np.ascontiguousarray(value, dtype="<f4").tobytes(order="C"))

    header = bytearray(HEADER_BYTES)
    for index, value in enumerate(
        (
            MAGIC,
            VERSION_FP32,
            block_size,
            vocab_size,
            n_layer,
            n_head,
            n_embd,
            padded_vocab_size,
        )
    ):
        struct.pack_into("<i", header, index * 4, value)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    try:
        with temporary.open("wb") as stream:
            stream.write(header)

            embeddings = tensor("wte.weight")
            if embeddings.shape != (vocab_size, n_embd):
                raise ValueError(
                    f"wte.weight: expected {(vocab_size, n_embd)}, "
                    f"found {embeddings.shape}"
                )
            padded_embeddings = np.zeros((padded_vocab_size, n_embd), dtype="<f4")
            padded_embeddings[:vocab_size] = embeddings
            stream.write(padded_embeddings.tobytes(order="C"))
            write_tensor(stream, "wpe.weight", (block_size, n_embd))

            for suffix in ("weight", "bias"):
                for layer in range(n_layer):
                    write_tensor(
                        stream,
                        f"h.{layer}.ln_1.{suffix}",
                        (n_embd,),
                    )

            for layer in range(n_layer):
                write_tensor(
                    stream,
                    f"h.{layer}.attn.c_attn.weight",
                    (3 * n_embd, n_embd),
                    transpose=True,
                )
            for layer in range(n_layer):
                write_tensor(
                    stream,
                    f"h.{layer}.attn.c_attn.bias",
                    (3 * n_embd,),
                )

            for layer in range(n_layer):
                write_tensor(
                    stream,
                    f"h.{layer}.attn.c_proj.weight",
                    (n_embd, n_embd),
                    transpose=True,
                )
            for layer in range(n_layer):
                write_tensor(stream, f"h.{layer}.attn.c_proj.bias", (n_embd,))

            for suffix in ("weight", "bias"):
                for layer in range(n_layer):
                    write_tensor(
                        stream,
                        f"h.{layer}.ln_2.{suffix}",
                        (n_embd,),
                    )

            for layer in range(n_layer):
                write_tensor(
                    stream,
                    f"h.{layer}.mlp.c_fc.weight",
                    (4 * n_embd, n_embd),
                    transpose=True,
                )
            for layer in range(n_layer):
                write_tensor(
                    stream,
                    f"h.{layer}.mlp.c_fc.bias",
                    (4 * n_embd,),
                )

            for layer in range(n_layer):
                write_tensor(
                    stream,
                    f"h.{layer}.mlp.c_proj.weight",
                    (n_embd, 4 * n_embd),
                    transpose=True,
                )
            for layer in range(n_layer):
                write_tensor(stream, f"h.{layer}.mlp.c_proj.bias", (n_embd,))

            write_tensor(stream, "ln_f.weight", (n_embd,))
            write_tensor(stream, "ln_f.bias", (n_embd,))
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    print(
        f"wrote {output}: GPT-2 {n_layer} layers, {n_embd} hidden, "
        f"vocab {vocab_size} (padded {padded_vocab_size}), "
        f"{output.stat().st_size} bytes"
    )


if __name__ == "__main__":
    main()
