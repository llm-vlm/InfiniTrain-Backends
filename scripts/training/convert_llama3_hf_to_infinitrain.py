#!/usr/bin/env python3
DESCRIPTION = """Convert a Llama 3 Hugging Face safetensors checkpoint to FP32 LLMC."""

import argparse
import json
import math
import mmap
from pathlib import Path
import struct

import numpy as np

MAGIC = 20240803
VERSION_FP32 = 3
HEADER_BYTES = 256 * 4


class SafeTensorShard:
    _dtype_map = {
        "F32": np.dtype("<f4"),
        "F16": np.dtype("<f2"),
        "BF16": np.dtype("<u2"),
    }

    def __init__(self, path: Path):
        self.path = path
        self.fp = path.open("rb")
        raw = self.fp.read(8)
        if len(raw) != 8:
            raise ValueError(f"invalid safetensors file: {path}")
        self.header_len = struct.unpack("<Q", raw)[0]
        self.header = json.loads(self.fp.read(self.header_len))
        self.data_base = 8 + self.header_len
        self.mm = mmap.mmap(self.fp.fileno(), 0, access=mmap.ACCESS_READ)

    def array(self, key: str) -> tuple[np.ndarray, str]:
        meta = self.header[key]
        dtype_name = meta["dtype"]
        if dtype_name not in self._dtype_map:
            raise ValueError(f"unsupported dtype {dtype_name} for {key}")
        begin, end = meta["data_offsets"]
        array = np.ndarray(
            shape=tuple(meta["shape"]),
            dtype=self._dtype_map[dtype_name],
            buffer=self.mm,
            offset=self.data_base + begin,
            order="C",
        )
        if end - begin != array.nbytes:
            raise ValueError(f"invalid data offsets for {key} in {self.path}")
        return array, dtype_name

    def close(self) -> None:
        self.mm.close()
        self.fp.close()


def bf16_to_f32(array: np.ndarray) -> np.ndarray:
    bits = np.asarray(array, dtype=np.uint16).astype(np.uint32)
    bits <<= 16
    return bits.view(np.float32)


def as_f32(array: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "BF16":
        return bf16_to_f32(array)
    return np.asarray(array, dtype=np.float32)


def unpermute(weight: np.ndarray, n_heads: int) -> np.ndarray:
    rows, cols = weight.shape
    if rows % (n_heads * 2):
        raise ValueError(f"cannot unpermute shape={weight.shape}, heads={n_heads}")
    return (
        weight.reshape(n_heads, 2, rows // n_heads // 2, cols)
        .transpose(0, 2, 1, 3)
        .reshape(rows, cols)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--block-size", type=int)
    args = parser.parse_args()

    convert(**vars(args))


def convert(model_dir: Path, output: Path, block_size=None) -> None:
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "llama":
        raise ValueError(f"expected model_type=llama, got {config.get('model_type')!r}")
    if config.get("rope_scaling"):
        raise ValueError(
            "scaled RoPE checkpoints are not supported by this LLMC format"
        )

    hidden = int(config["hidden_size"])
    intermediate = int(config["intermediate_size"])
    n_layer = int(config["num_hidden_layers"])
    n_head = int(config["num_attention_heads"])
    n_kv_head = int(config["num_key_value_heads"])
    vocab = int(config["vocab_size"])
    max_position = int(config.get("max_position_embeddings", 8192))
    block_size = block_size or min(max_position, 8192)
    norm_eps = float(config.get("rms_norm_eps", 1e-5))
    rope_theta = float(config.get("rope_theta", 500000.0))

    if min(hidden, intermediate, n_layer, n_head, n_kv_head, vocab, block_size) <= 0:
        raise ValueError("LLaMA config dimensions must be positive")
    if hidden % n_head or n_head % n_kv_head:
        raise ValueError("hidden/head dimensions are incompatible with GQA")
    if block_size > max_position:
        raise ValueError("block size exceeds max_position_embeddings")

    ffn_base = (8 * hidden) // 3
    ffn_dim_multiplier = intermediate / ffn_base
    encoded_multiplier = struct.unpack("<f", struct.pack("<f", ffn_dim_multiplier))[0]
    derived = math.floor(encoded_multiplier * ffn_base + 0.5)
    if derived != intermediate:
        raise ValueError(
            f"LLMC FFN header would derive {derived}, expected {intermediate}"
        )
    multiple_of = 1

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        weight_map = {}
        for path in sorted(model_dir.glob("*.safetensors")):
            shard = SafeTensorShard(path)
            for key in shard.header:
                if key != "__metadata__":
                    weight_map[key] = path.name
            shard.close()
    if not weight_map:
        raise FileNotFoundError(f"no safetensors weights in {model_dir}")

    readers: dict[str, SafeTensorShard] = {}

    def read_array(key: str) -> tuple[np.ndarray, str]:
        filename = weight_map.get(key)
        if filename is None:
            raise KeyError(f"checkpoint tensor is missing: {key}")
        if filename not in readers:
            readers[filename] = SafeTensorShard(model_dir / filename)
        return readers[filename].array(key)

    def tensor_f32(key: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
        array, dtype_name = read_array(key)
        if shape is not None and array.shape != shape:
            raise ValueError(f"{key}: expected {shape}, got {array.shape}")
        return np.ascontiguousarray(as_f32(array, dtype_name), dtype="<f4")

    def write_stream(stream, key: str, shape: tuple[int, ...]) -> None:
        array, dtype_name = read_array(key)
        if array.shape != shape:
            raise ValueError(f"{key}: expected {shape}, got {array.shape}")
        rows = array.shape[0] if array.ndim else 1
        if array.ndim < 2:
            stream.write(
                np.ascontiguousarray(as_f32(array, dtype_name), dtype="<f4").tobytes()
            )
            return
        for start in range(0, rows, 256):
            chunk = as_f32(array[start : start + 256], dtype_name)
            stream.write(np.ascontiguousarray(chunk, dtype="<f4").tobytes(order="C"))

    header = bytearray(HEADER_BYTES)
    for offset, value, fmt in (
        (0, MAGIC, "<i"),
        (4, VERSION_FP32, "<i"),
        (8, block_size, "<I"),
        (12, vocab, "<I"),
        (16, n_layer, "<I"),
        (20, n_head, "<I"),
        (24, n_kv_head, "<I"),
        (28, hidden, "<I"),
        (32, ffn_dim_multiplier, "<f"),
        (36, multiple_of, "<I"),
        (40, norm_eps, "<f"),
        (44, rope_theta, "<f"),
        (48, 0, "<i"),
        (52, 4, "<i"),
        (56, 3, "<i"),
        (60, 2, "<i"),
    ):
        struct.pack_into(fmt, header, offset, value)

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    head_dim = hidden // n_head
    try:
        with temporary.open("wb") as stream:
            stream.write(header)
            write_stream(stream, "model.embed_tokens.weight", (vocab, hidden))

            for layer in range(n_layer):
                write_stream(
                    stream,
                    f"model.layers.{layer}.input_layernorm.weight",
                    (hidden,),
                )
            for layer in range(n_layer):
                q = unpermute(
                    tensor_f32(
                        f"model.layers.{layer}.self_attn.q_proj.weight",
                        (hidden, hidden),
                    ),
                    n_head,
                )
                k = unpermute(
                    tensor_f32(
                        f"model.layers.{layer}.self_attn.k_proj.weight",
                        (n_kv_head * head_dim, hidden),
                    ),
                    n_kv_head,
                )
                stream.write(q.tobytes(order="C"))
                stream.write(k.tobytes(order="C"))
                write_stream(
                    stream,
                    f"model.layers.{layer}.self_attn.v_proj.weight",
                    (n_kv_head * head_dim, hidden),
                )
                del q, k

            for layer in range(n_layer):
                write_stream(
                    stream,
                    f"model.layers.{layer}.self_attn.o_proj.weight",
                    (hidden, hidden),
                )
            for layer in range(n_layer):
                write_stream(
                    stream,
                    f"model.layers.{layer}.post_attention_layernorm.weight",
                    (hidden,),
                )
            for projection in ("up_proj", "gate_proj"):
                for layer in range(n_layer):
                    write_stream(
                        stream,
                        f"model.layers.{layer}.mlp.{projection}.weight",
                        (intermediate, hidden),
                    )
            for layer in range(n_layer):
                write_stream(
                    stream,
                    f"model.layers.{layer}.mlp.down_proj.weight",
                    (hidden, intermediate),
                )
            write_stream(stream, "model.norm.weight", (hidden,))
            if "lm_head.weight" in weight_map:
                write_stream(stream, "lm_head.weight", (vocab, hidden))
            elif config.get("tie_word_embeddings", False):
                write_stream(stream, "model.embed_tokens.weight", (vocab, hidden))
            else:
                raise KeyError("lm_head.weight missing and embeddings are untied")
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        for reader in readers.values():
            reader.close()

    print(
        f"wrote {output}: LLaMA {n_layer} layers, hidden={hidden}, "
        f"intermediate={intermediate}, vocab={vocab}, block={block_size}, "
        f"{output.stat().st_size} bytes"
    )


if __name__ == "__main__":
    main()
