#!/usr/bin/env python3
DESCRIPTION = """Write tiny deterministic inputs for the pinned InfiniTrain examples."""

import argparse
from pathlib import Path
import struct

HEADER_SIZE = 1024
GPT2_MAGIC = 20240520
LLAMA3_MAGIC = 20240801


def write_tokens(
    path: Path,
    magic: int,
    token_format: str,
    vocab_size: int,
    count: int,
    stride=104729,
    offset=17,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<iii", magic, 1, count) + bytes(HEADER_SIZE - 12)
    tokens = [(index * stride + offset) % vocab_size for index in range(count)]
    payload = struct.pack(f"<{count}{token_format}", *tokens)
    path.write_bytes(header + payload)
    print(f"wrote {path}: {count} tokens, {len(header) + len(payload)} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument(
        "--tiny64",
        action="store_true",
        help="also emit the two-layer TinyMixtral test tokens",
    )
    args = parser.parse_args()
    if args.tokens < 16:
        parser.error("--tokens must be at least 16 for the 8-token smoke workload")
    if args.tokens > 2**31 - 1:
        parser.error("--tokens exceeds the signed 32-bit header field")

    generate(args.output_dir, args.tokens, args.tiny64)


def generate(output_dir: Path, tokens=4096, tiny64=False) -> None:
    if tiny64:
        write_tokens(
            output_dir / "tiny64.bin",
            LLAMA3_MAGIC,
            "I",
            64,
            tokens,
            stride=13,
            offset=7,
        )
    write_tokens(
        output_dir / "gpt2-smoke.bin",
        GPT2_MAGIC,
        "H",
        50257,
        tokens,
    )
    write_tokens(
        output_dir / "llama3-mixtral-smoke.bin",
        LLAMA3_MAGIC,
        "I",
        128256,
        tokens,
    )


if __name__ == "__main__":
    main()
