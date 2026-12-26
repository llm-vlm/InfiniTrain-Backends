import argparse
import array
import math
from pathlib import Path
import struct
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--ffn", type=int, default=1792)
    parser.add_argument("--vocab", type=int, default=128256)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    export_weights(**vars(args))


def export_weights(
    snapshot: Path,
    output: Path,
    layers=32,
    hidden=512,
    ffn=1792,
    vocab=128256,
    overwrite=False,
):
    if min(layers, hidden, ffn, vocab) <= 0 or hidden % 8:
        raise ValueError("positive dimensions and hidden divisible by eight required")
    if sys.byteorder != "little":
        raise ValueError("export currently requires a little-endian host")
    source = snapshot.resolve()
    entries = {}
    for line in (source / "manifest.tsv").read_text().splitlines():
        key, shape, filename = line.split("\t")
        path = (source / filename).resolve()
        if key in entries or not path.is_relative_to(source):
            raise ValueError(f"invalid snapshot entry: {key}")
        entries[key] = (tuple(int(x) for x in shape.split(",") if x), path)
    h, f, v, d = hidden, ffn, vocab, hidden // 4
    order = [("transformer.wte.weight", (v, h))]
    for layer in range(layers):
        p = f"transformer.h.{layer}"
        order.extend(
            [
                (p + ".ln_1.weight", (h,)),
                (p + ".attn.c_attn.weight", (h + 2 * d, h)),
                (p + ".attn.c_proj.weight", (h, h)),
                (p + ".ln_2.weight", (h,)),
                (p + ".mlp.router.weight", (8, h)),
            ]
        )
        for expert in range(8):
            e = p + f".mlp.experts.expert_{expert}"
            order.extend(
                [(e + ".c_fc.weight", (2 * f, h)), (e + ".c_proj.weight", (h, f))]
            )
    order.extend([("transformer.ln_f.weight", (h,)), ("lm_head.weight", (v, h))])
    if set(entries) != {key for key, shape in order}:
        raise ValueError(
            "snapshot does not contain exactly the TinyMixtral parameter inventory"
        )
    for key, shape in order:
        actual, path = entries[key]
        if actual != shape or path.stat().st_size != math.prod(shape) * 4:
            raise ValueError(f"weight shape or byte count mismatch: {key}")
    header = bytearray(1024)
    for slot, value in {
        0: 20260513,
        1: 2,
        2: 32768,
        3: v,
        4: layers,
        5: 4,
        6: 1,
        7: h,
        8: 8,
        14: 0,
        15: 2,
        16: f,
    }.items():
        struct.pack_into("<i", header, slot * 4, value)
    struct.pack_into("<f", header, 12 * 4, 1e-5)
    struct.pack_into("<f", header, 13 * 4, 1e6)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb" if overwrite else "xb") as stream_out:
        stream_out.write(header)
        for key, shape in order:
            with entries[key][1].open("rb") as stream:
                while chunk := stream.read(4 * 1024 * 1024):
                    numbers = array.array("f")
                    numbers.frombytes(chunk)
                    if not all(math.isfinite(x) for x in numbers):
                        raise ValueError(f"non-finite weight: {key}")
                    stream_out.write(chunk)
    print(f"exported {len(order)} tensors to {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
