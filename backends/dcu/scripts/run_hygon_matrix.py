#!/usr/bin/env python3

import os
from pathlib import Path
import re
import subprocess
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from training import runner

MODELS = ("gpt2", "llama3", "mixtral")
PROBE = """import ctypes,sys
hip=ctypes.CDLL("libamdhip64.so")
n=ctypes.c_int()
status=hip.hipGetDeviceCount(ctypes.byref(n))
print(n.value)
sys.exit(status != 0)
"""


def configure_devices(opt, cards, parser):
    device_ids = (
        opt.devices
        or os.environ.get("HIP_VISIBLE_DEVICES")
        or ",".join(map(str, range(max(cards))))
    ).split(",")
    if not all(re.fullmatch(r"0|[1-9][0-9]*", v) for v in device_ids) or len(
        set(device_ids)
    ) != len(device_ids):
        parser.error("--devices requires distinct numeric IDs")

    count_by_mask = {}

    def prepare(n, rec):
        selected = device_ids[:n]
        if len(selected) != n:
            raise runner.Blocked(f"{n} devices required, {len(selected)} selected")
        env = dict(
            os.environ,
            HIP_VISIBLE_DEVICES=",".join(selected),
            DCU_VISIBLE_DEVICES=",".join(selected),
            INFINI_RUN_ID=uuid.uuid4().hex,
        )
        for field in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
            env.pop(field, None)
        mask = env["HIP_VISIBLE_DEVICES"]
        rec["devices"] = mask
        if mask not in count_by_mask:
            probe = subprocess.run(
                [sys.executable, "-c", PROBE],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            count_by_mask[mask] = (
                int(probe.stdout.strip()) if probe.returncode == 0 else 0,
                probe.stderr.strip()[-400:],
            )
        detected, diagnostic = count_by_mask[mask]
        rec["detected_devices"] = detected
        if detected != n:
            raise runner.Blocked(f"HIP reports {detected}/{n} devices: {diagnostic}")
        return env, [selected, env.get("DTK_PATH"), env.get("LD_LIBRARY_PATH")]

    return prepare


def main():
    return runner.main(MODELS, "dcu", Path(__file__), configure_devices)


if __name__ == "__main__":
    raise SystemExit(main())
