#!/usr/bin/env python3
DESCRIPTION = (
    """Check the complete cross-entropy trace from a language model example."""
)

import argparse
import math
from pathlib import Path
import re

STEP = re.compile(r"\bstep\s+(\d+)/(\d+)\s*\|\s*train loss\b([^|]*)", re.I)


def summarize_log(path, first, last):
    losses = {}
    unexpected = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            for match in STEP.finditer(line):
                step, total = int(match[1]), int(match[2])
                raw = match[3].strip()
                try:
                    loss = float(raw)
                except ValueError:
                    loss = math.nan
                if (
                    total != last
                    or not first <= step <= last
                    or not math.isfinite(loss)
                    or loss < 0
                    or step in losses
                ):
                    unexpected.append(
                        {"step": step, "declared_steps": total, "loss": raw}
                    )
                losses[step] = loss if math.isfinite(loss) else None
    missing = sorted(set(range(first, last + 1)) - set(losses))
    return {"losses": losses, "missing_steps": missing, "unexpected": unexpected[:20]}


def compare_reference(
    case, observed_log, reference_dir, threshold_fp32=1e-5, threshold_bf16=1e-2
):
    if reference_dir is None:
        return {"status": "not_checked"}
    model, group, name = case["id"].split("/")
    reference = reference_dir / group / f"{model}_{name}.log"
    limit = (
        threshold_bf16 if case["args"].get("dtype") == "bfloat16" else threshold_fp32
    )
    if not math.isfinite(limit) or limit < 0:
        raise ValueError("loss threshold must be finite and nonnegative")
    result = {"status": "failed", "reference": str(reference), "threshold": limit}
    traces = []
    for log in (reference, observed_log):
        try:
            trace = summarize_log(log, case["first_step"], case["last_step"])
        except OSError as exc:
            return dict(result, reason=str(exc))
        if trace["missing_steps"] or trace["unexpected"]:
            return dict(result, reason=f"incomplete or invalid loss trace: {log}")
        traces.append(trace["losses"])
    expected, observed = traces
    errors = {step: abs(loss - expected[step]) for step, loss in observed.items()}
    mismatches = sorted(step for step, error in errors.items() if error > limit)
    result.update(
        steps=len(errors),
        max_abs_diff=max(errors.values()),
        mismatched_steps=mismatches,
    )
    if mismatches:
        result["reason"] = f"loss exceeds tolerance at {len(mismatches)} step(s)"
    else:
        result["status"] = "passed"
    return result


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("log", type=Path)
    parser.add_argument("--steps", required=True, type=int)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive")
    trace = summarize_log(args.log, 1, args.steps)
    if trace["missing_steps"] or trace["unexpected"]:
        parser.error(
            f"invalid training loss in {args.log}: missing steps {trace['missing_steps']}, "
            f"unexpected entries {trace['unexpected']}"
        )


if __name__ == "__main__":
    main()
