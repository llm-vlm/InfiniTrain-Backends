#!/usr/bin/env python3

import argparse
import collections
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import math
import resource
import signal
import subprocess
import sys
import time
import uuid

from . import check_training_loss, matrix

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FRAMEWORK = ROOT / "third_party/InfiniTrain"


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def identity(path):
    path = path.resolve()
    info = path.stat()
    if not path.is_file() or not info.st_size:
        raise ValueError(f"missing or empty file: {path}")
    return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def saved_artifacts(case, attempt):
    flags = case["args"]
    if "save" not in flags:
        return []
    final = case["last_step"]
    first = case["first_step"]
    interval = int(flags["save_interval"])
    steps = [s for s in range(first, final) if s % interval == 0] + [final]
    keep = int(flags.get("max_checkpoint_keep", 3))
    artifacts = []
    for step in steps[-keep:]:
        directory = (
            matrix.checkpoint_path(attempt / "checkpoints", flags["save"])
            / f"checkpoint_step_{step:06d}"
        )
        for rank in range(case["cards"]):
            part = directory if case["cards"] == 1 else directory / f"rank_{rank:06d}"
            state = part / "trainer_state.json"
            metadata = json.loads(state.read_text())
            if not isinstance(metadata, dict) or metadata.get("global_step") != step:
                raise ValueError(f"unexpected checkpoint step in {state}")
            artifacts.extend((identity(state), identity(part / "model.ckpt")))
            if case["model"] == "llama3" and flags.get("save_optimizer_state", True):
                artifacts.append(identity(part / "optimizer.ckpt"))
    return artifacts


def reusable(case, record, signature):
    if (
        not isinstance(record, dict)
        or record.get("run_status") != "passed"
        or record.get("signature") != signature
    ):
        return False
    try:
        attempt = Path(record["attempt"])
        return identity(attempt / "training.log") == record.get(
            "log"
        ) and saved_artifacts(case, attempt) == record.get("checkpoints")
    except (KeyError, OSError, ValueError, TypeError):
        return False


def terminate(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


class Blocked(Exception):
    pass


def main(models_supported, device, backend_script, configure_devices):
    parser = argparse.ArgumentParser(
        description=f"Run pinned InfiniTrain model cases on {device}"
    )
    parser.add_argument(
        "--framework",
        type=Path,
        default=DEFAULT_FRAMEWORK,
        help="same pinned InfiniTrain source tree as CMake INFINITRAIN_SOURCE_DIR",
    )
    parser.add_argument("--build", type=Path)
    parser.add_argument(
        "--assets",
        type=Path,
        help="JSON model -> input, weights, optional lora (paths relative to JSON)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="new result directory, or existing directory with --resume",
    )
    parser.add_argument(
        "--models",
        default=",".join(models_supported),
        help="comma-separated subset of %(default)s",
    )
    parser.add_argument(
        "--case", action="append", help="shell pattern MODEL/GROUP/ID; may repeat"
    )
    parser.add_argument("--cards", default="1,8")
    parser.add_argument(
        "--devices", help="ordered device IDs, for example 0,1,2,3,4,5,6,7"
    )
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument(
        "--reference-dir", type=Path, help="upstream logs: DIR/<group>/<model>_<id>.log"
    )
    parser.add_argument("--threshold-fp32", type=float, default=1e-5)
    parser.add_argument("--threshold-bf16", type=float, default=1e-2)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse matching successful cases, retry all others",
    )
    parser.add_argument("--list", action="store_true")
    opt = parser.parse_args()
    if not all(
        math.isfinite(t) and t >= 0 for t in (opt.threshold_fp32, opt.threshold_bf16)
    ):
        parser.error("loss thresholds must be finite and nonnegative")
    if opt.reference_dir:
        opt.reference_dir = opt.reference_dir.resolve()
    models = set(opt.models.split(","))
    if not models or models - set(models_supported):
        parser.error("supported models: " + ", ".join(models_supported))
    try:
        cards = {int(v) for v in opt.cards.split(",")}
    except ValueError:
        parser.error("--cards requires comma-separated positive integers")
    if min(cards) < 1 or opt.timeout < 1:
        parser.error("card counts and timeout must be positive")
    framework = opt.framework.resolve()
    verifier = ROOT / "scripts/verify_pinned_infinitrain.py"
    check = subprocess.run(
        [sys.executable, "-B", str(verifier), str(framework)],
        capture_output=True,
        text=True,
    )
    if check.returncode:
        parser.error(check.stderr.strip() or "unable to verify InfiniTrain sources")
    config_path = framework / "scripts/test_config.json"
    config_data = config_path.read_bytes()
    try:
        all_cases = matrix.expand(json.loads(config_data), models_supported)
    except (ValueError, KeyError, TypeError) as exc:
        parser.error(f"invalid test matrix: {exc}")
    cases = [
        c
        for c in all_cases
        if c["model"] in models
        and c["cards"] in cards
        and (not opt.case or any(fnmatch.fnmatchcase(c["id"], p) for p in opt.case))
    ]
    if not cases:
        parser.error("no cases matched")
    if opt.list:
        for c in cases:
            print(f'{c["id"]}\t{c["cards"]}\t{c["processes"]}x{c["threads"]}')
        return 0
    if not all((opt.assets, opt.build, opt.output)):
        parser.error("execution requires --build, --assets, --output")
    try:
        asset_cfg = json.loads(opt.assets.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.error(f"invalid asset manifest: {exc}")
    if not isinstance(asset_cfg, dict):
        parser.error("the asset manifest must map model names to objects")
    prepare = configure_devices(opt, cards, parser)
    build = opt.build.resolve()
    out = opt.output.resolve()
    if opt.resume:
        if not (out / "suite.json").is_file():
            parser.error("--resume requires an existing matrix output with suite.json")
    else:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except OSError as exc:
            parser.error(f"cannot create --output: {exc}")
    with (out / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("matrix output already in use")
        base_hash = hashlib.sha256(config_data).hexdigest()
        run_hash = hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(check_training_loss.__file__).read_bytes()
            + Path(matrix.__file__).read_bytes()
            + backend_script.read_bytes()
        ).hexdigest()
        if opt.resume:
            try:
                manifest = json.loads((out / "suite.json").read_text())
                if (manifest["config_sha256"], manifest["runner_sha256"]) != (
                    base_hash,
                    run_hash,
                ):
                    parser.error(
                        "suite or runner has changed; use a new --output directory"
                    )
            except (KeyError, OSError, TypeError, ValueError) as exc:
                parser.error(f"invalid suite.json: {exc}")
        else:
            write_json(
                out / "suite.json",
                {
                    "config": str(config_path),
                    "config_sha256": base_hash,
                    "runner_sha256": run_hash,
                    "created": time.time(),
                },
            )
        return run_cases(
            opt,
            cases,
            all_cases,
            asset_cfg,
            device,
            prepare,
            build,
            out,
            base_hash,
            run_hash,
        )


def report(rec, result_path, opt, alignment_counts):
    attempt = Path(rec["attempt"])
    if rec["run_status"] == "passed":
        rec["alignment"] = check_training_loss.compare_reference(
            rec,
            attempt / "training.log",
            opt.reference_dir,
            opt.threshold_fp32,
            opt.threshold_bf16,
        )
    alignment_counts[rec["alignment"]["status"]] += 1
    write_json(attempt / "result.json", rec)
    write_json(result_path, rec)


def run_cases(
    opt, cases, all_cases, asset_cfg, device, prepare, build, out, base_hash, run_hash
):
    alignment_counts = collections.Counter()
    counts = collections.Counter()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    for case in cases:
        case_dir = out / case["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        result_path = case_dir / "result.json"
        attempt = case_dir / ("attempt-" + uuid.uuid4().hex[:12])
        start = time.monotonic()
        rec = dict(case, run_status="blocked", alignment={"status": "not_checked"})
        try:
            n = case["cards"]
            env, device_context = prepare(n, rec)
            model = case["model"]
            flags = dict(case["args"])
            entries = asset_cfg.get(model, {})
            if not isinstance(entries, dict):
                raise Blocked(f"invalid asset mapping: {model}")
            rec["asset_note"] = entries.get("note", "")
            assets = {}
            for key in (
                "input",
                "weights",
                *(("lora",) if "lora_load_path" in flags else ()),
            ):
                if not isinstance(entries.get(key), str) or not entries[key].strip():
                    raise Blocked(f"missing asset mapping: {model}.{key}")
                assets[key] = identity(
                    opt.assets.resolve().parent / Path(entries[key]).expanduser()
                )
            rec["assets"] = assets
            binary = identity(build / model)
            if not os.access(binary["path"], os.X_OK):
                raise Blocked("model binary is not executable")
            rec["binary"] = binary
            launcher = None
            if case["launcher"]:
                launcher = identity(build / "infini_run")
                if not os.access(launcher["path"], os.X_OK):
                    raise Blocked("infini_run is not executable")
            context = [
                assets,
                binary,
                launcher,
                device_context,
                base_hash,
                run_hash,
            ]
            ckpt = None
            if "load" in flags:
                source, step = flags["load"].rsplit("/", 1)
                precursor = next(
                    (
                        c
                        for c in all_cases
                        if c["model"] == model and c["args"].get("save") == source
                    ),
                    None,
                )
                if precursor is None:
                    raise Blocked(f"no matching producer for {flags['load']}")
                manifest_path = out / precursor["id"] / "result.json"
                if not manifest_path.exists():
                    raise Blocked(
                        f"run prerequisite {precursor['id']} in the same output first"
                    )
                prior = json.loads(manifest_path.read_text())
                if not reusable(precursor, prior, digest([precursor, context, None])):
                    raise Blocked(
                        f"missing matching successful prerequisite {precursor['id']}"
                    )
                ckpt = (
                    matrix.checkpoint_path(
                        Path(prior["attempt"]) / "checkpoints", source
                    )
                    / step
                )
                if not ckpt.is_dir():
                    raise Blocked(f"checkpoint is missing: {ckpt}")
            sig = digest([case, context, str(ckpt) if ckpt else None])
            if opt.resume and result_path.exists():
                try:
                    previous = json.loads(result_path.read_text())
                except ValueError:
                    previous = None
                if reusable(case, previous, sig):
                    counts["skipped_passed"] += 1
                    report(previous, result_path, opt, alignment_counts)
                    print(
                        "SKIP",
                        case["id"],
                        "alignment:",
                        previous["alignment"]["status"],
                        flush=True,
                    )
                    continue
            rec.update(signature=sig, attempt=str(attempt))
            attempt.mkdir()
            cmd = matrix.command(
                case,
                binary["path"],
                {key: value["path"] for key, value in assets.items()},
                device,
                attempt / "checkpoints",
                ckpt,
                launcher["path"] if launcher else None,
            )
            rec["command"] = cmd
            rec["run_status"] = "running"
            write_json(attempt / "result.json", rec)
            write_json(result_path, rec)
            log = attempt / "training.log"
            print("RUN", case["id"], str(attempt), flush=True)
            timed_out = False
            with log.open("xb") as stream:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    cwd=attempt,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                )
                try:
                    code = proc.wait(timeout=opt.timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    terminate(proc)
                    rec.update(
                        run_status="failed",
                        reason=f"timed out after {opt.timeout}s",
                        exit_code=proc.returncode,
                    )
                except BaseException:
                    terminate(proc)
                    raise
                else:
                    rec["exit_code"] = code
                    rec["run_status"] = "failed"
                    rec["reason"] = (
                        f"exit {code}"
                        if code
                        else "invalid or incomplete finite loss trace"
                    )
            trace = check_training_loss.summarize_log(
                log, case["first_step"], case["last_step"]
            )
            rec["trace"] = trace
            if (
                not timed_out
                and rec["exit_code"] == 0
                and not trace["missing_steps"]
                and not trace["unexpected"]
            ):
                try:
                    rec["log"] = identity(log)
                    rec["checkpoints"] = saved_artifacts(case, attempt)
                except (OSError, ValueError) as exc:
                    rec.update(
                        run_status="failed",
                        reason=f"incomplete training artifacts: {exc}",
                    )
                else:
                    rec.update(run_status="passed")
                    rec.pop("reason", None)
        except (Blocked, OSError, ValueError, subprocess.TimeoutExpired) as exc:
            rec.update(run_status="blocked", reason=str(exc))
        rec["elapsed_s"] = round(time.monotonic() - start, 3)
        if not attempt.exists():
            attempt.mkdir()
        rec["attempt"] = str(attempt)
        report(rec, result_path, opt, alignment_counts)
        counts[rec["run_status"]] += 1
        print(
            "RUN",
            rec["run_status"],
            "alignment:",
            rec["alignment"]["status"],
            case["id"],
            rec.get("reason", rec["alignment"].get("reason", "")),
            flush=True,
        )
    all_counts = collections.Counter()
    all_alignments = collections.Counter()
    for result in out.glob("*/*/*/result.json"):
        latest = json.loads(result.read_text())
        all_counts[latest["run_status"]] += 1
        all_alignments[latest["alignment"]["status"]] += 1
    write_json(
        out / "summary.json",
        {
            "last_invocation": {
                "run_status": dict(counts),
                "alignment": dict(alignment_counts),
            },
            "all_latest": {
                "run_status": dict(all_counts),
                "alignment": dict(all_alignments),
            },
        },
    )
    return (
        1 if counts["failed"] or counts["blocked"] or alignment_counts["failed"] else 0
    )
