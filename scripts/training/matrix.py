import re

DEFAULT_GROUPS = {
    "gpt2": "basic,zero,lora,checkpoint",
    "llama3": "basic,zero,lora,checkpoint",
    "qwen3": "qwen3",
    "mixtral": "moe",
}
CHECKPOINT_ROOT = "@CKPT_ROOT_DIR@/"


def namespaced_flags(args, model):
    flags = dict(args)
    if "save" in flags:
        if not re.fullmatch(r"@CKPT_ROOT_DIR@/[\w-]+", flags["save"]):
            raise ValueError(f"unsupported checkpoint destination: {flags['save']}")
        mode = "resume" if "load" in flags else "no_resume"
        flags["save"] += f"/{model}/{mode}"
    if "load" in flags:
        match = re.fullmatch(
            r"(@CKPT_ROOT_DIR@/[\w-]+)/(checkpoint_step_\d+)", flags["load"]
        )
        if not match:
            raise ValueError(f"unsupported checkpoint source: {flags['load']}")
        mode = "no_resume" if "no_resume" in match[1] else "resume"
        flags["load"] = f"{match[1]}/{model}/{mode}/{match[2]}"
    return flags


def expand(config, models=tuple(DEFAULT_GROUPS)):
    groups = {}
    for model in models:
        tags = config["variables"].get(
            model.upper() + "_TEST_GROUPS", DEFAULT_GROUPS[model]
        )
        groups[model] = {t.strip() for t in tags.split(",")}
    cases = []
    ids = set()
    for group in config["test_groups"]:
        tag = group["tag"]
        launch = group.get("infini_run_args", {}).get("nproc_per_node")
        processes = int(launch) if launch is not None else 1
        for test in group["tests"]:
            for model, tags in groups.items():
                if tag not in tags and "*" not in tags:
                    continue
                case_id = "/".join((model, tag, test["id"]))
                if case_id in ids or not all(
                    re.fullmatch(r"[\w-]+", key) for key in (tag, test["id"])
                ):
                    raise ValueError(f"invalid or duplicate case: {case_id}")
                ids.add(case_id)
                flags = namespaced_flags(test["args"], model)
                threads = int(flags.get("nthread_per_process", 1))
                first = (
                    int(flags["load"].rsplit("_", 1)[1]) + 1 if "load" in flags else 1
                )
                last = int(flags.get("num_iteration", 10))
                if min(threads, processes, first) < 1 or first > last:
                    raise ValueError(
                        f"invalid launch size or iteration range: {case_id}"
                    )
                cases.append(
                    {
                        "id": case_id,
                        "model": model,
                        "launcher": launch is not None,
                        "processes": processes,
                        "threads": threads,
                        "cards": processes * threads,
                        "first_step": first,
                        "last_step": last,
                        "args": flags,
                    }
                )
    return cases


def checkpoint_path(root, path):
    return root / path.removeprefix(CHECKPOINT_ROOT)


def command(case, binary, assets, device, checkpoint_root, load=None, launcher=None):
    flags = dict(case["args"])
    if "lora_load_path" in flags:
        flags["lora_load_path"] = assets["lora"]
    if "save" in flags:
        flags["save"] = checkpoint_path(checkpoint_root, flags["save"])
    if "load" in flags:
        flags["load"] = load or checkpoint_path(checkpoint_root, flags["load"])
    argv = []
    if case["launcher"]:
        if not launcher:
            raise ValueError("infini_run is required for this case")
        argv.extend([str(launcher), f"--nproc_per_node={case['processes']}"])
    argv.extend(
        [
            str(binary),
            f"--input_bin={assets['input']}",
            f"--llmc_filepath={assets['weights']}",
            f"--device={device}",
        ]
    )
    argv.extend(
        f"--{key}={str(value).lower() if isinstance(value, bool) else value}"
        for key, value in flags.items()
    )
    return argv
