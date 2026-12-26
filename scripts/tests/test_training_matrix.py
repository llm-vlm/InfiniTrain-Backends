import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
FRAMEWORK = Path(
    os.environ.get("INFINITRAIN_SOURCE_DIR", ROOT / "third_party/InfiniTrain")
)
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    from training import matrix
    from training.make_transformer_example_data import generate
    from training.check_training_loss import compare_reference


def normalized_argv(argv, case):
    values = []
    for argument in argv:
        flag, separator, value = argument.partition("=")
        if separator and isinstance(case["args"].get(flag.removeprefix("--")), float):
            values.append((flag, float(value)))
        else:
            values.append(argument)
    return values


class TrainingMatrixTests(unittest.TestCase):
    def test_tag_selection_launcher_and_step_defaults(self):
        group = dict(
            tag="basic",
            infini_run_args={"nproc_per_node": 1},
            tests=[dict(id="1", args={"sequence_parallel": True})],
        )
        config = dict(
            variables={"GPT2_TEST_GROUPS": "foo, basic  ", "MIXTRAL_TEST_GROUPS": "*"},
            test_groups=[group],
        )
        cases = matrix.expand(config, ("gpt2", "mixtral"))
        self.assertEqual(
            [case["id"] for case in cases], ["gpt2/basic/1", "mixtral/basic/1"]
        )
        case = cases[0]
        self.assertEqual((case["first_step"], case["last_step"]), (1, 10))
        cmd = matrix.command(
            case,
            "gpt2",
            dict(input="a b", weights="c"),
            "other",
            Path("ckpt"),
            launcher="infini_run",
        )
        self.assertEqual(
            cmd,
            [
                "infini_run",
                "--nproc_per_node=1",
                "gpt2",
                "--input_bin=a b",
                "--llmc_filepath=c",
                "--device=other",
                "--sequence_parallel=true",
            ],
        )

    def test_invalid_case_paths_and_duplicate_ids_fail_before_launch(self):
        test = dict(id="one", args={})
        config = dict(variables={}, test_groups=[dict(tag="basic", tests=[test, test])])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            matrix.expand(config)
        test["id"] = "../out"
        with self.assertRaisesRegex(ValueError, "invalid"):
            matrix.expand(config)

    def test_checkpoint_namespaces_and_resume_range(self):
        path = "@CKPT_ROOT_DIR@/no_resume"
        tests = [
            dict(id="save", args=dict(save=path, num_iteration=50)),
            dict(
                id="load",
                args=dict(
                    load=path + "/checkpoint_step_000030",
                    save="@CKPT_ROOT_DIR@/resume",
                    num_iteration=50,
                ),
            ),
        ]
        config = dict(variables={}, test_groups=[dict(tag="checkpoint", tests=tests)])
        save, load = matrix.expand(config, ("gpt2",))
        self.assertEqual(save["args"]["save"], path + "/gpt2/no_resume")
        self.assertEqual(
            load["args"]["load"], save["args"]["save"] + "/checkpoint_step_000030"
        )
        self.assertEqual((load["first_step"], load["last_step"]), (31, 50))

    def test_reference_thresholds_and_resume_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint").mkdir()
            baseline = root / "checkpoint" / "gpt2_resume.log"
            observed = root / "training.log"
            case = dict(
                id="gpt2/checkpoint/resume", args={}, first_step=31, last_step=31
            )
            observed.write_text("step 31/31 | train loss 1.001\n")
            baseline.write_text("step 31/31 | train loss 1\n")
            self.assertEqual(
                compare_reference(case, observed, root)["status"], "failed"
            )
            case["args"]["dtype"] = "bfloat16"
            self.assertEqual(
                compare_reference(case, observed, root)["status"], "passed"
            )
            baseline.write_text(
                "step 30/31 | train loss 1\nstep 31/31 | train loss 1\n"
            )
            self.assertEqual(
                compare_reference(case, observed, root)["status"], "failed"
            )

    def test_shared_data_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root, tokens=16, tiny64=True)
            for name, magic, fmt, first in [
                ("gpt2-smoke", 20240520, "H", 17),
                ("llama3-mixtral-smoke", 20240801, "I", 17),
                ("tiny64", 20240801, "I", 7),
            ]:
                data = (root / f"{name}.bin").read_bytes()
                self.assertEqual(struct.unpack_from("<iii", data), (magic, 1, 16))
                self.assertEqual(struct.unpack("<16" + fmt, data[1024:])[0], first)

    @unittest.skipUnless(
        shutil.which("bash") and shutil.which("jq"),
        "upstream matrix parity requires Bash and jq",
    )
    @unittest.skipUnless(
        (FRAMEWORK / "scripts/test_config.json").is_file(),
        "initialize third_party/InfiniTrain or set INFINITRAIN_SOURCE_DIR for upstream parity",
    )
    def test_pinned_framework_command_parity(self):
        upstream = FRAMEWORK.resolve() / "scripts"
        config = json.loads((upstream / "test_config.json").read_text())
        models = ("gpt2", "llama3", "mixtral")
        cases = matrix.expand(config, models)
        self.assertEqual(len(cases), 184)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            capture = root / "capture"
            capture.write_text('#!/bin/bash\nprintf "ARG %s\\n" "$0" "$@"\n')
            capture.chmod(0o755)
            variables = config["variables"]
            variables.update(
                BUILD_DIR="build",
                LOG_DIR="logs",
                CKPT_ROOT_DIR="checkpoints",
                MIXTRAL_INPUT_BIN="config.json",
                MIXTRAL_LLMC_FILEPATH="config.json",
                DEVICE_BACKEND="dcu",
                RUN_CTEST="false",
                RUN_PROFILE_TEST="false",
                COMPARE_LOG_DIR="",
                QWEN3_TEST_GROUPS="disabled",
            )
            config["basic_compile_commands"] = [
                dict(
                    id="capture",
                    cmd="true .. && for exe in gpt2 llama3 mixtral infini_run; do ln -s ../capture ./$exe; done",
                )
            ]
            (root / "config.json").write_text(json.dumps(config))
            result = subprocess.run(
                [
                    "bash",
                    upstream / "run_models_and_profile.bash",
                    "--test-config",
                    "config.json",
                ],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=360,
            )
            self.assertEqual(
                result.returncode, 0, result.stderr + result.stdout[-1800:]
            )
            recorded = {}
            for log in root.glob("*/*/logs/*/*.log"):
                argv = [
                    line[4:]
                    for line in log.read_text().splitlines()
                    if line.startswith("ARG ")
                ]
                if not argv:
                    continue
                model, name = log.stem.split("_", 1)
                case_id = f"{model}/{log.parent.name}/{name}"
                self.assertNotIn(case_id, recorded)
                for key in ("--input_bin", "--llmc_filepath", "--device"):
                    index = argv.index(key)
                    argv[index : index + 2] = [f"{key}={argv[index+1]}"]
                recorded[case_id] = argv
            self.assertCountEqual(recorded, [case["id"] for case in cases])
            defaults = {}
            for model in models:
                source = (upstream.parent / "example" / model / "main.cc").read_text()
                defaults[model] = int(
                    re.search(r"DEFINE_uint32\(num_iteration,\s*(\d+)", source)[1]
                )
            for case in cases:
                with self.subTest(case=case["id"]):
                    model = case["model"]
                    prefix = model.upper()
                    assets = dict(
                        input=variables[prefix + "_INPUT_BIN"],
                        weights=variables[prefix + "_LLMC_FILEPATH"],
                        lora=variables.get(prefix + "_LORA_WEIGHTS_DIR"),
                    )
                    command = matrix.command(
                        case,
                        "./" + model,
                        assets,
                        "dcu",
                        Path("checkpoints"),
                        launcher="./infini_run",
                    )
                    self.assertEqual(
                        normalized_argv(command, case),
                        normalized_argv(recorded[case["id"]], case),
                    )
                    args = dict(
                        item[2:].split("=", 1)
                        for item in recorded[case["id"]]
                        if item.startswith("--")
                    )
                    start = (
                        int(args["load"].rsplit("_", 1)[1]) + 1 if "load" in args else 1
                    )
                    self.assertEqual(
                        (case["first_step"], case["last_step"]),
                        (start, int(args.get("num_iteration", defaults[model]))),
                    )
