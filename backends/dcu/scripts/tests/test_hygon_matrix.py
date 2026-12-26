from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import run_hygon_matrix as adapter
    from training import runner


class MatrixTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "results"
        assets = self.root / "assets"
        assets.mkdir()
        self.manifest = assets / "input.json"
        self.manifest.write_text(
            json.dumps({"gpt2": {"input": "tokens", "weights": "model"}})
        )
        (assets / "tokens").write_bytes(b"abc")
        (assets / "model").write_bytes(b"xyz")
        (self.root / "gpt2").symlink_to(sys.executable)
        config = self.root / "framework/scripts/test_config.json"
        config.parent.mkdir(parents=True)
        config.write_text(
            json.dumps(
                {
                    "variables": {
                        "GPT2_TEST_GROUPS": "basic",
                        "LLAMA3_TEST_GROUPS": "",
                        "MIXTRAL_TEST_GROUPS": "",
                    },
                    "test_groups": [
                        {
                            "tag": "basic",
                            "tests": [{"id": "one", "args": {"num_iteration": 2}}],
                        }
                    ],
                }
            )
        )

    def invoke(
        self,
        *options,
        code=0,
        trace="step 1/2 | train loss 6\nstep 2/2 | train loss 5\n",
    ):
        argv = [
            "run_hygon_matrix.py",
            "--framework",
            str(self.root / "framework"),
            "--models",
            "gpt2",
            "--build",
            str(self.root),
            "--devices",
            "0",
            "--assets",
            str(self.manifest),
            "--output",
            str(self.out),
            *options,
        ]

        def launch(cmd, **kwargs):
            kwargs["stdout"].write(trace.encode())
            self.assertIn("--input_bin=" + str(self.manifest.parent / "tokens"), cmd)
            self.assertIn("--llmc_filepath=" + str(self.manifest.parent / "model"), cmd)
            return self.process

        with patch.object(sys, "argv", argv), patch.object(
            runner.resource, "setrlimit"
        ), patch.object(
            subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "1", "")
        ) as probe, patch.object(
            subprocess, "Popen"
        ) as process, redirect_stdout(
            io.StringIO()
        ), redirect_stderr(
            io.StringIO()
        ):
            self.process = process.return_value
            self.process.wait.return_value = code
            process.side_effect = launch
            status = adapter.main()
            self.assertEqual(
                probe.call_args_list[0].args[0][-1], str(self.root / "framework")
            )
            return status, process.call_count

    def test_resume_requires_success_and_unchanged_inputs_and_log(self):
        self.assertEqual(self.invoke(), (0, 1))
        self.assertEqual(self.invoke("--resume"), (0, 0))
        next(self.out.rglob("training.log")).unlink()
        self.assertEqual(self.invoke("--resume", code=1), (1, 1))
        self.assertEqual(self.invoke("--resume"), (0, 1))
        (self.manifest.parent / "tokens").write_bytes(b"changed")
        self.assertEqual(self.invoke("--resume"), (0, 1))

    def test_invalid_trace_or_missing_assets_fail(self):
        self.assertEqual(self.invoke(trace="step 1/2 | train loss inf\n"), (1, 1))
        self.assertEqual(
            self.invoke("--resume", trace="step 1/2 | train loss 2\n" * 2), (1, 1)
        )
        (self.manifest.parent / "model").unlink()
        self.assertEqual(self.invoke("--resume"), (1, 0))
        result = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(result["all_latest"]["run_status"], {"blocked": 1})
        self.assertEqual(result["all_latest"]["alignment"], {"not_checked": 1})

    def test_alignment_independent_of_execution_and_rechecked_on_resume(self):
        self.assertEqual(self.invoke(), (0, 1))
        result_path = self.out / "gpt2/basic/one/result.json"
        report = json.loads(result_path.read_text())
        self.assertEqual(report["run_status"], "passed")
        self.assertEqual(report["alignment"]["status"], "not_checked")
        baseline = self.root / "references/basic/gpt2_one.log"
        baseline.parent.mkdir(parents=True)
        for trace, expected in (
            (None, "failed"),
            ("step 1/2 | train loss 6\nstep 2/2 | train loss 5\n", "passed"),
            ("step 1/2 | train loss 6.1\nstep 2/2 | train loss 5\n", "failed"),
            ("step 1/2 | train loss 6\nstep 2/2 | train loss nan\n", "failed"),
            ("step 1/2 | train loss 6\n", "failed"),
        ):
            with self.subTest(trace=trace):
                if trace is not None:
                    baseline.write_text(trace)
                status, launches = self.invoke(
                    "--resume", "--reference-dir", str(baseline.parents[1])
                )
                self.assertEqual(status, int(expected == "failed"))
                self.assertEqual(launches, 0)
                report = json.loads(result_path.read_text())
                self.assertEqual(report["run_status"], "passed")
                self.assertEqual(report["alignment"]["status"], expected)
                summary = json.loads((self.out / "summary.json").read_text())
                self.assertEqual(summary["all_latest"]["alignment"], {expected: 1})
        self.assertEqual(self.invoke("--resume"), (0, 0))
        self.assertEqual(
            json.loads(result_path.read_text())["alignment"], {"status": "not_checked"}
        )

    def test_partial_multirank_checkpoint_is_not_reused(self):
        case = dict(
            model="llama3",
            cards=2,
            first_step=1,
            last_step=1,
            args=dict(
                save="@CKPT_ROOT_DIR@/save/llama3/no_resume",
                num_iteration=1,
                save_interval=1,
            ),
        )
        step = self.root / "checkpoints/save/llama3/no_resume/checkpoint_step_000001"
        for rank in range(2):
            part = step / f"rank_{rank:06d}"
            part.mkdir(parents=True)
            (part / "trainer_state.json").write_text('{"global_step": 1}')
            (part / "model.ckpt").write_bytes(b"model")
            (part / "optimizer.ckpt").write_bytes(b"optimizer")
        log = self.root / "training.log"
        log.write_text("step 1/1 | train loss 5\n")
        record = dict(
            run_status="passed",
            signature="a",
            attempt=str(self.root),
            checkpoints=runner.saved_artifacts(case, self.root),
            log=runner.identity(log),
        )
        self.assertTrue(runner.reusable(case, record, "a"))
        (step / "rank_000001/optimizer.ckpt").unlink()
        self.assertFalse(runner.reusable(case, record, "a"))

    def test_unknown_target_rejected(self):
        with self.assertRaises(SystemExit) as error:
            self.invoke("--models", "qwen3", "--list")
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
