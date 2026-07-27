import os
import subprocess
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR = PROJECT_ROOT / "scripts" / "run_experiment.sh"
EXPERIMENT = PROJECT_ROOT / "configs" / "experiments" / "001_1_seq0" / "views_6.json"


class RunExperimentTests(unittest.TestCase):
    def run_orchestrator(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(ORCHESTRATOR), str(EXPERIMENT), *args],
            cwd=PROJECT_ROOT,
            env={**os.environ, "FTGSPP_DRY_RUN": "1"},
            text=True,
            capture_output=True,
            check=False,
        )

    def test_full_dry_run_forwards_safe_worker_settings_to_every_stage(self) -> None:
        result = self.run_orchestrator(
            "full", "--frame-interval", "1", "--num-workers", "0"
        )

        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("train.num_workers=0", result.stdout)
        self.assertIn("train.persistent_workers=false", result.stdout)
        self.assertIn("eval.num_workers=0", result.stdout)
        self.assertIn("render_test_views.py", result.stdout)
        self.assertIn("evaluate.py", result.stdout)
        self.assertIn("--frame-interval 1", result.stdout)
        self.assertIn("--num-workers 0", result.stdout)

    def test_unknown_option_is_rejected(self) -> None:
        result = self.run_orchestrator("full", "--unknown")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown option", result.stderr)


if __name__ == "__main__":
    unittest.main()
