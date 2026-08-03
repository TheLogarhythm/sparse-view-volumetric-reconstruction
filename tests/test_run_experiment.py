import os
import json
import shutil
import subprocess
import tempfile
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

    def test_full_dry_run_skips_existing_reconstruction_and_plans_remaining_stages(self) -> None:
        result = self.run_orchestrator(
            "full", "--frame-interval", "1", "--num-workers", "0"
        )

        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("reconstruction already complete; skipping", result.stdout)
        self.assertIn("render_test_views.py", result.stdout)
        self.assertIn("evaluate.py", result.stdout)
        self.assertIn("--frame-interval 1", result.stdout)
        self.assertIn("--num-workers 0", result.stdout)

    def test_unknown_option_is_rejected(self) -> None:
        result = self.run_orchestrator("full", "--unknown")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown option", result.stderr)

    def test_completed_run_skips_reconstruction_in_dry_run(self) -> None:
        scene = "orchestrator_resume_test"
        run_path = PROJECT_ROOT / "outputs" / scene / "views_1" / "run_1"
        run_path.mkdir(parents=True, exist_ok=True)
        (run_path / "gaussians.pt").write_bytes(b"checkpoint")
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                manifest = Path(tmpdir) / "experiment.json"
                experiment = json.loads(EXPERIMENT.read_text())
                experiment.update(
                    {"scene": scene, "view_count": 1, "train_iterations": 1}
                )
                manifest.write_text(json.dumps(experiment))
                result = subprocess.run(
                    [str(ORCHESTRATOR), str(manifest), "full"],
                    cwd=PROJECT_ROOT,
                    env={**os.environ, "FTGSPP_DRY_RUN": "1"},
                    text=True,
                    capture_output=True,
                    check=False,
                )
        finally:
            shutil.rmtree(PROJECT_ROOT / "outputs" / scene)

        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("reconstruction already complete; skipping", result.stdout)
        self.assertNotIn("-m ftgspp.run", result.stdout)
        self.assertIn("render_test_views.py", result.stdout)


if __name__ == "__main__":
    unittest.main()
