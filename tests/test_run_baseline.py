import os
import subprocess
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = PROJECT_ROOT / "scripts" / "run_baseline.sh"
EXPERIMENT = PROJECT_ROOT / "configs" / "experiments" / "001_1_seq0" / "views_6.json"


class RunBaselineLauncherTests(unittest.TestCase):
    def test_printed_command_preserves_extra_hydra_overrides(self) -> None:
        result = subprocess.run(
            [
                str(LAUNCHER),
                str(EXPERIMENT),
                "check",
                "train.num_workers=0",
                "train.persistent_workers=false",
                "eval.num_workers=0",
            ],
            cwd=PROJECT_ROOT,
            env={**os.environ, "FTGSPP_DRY_RUN": "1"},
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertIn("train.num_workers=0", result.stdout)
        self.assertIn("train.persistent_workers=false", result.stdout)
        self.assertIn("eval.num_workers=0", result.stdout)


if __name__ == "__main__":
    unittest.main()
