import importlib.util
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = PROJECT_ROOT / "scripts" / "evaluate.py"


def load_evaluator_module():
    spec = importlib.util.spec_from_file_location("evaluate", EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {EVALUATOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class EvaluateParserTests(unittest.TestCase):
    def test_num_workers_override_is_parsed(self) -> None:
        evaluator = load_evaluator_module()

        args = evaluator.make_parser().parse_args(
            [
                "--experiment",
                "experiment.json",
                "--run-path",
                "run",
                "--num-workers",
                "0",
            ]
        )

        self.assertEqual(args.num_workers, 0)


if __name__ == "__main__":
    unittest.main()
