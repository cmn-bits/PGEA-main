"""Check PGEA command lines without importing GPU libraries or loading weights."""
from pathlib import Path
import shlex
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.arg_parser.arg_config import build_parser
from src.prompt_prefixes import PREFIXES, apply_prefix


class EntryPointTests(unittest.TestCase):
    def test_main_experiment_options(self):
        parser = build_parser()
        choices = {option.dest: option.choices for option in parser._actions}
        self.assertEqual(choices["transformation_method"], ["pgea"])
        self.assertEqual(choices["search_method"], ["greedy_use_search"])
        self.assertEqual(choices["prompting_type"], ["step2_k_pred_avg"])
        self.assertEqual(set(choices["task"]), {"sst2", "ag_news", "strategyQA"})

    def test_prefixes_keep_the_model_header_and_user_text(self):
        header = "<user>"
        text = "<user>Literal input <user>"
        for key, prefix in PREFIXES.items():
            self.assertEqual(apply_prefix(text, header, key), header + prefix + text[len(header):])
        parser = build_parser()
        args = parser.parse_args(["--prefix", "p1", "p3", "--temperature", "0", "--query_budget", "0"])
        self.assertEqual(args.prefix, ["p1", "p3"])
        self.assertEqual(args.prefix_stage, "both")
        self.assertEqual(args.temperature, 0)
        self.assertEqual(args.query_budget, 0)

    def test_batch_settings(self):
        parser = build_parser()
        for action, script in [("attack", "attack_llm.py"), ("check_calibration", "robustness_eval.py")]:
            launcher = ROOT / "bash_scripts/attack_orchestration" / (action + "_all_models_tasks.sh")
            result = subprocess.run(["bash", str(launcher), "--dry-run"], cwd=ROOT,
                                    check=True, capture_output=True, text=True)
            commands = result.stdout.splitlines()
            self.assertEqual(len(commands), 6)
            pairs = set()
            for line in commands:
                executable, entry, *options = shlex.split(line)
                self.assertEqual((executable, entry), ("python", script))
                args = parser.parse_args(options)
                self.assertEqual(args.k_pred, 6 if args.task == "strategyQA" else 20)
                self.assertEqual(args.transformation_method, "pgea")
                self.assertEqual(args.query_budget, 500)
                pairs.add((args.model_type, args.task))
            self.assertEqual(pairs, {(m, t) for m in ("llama3", "mistralv03")
                                      for t in ("sst2", "ag_news", "strategyQA")})


if __name__ == "__main__":
    unittest.main()
