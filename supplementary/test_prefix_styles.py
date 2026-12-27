"""Check the requested table metrics against the original implementations."""
import ast
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/"supplementary"/(name+".py"))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


metrics=module("prefix_style_metrics")
experiment=module("prefix_style_experiment")


class PrefixTests(unittest.TestCase):
    def test_classwise_ece_matches_original_function(self):
        source=(ROOT/"src/utils/shared/plotting_reliability.py").read_text()
        function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="calculate_ece")
        ns={"np":np}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),"original_ece","exec"),ns)
        y=np.array([0,1,1,0,1])
        p=np.array([0,.1,.5,.9,1])
        self.assertAlmostEqual(ns["calculate_ece"](y,p),metrics.binary_ece(y,p))

    def test_binary_auc_and_complement_ap(self):
        rows=[{"true_label":y,"probabilities":p,"vote_prediction":y,"parsed_guess_count":20,
               "parsed_confidence_count":20,"k":20} for y,p in [(0,[.8,.1,.1]),(1,[.1,.8,.1]),(0,[.7,.2,.1]),(1,[.2,.7,.1])]]
        r=metrics.compute_metrics(rows,2)
        self.assertEqual(r["auroc"],1)
        self.assertEqual(r["auprc_pos"],1)
        self.assertEqual(r["auprc_neg"],1)
        self.assertEqual(r["effective_output_pct"],100)

    def test_multiclass_uses_macro_auc_and_no_binary_ap(self):
        rows=[]
        for y in range(4):
            p=[.025]*5;p[y]=.9
            rows.append({"true_label":y,"probabilities":p,"vote_prediction":y,
                         "parsed_guess_count":20,"parsed_confidence_count":20,"k":20})
        r=metrics.compute_metrics(rows,4)
        self.assertEqual(r["auroc"],1)
        self.assertIsNone(r["auprc_pos"])
        self.assertIsNone(r["auprc_neg"])

    def test_missing_guesses_keep_raw_posterior_not_confidence_one(self):
        probs,analytic,vote,padded,weights=experiment.aggregate(["positive"],["high"],["negative","positive"],20,42)
        self.assertEqual(vote,2)
        self.assertEqual(len(padded),20)
        self.assertLess(probs[2],1)
        self.assertAlmostEqual(sum(probs),1)
        self.assertAlmostEqual(sum(analytic),1)

    def test_frozen_prompt_functions_match_expected_interface(self):
        source=(ROOT/"src/prompting/classification/base_classification_prompts.py").read_text()
        predict,confidence=experiment.prompt_functions(source,"BaseClassificationPrompt")
        state=SimpleNamespace(k_pred=20,prediction_options="negative, positive",confidence_options="low, high",
                              start_prompt_header="HEADER",end_prompt_footer="FOOTER")
        self.assertIn("Provide your 20",predict(state,"some text"))
        base=confidence(state,"some text",["positive"]*20)
        self.assertTrue(base.startswith("HEADER"))
        self.assertTrue(base.endswith("FOOTER"))

    def test_task_registry_matches_project_selection(self):
        registry=experiment.prompt_registry((ROOT/"src/prompting/prompt_config.py").read_text())
        self.assertEqual({t:registry[t] for t in experiment.TASKS},
                         {"sst2":"SST2Promptspro","ag_news":"AgNewsPromptspro","strategyQA":"StrategyQAPromptspro"})

    def test_original_task_templates_round_trip_and_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"experiment"
            # Exercise the real template files without shipping any dataset.
            original_sha = experiment.sha
            def digest(path):
                return "0" * 64 if path.suffix == ".parquet" else original_sha(path)
            with patch.object(experiment, "sha", digest), redirect_stdout(io.StringIO()):
                experiment.prepare(ROOT, output)
            manifest=json.loads((output/"manifest.json").read_text())
            experiment.verify(output,manifest)
            audit=json.loads((output/"template_audit.json").read_text())
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["exact_comparisons"],36)
            examples=json.loads((output/"prompt_examples.json").read_text())
            for example in examples:
                if example["task"]=="sst2":self.assertIn("Negative, Positive, Positive, Negative",example["prediction_prompt"])
                elif example["task"]=="ag_news":self.assertIn("following news article",example["prediction_prompt"])
                else:self.assertIn("factual question answering model",example["prediction_prompt"])
                for prefix,words in experiment.PREFIXES.items():
                    info=manifest["model_info"][example["model"]]
                    base=example["confidence_prompts"]["none"]
                    expected=base.replace(info["start_prompt_header"],info["start_prompt_header"]+(words+" " if words else ""),1)
                    self.assertEqual(expected,example["confidence_prompts"][prefix])
            task_file=output/manifest["task_prompt_templates"]["sst2"]["file"]
            task_file.write_text(task_file.read_text()+"\n# changed\n")
            with self.assertRaisesRegex(ValueError,"Frozen source changed"):
                experiment.verify(output,manifest)

    def test_no_silent_fallback_to_base_template(self):
        source=(ROOT/"src/prompting/classification/base_classification_prompts.py").read_text()
        with self.assertRaises(StopIteration):experiment.prompt_functions(source,"SST2Promptspro")


if __name__=="__main__":unittest.main()
