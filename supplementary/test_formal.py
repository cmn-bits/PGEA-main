"""Scientific accounting checks for formal calibration and paired comparisons."""
import importlib.util
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pipeline=load("formal_pipeline")
analysis=load("formal_analysis")


class FormalTests(unittest.TestCase):
    def test_ece_for_perfect_predictions(self):
        result=pipeline.calibration_metrics([
            {"probabilities":[1.,0.,0.],"prediction":0,"ground_truth":0},
            {"probabilities":[0.,1.,0.],"prediction":1,"ground_truth":1}],2)
        self.assertEqual(result["ece"],0)
        self.assertEqual(result["brier"],0)
        self.assertEqual(result["accuracy_pct"],100)

    def test_null_is_not_filtered_to_make_calibration_look_better(self):
        result=pipeline.calibration_metrics([
            {"probabilities":[0.,0.,1.],"prediction":2,"ground_truth":0}],2)
        self.assertEqual(result["ece"],1)
        self.assertEqual(result["null_pct"],100)
        self.assertEqual(result["accuracy_pct"],0)
        self.assertEqual(result["brier"],2)

    def test_mixed_confidence_ece(self):
        result=pipeline.calibration_metrics([
            {"probabilities":[.8,.1,.1],"prediction":0,"ground_truth":0},
            {"probabilities":[.8,.1,.1],"prediction":0,"ground_truth":1}],2)
        self.assertAlmostEqual(result["ece"],.3)

    def test_invalid_probability_vector_rejected(self):
        with self.assertRaises(ValueError):
            pipeline.calibration_metrics([{"probabilities":[.8,.8,0],"prediction":0,"ground_truth":0}],2)

    def test_paired_comparison_identical(self):
        result=analysis.paired_difference([0,1,0,1],[0,1,0,1],repetitions=100)
        self.assertEqual(result["difference_pp"],0)
        self.assertEqual(result["mcnemar_exact_p"],1)
        self.assertEqual(result["bootstrap95_low_pp"],0)

    def test_paired_comparison_preserves_negative_results(self):
        result=analysis.paired_difference([1]*10,[0]*10,repetitions=100)
        self.assertEqual(result["difference_pp"],-100)
        self.assertEqual(result["a_only"],10)
        self.assertEqual(result["b_only"],0)
        self.assertAlmostEqual(result["mcnemar_exact_p"],2/1024)

    def test_formal_development_and_test_slices_are_separate(self):
        manifest={"runner_snapshot":"runner.py","model":"llama3","search_seed":42,"sample_seed":20261119,
                  "validation_examples":100,"test_offset":100,"test_examples":200,"actual_call_budget":100}
        val=pipeline.command_for(manifest,Path("out"),"sst2","none","swap",True)
        test=pipeline.command_for(manifest,Path("out"),"sst2","none","swap",False)
        self.assertEqual(val[val.index("--offset")+1],"0")
        self.assertEqual(test[test.index("--offset")+1],"100")
        self.assertNotIn("--smoke",test)
        self.assertIn("--calibration-only",val)


if __name__=="__main__":
    unittest.main()
