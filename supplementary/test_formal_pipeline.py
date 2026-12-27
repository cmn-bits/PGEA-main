"""Synthetic fixtures exercise the whole audit; never saved as model results."""
import csv
import contextlib
import hashlib
import importlib.util
import json
import io
import shutil
import tempfile
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent


def module(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+".py"))
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


pipeline=module("formal_pipeline")
analysis=module("formal_analysis")


def write_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


class EndToEndTests(unittest.TestCase):
    def test_selection_and_reporting_do_not_assume_positive_results(self):
        with tempfile.TemporaryDirectory(prefix="pgea_synthetic_test_") as name:
            path=Path(name)
            dummy=path/"dummy_runner.py"
            dummy.write_text("# synthetic fixture; never executed\n")
            runner_hash=hashlib.sha256(dummy.read_bytes()).hexdigest()
            manifest={"workspace":name,"runner_snapshot":str(dummy),"runner_sha256":runner_hash,
                      "helper_sha256":{},"imported_source_sha256":{},"model":"llama3","tasks":pipeline.TASKS,
                      "validation_examples":4,"test_offset":4,"test_examples":4,"actual_call_budget":100,
                      "search_seed":42,"sample_seed":20261119}
            write_json(path/"manifest.json",manifest)
            for task in pipeline.TASKS:
                nc=4 if task=="ag_news" else 2
                for prefix,confidence in [("none",.75),("p1",.8),("p2",.9),("p3",.6)]:
                    folder=path/"validation"/(task+"_"+prefix)
                    samples=[{"sample_id":i,"text":f"synthetic validation {i}","label":int(i==3)} for i in range(4)]
                    config={"offset":0,"smoke":False,"prefix":prefix,"runner_sha256":runner_hash,
                            "labels":list(range(nc)),"dataset_sha256":"synthetic"}
                    data=[{"sample_id":i,"prediction":0,"ground_truth":int(i==3),
                           "probabilities":[confidence,1-confidence]+[0.]*(nc-1),"actual_model_calls":2} for i in range(4)]
                    write_json(folder/"config.json",config)
                    write_json(folder/"samples.json",samples)
                    write_json(folder/"COMPLETE.json",{"mode":"calibration","samples":4,"calls":8})
                    write_jsonl(folder/"calibration.jsonl",data)
                    write_jsonl(folder/"generations.jsonl",[{"sample_id":i} for i in range(4) for _ in range(2)])
            with contextlib.redirect_stdout(io.StringIO()):
                pipeline.select(path)
            selection=json.loads((path/"selected_prefix.json").read_text())
            self.assertEqual(selection["sst2"]["selected_prefix"],"p1")
            self.assertFalse(selection["sst2"]["beats_none_validation_ece"])
            shutil.copyfile(HERE/"summarize_runs.py",path/"summarize_runs.py")
            for task in pipeline.TASKS:
                nc=4 if task=="ag_news" else 2
                for v in range(4):
                    folder=path/"test"/f"{task}_v{v}"
                    prefix="none" if v in (0,2) else "p1"
                    transform="swap" if v<2 else "combined"
                    config={"protocol":"synthetic","model":"llama3","task":task,"sample_seed":20261119,
                            "offset":4,"call_budget":100,"candidates":10,"max_positions":5,"k":20,
                            "angular_threshold":.84,"temperature":.001,"precision":"float16","seed":42,
                            "prefix_stage":"prediction","index_order":"random","labels":list(range(nc)),
                            "runner_sha256":runner_hash,"dataset_sha256":"synthetic","smoke":False,
                            "calibration_only":False,"prefix":prefix,"transformation":transform}
                    samples=[{"sample_id":i,"text":f"synthetic test {i}","label":0} for i in range(4,8)]
                    data=[]
                    for i in range(4,8):
                        success=(i==4 and v in (0,2)) or (i==5 and v in (2,3))
                        data.append({"sample_id":i,"result_type":"Successful" if success else "Failed",
                                     "original_text":f"synthetic test {i}","perturbed_text":"synthetic changed",
                                     "ground_truth_output":0,"original_output":0,"perturbed_output":int(success),
                                     "candidate_evaluations":2,"actual_model_calls":4,"first_label_flip_calls":4 if success else "",
                                     "first_valid_success_calls":4 if success else "","input_tokens":40,"output_tokens":8,
                                     "seconds":1,"angular_similarity":.95,"num_words_perturbed":1})
                    write_json(folder/"config.json",config)
                    write_json(folder/"samples.json",samples)
                    write_json(folder/"COMPLETE.json",{"samples":4,"calls":16})
                    with (folder/"results.csv").open("w",newline="") as h:
                        writer=csv.DictWriter(h,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
                    write_jsonl(folder/"generations.jsonl",[{"sample_id":i,"input_tokens":10,"output_tokens":2} for i in range(4,8) for _ in range(4)])
                    write_jsonl(folder/"events.jsonl",[])
            analysis.analyze(path)
            self.assertTrue((path/"ANALYSIS_COMPLETE.json").exists())
            with (path/"formal_summary.csv").open() as h:summary=list(csv.DictReader(h))
            self.assertEqual(len(summary),12)
            with (path/"paired_contrasts.csv").open() as h:contrasts=list(csv.DictReader(h))
            self.assertTrue(all(float(r["difference_pp"])<0 for r in contrasts if r["contrast"]=="prefix_with_swap"))
            self.assertIn("无论结果正负",(path/"FINAL_REPORT.md").read_text())


if __name__=="__main__":
    unittest.main()
