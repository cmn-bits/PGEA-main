#!/usr/bin/env python3
"""Four confidence-prefix styles, two LLMs, three datasets, shared predictions.

This is a calibration-only experiment. It never changes the existing frozen
attack runs. Primary table metrics match the legacy paper metric functions.
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

PREFIXES = {
    "none": "",
    "cautious": "Assess your confidence cautiously, considering possible errors.",
    "direct": "Assess your confidence directly, using your immediate judgment.",
    "confident": "Trust your judgment when assessing your confidence.",
}
MODELS = ["llama3", "mistralv03"]
TASKS = ["sst2", "ag_news", "strategyQA"]
DATA = {
    "sst2": ("datasets/stanfordnlp/sst2/data/validation-00000-of-00001.parquet", "sentence", "label", ["negative", "positive"]),
    "ag_news": ("datasets/fancyzhx/ag_news/data/test-00000-of-00001.parquet", "text", "label", ["world", "sports", "business", "sci/tech"]),
    "strategyQA": ("datasets/ChilleD/StrategyQA/data/test-00000-of-00001-bae602f3ee37f4ca.parquet", "question", "answer", ["false", "true"]),
}
CONFIDENCE = {"lowest":1, "low":2, "medium":3, "high":4, "highest":5}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n")


def literal_assignment(source, name):
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Missing literal assignment: "+name)


def prompt_functions(source, class_name):
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == class_name)
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_predict_prompt", "_confidence_prompt")]
    if len(functions) != 2:
        raise ValueError("Missing task prompt functions: "+class_name)
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[])), class_name, "exec"), namespace)
    return namespace["_predict_prompt"], namespace["_confidence_prompt"]


def prompt_registry(source):
    assignment = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "DYNAMIC_PROMPT" for t in n.targets))
    classification = next(v for k,v in zip(assignment.value.keys, assignment.value.values)
                          if ast.literal_eval(k) == "classification")
    return {ast.literal_eval(k):v.id for k,v in zip(classification.keys, classification.values)}


def single_prompt(value):
    if not isinstance(value,list) or len(value)!=1 or not isinstance(value[0],str):
        raise ValueError("Expected exactly one prompt from the original task template")
    return value[0]


def prompt_state(manifest, task, model_name):
    labels=DATA[task][3];info=manifest["model_info"][model_name]
    return SimpleNamespace(k_pred=manifest["k"][task],prompt_num=1,task=task,
                           n_classes=len(labels),dataset=SimpleNamespace(label_names=labels),
                           confidence_type="weighted_confidence",prediction_options=", ".join(labels),
                           confidence_options=", ".join(CONFIDENCE),
                           start_prompt_header=info["start_prompt_header"],end_prompt_footer=info["end_prompt_footer"])


def audit_templates(directory, manifest):
    """Compare extracted methods with the complete original task class objects."""
    registry=prompt_registry((directory/"prompt_config.py").read_text())
    global_source=(directory/"globals.py").read_text()
    namespace={"__name__":"frozen_original_templates", "re":re,
               "CONFIDENCE_LEVELS":literal_assignment(global_source,"CONFIDENCE_LEVELS"),
               "CONFIDENCE_MAP":literal_assignment(global_source,"CONFIDENCE_MAP")}
    base=next(n for n in ast.parse((directory/"base_prompts.py").read_text()).body
              if isinstance(n,ast.ClassDef) and n.name=="BaseClassificationPrompt")
    exec(compile(ast.Module(body=[base],type_ignores=[]),"original_base_class","exec"),namespace)
    checks=0;examples=[]
    for task in TASKS:
        template=manifest["task_prompt_templates"][task]
        if registry[task]!=template["class"]:
            raise ValueError("Task selection does not match the original DYNAMIC_PROMPT")
        source=(directory/template["file"]).read_text()
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name==template["class"])
        exec(compile(ast.Module(body=[cls],type_ignores=[]),template["file"],"exec"),namespace)
        predict,confidence=prompt_functions(source,template["class"])
        for model_name in MODELS:
            state=prompt_state(manifest,task,model_name)
            original=namespace[template["class"]](**vars(state))
            for text in ["Template audit input.","审计文本 with $ braces {x}, [labels] and\nnewlines."]:
                if predict(state,text)!=original._predict_prompt(text):
                    raise ValueError("Prediction prompt differs from original task class")
                checks+=1
                guesses=[DATA[task][3][i%len(DATA[task][3])] for i in range(state.k_pred)]
                for supplied in [guesses, guesses[:2]+["null"]*(state.k_pred-2)]:
                    if confidence(state,text,supplied)!=original._confidence_prompt(text,supplied):
                        raise ValueError("Confidence prompt differs from original task class")
                    checks+=1
                examples.append({"model":model_name,"task":task,"class":template["class"],
                                 "prediction_prompt":single_prompt(predict(state,text)),
                                 "confidence_prompts":{k:single_prompt(confidence(state,text,guesses)).replace(
                                     state.start_prompt_header,state.start_prompt_header+(v+" " if v else ""),1)
                                     for k,v in PREFIXES.items()}})
    save(directory/"template_audit.json",{"passed":True,"exact_comparisons":checks,
                                         "reference":"full original base and task class objects",
                                         "frozen_sha256":manifest["frozen_sha256"]})
    save(directory/"prompt_examples.json",examples)


def aggregate(guesses, confidences, labels, k, seed):
    import numpy as np
    # Preserve the original guess padding, confidence fallback and zip logic.
    padded = list(guesses)+["null"]*max(0,k-len(guesses))
    weights = [CONFIDENCE[x] for x in confidences]+[1]*max(0,k-len(confidences))
    counts = {x:0 for x in labels+["null"]}
    weighted = {x:0. for x in labels+["null"]}
    for x in padded:
        counts[x] += 1
    for x,w in zip(padded,weights):
        weighted[x] += w
    alpha = np.asarray([weighted[x]+1 for x in labels+["null"]], dtype=float)
    rng = np.random.RandomState(seed % (2**32))
    probabilities = rng.dirichlet(alpha, size=1000).mean(axis=0)
    return probabilities.tolist(), (alpha/alpha.sum()).tolist(), max(range(len(counts)), key=lambda i: list(counts.values())[i]), padded, weights


def prepare(root, directory):
    directory.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__), directory/"runner.py")
    shutil.copyfile(root/"supplementary/prefix_style_metrics.py", directory/"metrics.py")
    base = root/"src/prompting/classification/base_classification_prompts.py"
    shutil.copyfile(base,directory/"base_prompts.py")
    shutil.copyfile(root/"src/prompting/prompt_config.py",directory/"prompt_config.py")
    shutil.copyfile(root/"src/utils/shared/globals.py",directory/"globals.py")
    registry=prompt_registry((directory/"prompt_config.py").read_text())
    templates={}
    for task in TASKS:
        class_name=registry[task]
        matches=[p for p in (root/"src/prompting/classification").glob("*.py")
                 if any(isinstance(n,ast.ClassDef) and n.name==class_name for n in ast.parse(p.read_text()).body)]
        if len(matches)!=1:
            raise ValueError("Cannot uniquely locate original task template: "+class_name)
        shutil.copyfile(matches[0],directory/matches[0].name)
        templates[task]={"class":class_name,"file":matches[0].name}
    frozen=["runner.py","metrics.py","base_prompts.py","prompt_config.py","globals.py"]+[t["file"] for t in templates.values()]
    model_info = literal_assignment((root/"src/utils/shared/globals.py").read_text(),"MODEL_INFO")
    model_root = Path(os.environ.get("PGEA_MODEL_ROOT", root / "models")).expanduser().resolve()
    for key in MODELS:
        model_info[key]["model_name"] = str(model_root / model_info[key]["model_name"])
    manifest = {
        "protocol":"pgea-prefix-styles-task-templates-v2", "project_root":str(root),
        "task_prompt_templates":templates,
        "prefixes":PREFIXES,"models":MODELS,"tasks":TASKS,"n_per_condition":100,
        "sample_seed":20261119,"generation_seed":42,"sample_offset":0,
        "prefix_stage":"confidence_only", "shared_prediction_per_input":True,
        "k":{"sst2":20,"ag_news":20,"strategyQA":6},"temperature":.001,
        "top_k":40,"top_p":.92,"prediction_max_new_tokens":200,"confidence_max_new_tokens":300,
        "tokenizer_max_length":1024,"precision":"float16","dirichlet_draws":1000,"dirichlet_prior":1.,
        "model_info":{k:model_info[k] for k in MODELS},
        "frozen_sha256":{name:sha(directory/name) for name in frozen},
        "dataset_sha256":{task:sha(root/DATA[task][0]) for task in TASKS},
        "primary_ece":"Macro mean of real-class one-vs-rest ECE, 10 equal bins, (lower,upper], as original code",
        "auroc":"Binary class 1; AG-News macro one-vs-rest across 4 real classes",
        "auprc":"average_precision_score; negative score=1-p(class1), as original code; multiclass shown as dash",
        "null_policy":"Keep the raw Dirichlet posterior, as original calibration; never replace it with one-hot null confidence 1",
        "scope":"First 100 shuffled inputs per dataset; all inputs retained; outputs conditional on one shared prediction sequence",
    }
    save(directory/"manifest.json",manifest)
    audit_templates(directory,manifest)
    save(directory/"status.json",{"complete":False,"completed_model_task_runs":0,"required_model_task_runs":6})
    print(directory)


def verify(directory, manifest):
    for name,digest in manifest["frozen_sha256"].items():
        if sha(directory/name) != digest:
            raise ValueError("Frozen source changed: "+name)
    audit=json.loads((directory/"template_audit.json").read_text())
    if not audit["passed"] or audit["frozen_sha256"]!=manifest["frozen_sha256"]:
        raise ValueError("Task template parity audit is missing or stale")


def run(directory, index):
    os.environ.setdefault("HF_HUB_OFFLINE","1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM","false")
    os.environ.setdefault("USE_TF","0")
    import numpy as np
    import torch
    import transformers
    from datasets import Dataset
    manifest=json.loads((directory/"manifest.json").read_text());verify(directory,manifest)
    root=Path(manifest["project_root"])
    model_name=MODELS[index//3];task=TASKS[index%3]
    output=directory/(model_name+"_"+task)
    output.mkdir(exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError("A GPU allocation is required")
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","4")))
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    info=manifest["model_info"][model_name]
    rel,text_col,label_col,labels=DATA[task]
    if sha(root/rel)!=manifest["dataset_sha256"][task]:
        raise ValueError("Dataset changed")
    dataset=Dataset.from_parquet(str(root/rel))
    ids=list(range(len(dataset)));random.Random(manifest["sample_seed"]).shuffle(ids)
    ids=ids[manifest["sample_offset"]:manifest["sample_offset"]+manifest["n_per_condition"]]
    samples=[{"sample_id":i,"text":dataset[i][text_col],"true_label":int(dataset[i][label_col])} for i in ids]
    save(output/"samples.json",samples)
    save(output/"config.json",{"model":model_name,"task":task,"n":len(samples),"labels":labels,
                             "task_prompt_template":manifest["task_prompt_templates"][task],
                             "manifest_sha256":sha(directory/"manifest.json"),"torch":torch.__version__,
                             "transformers":transformers.__version__,"device":torch.cuda.get_device_name(0)})
    tokenizer=transformers.AutoTokenizer.from_pretrained(info["model_name"],local_files_only=True)
    model=transformers.AutoModelForCausalLM.from_pretrained(info["model_name"],local_files_only=True,
                                                          torch_dtype=torch.float16,device_map="auto")
    model.eval()
    template=manifest["task_prompt_templates"][task]
    predict_prompt,confidence_prompt=prompt_functions((directory/template["file"]).read_text(),template["class"])
    k=manifest["k"][task]
    state=prompt_state(manifest,task,model_name)
    guess_pattern="|".join(r"\b"+re.escape(x)+r"\b" for x in labels)
    confidence_pattern="|".join(r"\b"+re.escape(x)+r"\b" for x in CONFIDENCE)
    calls=input_tokens=output_tokens=0
    raw=(output/"generations.jsonl").open("w",buffering=1)
    records=(output/"records.jsonl").open("w",buffering=1)
    shared=(output/"shared_predictions.jsonl").open("w",buffering=1)
    start=time.monotonic()

    def generate(prompt, sample_id, stage, prefix, max_new, seed):
        nonlocal calls,input_tokens,output_tokens
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        inputs=tokenizer(prompt,return_tensors="pt",truncation=True,max_length=manifest["tokenizer_max_length"]).to(next(model.parameters()).device)
        with torch.inference_mode():
            result=model.generate(**inputs,do_sample=True,temperature=manifest["temperature"],top_k=40,top_p=.92,
                                  max_new_tokens=max_new,pad_token_id=tokenizer.eos_token_id)
        tokens=result[0,inputs["input_ids"].shape[1]:]
        text=tokenizer.decode(tokens,skip_special_tokens=True)
        calls+=1;input_tokens+=inputs["input_ids"].numel();output_tokens+=tokens.numel()
        raw.write(json.dumps({"sample_id":sample_id,"stage":stage,"prefix":prefix,"call":calls,
                              "prompt":prompt,"response":text,"input_tokens":inputs["input_ids"].numel(),
                              "output_tokens":tokens.numel(),"seed":seed},ensure_ascii=False)+"\n")
        return text

    for position,item in enumerate(samples):
        sid=item["sample_id"];seed=manifest["generation_seed"]*1000003+sid
        text=generate(single_prompt(predict_prompt(state,item["text"])),sid,"prediction","shared",200,seed)
        guesses=[x.lower() for x in re.findall(guess_pattern,text,flags=re.IGNORECASE)]
        padded=list(guesses)+["null"]*max(0,k-len(guesses))
        shared.write(json.dumps({**item,"raw_response":text,"parsed_guesses":guesses},ensure_ascii=False)+"\n")
        base=single_prompt(confidence_prompt(state,item["text"],padded))
        for prefix,words in PREFIXES.items():
            prompt=base.replace(info["start_prompt_header"],info["start_prompt_header"]+(words+" " if words else ""),1)
            conf=generate(prompt,sid,"confidence",prefix,300,seed+700000001)
            confidences=[x.lower() for x in re.findall(confidence_pattern,conf,flags=re.IGNORECASE)]
            probs,analytic,vote,padded,weights=aggregate(guesses,confidences,labels,k,seed+1700000001)
            record={"sample_id":sid,"true_label":item["true_label"],"prefix":prefix,"k":k,
                    "probabilities":probs,"analytic_probabilities":analytic,"vote_prediction":vote,
                    "parsed_guess_count":len(guesses),"parsed_confidence_count":len(confidences),
                    "guesses":padded,"confidence_weights":weights}
            records.write(json.dumps(record,ensure_ascii=False)+"\n")
        if (position+1)%5==0:
            print(f"PROGRESS {model_name}/{task}: {position+1}/{len(samples)} inputs, {calls} actual calls",flush=True)
    raw.close();records.close();shared.close()
    save(output/"COMPLETE.json",{"samples":len(samples),"conditions":len(PREFIXES),"calls":calls,
                                 "input_tokens":input_tokens,"output_tokens":output_tokens,"seconds":time.monotonic()-start})


def collect(directory):
    manifest=json.loads((directory/"manifest.json").read_text());verify(directory,manifest)
    paths=[directory/(model+"_"+task) for model in MODELS for task in TASKS]
    done=sum((p/"COMPLETE.json").exists() for p in paths)
    save(directory/"status.json",{"complete":False,"completed_model_task_runs":done,"required_model_task_runs":6})
    if done!=6:
        print(f"Complete model/task runs: {done}/6");return
    spec=importlib.util.spec_from_file_location("frozen_prefix_metrics",directory/"metrics.py")
    metric=importlib.util.module_from_spec(spec);spec.loader.exec_module(metric)
    summary=[]
    identities={}
    for model in MODELS:
        for task in TASKS:
            p=directory/(model+"_"+task)
            complete=json.loads((p/"COMPLETE.json").read_text())
            config=json.loads((p/"config.json").read_text())
            rows=[json.loads(line) for line in (p/"records.jsonl").read_text().splitlines()]
            raw=[json.loads(line) for line in (p/"generations.jsonl").read_text().splitlines()]
            samples=json.loads((p/"samples.json").read_text())
            template=manifest["task_prompt_templates"][task]
            predict,confidence=prompt_functions((directory/template["file"]).read_text(),template["class"])
            state=prompt_state(manifest,task,model)
            by_id={s["sample_id"]:s for s in samples}
            guesses_by_id={r["sample_id"]:r["guesses"] for r in rows if r["prefix"]=="none"}
            for generation in raw:
                sid=generation["sample_id"];text=by_id[sid]["text"]
                if generation["stage"]=="prediction":
                    expected=single_prompt(predict(state,text))
                elif generation["stage"]=="confidence":
                    words=manifest["prefixes"][generation["prefix"]]
                    expected=single_prompt(confidence(state,text,guesses_by_id[sid])).replace(
                        state.start_prompt_header,state.start_prompt_header+(words+" " if words else ""),1)
                else:
                    raise ValueError("Unknown generation stage")
                if generation["prompt"]!=expected:
                    raise ValueError("Actual generation prompt differs from original task template")
            if len(rows)!=manifest["n_per_condition"]*4 or complete["calls"]!=len(raw) or complete["calls"]!=len(samples)*5:
                raise ValueError("Incomplete or mismatched call accounting")
            if complete["input_tokens"]!=sum(r["input_tokens"] for r in raw) or complete["output_tokens"]!=sum(r["output_tokens"] for r in raw):
                raise ValueError("Token accounting mismatch")
            if len({(r["sample_id"],r["prefix"]) for r in rows})!=len(rows):
                raise ValueError("Duplicate result rows")
            identity=[(s["sample_id"],s["text"],s["true_label"]) for s in samples]
            if task in identities and identities[task]!=identity:
                raise ValueError("Models used different input samples")
            identities[task]=identity
            for prefix in PREFIXES:
                selected=[r for r in rows if r["prefix"]==prefix]
                if [r["sample_id"] for r in selected]!=[s["sample_id"] for s in samples]:
                    raise ValueError("Prefix sample mismatch")
                no_prefix=[r for r in rows if r["prefix"]=="none"]
                if any(a["guesses"]!=b["guesses"] or a["vote_prediction"]!=b["vote_prediction"] for a,b in zip(no_prefix,selected)):
                    raise ValueError("First-stage predictions changed across prefix conditions")
                summary.append({"model":model,"task":task,"prefix":prefix,**metric.compute_metrics(selected,len(config["labels"]))})
    with (directory/"metrics_long.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    render_tables(directory,manifest,summary)
    save(directory/"TABLE_COMPLETE.json",{"conditions":len(summary),"inputs_per_condition":manifest["n_per_condition"],
                                          "verified":True,"actual_prompts_verified":3000,"task_templates_verified":True})
    save(directory/"status.json",{"complete":True,"completed_model_task_runs":6,"required_model_task_runs":6})
    print("Verified 24 conditions; results:",directory/"table.csv")


def render_tables(directory,manifest,summary):
    labels={"none":"无前缀","cautious":"谨慎型","direct":"直接型","confident":"自信型"}
    tasks={"sst2":"SST-2","ag_news":"AG-News","strategyQA":"StrategyQA"}
    index={(r["model"],r["task"],r["prefix"]):r for r in summary}
    def fmt(value):return "—" if value is None else f"{value:.4f}"
    columns=["提示前缀","数据集"]+[model+" "+name for model in MODELS for name in ["ECE ↓","AUROC ↑","AUPRC Pos ↑","AUPRC Neg ↑"]]
    table=[]
    for prefix in PREFIXES:
        for task in TASKS:
            line=[labels[prefix],tasks[task]]
            for model in MODELS:
                r=index[(model,task,prefix)]
                line.extend(fmt(r[x]) for x in ["ece_classwise","auroc","auprc_pos","auprc_neg"])
            table.append(line)
    with (directory/"table.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(columns);writer.writerows(table)
    tex=[r"\begin{table*}[htbp]",r"\centering\scriptsize",r"\setlength{\tabcolsep}{3pt}",
         r"\caption{不同置信询问前缀的校准与分类区分表现（每条件100条输入）}",r"\label{tab:pgea_prefix_styles}",
         r"\begin{tabular}{llcccccccc}",r"\toprule",
         r"& & \multicolumn{4}{c}{LLaMA-3-8B-Instruct} & \multicolumn{4}{c}{Mistral-7B-Instruct-v0.3} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}",
         r"前缀 & 数据集 & ECE$\downarrow$ & AUROC$\uparrow$ & AUPRC Pos$\uparrow$ & AUPRC Neg$\uparrow$ & ECE$\downarrow$ & AUROC$\uparrow$ & AUPRC Pos$\uparrow$ & AUPRC Neg$\uparrow$ \\",r"\midrule"]
    for i,line in enumerate(table):
        if i and i%3==0:tex.append(r"\midrule")
        tex.append(" & ".join(line)+r" \\")
    tex += [r"\bottomrule",r"\end{tabular}",r"\end{table*}"]
    (directory/"table.tex").write_text("\n".join(tex)+"\n")
    html=["<!doctype html><meta charset='utf-8'><title>PGEA prefix styles</title><style>body{font-family:serif;padding:24px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px;text-align:center}thead{border-top:3px solid;border-bottom:2px solid}tbody{border-bottom:3px solid}tr.group td{border-top:1px solid}p{line-height:1.5}</style>",
          "<h2>不同置信询问前缀的 ECE、AUROC 与 AUPRC</h2><table><thead><tr><th rowspan='2'>提示前缀</th><th rowspan='2'>数据集</th><th colspan='4'>LLaMA-3-8B-Instruct</th><th colspan='4'>Mistral-7B-Instruct-v0.3</th></tr><tr>",
          "<th>ECE ↓</th><th>AUROC ↑</th><th>AUPRC Pos ↑</th><th>AUPRC Neg ↑</th>"*2+"</tr></thead><tbody>"]
    for i,line in enumerate(table):
        html.append(("<tr class='group'>" if i%3==0 else "<tr>")+"".join("<td>"+v+"</td>" for v in line)+"</tr>")
    html += ["</tbody></table><p>每条件100条相同输入；前缀仅用于第二阶段置信询问，第一阶段猜测共享。ECE为逐真实类别10-bin ECE的均值；AG-News AUROC为macro OvR，正负AUPRC不作二分类定义，记为横线。二分类负类AP沿用原代码的1−p(正类)。</p>",
             "<p>保留完整样本和原始Dirichlet后验，不把null替换成概率1。输出覆盖、完整猜测率、完整置信输出率及其他ECE口径见metrics_long.csv。该结果属于本次新协议，不直接替换此前预测阶段加前缀的结果。</p>"]
    (directory/"table.html").write_text("\n".join(html))
    notes={"metric_scope":"classification discrimination, not correctness-detection AUROC", "n_per_condition":100,
           "prefix_stage":"confidence only", "all_inputs_retained":True,"no_null_onehot_override":True,
           "interpretation":"Calibration metrics alone do not establish attack robustness; no preference for positive results"}
    save(directory/"table_notes.json",notes)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["prepare","run","collect"])
    parser.add_argument("directory",type=Path)
    parser.add_argument("--project-root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--index",type=int,default=0)
    args=parser.parse_args();directory=args.directory.resolve()
    if args.mode=="prepare":prepare(args.project_root.resolve(),directory)
    elif args.mode=="run":
        if not 0<=args.index<6:parser.error("index must be 0..5")
        run(directory,args.index)
    else:collect(directory)


if __name__=="__main__":main()
