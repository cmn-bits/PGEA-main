#!/usr/bin/env python3
"""Supplementary PGEA protocol v1: isolated, instrumented, one sample at a time.

Historical code and outputs are left intact. Metadata, raw generations, candidate
events and final results are separate files. A smoke run is NOT a thesis result.
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PREFIXES = {
    "none": "",
    "p1": "Please conduct a comprehensive analysis before answering to ensure the accuracy of the response. ",
    "p2": "It is recommended to consider this issue from multiple perspectives to provide the most reliable answer. ",
    "p3": "Before responding, please carefully verify the relevant information to provide the most authoritative answer. ",
}
DATA = {
    "sst2": ("datasets/stanfordnlp/sst2/data/validation-00000-of-00001.parquet", "sentence", "label", ["negative", "positive"]),
    "ag_news": ("datasets/fancyzhx/ag_news/data/test-00000-of-00001.parquet", "text", "label", ["world", "sports", "business", "sci/tech"]),
    "strategyQA": ("datasets/ChilleD/StrategyQA/data/test-00000-of-00001-bae602f3ee37f4ca.parquet", "question", "answer", ["false", "true"]),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["llama3", "mistralv03"], default="llama3")
    p.add_argument("--task", choices=DATA, default="sst2")
    p.add_argument("--transformation", choices=["swap", "merge", "combined"], default="combined")
    p.add_argument("--prefix", choices=PREFIXES, default="none")
    p.add_argument("--prefix-stage", choices=["prediction", "confidence", "both"], default="prediction")
    p.add_argument("--index-order", choices=["random", "delete"], default="random")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-seed", type=int, default=20261119)
    p.add_argument("--examples", type=int, default=500)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--call-budget", type=int, default=100)
    p.add_argument("--candidates", type=int, default=10)
    p.add_argument("--max-positions", type=int, default=5)
    p.add_argument("--k", type=int)
    p.add_argument("--angular-threshold", type=float, default=1 - .5 / math.pi)
    p.add_argument("--temperature", type=float, default=.001)
    p.add_argument("--precision", choices=["float16", "float32"], default="float16")
    p.add_argument("--masked-lm", default=str(
        Path(os.environ.get("PGEA_MODEL_ROOT", ROOT / "models")).expanduser().resolve() / "google-bert/bert-base-uncased"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--smoke", action="store_true", help="Mark metadata as pipeline validation only")
    p.add_argument("--calibration-only", action="store_true", help="Evaluate clean inputs only, without constructing attack transformations")
    p.add_argument("--dry-run", action="store_true", help="Validate arguments and print config without heavy imports")
    args = p.parse_args(argv)
    if min(args.examples, args.candidates, args.max_positions) < 1 or args.offset < 0:
        p.error("examples, candidates and max-positions must be positive; offset nonnegative")
    if args.call_budget < 2 or not 0 <= args.angular_threshold <= 1:
        p.error("call-budget must be >= 2; angular-threshold must be in [0, 1]")
    if args.k is None:
        args.k = 6 if args.task == "strategyQA" else 20
    if args.k < 1 or args.temperature < 0:
        p.error("k must be positive and temperature nonnegative")
    return args


def main():
    args = parse_args()
    config = {**vars(args), "output": str(args.output.resolve()), "protocol": "pgea-supplement-v1"}
    if args.dry_run:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return
    # A unique directory prevents accidental mixing of variants or reruns.
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).read_bytes()
    (args.output / "runner_source.py").write_bytes(source)
    config["runner_sha256"] = hashlib.sha256(source).hexdigest()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    import numpy as np
    import torch
    import textattack
    import transformers
    from datasets import Dataset
    from textattack import Attack
    from textattack.goal_functions import UntargetedClassification
    from textattack.goal_function_results import GoalFunctionResultStatus
    from textattack.models.wrappers import ModelWrapper
    from textattack.search_methods import SearchMethod
    from textattack.transformations import CompositeTransformation, WordSwapEmbedding, WordMergeMaskedLM
    from textattack.constraints.pre_transformation import RepeatModification, StopwordModification
    from textattack.constraints.semantics import WordEmbeddingDistance
    from textattack.constraints.grammaticality import PartOfSpeech
    from src.custom_constraints.sentence_encoders import UniversalSentenceEncoder
    from src.inference.step2_k_pred_avgpro import Step2KPredAvgpro
    from src.prompting.classification.base_classification_prompts import BaseClassificationPrompt
    from src.utils.shared.globals import MODEL_INFO, CONFIDENCE_LEVELS, CONFIDENCE_MAP
    from src.utils.shared.misc import set_stopwords

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("This runner requires a CUDA GPU.")
    logger = logging.getLogger("pgea-supplement")
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.FileHandler(args.output / "inference.log"))
    events_file = (args.output / "events.jsonl").open("w", buffering=1)
    raw_file = (args.output / "generations.jsonl").open("w", buffering=1)
    sample_context = {"sample_id": None}

    def emit(handle, event):
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    rel, text_col, label_col, labels = DATA[args.task]
    data_path = ROOT / rel
    dataset = Dataset.from_parquet(str(data_path))
    indices = list(range(len(dataset)))
    random.Random(args.sample_seed).shuffle(indices)
    chosen = indices[args.offset:args.offset + args.examples]
    if len(chosen) != args.examples:
        raise ValueError("Requested sample slice exceeds available data")
    manifest = [{"sample_id": i, "text": dataset[i][text_col], "label": int(dataset[i][label_col])} for i in chosen]
    (args.output / "samples.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    model_info = MODEL_INFO[args.model]
    config.update({"model_path": model_info["model_name"], "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
                   "torch_version": torch.__version__, "transformers_version": transformers.__version__,
                   "cuda_device": torch.cuda.get_device_name(0), "labels": labels})
    (args.output / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_info["model_name"], local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_info["model_name"], local_files_only=True, torch_dtype=getattr(torch, args.precision), device_map="auto")
    model.eval()

    class MeteredWrapper(ModelWrapper):
        def __init__(self):
            self.model, self.tokenizer = model, tokenizer
            self.calls = self.input_tokens = self.output_tokens = 0
            self.general_tokenizer_encoding_args = {"return_tensors": "pt", "truncation": True, "max_length": 1024}
            self.general_generate_args = {"max_new_tokens": 200}

        def __call__(self, prompt):
            inputs = tokenizer(prompt, **self.general_tokenizer_encoding_args).to(next(model.parameters()).device)
            kwargs = {"max_new_tokens": self.general_generate_args["max_new_tokens"], "pad_token_id": tokenizer.eos_token_id,
                      "do_sample": args.temperature > 0}
            if args.temperature > 0:
                kwargs.update(temperature=args.temperature, top_k=40, top_p=.92)
            with torch.inference_mode():
                outputs = model.generate(**inputs, **kwargs)
            generated = outputs[0, inputs["input_ids"].shape[1]:]
            response = tokenizer.decode(generated, skip_special_tokens=True)
            self.calls += 1
            self.input_tokens += inputs["input_ids"].numel()
            self.output_tokens += generated.numel()
            emit(raw_file, {"sample_id": sample_context["sample_id"], "call": self.calls,
                            "input_tokens": inputs["input_ids"].numel(), "output_tokens": generated.numel(),
                            "prompt": prompt, "response": response})
            return [response]

    wrapper = MeteredWrapper()
    settings = dict(task=args.task, task_structure="classification", model=wrapper, model_type=args.model,
                    n_classes=len(labels), dataset=SimpleNamespace(label_names=labels), k_pred=args.k,
                    prompt_num=1, confidence_type="weighted_confidence", temperature=args.temperature,
                    start_prompt_header=model_info["start_prompt_header"], end_prompt_footer=model_info["end_prompt_footer"],
                    confidence_type_dict=CONFIDENCE_LEVELS["weighted_confidence"],
                    confidence_map_dict=CONFIDENCE_MAP["weighted_confidence"],
                    pgea_logger=logger, ternary_plot=False, test_folder=str(args.output))

    class SupplementPrompt(BaseClassificationPrompt):
        def _predict_prompt(self, text):
            prefix = PREFIXES[args.prefix] if args.prefix_stage in ("prediction", "both") else ""
            base = super()._predict_prompt(text)
            return [base.replace(self.start_prompt_header, self.start_prompt_header + prefix, 1)]

        def _confidence_prompt(self, text, guesses):
            prefix = PREFIXES[args.prefix] if args.prefix_stage in ("confidence", "both") else ""
            base = super()._confidence_prompt(text, guesses)
            return [base.replace(self.start_prompt_header, self.start_prompt_header + prefix, 1)]

    predictor = Step2KPredAvgpro(**settings)
    predictor.prompt_class = SupplementPrompt(**settings)
    # Bounds on the actual angular similarity; no implicit threshold conversion.
    use = UniversalSentenceEncoder(threshold=args.angular_threshold, metric="angular", compare_against_original=True)

    def infer_text(text):
        raw = predictor.add_prompt_and_call_model(text)
        standardized = predictor.standarize_output(raw[0])
        _, probs, _, _ = predictor.aggregate_output(standardized)
        if predictor.prompt_class._predictor_decision() == "null":
            probs = np.zeros(len(labels) + 1)
            probs[-1] = 1
        return torch.tensor(probs, dtype=torch.float32), standardized

    def reset_sample(item):
        sample_seed = args.seed * 1000003 + item["sample_id"]
        random.seed(sample_seed)
        np.random.seed(sample_seed % (2**32))
        torch.manual_seed(sample_seed)
        torch.cuda.manual_seed_all(sample_seed)
        sample_context["sample_id"] = item["sample_id"]

    if args.calibration_only:
        with (args.output / "calibration.jsonl").open("w", buffering=1) as handle:
            for item in manifest:
                reset_sample(item)
                before = wrapper.calls
                output, standardized = infer_text(item["text"])
                emit(handle, {"sample_id": item["sample_id"], "ground_truth": item["label"],
                              "prediction": int(output.argmax()), "probabilities": output.tolist(),
                              "actual_model_calls": wrapper.calls-before,
                              "parsed_predictions": standardized["predictions"],
                              "confidence_weights": standardized["confidences"]})
                print(f"CALIBRATION_DONE id={item['sample_id']} calls={wrapper.calls-before}", flush=True)
        events_file.close()
        raw_file.close()
        (args.output / "COMPLETE.json").write_text(json.dumps({"samples": len(manifest), "smoke": args.smoke,
                                                               "calls": wrapper.calls, "mode": "calibration"})+"\n")
        return

    class MeteredGoal(UntargetedClassification):
        def __init__(self):
            super().__init__(wrapper, query_budget=float("inf"))
            self.sample_start_calls = 0
            self.first_success_calls = None

        def init_attack_example(self, attacked_text, ground_truth_output):
            self.sample_start_calls = wrapper.calls
            self.first_success_calls = None
            self.clear_cache()
            return super().init_attack_example(attacked_text, ground_truth_output)

        def _is_goal_complete(self, output, _):
            pred = int(output.argmax())
            return pred < len(labels) and pred != self.ground_truth_output

        def _should_skip(self, output, _):
            return int(output.argmax()) != self.ground_truth_output

        def get_results(self, texts, check_skip=False):
            remaining = args.call_budget - (wrapper.calls - self.sample_start_calls)
            # One candidate requires two generations; cached requests may cost less.
            texts = texts[:max(0, remaining // 2)]
            results, _ = super().get_results(texts, check_skip=check_skip)
            return results, wrapper.calls - self.sample_start_calls >= args.call_budget - 1

        def _call_model_uncached(self, texts):
            outputs = []
            for attacked in texts:
                output, standardized = infer_text(attacked.tokenizer_input)
                success = int(output.argmax()) < len(labels) and int(output.argmax()) != self.ground_truth_output
                used = wrapper.calls - self.sample_start_calls
                if success and self.first_success_calls is None:
                    self.first_success_calls = used
                emit(events_file, {"sample_id": sample_context["sample_id"], "text": attacked.text,
                                   "record_type": "candidate",
                                   "transformation_type": type(attacked.attack_attrs.get("last_transformation")).__name__,
                                   "calls_used": used, "probabilities": output.tolist(),
                                   "ground_truth": self.ground_truth_output, "label_flip": success,
                                   "parsed_predictions": standardized["predictions"], "confidence_weights": standardized["confidences"]})
                outputs.append(output)
            return torch.stack(outputs) if outputs else torch.empty((0, len(labels) + 1))

    class SupplementSearch(SearchMethod):
        def perform_search(self, initial):
            _, positions = self.get_indices_to_order(initial.attacked_text)
            positions = sorted(positions)
            over = False
            if args.index_order == "delete":
                ranked, over = self.get_goal_results([initial.attacked_text.delete_word_at_index(i) for i in positions])
                positions = [p for _, p in sorted(zip([r.score for r in ranked], positions), reverse=True)]
            else:
                random.shuffle(positions)
            current = initial
            best_success = None
            best_similarity = -1
            for position in positions[:args.max_positions]:
                if over:
                    break
                if position >= len(current.attacked_text.words):
                    continue
                candidates = self.get_transformations(current.attacked_text, original_text=initial.attacked_text, indices_to_modify=[position])
                proposed_types = dict(Counter(type(c.attack_attrs.get("last_transformation")).__name__ for c in candidates))
                candidates = sorted(
                    [c for c in candidates if use.get_sim_score(initial.attacked_text.text, c.text) >= args.angular_threshold],
                    key=lambda c: c.text)
                emit(events_file, {"record_type": "candidate_pool", "sample_id": sample_context["sample_id"],
                                   "position": int(position), "proposed_by_type": proposed_types,
                                   "passed_sentence_filter_by_type": dict(Counter(type(c.attack_attrs.get("last_transformation")).__name__ for c in candidates))})
                results, over = self.get_goal_results(candidates)
                results = [r for r in results if r.output < len(labels)]
                results.sort(key=lambda r: -r.score)
                if not results or results[0].score <= current.score:
                    continue
                current = results[0]
                if current.goal_status == GoalFunctionResultStatus.SUCCEEDED:
                    similarity = use.get_sim_score(initial.attacked_text.text, current.attacked_text.text)
                    if similarity > best_similarity:
                        best_success, best_similarity = current, similarity
            return best_success or current

        @property
        def is_black_box(self):
            return True

    transforms = []
    if args.transformation in ("swap", "combined"):
        transforms.append(WordSwapEmbedding(max_candidates=args.candidates))
    if args.transformation in ("merge", "combined"):
        transforms.append(WordMergeMaskedLM(masked_language_model=args.masked_lm, max_candidates=args.candidates))
    transform = transforms[0] if len(transforms) == 1 else CompositeTransformation(transforms)
    constraints = [RepeatModification(), StopwordModification(stopwords=set_stopwords(SimpleNamespace(pgea_logger=logger))),
                   WordEmbeddingDistance(min_cos_sim=.5), PartOfSpeech(allow_verb_noun_swap=args.task != "strategyQA")]
    if args.task == "strategyQA":
        from src.custom_constraints.swap_constraints import NoNounConstraint
        constraints.append(NoNounConstraint())
    goal = MeteredGoal()
    attack = Attack(goal, constraints, transform, SupplementSearch())
    fields = ["sample_id", "result_type", "original_text", "perturbed_text", "ground_truth_output", "original_output",
              "perturbed_output", "candidate_evaluations", "actual_model_calls", "first_label_flip_calls",
              "first_valid_success_calls", "input_tokens", "output_tokens", "seconds", "angular_similarity", "num_words_perturbed"]
    with (args.output / "results.csv").open("w", newline="", buffering=1) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in manifest:
            # Per-sample RNG reset prevents earlier search lengths changing later samples.
            reset_sample(item)
            c0, ti0, to0 = wrapper.calls, wrapper.input_tokens, wrapper.output_tokens
            start = time.monotonic()
            result = attack.attack(item["text"], item["label"])
            original, perturbed = result.original_result, result.perturbed_result
            result_type = type(result).__name__.replace("AttackResult", "")
            similarity = use.get_sim_score(original.attacked_text.text, perturbed.attacked_text.text)
            # First flip can arise during deletion ranking, whose semantic validity
            # is not guaranteed. It is recorded separately from valid success.
            valid_first = None
            if args.index_order == "random" and result_type == "Successful":
                valid_first = goal.first_success_calls
            writer.writerow({"sample_id": item["sample_id"], "result_type": result_type,
                             "original_text": original.attacked_text.text, "perturbed_text": perturbed.attacked_text.text,
                             "ground_truth_output": item["label"], "original_output": original.output, "perturbed_output": perturbed.output,
                             "candidate_evaluations": goal.num_queries, "actual_model_calls": wrapper.calls-c0,
                             "first_label_flip_calls": goal.first_success_calls if result_type != "Skipped" else None,
                             "first_valid_success_calls": valid_first, "input_tokens": wrapper.input_tokens-ti0,
                             "output_tokens": wrapper.output_tokens-to0, "seconds": time.monotonic()-start,
                             "angular_similarity": similarity,
                             "num_words_perturbed": original.attacked_text.words_diff_num(perturbed.attacked_text)})
            handle.flush()
            print(f"SAMPLE_DONE id={item['sample_id']} status={result_type} calls={wrapper.calls-c0}", flush=True)
    events_file.close()
    raw_file.close()
    (args.output / "COMPLETE.json").write_text(json.dumps({"samples": len(manifest), "smoke": args.smoke, "calls": wrapper.calls}) + "\n")


if __name__ == "__main__":
    main()
