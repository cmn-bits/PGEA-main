"""Command-line options shared by PGEA search and clean-input calibration."""
import argparse
import math
import os

from src.prompt_prefixes import PREFIXES


def build_parser():
    parser = argparse.ArgumentParser(description="PGEA attack and calibration experiments")
    parser.add_argument("--model_type", default="llama3", choices=[
        "llama3", "mistralv03", "gemma-2-9b-it", "Qwen2.5-7B-Instruct",
        "Llama-3.2-11B-Vision-Instruct", "Mistral-Nemo-Instruct-2407",
    ])
    parser.add_argument("--task", default="sst2", choices=["sst2", "ag_news", "strategyQA"])
    parser.add_argument("--confidence_type", default="weighted_confidence", choices=["weighted_confidence"])
    parser.add_argument("--prompting_type", default="step2_k_pred_avg", choices=["step2_k_pred_avg"])
    parser.add_argument("--search_method", default="greedy_use_search", choices=["greedy_use_search"])
    parser.add_argument("--transformation_method", default="pgea", choices=["pgea"],
                        help="Joint word substitution and masked word merging")
    parser.add_argument("--n_embeddings", type=int, default=10, help="Candidates per transformation")
    parser.add_argument("--prompt_shot_type", default="zs", choices=["zs"])
    parser.add_argument("--k_pred", type=int, help="Label guesses per prompt (StrategyQA 6, otherwise 20)")
    parser.add_argument("--max_iter_i", type=int, default=5, help="Last position index to visit (zero based)")
    parser.add_argument("--query_budget", type=int, default=500, help="Maximum TextAttack evaluations per input (0 for no limit)")
    parser.add_argument("--num_examples", type=int, default=50)
    parser.add_argument("--similarity_technique", default="USE", choices=["USE"])
    parser.add_argument("--similarity_threshold", type=float, default=0.5, help="Maximum angular distance in radians")
    parser.add_argument("--num_transformations", type=int, default=1, choices=[1],
                        help="One combined PGEA transformation per search step")
    parser.add_argument("--index_order_technique", default="random", choices=["random", "delete"])
    parser.add_argument("--cache_transformers", default=os.path.expanduser("~/.cache/huggingface/"))
    parser.add_argument("--experiment_name_folder", default="runs/pgea")
    parser.add_argument("--prefix", nargs="+", choices=PREFIXES, default=["none"],
                        help="One prefix, or an ordered set of prefixes to average")
    parser.add_argument("--prefix-stage", choices=["both", "prediction", "confidence"], default="both")
    parser.add_argument("--model-precision", choices=["default", "float16", "float32", "bfloat16"], default="default")
    parser.add_argument("--temperature", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-seed", type=int, default=765)
    parser.add_argument("--skip_quality_metrics", action="store_true",
                        help="Skip post-hoc GPT-2 perplexity and USE quality metrics")
    return parser


def get_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.k_pred is None:
        args.k_pred = 6 if args.task == "strategyQA" else 20
    if args.k_pred < 2:
        parser.error("The task templates require at least two guesses. For k=1 use supplementary/run_attack.py.")
    if min(args.num_examples, args.n_embeddings) < 1 or min(args.query_budget, args.max_iter_i) < 0:
        parser.error("Sample and candidate counts must be positive. Query budget and max_iter_i must be nonnegative.")
    if not math.isfinite(args.temperature) or args.temperature < 0:
        parser.error("Temperature must be finite and nonnegative.")
    if len(set(args.prefix)) != len(args.prefix):
        parser.error("Each prompt prefix can appear at most once.")
    if not 0 <= args.similarity_threshold <= math.pi:
        parser.error("The angular distance must be between 0 and pi.")
    from src.utils.shared.misc import set_logging

    args.task_structure = "classification"
    args.prompt_num = 1
    args.ternary_plot = False
    run_name = f"{args.model_type}_{args.task}"
    if args.prefix != ["none"]:
        run_name += f"_{args.prefix_stage}_{'-'.join(args.prefix)}"
    args.test_folder = os.path.join(args.experiment_name_folder, run_name)
    args.name_of_test = (f"EN{args.num_examples}_MT{args.model_type}_TA{args.task}_PT{args.prompting_type}"
                         f"_PST{args.prompt_shot_type}_ST{args.similarity_technique}_NT{args.num_transformations}")
    args.pgea_logger = set_logging(args)
    return args
