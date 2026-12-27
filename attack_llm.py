"""Run Prompt-Guided Ensemble Attack on a local language model."""
import math
import os
import pickle
import time

from src.arg_parser.arg_config import get_args


def build_attack(args):
    from textattack.attack import Attack
    from textattack.constraints.grammaticality import PartOfSpeech
    from textattack.constraints.pre_transformation import RepeatModification, StopwordModification
    from textattack.constraints.semantics import WordEmbeddingDistance
    from src.custom_constraints.sentence_encoders import UniversalSentenceEncoder
    from src.custom_constraints.swap_constraints import NoNounConstraint
    from src.goal_function_algorithms import Prediction_And_Confidence_GoalFunction
    from src.search_algorithms.search_config import DYNAMIC_SEARCH
    from src.transformation_algorithms.transformation_config import DYNAMIC_TRANSFORMATION
    from src.utils.shared.misc import set_stopwords

    qa = args.task == "strategyQA"
    constraints = [
        RepeatModification(), StopwordModification(stopwords=set_stopwords(args)),
        WordEmbeddingDistance(min_cos_sim=0.5), PartOfSpeech(allow_verb_noun_swap=not qa),
    ]
    if qa:
        constraints.append(NoNounConstraint())
    args.use_constraint = UniversalSentenceEncoder(
        threshold=1 - args.similarity_threshold / math.pi,
        metric="angular", compare_against_original=True,
        window_size=None, skip_text_shorter_than_window=False,
    )
    goal = Prediction_And_Confidence_GoalFunction(args.model, **vars(args))
    transformation = DYNAMIC_TRANSFORMATION[args.transformation_method](**vars(args))
    search = DYNAMIC_SEARCH[args.search_method](**vars(args))

    class DispatchedAttack(Attack):
        def cuda_(self):
            # Preserve Accelerate's placement. The masked LM selects its own device.
            if not getattr(args.model.model, "hf_device_map", None):
                super().cuda_()

    return DispatchedAttack(goal, constraints, transformation, search)


def main():
    args = get_args()
    from textattack import Attacker, AttackArgs
    from src.experiment import prepare_experiment
    from src.logging import evaluate_quality, evaluate_results, log_results

    prepare_experiment(args, attack=True)
    attack = build_attack(args)
    csv_path = os.path.join(args.test_folder, f"normal_{args.name_of_test}.csv")
    options = AttackArgs(
        num_examples=args.num_examples, query_budget=args.query_budget or None,
        log_to_csv=csv_path,
        checkpoint_interval=1000, checkpoint_dir="checkpoints",
        disable_stdout=True, parallel=False, csv_coloring_style=None,
        random_seed=args.search_seed,
    )
    start = time.monotonic()
    results = Attacker(attack, args.dataset, options).attack_dataset()
    args.pgea_logger.info("Elapsed seconds: %.3f", time.monotonic() - start)
    settings = dict(test_folder=args.test_folder, name_of_test=args.name_of_test, args=args)
    normal_quality, filtered_quality = {}, {}
    if not args.skip_quality_metrics:
        normal_quality, filtered_quality = evaluate_quality(results, csv_path, args.use_constraint, args.n_classes)
    log_results(results, name_log="normal", quality_metrics=normal_quality, **settings)
    evaluate_results(results, args)
    path = os.path.join(args.test_folder, f"results_{args.name_of_test}.pkl")
    with open(path, "wb") as handle:
        pickle.dump(results, handle)
    filtered = [r for r in results if r.original_result.output != args.n_classes]
    if filtered:
        log_results(filtered, name_log="filtered", quality_metrics=filtered_quality, **settings)
    print("Results saved to", args.test_folder)


if __name__ == "__main__":
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    main()
