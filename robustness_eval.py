"""Evaluate PGEA confidence estimates on clean inputs."""
from src.arg_parser.arg_config import get_args


def main():
    args = get_args()
    from src.containers import AbstractPredictor, BasePredictorResults, ClassifierPredictorResults
    from src.experiment import prepare_experiment
    from src.utils.shared.evaluation.predictor_evaluation import predictor_evaluation

    class PredictionContainer(AbstractPredictor):
        def __init__(self):
            self.base_results = BasePredictorResults()
            self.classifier_results = ClassifierPredictorResults()

    prepare_experiment(args, attack=False)
    predictions = PredictionContainer()
    args.predictor.predictor_container = predictions
    for text, label in args.dataset:
        _, probs, confidence = args.predictor.predict_and_confidence(text)
        predictions.add_true_label(label)
        predictions.add_probability(probs)
        predictions.add_confidence(confidence)
    predictor_evaluation(args, args.predictor)


if __name__ == "__main__":
    main()
