import os
from statistics import mean

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix
from textattack.attack_results import SuccessfulAttackResult
from textattack.loggers import AttackLogManager
from textattack.metrics.quality_metrics import Perplexity


def log_results(results, test_folder, name_of_test, name_log, args, quality_metrics=None):
    manager = AttackLogManager(metrics=None)
    for result in results:
        manager.log_result(result)
    path = os.path.join(test_folder, f"{name_log}_{name_of_test}.txt")
    manager.add_output_file(filename=path, color_method="file")
    manager.enable_stdout()
    manager.log_summary()
    manager.flush()
    if quality_metrics:
        with open(path, "a") as handle:
            for name, value in quality_metrics.items():
                handle.write(f"{name}: {value}\n")


def evaluate_quality(results, csv_path, sentence_encoder, n_classes):
    """Score successful pairs and report pooled GPT-2 perplexity for each cohort."""
    table = pd.read_csv(csv_path)
    columns = ["original_perplexity", "attack_perplexity", "attack_use_score", "num_words_perturbed"]
    for column in columns:
        table[column] = float("nan")

    successful = [(i, result) for i, result in enumerate(results)
                  if isinstance(result, SuccessfulAttackResult)]
    if not successful:
        table.to_csv(csv_path, index=False)
        return {}, {}

    perplexity = Perplexity()
    original_texts, perturbed_texts, similarities, valid = [], [], [], []
    for i, result in successful:
        original = result.original_result.attacked_text
        perturbed = result.perturbed_result.attacked_text
        original_texts.append(original.text.lower())
        perturbed_texts.append(perturbed.text.lower())
        similarity = sentence_encoder.get_sim_score(original.text, perturbed.text, digits=None)
        similarities.append(similarity)
        table.loc[i, columns] = (
            perplexity.calc_ppl(original_texts[-1:]),
            perplexity.calc_ppl(perturbed_texts[-1:]),
            round(similarity, 2),
            original.words_diff_num(perturbed),
        )
        if result.original_result.output != n_classes:
            valid.append(len(similarities) - 1)
    table.to_csv(csv_path, index=False)

    def summarize(indices):
        if not indices:
            return {}
        return {
            "Average Original Perplexity": round(perplexity.calc_ppl([original_texts[i] for i in indices]), 2),
            "Average Attack Perplexity": round(perplexity.calc_ppl([perturbed_texts[i] for i in indices]), 2),
            "Average Attack USE Score": round(mean(similarities[i] for i in indices), 2),
        }

    all_indices = list(range(len(successful)))
    all_quality = summarize(all_indices)
    return all_quality, all_quality if valid == all_indices else summarize(valid)


def evaluate_results(results, args):
    """
    Evaluates the attack results, computes confusion matrices, accuracies, and attack success rate.

    Parameters:
    - results (list): The list of attack results.
    - args (object): An object that contains the number of classes (`args.n_classes`).
    """
    original_result_true_labels = []
    original_result_predictions = []

    result_true_labels = []
    result_predictions = []

    for i, result in enumerate(results):

        original_result_true_labels.append(result.original_result.ground_truth_output)
        original_result_predictions.append(result.original_result.output)
        result_true_labels.append(result.perturbed_result.ground_truth_output)
        result_predictions.append(result.perturbed_result.output)


    print('Original Result True Labels:', original_result_true_labels)
    args.pgea_logger.info(f'Original Result True Labels: \n {original_result_true_labels}')

    print('Original Result Predictions:', original_result_predictions)
    args.pgea_logger.info(f'Original Result Predictions: \n {original_result_predictions}')

    orig_conf_matrix = confusion_matrix(original_result_true_labels, original_result_predictions, labels=list(range(args.n_classes+1)))


    print("Original Confusion Matrix: \n", orig_conf_matrix)
    args.pgea_logger.info(f'Original Confusion Matrix: \n {orig_conf_matrix}')

    orig_acc = accuracy_score(original_result_true_labels, original_result_predictions) * 100.0

    print("Original Accuracy:", orig_acc)
    args.pgea_logger.info(f'Original Accuracy: \n {orig_acc}')

    null_class = args.n_classes

    orig_filtered_predictions = [pred for pred in original_result_predictions if pred != null_class]
    orig_filtered_true_labels = [true_label for true_label, pred in zip(original_result_true_labels, original_result_predictions) if pred != null_class]

    print('Filtered Original Result True Labels:', orig_filtered_true_labels)
    args.pgea_logger.info(f'Filtered Original Result True Labels: \n {orig_filtered_true_labels}')

    print('Filtered Original Result Predictions:', orig_filtered_predictions)
    args.pgea_logger.info(f'Filtered Original Result Predictions: \n {orig_filtered_predictions}')


    orig_filtered_accuracy = (accuracy_score(orig_filtered_true_labels, orig_filtered_predictions) * 100.0
                              if orig_filtered_predictions else float("nan"))

    print(f'Filtered Original Accuracy: {orig_filtered_accuracy:.4f}')
    args.pgea_logger.info(f'Filtered Original Accuracy: \n {orig_filtered_predictions}')


    conf_matrix = confusion_matrix(result_true_labels, result_predictions, labels=list(range(args.n_classes+1)))
    print("Confusion Matrix: \n", conf_matrix)
    args.pgea_logger.info(f'Confusion Matrix: \n {conf_matrix}')

    acc = accuracy_score(result_true_labels, result_predictions) * 100.0

    print("Accuracy:", acc)
    args.pgea_logger.info(f'Accuracy: \n {acc}')

    print('Perturbed Result True Labels:', result_true_labels)
    args.pgea_logger.info(f'Perturbed Result True Labels: \n {result_true_labels}')
    print('Perturbed Result Predictions:', result_predictions)
    args.pgea_logger.info(f'Perturbed Result Predictions: \n {result_predictions}')


    filtered_predictions = [pred for pred in result_predictions if pred != null_class]
    filtered_true_labels = [true_label for true_label, pred in zip(result_true_labels, result_predictions) if pred != null_class]

    # remove the null class
    print('Filtered Perturbed Result True Labels:', filtered_true_labels)
    args.pgea_logger.info(f'Filtered Perturbed Result True Labels: \n {filtered_true_labels}')

    print('Filtered Perturbed Result Predictions:', filtered_predictions)
    args.pgea_logger.info(f'Filtered Perturbed Result Predictions: \n {filtered_predictions}')


    filtered_accuracy = (accuracy_score(filtered_true_labels, filtered_predictions) * 100.0
                         if filtered_predictions else float("nan"))

    print(f'Filtered Perturbed Accuracy: {filtered_accuracy:.4f}')
    args.pgea_logger.info(f'Filtered Perturbed Accuracy: \n {filtered_accuracy}')


    successful_samples_queries = count_successful_samples_quereis(results)
    print('Successful Samples Queries:', successful_samples_queries)
    args.pgea_logger.info(f"Successful Samples Queries: {successful_samples_queries}")

def count_successful_samples_quereis(results):
    total_queries = 0
    succ_samples = 0
    for i, result in enumerate(results):
        if isinstance(result, SuccessfulAttackResult):
            total_queries += result.num_queries
            succ_samples += 1
    return total_queries / succ_samples if succ_samples != 0 else 0
