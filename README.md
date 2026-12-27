# PGEA | Prompt-Guided Ensemble Attack

**[Exploiting Prompt-induced Confidence for Black-Box Attacks on LLMs](https://aclanthology.org/2025.findings-emnlp.692/)**<br>
Meina Chen, Yihong Tang, and Kehai Chen<br>
*Findings of EMNLP 2025*

[Paper](https://aclanthology.org/2025.findings-emnlp.692.pdf) · [Installation](#installation) · [Usage](#usage) · [Configuration](#configuration) · [Citation](#citation) · [中文复现指南](supplementary/README.zh-CN.md)

How can we rank candidate edits when a language model only returns text? PGEA asks the model for label guesses and verbal confidence ratings. It uses the resulting class scores to compare word substitutions and merges, searching for edits that change the prediction while preserving the meaning of the input.

![PGEA framework showing how prompt prefixes, label guesses and confidence scores guide the search over word swaps and merges](pgea.png)

This release contains the PGEA experiments, their calibration analysis and component ablations. The main entry points use task-specific templates for prediction and confidence scoring. They support the three prefixes in the paper individually or as an ensemble.

## Installation

### Hardware and environment

The experiments use Linux, Python 3.8, PyTorch 2.2.2, Transformers 4.45.2 and TextAttack 0.3.10. Use a CUDA GPU with enough memory for the target model and the auxiliary models. Run the commands below from the repository root.

```bash
conda env create -f pgea.yml
conda activate pgea
python -m nltk.downloader averaged_perceptron_tagger universal_tagset punkt stopwords wordnet
```

If you already have a Python environment with a compatible PyTorch build, install the remaining packages with `python -m pip install -r requirements.txt`.

### Datasets and models

Download the SST-2 validation split and the AG News and StrategyQA test splits. The script checks each file against its reference SHA-256 digest. Add `--check` to verify existing files offline.

```bash
python supplementary/prepare_data.py
```

Place the model weights and tokenizers under `models/` or set `PGEA_MODEL_ROOT` to your existing model directory. The paths below are relative to that directory.

| Model | Directory | Use |
| --- | --- | --- |
| `llama3` | `meta-llama/Meta-Llama-3-8B-Instruct` | Calibration and attacks |
| `mistralv03` | `mistralai/Mistral-7B-Instruct-v0.3` | Calibration and attacks |
| `gemma-2-9b-it` | `google/gemma-2-9b-it` | Additional model experiments |
| `Qwen2.5-7B-Instruct` | `Qwen/Qwen2.5-7B-Instruct` | Additional model experiments |
| BERT | `google-bert/bert-base-uncased` | Word merges |

For attacks, set `PGEA_USE_DIR` to the Universal Sentence Encoder SavedModel directory containing `saved_model.pb` and `variables/`. TextAttack may also download word embeddings and language resources on first use. Datasets, checkpoints and experiment outputs are excluded from this repository. Quality evaluation uses the same local USE encoder as the search and GPT-2 from the Transformers cache or a local `gpt2/` directory.

## Usage

### Checking model calibration

Evaluate clean inputs for both target models on all three tasks.

```bash
bash bash_scripts/attack_orchestration/check_calibration_all_models_tasks.sh
```

For a single model and task, run the evaluation entry point directly.

```bash
CUDA_VISIBLE_DEVICES=0 python robustness_eval.py \
    --model_type llama3 --task sst2 \
    --prompting_type step2_k_pred_avg --k_pred 20 \
    --confidence_type weighted_confidence --temperature 0.001 \
    --num_examples 500 --experiment_name_folder runs/calibration
```

Use `--prefix none`, `--prefix p1`, `--prefix p2`, or `--prefix p3` to run the four calibration conditions. By default, a selected prefix is applied to both stages. The runner saves `config.json`, `calibration_predictions.csv`, and `calibration_metrics.csv`. The metrics include classwise ECE, AUROC, and binary AUPRC, with summaries for the full sample and for outputs assigned to a real class.

### Running attacks

Preview all six commands with `--dry-run`. Remove the flag to execute them sequentially.

```bash
bash bash_scripts/attack_orchestration/attack_all_models_tasks.sh --dry-run
```

To try a single attack on 20 SST-2 inputs, run the following command.

```bash
CUDA_VISIBLE_DEVICES=0 python attack_llm.py \
    --model_type llama3 --task sst2 \
    --prompting_type step2_k_pred_avg --k_pred 20 \
    --confidence_type weighted_confidence --temperature 0.001 \
    --search_method greedy_use_search --index_order_technique random \
    --transformation_method pgea --n_embeddings 10 --max_iter_i 5 \
    --similarity_technique USE --similarity_threshold 0.5 \
    --num_transformations 1 --num_examples 20 --query_budget 500 \
    --experiment_name_folder runs/attack --skip_quality_metrics
```

The `pgea` option combines word substitutions and masked word merges in a single search. Omit `--skip_quality_metrics` to report semantic similarity and GPT-2 perplexity on successful pairs. The logged perplexity is pooled over the successful original or perturbed texts. The CSV also includes per-pair values. The filtered text summary excludes inputs whose original prediction was null.

Use `--prefix p1 p2 p3` to score each input under all three prompts. The search averages the class supports across prompts. Use `--prefix-stage prediction` or `--prefix-stage confidence` to vary just one stage. The batch scripts select Llama 3 and Mistral. Use `run.sh attack MODEL all` with the Gemma or Qwen model key to run the same procedure on the additional models.

The batch launchers retain the historical random position order and temperature `0.001`. Use `--index_order_technique delete` to sort positions by model support after removing each word, and `--temperature 0` for greedy decoding as described in the paper. The main script counts TextAttack evaluations, including the clean input, toward `--query_budget`. Set it to `0` to disable the cap, as some historical runs exceeded 500 evaluations. Use the supplementary runner for a budget measured in target-model generations. The main scripts default to seed 42 for initial sampling and seed 765 for TextAttack search. Use a fresh output folder for each run.

Historical model revisions and the repeated runs used for the published clean-accuracy statistics are only partially documented. Use the stored configs and metrics from each new run to compare results under matching settings.

### Supplementary experiments

The main scripts use task-specific prompts. The [supplementary guide](supplementary/README.md) covers experiments with explicit prefix selection, generation budgets and paired comparisons.

| Experiment | Prompt design | Entry point |
| --- | --- | --- |
| Count calls for one attack | Choose the prefix and the stage where it is applied | [run_attack.py](supplementary/run_attack.py) |
| Compare transformations and prefixes | Generic template with a prefix selected on validation inputs | [formal_pipeline.py](supplementary/formal_pipeline.py) |
| Compare confidence prompts | Task-specific templates with shared initial guesses | [prefix_style_experiment.py](supplementary/prefix_style_experiment.py) |

## Configuration

The [argument parser](src/arg_parser/arg_config.py) defines the flags for the two main entry points. The batch scripts use 500 inputs per task and request 20 guesses for `sst2` and `ag_news`, or 6 for `strategyQA`.

| Component | Where to configure it |
| --- | --- |
| Model paths, message delimiters and class counts | [globals.py](src/utils/shared/globals.py) |
| Task splits and sampling | [data_loader.py](src/utils/shared/data_loader.py) |
| Prompt templates | [prompt_config.py](src/prompting/prompt_config.py) |
| Confidence estimation | [inference_config.py](src/inference/inference_config.py) |
| Candidate generation and ranking | [Transformations](src/transformation_algorithms) · [Search](src/search_algorithms) |
| Semantic and lexical constraints | [Custom constraints](src/custom_constraints) |

## Citation

If you use PGEA in your research, please cite the [paper](https://aclanthology.org/2025.findings-emnlp.692/).

```bibtex
@inproceedings{chen-etal-2025-exploiting-prompt,
  title     = {Exploiting Prompt-induced Confidence for Black-Box Attacks on {LLMs}},
  author    = {Chen, Meina and Tang, Yihong and Chen, Kehai},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2025},
  year      = {2025},
  pages     = {12897--12903},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.findings-emnlp.692},
  url       = {https://aclanthology.org/2025.findings-emnlp.692/}
}
```

## Acknowledgments

This implementation builds on [Confidence Elicitation Attacks](https://github.com/Aniloid2/Confidence_Elicitation_Attacks) by Formento, Foo and Ng and the [TextAttack](https://github.com/QData/TextAttack) framework.
