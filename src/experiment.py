"""Prepare the same model, data and confidence predictor for both PGEA entry points."""
import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.arg_parser.set_cache import set_huggingface_cache
from src.inference.inference_config import DYNAMIC_INFERENCE
from src.llm_wrappers import HuggingFaceLLMWrapper
from src.utils.shared.data_loader import SimpleDataset, load_data
from src.utils.shared.globals import CONFIDENCE_LEVELS, CONFIDENCE_MAP, MODEL_INFO, TASK_N_CLASSES
from src.utils.shared.misc import environment_setup, initialize_device


def prepare_experiment(args, *, attack):
    set_huggingface_cache(args)
    environment_setup(args)
    config = {key: value for key, value in vars(args).items() if key != "pgea_logger"}
    config.update(mode="attack" if attack else "calibration", torch_version=torch.__version__,
                  transformers_version=transformers.__version__)
    (Path(args.test_folder) / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    args.n_classes = TASK_N_CLASSES[args.task]
    args.confidence_type_dict = CONFIDENCE_LEVELS[args.confidence_type]
    args.confidence_map_dict = CONFIDENCE_MAP[args.confidence_type]
    info = MODEL_INFO[args.model_type]
    args.model_name = info["model_name"]
    args.start_prompt_header = info["start_prompt_header"]
    args.end_prompt_footer = info["end_prompt_footer"]
    args.device = initialize_device(args)
    examples, labels = load_data(args)
    args.dataset = SimpleDataset(examples, label_names=labels)

    options = dict(cache_dir=args.cache_transformers, local_files_only=True)
    args.tokenizer = AutoTokenizer.from_pretrained(args.model_name, **options)
    if args.model_precision != "default":
        options["torch_dtype"] = getattr(torch, args.model_precision)
    if attack or torch.cuda.is_available():
        options["device_map"] = "auto"
    if attack:
        options["use_cache"] = False
    args.model = AutoModelForCausalLM.from_pretrained(args.model_name, **options)
    if "device_map" not in options:
        args.model.to(args.device)
    args.model = HuggingFaceLLMWrapper(**vars(args))
    args.predictor = DYNAMIC_INFERENCE[args.prompting_type](**vars(args))
