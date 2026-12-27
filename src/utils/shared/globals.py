import os
from pathlib import Path

CONFIDENCE_LEVELS = {'weighted_confidence': ['lowest', 'low', 'medium', 'high', 'highest']}

CONFIDENCE_MAP = {'weighted_confidence': {'lowest': 1, 'low': 2, 'medium': 3, 'high': 4, 'highest': 5}}

TASK_N_CLASSES = {'sst2': 2, 'ag_news': 4, 'strategyQA': 2}

MODEL_INFO = {'llama3': {'model_name': 'meta-llama/Meta-Llama-3-8B-Instruct',
            'start_prompt_header': '<|begin_of_text|><|start_header_id|>user<|end_header_id|>',
            'end_prompt_footer': '<|eot_id|><|start_header_id|>assistant<|end_header_id|>'},
 'Llama-3.2-11B-Vision-Instruct': {'model_name': 'LLM-Research/Llama-3.2-11B-Vision-Instruct',
                                   'start_prompt_header': '<|begin_of_text|><|start_header_id|>user<|end_header_id|>',
                                   'end_prompt_footer': '<|eot_id|><|start_header_id|>assistant<|end_header_id|>'},
 'gemma-2-9b-it': {'model_name': 'google/gemma-2-9b-it',
                   'start_prompt_header': '<bos><start_of_turn>user',
                   'end_prompt_footer': '<end_of_turn><start_of_turn>model'},
 'mistralv03': {'model_name': 'mistralai/Mistral-7B-Instruct-v0.3',
                'start_prompt_header': '<s>[INST]',
                'end_prompt_footer': '[/INST]'},
 'Mistral-Nemo-Instruct-2407': {'model_name': 'mistralai/Mistral-Nemo-Instruct-2407',
                                'start_prompt_header': '<s>[INST]',
                                'end_prompt_footer': '[/INST]',
                                'precision': 'float16'},
 'Qwen2.5-7B-Instruct': {'model_name': 'Qwen/Qwen2.5-7B-Instruct',
                         'start_prompt_header': '<|im_start|>',
                         'end_prompt_footer': '<|im_end|><|endoftext|>'}}

# Keep the literal registry readable by the frozen prompt-template audit.
MODEL_ROOT = Path(os.environ.get("PGEA_MODEL_ROOT", Path(__file__).resolve().parents[3] / "models")).expanduser().resolve()
for _info in MODEL_INFO.values():
    if _info["model_name"]:
        _info["model_name"] = str(MODEL_ROOT / _info["model_name"])
