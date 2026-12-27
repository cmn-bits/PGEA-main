from .classification import AgNewsPromptspro, SST2Promptspro, StrategyQAPromptspro

DYNAMIC_PROMPT = {
    "classification": {
        "sst2": SST2Promptspro,
        "ag_news": AgNewsPromptspro,
        "strategyQA": StrategyQAPromptspro,
    }
}
