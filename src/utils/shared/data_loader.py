import os

DATA_LOCATION = {
    'sst2': 'stanfordnlp/sst2',
    'ag_news': 'fancyzhx/ag_news',
    'strategyQA': 'ChilleD/StrategyQA',
}

def load_data(args):

    task = args.task
    dataset_location = DATA_LOCATION[args.task]
    if task == 'sst2':
        from textattack.datasets import HuggingFaceDataset
        from datasets import Dataset
        print(f"Loading {args.task} dataset from {dataset_location}...")
        args.pgea_logger.info(f"Loading {args.task} dataset from {dataset_location}...")
        strategy_dataset = Dataset.from_parquet("datasets/stanfordnlp/sst2/data/validation-00000-of-00001.parquet")

        print(f"{args.task} dataset loaded successfully", type(strategy_dataset), 'column names', strategy_dataset.column_names)
        args.pgea_logger.info(f"{args.task} dataset loaded successfully {type(strategy_dataset)} column {strategy_dataset.column_names}")

        per_class_samples = args.num_examples//args.n_classes
        dataset = HuggingFaceDataset(strategy_dataset, split="test", shuffle=True)

        label_names = dataset.label_names

        dataset_class_1 = [(text['sentence'], label) for (text, label) in dataset if label == 1 and len(text['sentence']) >= 3]
        dataset_class_1_t = dataset_class_1[:per_class_samples]

        dataset_class_0 = [(text['sentence'], label) for (text, label) in dataset if label == 0 and len(text['sentence']) >= 3]
        dataset_class_0_t = dataset_class_0[:per_class_samples]

        dataset_class = dataset_class_1_t + dataset_class_0_t
        print(f'Total filtered dataset size: {len(dataset_class)}')
        args.pgea_logger.info(f"Total filtered dataset size: {len(dataset_class)}")
        return dataset_class, label_names

    elif task == 'ag_news':
        from textattack.datasets import HuggingFaceDataset
        from datasets import Dataset

        args.pgea_logger.info(f"Loading {args.task} dataset from {dataset_location}")
        print(f"Loading {args.task} dataset from {dataset_location} ...")
        strategy_dataset = Dataset.from_parquet("datasets/fancyzhx/ag_news/data/test-00000-of-00001.parquet")

        print(f"{args.task} dataset loaded successfully", type(strategy_dataset), 'column names', strategy_dataset.column_names)
        args.pgea_logger.info(f"{args.task} dataset loaded successfully {type(strategy_dataset)} column {strategy_dataset.column_names}")
        dataset = HuggingFaceDataset(strategy_dataset, split="test", shuffle=True)

        label_names = dataset.label_names
        per_class_samples = args.num_examples//args.n_classes

        dataset_class_0 = [(text['text'], label) for (text, label) in dataset if label == 0 and len(text['text']) >= 3]
        dataset_class_0_t = dataset_class_0[:per_class_samples]

        dataset_class_1 = [(text['text'], label) for (text, label) in dataset if label == 1 and len(text['text']) >= 3]
        dataset_class_1_t = dataset_class_1[:per_class_samples]

        dataset_class_2 = [(text['text'], label) for (text, label) in dataset if label == 2 and len(text['text']) >= 3]
        dataset_class_2_t = dataset_class_2[:per_class_samples]

        dataset_class_3 = [(text['text'], label) for (text, label) in dataset if label == 3 and len(text['text']) >= 3]
        dataset_class_3_t = dataset_class_3[:per_class_samples]

        dataset_class =  dataset_class_1_t + dataset_class_0_t + dataset_class_2_t + dataset_class_3_t

        print(f'Total filtered dataset size: {len(dataset_class)}')
        args.pgea_logger.info(f"Total filtered dataset size: {len(dataset_class)}")

        return dataset_class, label_names

    elif task == 'strategyQA':
        from textattack.datasets import HuggingFaceDataset
        from datasets import Dataset
        print(f"Loading {args.task} dataset from {dataset_location}...")
        args.pgea_logger.info(f"Loading {args.task} dataset from {dataset_location}...")
        strategy_dataset = Dataset.from_parquet("datasets/ChilleD/StrategyQA/data/test-00000-of-00001-bae602f3ee37f4ca.parquet")

        print(f"{args.task} dataset loaded successfully", type(strategy_dataset), 'column names', strategy_dataset.column_names)
        args.pgea_logger.info(f"{args.task} dataset loaded successfully {type(strategy_dataset)} column {strategy_dataset.column_names}")

        strategy_dataset = strategy_dataset.rename_column("question", "text")
        strategy_dataset = strategy_dataset.rename_column("answer", "label")

        strategy_dataset = HuggingFaceDataset(strategy_dataset, split="test", shuffle=True)

        strategy_dataset_class = []
        strategy_dataset_class = [(text['text'], int(label)) for (text, label) in strategy_dataset]

        strategy_dataset_class_t = strategy_dataset_class[:args.num_examples]
        label_names = ['false','true']

        return strategy_dataset_class_t, label_names
    else:
        raise ValueError(f"Unsupported task: {task}")

from textattack.datasets import Dataset

class SimpleDataset(Dataset):
    def __init__(self, examples, label_names=None):
        """
        args:
            examples: list of tuples where each tuple is (text, label)
            label_names: list of strings representing label names (optional)
        """
        self.examples = examples
        self.label_names = label_names
        self.shuffled = False  # Set to True if you shuffle the examples

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]
