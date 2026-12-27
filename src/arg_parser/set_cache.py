import os


def set_huggingface_cache(args):
    args.cache_transformers = os.path.expanduser(args.cache_transformers)
    cache = os.path.join(args.cache_transformers, "datasets")
    os.environ["HF_DATASETS_CACHE"] = cache
    args.pgea_logger.info("HF_DATASETS_CACHE: %s", cache)
