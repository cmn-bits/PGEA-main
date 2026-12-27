"""Generate PGEA candidates with both word substitution and masked word merging."""
from textattack.transformations import Transformation, WordMergeMaskedLM, WordSwapEmbedding

from src.utils.shared.globals import MODEL_ROOT


def masked_lm_path():
    local = MODEL_ROOT / "google-bert/bert-base-uncased"
    return str(local) if local.is_dir() else "bert-base-uncased"


class PGEATransformation(Transformation):
    def __init__(self, n_embeddings, **kwargs):
        super().__init__()
        self.word_swap = WordSwapEmbedding(max_candidates=n_embeddings)
        self.wordmerge = WordMergeMaskedLM(
            masked_language_model=masked_lm_path(), max_candidates=n_embeddings
        )

    def _get_transformations(self, current_text, indices_to_modify):
        candidates = self.word_swap._get_transformations(current_text, indices_to_modify)
        candidates.extend(self.wordmerge._get_transformations(current_text, indices_to_modify))
        return candidates


DYNAMIC_TRANSFORMATION = {"pgea": PGEATransformation}
