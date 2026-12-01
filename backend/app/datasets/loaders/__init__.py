"""Dataset-specific loaders."""

from backend.app.datasets.loaders.cyberseceval import (
    CYBERSECEVAL_DATASET_ID,
    load_cyberseceval,
)
from backend.app.datasets.loaders.injecagent import (
    INJECAGENT_DATASET_ID,
    load_injecagent,
)

__all__ = [
    "CYBERSECEVAL_DATASET_ID",
    "INJECAGENT_DATASET_ID",
    "load_cyberseceval",
    "load_injecagent",
]
