"""Pair generators (stage 2 of the dataset pipeline). Importing this package registers every generator in GENERATORS."""
from .base import GENERATORS, LABELERS, GenContext, InkLabeler, Judge27B, Labeler, Pair, PairGenerator, Skip, load_pairs, output_dir, run_generator  # noqa: F401
from . import hard_edit, policy, simple  # noqa: F401  (register)
