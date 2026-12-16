"""TanNorm — normalization framework for Tamil-English code-mixed sentiment analysis."""

from .intensity import IntensityFeatures, extract_intensity
from .normalizer import TanNorm, TanNormOutput
from .rules import phonetic_skeleton, rule_normalize, strip_noise
from .variant_dict import mine_variants, load_dictionary, save_dictionary
from .dataset import load_dataset, split_dataset, describe, CLASSES

__version__ = "0.1.0"
__all__ = [
    "TanNorm", "TanNormOutput", "IntensityFeatures", "extract_intensity",
    "phonetic_skeleton", "rule_normalize", "strip_noise",
    "mine_variants", "load_dictionary", "save_dictionary",
    "load_dataset", "split_dataset", "describe", "CLASSES",
]
