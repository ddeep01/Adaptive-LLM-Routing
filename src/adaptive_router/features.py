"""Step 5: Leakage-free question-only feature extraction for intelligent routing."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from adaptive_router.config import (
    ALLOWED_INFERENCE_FEATURE_COLUMNS,
    FORBIDDEN_LEAKAGE_COLUMNS,
    FeatureConfig,
)

_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+")
_FRACTION_RE = re.compile(r"\d+/\d+|\b(?:half|halves|third|thirds|quarter|quarters|fraction)\b", re.I)
_PERCENT_RE = re.compile(r"%|\bpercent(?:age)?\b", re.I)
_UNIT_OR_CURRENCY_RE = re.compile(
    r"\$|\b(?:dollar|dollars|cent|cents|hour|hours|minute|minutes|second|seconds|"
    r"day|days|week|weeks|month|months|year|years|mile|miles|km|kilometer|kilometers|"
    r"meter|meters|foot|feet|inch|inches|kg|kilogram|kilograms|gram|grams|pound|pounds|liter|liters)\b",
    re.I,
)
_ARITHMETIC_CUE_RE = re.compile(
    r"\b(?:more|less|fewer|twice|double|triple|times|altogether|total|remaining|left|"
    r"difference|average|mean|ratio|each|every|per|remaining|increase|decrease|remaining)\b",
    re.I,
)

STRUCTURAL_FEATURE_NAMES: tuple[str, ...] = (
    "char_length",
    "word_count",
    "avg_word_length",
    "sentence_count",
    "number_count",
    "max_number_log1p",
    "mean_number_log1p",
    "large_number_count",
    "has_decimal",
    "has_fraction",
    "has_percentage",
    "has_currency_or_units",
    "arithmetic_keyword_count",
    "comma_count",
    "question_mark_count",
)


def validate_no_leakage_columns(columns: Iterable[str]) -> None:
    """Ensure only inference-time question text columns are passed to feature extraction."""
    col_list = list(columns)
    forbidden = [col for col in col_list if col in FORBIDDEN_LEAKAGE_COLUMNS]
    if forbidden:
        raise ValueError(
            f"Leakage detected! Forbidden ground-truth or model-output columns present: {forbidden}"
        )
    disallowed = [col for col in col_list if col not in ALLOWED_INFERENCE_FEATURE_COLUMNS]
    if disallowed:
        raise ValueError(
            f"Only {ALLOWED_INFERENCE_FEATURE_COLUMNS} are allowed for inference-time features; "
            f"received disallowed columns: {disallowed}"
        )


def _extract_single_question_features(question: str) -> list[float]:
    """Extract deterministic structural complexity features from a single question string."""
    text = question.strip()
    if not text:
        return [0.0] * len(STRUCTURAL_FEATURE_NAMES)

    number_tokens = _NUMBER_RE.findall(text)
    numeric_values = [float(tok.replace(",", "")) for tok in number_tokens] if number_tokens else [0.0]
    words = text.split()
    sentences = [seg for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]

    return [
        float(len(text)),
        float(len(words)),
        float(np.mean([len(w) for w in words])) if words else 0.0,
        float(len(sentences)),
        float(len(number_tokens)),
        float(np.log1p(max(numeric_values))),
        float(np.log1p(np.mean(numeric_values))),
        float(sum(1 for val in numeric_values if val >= 100.0)),
        float(int(any("." in tok for tok in number_tokens))),
        float(int(bool(_FRACTION_RE.search(text)))),
        float(int(bool(_PERCENT_RE.search(text)))),
        float(int(bool(_UNIT_OR_CURRENCY_RE.search(text)))),
        float(len(_ARITHMETIC_CUE_RE.findall(text))),
        float(text.count(",")),
        float(text.count("?")),
    ]


class QuestionStructuralExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer computing structural/complexity features from raw questions."""

    def fit(self, X: Sequence[str], y: object = None) -> QuestionStructuralExtractor:
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        questions = ["" if q is None else str(q) for q in X]
        rows = [_extract_single_question_features(q) for q in questions]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(STRUCTURAL_FEATURE_NAMES, dtype=object)


def build_feature_pipeline(feature_config: FeatureConfig = FeatureConfig()) -> FeatureUnion:
    """Build the combined TF-IDF + structural question feature extraction pipeline."""
    tfidf = TfidfVectorizer(
        ngram_range=feature_config.tfidf_ngram_range,
        min_df=feature_config.tfidf_min_df,
        max_features=feature_config.tfidf_max_features,
        sublinear_tf=feature_config.tfidf_sublinear_tf,
    )
    structural = Pipeline(
        steps=[
            ("extractor", QuestionStructuralExtractor()),
            ("scaler", StandardScaler()),
        ]
    )
    return FeatureUnion(
        transformer_list=[
            ("tfidf", tfidf),
            ("structural", structural),
        ],
        transformer_weights={
            "tfidf": feature_config.tfidf_weight,
            "structural": feature_config.structural_weight,
        },
    )
