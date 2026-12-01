"""Step 5: Leakage-free question-only feature extraction for intelligent routing."""

from __future__ import annotations

import math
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

# Legacy regexes preserved for E1/E6 backward-compatible comparison.
_LEGACY_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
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
    r"difference|average|mean|ratio|each|every|per|increase|decrease)\b",
    re.I,
)

# Improved regexes for structural and mathematical complexity features.
_SIGNED_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")
_DECIMAL_RE = re.compile(r"(?<![A-Za-z0-9_])-?\d+(?:,\d{3})*\.\d+")
_PURE_FRACTION_RE = re.compile(r"\b\d+/\d+\b|\b(?:half|halves|third|thirds|quarter|quarters|one-half|one-third|two-thirds|three-quarters|fraction)\b", re.I)
_CURRENCY_RE = re.compile(r"[\$€£¥]|\b(?:dollars?|cents?|bucks?|usd|eur)\b", re.I)
_MATH_OP_RE = re.compile(r"[+\-*/=<>×÷^]")
_CONJUNCTION_RE = re.compile(r"\b(?:and|or|but|while|whereas|plus|also|then|after|before)\b", re.I)
_COMPARATIVE_RE = re.compile(
    r"\b(?:more than|less than|fewer than|greater than|twice as|half as|times as|"
    r"older than|younger than|faster than|slower than|heavier than|lighter than|"
    r"cheaper than|expensive|larger|smaller|higher|lower|most|least|exceeds?)\b",
    re.I,
)
_CONDITIONAL_RE = re.compile(r"\b(?:if|unless|whether|assuming|suppose|provided|when|whenever)\b", re.I)
_TIME_EXPR_RE = re.compile(
    r"\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|decades?|morning|afternoon|evening|daily|weekly|monthly|annually|per hour|per day|per week)\b",
    re.I,
)
_UNIT_EXPR_RE = re.compile(
    r"\b(?:km|kilometers?|meters?|cm|centimeters?|mm|miles?|yards?|feet|foot|inches?|inch|"
    r"kg|kilograms?|grams?|mg|pounds?|lbs?|ounces?|oz|liters?|gallons?|cups?|pints?|quarts?|"
    r"mph|km/h|square|cubic|dozen|pairs?|packs?|boxes?|pages?)\b",
    re.I,
)

# Mathematical complexity category regexes.
_ADD_RE = re.compile(r"\+|(?:\b(?:add|added|adds|sum|plus|altogether|total|combined|together|in all)\b)", re.I)
_SUB_RE = re.compile(r"(?<!\w)-(?!\w)|\b(?:subtract|minus|less|fewer|left|remaining|remain|remains|difference|spent|lost|gave away|ate|used|broken)\b", re.I)
_MUL_RE = re.compile(r"[*×]|\b(?:multiply|multiplied|times|twice|double|triple|quadruple|product|each|every|per)\b", re.I)
_DIV_RE = re.compile(r"[/÷]|\b(?:divide|divided|split|share|shared|evenly|equally|half|quarter|third|per)\b", re.I)
_RATIO_RE = re.compile(r"\b\d+\s*:\s*\d+\b|\b(?:ratio|proportion|proportional|scale)\b", re.I)
_DISCOUNT_RE = re.compile(r"\b(?:discount|off|sale|markdown|coupon|tax|tip|markup|interest)\b", re.I)
_PROFIT_LOSS_RE = re.compile(r"\b(?:profit|loss|revenue|cost|sell|sold|bought|buy|price|spend|spent|earn|earned|save|saved|budget)\b", re.I)
_AVG_RE = re.compile(r"\b(?:average|mean|median|evenly)\b", re.I)
_SPEED_DIST_RE = re.compile(r"\b(?:speed|distance|rate|mph|km/h|miles per hour|travel|travels|traveled|drive|drove|walk|walked|runs?|ran|train|car|bike)\b", re.I)
_WORK_TIME_RE = re.compile(r"\b(?:work|workers?|job|task|together|alone|fill|tank|pipe|machines?|produce|produces|built|paint)\b", re.I)
_UNIT_CONV_RE = re.compile(r"\b(?:convert|dozen|minutes? in an hour|hours? in a day|cents? in a dollar|inches? in a foot|feet in a yard)\b", re.I)
_PROB_RE = re.compile(r"\b(?:probability|chance|odds|random|likely|unlikely|dice|coin|marble)\b", re.I)
_ALGEBRA_RE = re.compile(r"\b(?:twice|half|times as|altogether|respectively|unknown|variable|exceeds|sum of|difference between)\b", re.I)
_MULTISTEP_RE = re.compile(r"\b(?:first|second|third|then|next|after that|afterwards|finally|before|originally|initially|remaining|rest)\b", re.I)
_SEQUENTIAL_RE = re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|day \d+|week \d+|year \d+|round \d+)\b", re.I)

_SPECIFIC_CUE_WORDS: tuple[str, ...] = (
    "total",
    "remaining",
    "each",
    "per",
    "twice",
    "half",
    "difference",
    "more",
    "less",
    "together",
    "after",
    "before",
    "then",
    "if",
    "respectively",
    "percentage",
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

IMPROVED_STRUCTURAL_FEATURE_NAMES: tuple[str, ...] = (
    "char_count",
    "word_count",
    "sentence_count",
    "avg_sentence_length",
    "avg_word_length",
    "number_count",
    "unique_number_count",
    "number_to_word_ratio",
    "digit_ratio",
    "max_number_log1p",
    "min_number_log1p",
    "number_range_log1p",
    "mean_number_log1p",
    "decimal_count",
    "fraction_count",
    "percentage_count",
    "currency_symbol_count",
    "math_operator_count",
    "parentheses_count",
    "question_mark_count",
    "comma_count",
    "conjunction_count",
    "comparative_count",
    "conditional_count",
    "time_expression_count",
    "unit_expression_count",
)

MATH_COMPLEXITY_FEATURE_NAMES: tuple[str, ...] = (
    "addition_cue_count",
    "subtraction_cue_count",
    "multiplication_cue_count",
    "division_cue_count",
    "distinct_operation_families",
    "has_ratio",
    "has_fraction_or_decimal",
    "has_percentage_cue",
    "has_discount_tax",
    "has_profit_loss",
    "has_average",
    "has_speed_distance_time",
    "has_work_time",
    "has_unit_conversion",
    "has_probability",
    "has_algebraic_relation",
    "has_comparison",
    "multistep_cue_count",
    "sequential_cue_count",
    "has_conditional_reasoning",
    *(f"cue_count_{w}" for w in _SPECIFIC_CUE_WORDS),
    *(f"cue_has_{w}" for w in _SPECIFIC_CUE_WORDS),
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


def _safe_parse_number(token: str) -> float | None:
    """Safely parse numeric token while preventing overflow or NaN/Inf values."""
    try:
        val = float(token.replace(",", ""))
        if not math.isfinite(val):
            return None
        return float(np.clip(val, -1e15, 1e15))
    except (ValueError, OverflowError):
        return None


def _extract_single_question_features(question: str) -> list[float]:
    """Extract legacy 15 structural complexity features from a single question string."""
    text = question.strip()
    if not text:
        return [0.0] * len(STRUCTURAL_FEATURE_NAMES)

    number_tokens = _LEGACY_NUMBER_RE.findall(text)
    parsed = [_safe_parse_number(tok) for tok in number_tokens]
    numeric_values = [abs(v) for v in parsed if v is not None] or [0.0]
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


def _extract_improved_structural_features(question: str) -> list[float]:
    """Extract 26 safe, deterministic structural features from raw question text."""
    text = question.strip()
    if not text:
        return [0.0] * len(IMPROVED_STRUCTURAL_FEATURE_NAMES)

    words = text.split()
    word_count = len(words)
    sentences = [seg for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]
    sentence_count = max(1, len(sentences)) if words else 0

    number_tokens = _SIGNED_NUMBER_RE.findall(text)
    parsed_vals = [v for tok in number_tokens if (v := _safe_parse_number(tok)) is not None]
    abs_vals = [abs(v) for v in parsed_vals]

    unique_nums = len({round(v, 6) for v in parsed_vals})
    max_num_log1p = float(np.log1p(max(abs_vals))) if abs_vals else 0.0
    min_num_log1p = float(np.log1p(min(abs_vals))) if abs_vals else 0.0
    range_log1p = float(np.log1p(max(parsed_vals) - min(parsed_vals))) if len(parsed_vals) >= 2 else 0.0
    mean_num_log1p = float(np.log1p(float(np.mean(abs_vals)))) if abs_vals else 0.0

    digit_count = sum(1 for ch in text if ch.isdigit())
    char_count = len(text)

    return [
        float(char_count),
        float(word_count),
        float(sentence_count),
        float(word_count / sentence_count) if sentence_count > 0 else 0.0,
        float(np.mean([len(w) for w in words])) if words else 0.0,
        float(len(parsed_vals)),
        float(unique_nums),
        float(len(parsed_vals) / word_count) if word_count > 0 else 0.0,
        float(digit_count / char_count) if char_count > 0 else 0.0,
        max_num_log1p,
        min_num_log1p,
        range_log1p,
        mean_num_log1p,
        float(len(_DECIMAL_RE.findall(text))),
        float(len(_PURE_FRACTION_RE.findall(text))),
        float(len(_PERCENT_RE.findall(text))),
        float(len(_CURRENCY_RE.findall(text))),
        float(len(_MATH_OP_RE.findall(text))),
        float(text.count("(") + text.count(")")),
        float(text.count("?")),
        float(text.count(",")),
        float(len(_CONJUNCTION_RE.findall(text))),
        float(len(_COMPARATIVE_RE.findall(text))),
        float(len(_CONDITIONAL_RE.findall(text))),
        float(len(_TIME_EXPR_RE.findall(text))),
        float(len(_UNIT_EXPR_RE.findall(text))),
    ]


def _extract_math_complexity_features(question: str) -> list[float]:
    """Extract lightweight regex/keyword mathematical complexity features."""
    text = question.strip()
    if not text:
        return [0.0] * len(MATH_COMPLEXITY_FEATURE_NAMES)

    add_cnt = len(_ADD_RE.findall(text))
    sub_cnt = len(_SUB_RE.findall(text))
    mul_cnt = len(_MUL_RE.findall(text))
    div_cnt = len(_DIV_RE.findall(text))
    op_families = sum(1 for c in (add_cnt, sub_cnt, mul_cnt, div_cnt) if c > 0)

    lower = text.lower()
    cue_counts = [float(len(re.findall(rf"\b{re.escape(w)}\b", lower))) for w in _SPECIFIC_CUE_WORDS]
    cue_flags = [1.0 if cnt > 0 else 0.0 for cnt in cue_counts]

    return [
        float(add_cnt),
        float(sub_cnt),
        float(mul_cnt),
        float(div_cnt),
        float(op_families),
        float(int(bool(_RATIO_RE.search(text)))),
        float(int(bool(_PURE_FRACTION_RE.search(text) or _DECIMAL_RE.search(text)))),
        float(int(bool(_PERCENT_RE.search(text)))),
        float(int(bool(_DISCOUNT_RE.search(text)))),
        float(int(bool(_PROFIT_LOSS_RE.search(text)))),
        float(int(bool(_AVG_RE.search(text)))),
        float(int(bool(_SPEED_DIST_RE.search(text)))),
        float(int(bool(_WORK_TIME_RE.search(text)))),
        float(int(bool(_UNIT_CONV_RE.search(text)))),
        float(int(bool(_PROB_RE.search(text)))),
        float(int(bool(_ALGEBRA_RE.search(text)))),
        float(int(bool(_COMPARATIVE_RE.search(text)))),
        float(len(_MULTISTEP_RE.findall(text))),
        float(len(_SEQUENTIAL_RE.findall(text))),
        float(int(bool(_CONDITIONAL_RE.search(text)))),
        *cue_counts,
        *cue_flags,
    ]


class QuestionStructuralExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer computing structural complexity features from raw questions."""

    def __init__(self, improved: bool = False) -> None:
        self.improved = improved

    def fit(self, X: Sequence[str], y: object = None) -> QuestionStructuralExtractor:
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        questions = ["" if q is None else str(q) for q in X]
        fn = _extract_improved_structural_features if self.improved else _extract_single_question_features
        rows = [fn(q) for q in questions]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        names = IMPROVED_STRUCTURAL_FEATURE_NAMES if self.improved else STRUCTURAL_FEATURE_NAMES
        return np.asarray(names, dtype=object)


class MathComplexityExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer computing keyword/regex mathematical complexity features."""

    def fit(self, X: Sequence[str], y: object = None) -> MathComplexityExtractor:
        return self

    def transform(self, X: Sequence[str]) -> np.ndarray:
        questions = ["" if q is None else str(q) for q in X]
        rows = [_extract_math_complexity_features(q) for q in questions]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(MATH_COMPLEXITY_FEATURE_NAMES, dtype=object)


def build_feature_pipeline(feature_config: FeatureConfig = FeatureConfig()) -> FeatureUnion:
    """Build the configurable question-only feature extraction pipeline."""
    transformers: list[tuple[str, object]] = []
    weights: dict[str, float] = {}

    if feature_config.include_word_tfidf:
        word_tfidf = TfidfVectorizer(
            ngram_range=feature_config.tfidf_ngram_range,
            min_df=feature_config.tfidf_min_df,
            max_features=feature_config.tfidf_max_features,
            sublinear_tf=feature_config.tfidf_sublinear_tf,
        )
        transformers.append(("tfidf", word_tfidf))
        weights["tfidf"] = feature_config.tfidf_weight

    if feature_config.include_char_tfidf:
        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=feature_config.char_ngram_range,
            min_df=feature_config.char_min_df,
            max_features=feature_config.char_max_features,
            sublinear_tf=feature_config.char_sublinear_tf,
        )
        transformers.append(("char_tfidf", char_tfidf))
        weights["char_tfidf"] = feature_config.char_tfidf_weight

    if feature_config.include_structural:
        structural = Pipeline(
            steps=[
                ("extractor", QuestionStructuralExtractor(improved=feature_config.use_improved_structural)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("structural", structural))
        weights["structural"] = feature_config.structural_weight

    if feature_config.include_math_features:
        math_pipe = Pipeline(
            steps=[
                ("extractor", MathComplexityExtractor()),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("math_complexity", math_pipe))
        weights["math_complexity"] = feature_config.math_weight

    if not transformers:
        raise ValueError("FeatureConfig must enable at least one feature group.")

    return FeatureUnion(transformer_list=transformers, transformer_weights=weights)
