"""Questionnaire scoring: DASS-21, SCS, FFMQ-SF and WHOQOL-BREF (Section 3.6).

Input is a data frame with one row per participant and time point and item columns named
``<scale>_<item>`` (for example ``dass_1``). Item keys live in ``configs/scales.yaml``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "scales.yaml"
PREFIX = {"dass21": "dass", "scs": "scs", "ffmq_sf": "ffmq", "whoqol_bref": "whoqol"}


def load_keys(path: str | Path = CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def _items(df: pd.DataFrame, prefix: str, numbers: list[int]) -> pd.DataFrame:
    cols = [f"{prefix}_{i}" for i in numbers]
    missing = [c for c in cols if c not in df]
    if missing:
        raise KeyError(f"missing item columns: {missing[:5]}")
    return df[cols].astype(float)


def score_scale(df: pd.DataFrame, scale: str, keys: dict | None = None) -> pd.DataFrame:
    """Subscale scores for one questionnaire. Out-of-range items raise; missing items stay NaN."""
    keys = keys or load_keys()
    spec = keys[scale]
    if not spec.get("verified", False):
        warnings.warn(f"The {scale} item key is not verified; check configs/scales.yaml against your form.",
                      stacklevel=2)
    prefix = PREFIX[scale]
    lo, hi = spec["min"], spec["max"]
    out = pd.DataFrame(index=df.index)
    for name, numbers in spec["subscales"].items():
        items = _items(df, prefix, numbers)
        bad = ((items < lo) | (items > hi)).to_numpy() & items.notna().to_numpy()
        if bad.any():
            raise ValueError(f"{scale}.{name}: responses outside {lo}-{hi}")
        rev = [f"{prefix}_{i}" for i in numbers if i in spec.get("reverse", [])]
        items[rev] = lo + hi - items[rev]
        mean = items.mean(axis=1, skipna=False)
        if spec["score"] == "whoqol":
            mean = (4 * mean - 4) * 100 / 16
        out[f"{scale}_{name}"] = mean
    return out


def score_all(df: pd.DataFrame, keys: dict | None = None) -> pd.DataFrame:
    keys = keys or load_keys()
    id_cols = [c for c in ("participant_id", "group", "time") if c in df]
    scored = [score_scale(df, s, keys) for s in keys if any(c.startswith(PREFIX[s] + "_") for c in df)]
    return pd.concat([df[id_cols]] + scored, axis=1)


def cronbach_alpha(items: pd.DataFrame) -> float:
    """Cronbach's alpha over complete rows."""
    x = items.dropna().to_numpy(dtype=float)
    k = x.shape[1]
    if k < 2 or len(x) < 2:
        return float("nan")
    item_var = x.var(axis=0, ddof=1).sum()
    total_var = x.sum(axis=1).var(ddof=1)
    return float(k / (k - 1) * (1 - item_var / total_var))


def subscale_alphas(df: pd.DataFrame, scale: str, keys: dict | None = None) -> dict[str, float]:
    keys = keys or load_keys()
    spec = keys[scale]
    prefix = PREFIX[scale]
    out = {}
    for name, numbers in spec["subscales"].items():
        items = _items(df, prefix, numbers)
        rev = [f"{prefix}_{i}" for i in numbers if i in spec.get("reverse", [])]
        items[rev] = spec["min"] + spec["max"] - items[rev]
        out[name] = cronbach_alpha(items) if len(numbers) > 1 else np.nan
    return out
