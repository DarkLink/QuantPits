"""Workspace-independent cross-sectional transformations."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from quantpits.utils.ensemble_utils import FAMILY_RERANK, FamilyRerankSpec, parse_family_rerank


def rank_family_members(predictions: pd.DataFrame) -> pd.DataFrame:
    """Rank each model's available scores independently on each session."""
    index = predictions.index
    if (
        not isinstance(index, pd.MultiIndex)
        or index.nlevels != 2
        or set(index.names) != {"datetime", "instrument"}
        or index.has_duplicates
        or predictions.columns.has_duplicates
    ):
        raise ValueError("family_rerank requires unique datetime/instrument rows and model columns")
    values = predictions.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError("family_rerank predictions must contain finite scores or missing values")
    scores = pd.DataFrame(values, index=index, columns=predictions.columns)
    scores = scores.reorder_levels(["datetime", "instrument"]).sort_index()
    return scores.groupby(level="datetime").rank(pct=True)


def combine_family_ranks(member_ranks: pd.DataFrame, spec: FamilyRerankSpec) -> pd.Series:
    """Re-rank family means before combining them with normalized group weights."""
    ranks = pd.DataFrame({
        name: member_ranks[list(models)].mean(axis=1).groupby(level="datetime").rank(pct=True)
        for name, models in spec.groups
    })
    weights = pd.Series(spec.weights, index=ranks.columns)
    supported = ranks.loc[:, weights > 0].notna().any(axis=1)
    filled = ranks.fillna(0.5)
    if weights.nunique() == 1:
        # Match the research reduction order, including floating-point ties.
        final = filled.mean(axis=1)
    else:
        final = filled.mul(weights).sum(axis=1)
    return final.loc[supported].rename("score")


def family_rerank(
    predictions: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    group_weights: Mapping[str, float] | None = None,
) -> pd.Series:
    """Combine raw predictions indexed by session and instrument."""
    config = {
        "method": FAMILY_RERANK,
        "groups": {
            name: list(models) if isinstance(models, (tuple, list)) else models
            for name, models in groups.items()
        },
    }
    if group_weights is not None:
        config["group_weights"] = group_weights
    spec = parse_family_rerank(config)
    return combine_family_ranks(rank_family_members(predictions[list(spec.models)]), spec)
