"""
    Results of the final model: errors per lesion, the results table per group (all, hard cases, organ) and
    95% confidence intervals (patient bootstrap).
"""

import numpy as np
import pandas as pd

from ..helpers import cpm
from .train import evaluate


def final_predictions(encoder, model, val_loader, val_set, config):
    """Errors (mm) of the model and of the start point for every lesion. The loader must not shuffle."""
    _, final = evaluate(encoder, model, val_loader, val_set, config["sigma_mm"])
    final["improvement_mm"] = final.start_mm - final.model_mm
    return final


def summarise(res):
    """One row of the results table for a group of lesions."""
    return pd.Series({
        "lesions": len(res),
        "start median mm": res.start_mm.median(), "model median mm": res.model_mm.median(),
        "start mean mm": res.start_mm.mean(), "model mean mm": res.model_mm.mean(),
        "start CPM@5": cpm(res.start_mm, 5), "model CPM@5": cpm(res.model_mm, 5),
        "start CPM@10": cpm(res.start_mm, 10), "model CPM@10": cpm(res.model_mm, 10),
        "start CPM@20": cpm(res.start_mm, 20), "model CPM@20": cpm(res.model_mm, 20),
        "MED x": res.err_x_mm.median(), "MED y": res.err_y_mm.median(), "MED z": res.err_z_mm.median(),
        "start hit %": 100 * res.start_hit.mean(), "hit %": 100 * res.hit.mean(),
        "start wrong lesion %": 100 * res.start_wrong_lesion.mean(), "wrong lesion %": 100 * res.wrong_lesion.mean(),
        "model better %": 100 * (res.improvement_mm > 0).mean(),
    })


def results_table(final, edge_mm, min_edge_mm):
    """summarise() for all lesions, by start point error, for start points at the scan edge and per organ."""
    final = final.assign(edge_mm=np.asarray(edge_mm))
    groups = {
        "ALL": final,
        "start point <= 10 mm off": final[final.start_mm <= 10],
        "start point > 10 mm off": final[final.start_mm > 10],
        f"start point < {min_edge_mm} mm from scan edge": final[final.edge_mm < min_edge_mm],
    }
    groups.update({organ: g for organ, g in final.groupby("organ")})
    return pd.DataFrame({name: summarise(g) for name, g in groups.items() if len(g)}).T.round(1)


def patient_bootstrap_ci(final, metric, n_boot=10_000, seed=0):
    """
        95% confidence interval of metric(table). The patients are resampled with replacement n_boot times, because
        lesions of the same patient share the same scans and are not independent.
    """
    pid = final.lesion.str.rsplit("_", n=1).str[0]
    groups = [g for _, g in final.groupby(pid)]
    rng = np.random.default_rng(seed)
    stats = [metric(pd.concat([groups[i] for i in rng.integers(len(groups), size=len(groups))]))
             for _ in range(n_boot)]
    return np.percentile(stats, [2.5, 97.5])


CI_METRICS = {
    "hit %": lambda d: 100 * d.hit.mean(),
    "hit gain over start point": lambda d: 100 * (d.hit.mean() - d.start_hit.mean()),
    "median error drop mm (start - model)": lambda d: d.start_mm.median() - d.model_mm.median(),
    "CPM@5 gain over start point": lambda d: cpm(d.model_mm, 5) - cpm(d.start_mm, 5),
    "CPM@10 gain over start point": lambda d: cpm(d.model_mm, 10) - cpm(d.start_mm, 10),
}


def confidence_intervals(final, n_boot=10_000, seed=0):
    """Value and 95% CI of every CI_METRICS entry. A gain is real when its interval does not include 0."""
    rows = {}
    for name, metric in CI_METRICS.items():
        lo, hi = patient_bootstrap_ci(final, metric, n_boot, seed)
        rows[name] = {"value": metric(final), "CI low": lo, "CI high": hi}
    return pd.DataFrame(rows).T.round(1)
