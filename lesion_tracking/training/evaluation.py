"""
    Results on the validation lesions: how good the start point is, the model's errors per group of lesions,
    a patient bootstrap and the final comparison with the dataset's own registration.
"""

import numpy as np
import pandas as pd
import torch

from ..configuration import INPUT_SIZE, LEVELS, VOXEL_MM, CropKey
from ..helpers import cpm, error_mm
from ..model.matching import template_maps, template_points
from .train import evaluate

def start_point_quality(train_set, val_set, methods=None, by=None):
    """How far the start points are from the true follow-up centre.
    methods: {name shown in the table: column with the points}; default our start point and the dataset's registration.
    by: optional column to split the lesions by (e.g. "organ"); the table then has a row per group and an "all" row."""
    if methods is None:
        methods = {"start point": "start", "official registration": "official_reg"}

    rows = {}
    for split, table in [("train", train_set), ("val", val_set)]:
        if table.empty:                     # e.g. only validation lesions were tested
            continue
        groups = [("all", table)]
        if by is not None:
            groups += list(table.groupby(by, dropna=False))
        for group, part in groups:
            for name, column in methods.items():
                diff = error_mm(part, column)
                dist = np.linalg.norm(diff, axis=1)
                key = (split, name) if by is None else (split, group, name)
                rows[key] = {
                    "lesions": len(part),
                    "median mm": np.median(dist),
                    "within 10 mm %": 100 * np.mean(dist <= 10),
                    "within 16 mm %": 100 * np.mean(dist <= 16),     # 16 mm = largest start point error seen in training
                    "in 96 mm crop %": 100 * np.mean(np.all(np.abs(diff) <= INPUT_SIZE / 2 - 2, axis=1)),
                }
    return pd.DataFrame(rows).T.round(1)

@torch.no_grad()
def template_only_errors(encoder, loader, level=2):
    """No training: error (mm) of the best template match at one level, per lesion, in loader order."""
    errors = []
    for batch in loader:
        sim = template_maps(encoder(batch[CropKey.BL_CT]), encoder(batch[CropKey.FU_CT]))[LEVELS.index(level)]
        errors += list(np.linalg.norm(template_points(sim, level) - batch[CropKey.TARGET].numpy(), axis=1) * VOXEL_MM)
    return np.array(errors)

def final_predictions(encoder, model, val_loader, val_set, config):
    """Per validation lesion: model, start point and template-only errors (mm). val_loader must not shuffle."""
    _, final = evaluate(encoder, model, val_loader, val_set, config["sigma_mm"])
    final["improvement_mm"] = final.registration_mm - final.model_mm      # > 0: model better than start point
    final["template_l2_mm"] = template_only_errors(encoder, val_loader)
    return final

def summarise(res):
    """One row of the results table for a group of lesions."""
    return pd.Series({
        "lesions": len(res),
        "reg median mm": res.registration_mm.median(), "model median mm": res.model_mm.median(),
        "reg mean mm": res.registration_mm.mean(), "model mean mm": res.model_mm.mean(),
        "reg CPM@5": cpm(res.registration_mm, 5), "model CPM@5": cpm(res.model_mm, 5),
        "reg CPM@10": cpm(res.registration_mm, 10), "model CPM@10": cpm(res.model_mm, 10),
        "reg CPM@20": cpm(res.registration_mm, 20), "model CPM@20": cpm(res.model_mm, 20),
        "template median mm": res.template_l2_mm.median(), "template CPM@10": cpm(res.template_l2_mm, 10),
        "MED x": res.err_x_mm.median(), "MED y": res.err_y_mm.median(), "MED z": res.err_z_mm.median(),
        "hit %": 100 * res.hit.mean(), "wrong lesion %": 100 * res.wrong_lesion.mean(),
        "model better %": 100 * (res.improvement_mm > 0).mean(),
    })

def results_table(final, edge_mm, min_edge_mm):
    """summarise() for all lesions, the hard ones (start point > 10 mm off, start point at the scan edge) and per organ."""
    final = final.assign(edge_mm=np.asarray(edge_mm))
    groups = {
        "ALL": final,
        "registration > 10 mm": final[final.registration_mm > 10],
        f"reg. point < {min_edge_mm} mm from scan edge": final[final.edge_mm < min_edge_mm],
    }
    groups.update({organ: g for organ, g in final.groupby("organ")})
    return pd.DataFrame({name: summarise(g) for name, g in groups.items() if len(g)}).T.round(1)

def patient_bootstrap(res, n_boot=2000, seed=0):
    """
        Is the model REALLY better than the start point? Resample PATIENTS (lesions of one patient are not
        independent) and look at the 95% interval of the improvement.
    """
    res = res.assign(pid=res.lesion.str.split("_").str[0])
    patients = res.pid.unique()
    groups = {p: g for p, g in res.groupby("pid")}
    rng = np.random.RandomState(seed)

    diffs = []
    for _ in range(n_boot):
        sample = pd.concat([groups[p] for p in rng.choice(patients, len(patients), replace=True)])
        diffs.append({
            "median mm (reg - model)": sample.registration_mm.median() - sample.model_mm.median(),
            "CPM@10 points (model - reg)": cpm(sample.model_mm, 10) - cpm(sample.registration_mm, 10),
        })
    diffs = pd.DataFrame(diffs)

    out = pd.DataFrame({
        "observed": [res.registration_mm.median() - res.model_mm.median(),
                     cpm(res.model_mm, 10) - cpm(res.registration_mm, 10)],
        "95% CI low": diffs.quantile(0.025).values,
        "95% CI high": diffs.quantile(0.975).values,
        "% of resamples model better": (100 * (diffs > 0).mean()).values,
    }, index=diffs.columns)
    return out.round(2)

def final_comparison(val_set, final):
    """On the SAME validation lesions: the dataset's registration vs. our start point alone vs. start point + model."""
    official = np.linalg.norm(error_mm(val_set, "official_reg"), axis=1)
    methods = {
        "official registration": official,
        "landmark start point alone": final.registration_mm.values,
        "landmark start point + model": final.model_mm.values,
    }
    return pd.DataFrame({name: {"median mm": np.median(e), "within 5 mm %": cpm(e, 5), "within 10 mm %": cpm(e, 10),
                                "within 20 mm %": cpm(e, 20)} for name, e in methods.items()}).T


def paired_comparison(a, b, n_boot=2000, seed=0):
    """
        Same lesions, two sets of predictions (two runs, or two settings of one run): how much better is B than A?
        a, b: tables with the columns lesion, model_mm and hit (e.g. validation_predictions.csv of two runs).
        Each lesion is compared with itself, so this sees much smaller gains than comparing two summary tables.
        Patients are resampled (lesions of one patient are not independent). Positive numbers = B is better.
    """
    both = a.merge(b, on="lesion", suffixes=("_a", "_b"))
    both["pid"] = both.lesion.str.split("_").str[0]

    def differences(t):
        return {
            "hit % (B - A)": 100 * (t.hit_b.mean() - t.hit_a.mean()),
            "within 10 mm % (B - A)": cpm(t.model_mm_b, 10) - cpm(t.model_mm_a, 10),
            "median mm (A - B)": t.model_mm_a.median() - t.model_mm_b.median(),
        }

    patients = [g for _, g in both.groupby("pid")]
    rng = np.random.RandomState(seed)
    boot = pd.DataFrame([differences(pd.concat([patients[k] for k in rng.randint(len(patients), size=len(patients))]))
                         for _ in range(n_boot)])

    print(f"{len(both)} lesions in both | hit only by A: {(both.hit_a & ~both.hit_b).sum()}, "
          f"only by B: {(~both.hit_a & both.hit_b).sum()}, by both: {(both.hit_a & both.hit_b).sum()}")
    return pd.DataFrame({
        "observed": differences(both),
        "95% CI low": boot.quantile(0.025),
        "95% CI high": boot.quantile(0.975),
        "% of resamples B better": 100 * (boot > 0).mean(),
    }).round(2)
