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

def start_point_quality(train_set, val_set):
    """How far the start point and the dataset's registration are from the true follow-up centre."""
    rows = {}
    for split, table in [("train", train_set), ("val", val_set)]:
        for name, column in [("start point", "start"), ("official registration", "official_reg")]:
            diff = error_mm(table, column)
            dist = np.linalg.norm(diff, axis=1)
            rows[(split, name)] = {
                "lesions": len(table),
                "median mm": np.median(dist),
                "within 10 mm %": 100 * np.mean(dist <= 10),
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

