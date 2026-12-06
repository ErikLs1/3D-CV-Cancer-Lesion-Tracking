import os
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(os.environ["LESION_TRACKING_PROJECT"]) / "runs"
out = root / "ablation_analysis"
out.mkdir(exist_ok=True)

runs = {
    "baseline": "ablation_baseline_20261205_223552",
    "no_detector": "ablation_no_detector_20261205_223551",
    "no_template": "ablation_no_template_20261205_223552",
    "no_mask_loss": "ablation_no_mask_loss_20261205_223558",
    "no_fu_features": "ablation_no_fu_features_20261205_223557",
    "shift_control": "ablation_shift_control_20261205_224112",
    "no_shift": "ablation_no_shift_20261205_224112",
}

data = {}

for name, folder in runs.items():
    df = pd.read_csv(root / folder / "validation_predictions.csv")
    df = df.sort_values("lesion").reset_index(drop=True)
    df["patient"] = df.lesion.str.rsplit("_", n=1).str[0]
    data[name] = df

ref = data["baseline"]

for name, df in data.items():
    assert len(df) == 182
    assert df.lesion.is_unique
    assert df.lesion.equals(ref.lesion)
    assert df.organ.equals(ref.organ)
    assert np.allclose(df.start_mm, ref.start_mm)

groups = [
    np.flatnonzero(ref.patient.to_numpy() == p)
    for p in ref.patient.unique()
]

assert len(groups) == 26

rng = np.random.default_rng(42)
samples = [
    np.concatenate([groups[i] for i in
        rng.integers(0, len(groups), len(groups))])
    for _ in range(10000)
]

def metrics(hit, err):
    return np.array([
        hit.mean() * 100,
        (err <= 5).mean() * 100,
        (err <= 10).mean() * 100,
        np.median(err),
        np.mean(err),
    ])

names = [
    "Hit_pp",
    "CPM5_pp",
    "CPM10_pp",
    "Median_mm",
    "Mean_mm",
]

pairs = [
    ("baseline", "no_detector"),
    ("baseline", "no_template"),
    ("baseline", "no_mask_loss"),
    ("baseline", "no_fu_features"),
    ("shift_control", "no_shift"),
]

rows = []
transitions = []

for control, variant in pairs:
    a = data[control]
    b = data[variant]

    ah = a.hit.to_numpy(dtype=bool)
    bh = b.hit.to_numpy(dtype=bool)

    ae = a.model_mm.to_numpy()
    be = b.model_mm.to_numpy()

    observed = metrics(bh, be) - metrics(ah, ae)

    boot = np.array([
        metrics(bh[idx], be[idx]) -
        metrics(ah[idx], ae[idx])
        for idx in samples
    ])

    low, high = np.percentile(
        boot, [2.5, 97.5], axis=0
    )

    for i, metric in enumerate(names):
        rows.append({
            "control": control,
            "variant": variant,
            "metric": metric,
            "delta": observed[i],
            "CI_low": low[i],
            "CI_high": high[i],
            "excludes_zero": bool(
                low[i] > 0 or high[i] < 0
            ),
        })

    gained = ~ah & bh
    lost = ah & ~bh

    transitions.append({
        "variant": variant,
        "both_hit": int((ah & bh).sum()),
        "gained": int(gained.sum()),
        "lost": int(lost.sum()),
        "both_missed": int((~ah & ~bh).sum()),
    })

    details = pd.DataFrame({
        "lesion": a.lesion,
        "patient": a.patient,
        "organ": a.organ,
        "start_mm": a.start_mm,
        "control_hit": ah,
        "ablation_hit": bh,
        "control_mm": ae,
        "ablation_mm": be,
        "delta_mm": be - ae,
    })

    details.loc[gained].to_csv(
        out / f"{variant}_gained.csv", index=False
    )
    details.loc[lost].to_csv(
        out / f"{variant}_lost.csv", index=False
    )

results = pd.DataFrame(rows)
changes = pd.DataFrame(transitions)

results.to_csv(out / "bootstrap_results.csv", index=False)
changes.to_csv(out / "hit_transitions.csv", index=False)

print("\n=== PAIRED PATIENT BOOTSTRAP ===")
print(results.round(3).to_string(index=False))

print("\n=== HIT TRANSITIONS ===")
print(changes.to_string(index=False))

print("\nResults saved to:", out)
print("ANALYSIS COMPLETED")
