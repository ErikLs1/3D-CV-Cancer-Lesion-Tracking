from analyze_ablation import data, pairs, out
import pandas as pd
import numpy as np

rows = []

for control, variant in pairs:
    a = data[control]
    b = data[variant]

    groups = {
        "start <= 5 mm": a.start_mm <= 5,
        "start 5-10 mm": (
            (a.start_mm > 5) & (a.start_mm <= 10)
        ),
        "start 10-20 mm": (
            (a.start_mm > 10) & (a.start_mm <= 20)
        ),
        "start > 20 mm": a.start_mm > 20,
    }

    for organ in sorted(a.organ.unique()):
        groups[f"Organ: {organ}"] = a.organ == organ

    for group, mask in groups.items():
        x = a.loc[mask]
        y = b.loc[mask]

        if len(x) == 0:
            continue

        rows.append({
            "variant": variant,
            "group": group,
            "lesions": len(x),
            "patients": x.patient.nunique(),
            "control_hit": x.hit.mean() * 100,
            "ablation_hit": y.hit.mean() * 100,
            "delta_hit": (
                y.hit.mean() - x.hit.mean()
            ) * 100,
            "control_median": x.model_mm.median(),
            "ablation_median": y.model_mm.median(),
            "delta_median": (
                y.model_mm.median() -
                x.model_mm.median()
            ),
            "gained": int(
                ((x.hit == 0) & (y.hit == 1)).sum()
            ),
            "lost": int(
                ((x.hit == 1) & (y.hit == 0)).sum()
            ),
        })

results = pd.DataFrame(rows)

results.to_csv(
    out / "subgroup_analysis.csv", index=False
)

print("\n=== REGISTRATION SUBGROUPS ===")
print(
    results[results.group.str.startswith("start")]
    .round(2).to_string(index=False)
)

print("\n=== ORGAN SUBGROUPS ===")
print(
    results[results.group.str.startswith("Organ")]
    .round(2).to_string(index=False)
)

print("\nSUBGROUP ANALYSIS COMPLETED")
