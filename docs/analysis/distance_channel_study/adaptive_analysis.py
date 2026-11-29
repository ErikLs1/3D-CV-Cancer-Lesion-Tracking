"""Exploratory adaptive distance scaling on validation predictions."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaling-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--val-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = pd.read_csv(args.baseline).set_index("lesion")

    table = pd.read_pickle(args.val_table)
    table["lesion"] = (
        table["pid"].astype(str) + "_" +
        table["lesion_id"].astype(str)
    )

    shift = table.set_index("lesion")["start_ugi_shift_mm"]

    predictions = {1.0: baseline}

    for alpha in [0.50, 0.75]:
        predictions[alpha] = pd.read_csv(
            args.scaling_dir /
            f"distance_{alpha:.2f}" /
            "validation_predictions.csv"
        ).set_index("lesion")

    assert baseline.index.is_unique

    for alpha, pred in predictions.items():
        assert pred.index.is_unique
        assert set(pred.index) == set(baseline.index)
        predictions[alpha] = pred.loc[baseline.index]

    shift = shift.reindex(baseline.index)
    assert shift.notna().all()

    results = []
    args.output.mkdir(parents=True, exist_ok=True)

    for strong in [0.75, 1.0]:
        for threshold in [10, 15, 20]:
            weak = 0.50
            adapted = shift > threshold

            final = predictions[strong].copy()
            final.loc[adapted] = predictions[weak].loc[adapted]

            good = final.registration_mm <= 10

            results.append({
                "strong_alpha": strong,
                "weak_alpha": weak,
                "threshold_mm": threshold,
                "adapted_lesions": int(adapted.sum()),
                "hit_pct": 100 * final.hit.mean(),
                "median_mm": final.model_mm.median(),
                "mean_mm": final.model_mm.mean(),
                "cpm10": 100 * (final.model_mm <= 10).mean(),
                "wrong_pct": 100 * final.wrong_lesion.mean(),
                "good_start_hit": 100 * final.hit[good].mean(),
                "bad_start_hit": 100 * final.hit[~good].mean(),
                "gained": int((final.hit & ~baseline.hit).sum()),
                "lost": int((~final.hit & baseline.hit).sum()),
            })

    summary = pd.DataFrame(results)
    summary.to_csv(
        args.output / "adaptive_summary.csv",
        index=False
    )

    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
