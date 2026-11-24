"""
    Pictures: learning curves and example lesions (CT slices with the true, start and predicted point + the heatmap).
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from ..configuration import CENTRE, INPUT_SIZE, OUT_SIZE, CropKey
from ..model.heatmap import predict_points, to_cells
from ..training.train import CropDataset, run_model

def plot_learning_curves(log, path):
    """Loss and median error per epoch (log = the table returned by train())."""
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    ax[0].plot(log.epoch, log.train_loss, label="train")
    ax[0].plot(log.epoch, log.val_loss, label="validation")
    ax[0].plot(log.epoch, log.train_check_loss, label="train, no shift (compare with validation)")
    ax[0].set_title("Loss (lower is better)")
    ax[1].plot(log.epoch, log.train_median_mm, label="model, train")
    ax[1].plot(log.epoch, log.val_median_mm, label="model, validation")
    ax[1].axhline(log.reg_median_mm.iloc[0], color="red", linestyle="--", label="registration, validation")
    ax[1].set_title("Median error in mm (lower is better)")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend()
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()

def plot_lesion(encoder, model, item, result, path):
    """One lesion: slice through the TRUE centre, through the PREDICTED centre, and the heatmap on that slice."""
    batch = {k: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for k, v in item.items()}
    with torch.no_grad():
        logits = run_model(encoder, model, batch)
    pred, t = predict_points(logits)[0], item[CropKey.TARGET].numpy()
    heat = F.softmax(logits.flatten(1), 1).view_as(logits)[0].cpu().numpy()
    image = item[CropKey.FU_CT].numpy()
    lo, hi = np.percentile(image, [1, 99])

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    for a, z, title in [(ax[0], t[2], "slice of the TRUE centre"), (ax[1], pred[2], "slice of the PREDICTED centre")]:
        z = int(np.clip(round(z), 0, INPUT_SIZE - 1))
        a.imshow(image[:, :, z].T, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        a.plot(t[0], t[1], "gx", ms=12, mew=3, label="true")
        a.plot(CENTRE, CENTRE, "ro", mfc="none", ms=10, mew=2, label="registration")
        a.plot(pred[0], pred[1], "y+", ms=14, mew=3, label="model")
        a.set_title(f"{title} (z = {z})")
        a.axis("off")

    z_cell = int(np.clip(round(to_cells(pred[2])), 0, OUT_SIZE - 1))
    ax[2].imshow(heat[:, :, z_cell].T, cmap="hot", origin="lower", extent=(-0.5, INPUT_SIZE - 0.5, -0.5, INPUT_SIZE - 0.5))
    ax[2].plot(t[0], t[1], "gx", ms=12, mew=3)
    ax[2].plot(pred[0], pred[1], "c+", ms=14, mew=3)
    ax[2].set_title("heatmap on the predicted slice (bright = likely)")
    ax[2].axis("off")
    ax[0].legend(loc="lower right", fontsize=8)

    fig.suptitle(f"{result.lesion} ({result.organ}): registration {result.registration_mm:.1f} mm "
                 f"-> model {result.model_mm:.1f} mm")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.show()

def plot_examples(encoder, model, val_set, final, config, fingerprint, folder, n=6):
    """plot_lesion() for the first n validation lesions, saved as <folder>/<lesion>.png."""
    dataset = CropDataset(val_set, False, config, fingerprint)
    model.eval()                                       # no dropout, so the picture matches the numbers in `final`
    for i in range(min(n, len(dataset))):
        result = final.iloc[i]
        plot_lesion(encoder, model, dataset[i], result, folder / f"{result.lesion}.png")
    model.train()

# Detector effect: the same validation lesions with the plain head (main-9) and the head that also gets the lesion
# detector's map (main-25). Shows where each head puts its point and why the map moves it onto the lesion.
def pick_detector_examples(old, new, n_gained=6, n_lost=2):
    """Lesions to draw: the biggest wins (old head missed, new head hit, sorted by how many mm it gained) and, to stay
    honest, a few losses (old hit, new missed). old, new: validation_predictions tables (lesion, model_mm, hit)."""
    both = old.merge(new, on="lesion", suffixes=("_old", "_new"))
    gain = both.model_mm_old - both.model_mm_new
    gained = both[~both.hit_old & both.hit_new].assign(gain=gain).sort_values("gain", ascending=False)
    lost = both[both.hit_old & ~both.hit_new].assign(gain=gain).sort_values("gain")
    return list(gained.lesion[:n_gained]) + list(lost.lesion[:n_lost])


def plot_detector_overview(old, new, path):
    """All validation lesions. Left: error of every lesion before (grey, plain head) and after (colour, head with the
    detector map), against its start point error. Right: hit rate per start point group and organ."""
    both = old.merge(new, on="lesion", suffixes=("_old", "_new"))
    start = both.registration_mm_new.clip(lower=0.3)
    fig, ax = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw={"width_ratios": [1.1, 1]})

    a = ax[0]
    for x, y0, y1 in zip(start, both.model_mm_old.clip(lower=0.3), both.model_mm_new.clip(lower=0.3)):
        a.plot([x, x], [y0, y1], color="green" if y1 < y0 else "red", alpha=0.35, lw=1)
    a.scatter(start, both.model_mm_old.clip(lower=0.3), s=14, color="grey", label="without detector (main-9)")
    a.scatter(start, both.model_mm_new.clip(lower=0.3), s=18, c=np.where(both.hit_new, "tab:blue", "tab:orange"),
              label="with detector map (blue = inside lesion)")
    lim = [0.3, max(start.max(), both.model_mm_old.max(), both.model_mm_new.max()) * 1.2]
    a.plot(lim, lim, "k--", lw=1, label="no change from start point")
    a.axvline(10, color="k", lw=0.6, alpha=0.4)
    a.axhline(10, color="k", lw=0.6, alpha=0.4)
    a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="start point error (mm)",
          ylabel="final point error (mm)", title="Every validation lesion: below the dashed line = model moved closer")
    a.legend(loc="upper left", fontsize=9)

    groups = {"all": np.ones(len(both), bool), "start ≤ 10 mm": both.registration_mm_new <= 10,
              "start > 10 mm": both.registration_mm_new > 10}
    groups.update({o: both.organ_new == o for o in ["Liver", "Lung", "Lymph node", "Soft tissue / Skin"]})
    names = [f"{g}\n(n={int(np.sum(m))})" for g, m in groups.items()]
    x = np.arange(len(groups))
    for k, (col, label, colour) in enumerate([("hit_old", "without detector (main-9)", "grey"),
                                              ("hit_new", "with detector map", "tab:blue")]):
        vals = [100 * both[col][np.asarray(m)].mean() for m in groups.values()]
        bars = ax[1].bar(x + (k - 0.5) * 0.38, vals, 0.38, label=label, color=colour)
        ax[1].bar_label(bars, fmt="%.0f", fontsize=8)
    ax[1].set_xticks(x, names, fontsize=8)
    ax[1].set(ylim=(0, 105), ylabel="hit % (point inside the lesion)", title="Hit rate per group")
    ax[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.show()


def plot_detector_lesion(encoder, old_model, new_model, item, row_old, row_new, path):
    """One lesion, four panels on the follow-up crop (96 mm window around the start point):
    CT slice through the true centre with the start point and both predictions, the detector map on that slice, and
    both heatmaps (maximum over all slices, so a peak on another slice still shows)."""
    batch = {k: (v[None] if torch.is_tensor(v) else torch.tensor([v])) for k, v in item.items()}
    with torch.no_grad():
        logits = {"old": run_model(encoder, old_model, batch), "new": run_model(encoder, new_model, batch)}
    pred = {k: predict_points(v)[0] for k, v in logits.items()}
    heat = {k: F.softmax(v.flatten(1).float(), 1).view_as(v)[0].cpu().numpy() for k, v in logits.items()}
    t, s = item[CropKey.TARGET].numpy(), item[CropKey.REG_VOXEL].numpy()
    z = int(np.clip(round(t[2]), 0, INPUT_SIZE - 1))
    image = item[CropKey.FU_CT].numpy()[:, :, z].T
    lo, hi = np.percentile(item[CropKey.FU_CT].numpy(), [1, 99])
    own = item[CropKey.FU_MASK].numpy()[:, :, z].T
    others = ((item[CropKey.FU_LAB].numpy()[:, :, z] > 0).T & ~own)
    det = item[CropKey.LESION_MAP].numpy()[:, :, z].T

    def points(a, legend=False):
        a.plot(*s[:2], "ro", mfc="none", ms=11, mew=2, label=f"start point ({row_new.registration_mm:.1f} mm)")
        a.plot(*pred["old"][:2], "cx", ms=11, mew=2.5,
               label=f"without detector ({row_old.model_mm:.1f} mm, z {pred['old'][2] - z:+.0f})")
        a.plot(*pred["new"][:2], "y+", ms=15, mew=3,
               label=f"with detector ({row_new.model_mm:.1f} mm, z {pred['new'][2] - z:+.0f})")
        for k, c in (("old", "c"), ("new", "y")):
            a.annotate("", xy=pred[k][:2], xytext=s[:2], arrowprops=dict(arrowstyle="->", color=c, lw=1.5))
        if legend:
            a.legend(loc="lower left", fontsize=7, framealpha=0.8)

    fig, ax = plt.subplots(1, 4, figsize=(22, 5.8))
    extent = (-0.5, INPUT_SIZE - 0.5, -0.5, INPUT_SIZE - 0.5)
    for a in ax[:2]:
        a.imshow(image, cmap="gray", vmin=lo, vmax=hi, origin="lower")
        if own.any():
            a.contour(own, levels=[0.5], colors="lime", linewidths=1.5)
        if others.any():
            a.contour(others, levels=[0.5], colors="lime", linewidths=0.8, linestyles="dashed")
    ax[0].set_title(f"follow-up CT, slice of the true centre (z = {z})\nsolid green = tracked lesion, dashed = others")
    ax[1].imshow(np.ma.masked_less(det, 0.1), cmap="autumn", vmin=0, vmax=1, alpha=0.55, origin="lower")
    ax[1].set_title("detector map on the same slice\n(red/yellow = detector says lesion)")
    for a, k, title in [(ax[2], "old", "heatmap WITHOUT detector (main-9)"), (ax[3], "new", "heatmap WITH detector map")]:
        a.imshow(heat[k].max(2).T, cmap="hot", origin="lower", extent=extent)
        a.contour(item[CropKey.FU_MASK].numpy().max(2).T, levels=[0.5], colors="lime", linewidths=1)
        a.set_title(f"{title}\nmax over all slices (bright = likely)")
    for i, a in enumerate(ax):
        points(a, legend=(i == 0))
        a.set_xlim(extent[:2])
        a.set_ylim(extent[2:])
        a.axis("off")

    verdict = lambda r: "HIT" if r.hit else "miss"
    fig.suptitle(f"{row_new.lesion} ({row_new.organ}): start {row_new.registration_mm:.1f} mm -> without detector "
                 f"{row_old.model_mm:.1f} mm ({verdict(row_old)}) -> with detector {row_new.model_mm:.1f} mm "
                 f"({verdict(row_new)})", fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(path, dpi=100)
    plt.show()


def plot_detector_effect(encoder, old_model, new_model, val_set, old, new, config, folder, lesions=None,
                         fingerprint=None):
    """plot_detector_lesion() for the chosen lesions (default: pick_detector_examples), saved as <folder>/<lesion>.png.
    val_set and config must be the detector run's (config 'lesion_map' set), so the items carry the detector map."""
    folder.mkdir(parents=True, exist_ok=True)
    dataset = CropDataset(val_set, False, config, fingerprint)
    position = {lesion: i for i, lesion in enumerate(new.lesion)}       # new = final of this run, same order as val_set
    old_rows = old.set_index("lesion")
    old_model.eval()
    new_model.eval()
    for lesion in lesions or pick_detector_examples(old, new):
        i = position[lesion]
        row_old = old_rows.loc[lesion].copy()
        row_old["lesion"] = lesion
        plot_detector_lesion(encoder, old_model, new_model, dataset[i], row_old, new.iloc[i], folder / f"{lesion}.png")
    new_model.train()
