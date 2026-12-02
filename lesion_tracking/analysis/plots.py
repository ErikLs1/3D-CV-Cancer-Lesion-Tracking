"""
    Pictures: learning curves and example lesions (CT slices with the true, start and predicted point + the heatmap).
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from ..configuration import CENTRE, INPUT_SIZE, OUT_SIZE
from ..crop_keys import CropKey
from ..model.grid import to_cells
from ..model.heatmap import predict_points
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
    ax[1].axhline(log.start_median_mm.iloc[0], color="red", linestyle="--", label="start point, validation")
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
        a.plot(CENTRE, CENTRE, "ro", mfc="none", ms=10, mew=2, label="start point")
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

    fig.suptitle(f"{result.lesion} ({result.organ}): start point {result.start_mm:.1f} mm "
                 f"-> model {result.model_mm:.1f} mm")
    plt.tight_layout()
    plt.savefig(path, dpi=100)
    plt.show()

def plot_examples(encoder, model, val_set, final, config, folder, n=6):
    """plot_lesion() for the first n validation lesions, saved as <folder>/<lesion>.png."""
    dataset = CropDataset(val_set, False, config)
    model.eval()                                       # no dropout, so the picture matches the numbers in `final`
    for i in range(min(n, len(dataset))):
        result = final.iloc[i]
        plot_lesion(encoder, model, dataset[i], result, folder / f"{result.lesion}.png")
    model.train()
