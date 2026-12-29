import json
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch

from nif_torch.data.dataset import NIFDataModule
from nif_torch.models.nif import NIFModule


def angles(predicted, target):
    """Signed orientation matters. A reversed normal has 180 degrees of error."""
    predicted = np.asarray(predicted, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if not np.isfinite(predicted).all():
        raise ValueError("Cannot evaluate non-finite predictions")
    cross = np.linalg.norm(np.cross(predicted, target), axis=1)
    dot = np.sum(predicted * target, axis=1)
    degrees = np.degrees(np.arctan2(cross, dot))
    # A missing direction counts as a failure, never as a perfect match.
    return np.where(np.linalg.norm(predicted, axis=1) == 0, 180.0, degrees)


def summarize(errors):
    return {
        "mean_deg": float(errors.mean()),
        "median_deg": float(np.median(errors)),
        "p95_deg": float(np.percentile(errors, 95)),
        "within_5_deg_pct": float(100 * (errors <= 5).mean()),
    }


@torch.inference_mode()
def evaluate(model, loader, output):
    inputs, targets, predictions = [], [], []
    model.eval()
    for x, y in loader:
        inputs.append(x)
        targets.append(y)
        predictions.append(model(x))
    points, truth, predicted = (
        torch.cat(batches).numpy() for batches in (inputs, targets, predictions)
    )
    learned = angles(predicted, truth)
    radial = angles(points, truth)
    np.savez_compressed(
        output / "test.npz",
        points=points,
        truth=truth,
        predicted=predicted,
        learned_deg=learned,
        radial_deg=radial,
    )
    return {"network": summarize(learned), "radial": summarize(radial)}


def train_nif(cfg):
    seed = cfg.get("seed", 42)
    pl.seed_everything(seed, workers=True)
    output = Path(cfg.get("output", "runs/sphere"))
    output.mkdir(parents=True, exist_ok=True)
    model = NIFModule(cfg["shape_net"], cfg["parameter_net"])
    data = NIFDataModule(
        cfg["data_path"],
        cfg["n_feature"],
        cfg["n_target"],
        cfg["batch_size"],
        seed=seed,
    )
    checkpoint = pl.callbacks.ModelCheckpoint(
        dirpath=output,
        filename="best",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        enable_version_counter=False,
    )
    trainer = pl.Trainer(
        accelerator=cfg.get("accelerator", "cpu"),
        devices=1,
        max_epochs=cfg["epochs"],
        deterministic=True,
        logger=False,
        enable_progress_bar=False,
        callbacks=[checkpoint],
    )
    trainer.fit(model, datamodule=data)
    if not checkpoint.best_model_path or not torch.isfinite(
        checkpoint.best_model_score
    ):
        raise RuntimeError("Training produced no finite validation checkpoint")
    best = NIFModule.load_from_checkpoint(
        checkpoint.best_model_path, map_location="cpu", weights_only=True
    )
    report = {
        "config": cfg,
        "counts": {
            "train": len(data.train_dataset),
            "validation": len(data.val_dataset),
            "test": len(data.test_dataset),
        },
        "validation_mse": checkpoint.best_model_score.item(),
        **evaluate(best, data.test_dataloader(), output),
    }
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n"
    )
    print(json.dumps(report, indent=2, default=str))
    return report
