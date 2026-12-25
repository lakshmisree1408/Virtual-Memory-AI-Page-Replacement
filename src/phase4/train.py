"""Deterministic CPU training for isolated E1/E2/E3 checkpoints."""
from __future__ import annotations
import csv, math, random, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.phase2.model import loss_function
from .configurations import EPOCHS, SEED, get_configuration
from .data import INPUTS, load_master, select_configuration
from .model import ConfigurableReuseGRU, save_candidate


def tensor_dataset(arrays):
    return TensorDataset(*(torch.from_numpy(arrays[key]) for key in (*INPUTS, "target_log", "censored")))


@torch.inference_mode()
def measure(model, arrays, batch_size=512):
    model.eval(); total = 0.0; predictions = []
    for a, b, c, d, y, censor in DataLoader(tensor_dataset(arrays), batch_size=batch_size):
        prediction = model(a, b, c, d); total += loss_function(prediction, y, censor).item() * len(y)
        predictions.append(prediction.clamp(0, math.log1p(100000)).expm1().numpy())
    predicted = np.concatenate(predictions); exact = ~arrays["censored"]; truth = arrays["target_bound"].astype(float)
    error = predicted[exact] - truth[exact]
    return {"loss": total / len(truth), "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error ** 2))), "examples": len(truth),
            "uncensored": int(exact.sum()), "censored": int((~exact).sum())}


def fit(root: Path, identifier: str, epochs=EPOCHS, seed=SEED):
    root = Path(root); config = get_configuration(identifier)
    train = select_configuration(load_master(root / "dataset/phase4/master_train.npz"), identifier)
    validation = select_configuration(load_master(root / "dataset/phase4/master_validation.npz"), identifier)
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = ConfigurableReuseGRU(identifier)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
    loader = DataLoader(tensor_dataset(train), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    best_loss = math.inf; best_state = None; best_epoch = None; history = []; start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train(); online = 0.0
        for a, b, c, d, y, censor in loader:
            optimizer.zero_grad(set_to_none=True); prediction = model(a, b, c, d)
            loss = loss_function(prediction, y, censor); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); online += loss.item() * len(y)
        train_metrics = measure(model, train); validation_metrics = measure(model, validation)
        row = {"epoch": epoch, "online_training_loss": online / len(train["target_log"]),
               **{f"train_{k}": v for k, v in train_metrics.items()},
               **{f"validation_{k}": v for k, v in validation_metrics.items()}}
        history.append(row)
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]; best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    duration = time.perf_counter() - start; model.load_state_dict(best_state); model.eval()
    metadata = {"schema": "phase4.checkpoint.v1", "configuration": identifier,
                "feature_schema": config.to_dict(), "seed": seed, "epochs": epochs,
                "selected_epoch": best_epoch, "selection": "minimum combined GCC/SWIM validation censored Smooth L1 loss",
                "learning_rate": .002, "batch_size": 256, "weight_decay": .0001,
                "parameter_count": sum(p.numel() for p in model.parameters()), "training_seconds": duration,
                "device": "cpu", "torch_version": str(torch.__version__), "numpy_version": str(np.__version__)}
    save_candidate(root / f"models/phase4/gru_{identifier.lower()}.pt", model, metadata)
    out = root / "results/phase4"; out.mkdir(parents=True, exist_ok=True)
    with (out / f"training_metrics_{identifier.lower()}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0])); writer.writeheader(); writer.writerows(history)
    return metadata, history
