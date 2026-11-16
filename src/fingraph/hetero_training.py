"""One chronological gradient-accumulation epoch for all three models."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .hetero_models import MODELS, MemoryBank, make_model
from .hetero_evaluation import predict, validation_ap, validation_loss, summarize, by_step


@dataclass(frozen=True)
class TrainConfig:
    hidden_dim: int = 64
    dropout: float = .3
    learning_rate: float = .001
    weight_decay: float = .0001
    epochs: int = 120
    patience: int = 20
    min_delta: float = 1e-5
    weight_multiplier: float = 1.
    seed: int = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_counts(prepared):
    y = torch.cat([s.y for step, s in prepared.snapshots.items()
                   if step <= prepared.train_end])
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    if min(n0, n1) == 0:
        raise ValueError("Training must contain both known classes")
    return n0, n1


def weighted_sum(result, y, weight):
    mask = y >= 0
    if not mask.any():
        return None
    if result.class_logits is not None:
        return F.cross_entropy(result.class_logits[mask], y[mask],
                               weight=weight, reduction="sum")
    return F.binary_cross_entropy_with_logits(
        result.logits[mask], y[mask].float(),
        pos_weight=weight[1], reduction="sum")


def train_epoch(model, prepared, optimizer, weight, denominator, device, d):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    bank = MemoryBank(len(prepared.addresses), d) if getattr(model, "temporal", False) else None
    total = 0.
    for step in range(1, prepared.train_end + 1):
        s = prepared.snapshots[step].to(device)
        r = model(s, bank.read(s) if bank else None)
        if not torch.isfinite(r.logits).all():
            raise FloatingPointError(f"Non-finite logits at step {step}")
        loss = weighted_sum(r, s.y, weight)
        if loss is not None:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            (loss / denominator).backward()
            total += float(loss.detach())
        if bank is not None:
            if not torch.isfinite(r.addr_z).all():
                raise FloatingPointError(f"Non-finite memory at step {step}")
            bank.commit(s, r)
        del s, r, loss
    for param in model.parameters():
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise FloatingPointError("Non-finite gradient")
    optimizer.step()
    return total / denominator


def atomic_torch(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def atomic_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def fit(name, prepared, out_dir, config=TrainConfig(), device="cpu", resume=False, memory_ablation=False):
    """Fit only on train steps; early-stop on the subsequent development period.

    Resume from last.pt only for the same configuration and prepared dataset.
    No test inference or model selection on steps 42–49 here.
    """
    device = torch.device(device)
    if name not in MODELS:
        raise ValueError(f"Not a main model: {name}")
    if memory_ablation and name != "RATH-Temporal":
        raise ValueError("Memory ablation is RATH-only")
    end = max(prepared.snapshots)
    if not prepared.train_end < end <= 41:
        raise ValueError("Use a development split ending no later than 41")
    if set(prepared.snapshots) != set(range(1, end + 1)):
        raise ValueError("Missing chronological snapshots")
    if min(config.epochs, config.patience) < 1 or config.weight_multiplier <= 0:
        raise ValueError("Invalid training configuration")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    if last.exists() and not resume:
        raise FileExistsError(f"Run already exists: {out}; use resume=True or a new folder")
    if resume and not last.exists():
        raise FileNotFoundError(last)
    set_seed(config.seed)
    model = make_model("RATH-Static" if memory_ablation else name,
                       len(prepared.feature_names), d=config.hidden_dim,
                       dropout=config.dropout,
                       use_history=True if memory_ablation else None).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.learning_rate,
                           weight_decay=config.weight_decay)
    n0, n1 = class_counts(prepared)
    pos_weight = n0 / n1 * config.weight_multiplier
    weight = torch.tensor([1., pos_weight], device=device)
    denominator = n0 + pos_weight * n1
    meta = {"model": name, "config": asdict(config), "train_end": prepared.train_end,
            "valid_end": end, "features": list(prepared.feature_names),
            "feature_mode": prepared.feature_mode, "audit": prepared.audit,
            "train_licit": n0, "train_illicit": n1, "positive_weight": pos_weight,
            "device": str(device), "torch_version": str(torch.__version__),
            "parameters": sum(p.numel() for p in model.parameters())}
    if memory_ablation:
        meta["memory_ablation"] = True
    history, best, best_ep, bad, best_state = [], -1., 0, 0, None
    if resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["meta"] != meta:
            raise ValueError("Resume metadata mismatch; use a new run directory")
        model.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer"])
        history, best, best_ep, bad = (ck[k] for k in ("history", "best", "best_ep", "bad"))
        best_state = ck["best_state"]
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
    atomic_json(meta, out / "config.json")
    for epoch in range(len(history) + 1, config.epochs + 1):
        if bad >= config.patience:
            break
        start = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        loss = train_epoch(model, prepared, opt, weight, denominator, device, config.hidden_dim)
        val = predict(model, prepared, prepared.train_end + 1, end, device, config.hidden_dim)
        ap = validation_ap(val)
        improved = ap > best + config.min_delta
        if improved:
            best, best_ep, bad = ap, epoch, 0
            best_state = cpu_state(model)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": loss, "val_pr_auc": ap,
                        "val_loss": validation_loss(val, pos_weight),
                        "epoch_seconds": time.perf_counter() - start,
                        "gpu_peak_MiB": (torch.cuda.max_memory_allocated(device) / 1024**2
                                         if device.type == "cuda" else None),
                        "improved": improved})
        # Epoch-boundary resume, including best state and RNG state.
        atomic_torch({"meta": meta, "model_state": cpu_state(model),
                      "optimizer": opt.state_dict(), "history": history,
                      "best": best, "best_ep": best_ep, "bad": bad,
                      "best_state": best_state, "torch_rng": torch.get_rng_state(),
                      "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}, last)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"{name} | epoch {epoch:03d} | loss {loss:.5f} | val AP {ap:.5f} | best {best:.5f}", flush=True)
    if best_state is None:
        raise RuntimeError("No completed epoch")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    model.load_state_dict(best_state)
    val = predict(model, prepared, prepared.train_end + 1, end, device, config.hidden_dim)
    stats = summarize(val)
    threshold = stats["threshold"]
    val["predicted"] = (val.score >= threshold).astype(int)
    val.to_csv(out / "validation_predictions.csv", index=False)
    by_step(val, threshold).to_csv(out / "validation_by_step.csv", index=False)
    metrics = {**stats, "model": name, "seed": config.seed, "best_epoch": best_ep,
               "epochs_completed": len(history), "parameters": meta["parameters"],
               "total_epoch_seconds": sum(r["epoch_seconds"] for r in history),
               "threshold_source": "same_validation_fold_f1_grid",
               "status": "completed"}
    if memory_ablation:
        metrics["memory_ablation"] = True
    atomic_torch({"meta": meta, "model_state": best_state,
                  "best_epoch": best_ep, "threshold": threshold}, out / "best.pt")
    atomic_json(metrics, out / "metrics.json")
    return metrics
