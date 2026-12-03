"""Fit validation loss and hardware time separately, then search a time budget."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.optimize import least_squares, nnls


def nonembedding(shape):
    width, layers = shape
    return 12 * layers * width**2


def read_b200(experiments):
    from cs336_scaling.experiment_grid import plan
    from cs336_scaling.schemas import TrainingConfig
    # Match the controlled pilot even if a runtime reservation was changed.
    def signature(config):
        return config.model_dump_json(exclude={"max_runtime_seconds"})

    planned = {signature(config) for config in plan()}
    rows = []
    for record in experiments:
        status = record["status"]
        if status["status_type"] != "completed" or not status["val_losses"]:
            continue
        config = TrainingConfig.model_validate(record["training_config"])
        if signature(config) not in planned:
            continue
        arch = config.architecture_config
        rows.append(dict(width=arch.hidden_size, layers=arch.num_hidden_layers,
                         lr=config.optimizer_config.lr_scheduler.peak_value, tokens=config.total_train_tokens,
                         seconds=status["used_runtime_seconds"], loss=status["val_losses"][-1]))
    return rows


def choose_lr(rows):
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not all(math.isfinite(r[k]) and r[k] > 0 for k in ("tokens", "loss", "seconds", "lr")):
            raise ValueError("expected finite positive measurements")
        cells[r["lr"]][r["width"], r["layers"], r["tokens"]].append(r["loss"])
    if not cells:
        raise ValueError("no completed controlled runs")
    matched = set.intersection(*(set(group) for group in cells.values()))
    if not matched:
        raise ValueError("learning rates need at least one matching size/token cell")
    return min(cells, key=lambda lr: mean(median(cells[lr][cell]) for cell in sorted(matched)))


def fit_loss(points):
    # Normalizing coordinates makes coefficients comparable at the geometric-mean run.
    ns, ds, losses = np.asarray(points, dtype=float).T
    if len(set(ns)) < 3 or len(set(ds)) < 3 or len(points) < 6:
        raise ValueError("need at least 6 cells spanning 3 model sizes and 3 token budgets")
    n0, d0 = np.exp(np.mean(np.log([ns, ds]), axis=1))
    def residual(p):
        e, a, b, alpha, beta = p
        return e + a * (ns / n0) ** -alpha + b * (ds / d0) ** -beta - losses
    bounds = ([0, 0, 0, .02, .02], [min(losses), np.inf, np.inf, 2, 2])
    fits = [least_squares(residual, [min(losses) / 2, 1, 1, start, start],
                          bounds=bounds, max_nfev=4000) for start in (.1, .4, .9)]
    best = min((f for f in fits if f.success), key=lambda f: f.cost)
    e, a, b, alpha, beta = best.x.tolist()
    return dict(floor=e, a=a, b=b, alpha=alpha, beta=beta, n0=n0, d0=d0)


def loss_at(fit, n, d):
    return (fit["floor"] + fit["a"] * (n / fit["n0"]) ** -fit["alpha"]
            + fit["b"] * (d / fit["d0"]) ** -fit["beta"])


def calibrate_time(rows):
    timings = defaultdict(list)
    for r in rows:
        timings[r["width"], r["layers"]].append((r["tokens"], r["seconds"]))
    models = {}
    for shape, measurements in timings.items():
        ds, ts = np.asarray(measurements).T
        if len(set(ds)) < 2:
            continue
        unit = max(ds)
        coeff, _ = nnls(np.stack([np.ones_like(ds), ds / unit], axis=1), ts)
        if coeff[1] > 0:
            models[shape] = (float(coeff[0]), float(unit / coeff[1]))
    if len(models) < 2:
        raise ValueError("need time measurements at two or more horizons for at least two shapes")
    return models


def analyze(rows, platform, seconds, quantum):
    if not math.isfinite(seconds) or seconds <= 0 or quantum <= 0:
        raise ValueError("time and token granularity must be positive")
    def cells(data, lr):
        grouped = defaultdict(list)
        for r in data:
            if r["lr"] == lr:
                grouped[nonembedding((r["width"], r["layers"])), r["tokens"]].append(r["loss"])
        return sorted((n, d, median(values)) for (n, d), values in grouped.items())

    lr = choose_lr(rows)
    points = cells(rows, lr)
    law = fit_loss(points)
    # Prefer the largest corner. In sparse exports reserve a different identifiable cell.
    holdout = None
    for n, d, _ in reversed(points):
        train_fold, held = [], []
        for row in rows:
            cell = (nonembedding((row["width"], row["layers"])), row["tokens"])
            (held if cell == (n, d) else train_fold).append(row)
        try:
            fold_lr = choose_lr(train_fold)
            fold_points = cells(train_fold, fold_lr)
            cv = fit_loss(fold_points)
        except ValueError:  # Removing this cell leaves too few sizes, budgets or matched rates.
            continue
        losses = [row["loss"] for row in held if row["lr"] == fold_lr]
        if losses:
            holdout = dict(parameters=n, tokens=d, lr=fold_lr, actual_loss=median(losses), predicted_loss=loss_at(cv, n, d))
            break
    timing = calibrate_time(rows)
    candidates = list(timing)
    if platform == "B200":
        candidates.extend([(1024, 16), (1152, 18), (1280, 20)])
    ns = [nonembedding(shape) for shape in timing]
    rates = [rate for _, rate in timing.values()]
    slope, intercept = np.polyfit(np.log(ns), np.log(rates), 1)
    startup = median(cost for cost, _ in timing.values())
    forecasts = []
    for shape in candidates:
        size = nonembedding(shape)
        overhead, rate = timing.get(shape, (startup, math.exp(intercept + slope * math.log(size))))
        tokens = int(min(5e11, (seconds - overhead) * rate) // quantum) * quantum
        if tokens >= quantum:
            forecasts.append(dict(width=shape[0], layers=shape[1], parameters=size, tokens=tokens,
                                  predicted_loss=loss_at(law, size, tokens), tokens_per_second=rate))
    if not forecasts:
        raise ValueError("time is too short for one full evaluation interval")
    rmse = math.sqrt(mean((loss_at(law, n, d) - value)**2 for n, d, value in points))
    return dict(platform=platform, seconds=seconds, selected_lr=lr, cells=len(points),
                fit=law, train_rmse=rmse, held_out=holdout,
                candidates=sorted(forecasts, key=lambda f: f["predicted_loss"]))


def final_config(report):
    from cs336_scaling.experiment_grid import plan
    from cs336_scaling.schemas import FinalSubmissionRequest
    best = report["candidates"][0]
    config = next(c for c in plan() if c.optimizer_config.lr_scheduler.peak_value == report["selected_lr"]).model_dump(mode="json")
    width = best["width"]
    config["architecture_config"].update(hidden_size=width, intermediate_size=128 * round((8 * width / 3) / 128),
                                          num_attention_heads=width // 64, num_key_value_heads=width // 64,
                                          num_hidden_layers=best["layers"])
    config.update(total_train_tokens=best["tokens"], max_runtime_seconds=report["seconds"])
    return FinalSubmissionRequest(training_config=config, predicted_final_loss=best["predicted_loss"]).model_dump(mode="json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.input.read_text())
    if isinstance(raw, list):
        report = analyze(read_b200(raw), "B200", 172800 if args.seconds is None else args.seconds, 512 * 64 * 4)
        report["final_submission"] = final_config(report)
    elif raw.get("platform") == "local CPU":
        if args.seconds is None:
            parser.error("choose --seconds in local CPU time")
        report = analyze(raw["runs"], raw["platform"], args.seconds, raw["seq_len"] * raw["batch_size"])
    else:
        parser.error("use a course API experiment export or the local CPU pilot file")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
