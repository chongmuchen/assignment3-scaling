"""Fit the two IsoFLOPs power laws to the course's fixed-compute profiles."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import linear_regression


def fit_profiles(runs):
    profiles = defaultdict(list)
    for row in runs:
        budget, size, loss = (row[key] for key in ("compute_budget", "parameters", "final_loss"))
        if min(budget, size) <= 0 or not all(map(math.isfinite, (budget, size, loss))):
            raise ValueError("expected finite observations and positive budgets and model sizes")
        profiles[budget].append((loss, size))
    if len(profiles) < 2:
        raise ValueError("at least two different budgets are required")
    winners = []
    for budget, profile in sorted(profiles.items()):
        loss, size = min(profile)
        winners.append(dict(compute=budget, parameters=size, tokens=budget / (6 * size), loss=loss))
    fits = {}
    for metric in ("parameters", "tokens"):
        slope, intercept = linear_regression([math.log(p["compute"]) for p in winners],
                                            [math.log(p[metric]) for p in winners])
        fits[metric] = dict(exponent=slope, coefficient=math.exp(intercept))
    return winners, fits


def predict(fit, budget):
    return fit["coefficient"] * budget ** fit["exponent"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/isoflops_curves.json"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    winners, fits = fit_profiles(json.loads(args.data.read_text()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.output.mkdir(parents=True, exist_ok=True)
    targets = (1e23, 1e24)
    predictions = {}
    for metric, fit in fits.items():
        actual = [p["compute"] for p in winners]
        sizes = [p[metric] for p in winners]
        projected = [predict(fit, c) for c in targets]
        predictions[metric] = projected
        fig, ax = plt.subplots(figsize=(6.8, 4.3), layout="constrained")
        ax.loglog(actual, sizes, "o", color="#12515b", label="Observed minimum loss per budget")
        ax.loglog(actual, [predict(fit, c) for c in actual], color="#007e82", label="Log-linear fit")
        future = [max(actual), *targets]
        ax.loglog(future, [predict(fit, c) for c in future], "--", color="#ad5021", label="Extrapolation")
        ax.scatter(targets, projected, marker="D", color="#ad5021")
        ax.set(xlabel="Training compute (FLOPs)", ylabel=f"Compute-optimal {metric}")
        ax.grid(which="major", alpha=.2)
        ax.legend()
        fig.savefig(args.output / f"isoflops_{metric}.png", dpi=160)
        plt.close(fig)
    result = dict(observed_minima=winners, fits=fits, target_flops=targets, predictions=predictions)
    (args.output / "isoflops.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
