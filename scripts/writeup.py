"""Build the two-page assignment report from the saved measurements."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def page(title):
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(.09, .95, "CS336   /   SCALING LAWS", color="#007e82", fontsize=11)
    fig.text(.09, .90, title, fontsize=21)
    return fig


def para(fig, y, title, lines):
    fig.text(.09, y, title, fontsize=13, fontweight="bold")
    fig.text(.09, y-.025, "\n".join(lines), fontsize=10, va="top", linespacing=1.5)


def main():
    src = Path("results")
    iso = json.loads((src / "isoflops.json").read_text())
    local = json.loads((src / "local_forecast.json").read_text())
    best, cv = local["candidates"][0], local["held_out"]
    with PdfPages(src / "writeup.pdf") as pdf:
        fig = page("Compute-optimal sizes")
        p, d = iso["predictions"]["parameters"], iso["predictions"]["tokens"]
        para(fig, .85, "Course-supplied synthetic IsoFLOPs profiles", [
            "For each budget C, select the run with minimum final training loss. Compute",
            "D = C / (6N) for its parameter count N. Fit ordinary least squares to log(N) and",
            "log(D) separately against log(C), weighting each budget equally.",
            f"At 10²³ FLOPs: N = {p[0]:.4g} parameters and D = {d[0]:.4g} tokens.",
            f"At 10²⁴ FLOPs: N = {p[1]:.4g} parameters and D = {d[1]:.4g} tokens."])
        for metric, y in (("parameters", .38), ("tokens", .06)):
            ax = fig.add_axes([.12, y, .76, .29])
            ax.imshow(plt.imread(src / f"isoflops_{metric}.png"))
            ax.axis("off")
        pdf.savefig(fig)
        plt.close(fig)
        fig = page("A wall-clock scaling experiment")
        para(fig, .85, "Pilot design on the course API", [
            "Cross 3 widths/depths (384/6, 640/10, 896/14), 3 token budgets (2²⁴, 2²⁶, 2²⁸)",
            "and 2 peak learning rates (0.0003, 0.001). Fixed seed, AdamW, 64 sequences per",
            "batch and 4 evaluations control confounders. Reservations total 36,000 s of the",
            "43,200 s cap. Increasing the reservation with D leaves time for longer runs."])
        para(fig, .70, "Loss, throughput and configuration search", [
            "Use final validation loss from completed runs. Compare learning rates across",
            "matched cells. With N = 12 × depth × width² and geometric means N₀ and D₀, fit",
            "L = E + A(N/N₀)⁻ᵅ + B(D/D₀)⁻ᵝ by bounded least squares using three starts.",
            "For each architecture fit time = overhead + tokens/rate, both nonnegative.",
            "For larger candidates extrapolate log(rate) against log(N). Subtract overhead,",
            "round tokens down to the evaluation interval, then choose the lowest predicted L."])
        para(fig, .51, "Local demonstration with measured CPU runs", [
            "18 independent OpenWebText runs used A1's 32k-token decoder, length 32, batch 4.",
            "Each compared the same 1,024 held-out tokens. Re-select the learning rate and",
            "refit after withholding every observation of the largest-size, longest-horizon cell.",
            f"Selected peak LR {local['selected_lr']}; training RMSE {local['train_rmse']:.3f} nats/token.",
            f"Held-out cell: predicted {cv['predicted_loss']:.3f}, observed {cv['actual_loss']:.3f} nats/token.",
            f"At 1 CPU second: {best['layers']} layers, width {best['width']}, {best['tokens']:,} tokens, predicted L {best['predicted_loss']:.3f}."])
        para(fig, .32, "Interpretation and the 48-hour target", [
            "The local pilot uses tiny models, short contexts and a small validation slice.",
            "N excludes the embedding and output layers; at these sizes they dominate runtime.",
            "Several fitted parameters can explain such a small grid equally well. The holdout",
            "error and throughput variation limit how finely the local candidates can be ranked.",
            "The B200 path consumes the course API export, searches six architecture shapes",
            "and writes a schema-validated 48-hour configuration and predicted loss. A B200",
            "measurement set was unavailable for this run; the saved numerical forecast is local."])
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
