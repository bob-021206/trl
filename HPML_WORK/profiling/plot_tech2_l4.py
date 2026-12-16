"""Rebuild the L4 chart from the published benchmark and phase CSVs."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt


DOCS = Path(__file__).resolve().parent / "docs"
CELLS = {
    "w1-k4": "W1 K4",
    "w1-k8": "W1 K8",
    "w1-k4-l1024": "W1 K4 long",
    "w2-k3-top1": "W2 Top 1",
    "w2-k3-top3": "W2 Top 3",
    "w3-k2-top3": "W3 Top 3",
}
PHASES = {
    "Sync, wake, sleep": ("sync_weights", "engine_wake", "engine_sleep"),
    "Generation": ("engine_generate",),
    "Training": ("policy_logprob", "loss_forward", "backward"),
    "Other": ("other",),
}


def read_rows(name):
    with (DOCS / f"tech2-{name}.csv").open() as stream:
        return {r["run"]: r for r in csv.DictReader(stream) if r["run"]}


def plot():
    runs, phases = read_rows("results"), read_rows("phases")
    fig, (left, right) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(left=0.055, right=0.96, bottom=0.21, top=0.76, wspace=0.17)
    fig.suptitle("Qwen3-1.7B   /   NVIDIA L4   /   Six tool-use benchmarks", fontsize=18, weight="bold", y=0.97)
    left.set_title("Mean seconds per training step", loc="left", pad=45, weight="bold")
    right.set_title("Stage B → C speedup", loc="left", pad=45, weight="bold")
    labels = []
    spreads, savings = [], []
    for i, (cell, label) in enumerate(CELLS.items()):
        names = [f"{cell}-1.7b-s0-{s}" for s in "ABC"]
        group = [phases[n] for n in names]
        if len({r["key_without_uuid"] for r in group}) != 1:
            raise ValueError(f"Unmatched benchmark inputs for {cell}")
        cross_device = len({r["gpu_uuid_hash"] for r in group}) > 1
        labels.append(label + ("*" if cross_device else ""))
        training = []
        for j, row in enumerate(group):
            x = i + (j - 1) * 0.255
            total = 0
            for (phase, keys), color in zip(PHASES.items(), ["#dc754f", "#008677", "#436d9d", "#c4cfde"], strict=True):
                value = sum(float(row[k]) for k in keys)
                left.bar(x, value, width=0.22, bottom=total, color=color, label=phase if i == j == 0 else None)
                total += value
                if phase == "Training":
                    training.append(value)
            left.text(x, total + 0.4, f"{total:.1f}", ha="center", fontsize=8)
            left.text(x, -1.4, "ABC"[j], ha="center", fontsize=9, clip_on=False)
        spreads.append(max(training) - min(training))
        savings.append(100 * (1 - float(group[2]["engine_generate"]) / float(group[1]["engine_generate"])))
        b, c = (runs[n] for n in names[1:])
        for field, offset, color, metric in [
            ("rollout_p50_s", -0.18, "#008677", "Rollout"),
            ("step_p50_s", 0.18, "#436d9d", "Full step"),
        ]:
            ratio = float(b[field]) / float(c[field])
            right.barh(i + offset, ratio, height=0.33, color=color, label=metric if i == 0 else None)
            suffix = f"   {float(c['followup_hit_rate']):.0%} hit" if offset < 0 else ""
            right.text(ratio + 0.03, i + offset, f"{ratio:.2f}×{suffix}", va="center", fontsize=10)
    print(f"Max training spread: {max(spreads):.5f} s. Generation savings: {min(savings):.3f}% to {max(savings):.3f}%")
    left.set(ylim=(0, 30), xlim=(-0.55, 5.55))
    left.set_xticks(range(6), labels)
    left.tick_params(axis="x", pad=22)
    right.set_yticks(range(6), list(CELLS.values()))
    right.set(xlim=(0, 2.55), ylim=(5.5, -0.5), xlabel="Median time in B / median time in C")
    right.axvline(1, ls="--", color="#565d69", lw=1)
    for ax, axis in [(left, "y"), (right, "x")]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e4e8ef")
        ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, borderaxespad=0)
    fig.text(
        0.055,
        0.045,
        "* Stage A ran on another L4. Bars sum exclusive host times. Hit rates cover follow-up prompts in Stage C.",
    )
    fig.savefig(DOCS / "assets/tech2-1.7b-l4-breakdown.png", dpi=160)


if __name__ == "__main__":
    plot()
