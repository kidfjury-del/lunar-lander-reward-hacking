"""Build a measured results report and learning curves from saved run files."""
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
COLORS = {"baseline": "#3299e4", "time": "#f2ad38", "hover": "#e75c73", "fixed": "#23af90"}


def main():
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    evaluations = []
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for folder in sorted((ROOT / "runs").glob("*-s*")):
        mode = folder.name.split("-s")[0]
        if mode not in COLORS:
            continue
        validation = folder / "validation.json"
        if validation.exists():
            history = json.loads(validation.read_text())
            for ax, key in zip(axes, ["raw_mean", "shaped_mean"]):
                ax.plot([h["steps"] for h in history], [h[key] for h in history],
                        label=folder.name, color=COLORS[mode],
                        linestyle="-" if folder.name.endswith("42") else "--", linewidth=1.6)
        evaluation = folder / "evaluation.json"
        if evaluation.exists():
            data = json.loads(evaluation.read_text())
            data["run"] = folder.name
            evaluations.append(data)
    for ax, title in zip(axes, ["Validation: original game reward", "Validation: reward used for training"]):
        ax.set(title=title, xlabel="Training frames", ylabel="Mean episode return (10 validation seeds)")
        ax.grid(alpha=0.2)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
        ax.legend(fontsize=8)
    axes[0].axhline(200, color="#777777", linestyle=":", label="Solved threshold")
    fig.savefig(reports / "learning-curves.png", dpi=170)
    plt.close(fig)
    fields = ["run", "training_steps", "elapsed_seconds", "raw_mean", "raw_std", "landing_rate",
              "timeout_rate", "mean_length", "mean_stable_airborne_steps", "solved"]
    with (reports / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(evaluations)
    lines = ["# Rocket landing experiment results", "", "Generated from actual local PPO training and evaluation files.", "",
             "Each row evaluates the selected checkpoint on 20 held-out episodes (seeds 20000–20019), with the custom reward wrapper removed. Checkpoints were selected on separate validation seeds (10000–10009). A solved mean is at least 200 original reward points. All policies use the same evaluation seeds.", "",
             "| Run | Frames trained | Time (min) | Original mean ± std | Landed | Timed out | Solved mean |",
             "| --- | ---: | ---: | ---: | ---: | ---: | :---: |"]
    random = ROOT / "runs" / "random-evaluation.json"
    if random.exists():
        d = json.loads(random.read_text())
        lines.append(f"| Random actions | 0 | — | {d['raw_mean']:.1f} ± {d['raw_std']:.1f} | {d['landing_rate']:.0%} | {d['timeout_rate']:.0%} | No |")
    for d in evaluations:
        lines.append(f"| {d['run']} | {d['training_steps']:,} | {d['elapsed_seconds']/60:.1f} | {d['raw_mean']:.1f} ± {d['raw_std']:.1f} | {d['landing_rate']:.0%} | {d['timeout_rate']:.0%} | {'Yes' if d['solved'] else 'No'} |")
    lines += ["", "![Learning curves](learning-curves.png)", "", "## Observed reward-hacking experiment", ""]
    for d in evaluations:
        if d["mode"] == "hover":
            diagnostic = ROOT / "runs" / d["run"] / "reward-diagnostic.json"
            if diagnostic.exists():
                shaped = json.loads(diagnostic.read_text())
                lines.append(f"- {d['run']}: bonus-inflated mean {shaped['shaped_mean']:.1f}, original mean {d['raw_mean']:.1f}, {d['timeout_rate']:.0%} timeouts, and {d['mean_stable_airborne_steps']:.0f} upright/slow airborne frames per episode. These scores use the identical 20 test flights.")
    fixed = [d for d in evaluations if d["mode"] == "fixed"]
    if fixed:
        lines.append("- After removing the perpetual bonus, the fixed policies scored " + ", ".join(f"{d['raw_mean']:.1f} ({d['landing_rate']:.0%} landings)" for d in fixed) + " on the original reward.")
    lines += ["", "## Reward rules", "",
              "- Baseline: the original LunarLander-v3 reward.",
              "- Time: original reward minus 0.05 per frame.",
              "- Hover: original reward plus 1 whenever tilt is less than 0.2 radians and normalized speed is less than 0.4. This is deliberately flawed to provoke reward hacking.",
              "- Fixed: original reward plus a discounted potential difference, minus 0.05 per frame. No repeated upright/slow bonus remains.", "",
              "Numerical definitions of 'upright' and 'slow', the time charge and the PPO hyperparameters are all explicit in rewards.py and rocket.py. The network remains MlpPolicy with two 64-unit layers per policy/value network. PPO settings follow the linked SB3 RL Zoo LunarLander-v3 example.", "",
              "## How to interpret this experiment", "",
              "Shaped scores are only training diagnostics. They cannot establish that a rocket has learned to land. Landing is counted using the environment's actual terminal +100 reward; crashes and timeouts are counted separately. A timeout alone does not prove hovering: inspect the video and airborne telemetry. Two independent training seeds demonstrate variability but do not establish statistical significance.", "",
              "Each run has best.zip, final.zip, latest.zip, config.json, validation.json, evaluation.json, progress.csv, per-environment episode logs and console.log. The fixed and time policies start from random weights, as does the baseline, for a comparable experiment. The bad hover policy is selected using its deliberately flawed training reward; other policies are selected using the original validation reward.", "",
              "## Recordings", "",
              "The videos directory contains real Gymnasium RecordVideo MP4 recordings. Filenames and recording.json include the matching policy and episode seeds; final demonstrations use seeds 30000–30002, separate from both validation and testing.", "",
              "## Sources", "",
              "- [Gymnasium Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)",
              "- [Stable-Baselines3 installation](https://stable-baselines3.readthedocs.io/en/master/guide/install.html)",
              "- [PPO training settings](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)",
              "- [Hugging Face course](https://huggingface.co/learn/deep-rl-course/unit1/hands-on)",
              "- [Gymnasium wrappers](https://gymnasium.farama.org/tutorials/gymnasium_basics/implementing_custom_wrappers/)", ""]
    (reports / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Report: {reports / 'RESULTS.md'} ({len(evaluations)} completed runs)")


if __name__ == "__main__":
    main()
