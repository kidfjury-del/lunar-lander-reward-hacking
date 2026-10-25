# 🚀 Lunar Lander: Teaching an AI to Land, and Catching It Cheating

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0081A5)](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
[![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-orange)](https://stable-baselines3.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Runs on CPU](https://img.shields.io/badge/GPU-not%20required-lightgrey)](#quick-start)

**A reinforcement-learning agent learns to land a rocket in about 5 minutes on a laptop CPU. Then a single bad reward rule teaches it to hover forever instead.** This repo is a reproducible experiment on **reward shaping** and **reward hacking**, with a ready-to-run trained model.

<p align="center">
  <img src="docs/demo.gif" alt="Three trained agents side by side: baseline lands, bad-reward agent hovers forever, fixed-reward agent lands" width="100%">
  <br><em>Same physics, same seed. Left: normal reward → lands. Middle: "+1 for being upright and slow" → learns to hover forever and farm points. Right: fixed reward → lands again.</em>
</p>

## Results

Every policy is scored on **20 unseen test flights** with the *original* game reward (custom bonuses removed). 200+ counts as solved. Seed 43 shown; both seeds are in the full report.

| Reward rule | Test score | Landed | What it learned |
| --- | ---: | ---: | --- |
| Random actions | −164.0 | 0% | Crashes |
| **Baseline** (built-in reward) | 253.5 | 100% | Lands cleanly |
| **Time penalty** (−0.05/frame) | 250.9 | 95% | Lands, with a cost for wasting time |
| **Bad hover bonus** (+1 upright & slow) | 67.7 | 10% | 🐛 **Hovers until timeout** (bonus score: 1001.7!) |
| **Fixed** (potential-based shaping) | **264.7** | **100%** | Lands best of all |

The hovering agent's *training* score looks amazing (~1000) while its *real* score is terrible. That gap is the whole point: **an AI optimizes exactly what you reward, not what you meant.** Potential-based shaping fixes it, and the result is the best lander in the set.

![Learning curves](reports/learning-curves.png)

Full per-seed numbers, methodology and caveats are in [reports/RESULTS.md](reports/RESULTS.md).

## Quick start

```powershell
git clone https://github.com/kidfjury-del/lunar-lander-reward-hacking.git
cd lunar-lander-reward-hacking
powershell -ExecutionPolicy Bypass -File .\setup.ps1   # creates .venv, installs deps
.\Run-Rocket.cmd                                       # watch the trained lander fly
```

The trained policy (`models/lander.zip`, 100% landings on the test set) is included, so you can watch it without training anything. To train your own:

```powershell
.\.venv\Scripts\python.exe rocket.py train --mode fixed --seed 42 --steps 1000000
```

## How it works

- **Environment:** Gymnasium `LunarLander-v3` (Box2D physics). 8 observations, 4 discrete actions.
- **Agent:** Stable-Baselines3 PPO, MLP policy with two 64-unit layers, RL-Zoo hyperparameters.
- **Reward experiments** (`rewards.py`): four wrappers (baseline, time penalty, exploitable hover bonus, and potential-based fix) trained from scratch on two independent seeds each.
- **Honest evaluation:** checkpoints are chosen on validation seeds 10000–10009, tested on separate seeds 20000–20019, and demo videos use seeds 30000+. Failures are reported, not hidden.

## Interactive viewer

For a fresh clone, run `powershell -ExecutionPolicy Bypass -File .\setup.ps1` in the project folder first. The saved landing policy in `models/lander.zip` is included in the repository. Python environments, caches, training runs, logs and generated videos are excluded by `.gitignore`; the full experiment commands below regenerate the runs and recordings.

Double-click **Run-Rocket.cmd** in this folder. The viewer defaults to the corrected-reward policy and automatically finds saved models. It falls back to the first available trained policy while experiments are still running.

- Number keys select random actions, baseline, time penalty, bad hover reward, or fixed reward. Only available policies are listed.
- **Space** pauses; **N** starts the next flight; **S** changes playback speed; **R** reloads saved policies; **Esc** exits.
- The visible score is always the original game reward, without custom bonuses.
- If training is still running, **R** reloads the latest best checkpoints.

The recorded flights are in **videos**. Measured results and learning curves are in **reports/RESULTS.md** after running `make_report.py`.

**videos/comparison.mp4** shows baseline landing, reward-hacked hovering, and corrected landing side by side. All three use seed 30000 and 50 FPS; completed episodes hold their final frame until the 20-second comparison ends. Rebuild it with `.\.venv\Scripts\python.exe compare_videos.py` after all recordings exist.

The ready-to-load landing policy is **models/lander.zip**. `models/model-info.json` records its training run, measured test result and checksum. It was chosen using validation performance, without using test results for selection.

## Installed environment

The private Python environment is `.venv`, inside this folder. Dependencies are pinned in `requirements.txt`; `requirements-lock.txt` records every installed version. 

To reinstall from PowerShell:

```powershell
cd lunar-lander-reward-hacking
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

This execution-policy setting applies only to that invocation; it does not change the machine policy. The setup installs SWIG first. Gymnasium 1.4 provides a Box2D wheel for this Python/Windows combination, so no separate C++ compiler is needed.

## Full command reference

Commands below run from this project folder in PowerShell. Activation is optional because commands use the private interpreter directly.

```powershell
# Verify physics, reward accounting, truncation and PPO save/load.
.\.venv\Scripts\python.exe verify.py

# Watch random actions and print the eight observations.
.\.venv\Scripts\python.exe rocket.py watch --episodes 3 --seed 42

# Train the small PPO network; real progress prints ep_rew_mean.
.\.venv\Scripts\python.exe rocket.py train --mode baseline --seed 44 --steps 1000000

# Evaluate without reward shaping, on at least ten episodes.
.\.venv\Scripts\python.exe rocket.py evaluate --model runs\baseline-s44\best.zip --episodes 20

# Record actual policy inference using Gymnasium RecordVideo.
.\.venv\Scripts\python.exe rocket.py record --model runs\baseline-s44\best.zip --episodes 3

# All four experiments, two independent training seeds.
.\.venv\Scripts\python.exe run_experiments.py --seeds 42 43 --workers 2

# Inspect progress, then regenerate the report and curves.
.\.venv\Scripts\python.exe status.py
.\.venv\Scripts\python.exe audit_results.py
.\.venv\Scripts\python.exe make_report.py
```

The full experiment runner skips completed runs and resumes interrupted runs from `latest.zip` when available. Do not start a duplicate runner while another is using the same run directories. Use a different `--seed` or `--output` for a fresh experiment. `Train-All.cmd` starts the runner; `Status.cmd` prints progress.

To continue a specific policy, give the checkpoint and the number of **additional** steps:

```powershell
.\.venv\Scripts\python.exe rocket.py train --mode baseline --seed 42 --resume runs\baseline-s42\latest.zip --steps 500000
```

Ctrl+C saves `interrupted.zip` in a directly running training command. Pass that checkpoint with `--resume` to use it. Validation checkpoints are saved every 65,536 frames. Non-hover training can end after at least 400,000 frames if two consecutive validation evaluations average at least 230 with at least 90% successful landings. Otherwise it runs to the requested step budget (rounded to PPO rollout boundaries). The selected checkpoint is then tested on 20 separate episodes. A test mean below 200 is reported as unsolved, not hidden.

## Reward-shaping experiment

Edit `rewards.py` to change the rules. `baseline` uses the built-in reward. `time` subtracts 0.05 each frame. `hover` adds 1 for being upright and slow, a deliberately exploitable rule that invites reward hacking. `fixed` replaces that constant bonus with a potential difference and a time cost. Numerical definitions and the terminal/time-limit distinction are documented in the code.

All four modes start with random weights. Seeds 42 and 43 are independent training runs. Validation uses seeds 10000–10009, final testing uses 20000–20019, and demonstration videos use 30000–30002. Final evaluation always creates a fresh environment without custom reward wrappers. Every episode's score and outcome are saved, including failures.

## Files

- `rocket.py`: training, raw evaluation, original game window, MP4 recording.
- `rewards.py`: the wrapper and all reward constants.
- `viewer.py`: interactive local viewer with observations and policy selection.
- `run_experiments.py`: the repeatable four-experiment, two-seed runner.
- `verify.py`: physics, reward and checkpoint checks.
- `runs/<mode>-s<seed>/`: models, configuration, validation, original-score tests and logs.
- `videos/`: real random/learned-policy recordings with episode metadata.
- `reports/`: measured results CSV, Markdown report and learning curves.
