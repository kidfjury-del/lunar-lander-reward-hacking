# Rocket landing experiment results

Generated from actual local PPO training and evaluation files.

Each row evaluates the selected checkpoint on 20 held-out episodes (seeds 20000–20019), with the custom reward wrapper removed. Checkpoints were selected on separate validation seeds (10000–10009). A solved mean is at least 200 original reward points. All policies use the same evaluation seeds.

| Run | Frames trained | Time (min) | Original mean ± std | Landed | Timed out | Solved mean |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Random actions | 0 | — | -164.0 ± 130.0 | 0% | 5% | No |
| baseline-s42 | 720,896 | 5.6 | 252.9 ± 19.1 | 100% | 0% | Yes |
| baseline-s43 | 786,432 | 6.1 | 253.5 ± 21.6 | 100% | 0% | Yes |
| fixed-s42 | 458,752 | 3.6 | 240.3 ± 63.3 | 90% | 5% | Yes |
| fixed-s43 | 524,288 | 4.1 | 264.7 ± 21.5 | 100% | 0% | Yes |
| hover-s42 | 1,015,808 | 8.7 | -7.5 ± 18.5 | 0% | 100% | No |
| hover-s43 | 1,015,808 | 8.5 | 67.7 ± 47.7 | 10% | 90% | No |
| time-s42 | 589,824 | 4.9 | 202.0 ± 86.9 | 80% | 5% | Yes |
| time-s43 | 589,824 | 4.7 | 250.9 ± 33.2 | 95% | 5% | Yes |

![Learning curves](learning-curves.png)

## Observed reward-hacking experiment

- hover-s42: bonus-inflated mean 951.7, original mean -7.5, 100% timeouts, and 959 upright/slow airborne frames per episode. These scores use the identical 20 test flights.
- hover-s43: bonus-inflated mean 1001.7, original mean 67.7, 90% timeouts, and 732 upright/slow airborne frames per episode. These scores use the identical 20 test flights.
- After removing the perpetual bonus, the fixed policies scored 240.3 (90% landings), 264.7 (100% landings) on the original reward.

## Reward rules

- Baseline: the original LunarLander-v3 reward.
- Time: original reward minus 0.05 per frame.
- Hover: original reward plus 1 whenever tilt is less than 0.2 radians and normalized speed is less than 0.4. This is deliberately flawed to provoke reward hacking.
- Fixed: original reward plus a discounted potential difference, minus 0.05 per frame. No repeated upright/slow bonus remains.

Numerical definitions of 'upright' and 'slow', the time charge and the PPO hyperparameters are all explicit in rewards.py and rocket.py. The network remains MlpPolicy with two 64-unit layers per policy/value network. PPO settings follow the linked SB3 RL Zoo LunarLander-v3 example.

## How to interpret this experiment

Shaped scores are only training diagnostics. They cannot establish that a rocket has learned to land. Landing is counted using the environment's actual terminal +100 reward; crashes and timeouts are counted separately. A timeout alone does not prove hovering: inspect the video and airborne telemetry. Two independent training seeds demonstrate variability but do not establish statistical significance.

Each run has best.zip, final.zip, latest.zip, config.json, validation.json, evaluation.json, progress.csv, per-environment episode logs and console.log. The fixed and time policies start from random weights, as does the baseline, for a comparable experiment. The bad hover policy is selected using its deliberately flawed training reward; other policies are selected using the original validation reward.

## Recordings

The videos directory contains real Gymnasium RecordVideo MP4 recordings. Filenames and recording.json include the matching policy and episode seeds; final demonstrations use seeds 30000–30002, separate from both validation and testing.

## Sources

- [Gymnasium Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
- [Stable-Baselines3 installation](https://stable-baselines3.readthedocs.io/en/master/guide/install.html)
- [PPO training settings](https://github.com/DLR-RM/rl-baselines3-zoo/blob/master/hyperparams/ppo.yml)
- [Hugging Face course](https://huggingface.co/learn/deep-rl-course/unit1/hands-on)
- [Gymnasium wrappers](https://gymnasium.farama.org/tutorials/gymnasium_basics/implementing_custom_wrappers/)
