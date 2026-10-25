"""Audit completed policies and their original-score/bonus-score separation."""
import json

import torch
from stable_baselines3 import PPO

from rocket import ROOT, evaluate, save_json


def main():
    torch.set_num_threads(1)
    completed = 0
    for path in sorted((ROOT / "runs").glob("*-s*/evaluation.json")):
        original = json.loads(path.read_text())
        # Earlier experiments can be enriched from their saved terminal states
        # without rerunning or changing any measured return.
        for episode in original["episode_results"]:
            obs = episode["final_observation"]
            episode["landed_on_pad"] = bool(episode["outcome"] == "landed" and abs(obs[0]) <= 0.2 and obs[6] and obs[7])
        original["landing_on_pad_rate"] = sum(e["landed_on_pad"] for e in original["episode_results"]) / original["episodes"]
        save_json(path, original)
        mode = original["mode"]
        diagnostic = path.parent / "reward-diagnostic.json"
        if mode != "baseline" and not diagnostic.exists():
            model = PPO.load(path.parent / "best.zip", device="cpu")
            shaped = evaluate(model, episodes=20, seed=20000, mode=mode)
            for a, b in zip(original["episode_results"], shaped["episode_results"]):
                assert abs(a["raw_return"] - b["raw_return"]) < 1e-5, f"Physics changed in {mode}"
                assert a["outcome"] == b["outcome"]
            shaped["diagnostic_only"] = True
            shaped["note"] = "Same held-out seeds and actions with custom reward enabled. Use evaluation.json for the solved score."
            save_json(diagnostic, shaped)
        for name in ("best.zip", "final.zip", "latest.zip", "config.json", "validation.json", "progress.csv"):
            assert (path.parent / name).is_file(), f"Missing {path.parent / name}"
        recording = ROOT / "videos" / path.parent.name / "recording.json"
        assert recording.is_file(), f"Missing recording metadata for {path.parent.name}"
        metadata = json.loads(recording.read_text())
        assert metadata["episodes"] == 3
        for index, episode in enumerate(metadata["episode_results"]):
            video = recording.parent / f"rocket-episode-{index}.mp4"
            assert video.is_file() and video.stat().st_size > 1000
        print(f"PASS {path.parent.name}: saved model, original reward, reward separation, 3 recordings")
        completed += 1
    print(f"Audited {completed} completed runs")


if __name__ == "__main__":
    main()
