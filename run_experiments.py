"""Run the four reward experiments twice; keep logs and resume safely."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from rocket import ROOT, save_json


def run_seed(seed, steps):
    for mode in ("baseline", "time", "hover", "fixed"):
        folder = ROOT / "runs" / f"{mode}-s{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(ROOT / "rocket.py"), "train", "--mode", mode,
                   "--seed", str(seed), "--steps", str(steps), "--output", str(folder)]
        checkpoint = folder / "latest.zip"
        if checkpoint.exists():
            command += ["--resume", str(checkpoint)]
        if (folder / "evaluation.json").exists():
            print(f"Already trained: {folder.name}", flush=True)
        else:
            print(f"Starting {folder.name}", flush=True)
            with (folder / "console.log").open("a", encoding="utf-8") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        summary = json.loads((folder / "evaluation.json").read_text())
        print(f"Finished {folder.name}: raw score {summary['raw_mean']:.1f}, landings {summary['landing_rate']:.0%}", flush=True)
        destination = ROOT / "videos" / folder.name
        if not (destination / "recording.json").exists():
            with (folder / "recording.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(ROOT / "rocket.py"), "record", "--model", str(folder / "best.zip"),
                                "--episodes", "3", "--seed", "30000", "--output", str(destination)],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    (ROOT / "runs").mkdir(exist_ok=True)
    save_json(ROOT / "runs" / "experiment_status.json", {"state": "running", "seeds": args.seeds})
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_seed, seed, args.steps) for seed in args.seeds]
            for future in futures:
                future.result()
        save_json(ROOT / "runs" / "experiment_status.json", {"state": "complete", "seeds": args.seeds})
        subprocess.run([sys.executable, str(ROOT / "make_report.py")], cwd=ROOT, check=True)
    except Exception as error:
        save_json(ROOT / "runs" / "experiment_status.json", {"state": "failed", "error": str(error)})
        raise


if __name__ == "__main__":
    main()
