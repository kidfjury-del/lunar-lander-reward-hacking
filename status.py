import json
from pathlib import Path

root = Path(__file__).resolve().parent
for path in sorted((root / "runs").glob("*/status.json")):
    data = json.loads(path.read_text())
    print(f"{path.parent.name:18s} {data['state']:10s}", end="  ")
    if data["state"] == "training":
        print(f"{data['steps']:>9,d} steps   recent reward {data['ep_rew_mean']:.1f}")
    elif data["state"] == "complete":
        print(f"test score {data['raw_mean']:7.1f}   landings {data['landing_rate']:.0%}   timeouts {data['timeout_rate']:.0%}")
    else:
        print(data.get("error", ""))
