"""Launch one of the two project versions defined in profiles.json.

    python scripts/run_profile.py                 # list the profiles
    python scripts/run_profile.py ground-cctv      # ground-level CCTV + COCO YOLO
    python scripts/run_profile.py aerial-drone     # top-down drone + VisDrone YOLO
    python scripts/run_profile.py aerial-drone --show --dry-run   # add/override any detector flag

Anything after the profile name is passed straight to detector.detect, overriding the profile.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from detector.detect import main as detect_main  # noqa: E402

PROFILES = ROOT / "profiles.json"


def load():
    data = json.loads(PROFILES.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def to_argv(args: dict) -> list[str]:
    argv: list[str] = []
    for key, val in args.items():
        flag = f"--{key}"
        if isinstance(val, bool):
            if val:
                argv.append(flag)
        else:
            argv += [flag, str(val)]
    return argv


def main():
    profiles = load()
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "list"):
        print("Versions in profiles.json:\n")
        for key, p in profiles.items():
            print(f"  {key:14s} {p.get('name', '')}")
            print(f"  {'':14s} viewpoint: {p.get('viewpoint', '')}")
            print(f"  {'':14s} model:     {p.get('model_note', '')}\n")
        print("Run:  python scripts/run_profile.py <name> [extra detector flags]")
        return
    name = sys.argv[1]
    if name not in profiles:
        raise SystemExit(f"Unknown profile '{name}'. Choose from: {', '.join(profiles)}")
    argv = to_argv(profiles[name]["args"]) + sys.argv[2:]
    print(f"Launching '{name}' ({profiles[name].get('name', '')})")
    print("detector.detect " + " ".join(argv) + "\n")
    detect_main(argv)


if __name__ == "__main__":
    main()
