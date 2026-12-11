"""Run Lyra's unchanged steering engine with a supplied fixed relative-dose design."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--conditions", type=Path, required=True)
    parser.add_argument("--preset-name", default="custom_rel")
    args, reference_args = parser.parse_known_args()
    source = args.checkout / "sweep/steer_sweep.py"
    spec = importlib.util.spec_from_file_location("lyra_sweep", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    study = json.loads(args.conditions.read_text())
    module.PROMPTS = study["prompts"]
    module.DESIGNS[args.preset_name] = study["conditions"]
    sys.argv = [
        str(source),
        *reference_args,
        "--design",
        args.preset_name,
        "--dose-unit",
        "rel",
    ]
    module.main()


if __name__ == "__main__":
    main()
