"""Eight H20s and NVSwitch: fit, simulate, or audit recorded measurements offline."""

import argparse
import json
import sys
from pathlib import Path

from . import model
from .cycle import cli as cycle_cli
from .records import DATA


def main():
    parser = argparse.ArgumentParser(prog="python3 -m nvlink", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="fit a profile before collecting test or stress")
    fit.add_argument("--data", type=Path, default=DATA)
    fit.add_argument("--output", type=Path, help="default DATA/profile.json")
    sim = commands.add_parser("simulate", help="predict a single JSON request")
    sim.add_argument("request", type=Path, help="JSON file or - for standard input")
    sim.add_argument("--profile", type=Path, default=model.PROFILE)
    sim.add_argument("--trace", action="store_true", help="include event intervals and link volumes")
    sim.add_argument("--samples", type=int, default=25, help="number of possible issue orders")
    sim.add_argument("--seed", type=int, default=4820)
    val = commands.add_parser("validate", help="check predictions against recorded hardware results")
    val.add_argument("--data", type=Path, default=DATA)
    val.add_argument("--profile", type=Path, help="default DATA/profile.json")
    val.add_argument("--out", type=Path, help="write report.json and case/flow CSVs here")
    val.add_argument("--stage", choices=(*model.HOLDOUT, "all"), default="all")
    cycle_cli.register(commands)
    args = parser.parse_args()
    try:
        if args.command == "fit":
            profile = model.fit(args.data)
            path = args.output or args.data / "profile.json"
            payload = json.dumps(profile, sort_keys=True, indent=2, allow_nan=False) + "\n"
            if path.exists() and path.read_text() != payload:
                raise ValueError(f"refusing to overwrite a different profile: {path}")
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(payload)
            print(f"{path}: {model.digest(path)}")
            return
        if args.command == "cycle":
            result = cycle_cli.run(args)
        elif args.command == "simulate":
            text = sys.stdin.read() if str(args.request) == "-" else args.request.read_text()
            result = model.simulate(
                model.load(args.profile),
                json.loads(text),
                trace=args.trace,
                samples=args.samples,
                seed=args.seed,
            )
        else:
            from .validation import evaluate

            stages = model.HOLDOUT if args.stage == "all" else [args.stage]
            result = evaluate(args.data, args.profile or args.data / "profile.json", stages, args.out)
            if args.out:
                result = dict(directory=str(args.out), **{s: result[s]["total"] for s in stages})
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except KeyError as e:
        parser.error(f"missing field: {e}")
    except (OSError, ValueError, TypeError, OverflowError, ArithmeticError) as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
