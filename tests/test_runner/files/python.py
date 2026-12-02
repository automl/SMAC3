#!/usr/bin/env python
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int)
parser.add_argument("--instance", type=str)
parser.add_argument("--instance_features", type=str)
parser.add_argument("--x0", type=int)
parser.add_argument(
    "--case",
    choices=("python", "success", "success_multi_objective", "exit", "crashed"),
    default="python",
)

args = parser.parse_args()

if args.case == "exit":
    raise SystemExit(1)
if args.case == "success_multi_objective":
    print(f"cost={args.x0}, {args.x0}; status=SUCCESS")
elif args.case == "crashed":
    print(f"cost={args.x0}; status=CRASHED")
else:
    print(f"cost={args.x0}; status=SUCCESS; additional_info=blub")
