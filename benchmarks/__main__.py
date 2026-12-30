import argparse
from pathlib import Path

from .protocol import DEFAULTS, DRIFTS, NAMES, PROFILES, TASKS
from .score import compare, load, tables, trace, write_tables


def main():
    parser = argparse.ArgumentParser(description="Recompute AES and default AUC from recorded episode returns.")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--write", type=Path, help="Write all five CSV tables to a new directory.")
    options.add_argument("--trace", nargs=4, metavar=("ALGO", "TASK", "PROFILE", "DRIFT"),
                         help="Show one pair, e.g. ppo hc five abrupt.")
    args = parser.parse_args()
    if args.trace:
        algo, task, profile, drift = args.trace
        for value, valid in zip(args.trace, (NAMES, TASKS, PROFILES, DRIFTS), strict=True):
            if value not in valid:
                parser.error(f"{value!r} must be one of {', '.join(valid)}")
        records = load(algo)
        best = compare(algo, records)[0]
        default, aes = trace(records, best, task, profile, drift)
        print(NAMES[algo], TASKS[task], profile, drift, DEFAULTS[algo], best.method)
        print("step,default_return,aes_return,aes_alpha")
        for step, base, value, alpha in zip(aes.steps, default.returns, aes.returns, aes.alpha, strict=True):
            print(f"{step},{base:.4f},{value:.4f},{alpha:.7f}")
        print(f"Default {default.auc:.2f}M   AES {aes.auc:.2f}M")
        return

    rankings = []
    for algo in NAMES:
        ranking = compare(algo, load(algo))
        rankings.append(ranking)
        choice = ranking[0]
        base, aes = choice.weighted.mean(axis=(0, 1))
        print(f"{NAMES[algo]:<4}  {base:>6.2f}M -> {aes:>6.2f}M  {choice.gain:+.2f}%  {choice.method}")
    if args.write:
        write_tables(args.write, tables(rankings))


if __name__ == "__main__":
    main()
