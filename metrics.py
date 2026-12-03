"""Summarize per-image count predictions across repeated runs on one test split."""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def load_run(path, key):
    rows = json.loads(path.read_text())["rows"]
    if not rows:
        raise ValueError(f"{path}: empty prediction file")
    labels, errors = {}, {}
    for row in rows:
        stem = row["stem"]
        if stem in labels:
            raise ValueError(f"{path}: duplicate image {stem}")
        labels[stem] = (row["gt"], row["group"])
        error = row[key] - row["gt"]
        if not math.isfinite(error):
            raise ValueError(f"{path}: non-finite prediction or label for {stem}")
        errors[stem] = error
    return labels, errors


def group_metrics(ids, runs):
    maes, rmses = [], []
    for run in runs:
        errors = [run[i] for i in ids]
        maes.append(statistics.mean(abs(e) for e in errors))
        rmses.append(math.sqrt(statistics.mean(e * e for e in errors)))

    def summarize(values):
        return {
            "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        }

    return {"images": len(ids), "mae": summarize(maes), "rmse": summarize(rmses)}


def summarize_runs(paths, key):
    labels, errors = load_run(paths[0], key)
    runs = [errors]
    for path in paths[1:]:
        current_labels, errors = load_run(path, key)
        if current_labels != labels:
            raise ValueError(f"{path}: image identifiers, ground truth or groups differ")
        runs.append(errors)
    groups = defaultdict(list)
    for stem, (_, group) in labels.items():
        groups[group].append(stem)

    strata = defaultdict(list)
    for ids in groups.values():
        boundary = statistics.median(labels[i][0] for i in ids)
        for i in ids:
            level = "low" if labels[i][0] <= boundary else "high"
            strata[level].append(i)
    return {
        "prediction": key,
        "runs": len(runs),
        "overall": group_metrics(labels, runs),
        "groups": {name: group_metrics(ids, runs) for name, ids in sorted(groups.items())},
        "strata": {name: group_metrics(ids, runs) for name, ids in sorted(strata.items())},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path, help="One test_predictions.json per seed")
    parser.add_argument("--key", choices=("count_box", "count_den", "count_fused"), required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in args.predictions}) != len(args.predictions):
        parser.error("Pass a different prediction file for each run.")
    print(json.dumps(summarize_runs(args.predictions, args.key), indent=2, allow_nan=False))
