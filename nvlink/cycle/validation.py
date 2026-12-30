"""Recompute pre-measurement predictions and separately replay historical traffic."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median

from .. import collision, model
from ..records import (
    DATA,
    groupby,
    health,
    quantile,
    read_json,
    rows,
    time_us,
    trial_times,
)
from ..workloads import K
from . import simulate, window


def stats(records, column):
    diffs = [x[column] - x["actual_us"] for x in records]
    rel = [100 * abs(d) / x["actual_us"] for x, d in zip(records, diffs, strict=True)]
    worst = records[rel.index(max(rel))]
    return {
        "n": len(records),
        "ape50_pct": median(rel),
        "ape95_pct": quantile(rel, 0.95),
        "max_ape_pct": max(rel),
        "mae_us": mean(map(abs, diffs)),
        "wape_pct": 100 * sum(map(abs, diffs)) / sum(x["actual_us"] for x in records),
        "worst_index": worst["index"],
        "worst_actual_us": worst["actual_us"],
        "worst_pred_us": worst[column],
    }


def summarize_window(records, designs):
    def summary(g):
        return {name: stats(g, name + "_us") for name in designs}

    by = groupby(records, lambda x: f"{x['width']}B_{x['links']}links")
    return {
        "total": summary(records),
        "groups": {k: summary(g) for k, g in by.items()},
        "median_trial_mad_pct": median(x["trial_mad_pct"] for x in records),
        "max_launch_skew_ns": max(x["launch_skew_ns"] for x in records),
        "directional_counts_including_zero": len(records) * 72,
        "nonmatching_counters": sum(x["nonmatching_counters"] for x in records),
        "max_counter_error_bytes": max(x["max_counter_error_bytes"] for x in records),
    }


def placement(folder, fit):
    """Use a single target and width as a reference, NOT as predictive inputs."""
    per_sm = defaultdict(list)
    for r in rows(folder, "window"):
        c = r["case"]
        if (c["links"], c["warps"]) != (18, 312):
            continue
        for t in r["trials"]:
            for sm, start, end in zip(t["sm"], t["start_ns"], t["end_ns"], strict=True):
                per_sm[c["reader"], sm, c["memory"], c["width"]].append((end - start) / c["steps"])
    entries = []
    labels = {}
    for (gpu, sm, memory, width), x in sorted(per_sm.items()):
        classes = fit[str(width)]
        threshold = (classes["fast_ns"] + classes["slow_ns"]) / 2
        slow = median(x) > threshold
        labels[gpu, sm, memory, width] = slow
        entries.append(
            {
                "reader": gpu,
                "sm": sm,
                "memory": memory,
                "width": width,
                "median_ns": median(x),
                "class": "slow" if slow else "fast",
                "samples": len(x),
                "other_side_of_cut": sum((v > threshold) != slow for v in x),
            }
        )
    # Compare only observed SM IDs. IDs are local ordinals, not GPC/die locations.
    summary = {}
    for gpu in range(8):
        sms = {key[1] for key in labels if key[0] == gpu}
        a, b = (gpu + 1) % 8, (gpu + 4) % 8
        groups = [(a, 128), (a, 256), (b, 128), (b, 256)]
        complete = [sm for sm in sms if all((gpu, sm, m, w) in labels for m, w in groups)]
        ref = {sm: labels[gpu, sm, a, 128] for sm in complete}
        same = sum(labels[gpu, sm, m, w] == ref[sm] for sm in complete for m, w in groups[1:])
        summary[str(gpu)] = {
            "seen": len(sms),
            "complete": len(complete),
            "slow_reference": sum(ref.values()),
            "other_groups": 3 * len(complete),
            "consistent": same,
        }
    return summary, entries


def endpoint_profile(digest, fit, entries):
    # Measured placement is optional for later inspection. It was never
    # supplied to the predictions made before the confirmation experiment.
    groups = defaultdict(dict)
    for r in entries:
        if r["memory"] == (r["reader"] + 1) % 8 and r["width"] == 128:
            groups[str(r["reader"])][str(r["sm"])] = r["class"]
    return {
        "profile_sha256": digest,
        "fit": fit,
        "sm_classes": dict(groups),
        "scope": "observed SM IDs, 312 one-warp blocks, 18 links, 128 B; not physical GPC IDs",
    }


def _history(folder):
    for name in ("collision", "replay", "stress", "train"):
        health(folder, name)
        for i, c in enumerate(rows(folder, name)):
            if name == "collision":
                if c["fit"]:
                    continue
                q = {"kind": "ports", "flows": c["flows"]}
                actual = collision.completion(c)
                family = c["family"] + "_" + c["pattern"]
            elif name == "replay":
                q = c["query"]
                actual = collision.completion(c)
                family = c["family"]
            else:
                if name == "stress":
                    if c["flows"][0]["bytes"] != 160 * K:
                        continue
                elif c["family"] not in ("independent_side", "shared_side"):
                    continue
                q = model.request(c)
                actual = time_us(c)
                family = c["family"]
            yield {
                "index": f"{name}:{c.get('seq', i)}",
                "dataset": name,
                "family": family,
                "query": q,
                "actual_us": actual,
                "side_actual_us": trial_times(c)[-1] if name == "train" else None,
            }


def history(p, folder, workers):
    def run(case):
        q = case.pop("query")
        r = simulate(p, {"kind": "cycle", "workload": q})
        initial = simulate(p, {"kind": "cycle", "preset": "initial", "workload": q})
        old = model.simulate(p, q)
        extra = {}
        if case["dataset"] == "train":
            extra = {
                "side_cycle_us": r["flows"][-1]["finish_us"],
                "side_behavior_us": old["flows"][-1]["median_finish_us"],
            }
        return {
            **case,
            **extra,
            "cycle_us": r["us"],
            "initial_us": initial["us"],
            "behavior_us": old["us"],
            "cycles": r["cycles"],
            "flits": r["flits"],
            "transactions": r["transactions"],
            "ape_pct": 100 * abs(r["us"] / case["actual_us"] - 1),
        }

    cases = list(_history(folder))
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(run, cases), 1):
            records.append(result)
            if i % 40 == 0:
                print(f"historical replay {i}/{len(cases)}", flush=True)

    def both(g):
        return {k: stats(g, k + "_us") for k in ("cycle", "behavior")}

    output = {}
    for name, samples in groupby(records, lambda c: c["dataset"]).items():
        grouped = groupby(samples, lambda c: c["family"])
        output[name] = {
            "total": both(samples),
            "initial": stats(samples, "initial_us"),
            "family": {k: both(g) for k, g in grouped.items()},
        }
        if name == "train":
            output[name]["side_only"] = {
                k: both(
                    [
                        {
                            "index": v["index"],
                            "actual_us": v["side_actual_us"],
                            "cycle_us": v["side_cycle_us"],
                            "behavior_us": v["side_behavior_us"],
                        }
                        for v in g
                    ]
                )
                for k, g in grouped.items()
            }
    return output, records


def _write(path, records):
    with path.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for x in records for k in x))
        data = csv.DictWriter(f, fields, lineterminator="\n")
        data.writeheader()
        for row in records:
            data.writerow({k: round(v, 8) if type(v) is float else v for k, v in row.items()})


def evaluate(profile, windows, out, historical=None, workers=6):
    p = model.load(profile)
    digest = model.digest(profile)
    result = {"profile_sha256": digest}
    export = {}
    for name, where, designs in [
        ("window", windows, window.DESIGNS),
        ("confirm", windows / "confirm", window.CONFIRM),
    ]:
        meta = health(where, "window")
        if read_json(where, "topology")["devices"] != p["fabric"]["layout"]["devices"]:
            raise ValueError("topology changed")
        if name == "confirm":
            fit = window.fit_return(p, windows)
            if (
                fit != meta["forecast"]["cohort_fit"]
                or model.digest(windows / "window.jsonl.gz") != meta["forecast"]["training_sha256"]
            ):
                raise ValueError("confirmation was not frozen against the supplied calibration")
            result["placement"], export["sm"] = placement(where, fit)
        data = window.validate(where, p, digest)
        if name == "confirm":
            # This is a separate retrospective sensitivity check, not the
            # forecast frozen before observation. Keep both scores visible.
            def updated(case, fit=fit):
                q = window.query(p, case, "cohorts", fit=fit)
                q["preset"] = "h20"
                return simulate(p, q)["us"]

            with ThreadPoolExecutor(max_workers=workers) as pool:
                for r, t in zip(data, pool.map(updated, window.confirmation()), strict=True):
                    r["local_rr_us"] = t
        export[name] = data
        result[name] = summarize_window(data, designs)
        if name == "confirm":
            result[name]["retrospective_local_rr"] = stats(data, "local_rr_us")
        result[name]["forecast"] = meta["forecast"]
        left, right = ("base", "moved_delay") if name == "window" else ("cohorts", "cohorts_moved")
        result[name]["max_moved_delay_diff_us"] = max(
            abs(x[left + "_us"] - x[right + "_us"]) for x in data
        )
        print(name, json.dumps(result[name]["total"]), flush=True)
    if historical:
        result["historical"], export["history"] = history(p, historical, workers)
    out.mkdir(parents=True, exist_ok=True)
    for name, records in export.items():
        _write(out / (name + ".csv"), records)
    endpoint = endpoint_profile(digest, result["confirm"]["forecast"]["cohort_fit"], export["sm"])
    (out / "endpoint.json").write_text(json.dumps(endpoint, sort_keys=True, indent=2) + "\n")
    (out / "report.json").write_text(
        json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", type=Path, default=model.PROFILE)
    ap.add_argument("--windows", type=Path, default=DATA.parent / "h20-cycle")
    ap.add_argument("--history", type=Path, help="also rerun prior datasets, e.g. nvlink/data/h20")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--workers", type=int, choices=range(1, 17), default=6, help="historical replays in parallel"
    )
    a = ap.parse_args()
    evaluate(a.profile, a.windows, a.out, a.history, a.workers)


if __name__ == "__main__":
    main()
