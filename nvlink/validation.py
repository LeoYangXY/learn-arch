"""CPU replay: separate complete workloads, individual streams and microprobes."""

import csv
import json
from collections import Counter
from statistics import mean, median

from . import (
    addressing,
    collision,
    extensions,
    fabric,
    model,
    primitives,
    replay,
    striping,
    transactions,
)
from .records import (
    groupby,
    health,
    quantile,
    read_json,
    rows,
    time_us,
    trial_times,
    useful_bytes,
)


def _timing_stats(cases, predicted="pred_us"):
    errors = [abs(c[predicted] - c["actual_us"]) for c in cases]
    rel = [100 * e / c["actual_us"] for c, e in zip(cases, errors)]
    worst = cases[rel.index(max(rel))]
    return {
        "n": len(cases),
        "ape50_pct": median(rel),
        "ape90_pct": quantile(rel, 0.9),
        "ape95_pct": quantile(rel, 0.95),
        "max_ape_pct": max(rel),
        "mape_pct": mean(rel),
        "mae_us": mean(errors),
        "wape_pct": 100 * sum(errors) / sum(c["actual_us"] for c in cases),
        "worst": {k: worst[k] for k in ("family", "label", "actual_us", predicted)},
    }


def _summary(cases):
    stats = _timing_stats(cases)
    stats["endpoint"] = _timing_stats(cases, "endpoint_us")
    stats["spec"] = _timing_stats(cases, "spec_us")
    stats["median_trial_mad_pct"] = median(c["mad_pct"] for c in cases)
    stats["trial_mad_p95_pct"] = quantile([c["mad_pct"] for c in cases], 0.95)
    return stats


def _classes(cases, fn):
    return {k: fn(v) for k, v in groupby(cases, lambda x: x["family"]).items()}


def _baselines(p, c):
    """Strong baseline gets the same single-flow fit and repetition gap.

    Neither baseline knows queue order, release-dependent contention, reverse
    traffic, or predecessor dependencies. Both honor the last isolated release.
    """
    payload, service = Counter(), Counter()
    spec = endpoint = launch = 0.0
    for f in c["flows"]:
        mode = p["fabric"]["modes"][f["mode"]]
        b = c["count"] * f["bytes"]
        delay = f.get("release_us", 0)
        busy = b / (1000 * mode["gbps"])
        start = mode["launch_us"] + (c["count"] - 1) * mode["stream_gap_us"]
        for port in (("tx", f["src"]), ("rx", f["dst"])):
            payload[port] += b
            service[port] += busy
        launch = max(launch, start)
        spec = max(spec, delay + b / 450000)
        endpoint = max(endpoint, delay + busy + start)
    return max(spec, max(payload.values()) / 450000), max(endpoint, max(service.values()) + launch)


def _traffic(folder, profile_path, p, stage):
    meta = health(folder, stage)
    frozen = meta["forecast"]
    revision = frozen.get("clock_revision", 1)
    pred, signature = model.forecasts(p, stage, clock_revision=revision)
    if (
        frozen["predictions_sha256"] != signature
        or frozen["profile_sha256"] != model.digest(profile_path)
        or frozen["cases"] != len(pred)
        or frozen["frozen_utc"] > meta["start_utc"]
    ):
        raise ValueError(f"{stage}: cannot reproduce the pre-measurement forecast")
    cases, flows, revised = [], [], []
    first = {}
    for c in model.checked_cases(folder, stage):
        r = pred[model.key(c)]
        actual = time_us(c)
        first[model.key(c)] = actual
        spec, endpoint = _baselines(p, c)
        mad = median(abs(max(t) - actual) for t in c["us"])
        modes = {f["mode"] for f in c["flows"]}
        mode = next(iter(modes)) if len(modes) == 1 else "mixed"
        ident = {
            "stage": stage,
            "seq": c["seq"],
            "family": c["family"],
            "mode": mode,
            "label": f"{stage}:{c['seq']}",
        }
        if revision == 1:
            # Keep the signed-off predictions intact. Only a short or
            # dependency-masked release can change under the new clock.
            affected = any(
                0 < f.get("release_us", 0)
                and (f["release_us"] < p["fabric"]["gate_us"] or f.get("after"))
                for f in c["flows"]
            )
            now = model.simulate(p, model.request(c)) if affected else r
            revised.append({**ident, "actual_us": actual, "pred_us": now["us"], "original_us": r["us"]})
        cases.append(
            {
                **ident,
                "n_flows": len(c["flows"]),
                "count": c["count"],
                "bytes": useful_bytes(c),
                "actual_us": actual,
                "pred_us": r["us"],
                "ape_pct": 100 * abs(r["us"] / actual - 1),
                "endpoint_us": endpoint,
                "spec_us": spec,
                "mad_pct": 100 * mad / actual,
                "trial_min_us": min(map(max, c["us"])),
                "trial_max_us": max(map(max, c["us"])),
                "host_us": median(c["wall_us"]),
                "order_p10_us": r["order_p10_us"],
                "order_p90_us": r["order_p90_us"],
            }
        )
        for f, us, x in zip(c["flows"], trial_times(c), r["flows"]):
            flows.append(
                {
                    **ident,
                    "label": f"{stage}:{c['seq']}:{x['id']}",
                    "mode": f["mode"],
                    "src": f["src"],
                    "dst": f["dst"],
                    "bytes": f["bytes"] * c["count"],
                    "actual_us": us,
                    "pred_us": x["median_finish_us"],
                    "ape_pct": 100 * abs(x["median_finish_us"] / us - 1),
                    "order_p10_us": x["order_p10_us"],
                    "order_p90_us": x["order_p90_us"],
                }
            )
    result = {
        "forecast": frozen,
        "clock_revision": revision,
        "total": _summary(cases),
        "family": _classes(cases, _summary),
        "mode": {k: _summary(v) for k, v in groupby(cases, lambda c: c["mode"]).items()},
        "flow": _timing_stats(flows),
        "flow_family": _classes(flows, _timing_stats),
    }
    if revised:
        result["retrospective_clock"] = {
            "revision": model.CLOCK_REVISION,
            "total": _timing_stats(revised),
            "changed_batches": [c for c in revised if abs(c["pred_us"] - c["original_us"]) > 1e-8],
        }
    for name, select in (
        ("concurrent", lambda c: c["n_flows"] > 1),
        ("ordered", lambda c: c["family"].startswith("ordered_")),
        ("large_concurrent", lambda c: c["n_flows"] > 1 and c["bytes"] >= c["n_flows"] * 4 * 1024**2),
    ):
        subset = [c for c in cases if select(c)]
        if subset:
            result[name] = _summary(subset)
    other = folder / "repeat"
    if (other / (stage + "-run.json")).exists():
        again = health(other, stage)["forecast"]
        if (
            again["predictions_sha256"] != signature
            or again.get("clock_revision", 1) != revision
            or again["profile_sha256"] != frozen["profile_sha256"]
            or read_json(folder, "topology") != read_json(other, "topology")
        ):
            raise ValueError("repeat does not match the original setup")
        pairs = []
        for c in model.checked_cases(other, stage):
            key = model.key(c)
            pairs.append(
                {
                    "family": c["family"],
                    "label": f"repeat/{stage}:{c['seq']}",
                    "actual_us": time_us(c),
                    "first_us": first[key],
                    "pred_us": pred[key]["us"],
                }
            )
        result["repeat"] = {
            "forecast": again,
            "vs_model": _timing_stats(pairs),
            "vs_first_run": _timing_stats(pairs, "first_us"),
        }
    return result, cases, flows


def _side_checks(folder, p, stage):
    """Score the SM side stream separately; the last CE flow can mask it."""
    samples = []
    for c in rows(folder, stage):
        if c["family"] not in ("shared_side", "independent_side"):
            continue
        r = model.simulate(p, model.request(c))
        samples.append(
            {
                "family": c["family"],
                "label": f"{stage}:{c['seq']}",
                "actual_us": trial_times(c)[-1],
                "pred_us": r["flows"][-1]["median_finish_us"],
            }
        )
    return _classes(samples, _timing_stats)


def _counter_checks(p, folder):
    layout = p["fabric"]["layout"]
    result = {}
    # Recompute the two port histograms from the saved requests. Check the
    # address list of every flow, not only its chosen port in the manifest.
    routes = {}
    for b in rows(folder, "sectors"):
        n = len(b["indices"])
        s, d = b["src"], b["dst"]
        for i, x, y in zip(b["indices"], striping.decode(b["tx"], n), striping.decode(b["rx"], n)):
            if fabric.path_map(layout, s, d)[x] != y:
                raise ValueError("control allocation changes a physical port pairing")
            routes[s, d, i] = x
    for name in ("collision", "gather"):
        errors = []
        for c in rows(folder, name):
            if name == "collision":
                for f, indices in zip(c["flows"], c["indices"], strict=True):
                    if len(indices) * c["passes"] * striping.WIDTH != f["bytes"] or any(
                        routes[f["src"], f["dst"], i] != f["link"] for i in indices
                    ):
                        raise ValueError("address list contradicts the chosen physical link")
                tx, rx = collision.demands(layout, c["flows"])
                observed = c["kib"]
            else:
                expected = striping.predict(p["striping"], c)
                tx, rx = {1: expected["tx_bytes"]}, {0: expected["rx_bytes"]}
                observed = {"tx": {"1": c["tx"]}, "rx": {"0": c["rx"]}}
            for side, volumes in (("tx", tx), ("rx", rx)):
                for g, values in volumes.items():
                    errors.extend(
                        abs(b * len(c["us"]) - k * 1024)
                        for b, k in zip(values, observed[side][str(g)], strict=True)
                    )
        result[name] = {
            "n": len(errors),
            "max_abs_bytes": max(errors),
            "wrong_over_2kib": sum(e > 2048 for e in errors),
        }
    raw = []
    for r in rows(folder, "routes"):
        if (r["src"], r["dst"]) not in addressing.FIT_PAIRS:
            fitted = p["fabric"]["modes"][r["mode"]]["raw_ratios"]
            raw.extend(100 * abs(a / b - 1) for a, b in zip(fitted, fabric.raw_ratios(r), strict=True))
    result["raw_4x64MiB"] = {
        "n": len(raw),
        "ape50_pct": median(raw),
        "ape95_pct": quantile(raw, 0.95),
        "max_ape_pct": max(raw),
    }
    nvls = []
    for run in read_json(folder, "multicast-counters"):
        for g, kib in run["kib"].items():
            for side in ("tx", "rx"):
                store = run["kind"] == "multicast_store"
                expect = g == "0" or (int(g) < run["group"] and (side == "rx") == store)
                nvls.append(abs(sum(kib[side]) * 1024 - expect * run["input_bytes"]))
    result["multicast"] = {"n": len(nvls), "max_abs_bytes": max(nvls)}
    return result


def _components(p, folder):
    layout = p["fabric"]["layout"]
    details = []
    stats = {}
    for name, module in (
        ("primitives", primitives),
        ("transactions", transactions),
        ("striping", striping),
        ("extensions", extensions),
        ("collision", collision),
    ):
        samples = list(
            module.validate(layout, p[name], folder)
            if name == "collision"
            else module.validate(p[name], folder)
        )
        stats[name] = {"total": _timing_stats(samples), "family": _classes(samples, _timing_stats)}
        if name == "striping":
            stats[name]["two_bound_baseline"] = _timing_stats(samples, "two_bound_us")
            stats[name]["spread_controls"] = {
                c["label"]: {"actual_us": median(c["us"]), "pred_us": striping.predict(p[name], c)["us"]}
                for c in rows(folder, "gather")
                if c["split"] == "cal" and c["label"].startswith("spread")
            }
        if name == "transactions":
            counter = {}
            for field in ("tx_bytes", "rx_bytes", "raw_tx_bytes", "raw_rx_bytes"):
                errs = [
                    100 * abs(c["pred_" + field] / c["actual_" + field] - 1)
                    for c in samples
                    if c["pred_" + field] > 0
                ]
                counter[field] = {
                    "n": len(errs),
                    "ape50_pct": median(errs),
                    "ape95_pct": quantile(errs, 0.95),
                    "max_ape_pct": max(errs),
                }
            stats[name]["counter"] = counter
        for c in samples:
            c["ape_pct"] = 100 * abs(c["pred_us"] / c["actual_us"] - 1)
            if "query" in c:
                c["query"] = json.dumps(c["query"], sort_keys=True, separators=(",", ":"))
            details.append(c)
    return stats, details


def _csv(path, entries):
    fields = list(dict.fromkeys(k for c in entries for k in c))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in entries:
            writer.writerow({k: round(v, 6) if type(v) is float else v for k, v in row.items()})


def evaluate(folder, profile_path, stages, out=None):
    p = model.load(profile_path)
    for name, expected in p["evidence_sha256"].items():
        if model.digest(folder / name) != expected:
            raise ValueError(f"evidence changed since fitting: {name}")
    layout = p["fabric"]["layout"]
    report = {"schema": p["schema"], "profile_sha256": model.digest(profile_path)}
    cases, flows = [], []
    for stage in stages:
        summary, batches, streams = _traffic(folder, profile_path, p, stage)
        report[stage] = summary
        cases.extend(batches)
        flows.extend(streams)
    report["components"], details = _components(p, folder)
    report["side_stream"] = {
        stage: _side_checks(folder, p, stage)
        for stage in ("train", "test")
        if stage == "train" or stage in stages
    }
    report["wiring"] = fabric.audit_paths(layout, folder)
    report["addresses"] = addressing.audit(layout, p["addressing"], folder)
    report["counters"] = _counter_checks(p, folder)
    if (folder / "replay-run.json").exists():
        samples, counts = replay.validate(p, folder, report["profile_sha256"])
        report["components"]["indexed"] = {
            "total": _timing_stats(samples),
            "family": _classes(samples, _timing_stats),
        }
        report["counters"]["indexed"] = counts
        for c in samples:
            c["ape_pct"] = 100 * abs(c["pred_us"] / c["actual_us"] - 1)
        details.extend(samples)
    if (folder / "repeat" / "aux-run.json").exists():
        health(folder / "repeat", "aux")
        samples = primitives.validate(p["primitives"], folder / "repeat")
        report["components"]["primitives"]["repeat"] = {
            "family": _classes(samples, _timing_stats),
            "slow_remote_actors": primitives.calibrate(folder / "repeat")["slow_remote_actors"],
        }
    if out:
        out.mkdir(exist_ok=True, parents=True)
        _csv(out / "cases.csv", cases)
        _csv(out / "flows.csv", flows)
        _csv(out / "components.csv", details)
        (out / "report.json").write_text(
            json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n"
        )
    return report
