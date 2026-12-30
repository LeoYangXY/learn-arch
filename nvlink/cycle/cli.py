"""Direct inspection, single-knob comparisons and standard VCD waveforms."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from .. import model
from . import simulate
from .configuration import BASE, PRESETS

PULSES = (
    "issue",
    "gpu_tx",
    "switch_in",
    "route",
    "vc_alloc",
    "grant",
    "traverse",
    "switch_out",
    "switch_tx",
    "gpu_in",
    "consume",
    "up_credit",
    "down_credit",
    "memory_begin",
    "memory_done",
    "response",
    "retire",
    "no_up_credit",
    "no_down_credit",
    "vc_wait",
    "sa_wait",
    "output_full",
    "target_busy",
    "atomic_busy",
    "bank_busy",
    "reply_full",
)


def register(commands):
    cmd = commands.add_parser("cycle", help="clocked packet/flit simulation (make -C nvlink cycle)")
    cmd.add_argument("request", type=Path, help="cycle request or unicast workload, - for stdin")
    cmd.add_argument("--profile", type=Path, default=model.PROFILE)
    cmd.add_argument("--preset", choices=tuple(PRESETS))
    cmd.add_argument("--set", dest="settings", metavar="NAME=VALUE", action="append", default=[])
    cmd.add_argument("--sweep", metavar="NAME=V1,V2,...", help="compare a hardware knob or preset")
    cmd.add_argument("--seed", type=int, default=4820)
    cmd.add_argument("--check", action="store_true", help="check credit conservation at every tick")
    cmd.add_argument("--events", type=Path, help="save chronological packet/credit transitions to CSV")
    cmd.add_argument("--vcd", type=Path, help="save clock, state and handshake signals for GTKWave")
    cmd.add_argument("--full", action="store_true", help="include all ports, queues and enabled traces")


def export(trace, tick_ns, *, events=None, vcd=None):
    if trace["truncated"]:
        raise ValueError("trace limit hit; shorten trace.cycles or raise trace.limit")
    samples = trace["cycles"]
    if not samples:
        raise ValueError("trace window starts after the network drained")
    if events and not trace["events"]:
        raise ValueError("no transitions in the selected interval")
    for target in (events, vcd):
        if target and target.exists():
            raise ValueError(f"refusing to overwrite {target}")
    if events:
        events.parent.mkdir(exist_ok=True, parents=True)
        with events.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trace["events"][0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(trace["events"])
    if not vcd:
        return
    # VCD timestamps are rounded to femtoseconds from absolute tick numbers,
    # not by repeatedly adding a rounded period. Values are end-of-tick state.
    watch = trace["watch"]
    pulses = defaultdict(set)
    for ev in trace["events"]:
        if ev["port"] == f"{watch['gpu']}:{watch['link']}":
            pulses[ev["cycle"]].add("pulse_" + ev["event"])
    signals = list(samples[0]) + ["pulse_" + event for event in PULSES]
    vcd.parent.mkdir(exist_ok=True, parents=True)
    with vcd.open("x") as f:
        print("$timescale 1 fs $end", file=f)
        print(f"$scope module GPU{watch['gpu']}_L{watch['link']} $end", file=f)
        print("$var wire 1 ! clk $end", file=f)
        for i, name in enumerate(signals):
            print(f"$var wire {1 if name.startswith('pulse_') else 32} s{i} {name} $end", file=f)
        print("$upscope $end\n$enddefinitions $end", file=f)
        prev = {}
        for sample in samples:
            t = sample["cycle"]
            print(f"#{round(t * tick_ns * 1e6)}\n1!", file=f)
            for i, name in enumerate(signals):
                val = sample[name] if name in sample else int(name in pulses[t])
                if val != prev.get(name):
                    print(f"{val}s{i}" if name.startswith("pulse_") else f"b{val:b} s{i}", file=f)
                    prev[name] = val
            print(f"#{round((t + 0.5) * tick_ns * 1e6)}\n0!", file=f)


def _option(item):
    name, sep, text = item.partition("=")
    if not sep or not text or name not in (*BASE, "tick_ns", "preset"):
        raise ValueError(f"expected config NAME=VALUE: {item}")
    parse = (
        str
        if name in ("arbiter", "target_arbiter", "vc_mode", "preset")
        else float
        if name == "tick_ns"
        else int
    )
    return name, [parse(v) for v in text.split(",")]


def short(r):
    return {
        "cycles": r["cycles"],
        "us": round(r["us"], 6),
        "drain_cycle": r["drain_cycle"],
        "goodput_gbps": round(r["goodput_gbps"], 4),
        "transactions": r["transactions"],
        "packets": r["packets"],
        "flits_per_hop": r["flits"],
        "credit_stall_port_cycles": sum(
            v["upstream_credit_stalls"] + v["downstream_credit_stalls"] for v in r["ports"]
        ),
        "max_tags_in_use": max(v["peak_tags"] for v in r["gpus"]),
        "finish_cycles": {f["id"]: f["finish_cycle"] for f in r["flows"]},
        "synthetic_routes": [f["id"] for f in r["flows"] if f["routing"] == "synthetic-uniform"],
    }


def run(args):
    text = sys.stdin.read() if str(args.request) == "-" else args.request.read_text()
    q = json.loads(text)
    if not isinstance(q, dict):
        raise TypeError("expected a JSON object")
    if q.get("kind") != "cycle":
        q = {"kind": "cycle", "workload": q}
    p = model.load(args.profile)
    if args.preset:
        q["preset"] = args.preset
    if args.check:
        q["check"] = True
    for option in args.settings:
        key, values = _option(option)
        if len(values) != 1 or key == "preset":
            raise ValueError("use --preset or --sweep for preset selection or lists")
        q.setdefault("config", {})[key] = values[0]
    if args.sweep:
        if args.events or args.vcd:
            raise ValueError("select one configuration before exporting a trace")
        key, values = _option(args.sweep)
        if len(values) > 64:
            raise ValueError("at most 64 points in one sweep")
        points = []
        for value in values:
            if key == "preset":
                q["preset"] = value
            else:
                q.setdefault("config", {})[key] = value
            result = simulate(p, q, seed=args.seed)
            points.append({"value": value, "result": result if args.full else short(result)})
        return {"sweep": key, "points": points}
    trace = bool(args.events or args.vcd)
    result = simulate(p, q, seed=args.seed, trace=trace)
    if trace:
        export(result["trace"], result["config"]["tick_ns"], events=args.events, vcd=args.vcd)
    return result if args.full else short(result)
