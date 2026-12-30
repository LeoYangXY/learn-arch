"""Offline, cycle-stepped unicast simulation for the measured eight-H20 wiring."""

import subprocess
from pathlib import Path

from .configuration import compile_request

ENGINE = Path(__file__).resolve().parents[1] / "build" / "nvl-cycle"
PACKETS = ("read_req", "write", "atomic", "posted", "read_data", "write_ack", "old_value")
FIELDS = {
    "M": "cycles drain_cycle transactions packets flits received_flits events_written events_dropped",
    "G": "peak_tags peak_service_slots target_rejections bank_rejections atomic_rejections",
    "X": "grants limit_rejections",
    "F": (
        "eligible_cycle first_issue_cycle finish_cycle issued retired packets flits request_data_bytes "
        "response_data_bytes peak_outstanding min_cycles p50_cycles p95_cycles max_cycles latency_sum "
        "window_wait tag_wait injection_wait engine_wait chain_wait"
    ),
    "P": (
        "port tx_flits rx_flits tx_data_bytes rx_data_bytes grants upstream_credit_stalls "
        "downstream_credit_stalls receiver_stalls reply_stalls va_denials sa_denials full_output "
        + " ".join(PACKETS)
    ),
    "V": "port vc peak_injection_packets peak_input peak_output_reserved peak_receive min_up_credit min_down_credit",
    "E": "cycle event flow txn tag fragment kind flit flits from_port to_port port vc value",
    "S": (
        "cycle tx_packets switch_input crossbar switch_output gpu_input up_credit down_credit "
        "up_flight down_flight up_credit_return down_credit_return tags services"
    ),
}


def _port(layout, code):
    gpu, col = divmod(code, 18)
    link = layout["ports"][gpu][col]
    item = layout["devices"][gpu]["links"][link]
    return {"gpu": gpu, "link": link, "switch": item["switch"], "switch_port": item["port"]}


def _decode(stdout, layout, flows, config, controls):
    ports = {}
    out = {"config": config, "flows": [], "gpus": [], "switches": {}}
    chips = sorted(set(layout["switches"]))
    events, states = [], []
    for line in stdout.splitlines():
        code, *parts = line.split()
        row = dict(
            zip(
                FIELDS[code].split(),
                (int(v) if i != 1 or code != "E" else v for i, v in enumerate(parts)),
                strict=True,
            )
        )
        if code == "M":
            out.update(row)
        elif code == "G":
            out["gpus"].append(row)
        elif code == "X":
            out["switches"][chips[len(out["switches"])]] = row
        elif code == "F":
            f = flows[len(out["flows"])]
            row.update({k: v for k, v in f.items() if k not in ("paths", "engine")})
            row["finish_us"] = row["finish_cycle"] * config["tick_ns"] / 1000
            row["mean_cycles"] = row.pop("latency_sum") / row["retired"]
            out["flows"].append(row)
        elif code == "P":
            idx = row.pop("port")
            row.update(_port(layout, idx))
            row["sent_by_kind"] = {k: row.pop(k) for k in PACKETS}
            row["vc"] = []
            ports[idx] = row
        elif code == "V":
            ports[row.pop("port")]["vc"].append(row)
        elif code == "E":
            row["flow"] = flows[row["flow"]]["id"]
            row["kind"] = PACKETS[row["kind"]]
            for key in ("from_port", "to_port", "port"):
                ix = row[key]
                row[key] = f"{ix // 18}:{layout['ports'][ix // 18][ix % 18]}"
            if row["event"] in ("route", "vc_wait"):
                row["value"] = row["to_port"]
            events.append(row)
        elif code == "S":
            states.append(row)
    if len(out["flows"]) != len(flows) or "cycles" not in out:
        raise ValueError("incomplete cycle simulation")
    out["ports"] = list(ports.values())
    out["us"] = out["cycles"] * config["tick_ns"] / 1000
    out["useful_bytes"] = sum(f["bytes"] for f in flows)
    out["goodput_gbps"] = out["useful_bytes"] / (out["us"] * 1000)
    out["model"] = "candidate clocked unicast fabric, not NVIDIA RTL or calibrated PHY packet format"
    if controls["trace_limit"]:
        out["trace"] = {
            "watch": _port(layout, controls["trace_port"]),
            "events": events,
            "cycles": states,
            "truncated": bool(out["events_dropped"]),
        }
    if not (
        out["transactions"] == sum(f["retired"] for f in out["flows"])
        and out["packets"] == sum(f["packets"] for f in out["flows"])
        and out["flits"]
        == out["received_flits"]
        == sum(p["grants"] for p in ports.values())
        == sum(p["tx_flits"] for p in ports.values())
        == sum(p["rx_flits"] for p in ports.values())
        == sum(f["flits"] for f in out["flows"])
        == sum(s["grants"] for s in out["switches"].values())
        and sum(p["tx_data_bytes"] for p in ports.values())
        == sum(p["rx_data_bytes"] for p in ports.values())
        == sum(f["request_data_bytes"] + f["response_data_bytes"] for f in out["flows"])
    ):
        raise ValueError("cycle traffic does not conserve transactions, flits or data")
    return out


def simulate(profile, query, *, trace=False, seed=4820, engine=ENGINE):
    """Run a validated numeric program. No shell interpolation or device access."""
    program, flows, config, controls = compile_request(profile, query, trace, seed)
    path = Path(engine)
    if not path.is_file():
        raise ValueError("build the CPU-only cycle engine first: make -C nvlink cycle")
    result = subprocess.run(
        [str(path.resolve())], input=program, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"cycle engine exited {result.returncode}")
    return _decode(result.stdout, profile["fabric"]["layout"], flows, config, controls)
