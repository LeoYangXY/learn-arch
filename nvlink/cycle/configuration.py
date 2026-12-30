"""Compile observations and an explicit candidate architecture into cycle inputs."""

import hashlib
import json
from graphlib import CycleError, TopologicalSorter
from math import ceil, isfinite

from ..addressing import Page
from ..records import DATA, read_json

OPERATIONS = ("read", "write", "atomic", "posted")
MODES = {"sm_pull": "read", "sm_push": "write", "ce_push": "write", "ce_pull": "write"}
VC_MODES = ("shared", "split", "voq")
ARBITERS = ("rr", "oldest", "islip")
TARGET_ARBITERS = ("sweep", "local_rr")

# All timing constants in this block are candidate design choices in ticks,
# NOT observations of a physical NVIDIA clock, FIFO, or packet format.
BASE = {
    "flit_bytes": 16,
    "header_bytes": 16,
    "request_bytes": 16,
    "ack_bytes": 16,
    "link_period": 1,
    "link_delay": 12,
    "credit_delay": 16,
    "ingress_flits": 48,
    "output_flits": 12,
    "receiver_flits": 48,
    "vcs": 4,
    "vc_mode": "split",
    "arbiter": "islip",
    "iterations": 3,
    "switch_grants": 0,
    "route_cycles": 1,
    "alloc_cycles": 1,
    "arb_cycles": 1,
    "crossbar_cycles": 1,
    "injection_cycles": 1,
    "receive_cycles": 1,
    "retire_cycles": 2,
    "rx_period": 1,
    "issue_width": 4,
    "inject_packets": 192,
    "tags": 4096,
    "service_slots": 8192,
    "service_width": 4,
    "service_banks": 32,
    "bank_gap": 0,
    "atomic_gap": 4,
    "ce_slots": 1,
    "sm_slots": 2,
    "target_arbiter": "local_rr",
}
PRESETS = {
    "h20": {},
    "initial": {"target_arbiter": "sweep"},
    "fifo": {"vcs": 1, "vc_mode": "shared", "arbiter": "rr"},
    "voq": {
        "vcs": 16,
        "vc_mode": "voq",
        "ingress_flits": 12,
        "receiver_flits": 12,
        "output_flits": 3,
        "inject_packets": 48,
    },
    "tight": {"ingress_flits": 4, "receiver_flits": 4, "output_flits": 3},
    "long_credit": {"credit_delay": 128},
}
LIMITS = {
    "vcs": 16,
    "tags": 65536,
    "service_banks": 4096,
    "issue_width": 256,
    "iterations": 32,
    "switch_grants": 64,
    "flit_bytes": 128,
    "ack_bytes": 256,
    "request_bytes": 256,
    "header_bytes": 256,
}
FLOW_KEYS = (
    "src",
    "dst",
    "op",
    "engine",
    "txn_bytes",
    "packet_bytes",
    "window",
    "issue_gap",
    "burst",
    "pause_cycles",
    "chains",
    "steps",
    "think_cycles",
    "service_cycles",
    "atomic_word",
    "bytes",
    "release_cycle",
    "startup_cycles",
)
FLOW_OPTIONS = (set(FLOW_KEYS) - {"engine"}) | {
    "id",
    "mode",
    "after",
    "memory",
    "release_us",
    "link",
    "tx_links",
    "anchors",
    "indices",
    "offset_bytes",
    "passes",
    "page",
    "return_extra",
    "return_model",
    "sm_ids",
}


def integer(x, name, low=0, high=1_000_000):
    if type(x) is not int or not low <= x <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return x


def number(x, name, low, high):
    if type(x) not in (int, float) or not low <= x <= high or not isfinite(x):
        raise ValueError(f"out-of-range {name}")
    return x


def fields(q, allowed):
    if not isinstance(q, dict) or set(q) - set(allowed):
        raise ValueError(f"expected only fields: {sorted(allowed)}")


def reference_tick(p):
    # Nominal unit: serializing a 128 B response with a 16 B header takes
    # nine slots on one measured link. Do not refit on parameter sweeps.
    return 128 / (9 * p["collision"]["link_gbps"])


def settings(p, preset, overrides):
    if preset not in PRESETS:
        raise ValueError(f"unknown preset; use {list(PRESETS)}")
    fields(overrides, set(BASE) | {"tick_ns"})
    tick = number(overrides.get("tick_ns", reference_tick(p)), "tick_ns", 0.001, 1000)
    conf = {**BASE, **PRESETS[preset], **overrides}
    conf.pop("tick_ns", None)
    for k, v in conf.items():
        if k in ("vc_mode", "arbiter", "target_arbiter"):
            continue
        lower = 0 if k in ("bank_gap", "atomic_gap", "switch_grants", "header_bytes") else 1
        integer(v, k, lower, LIMITS.get(k, 65536))
    if conf["flit_bytes"] not in (4, 8, 16, 32, 64, 128):
        raise ValueError("flit_bytes must be a power of two from 4 to 128")
    if conf["link_delay"] < conf["link_period"]:
        raise ValueError("link_delay must cover at least one serialized flit")
    if conf["arbiter"] not in ARBITERS or conf["vc_mode"] not in VC_MODES:
        raise ValueError(f"use arbiter={ARBITERS} and vc_mode={VC_MODES}")
    if conf["target_arbiter"] not in TARGET_ARBITERS:
        raise ValueError(f"use target_arbiter={TARGET_ARBITERS}")
    if (conf["vc_mode"] != "shared" and conf["vcs"] % 2) or (
        conf["vc_mode"] == "voq" and conf["vcs"] != 16
    ):
        raise ValueError("split uses even vcs; voq uses 16 (8 destinations × 2 directions)")
    return conf, tick


def path_ticks(c):
    """Zero-queue time for a head from one endpoint to the other."""
    return (
        c["injection_cycles"]
        + 2 * c["link_delay"]
        + c["route_cycles"]
        + c["alloc_cycles"]
        + c["arb_cycles"]
        + c["crossbar_cycles"]
        + c["receive_cycles"]
    )


def _service(p, actor, op, memory):
    """Unidentified loop + endpoint residual, calibrated *once* at BASE.

    Only hot and low-reuse dependent reads and one dependent atomic were
    measured. Writes use a hot-read proxy; neither value is pure HBM latency.
    """
    primitive = p["primitives"]
    role = "slow_remote" if actor in primitive["slow_remote_actors"] else "common"
    name = "atomic_add_system" if op == "atomic" else "chase_" + memory
    delay = primitive["chain_ns"][role][name]["remote"]
    tails = 4 if op == "atomic" else 2
    return max(
        1, round(delay / reference_tick(p)) - 2 * path_ticks(BASE) - BASE["retire_cycles"] - tails
    )


def _warp_return(p, actor, f, chains, txn, packet, op):
    """Explicit opt-in. Do not silently transfer a probe's loop cost to general loads."""
    if (
        op != "read"
        or not chains
        or txn not in (128, 256)
        or packet != 128
        or any(k in f for k in ("return_extra", "service_cycles", "memory"))
    ):
        raise ValueError(
            "warp return requires 128/256 B dependent reads, 128 B packets and no manual delay"
        )
    endpoint = read_json(DATA.parent / "h20-cycle" / "validation", "endpoint")
    original = (json.dumps(p, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if endpoint["profile_sha256"] != hashlib.sha256(original).hexdigest():
        raise ValueError("the bundled warp calibration is specific to the measured H20 profile")
    fit = endpoint["fit"][str(txn)]
    if "sm_ids" in f:
        ids = f["sm_ids"]
        if not isinstance(ids, list) or len(ids) != chains:
            raise ValueError("sm_ids requires one SM ordinal per chain")
        groups = endpoint["sm_classes"][str(actor)]
        if any(type(i) is not int or str(i) not in groups for i in ids):
            raise ValueError("unobserved SM id")
        delays = [fit["return_extra"] if groups[str(i)] == "slow" else 0 for i in ids]
    else:
        delays = [0, fit["return_extra"]]
        if actor in p["primitives"]["slow_remote_actors"]:
            delays.reverse()
        delays = delays[:chains]
    return fit["service"], delays


def _map_paths(p, f, s, d, op, total, chains):
    layout = p["fabric"]["layout"]
    if "page" in f:
        fields(f["page"], {"anchors", "offset_bytes"})
        if set(f["page"]) & set(f) or "anchors" not in f["page"]:
            raise ValueError("page must contain anchors and no duplicate flow fields")
        f = {**f, **f["page"]}
    if sum(key in f for key in ("link", "tx_links", "anchors")) > 1:
        raise ValueError("choose one of link, tx_links or anchors")
    if "anchors" in f:
        if op == "atomic":
            raise ValueError("no measured page selector for atomics; use a link or tx_links")
        page = Page.fit(f["anchors"])
        if "indices" in f:
            if "offset_bytes" in f:
                raise ValueError("indices and offset_bytes are mutually exclusive")
            addresses = f["indices"]
        else:
            offset = integer(f.get("offset_bytes", 0), "offset_bytes", 0, 2**21 - 1)
            if chains or offset % 256 or total % 256 or offset + total > 2**21:
                raise ValueError("contiguous page requests require whole 256 B blocks inside one page")
            addresses = list(range(offset // 256, (offset + total) // 256))
        requester = d if op == "read" else s
        links = layout["ports"][requester]
        return [(links.index(page.link(i)), i) for i in addresses], "measured-page"
    if "indices" in f or "offset_bytes" in f:
        raise ValueError("address offsets and indices require five page anchors")
    # A link denotes a local port on the source of *useful data*, not
    # necessarily the issuer. Unknown pages get a labeled uniform surrogate.
    if "link" in f:
        links, source = [f["link"]], "pinned"
    elif "tx_links" in f:
        links, source = f["tx_links"], "given-sequence"
    else:
        links, source = list(range(18)), "synthetic-uniform"
    if not isinstance(links, list) or not 1 <= len(links) <= 8192:
        raise ValueError("tx_links requires 1..8192 link ordinals")
    return [
        (layout["ports"][s].index(integer(l, "link", 0, 17)), i) for i, l in enumerate(links)
    ], source


def _workload(q, seed):
    if "workload" not in q:
        return q.get("flows"), "direct"
    if "flows" in q:
        raise ValueError("provide flows or workload, not both")
    w = q["workload"]
    if not isinstance(w, dict):
        raise TypeError("workload must be a request object")
    kind = w.get("kind", "bulk")
    if kind == "alltoall":
        from ..model import _alltoall

        w = _alltoall(dict({"arbitration": "listed"}, **w), seed)
    if kind in ("bulk", "alltoall"):
        fields(w, {"kind", "flows", "count", "timing", "arbitration"})
        if w.get("count", 1) != 1:
            raise ValueError("use separate flows with after for repeated cycle submissions")
        if w.get("timing", "events") not in ("events", "service"):
            raise ValueError("unknown timing mode")
        if w.get("arbitration", "listed") != "listed":
            raise ValueError("cycle arbitration is deterministic; select it in config")
        return [dict({"mode": "ce_push"}, **f) for f in w["flows"]], w.get("timing", "events")
    if kind == "ports":
        fields(w, {"kind", "flows"})
        for f in w["flows"]:
            fields(f, {"src", "dst", "link", "bytes"})
        return [dict(f, op="read") for f in w["flows"]], "gather"
    if kind == "indexed":
        fields(w, {"kind", "flows", "passes"})
        for f in w["flows"]:
            fields(f, {"src", "dst", "indices", "anchors"})
        return [dict(f, op="read", passes=w["passes"]) for f in w["flows"]], "gather"
    raise ValueError("cycle workload supports bulk, alltoall, ports and indexed unicast only")


def _compile_flow(p, f, c, tick, timing, index):
    fields(f, FLOW_OPTIONS)
    s, d = integer(f["src"], "src", 0, 7), integer(f["dst"], "dst", 0, 7)
    if s == d:
        raise ValueError("cycle traffic must cross GPUs")
    mode = f.get("mode")
    if "mode" in f and (mode not in MODES or "op" in f):
        raise ValueError("specify either a bulk mode or a cycle op")
    op = MODES[mode] if mode else f.get("op", "read")
    if op not in OPERATIONS:
        raise ValueError(f"op must be one of {OPERATIONS}")
    actor = d if op == "read" else s
    engine = 0 if not mode else 1 if mode.startswith("ce") else 2
    default = 4 if op == "atomic" else 256 if engine == 1 else 128
    txn = integer(f.get("txn_bytes", default), "txn_bytes", 4, 256)
    packet = integer(f.get("packet_bytes", min(default, txn)), "packet_bytes", 4, 256)
    if 256 % txn or txn % packet or txn // packet > c["inject_packets"]:
        raise ValueError("transaction must divide 256 B; its whole packets must fit the injection FIFO")
    if op == "atomic" and (txn != 4 or packet != 4):
        raise ValueError("atomic models 32-bit add with a returned old word")
    if "atomic_word" in f and op != "atomic":
        raise ValueError("atomic_word identifies a contended atomic address only")
    chains = integer(f.get("chains", 0), "chains", 0, 65536)
    extra = f.get("return_extra", [])
    if not isinstance(extra, list) or len(extra) > chains or (extra and op != "read"):
        raise ValueError("return_extra is a repeating list of local delays for independent read chains")
    for v in extra:
        integer(v, "return_extra", 0, 100000)
    if "indices" in f and (not isinstance(f["indices"], list) or not 1 <= len(f["indices"]) <= 65536):
        raise ValueError("expected a bounded, nonempty array of block indices")
    if chains:
        if "bytes" in f or "passes" in f:
            raise ValueError("closed chains specify steps, not bytes or passes")
        steps = integer(f["steps"], "steps", 1)
        total = txn * chains * steps
    else:
        if "steps" in f or "think_cycles" in f:
            raise ValueError("steps and think_cycles require independent chains")
        steps = 0
        if "indices" in f:
            if "bytes" in f:
                raise ValueError("indexed streams derive total bytes from indices and passes")
            total = len(f["indices"]) * 256 * integer(f.get("passes", 1), "passes", 1)
        else:
            if "passes" in f:
                raise ValueError("passes requires indices")
            total = f["bytes"]
    if integer(total, "bytes", 4, 2**40) % 4:
        raise ValueError("cycle transfers require whole 32-bit words")
    paths, source = _map_paths(p, f, s, d, op, total, chains)
    memory = f.get("memory", "hot")
    if memory not in ("hot", "large") or (op != "read" and "memory" in f):
        raise ValueError("memory is hot or large for reads")
    service = integer(f.get("service_cycles", _service(p, actor, op, memory)), "service_cycles", 1)
    if f.get("return_model") == "warp":
        service, extra = _warp_return(p, actor, f, chains, txn, packet, op)
    elif "return_model" in f or "sm_ids" in f:
        raise ValueError("use return_model=warp for the measured SM groups")
    if "release_us" in f and "release_cycle" in f:
        raise ValueError("give only one release clock")
    release_us = number(f.get("release_us", 0), "release_us", 0, 1e8)
    release = integer(f.get("release_cycle", ceil(1000 * release_us / tick)), "release_cycle", 0, 10**10)
    startup = 0
    if timing == "events" and mode:
        entry = p["fabric"]["modes"][mode]
        launch = entry["chain_us"] if f.get("after") else entry["launch_us"]
        startup = max(
            0,
            round(launch * 1000 / reference_tick(p))
            - 2 * path_ticks(BASE)
            - _service(p, actor, op, memory),
        )
    elif timing == "gather":
        startup = max(
            0,
            round(p["collision"]["launch_us"] * 1000 / reference_tick(p))
            - 2 * path_ticks(BASE)
            - _service(p, actor, op, memory),
        )
    if "pause_cycles" in f and not f.get("burst"):
        raise ValueError("pause_cycles requires a positive burst size")
    name = f.get("id", index)
    after = f.get("after", [])
    if (
        type(name) not in (str, int)
        or not isinstance(after, list)
        or any(type(a) not in (str, int) for a in after)
        or len(set(map(str, after))) != len(after)
    ):
        raise ValueError("expected integer/string id and unique after list")
    return {
        "id": str(name),
        "after": list(map(str, after)),
        "src": s,
        "dst": d,
        "op": op,
        "mode": mode,
        "engine": engine,
        "txn_bytes": txn,
        "packet_bytes": packet,
        "bytes": total,
        "chains": chains,
        "steps": steps,
        "think_cycles": integer(f.get("think_cycles", 0), "think_cycles"),
        "window": integer(f.get("window", c["tags"]), "window", 1, 65536),
        "issue_gap": integer(f.get("issue_gap", 0), "issue_gap"),
        "burst": integer(f.get("burst", 0), "burst"),
        "pause_cycles": integer(f.get("pause_cycles", 0), "pause_cycles"),
        "atomic_word": integer(f.get("atomic_word", -1), "atomic_word", -1, 2**31 - 1),
        "service_cycles": service,
        "release_cycle": release,
        "startup_cycles": integer(f.get("startup_cycles", startup), "startup_cycles"),
        "routing": source,
        "paths": paths,
        "return_extra": extra,
    }


def compile_request(p, q, trace=False, seed=4820):
    fields(q, {"kind", "preset", "config", "flows", "workload", "max_cycles", "check", "trace"})
    preset = q.get("preset", "h20")
    conf, tick = settings(p, preset, q.get("config", {}))
    jobs, timing = _workload(q, seed)
    if not isinstance(jobs, list) or not 1 <= len(jobs) <= 256:
        raise ValueError("expected 1..256 flows")
    flows = [_compile_flow(p, f, conf, tick, timing, i) for i, f in enumerate(jobs)]
    ids = {f["id"]: i for i, f in enumerate(flows)}
    if len(ids) != len(flows) or any(set(f["after"]) - ids.keys() for f in flows):
        raise ValueError("duplicate id or missing predecessor")
    try:
        TopologicalSorter({f["id"]: f["after"] for f in flows}).prepare()
    except CycleError as exc:
        raise ValueError("cyclic dependencies") from exc
    if type(q.get("check", False)) is not bool:
        raise ValueError("check must be boolean")
    layout = p["fabric"]["layout"]
    chips = sorted(set(layout["switches"]))
    options = q.get("trace", {})
    fields(options, {"gpu", "link", "start", "cycles", "limit"})
    enabled = trace or "trace" in q
    first = flows[0]
    actor = first["dst"] if first["op"] == "read" else first["src"]
    watch = integer(options.get("gpu", actor), "trace gpu", 0, 7)
    link = integer(
        options.get("link", layout["ports"][watch][first["paths"][0][0]]), "trace link", 0, 17
    )
    port = watch * 18 + layout["ports"][watch].index(link)
    start = integer(options.get("start", 0), "trace start", 0, 10**10)
    controls = {
        "check": int(q.get("check", False)),
        "trace_port": port,
        "trace_limit": integer(options.get("limit", 12000), "trace limit", 1, 100000) if enabled else 0,
        "trace_start": start,
        "trace_end": start + integer(options.get("cycles", 2048), "trace cycles", 1, 65536),
        "max_cycles": integer(q.get("max_cycles", 10_000_000), "max_cycles", 1, 10**9),
    }
    hardware = dict(
        conf,
        vc_mode=VC_MODES.index(conf["vc_mode"]),
        arbiter=ARBITERS.index(conf["arbiter"]),
        target_arbiter=TARGET_ARBITERS.index(conf["target_arbiter"]),
    )
    lines = [f"{k} {v}" for k, v in {**hardware, **controls}.items()]
    lines.append(" ".join(str(chips.index(chip)) for chip in layout["switches"]))
    lines.append(str(len(flows)))
    for f in flows:
        values = [OPERATIONS.index(f[k]) if k == "op" else f[k] for k in FLOW_KEYS]
        values.extend([len(f["paths"]), len(f["after"]), len(f["return_extra"])])
        values.extend(ids[k] for k in f["after"])
        values.extend(f["return_extra"])
        lines.append(" ".join(map(str, values)))
        lines.append(" ".join(f"{col} {addr}" for col, addr in f["paths"]))
    return "\n".join(lines) + "\n", flows, dict(conf, tick_ns=tick), controls
