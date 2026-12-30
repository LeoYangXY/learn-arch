"""Acquisition-only bindings. Never change link controls, clocks or counter state."""

import ctypes as ct
import os
import re
import subprocess
import time
from pathlib import Path

try:
    import pynvml as nv
except ModuleNotFoundError:
    nv = None  # Offline tests of the capture lifecycle use a simulated board.

N = 8
LINKS = 18
ALL = 0xFFFFFFFF
COUNTERS = {"tx": 138, "rx": 139, "wire_tx": 140, "wire_rx": 141}  # NVML Data and Raw, both KiB
ERRORS = {"replay": 161, "recovery": 162, "crc": 163}
BUILD = Path(__file__).resolve().parent / "build"
ACCESS = ("store", "load", "atomic")


def _integer(field):
    if field.nvmlReturn:
        raise RuntimeError(f"NVML field {field.fieldId}:{field.scopeId} returned {field.nvmlReturn}")
    types = {
        nv.NVML_VALUE_TYPE_UNSIGNED_INT: "uiVal",
        nv.NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: "ullVal",
        nv.NVML_VALUE_TYPE_UNSIGNED_LONG: "ulVal",
    }
    return getattr(field.value, types[field.valueType])


def _bdf(info):
    value = info.busId
    if isinstance(value, bytes):
        value = value.decode()
    return value.upper()


class Board:
    """All indices are ordered by PCI bus, not inherited process ordinals."""

    def __init__(self):
        if nv is None:
            raise RuntimeError("hardware acquisition requires nvidia-ml-py")
        if os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
            raise RuntimeError("need all eight cards, no CUDA_VISIBLE_DEVICES or CUDA_LAUNCH_BLOCKING=1")
        os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_MODULE_LOADING="EAGER")
        nv.nvmlInit()
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        self.gpus = sorted(handles, key=lambda h: _bdf(nv.nvmlDeviceGetPciInfo(h)))
        if len(handles) != N or not all(nv.nvmlDeviceGetName(h) == "NVIDIA H20" for h in handles):
            raise RuntimeError("this measurement suite requires eight NVIDIA H20s")
        self.check()

    def check(self, allowed=()):
        for i, h in enumerate(self.gpus):
            foreign = [
                p
                for p in nv.nvmlDeviceGetComputeRunningProcesses(h)
                if p.pid != os.getpid() and p.pid not in allowed
            ]
            if foreign or nv.nvmlDeviceGetMemoryInfo(h).free < 4 * 2**30:
                raise RuntimeError(f"GPU {i} is occupied; stop rather than mix measurements")
            if nv.nvmlDeviceGetTemperature(h, 0) >= 82:
                raise RuntimeError(f"GPU {i} too hot for a controlled measurement")

    def status(self):
        return [
            {
                "sm_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                "mem_mhz": nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM),
                "temp_c": nv.nvmlDeviceGetTemperature(h, 0),
                "power_mw": nv.nvmlDeviceGetPowerUsage(h),
                "busy_pct": nv.nvmlDeviceGetUtilizationRates(h).gpu,
            }
            for h in self.gpus
        ]

    def topology(self):
        status = subprocess.check_output(["nvidia-smi", "nvlink", "-s"], text=True)
        speeds = {}
        for line in status.splitlines():
            if line.startswith("GPU "):
                ordinal = int(line.split()[1].rstrip(":"))
                speeds[ordinal] = {}
            match = re.search(r"Link (\d+):\s+([0-9.]+) GB/s", line)
            if match:
                speeds[ordinal][int(match[1])] = float(match[2])
        seen = set()
        result = []
        for g, h in enumerate(self.gpus):
            ports = nv.nvmlDeviceGetFieldValues(h, [(146, l) for l in range(LINKS)])
            lines = []
            for l, port in enumerate(ports):
                if (
                    not nv.nvmlDeviceGetNvLinkState(h, l)
                    or nv.nvmlDeviceGetNvLinkRemoteDeviceType(h, l) != nv.NVML_NVLINK_DEVICE_TYPE_SWITCH
                ):
                    raise RuntimeError(f"GPU {g}, link {l} not active via a switch")
                switch = _bdf(nv.nvmlDeviceGetNvLinkRemotePciInfo(h, l))
                number = _integer(port)
                if (switch, number) in seen:
                    raise RuntimeError("duplicate remote switch port")
                seen.add((switch, number))
                lines.append(
                    {
                        "link": l,
                        "switch": switch,
                        "port": number,
                        "smi_gbps": speeds[nv.nvmlDeviceGetIndex(h)][l],
                        "nvml_version": nv.nvmlDeviceGetNvLinkVersion(h, l),
                    }
                )
            result.append(
                {
                    "gpu": g,
                    "bdf": _bdf(nv.nvmlDeviceGetPciInfo(h)),
                    "memory_bytes": nv.nvmlDeviceGetMemoryInfo(h).total,
                    "links": lines,
                }
            )
        return {
            "driver": nv.nvmlSystemGetDriverVersion(),
            "gpu": "NVIDIA H20",
            "driver_api": nv.nvmlSystemGetCudaDriverVersion_v2(),
            "devices": result,
        }

    def counters(self, gpus=range(N), fields=COUNTERS, links=(ALL,)):
        """One snapshot after quiescing, not a simultaneous timestamp across GPUs."""
        out = {}
        for i in sorted(set(gpus)):
            # Bound each field query to 18 values. Keep the link axis explicit:
            # the installed NVML stack proved unreliable on a 72-field batch.
            out[i] = {}
            for key, field in fields.items():
                values = nv.nvmlDeviceGetFieldValues(self.gpus[i], [(field, l) for l in links])
                if [v.scopeId for v in values] != list(links) or not all(
                    v.fieldId == field for v in values
                ):
                    raise RuntimeError("NVML did not preserve the requested field scope")
                out[i][key] = [_integer(v) for v in values]
        return out

    def errors(self):
        return self.counters(fields=ERRORS, links=range(LINKS))


def delta(before, after):
    diff = {}
    for gpu, readings in before.items():
        diff[gpu] = {}
        for name, start in readings.items():
            values = [end - x for end, x in zip(after[gpu][name], start)]
            if min(values) < 0:
                raise RuntimeError("NVML counter went backwards during measurement")
            diff[gpu][name] = values
    return diff


class Transport:
    """The ABI mirrors the three fixed-width records in transport.cu."""

    def __init__(self, board, mib=256):
        self.lib = ct.CDLL(str(BUILD / "transport.so"))
        self.board = board
        for name in ("open", "plan", "run", "verify", "access", "close"):
            getattr(self.lib, "nvl_" + name).restype = ct.c_char_p
        info = ((ct.c_int * 10) * N)()
        self._call("open", mib, info)
        self.info = []
        for i, (sm, l2, major, minor, engines, domain, bus, dev, mask, atom) in enumerate(info):
            bdf = f"{domain:08X}:{bus:02X}:{dev:02X}.0"
            if (
                bdf != _bdf(nv.nvmlDeviceGetPciInfo(board.gpus[i]))
                or mask != 255 ^ (1 << i)
                or atom != mask
            ):
                raise RuntimeError(
                    "CUDA/NVML order or P2P capabilities differ from the required H20 node"
                )
            self.info.append(
                {
                    "sm": sm,
                    "l2_bytes": l2,
                    "cc": [major, minor],
                    "async_engines": engines,
                    "peer_mask": mask,
                    "native_atomic_mask": atom,
                }
            )

    def _call(self, name, *args):
        error = getattr(self.lib, "nvl_" + name)(*args)
        if error:
            raise RuntimeError(f"{name}: {error.decode()}")

    def prepare(self, flows):
        from .workloads import MODES

        record = ct.c_int * 7
        ops = (record * len(flows))(
            *(
                record(
                    f["src"],
                    f["dst"],
                    MODES.index(f["mode"]),
                    f["bytes"],
                    f.get("release_us", 0),
                    f.get("src_offset", 0),
                    f.get("dst_offset", 0),
                )
                for f in flows
            )
        )
        self._call("plan", ops, len(flows))
        self.times = (ct.c_float * len(flows))()

    def run(self, count=1, ordered=False):
        start = time.perf_counter_ns()
        self._call("run", count, self.times, int(ordered))
        host_us = (time.perf_counter_ns() - start) / 1000
        return [round(float(t), 5) for t in self.times], round(host_us, 3)

    def verify(self):
        self._call("verify")

    def access(
        self,
        op,
        actor,
        peer,
        rows,
        lanes,
        pitch_words,
        stride_bytes,
        offset_bytes=0,
        blocks=312,
        ilp=4,
        iterations=1,
    ):
        a = (ct.c_int * 11)(
            actor,
            peer,
            ACCESS.index(op),
            rows,
            lanes,
            pitch_words,
            stride_bytes,
            offset_bytes,
            blocks,
            ilp,
            iterations,
        )
        us = ct.c_float()
        self._call("access", a, ct.byref(us))
        return round(us.value, 5)

    def probe_init(self, mib=2, flip=False):
        for name in ("nvl_probe_init", "nvl_probe"):
            getattr(self.lib, name).restype = ct.c_char_p
        self._call("probe_init", mib, int(flip))

    def probe(self, requests, passes, label=False):
        record = ct.c_int * 3
        packed = (record * len(requests))(*(record(*x) for x in requests))
        us = (ct.c_float * N)()
        self._call("probe", packed, len(requests), passes, int(label), us)
        return {g: round(us[g], 5) for g in range(N) if us[g]}

    def close(self):
        self._call("close")
