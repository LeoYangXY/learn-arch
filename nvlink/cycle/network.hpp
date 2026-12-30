// Candidate H20 fabric, not NVIDIA RTL. One port here is one GPU's end
// of a measured bidirectional NVLink. The switch end is identified by it.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace nvl {
using Tick = std::uint64_t;
constexpr int GPUs = 8, Columns = 18, Ports = GPUs * Columns, Switches = 4;
constexpr Tick Never = std::numeric_limits<Tick>::max();
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Parameters are sent by name. Mismatched Python/native layouts must fail,
// rather than quietly changing an unrelated stage latency or buffer size.
struct Config {
    int flit_bytes, header_bytes, request_bytes, ack_bytes;
    int link_period, link_delay, credit_delay, ingress_flits, output_flits, receiver_flits;
    int vcs, vc_mode, arbiter, iterations, switch_grants;
    int route_cycles, alloc_cycles, arb_cycles, crossbar_cycles;
    int injection_cycles, receive_cycles, retire_cycles, rx_period;
    int issue_width, inject_packets, tags, service_slots, service_width, service_banks;
    int bank_gap, atomic_gap, ce_slots, sm_slots, target_arbiter;
    int check, trace_port, trace_limit;
    Tick trace_start, trace_end, max_cycles;
    std::array<int,Columns> chip{};

    void read(std::istream& s) {
        std::string name;
#define PARAM(x) require(bool(s >> name >> x) && name == #x, "bad cycle parameter: " #x)
        PARAM(flit_bytes); PARAM(header_bytes); PARAM(request_bytes); PARAM(ack_bytes);
        PARAM(link_period); PARAM(link_delay); PARAM(credit_delay);
        PARAM(ingress_flits); PARAM(output_flits); PARAM(receiver_flits);
        PARAM(vcs); PARAM(vc_mode); PARAM(arbiter); PARAM(iterations); PARAM(switch_grants);
        PARAM(route_cycles); PARAM(alloc_cycles); PARAM(arb_cycles); PARAM(crossbar_cycles);
        PARAM(injection_cycles); PARAM(receive_cycles); PARAM(retire_cycles); PARAM(rx_period);
        PARAM(issue_width); PARAM(inject_packets); PARAM(tags); PARAM(service_slots);
        PARAM(service_width); PARAM(service_banks); PARAM(bank_gap); PARAM(atomic_gap);
        PARAM(ce_slots); PARAM(sm_slots); PARAM(target_arbiter);
        PARAM(check); PARAM(trace_port); PARAM(trace_limit);
        PARAM(trace_start); PARAM(trace_end); PARAM(max_cycles);
#undef PARAM
        require(vcs >= 1 && vcs <= 16 && vc_mode >= 0 && vc_mode <= 2 &&
                (vc_mode == 0 || vcs%2 == 0) && (vc_mode != 2 || vcs == 16),
                "invalid VC policy");
        require(tags > 0 && tags <= 65536 && service_banks > 0 && service_banks <= 4096 &&
                flit_bytes >= 4 && link_period > 0 && link_delay >= link_period &&
                credit_delay > 0 && crossbar_cycles > 0 && arb_cycles > 0 &&
                retire_cycles > 0 && trace_port >= 0 && trace_port < Ports,
                "invalid resource or timing configuration");
        for (int& x:chip) require(bool(s >> x) && x >= 0 && x < Switches, "bad switch id");
    }

    int lanes() const { return vc_mode == 0 ? vcs : vcs/2; }
    int base(bool response) const { return response && vc_mode != 0 ? lanes() : 0; }
};

enum Kind { Read, Write, Atomic, Posted, Data, Ack, OldValue, Kinds };

// Packet descriptors are lazily serialized. Each copy sent down a link
// represents ONE flit, with an independently accounted credit.
struct Flit {
    Tick id = 0, ready = 0, born = 0;
    int tag = 0, flow = 0, part = 0, from = 0, to = 0;
    int payload = 0, count = 0, index = 0;
    Kind kind = Read;
    bool reply() const { return kind >= Data; }
    bool head() const { return index == 0; }
    bool tail() const { return index+1 == count; }
};

struct Reassembly {
    Tick id = 0;
    int part = 0, next = 0;
    Kind kind = Read;
    void accept(const Flit& f) {
        if (f.head()) {
            require(next == 0, "overlapping packet heads on a VC");
            id = f.id; part = f.part; kind = f.kind;
        }
        require(f.index == next && f.id == id && f.part == part && f.kind == kind,
                "lost, reordered or interleaved flit on a VC");
        next = f.tail() ? 0 : next+1;
    }
};

struct Credit {
    int available = 0, flying = 0, returning = 0, minimum = 0;
    explicit Credit(int depth): available(depth), minimum(depth) {}
    void send() {
        if (available <= 0) throw std::logic_error("transmission without credit");
        --available; ++flying;
        minimum = std::min(minimum, available);
    }
    void check(int depth, int resident) const {
        if (available < 0 || returning < 0 || flying < 0 ||
            available + flying + resident + returning != depth)
            throw std::logic_error("credit conservation violated");
    }
};

struct Lane {
    std::deque<Flit> inject, input, output, receive;
    Credit up, down;
    Reassembly ingress_order, receive_order;
    int reserved = 0;               // granted, still in SA/ST
    int owner = -1;                 // output VC lock: input port * vcs + VC
    int route = -1, allocated = -1; // per input VC, held until tail grant
    Tick alloc_ready = 0;
    int peak_in = 0, peak_out = 0, peak_rx = 0, peak_inject = 0;
    explicit Lane(const Config& c): up(c.ingress_flits), down(c.receiver_flits) {}
};

struct Port {
    std::vector<Lane> lane;
    std::deque<Flit> replies;
    Tick up_free = 0, down_free = 0, rx_free = 0;
    int enqueue_rr[2]{}, up_rr = 0, down_rr = 0, rx_rr = 0;
    int va_rr = 0, grant_rr = 0, accept_rr = 0, pool_rr[2]{};
    Tick tx_flits = 0, rx_flits = 0, tx_data = 0, rx_data = 0, departed = 0;
    Tick up_stalls = 0, down_stalls = 0, rx_stalls = 0, service_stalls = 0;
    Tick va_stalls = 0, sa_stalls = 0, output_stalls = 0, grants = 0;
    std::array<Tick,Kinds> sent{};
    void init(const Config& c) {
        lane.reserve(c.vcs);
        for (int i=0;i<c.vcs;++i) lane.emplace_back(c);
    }
};

struct Transaction {
    Tick id = 0, start = 0;
    int flow = -1, chain = -1, address = 0, remaining = 0, bytes = 0;
    std::uint64_t requests = 0, results = 0;
};

struct Flow {
    int s, d, op, engine, txn_bytes, packet_bytes, window, gap, burst, pause;
    int chains, steps, think, service, atomic_word;
    Tick bytes, release, startup;
    std::vector<int> columns, addresses, dependencies, return_extra;
    // Each read chain owns exactly one token. A response re-arms only its
    // chain (not any other warp), after think time and all packet fragments.
    std::deque<std::pair<int,Tick>> runnable;
    std::vector<int> progress;
    Tick issue_after = 0, eligible = Never, first = Never, finish = Never;
    Tick issued = 0, retired = 0, packets = 0, flits = 0, req_data = 0, reply_data = 0;
    Tick wait_tags = 0, wait_window = 0, wait_queue = 0, wait_engine = 0, wait_chain = 0;
    Tick stall_seen = Never, sum_latency = 0, max_latency = 0, min_latency = Never;
    std::map<Tick,Tick> durations;
    int peak_outstanding = 0;
    bool admitted = false;
    int actor() const { return op == Read ? d : s; }
    Tick transactions() const { return (bytes+txn_bytes-1)/txn_bytes; }
    void stall(Tick& counter, Tick now) {
        if (stall_seen != now) { ++counter; stall_seen = now; }
    }
    Tick percentile(int percent) const {
        Tick target=(retired*percent+99)/100;
        for (const auto& x:durations) {
            if (target<=x.second) return x.first;
            target-=x.second;
        }
        throw std::logic_error("empty transaction histogram");
    }
    void read(std::istream& in, int n) {
        int count, deps, extras;
        require(bool(in >> s >> d >> op >> engine >> txn_bytes >> packet_bytes >> window >> gap
                     >> burst >> pause >> chains >> steps >> think >> service >> atomic_word
                     >> bytes >> release >> startup >> count >> deps >> extras), "bad flow");
        require(s>=0 && s<GPUs && d>=0 && d<GPUs && s!=d && op>=0 && op<=3 &&
                engine>=0 && engine<=2 && txn_bytes>0 && txn_bytes<=256 &&
                packet_bytes>=4 && packet_bytes<=256 && window>0 && service>=1 && service<=1000000 &&
                chains>=0 && chains<=65536 && count>0 && count<=65536 && deps>=0 && deps<=n &&
                extras>=0 && extras<=chains && (!extras || op==Read) &&
                bytes>0 && bytes<=(Tick(1)<<40), "invalid flow field");
        columns.resize(count); addresses.resize(count); dependencies.resize(deps);
        for (int& v:dependencies) require(bool(in >> v) && v>=0 && v<n, "bad dependency");
        return_extra.resize(extras);
        for (int& v:return_extra) require(bool(in >> v) && v>=0 && v<=100000, "bad return delay");
        for (int i=0;i<count;++i)
            require(bool(in >> columns[i] >> addresses[i]) && columns[i]>=0 &&
                    columns[i]<Columns && addresses[i]>=0 && addresses[i]<8192, "bad path");
        if (chains) {
            require(steps>0 && Tick(chains)*steps==transactions(), "inconsistent chain length");
            progress.assign(chains,0);
            for (int i=0;i<chains;++i) runnable.emplace_back(i,0);
        }
    }
};

struct GPU {
    std::vector<int> flows, free_tags, ports;
    std::vector<Tick> banks;
    std::map<int,Tick> atomics;
    int rr = 0, target_rr = 0, accepted = 0, active[3]{}, services = 0, peak_services = 0, peak_tags = 0;
    Tick blocked_bank = 0, blocked_atomic = 0, blocked_target = 0;
};

enum Step { SwitchArrival, Traverse, OutputReady, GpuArrival, UpCredit, DownCredit, Service, Retire };
struct Event { Flit flit; Step type; int vc; };
struct Match {
    int input = -1, lane = -1, output = -1;
    Tick age = 0;
    int key(int vcs) const { return input*vcs+lane; }
};
} // namespace nvl
