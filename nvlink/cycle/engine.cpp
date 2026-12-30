// A synchronous, integer-clock, lossless unicast fabric. Traffic is never
// divided by an empirical GB/s value here. All service is through resources.
#include "network.hpp"
#include <numeric>

namespace nvl {
class Machine {
    Config c{};
    std::array<GPU, GPUs> gpu{};
    std::array<Port, Ports> port{};
    std::vector<int> used, actors;
    std::vector<Flow> flows;
    std::vector<Transaction> tags;
    std::vector<std::vector<Event>> wheel;
    Tick now=0, pending=0, next_id=0, last_progress=0, finished=0;
    Tick sent=0, received=0, packets=0, retirements=0;
    int complete=0, events_written=0, trace_dropped=0;
    std::array<Match,Ports> va{}, grant{}, accept{};
    std::array<bool,Ports> in_busy{}, out_busy{};
    std::array<int,Ports> winning_vc{};
    std::array<int,Switches> switch_used{};
    std::array<Tick,Switches> switch_total{}, switch_blocked{};
    std::vector<Match> requests;

    bool tracing() const { return c.trace_limit && now>=c.trace_start && now<c.trace_end; }
    void log(const char* event,const Flit& f,int p,int v,int value=0) {
        if (!tracing()) return;
        if (events_written>=c.trace_limit) { ++trace_dropped; return; }
        ++events_written;
        std::cout<<"E "<<now<<' '<<event<<' '<<f.flow<<' '<<f.id<<' '<<f.tag<<' '<<f.part<<' '
                 <<int(f.kind)<<' '<<f.index<<' '<<f.count<<' '<<f.from<<' '<<f.to<<' '
                 <<p<<' '<<v<<' '<<value<<'\n';
    }
    void sample() const {
        if (!tracing()) return;
        const auto& p=port[c.trace_port];
        int inject=0, input=0, xbar=0, output=0, receive=0;
        int up=0, down=0, tx=0, rx=0, uc=0, dc=0;
        for (const auto& l:p.lane) {
            inject+=l.inject.size(); input+=l.input.size(); xbar+=l.reserved;
            output+=l.output.size(); receive+=l.receive.size();
            up+=l.up.available; down+=l.down.available;
            tx+=l.up.flying; rx+=l.down.flying;
            uc+=l.up.returning; dc+=l.down.returning;
        }
        const auto& g=gpu[c.trace_port/Columns];
        std::cout<<"S "<<now<<' '<<inject<<' '<<input<<' '<<xbar<<' '<<output<<' '<<receive<<' '
                 <<up<<' '<<down<<' '<<tx<<' '<<rx<<' '<<uc<<' '<<dc<<' '
                 <<c.tags-g.free_tags.size()<<' '<<g.services<<'\n';
    }
    void schedule(Step kind,int delay,int v,const Flit& f) {
        if (delay<1 || size_t(delay)>=wheel.size()) throw std::logic_error("bad pipeline delay");
        wheel[(now+delay)%wheel.size()].push_back({f,kind,v});
        ++pending;
    }
    void load(std::istream& in) {
        c.read(in);
        int count;
        require(bool(in>>count) && count>0 && count<=256,"invalid flow count");
        std::array<bool,Ports> mask{};
        flows.resize(count);
        int max_delay=std::max({c.link_delay,c.credit_delay,c.crossbar_cycles,c.arb_cycles,c.retire_cycles});
        for (int i=0;i<count;++i) {
            auto& f=flows[i];
            f.read(in,count);
            max_delay=std::max(max_delay,f.service);
            for (int extra:f.return_extra) max_delay=std::max(max_delay,c.retire_cycles+extra);
            gpu[f.actor()].flows.push_back(i);
            for (int col:f.columns) {
                mask[f.s*Columns+col]=true;
                mask[f.d*Columns+col]=true;
            }
        }
        require(max_delay<=1000000 && mask[c.trace_port],"invalid delay or inactive trace port");
        wheel.resize(max_delay+1);
        for (int p=0;p<Ports;++p) if (mask[p]) {
            used.push_back(p);
            gpu[p/Columns].ports.push_back(p);
            port[p].init(c);
        }
        requests.reserve(used.size()*c.vcs);
        tags.resize(c.tags*GPUs);
        for (int g=0;g<GPUs;++g) {
            if (!gpu[g].flows.empty()) actors.push_back(g);
            gpu[g].banks.resize(c.service_banks);
            for (int j=c.tags-1;j>=0;--j) gpu[g].free_tags.push_back(g*c.tags+j);
        }
    }
    static int charge(int bytes,bool read) {
        if (!read && (bytes==4 || bytes==8 || bytes==16)) return 16;
        return (bytes+31)/32*32;
    }
    // Payload is the modeled Data volume, not Raw or the number of symbols.
    // Requests, acknowledgements and padding occupy real slots on both hops.
    void encode(Flit& f,Kind kind,int bytes) const {
        f.kind=kind;
        int size;
        if (kind==Read || kind==Ack) {
            size=kind==Read ? c.request_bytes : c.ack_bytes;
            f.payload=0;
        } else {
            f.payload=charge(bytes,kind==Data);
            size=f.payload+c.header_bytes;
            if (kind==Atomic) size+=16;
            if ((kind==Write || kind==Posted || kind==Atomic) &&
                bytes%32!=0 && bytes!=8 && bytes!=16) size+=16;
        }
        f.index=0;
        f.count=(size+c.flit_bytes-1)/c.flit_bytes;
        f.born=now;
        f.ready=now+c.injection_cycles;
    }
    int injection_vc(int p,int target,bool reply,int need) {
        auto& q=port[p];
        int net=c.base(reply);
        int k=c.lanes();
        for (int j=0;j<(c.vc_mode==2 ? 1 : k);++j) {
            int offset=c.vc_mode==2 ? target : (q.enqueue_rr[net!=0]+j)%k;
            if (int(q.lane[net+offset].inject.size())+need<=c.inject_packets) {
                q.enqueue_rr[net!=0]=(offset+1)%k;
                return net+offset;
            }
        }
        return -1;
    }
    void enqueue(const Flit& f,int vc) {
        auto& l=port[f.from].lane[vc];
        l.inject.push_back(f);
        l.peak_inject=std::max(l.peak_inject,int(l.inject.size()));
        auto& flow=flows[f.flow];
        ++flow.packets; ++packets;
        flow.flits+=f.count;
        (f.reply() ? flow.reply_data : flow.req_data)+=f.payload;
        log(f.reply() ? "response" : "packet",f,f.from,vc,f.payload);
    }
    bool admit(int i) {
        auto& f=flows[i];
        auto& g=gpu[f.actor()];
        if (f.issued==f.transactions() || now<f.release || now<f.issue_after) return false;
        if (f.eligible==Never) {
            Tick ready=f.release;
            for (int j:f.dependencies) ready=std::max(ready,flows[j].finish);
            if (ready==Never) return false;
            f.eligible=ready;
        }
        if (!f.admitted) {
            if (f.engine && g.active[f.engine]>=(f.engine==1 ? c.ce_slots : c.sm_slots)) {
                f.stall(f.wait_engine,now); return false;
            }
            ++g.active[f.engine];
            f.admitted=true;
            f.issue_after=now+f.startup;
            if (f.startup) return false;
        }
        if (f.issued-f.retired>=Tick(f.window)) { f.stall(f.wait_window,now); return false; }
        if (f.chains && (f.runnable.empty() || f.runnable.front().second>now)) {
            f.stall(f.wait_chain,now); return false;
        }
        if (g.free_tags.empty()) { f.stall(f.wait_tags,now); return false; }
        int chain=f.chains ? f.runnable.front().first : -1;
        Tick offset=f.issued*f.txn_bytes;
        Tick step=f.chains ? Tick(chain)+f.progress[chain] : offset/256;
        int entry=step%f.columns.size();
        int col=f.columns[entry];
        int p=f.actor()*Columns+col;
        int remote=f.op==Read ? f.s : f.d;
        int size=std::min<Tick>(f.txn_bytes,f.bytes-offset);
        int parts=(size+f.packet_bytes-1)/f.packet_bytes;
        int v=injection_vc(p,remote,false,parts);
        if (v<0) { f.stall(f.wait_queue,now); return false; }
        if (f.chains) f.runnable.pop_front();
        int tag=g.free_tags.back();
        g.free_tags.pop_back();
        g.peak_tags=std::max(g.peak_tags,c.tags-int(g.free_tags.size()));
        auto& t=tags[tag];
        if (t.flow!=-1) throw std::logic_error("tag reused while outstanding");
        int addr=256*f.addresses[entry]+(f.chains ? 0 : offset%256);
        t={++next_id,now,i,chain,addr,parts,size,0,0};
        ++f.issued;
        f.first=std::min(f.first,now);
        f.peak_outstanding=std::max(f.peak_outstanding,int(f.issued-f.retired));
        f.issue_after=now+f.gap;
        if (f.burst && f.issued%f.burst==0) f.issue_after=now+std::max(f.gap,1+f.pause);
        for (int k=0;k<parts;++k) {
            Flit x;
            x.id=t.id; x.flow=i; x.tag=tag; x.part=k; x.from=p; x.to=remote*Columns+col;
            encode(x,Kind(f.op),std::min(f.packet_bytes,size-k*f.packet_bytes));
            if (!k) log("issue",x,p,v,chain);
            enqueue(x,v);
        }
        last_progress=now;
        return true;
    }
    void issue() {
        for (int a:actors) {
            auto& g=gpu[a];
            int n=g.flows.size();
            for (int slots=c.issue_width,miss=0;slots && miss<n;) {
                int i=g.flows[g.rr];
                g.rr=(g.rr+1)%n;
                if (admit(i)) { --slots; miss=0; }
                else ++miss;
            }
        }
    }
    void retire(const Flit& x) {
        auto& t=tags[x.tag];
        auto& f=flows[x.flow];
        auto& g=gpu[f.actor()];
        auto bit=Tick(1)<<x.part;
        if (t.id!=x.id || t.flow!=x.flow || !(t.requests & bit) || (t.results & bit))
            throw std::logic_error("invalid response or stale tag");
        t.results|=bit;
        log("fragment_done",x,x.to,-1,t.remaining-1);
        if (--t.remaining) return;
        if (t.requests!=t.results) throw std::logic_error("incomplete response");
        ++f.retired; ++retirements;
        Tick elapsed=now-t.start;
        f.sum_latency+=elapsed; f.min_latency=std::min(f.min_latency,elapsed);
        f.max_latency=std::max(f.max_latency,elapsed);
        ++f.durations[elapsed];
        if (t.chain>=0 && ++f.progress[t.chain]<f.steps)
            f.runnable.emplace_back(t.chain,now+f.think);
        log("retire",x,x.to,-1,t.chain);
        t.flow=-1;
        g.free_tags.push_back(x.tag);
        if (f.retired==f.transactions()) {
            --g.active[f.engine];
            f.finish=now;
            finished=now;
            ++complete;
        }
    }
    void deliver() {
        auto& due=wheel[now%wheel.size()];
        pending-=due.size();
        for (auto& e:due) {
            auto& x=e.flit;
            int v=e.vc;
            auto& src=port[x.from];
            auto& dst=port[x.to];
            switch (e.type) {
            case SwitchArrival: {
                auto& l=src.lane[v];
                --l.up.flying;
                if (c.check) l.ingress_order.accept(x);
                x.ready=now+(x.head() ? c.route_cycles : 0);
                l.input.push_back(x);
                l.peak_in=std::max(l.peak_in,int(l.input.size()));
                log("switch_in",x,x.from,v,l.input.size());
                break;
            }
            case Traverse:
                log("traverse",x,x.to,v);
                schedule(OutputReady,c.crossbar_cycles,v,x);
                break;
            case OutputReady: {
                auto& l=dst.lane[v];
                --l.reserved;
                l.output.push_back(x);
                log("switch_out",x,x.to,v,l.output.size());
                break;
            }
            case GpuArrival: {
                auto& l=dst.lane[v];
                --l.down.flying;
                if (c.check) l.receive_order.accept(x);
                x.ready=now+c.receive_cycles;
                l.receive.push_back(x);
                l.peak_rx=std::max(l.peak_rx,int(l.receive.size()));
                ++dst.rx_flits; ++received;
                if (x.tail()) dst.rx_data+=x.payload;
                log("gpu_in",x,x.to,v,l.receive.size());
                break;
            }
            case UpCredit: {
                auto& link=src.lane[v].up;
                --link.returning; ++link.available;
                log("up_credit",x,x.from,v,link.available);
                break;
            }
            case DownCredit: {
                auto& link=dst.lane[v].down;
                --link.returning; ++link.available;
                log("down_credit",x,x.to,v,link.available);
                break;
            }
            case Service:
                log("memory_done",x,x.to,v);
                if (x.kind==Posted) {
                    --gpu[x.to/Columns].services;
                    retire(x);
                } else dst.replies.push_back(x);
                break;
            case Retire:
                retire(x);
                break;
            }
        }
        if (!due.empty()) last_progress=now;
        due.clear();
    }
    void responses(int p) {
        auto& q=port[p];
        if (q.replies.empty()) return;
        Flit x=q.replies.front();
        int v=injection_vc(p,x.from/Columns,true,1);
        if (v<0) {
            ++q.service_stalls;
            log("reply_full",x,p,-1,q.replies.size());
            return;
        }
        q.replies.pop_front();
        --gpu[p/Columns].services;
        const auto& f=flows[x.flow];
        // The final transaction and its last packet can both be short.
        const auto& t=tags[x.tag];
        int bytes=std::min(f.packet_bytes,t.bytes-x.part*f.packet_bytes);
        if (t.id!=x.id || bytes<=0) throw std::logic_error("invalid delayed response");
        std::swap(x.from,x.to);
        encode(x,x.kind==Read ? Data : (x.kind==Atomic ? OldValue : Ack),bytes);
        enqueue(x,v);
    }
    bool memory_accept(const Flit& x,int v) {
        auto& f=flows[x.flow];
        auto& g=gpu[x.to/Columns];
        auto& t=tags[x.tag];
        if (g.services>=c.service_slots || g.accepted>=c.service_width) {
            ++g.blocked_target;
            log("target_busy",x,x.to,v,g.services);
            return false;
        }
        int bank=((t.address+x.part*f.packet_bytes)/128)%c.service_banks;
        if (g.banks[bank]>now) {
            ++g.blocked_bank;
            log("bank_busy",x,x.to,v,bank);
            return false;
        }
        if (x.kind==Atomic && f.atomic_word>=0) {
            auto& free=g.atomics[f.atomic_word];
            if (free>now) {
                ++g.blocked_atomic;
                log("atomic_busy",x,x.to,v,f.atomic_word);
                return false;
            }
            free=now+c.atomic_gap;
        }
        auto bit=Tick(1)<<x.part;
        if (t.id!=x.id || (t.requests & bit)) throw std::logic_error("duplicate request");
        t.requests|=bit;
        ++g.accepted;
        g.peak_services=std::max(g.peak_services,++g.services);
        g.banks[bank]=now+c.bank_gap;
        log("memory_begin",x,x.to,v,bank);
        schedule(Service,f.service,v,x);
        return true;
    }
    void consume(int p) {
        auto& q=port[p];
        if (q.rx_free>now) return;
        bool blocked=false;
        for (int k=0;k<c.vcs;++k) {
            int v=(q.rx_rr+k)%c.vcs;
            auto& l=q.lane[v];
            if (l.receive.empty() || l.receive.front().ready>now) continue;
            const Flit& x=l.receive.front();
            if (x.tail()) {
                if (x.reply()) {
                    const auto& extra=flows[x.flow].return_extra;
                    int hold=extra.empty() ? 0 : extra[tags[x.tag].chain%extra.size()];
                    schedule(Retire,c.retire_cycles+hold,v,x);
                } else if (!memory_accept(x,v)) { blocked=true; continue; }
            }
            log("consume",x,p,v,l.receive.size()-1);
            ++l.down.returning;
            schedule(DownCredit,c.credit_delay,v,x);
            l.receive.pop_front();
            q.rx_rr=(v+1)%c.vcs;
            q.rx_free=now+c.rx_period;
            return;
        }
        if (blocked) ++q.rx_stalls;
    }
    void targets() {
        if (!c.target_arbiter) {
            // Original candidate: phase can bias service when some physical
            // ports have no requests. Retain to replay pre-measurement runs.
            for (size_t i=0;i<used.size();++i) consume(used[(i+now)%used.size()]);
            return;
        }
        // Independent round-robin at each memory endpoint. A port returning
        // a response or presenting only body flits cannot advance its turn.
        for (auto& g:gpu) {
            int n=g.ports.size(), first=g.target_rr;
            for (int j=0;j<n;++j) {
                int idx=(first+j)%n;
                int before=g.accepted;
                consume(g.ports[idx]);
                if (g.accepted!=before) g.target_rr=(idx+1)%n;
            }
        }
    }
    // Serialize a single flit per physical link per opportunity, irrespective
    // of how many VCs have data. Re-use a VC only in FIFO order.
    template<bool Up> void send(int p) {
        auto& q=port[p];
        Tick& free=Up ? q.up_free : q.down_free;
        int& rr=Up ? q.up_rr : q.down_rr;
        if (now<free) return;
        int blocked=-1;
        for (int k=0;k<c.vcs;++k) {
            int v=(rr+k)%c.vcs;
            auto& l=q.lane[v];
            auto& queue=Up ? l.inject : l.output;
            if (queue.empty() || (Up && queue.front().ready>now)) continue;
            auto& credit=Up ? l.up : l.down;
            if (!credit.available) { blocked=v; continue; }
            auto& x=queue.front();
            credit.send();
            log(Up ? "gpu_tx" : "switch_tx",x,p,v,credit.available);
            schedule(Up ? SwitchArrival : GpuArrival,c.link_delay,v,x);
            if constexpr (Up) {
                ++sent; ++q.tx_flits; ++q.sent[x.kind];
                if (x.tail()) { q.tx_data+=x.payload; queue.pop_front(); }
                else ++x.index;
            } else {
                ++q.departed;
                queue.pop_front();
            }
            free=now+c.link_period;
            rr=(v+1)%c.vcs;
            return;
        }
        if (blocked>=0) {
            ++(Up ? q.up_stalls : q.down_stalls);
            auto& l=q.lane[blocked];
            log(Up ? "no_up_credit" : "no_down_credit",
                Up ? l.inject.front() : l.output.front(),p,blocked);
        }
    }
    bool prefer(int key,Tick age,const Match& prev,int rr,int previous_key) const {
        if (prev.input<0) return true;
        if (c.arbiter==1 && prev.age!=age) return age<prev.age;
        return std::pair(key<rr,key)<std::pair(previous_key<rr,previous_key);
    }
    int free_vc(const Port& dst,bool response) const {
        int base=c.base(response);
        for (int k=0;k<c.lanes();++k) {
            int v=base+(dst.pool_rr[base!=0]+k)%c.lanes();
            const auto& o=dst.lane[v];
            if (o.owner<0 && int(o.output.size())+o.reserved<c.output_flits) return v;
        }
        return -1;
    }
    // Route computation and output-VC allocation. The lock spans all body
    // flits, including any gaps caused by a missing upstream credit.
    void candidates() {
        requests.clear();
        for (int p:used) {
            va[p]={};
            in_busy[p]=out_busy[p]=false;
        }
        for (int p:used) for (int v=0;v<c.vcs;++v) {
            auto& l=port[p].lane[v];
            if (l.input.empty()) continue;
            const auto& x=l.input.front();
            if (x.ready>now) continue;
            if (l.route<0) {
                if (!x.head() || x.from!=p || x.from%Columns!=x.to%Columns)
                    throw std::logic_error("invalid packet route");
                l.route=x.to;
                log("route",x,p,v,l.route);
            }
            int out=l.route;
            auto& dst=port[out];
            Match req{p,v,out,x.born};
            if (l.allocated<0) {
                ++port[p].va_stalls;
                if (free_vc(dst,x.reply())>=0 &&
                    prefer(req.key(c.vcs),req.age,va[out],dst.va_rr,va[out].key(c.vcs))) va[out]=req;
            } else if (now>=l.alloc_ready) {
                auto& o=dst.lane[l.allocated];
                if (int(o.output.size())+o.reserved>=c.output_flits) {
                    ++port[p].output_stalls;
                    log("output_full",x,p,v,l.allocated);
                } else {
                    requests.push_back(req);
                    ++port[p].sa_stalls;
                }
            }
        }
        for (int out:used) if (va[out].input>=0) {
            Match m=va[out];
            auto& l=port[m.input].lane[m.lane];
            auto& dst=port[out];
            auto& x=l.input.front();
            int v=free_vc(dst,x.reply());
            l.allocated=v;
            l.alloc_ready=now+c.alloc_cycles;
            dst.lane[v].owner=m.key(c.vcs);
            dst.pool_rr[c.base(x.reply())!=0]=(v+1)%c.lanes();
            dst.va_rr=m.key(c.vcs)+1;
            --port[m.input].va_stalls;
            log("vc_alloc",x,m.input,m.lane,v);
        }
        if (tracing()) for (int p:used) for (int v=0;v<c.vcs;++v) {
            auto& l=port[p].lane[v];
            if (l.route>=0 && l.allocated<0 && !l.input.empty())
                log("vc_wait",l.input.front(),p,v,l.route);
        }
    }
    void transfer(const Match& m,int round) {
        auto& src=port[m.input];
        auto& dst=port[m.output];
        auto& l=src.lane[m.lane];
        auto& o=dst.lane[l.allocated];
        const Flit& x=l.input.front();
        if (o.owner!=m.key(c.vcs) || x.to!=m.output || in_busy[m.input] || out_busy[m.output])
            throw std::logic_error("invalid crossbar matching");
        in_busy[m.input]=out_busy[m.output]=true;
        winning_vc[m.input]=m.lane;
        ++o.reserved;
        o.peak_out=std::max(o.peak_out,int(o.output.size())+o.reserved);
        ++src.grants;
        --src.sa_stalls;
        ++l.up.returning;
        schedule(UpCredit,c.credit_delay,m.lane,x);
        schedule(Traverse,c.arb_cycles,l.allocated,x);
        log("grant",x,m.input,m.lane,l.allocated);
        if (round==0) {
            dst.grant_rr=m.key(c.vcs)+1;
            src.accept_rr=m.output+1;
        }
        if (x.tail()) {
            o.owner=-1;
            l.allocated=-1;
            l.route=-1;
        }
        l.input.pop_front();
    }
    void allocate() {
        if (requests.empty()) return;
        switch_used.fill(0);
        for (int r=0;r<(c.arbiter==2 ? c.iterations : 1);++r) {
            for (int p:used) { grant[p]={}; accept[p]={}; }
            // iSLIP: request, output grant, input accept. Pointers move
            // only on matches in the first iteration, not on a rejected grant.
            for (const Match& m:requests) if (!in_busy[m.input] && !out_busy[m.output]) {
                auto& g=grant[m.output];
                if (prefer(m.key(c.vcs),m.age,g,port[m.output].grant_rr,g.key(c.vcs))) g=m;
            }
            for (int p:used) if (grant[p].input>=0) {
                const auto& m=grant[p];
                auto& a=accept[m.input];
                if (prefer(p,m.age,a,port[m.input].accept_rr,a.output)) a=m;
            }
            int progress=0;
            for (size_t i=0;i<used.size();++i) {
                int p=used[(now+i)%used.size()];
                const auto& m=accept[p];
                if (m.input<0) continue;
                int chip=c.chip[p%Columns];
                if (c.switch_grants && switch_used[chip]>=c.switch_grants) {
                    ++switch_blocked[chip]; continue;
                }
                ++switch_used[chip]; ++switch_total[chip];
                transfer(m,r);
                ++progress;
            }
            if (!progress || requests.size()==1) break;
        }
        if (tracing()) for (const auto& m:requests) {
            const auto& l=port[m.input].lane[m.lane];
            // A grant has popped this flit, and may already expose another
            // packet. Record losers by their original (input, VC) match.
            if (!in_busy[m.input] || winning_vc[m.input]!=m.lane)
                log("sa_wait",l.input.front(),m.input,m.lane,l.allocated);
        }
    }
    void audit(bool final) const {
        Tick live=0;
        for (int p:used) for (const auto& l:port[p].lane) {
            l.up.check(c.ingress_flits,l.input.size());
            l.down.check(c.receiver_flits,l.receive.size());
            if (l.reserved<0 || l.reserved+int(l.output.size())>c.output_flits ||
                int(l.inject.size())>c.inject_packets)
                throw std::logic_error("finite buffer overflow");
            if (final && (l.up.available!=c.ingress_flits || l.down.available!=c.receiver_flits ||
                          l.owner!=-1 || l.route!=-1 || l.reserved || !l.output.empty() ||
                          !l.inject.empty() || l.ingress_order.next || l.receive_order.next))
                throw std::logic_error("network did not drain");
        }
        for (const auto& g:gpu) {
            if (g.services<0 || g.services>c.service_slots || (final && g.services))
                throw std::logic_error("service slot imbalance");
            live+=c.tags-g.free_tags.size();
        }
        if (next_id!=retirements+live || (final && (live || sent!=received || pending)))
            throw std::logic_error("transaction or flit imbalance");
    }
    void print() const {
        std::cout<<"M "<<finished<<' '<<now<<' '<<next_id<<' '<<packets<<' '<<sent<<' '
                 <<received<<' '<<events_written<<' '<<trace_dropped<<'\n';
        for (const auto& f:flows) {
            std::cout<<"F "<<f.eligible<<' '<<f.first<<' '<<f.finish<<' '<<f.issued<<' '
                     <<f.retired<<' '<<f.packets<<' '<<f.flits<<' '<<f.req_data<<' '<<f.reply_data<<' '
                     <<f.peak_outstanding<<' '<<f.min_latency<<' '<<f.percentile(50)<<' '
                     <<f.percentile(95)<<' '<<f.max_latency<<' '<<f.sum_latency<<' '
                     <<f.wait_window<<' '<<f.wait_tags<<' '<<f.wait_queue<<' '
                     <<f.wait_engine<<' '<<f.wait_chain<<'\n';
        }
        for (const auto& g:gpu) {
            std::cout<<"G "<<g.peak_tags<<' '<<g.peak_services<<' '<<g.blocked_target<<' '
                     <<g.blocked_bank<<' '<<g.blocked_atomic<<'\n';
        }
        for (int p:used) {
            const auto& q=port[p];
            std::cout<<"P "<<p<<' '<<q.tx_flits<<' '<<q.rx_flits<<' '<<q.tx_data<<' '
                     <<q.rx_data<<' '<<q.grants<<' '<<q.up_stalls<<' '<<q.down_stalls<<' '
                     <<q.rx_stalls<<' '<<q.service_stalls<<' '<<q.va_stalls<<' '
                     <<q.sa_stalls<<' '<<q.output_stalls;
            for (Tick x:q.sent) std::cout<<' '<<x;
            std::cout<<'\n';
            for (int v=0;v<c.vcs;++v) {
                const auto& l=q.lane[v];
                if (l.peak_inject || l.peak_in || l.peak_rx || l.peak_out)
                    std::cout<<"V "<<p<<' '<<v<<' '<<l.peak_inject<<' '<<l.peak_in<<' '
                             <<l.peak_out<<' '<<l.peak_rx<<' '<<l.up.minimum<<' '<<l.down.minimum<<'\n';
            }
        }
        for (int i=0;i<Switches;++i) std::cout<<"X "<<switch_total[i]<<' '<<switch_blocked[i]<<'\n';
    }
public:
    void run() {
        load(std::cin);
        while (true) {
            for (auto& g:gpu) g.accepted=0;
            deliver();
            for (int p:used) responses(p);
            targets();
            issue();
            for (int p:used) { send<true>(p); send<false>(p); }
            candidates();
            allocate();
            if (c.check) audit(false);
            sample();
            if (complete==int(flows.size()) && pending==0) break;
            if (!pending && next_id>retirements && now-last_progress>Tick(
                std::max({4096,c.bank_gap,c.atomic_gap,c.rx_period,c.injection_cycles,
                          c.route_cycles+c.alloc_cycles})+c.link_period))
                throw std::runtime_error("no forward progress: check request/response VC isolation and credits");
            if (++now>c.max_cycles)
                throw std::runtime_error("max_cycles exceeded before drain; check dependency, buffers or limits");
        }
        audit(true);
        print();
    }
};
} // namespace nvl

int main() {
    std::ios::sync_with_stdio(false);
    try {
        nvl::Machine machine;
        machine.run();
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"nvl-cycle: "<<e.what()<<'\n';
        return 1;
    }
}
