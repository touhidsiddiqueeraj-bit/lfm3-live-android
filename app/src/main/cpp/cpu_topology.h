#pragma once

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace lfm3 {

struct CpuCore {
    int id = 0;
    long max_freq_khz = 0;
};

struct CpuTopology {
    std::vector<CpuCore> cores_desc; // sorted fastest -> slowest
    std::string summary;

    static void elevate_current_thread(int nice_level = -10) {
        // SCHED_FIFO fails with EPERM on unrooted Android; lowering nice value works safely
        // and worker threads spawned by ggml_threadpool_new() inherit this scheduling priority.
        setpriority(PRIO_PROCESS, 0, nice_level);
    }

    static CpuTopology detect() {
        CpuTopology topo;
        long n_cpus = sysconf(_SC_NPROCESSORS_CONF);
        if (n_cpus <= 0) n_cpus = 4;
        if (n_cpus > GGML_MAX_N_THREADS) n_cpus = GGML_MAX_N_THREADS;

        for (int i = 0; i < (int) n_cpus; i++) {
            CpuCore c;
            c.id = i;
            c.max_freq_khz = read_cpu_freq(i);
            topo.cores_desc.push_back(c);
        }

        std::stable_sort(topo.cores_desc.begin(), topo.cores_desc.end(),
                         [](const CpuCore & a, const CpuCore & b) {
                             if (a.max_freq_khz != b.max_freq_khz) {
                                 return a.max_freq_khz > b.max_freq_khz;
                             }
                             return a.id > b.id; // prefer higher CPU indices on ties
                         });

        // Build compact summary like "8c: 1x3.2G 3x3.0G 4x2.0G"
        std::map<long, int, std::greater<long>> clusters;
        for (const auto & c : topo.cores_desc) {
            long bucket = c.max_freq_khz > 0 ? (c.max_freq_khz + 5000) / 10000 : 0;
            clusters[bucket]++;
        }
        std::ostringstream oss;
        oss << topo.cores_desc.size() << "c";
        for (const auto & kv : clusters) {
            if (kv.first > 0) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), " %dx%.2fG", kv.second, kv.first / 100.0);
                oss << buf;
            }
        }
        topo.summary = oss.str();
        return topo;
    }

    ggml_threadpool_params make_pool_params(int n_threads, uint32_t poll_level, bool strict) const {
        int clamped = std::max(1, std::min(n_threads, (int) cores_desc.size()));
        ggml_threadpool_params p = ggml_threadpool_params_default(clamped);
        std::memset(p.cpumask, 0, sizeof(p.cpumask));
        if (strict && !cores_desc.empty()) {
            for (int i = 0; i < clamped; i++) {
                int cid = cores_desc[(size_t) i].id;
                if (cid >= 0 && cid < GGML_MAX_N_THREADS) {
                    p.cpumask[cid] = true;
                }
            }
            p.strict_cpu = true;
        } else {
            p.strict_cpu = false;
        }
        // Use NORMAL here to avoid failed SCHED_FIFO EPERM calls; workers inherit elevated nice level
        p.prio = GGML_SCHED_PRIO_NORMAL;
        p.poll = poll_level;
        p.paused = true; // start idle to save battery until a turn begins
        return p;
    }

    static double get_rss_mb() {
        std::ifstream f("/proc/self/statm");
        long size = 0, resident = 0;
        if (!(f >> size >> resident)) return 0.0;
        long page_size = sysconf(_SC_PAGESIZE);
        return (double) resident * (double) page_size / (1024.0 * 1024.0);
    }

    static std::string cpu_features_summary() {
        std::string out;
        if (ggml_cpu_has_dotprod()) out += "dotprod ";
        if (ggml_cpu_has_matmul_int8()) out += "i8mm ";
        if (ggml_cpu_has_fp16_va()) out += "fp16 ";
        if (ggml_cpu_has_sve()) out += "sve ";
        if (out.empty()) out = "neon";
        else if (out.back() == ' ') out.pop_back();
        return out;
    }

private:
    static long read_cpu_freq(int cpu_id) {
        const char * patterns[] = {
            "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq",
            "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq",
        };
        char path[128];
        for (const char * pat : patterns) {
            std::snprintf(path, sizeof(path), pat, cpu_id);
            std::ifstream f(path);
            long khz = 0;
            if (f >> khz && khz > 0) return khz;
        }
        return 0;
    }
};

} // namespace lfm3
