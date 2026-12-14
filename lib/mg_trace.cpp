#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <mg_trace.h>
#include <quda_api.h>
#include <util_quda.h>
#include <device.h>
#include <tune_quda.h>
#include "nvtx3/nvToolsExt.h"

namespace quda
{

  namespace mg_trace
  {

    namespace
    {
      struct Call {
        std::string role;
        qudaEvent_t start, stop;
      };
      struct Totals {
        long calls = 0;
        long iters = 0;
        double time = 0.0;
      };
      std::vector<Call> calls;                                // calls since the last report, in order of start
      std::vector<std::pair<qudaEvent_t, qudaEvent_t>> pool; // events of reported calls, for reuse
      std::map<std::string, Totals> totals;

      /** the print order: l0, then by level s0, c0, s1, c1, ..., then nv0, nv1, ... */
      std::pair<int, int> rank(const std::string &r)
      {
        const int level = r.size() > 1 ? std::atoi(r.c_str() + (r.compare(0, 2, "nv") == 0 ? 2 : 1)) : 0;
        if (r == "l0") return {0, 0};
        if (r.compare(0, 2, "nv") == 0) return {2, level};
        return {1, 2 * level + (r[0] == 'c' ? 1 : 0)};
      }
    } // namespace

    bool enabled()
    {
      static const bool on = getenv("QUDA_MG_TIMING") && strcmp(getenv("QUDA_MG_TIMING"), "1") == 0;
      return on;
    }

    Range::Range(const char *name) { nvtxRangePushA(name); }
    Range::~Range() { nvtxRangePop(); }

    Scope::Scope(const char *role, const char *base, const SolverParam *sp) : sp(sp)
    {
      nvtxRangePushA(role);
      if (base) {
        char buf[100]; // the prefix length of util_quda.cpp
        snprintf(buf, sizeof(buf), "%s %s", role, base);
        pushOutputPrefix(buf);
        prefix_pushed = true;
      }
      if (!enabled()) return;
      std::pair<qudaEvent_t, qudaEvent_t> ev;
      if (pool.empty()) {
        ev = {qudaChronoEventCreate(), qudaChronoEventCreate()}; // timing events (qudaEventCreate disables timing)
      } else {
        ev = pool.back();
        pool.pop_back();
      }
      qudaEventRecord(ev.first, device::get_default_stream());
      slot = static_cast<int>(calls.size());
      calls.push_back({role, ev.first, ev.second});
      iter0 = sp ? sp->iter : 0;
      totals[role].calls++;
    }

    Scope::~Scope()
    {
      if (slot >= 0) {
        qudaEventRecord(calls[slot].stop, device::get_default_stream());
        if (sp) totals[calls[slot].role].iters += sp->iter - iter0;
      }
      if (prefix_pushed) popOutputPrefix();
      nvtxRangePop();
    }

    bool kernel_profile()
    {
      static const bool on = getenv("QUDA_MG_KERNEL_PROFILE") && strcmp(getenv("QUDA_MG_KERNEL_PROFILE"), "1") == 0;
      return on;
    }

    void report(const char *phase)
    {
      if (kernel_profile()) { // QUDA's kernel profile of this phase alone (one file per setup and per solve)
        saveProfile(phase);
        flushProfile();
      }
      if (!enabled() || calls.empty()) return;
      qudaDeviceSynchronize();
      for (auto &c : calls) {
        totals[c.role].time += qudaEventElapsedTime(c.start, c.stop);
        pool.push_back({c.start, c.stop});
      }
      calls.clear();

      std::vector<std::pair<std::pair<int, int>, std::string>> roles;
      for (auto &t : totals) roles.push_back({rank(t.first), t.first});
      std::sort(roles.begin(), roles.end());
      if (getVerbosity() >= QUDA_SUMMARIZE) {
        pushOutputPrefix("");
        for (auto &r : roles) {
          const Totals &t = totals[r.second];
          printfQuda("%s QUDA MG timing (%s) #calls: %ld #its.: %ld time: %.4f s\n", r.second.c_str(), phase, t.calls,
                     t.iters, t.time);
        }
        popOutputPrefix();
      }
      totals.clear();
    }

  } // namespace mg_trace

} // namespace quda
