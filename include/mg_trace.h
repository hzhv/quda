#pragma once

#include <invert_quda.h>

/**
   @file mg_trace.h

   Role labels and optional timing of the solvers of a multigrid solve, named as in MGProton: l0 the outer
   solver; s<l> the smoother of level l; c<l> the coarse solve made at level l (the solve of level l + 1); nv<l>
   the null-space solves of level l. Every line a solver prints inside a role starts with its label
   ("c1 MG level 2 (GPU): GCR: ..."), at no cost.

   With QUDA_MG_TIMING=1, every call of a role also records two events on the default stream (no synchronization),
   and report() prints, after the setup and after every outer solve, one line per role with its calls, iterations and
   GPU time (inclusive: the time of c0 contains that of s1 and c1), then starts over. Off by default.

   Every role call is also an NVTX range named after the role, and Range marks sub-steps (gcr:mat, ilu:gather, ...),
   so that an Nsight Systems timeline shows them. Without a tool attached, an NVTX range costs a few nanoseconds.
 */

namespace quda
{

  namespace mg_trace
  {

    /** @return whether QUDA_MG_TIMING=1 */
    bool enabled();

    /**
       A call of a role: the output prefix "<role> <base>" for its duration (base nullptr: the prefix is left alone,
       e.g. when the solver sets its own), and with timing on, its events and the iterations it adds to sp.iter
     */
    class Scope
    {
      int slot = -1;
      int iter0 = 0;
      const SolverParam *sp;
      bool prefix_pushed = false;

    public:
      Scope(const char *role, const char *base, const SolverParam *sp = nullptr);
      ~Scope();
      Scope(const Scope &) = delete;
      Scope &operator=(const Scope &) = delete;
    };

    /** An NVTX range only (no events, no prefix): a sub-step of a solver in an Nsight Systems timeline */
    class Range
    {
    public:
      explicit Range(const char *name);
      ~Range();
      Range(const Range &) = delete;
      Range &operator=(const Range &) = delete;
    };

    /** @return whether QUDA_MG_KERNEL_PROFILE=1 */
    bool kernel_profile();

    /**
       With timing on: print the totals of every role since the last report ("setup" or "solve"), and reset them.
       With QUDA_MG_KERNEL_PROFILE=1: also save QUDA's kernel profile of the phase (saveProfile, named after
       QUDA_PROFILE_OUTPUT_BASE) and reset its counts, so every setup and every solve has its own file
     */
    void report(const char *phase);

  } // namespace mg_trace

} // namespace quda
