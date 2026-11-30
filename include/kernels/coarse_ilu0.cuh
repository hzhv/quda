#pragma once

#include <color_spinor_field_order.h>
#include <kernel.h>
#include <array.h>
#include <warp_collective.h>
#include <coarse_ilu0.h>

/**
   @file coarse_ilu0.cuh

   Kernels of the block ILU(0) application of lib/coarse_ilu0.cu, z = Ut^{-1} D^{-1} L^{-1} r. One
   thread per (row, block component); the rows of one launch are the rows of one level of the
   triangular solve, so no thread reads a value written in the same launch. Blocks are stored
   column-major (component b of the input is the slow index), so that consecutive threads read
   consecutive values. The factors and the workspace are complex<float>; the fields are read and
   written through the native ColorSpinorField accessor in their own precision. A single-parity field
   (the even-odd coarse solve) is read as zero on the other parity and written on its own parity only.

   Global factors on several ranks (the matrix of all ranks on every GPU): the pack step copies this rank's
   field into a send buffer; the lower sweep reads its right-hand side from the gathered buffer of all ranks
   (src: the position of every global site in it, or -1 for a site of the other parity); the upper sweep
   writes the sites of this rank into its field (dst: the local index of every global site, or -1).
 */

namespace quda
{

  namespace ilu0
  {
    enum class Step { lower, diag, upper, pack };
  }

  template <typename store_t, int nColor_, ilu0::Step step_> struct CoarseILU0Arg : kernel_param<> {
    using real = typename mapper<store_t>::type;
    using C = complex<float>;
    static constexpr int nSpin = 2;
    static constexpr int nColor = nColor_;
    static constexpr int bs = nSpin * nColor;
    static constexpr ilu0::Step step = step_;
    using F = typename colorspinor::FieldOrderCB<real, nSpin, nColor, 1, QUDA_NATIVE_FIELD_ORDER, store_t, store_t, true>;

    F field;          ///< lower: the right-hand side r; upper: the solution z; diag: unused
    int field_parity; ///< -1: field is a full field; 0 or 1: field holds only the sites of that parity
    const int *rows;  ///< the rows of this level (lexicographic site indices); diag: unused
    const int *ptr;   ///< block CSR of the off-diagonal blocks of the sweep
    const int *col;
    const C *val;             ///< lower: L; upper: Ut; diag: D^{-1} (one block per site)
    const int *parity;        ///< parity of every site
    const C *in;              ///< diag: y; upper: w; lower: the gathered right-hand sides (or nullptr: read the field)
    C *out;                   ///< lower: y; diag: w; upper: z (the copy the next levels read); pack: the send buffer
    const int *src = nullptr; ///< lower with gathered input: position of every site in the gathered buffer, or -1
    const int *dst = nullptr; ///< upper: local index of every site in the field, or -1 (nullptr: the same index)
    int n_send = 0;           ///< sites per rank and right-hand side in the gathered buffer
    int nrhs = 1;             ///< right-hand sides in the gathered buffer
    int rhs = 0;              ///< the right-hand side of this application

    CoarseILU0Arg(const ColorSpinorField &field, int field_parity, unsigned int threads, const int *rows,
                  const int *ptr, const int *col, const C *val, const int *parity, const C *in, C *out) :
      kernel_param(dim3(threads, 1, 1)),
      field(field),
      field_parity(field_parity),
      rows(rows),
      ptr(ptr),
      col(col),
      val(val),
      parity(parity),
      in(in),
      out(out)
    {
    }
  };

  /**
     y_i = r_i - sum_{k < i} L_ik y_k for the rows i of one level of the lower solve
   */
  template <typename Arg> struct CoarseILU0Lower {
    const Arg &arg;
    constexpr CoarseILU0Lower(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const int r = tid / bs;
      const int a = tid - r * bs;
      const int i = arg.rows[r];
      const int s = a / Arg::nColor;
      const int c = a - s * Arg::nColor;

      // a single-parity input is zero on the sites of the other parity
      const int p = arg.parity[i];
      typename Arg::C acc(0.0f, 0.0f);
      if (arg.in) { // gathered from all ranks: rank-major, then right-hand side, site, component
        const int k = arg.src[i];
        if (k >= 0) {
          const int rank = k / arg.n_send, slot = k - rank * arg.n_send;
          acc = arg.in[((static_cast<size_t>(rank) * arg.nrhs + arg.rhs) * arg.n_send + slot) * bs + a];
        }
      } else if (arg.field_parity < 0 || p == arg.field_parity) {
        const complex<typename Arg::real> ri = arg.field(arg.field_parity < 0 ? p : 0, i >> 1, s, c);
        acc = typename Arg::C(ri.real(), ri.imag());
      }
      for (int q = arg.ptr[i]; q < arg.ptr[i + 1]; q++) {
        const typename Arg::C *B = arg.val + static_cast<size_t>(q) * bs * bs + a;
        const typename Arg::C *x = arg.out + static_cast<size_t>(arg.col[q]) * bs;
        for (int b = 0; b < bs; b++) acc -= B[b * bs] * x[b];
      }
      arg.out[static_cast<size_t>(i) * bs + a] = acc;
    }
  };

  /**
     w_i = D_i^{-1} y_i for every site i
   */
  template <typename Arg> struct CoarseILU0Diag {
    const Arg &arg;
    constexpr CoarseILU0Diag(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const int i = tid / bs;
      const int a = tid - i * bs;
      const typename Arg::C *B = arg.val + static_cast<size_t>(i) * bs * bs + a;
      const typename Arg::C *x = arg.in + static_cast<size_t>(i) * bs;
      typename Arg::C acc(0.0f, 0.0f);
      for (int b = 0; b < bs; b++) acc += B[b * bs] * x[b];
      arg.out[static_cast<size_t>(i) * bs + a] = acc;
    }
  };

  /**
     z_i = w_i - sum_{j > i} Ut_ij z_j for the rows i of one level of the upper solve; z_i goes to the
     output field and to the workspace copy that the next levels read
   */
  template <typename Arg> struct CoarseILU0Upper {
    const Arg &arg;
    constexpr CoarseILU0Upper(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const int r = tid / bs;
      const int a = tid - r * bs;
      const int i = arg.rows[r];
      const int s = a / Arg::nColor;
      const int c = a - s * Arg::nColor;

      typename Arg::C acc = arg.in[static_cast<size_t>(i) * bs + a];
      for (int q = arg.ptr[i]; q < arg.ptr[i + 1]; q++) {
        const typename Arg::C *B = arg.val + static_cast<size_t>(q) * bs * bs + a;
        const typename Arg::C *x = arg.out + static_cast<size_t>(arg.col[q]) * bs;
        for (int b = 0; b < bs; b++) acc -= B[b * bs] * x[b];
      }
      arg.out[static_cast<size_t>(i) * bs + a] = acc;
      // a single-parity output keeps only the sites of its parity (the others stay in the workspace), and the
      // global factors write the sites of this rank only
      const int p = arg.parity[i];
      const int l = arg.dst ? arg.dst[i] : i;
      if (l >= 0 && (arg.field_parity < 0 || p == arg.field_parity))
        arg.field(arg.field_parity < 0 ? p : 0, l >> 1, s, c) = complex<typename Arg::real>(acc.real(), acc.imag());
    }
  };

  /**
     send[slot] = r(site slot of this rank) for the sites of the field's subset (rows: their local indices,
     parity: their parities), one right-hand side
   */
  template <typename Arg> struct CoarseILU0Pack {
    const Arg &arg;
    constexpr CoarseILU0Pack(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const int k = tid / bs;
      const int a = tid - k * bs;
      const int l = arg.rows[k];
      const int s = a / Arg::nColor;
      const int c = a - s * Arg::nColor;
      const complex<typename Arg::real> r = arg.field(arg.field_parity < 0 ? arg.parity[k] : 0, l >> 1, s, c);
      arg.out[static_cast<size_t>(k) * bs + a] = typename Arg::C(r.real(), r.imag());
    }
  };

  /**
     The batched application: the same three sweeps for up to max_batch right-hand sides in one launch per level.
     A thread loads each factor value once and applies it to every right-hand side of the batch, so the factors are
     read once per call instead of once per right-hand side, and a call launches the levels once. Per right-hand
     side the operations are those of CoarseILU0Lower / Diag / Upper, in the same order: the results are the same.
     The workspace holds the right-hand sides one after the other (stride n * bs). ilu0::max_batch is in coarse_ilu0.h.
   */

  template <typename store_t, int nColor_, ilu0::Step step_> struct CoarseILU0BatchArg : kernel_param<> {
    using real = typename mapper<store_t>::type;
    using C = complex<float>;
    static constexpr int nSpin = 2;
    static constexpr int nColor = nColor_;
    static constexpr int bs = nSpin * nColor;
    static constexpr ilu0::Step step = step_;
    static constexpr int max_batch = ilu0::max_batch;
    using F = typename colorspinor::FieldOrderCB<real, nSpin, nColor, 1, QUDA_NATIVE_FIELD_ORDER, store_t, store_t, true>;

    F field[max_batch]; ///< lower: the right-hand sides; upper: the solutions
    int nrhs;           ///< right-hand sides of this batch
    int field_parity;
    const int *rows;
    const int *ptr;
    const int *col;
    const C *val;
    const int *parity;
    const C *in;   ///< diag: y; upper: w; lower: the gathered right-hand sides (or nullptr)
    C *out;        ///< lower: y; diag: w; upper: z
    size_t stride; ///< workspace values per right-hand side (n * bs)
    const int *src = nullptr;
    const int *dst = nullptr;
    int n_send = 0;
    int nrhs_gathered = 1; ///< right-hand sides in the gathered buffer
    int rhs0 = 0;          ///< the first of this batch in the gathered buffer

    CoarseILU0BatchArg(cvector_ref<const ColorSpinorField> &fields, int field_parity, unsigned int threads,
                       const int *rows, const int *ptr, const int *col, const C *val, const int *parity, const C *in,
                       C *out, size_t stride) :
      kernel_param(dim3(threads, 1, 1)),
      nrhs(static_cast<int>(fields.size())),
      field_parity(field_parity),
      rows(rows),
      ptr(ptr),
      col(col),
      val(val),
      parity(parity),
      in(in),
      out(out),
      stride(stride)
    {
      if (nrhs > max_batch) errorQuda("coarse ILU(0): batch of %d right-hand sides > %d", nrhs, max_batch);
      for (int k = 0; k < nrhs; k++) field[k] = F(fields[k]);
    }
  };

  template <typename Arg> struct CoarseILU0LowerBatch {
    const Arg &arg;
    constexpr CoarseILU0LowerBatch(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const int r = tid / bs;
      const int a = tid - r * bs;
      const int i = arg.rows[r];
      const int s = a / Arg::nColor;
      const int c = a - s * Arg::nColor;
      const int p = arg.parity[i];

      typename Arg::C acc[Arg::max_batch];
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++) {
        acc[k] = typename Arg::C(0.0f, 0.0f);
        if (k >= arg.nrhs) continue;
        if (arg.in) {
          const int g = arg.src[i];
          if (g >= 0) {
            const int rank = g / arg.n_send, slot = g - rank * arg.n_send;
            acc[k]
              = arg.in[((static_cast<size_t>(rank) * arg.nrhs_gathered + arg.rhs0 + k) * arg.n_send + slot) * bs + a];
          }
        } else if (arg.field_parity < 0 || p == arg.field_parity) {
          const complex<typename Arg::real> ri = arg.field[k](arg.field_parity < 0 ? p : 0, i >> 1, s, c);
          acc[k] = typename Arg::C(ri.real(), ri.imag());
        }
      }
      for (int q = arg.ptr[i]; q < arg.ptr[i + 1]; q++) {
        const typename Arg::C *B = arg.val + static_cast<size_t>(q) * bs * bs + a;
        const typename Arg::C *x = arg.out + static_cast<size_t>(arg.col[q]) * bs;
        for (int b = 0; b < bs; b++) {
          const typename Arg::C Bv = B[b * bs];
#pragma unroll
          for (int k = 0; k < Arg::max_batch; k++)
            if (k < arg.nrhs) acc[k] -= Bv * x[k * arg.stride + b];
        }
      }
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++)
        if (k < arg.nrhs) arg.out[k * arg.stride + static_cast<size_t>(i) * bs + a] = acc[k];
    }
  };

  template <typename Arg> struct CoarseILU0DiagBatch {
    const Arg &arg;
    constexpr CoarseILU0DiagBatch(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const int i = tid / bs;
      const int a = tid - i * bs;
      const typename Arg::C *B = arg.val + static_cast<size_t>(i) * bs * bs + a;
      const typename Arg::C *x = arg.in + static_cast<size_t>(i) * bs;
      typename Arg::C acc[Arg::max_batch];
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++) acc[k] = typename Arg::C(0.0f, 0.0f);
      for (int b = 0; b < bs; b++) {
        const typename Arg::C Bv = B[b * bs];
#pragma unroll
        for (int k = 0; k < Arg::max_batch; k++)
          if (k < arg.nrhs) acc[k] += Bv * x[k * arg.stride + b];
      }
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++)
        if (k < arg.nrhs) arg.out[k * arg.stride + static_cast<size_t>(i) * bs + a] = acc[k];
    }
  };

  template <typename Arg> struct CoarseILU0UpperBatch {
    const Arg &arg;
    constexpr CoarseILU0UpperBatch(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const int r = tid / bs;
      const int a = tid - r * bs;
      const int i = arg.rows[r];
      const int s = a / Arg::nColor;
      const int c = a - s * Arg::nColor;

      typename Arg::C acc[Arg::max_batch];
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++)
        acc[k] = k < arg.nrhs ? arg.in[k * arg.stride + static_cast<size_t>(i) * bs + a] : typename Arg::C(0.0f, 0.0f);
      for (int q = arg.ptr[i]; q < arg.ptr[i + 1]; q++) {
        const typename Arg::C *B = arg.val + static_cast<size_t>(q) * bs * bs + a;
        const typename Arg::C *x = arg.out + static_cast<size_t>(arg.col[q]) * bs;
        for (int b = 0; b < bs; b++) {
          const typename Arg::C Bv = B[b * bs];
#pragma unroll
          for (int k = 0; k < Arg::max_batch; k++)
            if (k < arg.nrhs) acc[k] -= Bv * x[k * arg.stride + b];
        }
      }
      const int p = arg.parity[i];
      const int l = arg.dst ? arg.dst[i] : i;
      const bool write = l >= 0 && (arg.field_parity < 0 || p == arg.field_parity);
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++) {
        if (k >= arg.nrhs) continue;
        arg.out[k * arg.stride + static_cast<size_t>(i) * bs + a] = acc[k];
        if (write)
          arg.field[k](arg.field_parity < 0 ? p : 0, l >> 1, s, c)
            = complex<typename Arg::real>(acc[k].real(), acc[k].imag());
      }
    }
  };

  /**
     The split application: the batched sweeps with every block product split over ilu0::split threads per (row,
     component). Thread s of a group holds columns [s * bs / split, (s + 1) * bs / split) of every block; the groups
     are the lanes j + s * (warp_size / split) of a warp, and warp_combine sums them into lane group 0, which
     writes. The profile of the one-thread-per-component sweeps (CoarseILU0Lower / Upper) shows them latency bound:
     a level has at most rows * bs threads, each a chain of 4 * bs dependent products; the split makes 8x the threads
     and 8x shorter chains. Device only (the host path would skip the combine).
   */
  template <typename store_t, int nColor_, ilu0::Step step_>
  struct CoarseILU0SplitArg : CoarseILU0BatchArg<store_t, nColor_, step_> {
    static constexpr int split = ilu0::split;
    static_assert((2 * nColor_) % split == 0, "the block size must be a multiple of the split");
    using CoarseILU0BatchArg<store_t, nColor_, step_>::CoarseILU0BatchArg;
  };

  template <typename Arg> struct CoarseILU0SplitIndex {
    int r; ///< row of the level (diag: site)
    int a; ///< output component
    int s; ///< column split
    __device__ __host__ inline CoarseILU0SplitIndex(int tid)
    {
      constexpr int width = device::warp_size() / Arg::split;
      const int lane = tid % device::warp_size(), warp = tid / device::warp_size();
      const int g = warp * width + lane % width;
      s = lane / width;
      r = g / Arg::bs;
      a = g - r * Arg::bs;
    }
  };

  /** acc[k] += sum over the columns of split s of B[b * bs + a] * x[k * stride + b] for the k < nrhs */
  template <typename Arg, typename V>
  __device__ __host__ inline void split_product(V &acc, const typename Arg::C *B, const typename Arg::C *x, int s,
                                                const Arg &arg)
  {
    constexpr int bs = Arg::bs, cols = Arg::bs / Arg::split;
#pragma unroll
    for (int j = 0; j < cols; j++) {
      const int b = s * cols + j;
      const typename Arg::C Bv = B[b * bs];
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++)
        if (k < arg.nrhs) acc[k] += Bv * x[k * arg.stride + b];
    }
  }

  template <typename Arg>
  struct CoarseILU0LowerSplit : KernelOps<op_warp_combine<array<typename Arg::C, Arg::max_batch>>> {
    const Arg &arg;
    constexpr CoarseILU0LowerSplit(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const CoarseILU0SplitIndex<Arg> t(tid);
      const int i = arg.rows[t.r];
      array<typename Arg::C, Arg::max_batch> acc {};
      for (int q = arg.ptr[i]; q < arg.ptr[i + 1]; q++)
        split_product(acc, arg.val + static_cast<size_t>(q) * bs * bs + t.a,
                      arg.out + static_cast<size_t>(arg.col[q]) * bs, t.s, arg);
      acc = warp_combine<Arg::split>(acc);
      if (t.s != 0) return;

      const int sp = t.a / Arg::nColor, c = t.a - sp * Arg::nColor;
      const int p = arg.parity[i];
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++) {
        if (k >= arg.nrhs) continue;
        typename Arg::C ri(0.0f, 0.0f);
        if (arg.in) {
          const int g = arg.src[i];
          if (g >= 0) {
            const int rank = g / arg.n_send, slot = g - rank * arg.n_send;
            ri = arg.in[((static_cast<size_t>(rank) * arg.nrhs_gathered + arg.rhs0 + k) * arg.n_send + slot) * bs + t.a];
          }
        } else if (arg.field_parity < 0 || p == arg.field_parity) {
          const complex<typename Arg::real> v = arg.field[k](arg.field_parity < 0 ? p : 0, i >> 1, sp, c);
          ri = typename Arg::C(v.real(), v.imag());
        }
        arg.out[k * arg.stride + static_cast<size_t>(i) * bs + t.a] = ri - acc[k];
      }
    }
  };

  template <typename Arg>
  struct CoarseILU0DiagSplit : KernelOps<op_warp_combine<array<typename Arg::C, Arg::max_batch>>> {
    const Arg &arg;
    constexpr CoarseILU0DiagSplit(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const CoarseILU0SplitIndex<Arg> t(tid);
      const int i = t.r;
      array<typename Arg::C, Arg::max_batch> acc {};
      split_product(acc, arg.val + static_cast<size_t>(i) * bs * bs + t.a, arg.in + static_cast<size_t>(i) * bs, t.s,
                    arg);
      acc = warp_combine<Arg::split>(acc);
      if (t.s != 0) return;
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++)
        if (k < arg.nrhs) arg.out[k * arg.stride + static_cast<size_t>(i) * bs + t.a] = acc[k];
    }
  };

  template <typename Arg>
  struct CoarseILU0UpperSplit : KernelOps<op_warp_combine<array<typename Arg::C, Arg::max_batch>>> {
    const Arg &arg;
    constexpr CoarseILU0UpperSplit(const Arg &arg) : arg(arg) { }
    static constexpr const char *filename() { return KERNEL_FILE; }

    __device__ __host__ inline void operator()(int tid)
    {
      constexpr int bs = Arg::bs;
      const CoarseILU0SplitIndex<Arg> t(tid);
      const int i = arg.rows[t.r];
      array<typename Arg::C, Arg::max_batch> acc {};
      for (int q = arg.ptr[i]; q < arg.ptr[i + 1]; q++)
        split_product(acc, arg.val + static_cast<size_t>(q) * bs * bs + t.a,
                      arg.out + static_cast<size_t>(arg.col[q]) * bs, t.s, arg);
      acc = warp_combine<Arg::split>(acc);
      if (t.s != 0) return;

      const int sp = t.a / Arg::nColor, c = t.a - sp * Arg::nColor;
      const int p = arg.parity[i];
      const int l = arg.dst ? arg.dst[i] : i;
      const bool write = l >= 0 && (arg.field_parity < 0 || p == arg.field_parity);
#pragma unroll
      for (int k = 0; k < Arg::max_batch; k++) {
        if (k >= arg.nrhs) continue;
        const typename Arg::C z = arg.in[k * arg.stride + static_cast<size_t>(i) * bs + t.a] - acc[k];
        arg.out[k * arg.stride + static_cast<size_t>(i) * bs + t.a] = z;
        if (write)
          arg.field[k](arg.field_parity < 0 ? p : 0, l >> 1, sp, c) = complex<typename Arg::real>(z.real(), z.imag());
      }
    }
  };

} // namespace quda
