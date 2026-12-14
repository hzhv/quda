#include <algorithm>
#include <array>
#include <map>
#include <memory>

#include <coarse_ilu0.h>
#include <comm_quda.h>
#include <color_spinor_field.h>
#include <gauge_field.h>
#include <gauge_field_order.h>
#include <color_spinor_field_order.h>
#include <tunable_nd.h>
#include <kernels/coarse_ilu0.cuh>

namespace quda
{

  /**
     One launch of the ILU(0) application: one level of the lower or of the upper solve, or the
     block-diagonal multiply. The level is part of the tuning key, since the levels have different
     widths; every launch only writes rows that it does not read, so retuning it is harmless.
   */
  template <typename Arg, template <typename> class Functor> class CoarseILU0Launch : TunableKernel1D
  {
    Arg &arg;
    const int blocks; // off-diagonal blocks read by this launch
    const int nrhs;   // right-hand sides per launch
    unsigned int minThreads() const override { return arg.threads.x; }

  public:
    CoarseILU0Launch(const ColorSpinorField &meta, Arg &arg, const char *step, int level, int blocks, int nrhs = 1) :
      TunableKernel1D(meta), arg(arg), blocks(blocks), nrhs(nrhs)
    {
      char tmp[96];
      snprintf(tmp, sizeof(tmp), ",ilu0_%s,level=%d,rows=%u,nrhs=%d", step, level, arg.threads.x / Arg::bs, nrhs);
      strcat(aux, tmp);
      apply(device::get_default_stream());
    }

    void apply(const qudaStream_t &stream) override
    {
      TuneParam tp = tuneLaunch(*this, getTuning(), getVerbosity());
      launch<Functor>(tp, stream, arg);
    }

    long long flops() const override { return 8ll * Arg::bs * Arg::bs * blocks * nrhs; }
    long long bytes() const override
    {
      return static_cast<long long>(blocks) * Arg::bs * Arg::bs * sizeof(typename Arg::V)
        + 2ll * arg.threads.x * nrhs * sizeof(typename Arg::C);
    }
  };

  namespace ilu0
  {

    namespace
    {

      /** Host copy of a coarse gauge field in QDP order, in its own precision */
      std::unique_ptr<GaugeField> host_copy(const GaugeField &U)
      {
        GaugeFieldParam param(U);
        param.location = QUDA_CPU_FIELD_LOCATION;
        param.order = QUDA_QDP_GAUGE_ORDER;
        param.create = QUDA_NULL_FIELD_CREATE;
        param.pad = 0;
        // no ghost zone (nFace stays, GaugeField::copy checks it): in a multi-GPU build, GaugeField::copy of two
        // padded coarse fields also copies the ghost zone, which this unpadded host field does not have (segfault in
        // CopyGhost_)
        param.ghostExchange = QUDA_GHOST_EXCHANGE_NO;
        auto h = std::make_unique<GaugeField>(param);
        // reorder on the host: with the default QUDA_REORDER_LOCATION=GPU, this device -> host copy of a
        // coarse-geometry field into QDP order crashes in GaugeField::copy (QUDA 7b0449d2c)
        const QudaFieldLocation reorder = reorder_location();
        reorder_location_set(QUDA_CPU_FIELD_LOCATION);
        h->copy(U);
        reorder_location_set(reorder);
        return h;
      }

      /**
         The links of every site of this rank, as stored (no kappa), row-major blocks: 0 X(x); 1 + d Y_{d+4}(x), the
         forward hop of row x to x + d; 5 + d Y_d(x), whose dagger is the backward hop of row x + d to x
       */
      template <typename store_t, int bs> std::vector<cdouble> site_links(const GaugeField &Yh, const GaugeField &Xh)
      {
        constexpr int nSpin = 2;
        const gauge::FieldOrder<double, bs, nSpin, QUDA_QDP_GAUGE_ORDER, true, store_t> Y(Yh);
        const gauge::FieldOrder<double, bs, nSpin, QUDA_QDP_GAUGE_ORDER, true, store_t> X(Xh);
        const lat_dim_t &L = Yh.X();
        const int nl = L[0] * L[1] * L[2] * L[3];
        constexpr size_t bb = static_cast<size_t>(bs) * bs;
        std::vector<cdouble> raw(static_cast<size_t>(nl) * 9 * bb);
        for (int i = 0; i < nl; i++) {
          int x[4];
          lexCoords(i, L, x);
          const int parity = (x[0] + x[1] + x[2] + x[3]) & 1;
          const int x_cb = i >> 1;
          cdouble *r = raw.data() + static_cast<size_t>(i) * 9 * bb;
          for (int a = 0; a < bs; a++)
            for (int b = 0; b < bs; b++) {
              const complex<double> v = X(0, parity, x_cb, a, b);
              r[a * bs + b] = cdouble(v.real(), v.imag());
            }
          for (int d = 0; d < 4; d++)
            for (int a = 0; a < bs; a++)
              for (int b = 0; b < bs; b++) {
                const complex<double> f = Y(d + 4, parity, x_cb, a, b), g = Y(d, parity, x_cb, a, b);
                r[(1 + d) * bb + a * bs + b] = cdouble(f.real(), f.imag());
                r[(5 + d) * bb + a * bs + b] = cdouble(g.real(), g.imag());
              }
        }
        return raw;
      }

      template <int bs> std::vector<cdouble> site_links_bs(const GaugeField &Yh, const GaugeField &Xh)
      {
        if (Yh.Precision() == QUDA_DOUBLE_PRECISION) return site_links<double, bs>(Yh, Xh);
        if (Yh.Precision() == QUDA_SINGLE_PRECISION) return site_links<float, bs>(Yh, Xh);
        errorQuda("coarse ILU(0): coarse links in precision %d are not supported (use single or double, --prec-null)",
                  Yh.Precision());
        return {};
      }

    } // namespace

    BlockCSR build(const std::vector<cdouble> &raw, const std::vector<std::array<int, 4>> &coords, const lat_dim_t &L,
                   const lat_dim_t &G, const std::array<bool, 4> &drop, int bs, double kappa)
    {
      const int P = static_cast<int>(coords.size());
      const int nl = L[0] * L[1] * L[2] * L[3];
      const size_t bb = static_cast<size_t>(bs) * bs;
      if (raw.size() != static_cast<size_t>(P) * nl * 9 * bb)
        errorQuda("coarse ILU(0): %lu link values for %d ranks", raw.size(), P);

      // the hop of site x (rank r) in direction d: the global index of x + d, or -1 if it is dropped
      auto site = [&](int r, const int x[4]) {
        int g[4];
        for (int d = 0; d < 4; d++) g[d] = coords[r][d] * L[d] + x[d];
        return lexIndex(g, G);
      };
      auto hop = [&](int r, const int x[4], int d) {
        if (x[d] + 1 == L[d] && drop[d]) return -1;
        int g[4];
        for (int e = 0; e < 4; e++) g[e] = coords[r][e] * L[e] + x[e];
        g[d] = (g[d] + 1) % G[d];
        return lexIndex(g, G);
      };

      // the pattern: every row has its diagonal and the sites it hops to or that hop to it
      BlockCSR A;
      A.n = G[0] * G[1] * G[2] * G[3];
      A.bs = bs;
      std::vector<std::vector<int>> cols(A.n);
      for (int r = 0; r < P; r++)
        for (int l = 0; l < nl; l++) {
          int x[4];
          lexCoords(l, L, x);
          const int i = site(r, x);
          cols[i].push_back(i);
          for (int d = 0; d < 4; d++) {
            const int j = hop(r, x, d);
            if (j < 0) continue;
            cols[i].push_back(j);
            cols[j].push_back(i);
          }
        }
      A.ptr.assign(A.n + 1, 0);
      for (int i = 0; i < A.n; i++) {
        std::sort(cols[i].begin(), cols[i].end());
        cols[i].erase(std::unique(cols[i].begin(), cols[i].end()), cols[i].end());
        if (cols[i].empty()) errorQuda("coarse ILU(0): site %d of the matrix lattice belongs to no rank", i);
        A.col.insert(A.col.end(), cols[i].begin(), cols[i].end());
        A.ptr[i + 1] = static_cast<int>(A.col.size());
      }
      A.val.assign(A.col.size() * bb, 0.0);

      // the values: X on the diagonal, -kappa Y_{d+4}(x) at (x, x + d), -kappa Y_d(x)^dagger at (x + d, x); hops to the
      // same site add up
      for (int r = 0; r < P; r++)
        for (int l = 0; l < nl; l++) {
          int x[4];
          lexCoords(l, L, x);
          const int i = site(r, x);
          const cdouble *s = raw.data() + (static_cast<size_t>(r) * nl + l) * 9 * bb;
          cdouble *D = A.block(A.find(i, i));
          for (size_t k = 0; k < bb; k++) D[k] += s[k];
          for (int d = 0; d < 4; d++) {
            const int j = hop(r, x, d);
            if (j < 0) continue;
            cdouble *F = A.block(A.find(i, j));
            cdouble *B = A.block(A.find(j, i));
            const cdouble *f = s + (1 + d) * bb, *g = s + (5 + d) * bb;
            for (int a = 0; a < bs; a++)
              for (int b = 0; b < bs; b++) {
                F[a * bs + b] -= kappa * f[a * bs + b];
                B[a * bs + b] -= kappa * std::conj(g[b * bs + a]);
              }
          }
        }
      return A;
    }

    BlockCSR assemble(const GaugeField &Y, const GaugeField &X, double kappa, Scope scope)
    {
      if (Y.Geometry() != QUDA_COARSE_GEOMETRY) errorQuda("coarse ILU(0): Y has geometry %d, not coarse", Y.Geometry());
      if (X.Geometry() != QUDA_SCALAR_GEOMETRY) errorQuda("coarse ILU(0): X has geometry %d, not scalar", X.Geometry());
      if (Y.Ndim() != 4) errorQuda("coarse ILU(0): %d-dimensional coarse lattice not supported", Y.Ndim());
      if (Y.Ncolor() != X.Ncolor())
        errorQuda("coarse ILU(0): Y and X block sizes differ (%d, %d)", Y.Ncolor(), X.Ncolor());
      if (Y.Precision() != X.Precision())
        errorQuda("coarse ILU(0): Y and X precisions differ (%d, %d)", Y.Precision(), X.Precision());
      for (int d = 0; d < 4; d++)
        if (Y.X()[d] % 2 != 0) errorQuda("coarse ILU(0): coarse extent %d in direction %d is odd", Y.X()[d], d);

      // half (or quarter) precision links, as with a half-precision multigrid: widen them to single on the device
      // first; the factorization is FP64 and the factors FP32 either way
      auto widen = [](const GaugeField &U) {
        GaugeFieldParam param(U);
        param.create = QUDA_NULL_FIELD_CREATE;
        param.setPrecision(QUDA_SINGLE_PRECISION, true);
        auto w = std::make_unique<GaugeField>(param);
        w->copy(U);
        return w;
      };
      auto Yw = Y.Precision() < QUDA_SINGLE_PRECISION ? widen(Y) : nullptr;
      auto Xw = X.Precision() < QUDA_SINGLE_PRECISION ? widen(X) : nullptr;
      const GaugeField &Ys = Yw ? *Yw : Y;
      const GaugeField &Xs = Xw ? *Xw : X;

      auto Yh = Ys.Location() == QUDA_CPU_FIELD_LOCATION && Ys.Order() == QUDA_QDP_GAUGE_ORDER ? nullptr : host_copy(Ys);
      auto Xh = Xs.Location() == QUDA_CPU_FIELD_LOCATION && Xs.Order() == QUDA_QDP_GAUGE_ORDER ? nullptr : host_copy(Xs);
      const GaugeField &Yr = Yh ? *Yh : Ys;
      const GaugeField &Xr = Xh ? *Xh : Xs;

      std::vector<cdouble> raw;
      switch (Y.Ncolor()) {
      case 48: raw = site_links_bs<48>(Yr, Xr); break;
      case 64: raw = site_links_bs<64>(Yr, Xr); break;
      default:
        errorQuda("coarse ILU(0): block size %d (Nspin * Ncolor) not instantiated (24 or 32 null-space vectors)",
                  Y.Ncolor());
      }

      const lat_dim_t &L = Y.X();
      if (scope == Scope::local) {
        // this rank's block: a hop past the edge of the local lattice wraps around where the rank holds the whole
        // extent, and couples to another rank (dropped) otherwise
        std::array<bool, 4> drop;
        for (int d = 0; d < 4; d++) drop[d] = comm_dim(d) > 1;
        return build(raw, {{0, 0, 0, 0}}, L, L, drop, Y.Ncolor(), kappa);
      }

      // all ranks: gather the links and the grid coordinates of every rank (collective)
      const int P = comm_size();
      std::array<int, 4> me = {comm_coord(0), comm_coord(1), comm_coord(2), comm_coord(3)};
      std::vector<std::array<int, 4>> coords(P);
      comm_allgather(me.data(), coords.data(), sizeof(me));
      std::vector<cdouble> all(raw.size() * P);
      comm_allgather(raw.data(), all.data(), raw.size() * sizeof(cdouble));
      raw.clear();
      raw.shrink_to_fit();
      lat_dim_t G;
      for (int d = 0; d < 4; d++) G[d] = L[d] * comm_dim(d);
      return build(all, coords, L, G, {false, false, false, false}, Y.Ncolor(), kappa);
    }

    int globalIndex(int i, const lat_dim_t &L)
    {
      int x[4];
      lexCoords(i, L, x);
      lat_dim_t G;
      for (int d = 0; d < 4; d++) {
        x[d] += comm_coord(d) * L[d];
        G[d] = L[d] * comm_dim(d);
      }
      return lexIndex(x, G);
    }

    namespace
    {

      /** Copy between a host vector and a host field, through the host accessor */
      template <int nColor> struct HostAccess {
        using F = colorspinor::FieldOrderCB<double, 2, nColor, 1, QUDA_SPACE_SPIN_COLOR_FIELD_ORDER>;

        static void put(ColorSpinorField &f, const std::vector<cdouble> &v, const std::vector<int> &parity, int fp)
        {
          const F a(f);
          for (size_t i = 0; i < parity.size(); i++) {
            if (fp >= 0 && parity[i] != fp) continue;
            const size_t k = fp < 0 ? i : i / 2; // index of the site in v
            for (int s = 0; s < 2; s++)
              for (int c = 0; c < nColor; c++)
                a(fp < 0 ? parity[i] : 0, static_cast<int>(i >> 1), s, c)
                  = complex<double>(v[(k * 2 + s) * nColor + c].real(), v[(k * 2 + s) * nColor + c].imag());
          }
        }

        static void get(const ColorSpinorField &f, std::vector<cdouble> &v, const std::vector<int> &parity, int fp)
        {
          const F a(f);
          v.resize((fp < 0 ? parity.size() : parity.size() / 2) * 2 * nColor);
          for (size_t i = 0; i < parity.size(); i++) {
            if (fp >= 0 && parity[i] != fp) continue;
            const size_t k = fp < 0 ? i : i / 2;
            for (int s = 0; s < 2; s++)
              for (int c = 0; c < nColor; c++) {
                const complex<double> z = a(fp < 0 ? parity[i] : 0, static_cast<int>(i >> 1), s, c);
                v[(k * 2 + s) * nColor + c] = cdouble(z.real(), z.imag());
              }
          }
        }
      };

    } // namespace

    void hostPut(ColorSpinorField &f, const std::vector<cdouble> &v, const std::vector<int> &parity, int field_parity)
    {
      if (f.Ncolor() == 24)
        HostAccess<24>::put(f, v, parity, field_parity);
      else if (f.Ncolor() == 32)
        HostAccess<32>::put(f, v, parity, field_parity);
      else
        errorQuda("coarse ILU(0): Ncolor %d not instantiated", f.Ncolor());
    }

    void hostGet(const ColorSpinorField &f, std::vector<cdouble> &v, const std::vector<int> &parity, int field_parity)
    {
      if (f.Ncolor() == 24)
        HostAccess<24>::get(f, v, parity, field_parity);
      else if (f.Ncolor() == 32)
        HostAccess<32>::get(f, v, parity, field_parity);
      else
        errorQuda("coarse ILU(0): Ncolor %d not instantiated", f.Ncolor());
    }

    template <typename store_t, int nColor>
    void apply_impl(ColorSpinorField &out, const ColorSpinorField &in, const Device &d, int fp, int rhs)
    {
      constexpr int bs = 2 * nColor;
      const std::vector<int> &lp = *d.l_level_ptr;
      const std::vector<int> &up = *d.u_level_ptr;

      // lower solve, level after level: y_i = r_i - sum_{k < i} L_ik y_k, with r from the field or the gathered buffer
      for (int l = 0; l + 1 < static_cast<int>(lp.size()); l++) {
        const int beg = lp[l], rows = lp[l + 1] - beg;
        CoarseILU0Arg<store_t, nColor, Step::lower> arg(in, fp, rows * bs, d.l_rows + beg, d.l_ptr, d.l_col, d.l_val,
                                                        d.parity, d.recv, d.y);
        arg.src = d.src;
        arg.n_send = d.n_send;
        arg.nrhs = d.nrhs;
        arg.rhs = rhs;
        CoarseILU0Launch<decltype(arg), CoarseILU0Lower>(in, arg, d.recv ? "lower_gathered" : "lower", l, rows * 4);
      }

      // w = D^{-1} y
      {
        CoarseILU0Arg<store_t, nColor, Step::diag> arg(in, fp, d.n * bs, nullptr, nullptr, nullptr, d.dinv, d.parity,
                                                       d.y, d.w);
        CoarseILU0Launch<decltype(arg), CoarseILU0Diag>(in, arg, "diag", 0, d.n);
      }

      // upper solve, level after level: z_i = w_i - sum_{j > i} Ut_ij z_j
      for (int l = 0; l + 1 < static_cast<int>(up.size()); l++) {
        const int beg = up[l], rows = up[l + 1] - beg;
        CoarseILU0Arg<store_t, nColor, Step::upper> arg(out, fp, rows * bs, d.u_rows + beg, d.u_ptr, d.u_col, d.u_val,
                                                        d.parity, d.w, d.y);
        arg.dst = d.dst;
        CoarseILU0Launch<decltype(arg), CoarseILU0Upper>(out, arg, "upper", l, rows * 4);
      }
    }

    template <typename store_t, int nColor>
    void apply_split_impl(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const Device &d,
                          int fp, int rhs0)
    {
      constexpr int bs = 2 * nColor;
      const int nrhs = static_cast<int>(in.size());
      const size_t stride = static_cast<size_t>(d.n) * bs;
      const std::vector<int> &lp = *d.l_level_ptr;
      const std::vector<int> &up = *d.u_level_ptr;
      vector_ref<const ColorSpinorField> outc(out.begin(), out.end());

      for (int l = 0; l + 1 < static_cast<int>(lp.size()); l++) {
        const int beg = lp[l], rows = lp[l + 1] - beg;
        CoarseILU0SplitArg<store_t, nColor, Step::lower> arg(in, fp, rows * bs * split, d.l_rows + beg, d.l_ptr,
                                                             d.l_col, d.l_val, d.parity, d.recv, d.y, stride);
        arg.src = d.src;
        arg.n_send = d.n_send;
        arg.nrhs_gathered = d.nrhs;
        arg.rhs0 = rhs0;
        CoarseILU0Launch<decltype(arg), CoarseILU0LowerSplit>(
          in[0], arg, d.recv ? "lower_split_gathered" : "lower_split", l, rows * 4, nrhs);
      }
      {
        CoarseILU0SplitArg<store_t, nColor, Step::diag> arg(in, fp, d.n * bs * split, nullptr, nullptr, nullptr, d.dinv,
                                                            d.parity, d.y, d.w, stride);
        CoarseILU0Launch<decltype(arg), CoarseILU0DiagSplit>(in[0], arg, "diag_split", 0, d.n, nrhs);
      }
      for (int l = 0; l + 1 < static_cast<int>(up.size()); l++) {
        const int beg = up[l], rows = up[l + 1] - beg;
        CoarseILU0SplitArg<store_t, nColor, Step::upper> arg(outc, fp, rows * bs * split, d.u_rows + beg, d.u_ptr,
                                                             d.u_col, d.u_val, d.parity, d.w, d.y, stride);
        arg.dst = d.dst;
        CoarseILU0Launch<decltype(arg), CoarseILU0UpperSplit>(out[0], arg, "upper_split", l, rows * 4, nrhs);
      }
    }

    template <typename store_t, int nColor>
    void apply_batch_impl(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const Device &d,
                          int fp, int rhs0)
    {
      constexpr int bs = 2 * nColor;
      const int nrhs = static_cast<int>(in.size());
      const size_t stride = static_cast<size_t>(d.n) * bs;
      const std::vector<int> &lp = *d.l_level_ptr;
      const std::vector<int> &up = *d.u_level_ptr;
      vector_ref<const ColorSpinorField> outc(out.begin(), out.end());

      for (int l = 0; l + 1 < static_cast<int>(lp.size()); l++) {
        const int beg = lp[l], rows = lp[l + 1] - beg;
        CoarseILU0BatchArg<store_t, nColor, Step::lower> arg(in, fp, rows * bs, d.l_rows + beg, d.l_ptr, d.l_col,
                                                             d.l_val, d.parity, d.recv, d.y, stride);
        arg.src = d.src;
        arg.n_send = d.n_send;
        arg.nrhs_gathered = d.nrhs;
        arg.rhs0 = rhs0;
        CoarseILU0Launch<decltype(arg), CoarseILU0LowerBatch>(
          in[0], arg, d.recv ? "lower_batch_gathered" : "lower_batch", l, rows * 4, nrhs);
      }
      {
        CoarseILU0BatchArg<store_t, nColor, Step::diag> arg(in, fp, d.n * bs, nullptr, nullptr, nullptr, d.dinv,
                                                            d.parity, d.y, d.w, stride);
        CoarseILU0Launch<decltype(arg), CoarseILU0DiagBatch>(in[0], arg, "diag_batch", 0, d.n, nrhs);
      }
      for (int l = 0; l + 1 < static_cast<int>(up.size()); l++) {
        const int beg = up[l], rows = up[l + 1] - beg;
        CoarseILU0BatchArg<store_t, nColor, Step::upper> arg(outc, fp, rows * bs, d.u_rows + beg, d.u_ptr, d.u_col,
                                                             d.u_val, d.parity, d.w, d.y, stride);
        arg.dst = d.dst;
        CoarseILU0Launch<decltype(arg), CoarseILU0UpperBatch>(out[0], arg, "upper_batch", l, rows * 4, nrhs);
      }
    }

    /** The factors of d in the storage factor_t (float: single, short: half) and their block scales (half only) */
    template <typename factor_t> struct Factors_ {
      const complex<factor_t> *l, *u, *dinv;
      const float *ls, *us, *ds;
      Factors_(const Device &d)
      {
        if constexpr (std::is_same_v<factor_t, short>) {
          l = d.l_val_h, u = d.u_val_h, dinv = d.dinv_h, ls = d.l_scale, us = d.u_scale, ds = d.dinv_scale;
        } else {
          l = d.l_val, u = d.u_val, dinv = d.dinv, ls = us = ds = nullptr;
        }
      }
    };

    /** The tensor-core sweeps: one warp of 32 threads per (row, 8 components), threads = rows * bs * 4 */
    template <typename store_t, int nColor, typename factor_t>
    void apply_tc_impl(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const Device &d,
                       int fp, int rhs0)
    {
      const Factors_<factor_t> f(d);
      constexpr int bs = 2 * nColor;
      constexpr int threads_per_row = bs / 8 * 32;
      const int nrhs = static_cast<int>(in.size());
      const size_t stride = static_cast<size_t>(d.n) * bs;
      const std::vector<int> &lp = *d.l_level_ptr;
      const std::vector<int> &up = *d.u_level_ptr;
      vector_ref<const ColorSpinorField> outc(out.begin(), out.end());

      for (int l = 0; l + 1 < static_cast<int>(lp.size()); l++) {
        const int beg = lp[l], rows = lp[l + 1] - beg;
        CoarseILU0BatchArg<store_t, nColor, Step::lower, factor_t> arg(in, fp, rows * threads_per_row, d.l_rows + beg,
                                                                       d.l_ptr, d.l_col, f.l, d.parity, d.recv, d.y, stride);
        arg.scale = f.ls;
        arg.src = d.src;
        arg.n_send = d.n_send;
        arg.nrhs_gathered = d.nrhs;
        arg.rhs0 = rhs0;
        CoarseILU0Launch<decltype(arg), CoarseILU0LowerTC>(in[0], arg, d.recv ? "lower_tc_gathered" : "lower_tc", l,
                                                           rows * 4, nrhs);
      }
      {
        CoarseILU0BatchArg<store_t, nColor, Step::diag, factor_t> arg(in, fp, d.n * threads_per_row, nullptr, nullptr,
                                                                      nullptr, f.dinv, d.parity, d.y, d.w, stride);
        arg.scale = f.ds;
        CoarseILU0Launch<decltype(arg), CoarseILU0DiagTC>(in[0], arg, "diag_tc", 0, d.n, nrhs);
      }
      for (int l = 0; l + 1 < static_cast<int>(up.size()); l++) {
        const int beg = up[l], rows = up[l + 1] - beg;
        CoarseILU0BatchArg<store_t, nColor, Step::upper, factor_t> arg(outc, fp, rows * threads_per_row, d.u_rows + beg,
                                                                       d.u_ptr, d.u_col, f.u, d.parity, d.w, d.y, stride);
        arg.scale = f.us;
        arg.dst = d.dst;
        CoarseILU0Launch<decltype(arg), CoarseILU0UpperTC>(out[0], arg, "upper_tc", l, rows * 4, nrhs);
      }
    }

    template <typename store_t, int nColor>
    void pack_impl(complex<float> *send, cvector_ref<const ColorSpinorField> &in, const Device &d, int fp)
    {
      constexpr int bs = 2 * nColor;
      const size_t per = static_cast<size_t>(d.n_send) * bs;
      for (size_t j0 = 0; j0 < in.size(); j0 += max_batch) {
        const size_t j1 = std::min(in.size(), j0 + max_batch);
        vector_ref<const ColorSpinorField> i(in.begin() + j0, in.begin() + j1);
        CoarseILU0BatchArg<store_t, nColor, Step::pack> arg(i, fp, d.n_send * bs, d.pack_sites, nullptr, nullptr,
                                                            nullptr, d.pack_parity, nullptr, send + j0 * per, per);
        CoarseILU0Launch<decltype(arg), CoarseILU0PackBatch>(in[j0], arg, "pack_batch", 0, 0, static_cast<int>(j1 - j0));
      }
    }

    template <typename store_t>
    void apply_prec(ColorSpinorField &out, const ColorSpinorField &in, const Device &d, int fp, int rhs)
    {
      switch (in.Ncolor()) {
      case 24: apply_impl<store_t, 24>(out, in, d, fp, rhs); break;
      case 32: apply_impl<store_t, 32>(out, in, d, fp, rhs); break;
      default: errorQuda("coarse ILU(0): Ncolor %d not instantiated", in.Ncolor());
      }
    }

    template <typename store_t, int nColor>
    void apply_batch_nc(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const Device &d,
                        int fp, int rhs0, Kernel kernel)
    {
      if (d.half && kernel != Kernel::tc)
        errorQuda("coarse ILU(0): half-precision factors are read by the tensor-core kernel (tc) only");
      switch (kernel) {
      case Kernel::batch: apply_batch_impl<store_t, nColor>(out, in, d, fp, rhs0); break;
      case Kernel::split: apply_split_impl<store_t, nColor>(out, in, d, fp, rhs0); break;
      case Kernel::tc:
        if (d.half)
          apply_tc_impl<store_t, nColor, short>(out, in, d, fp, rhs0);
        else
          apply_tc_impl<store_t, nColor, float>(out, in, d, fp, rhs0);
        break;
      default: errorQuda("coarse ILU(0): kernel %d is not a batched kernel", static_cast<int>(kernel));
      }
    }

    template <typename store_t>
    void apply_batch_prec(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const Device &d,
                          int fp, int rhs0, Kernel kernel)
    {
      switch (in[0].Ncolor()) {
      case 24: apply_batch_nc<store_t, 24>(out, in, d, fp, rhs0, kernel); break;
      case 32: apply_batch_nc<store_t, 32>(out, in, d, fp, rhs0, kernel); break;
      default: errorQuda("coarse ILU(0): Ncolor %d not instantiated", in[0].Ncolor());
      }
    }

    template <typename store_t>
    void pack_prec(complex<float> *send, cvector_ref<const ColorSpinorField> &in, const Device &d, int fp)
    {
      switch (in[0].Ncolor()) {
      case 24: pack_impl<store_t, 24>(send, in, d, fp); break;
      case 32: pack_impl<store_t, 32>(send, in, d, fp); break;
      default: errorQuda("coarse ILU(0): Ncolor %d not instantiated", in[0].Ncolor());
      }
    }

    void checkSubset(const ColorSpinorField &f, int field_parity)
    {
      const QudaSiteSubset subset = field_parity < 0 ? QUDA_FULL_SITE_SUBSET : QUDA_PARITY_SITE_SUBSET;
      if (f.SiteSubset() != subset)
        errorQuda("coarse ILU(0): site subset %d for field parity %d", f.SiteSubset(), field_parity);
    }

    void applyDevice(ColorSpinorField &out, const ColorSpinorField &in, const Device &d, int field_parity, int rhs)
    {
      if (in.Precision() != out.Precision())
        errorQuda("coarse ILU(0): precisions differ (%d, %d)", in.Precision(), out.Precision());
      checkSubset(in, field_parity);
      checkSubset(out, field_parity);
      if (d.half) errorQuda("coarse ILU(0): half-precision factors are read by the tensor-core kernel (tc) only");
      switch (in.Precision()) {
      case QUDA_DOUBLE_PRECISION: apply_prec<double>(out, in, d, field_parity, rhs); break;
      case QUDA_SINGLE_PRECISION: apply_prec<float>(out, in, d, field_parity, rhs); break;
      default: errorQuda("coarse ILU(0): precision %d not supported (single or double)", in.Precision());
      }
    }

    void applyDeviceBatch(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, const Device &d,
                          int field_parity, int rhs0, Kernel kernel)
    {
      if (in.size() != out.size() || in.size() == 0 || in.size() > static_cast<size_t>(max_batch))
        errorQuda("coarse ILU(0): batch of %lu inputs, %lu outputs (1 to %d)", in.size(), out.size(), max_batch);
      for (auto k = 0u; k < in.size(); k++) {
        if (in[k].Precision() != in[0].Precision() || out[k].Precision() != in[0].Precision())
          errorQuda("coarse ILU(0): mixed precisions in a batch");
        checkSubset(in[k], field_parity);
        checkSubset(out[k], field_parity);
      }
      if (kernel == Kernel::tc) {
#ifndef QUDA_TARGET_CUDA
        errorQuda("coarse ILU(0): the tensor-core kernels need the CUDA target");
#endif
        if (device::warp_size() != 32) errorQuda("coarse ILU(0): the tensor-core kernels need warps of 32 threads");
      }
      switch (in[0].Precision()) {
      case QUDA_DOUBLE_PRECISION: apply_batch_prec<double>(out, in, d, field_parity, rhs0, kernel); break;
      case QUDA_SINGLE_PRECISION: apply_batch_prec<float>(out, in, d, field_parity, rhs0, kernel); break;
      default: errorQuda("coarse ILU(0): precision %d not supported (single or double)", in[0].Precision());
      }
    }

    void packDevice(complex<float> *send, cvector_ref<const ColorSpinorField> &in, const Device &d, int field_parity)
    {
      if (in.size() == 0) errorQuda("coarse ILU(0): nothing to pack");
      for (auto k = 0u; k < in.size(); k++) {
        if (in[k].Precision() != in[0].Precision()) errorQuda("coarse ILU(0): mixed precisions in a batch");
        checkSubset(in[k], field_parity);
      }
      if (!d.pack_sites) errorQuda("coarse ILU(0): no pack list (local factors)");
      switch (in[0].Precision()) {
      case QUDA_DOUBLE_PRECISION: pack_prec<double>(send, in, d, field_parity); break;
      case QUDA_SINGLE_PRECISION: pack_prec<float>(send, in, d, field_parity); break;
      default: errorQuda("coarse ILU(0): precision %d not supported (single or double)", in[0].Precision());
      }
    }

  } // namespace ilu0

} // namespace quda
