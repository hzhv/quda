#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <random>

#include <coarse_ilu0.h>
#include <dirac_quda.h>
#include <gauge_field.h>
#include <color_spinor_field.h>
#include <timer.h>
#include <field_cache.h>
#include <blas_quda.h>
#include <comm_quda.h>
#include <malloc_quda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <eigen_helper.h>
#include <mg_trace.h>

namespace quda
{

  namespace ilu0
  {

    using EMat = Eigen::Matrix<cdouble, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using EMap = Eigen::Map<EMat>;
    using ECMap = Eigen::Map<const EMat>;

    int BlockCSR::find(int i, int j) const
    {
      auto b = col.begin() + ptr[i], e = col.begin() + ptr[i + 1];
      auto it = std::lower_bound(b, e, j);
      return (it != e && *it == j) ? static_cast<int>(it - col.begin()) : -1;
    }

    void apply(const BlockCSR &A, const std::vector<cdouble> &x, std::vector<cdouble> &y)
    {
      const int bs = A.bs;
      y.assign(static_cast<size_t>(A.n) * bs, 0.0);
      for (int i = 0; i < A.n; i++) {
        cdouble *yi = y.data() + static_cast<size_t>(i) * bs;
        for (int q = A.ptr[i]; q < A.ptr[i + 1]; q++) {
          const cdouble *B = A.block(q);
          const cdouble *xj = x.data() + static_cast<size_t>(A.col[q]) * bs;
          for (int a = 0; a < bs; a++) {
            cdouble s = 0.0;
            for (int b = 0; b < bs; b++) s += B[a * bs + b] * xj[b];
            yi[a] += s;
          }
        }
      }
    }

    Factors factorize(const BlockCSR &A, const std::vector<std::array<int, 4>> *coords)
    {
      const int n = A.n, bs = A.bs;
      const size_t bb = static_cast<size_t>(bs) * bs;
      Factors F;
      F.LU = A;
      F.diag.assign(n, -1);
      F.dinv.assign(n * bb, 0.0);

      auto where = [&](int i) {
        std::string s = "site " + std::to_string(i);
        if (coords) {
          const auto &c = (*coords)[i];
          s += " (x,y,z,t) = (" + std::to_string(c[0]) + "," + std::to_string(c[1]) + "," + std::to_string(c[2]) + ","
            + std::to_string(c[3]) + ")";
        }
        return s;
      };

      for (int i = 0; i < n; i++) {
        F.diag[i] = A.find(i, i);
        if (F.diag[i] < 0) {
          F.error = "the row of " + where(i) + " has no diagonal block";
          return F;
        }
      }

      // IKJ ILU(0): for every row i and every k < i in its pattern, L_ik = A_ik U_kk^{-1}, then
      // A_ij -= L_ik U_kj for the j > k of row i that row k also has (fill outside the pattern is dropped)
      double min_pivot = std::numeric_limits<double>::max();
      EMat T(bs, bs);
      for (int i = 0; i < n; i++) {
        for (int q = F.LU.ptr[i]; q < F.diag[i]; q++) {
          const int k = F.LU.col[q];
          EMap Lik(F.LU.block(q), bs, bs);
          T.noalias() = Lik * ECMap(F.dinv.data() + k * bb, bs, bs);
          Lik = T;
          for (int q2 = q + 1; q2 < F.LU.ptr[i + 1]; q2++) {
            const int p = F.LU.find(k, F.LU.col[q2]);
            if (p >= 0) EMap(F.LU.block(q2), bs, bs).noalias() -= T * ECMap(F.LU.block(p), bs, bs);
          }
        }

        const ECMap D(F.LU.block(F.diag[i]), bs, bs);
        if (!D.allFinite()) {
          F.error = "the diagonal block of U at " + where(i) + " is not finite";
          return F;
        }
        const double dmax = D.cwiseAbs().maxCoeff();
        const Eigen::PartialPivLU<EMat> lu(D);
        const double pmin = lu.matrixLU().diagonal().cwiseAbs().minCoeff();
        const double ratio = dmax > 0.0 ? pmin / dmax : 0.0;
        min_pivot = std::min(min_pivot, ratio);
        if (!(ratio > 1e-13)) {
          char buf[96];
          snprintf(buf, sizeof(buf), " (smallest pivot / largest entry %.3e)", ratio);
          F.error = "the diagonal block of U at " + where(i) + " is singular" + buf;
          return F;
        }
        EMap Dinv(F.dinv.data() + i * bb, bs, bs);
        Dinv = lu.inverse();
        if (!Dinv.allFinite()) {
          F.error = "the inverse of the diagonal block of U at " + where(i) + " is not finite";
          return F;
        }
      }

      F.min_pivot = min_pivot;
      F.ok = true;
      return F;
    }

    namespace
    {

      /** Rows sorted by level: a row comes one level after the last row it needs (lower: k < i, upper: j > i) */
      void make_levels(int n, const std::vector<int> &ptr, const std::vector<int> &col, bool lower,
                       std::vector<int> &level_ptr, std::vector<int> &rows, int &width)
      {
        std::vector<int> lev(n, 0);
        int nlev = 0;
        for (int r = 0; r < n; r++) {
          const int i = lower ? r : n - 1 - r;
          int l = 0;
          for (int q = ptr[i]; q < ptr[i + 1]; q++) l = std::max(l, lev[col[q]] + 1);
          lev[i] = l;
          nlev = std::max(nlev, l + 1);
        }
        level_ptr.assign(nlev + 1, 0);
        for (int i = 0; i < n; i++) level_ptr[lev[i] + 1]++;
        for (int l = 0; l < nlev; l++) level_ptr[l + 1] += level_ptr[l];
        rows.resize(n);
        std::vector<int> pos(level_ptr.begin(), level_ptr.end() - 1);
        for (int i = 0; i < n; i++) rows[pos[lev[i]]++] = i;
        width = 0;
        for (int l = 0; l < nlev; l++) width = std::max(width, level_ptr[l + 1] - level_ptr[l]);
      }

      template <typename T> void upload(device_vector<T> &d, const std::vector<T> &h)
      {
        d.resize(h.size());
        if (h.size() > 0) d.from_host(h);
      }

      /**
         Append a row-major double block to a column-major half-precision array (16-bit fixed point, as QUDA's
         half-precision links) and its scale: the block's largest |Re| or |Im| maps to 32767, value = integer x scale
       */
      void push_block_half(std::vector<complex<short>> &v, std::vector<float> &scale, const cdouble *B, int bs)
      {
        double m = 0.0;
        for (int k = 0; k < bs * bs; k++) m = std::max({m, std::abs(B[k].real()), std::abs(B[k].imag())});
        const float sc = static_cast<float>(m / 32767.0);
        scale.push_back(sc);
        const double inv = sc > 0.0f ? 1.0 / sc : 0.0; // quantize with the stored (rounded) scale
        auto q = [inv](double x) {
          return static_cast<short>(std::max(-32767.0, std::min(32767.0, std::nearbyint(x * inv))));
        };
        for (int b = 0; b < bs; b++)
          for (int a = 0; a < bs; a++) {
            const cdouble z = B[a * bs + b];
            v.push_back(complex<short>(q(z.real()), q(z.imag())));
          }
      }

      /** Append a row-major double block to a column-major single-precision array */
      void push_block(std::vector<complex<float>> &v, const cdouble *B, int bs)
      {
        for (int b = 0; b < bs; b++)
          for (int a = 0; a < bs; a++) {
            const cdouble z = B[a * bs + b];
            v.push_back(complex<float>(static_cast<float>(z.real()), static_cast<float>(z.imag())));
          }
      }

      double norm2(const std::vector<cdouble> &v)
      {
        double s = 0.0;
        for (auto &z : v) s += std::norm(z);
        return s;
      }

      double diff2(const std::vector<cdouble> &a, const std::vector<cdouble> &b)
      {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); i++) s += std::norm(a[i] - b[i]);
        return s;
      }

      /** z = (L U)^{-1} b with the double-precision factors on the host */
      void host_solve(const Factors &F, const std::vector<cdouble> &b, std::vector<cdouble> &z)
      {
        const int n = F.LU.n, bs = F.LU.bs;
        const size_t bb = static_cast<size_t>(bs) * bs;
        std::vector<cdouble> y(b);
        for (int i = 0; i < n; i++) {
          Eigen::Map<Eigen::VectorXcd> yi(y.data() + static_cast<size_t>(i) * bs, bs);
          for (int q = F.LU.ptr[i]; q < F.diag[i]; q++)
            yi -= ECMap(F.LU.block(q), bs, bs)
              * Eigen::Map<const Eigen::VectorXcd>(y.data() + static_cast<size_t>(F.LU.col[q]) * bs, bs);
        }
        z.assign(y.size(), 0.0);
        for (int i = n - 1; i >= 0; i--) {
          Eigen::VectorXcd t = Eigen::Map<const Eigen::VectorXcd>(y.data() + static_cast<size_t>(i) * bs, bs);
          for (int q = F.diag[i] + 1; q < F.LU.ptr[i + 1]; q++)
            t -= ECMap(F.LU.block(q), bs, bs)
              * Eigen::Map<const Eigen::VectorXcd>(z.data() + static_cast<size_t>(F.LU.col[q]) * bs, bs);
          Eigen::Map<Eigen::VectorXcd>(z.data() + static_cast<size_t>(i) * bs, bs)
            = ECMap(F.dinv.data() + i * bb, bs, bs) * t;
        }
      }

      /** b = L U z with the double-precision factors on the host */
      void host_lu(const Factors &F, const std::vector<cdouble> &z, std::vector<cdouble> &b)
      {
        const int n = F.LU.n, bs = F.LU.bs;
        std::vector<cdouble> u(z.size(), 0.0);
        for (int i = 0; i < n; i++) {
          Eigen::Map<Eigen::VectorXcd> ui(u.data() + static_cast<size_t>(i) * bs, bs);
          for (int q = F.diag[i]; q < F.LU.ptr[i + 1]; q++)
            ui += ECMap(F.LU.block(q), bs, bs)
              * Eigen::Map<const Eigen::VectorXcd>(z.data() + static_cast<size_t>(F.LU.col[q]) * bs, bs);
        }
        b = u;
        for (int i = 0; i < n; i++) {
          Eigen::Map<Eigen::VectorXcd> bi(b.data() + static_cast<size_t>(i) * bs, bs);
          for (int q = F.LU.ptr[i]; q < F.diag[i]; q++)
            bi += ECMap(F.LU.block(q), bs, bs)
              * Eigen::Map<const Eigen::VectorXcd>(u.data() + static_cast<size_t>(F.LU.col[q]) * bs, bs);
        }
      }

      /** A parity-p vector (checkerboard order: site i at i / 2) as a full vector, zero on the other parity */
      std::vector<cdouble> embed(const std::vector<cdouble> &vp, const std::vector<int> &parity, int p, int bs)
      {
        std::vector<cdouble> v(parity.size() * bs, 0.0);
        for (size_t i = 0; i < parity.size(); i++)
          if (parity[i] == p) std::copy_n(vp.begin() + (i / 2) * bs, bs, v.begin() + i * bs);
        return v;
      }

      /** The parity-p part of a full vector, in checkerboard order */
      std::vector<cdouble> restrict_to(const std::vector<cdouble> &v, const std::vector<int> &parity, int p, int bs)
      {
        std::vector<cdouble> vp(parity.size() / 2 * bs);
        for (size_t i = 0; i < parity.size(); i++)
          if (parity[i] == p) std::copy_n(v.begin() + i * bs, bs, vp.begin() + (i / 2) * bs);
        return vp;
      }

      /** y = X_p v or X_p^{-1} v on the parity-p sites, X the diagonal blocks of A */
      void diag_apply(const BlockCSR &A, const std::vector<int> &parity, int p, const std::vector<cdouble> &v,
                      std::vector<cdouble> &y, bool inverse)
      {
        const int bs = A.bs;
        y.assign(v.size(), 0.0);
        for (int i = 0; i < A.n; i++) {
          if (parity[i] != p) continue;
          const ECMap D(A.block(A.find(i, i)), bs, bs);
          Eigen::Map<const Eigen::VectorXcd> vi(v.data() + static_cast<size_t>(i / 2) * bs, bs);
          Eigen::Map<Eigen::VectorXcd> yi(y.data() + static_cast<size_t>(i / 2) * bs, bs);
          if (inverse)
            yi = Eigen::MatrixXcd(D).partialPivLu().solve(Eigen::VectorXcd(vi));
          else
            yi = D * vi;
        }
      }

      /** out = K v on parity p: K = X_p^{-1} S (left), S (none) or S X_p^{-1} (right), S = A_pp - A_pq X_q^{-1} A_qp */
      void schur_apply(const BlockCSR &A, const std::vector<int> &parity, int p, Normalization nrm,
                       const std::vector<cdouble> &v, std::vector<cdouble> &out)
      {
        const int bs = A.bs, q = 1 - p;
        std::vector<cdouble> x = v, y, wq, t;
        if (nrm == Normalization::right) diag_apply(A, parity, p, v, x, true);
        apply(A, embed(x, parity, p, bs), y); // y_p = X_p x, y_q = A_qp x
        diag_apply(A, parity, q, restrict_to(y, parity, q, bs), wq, true);
        apply(A, embed(wq, parity, q, bs), t); // t_p = A_pq X_q^{-1} A_qp x
        std::vector<cdouble> sx = restrict_to(y, parity, p, bs);
        const std::vector<cdouble> tp = restrict_to(t, parity, p, bs);
        for (size_t k = 0; k < sx.size(); k++) sx[k] -= tp[k];
        if (nrm == Normalization::left)
          diag_apply(A, parity, p, sx, out, true);
        else
          out = sx;
      }

      /** out = P r on parity p with the double-precision factors on the host (see Normalization) */
      void host_pc(const Factors &F, const BlockCSR &A, const std::vector<int> &parity, int p, Normalization nrm,
                   const std::vector<cdouble> &r, std::vector<cdouble> &out)
      {
        const int bs = A.bs;
        std::vector<cdouble> t = r, z;
        if (nrm == Normalization::left) diag_apply(A, parity, p, r, t, false);
        host_solve(F, embed(t, parity, p, bs), z);
        const std::vector<cdouble> zp = restrict_to(z, parity, p, bs);
        if (nrm == Normalization::right)
          diag_apply(A, parity, p, zp, out, false);
        else
          out = zp;
      }

      /** Parity and normalization of the solve from the operator that GCR applies; -1 for a full solve */
      int solve_parity(const DiracMatrix &mat, const DiracCoarse &full, Normalization &nrm)
      {
        const Dirac *d = mat.Expose();
        auto dc = dynamic_cast<const DiracCoarse *>(d);
        if (!dc) errorQuda("coarse ILU(0): the operator is not a coarse operator");
        if (full.getDiracType() != QUDA_COARSE_DIRAC)
          errorQuda("coarse ILU(0): the full operator has type %d, not QUDA_COARSE_DIRAC", full.getDiracType());
        if (&dc->getY(QUDA_CUDA_FIELD_LOCATION) != &full.getY(QUDA_CUDA_FIELD_LOCATION))
          errorQuda("coarse ILU(0): the solver's operator and the full operator have different link fields");
        if (d->getDiracType() == QUDA_COARSE_DIRAC) return -1;
        if (d->getDiracType() != QUDA_COARSEPC_DIRAC)
          errorQuda("coarse ILU(0): unexpected operator type %d", d->getDiracType());
        switch (d->getMatPCType()) {
        case QUDA_MATPC_EVEN_EVEN: nrm = Normalization::left; return 0;
        case QUDA_MATPC_ODD_ODD: nrm = Normalization::left; return 1;
        case QUDA_MATPC_EVEN_EVEN_ASYMMETRIC: nrm = Normalization::none; return 0;
        case QUDA_MATPC_ODD_ODD_ASYMMETRIC: nrm = Normalization::none; return 1;
        default: errorQuda("coarse ILU(0): matpc type %d not supported", d->getMatPCType());
        }
        return -1;
      }

      const char *norm_str(Normalization nrm)
      {
        return nrm == Normalization::left ? "left, X_p^-1 S: preconditioner B_p X_p" :
          nrm == Normalization::right     ? "right, S X_p^-1: preconditioner X_p B_p" :
                                            "none, S: preconditioner B_p";
      }

    } // namespace

    void solveHost(const Factors &F, const std::vector<cdouble> &b, std::vector<cdouble> &z) { host_solve(F, b, z); }

  } // namespace ilu0

  CoarseILU0::CoarseILU0(const DiracMatrix &mat, const DiracCoarse &full, const ColorSpinorField &meta,
                         SolverParam &param, bool keep_host, ilu0::Scope scope) :
    Solver(mat, mat, mat, mat, param),
    full(full),
    nSpin(meta.Nspin()),
    nColor(meta.Ncolor()),
    bs(meta.Nspin() * meta.Ncolor()),
    scope(scope),
    timing(getenv("QUDA_COARSE_ILU0_TIMING") && strcmp(getenv("QUDA_COARSE_ILU0_TIMING"), "1") == 0),
    kernel(ilu0::default_kernel)
  {
    if (const char *k = getenv("QUDA_COARSE_ILU0_KERNEL")) {
      if (strcmp(k, "perrhs") == 0)
        kernel = ilu0::Kernel::perrhs;
      else if (strcmp(k, "batch") == 0)
        kernel = ilu0::Kernel::batch;
      else if (strcmp(k, "split") == 0)
        kernel = ilu0::Kernel::split;
      else if (strcmp(k, "tc") == 0)
        kernel = ilu0::Kernel::tc;
      else
        errorQuda("QUDA_COARSE_ILU0_KERNEL=%s: perrhs, batch, split or tc", k);
    }
    host_timer_t setup_timer;
    setup_timer.start();

    pc_parity = ilu0::solve_parity(mat, full, norm);
    if (meta.Location() != QUDA_CUDA_FIELD_LOCATION)
      errorQuda("coarse ILU(0) runs on the GPU only (coarsest level on the CPU)");
    if (meta.SiteSubset() != QUDA_FULL_SITE_SUBSET) errorQuda("coarse ILU(0): the meta field must be a full field");
    if (meta.Precision() != QUDA_SINGLE_PRECISION && meta.Precision() != QUDA_DOUBLE_PRECISION
        && meta.Precision() != QUDA_HALF_PRECISION)
      errorQuda("coarse ILU(0) supports double, single and half precision coarse fields, not precision %d",
                meta.Precision());
    if (!meta.isNative()) errorQuda("coarse ILU(0) needs native-order coarse fields");
    if (nSpin != 2) errorQuda("coarse ILU(0) needs Nspin = 2 coarse fields, not %d", nSpin);
    if (nColor != 24 && nColor != 32)
      errorQuda("coarse ILU(0) is instantiated for 24 and 32 null-space vectors, not %d", nColor);
    if (meta.Ndim() != 4) errorQuda("coarse ILU(0) needs a 4-d coarse lattice, not %d-d", meta.Ndim());

    // the full coarse operator: the Y and X that DiracCoarse::M and DiracCoarsePC::M apply, and kappa
    const GaugeField &Yd = full.getY(QUDA_CUDA_FIELD_LOCATION);
    const GaugeField &Xd = full.getX(QUDA_CUDA_FIELD_LOCATION);
    dims = Yd.X();
    nl = dims[0] * dims[1] * dims[2] * dims[3];

    // the storage of the factors follows the links (half factors for a half-precision multigrid), unless overridden
    factor_prec = Yd.Precision() < QUDA_SINGLE_PRECISION ? ilu0::FactorPrecision::half : ilu0::FactorPrecision::single;
    if (const char *fpe = getenv("QUDA_COARSE_ILU0_FACTOR_PRECISION")) {
      if (strcmp(fpe, "single") == 0)
        factor_prec = ilu0::FactorPrecision::single;
      else if (strcmp(fpe, "half") == 0)
        factor_prec = ilu0::FactorPrecision::half;
      else
        errorQuda("QUDA_COARSE_ILU0_FACTOR_PRECISION=%s: single or half", fpe);
    }
    if (factor_prec == ilu0::FactorPrecision::half && kernel != ilu0::Kernel::tc)
      errorQuda("coarse ILU(0): half-precision factors need the tensor-core kernel (QUDA_COARSE_ILU0_KERNEL=tc), or "
                "QUDA_COARSE_ILU0_FACTOR_PRECISION=single");
    if (static_cast<size_t>(nl) != meta.Volume())
      errorQuda("coarse ILU(0): %d sites in the links, %lu in the fields", nl, meta.Volume());
    for (int d = 0; d < 4; d++) mdims[d] = scope == ilu0::Scope::global ? dims[d] * comm_dim(d) : dims[d];

    host_timer_t assemble_timer;
    assemble_timer.start();
    A = ilu0::assemble(Yd, Xd, full.Kappa(), scope);
    assemble_timer.stop();
    if (A.bs != bs) errorQuda("coarse ILU(0): block size %d of the links, %d of the fields", A.bs, bs);
    n = A.n;
    if (n != mdims[0] * mdims[1] * mdims[2] * mdims[3]) errorQuda("coarse ILU(0): %d sites in the matrix", n);

    // the sites of this rank: parities and indices in the factors
    lparity.resize(nl);
    g_of_l.resize(nl);
    for (int l = 0; l < nl; l++) {
      int x[4];
      ilu0::lexCoords(l, dims, x);
      lparity[l] = (x[0] + x[1] + x[2] + x[3]) & 1;
      g_of_l[l] = scope == ilu0::Scope::global ? ilu0::globalIndex(l, dims) : l;
    }
    if (scope == ilu0::Scope::global) {
      g_all.resize(static_cast<size_t>(nl) * comm_size());
      comm_allgather(g_of_l.data(), g_all.data(), nl * sizeof(int));
    }

    std::vector<std::array<int, 4>> coords(n);
    parity_h.resize(n);
    for (int i = 0; i < n; i++) {
      int x[4];
      ilu0::lexCoords(i, mdims, x);
      coords[i] = {x[0], x[1], x[2], x[3]};
      parity_h[i] = (x[0] + x[1] + x[2] + x[3]) & 1;
    }

    host_timer_t factor_timer;
    factor_timer.start();
    F = ilu0::factorize(A, &coords);
    factor_timer.stop();
    t_factor = factor_timer.last();
    if (!F.ok) errorQuda("coarse ILU(0) factorization failed: %s", F.error.c_str());
    min_pivot = F.min_pivot;

    // device copies: L below the diagonal, Ut = D^{-1} U above, D^{-1}; single or half precision (one scale per
    // block), column-major blocks
    const size_t bb = static_cast<size_t>(bs) * bs;
    const bool half = factor_prec == ilu0::FactorPrecision::half;
    std::vector<int> lp(n + 1, 0), lc, up(n + 1, 0), uc;
    std::vector<complex<float>> lv, uv, dv;
    std::vector<complex<short>> lvh, uvh, dvh;
    std::vector<float> ls, us, ds;
    auto push = [&](std::vector<complex<float>> &v, std::vector<complex<short>> &vh, std::vector<float> &sc,
                    const ilu0::cdouble *B) {
      if (half)
        ilu0::push_block_half(vh, sc, B, bs);
      else
        ilu0::push_block(v, B, bs);
    };
    ilu0::EMat T(bs, bs);
    for (int i = 0; i < n; i++) {
      for (int q = F.LU.ptr[i]; q < F.diag[i]; q++) {
        lc.push_back(F.LU.col[q]);
        push(lv, lvh, ls, F.LU.block(q));
      }
      lp[i + 1] = static_cast<int>(lc.size());
      const ilu0::ECMap Dinv(F.dinv.data() + i * bb, bs, bs);
      for (int q = F.diag[i] + 1; q < F.LU.ptr[i + 1]; q++) {
        uc.push_back(F.LU.col[q]);
        T.noalias() = Dinv * ilu0::ECMap(F.LU.block(q), bs, bs);
        push(uv, uvh, us, T.data());
      }
      up[i + 1] = static_cast<int>(uc.size());
      push(dv, dvh, ds, F.dinv.data() + i * bb);
    }

    std::vector<int> lr, ur;
    ilu0::make_levels(n, lp, lc, true, l_level_ptr, lr, l_width);
    ilu0::make_levels(n, up, uc, false, u_level_ptr, ur, u_width);

    ilu0::upload(parity, parity_h);
    ilu0::upload(l_ptr, lp);
    ilu0::upload(l_col, lc);
    ilu0::upload(l_rows, lr);
    ilu0::upload(u_ptr, up);
    ilu0::upload(u_col, uc);
    ilu0::upload(u_rows, ur);
    ilu0::upload(l_val, lv);
    ilu0::upload(u_val, uv);
    ilu0::upload(dinv, dv);
    ilu0::upload(l_val_h, lvh);
    ilu0::upload(u_val_h, uvh);
    ilu0::upload(dinv_h, dvh);
    ilu0::upload(l_scale, ls);
    ilu0::upload(u_scale, us);
    ilu0::upload(dinv_scale, ds);
    y.resize(static_cast<size_t>(ilu0::max_batch) * n * bs); // the batched application holds max_batch right-hand sides
    w.resize(static_cast<size_t>(ilu0::max_batch) * n * bs);
    factor_bytes = (lv.size() + uv.size() + dv.size()) * sizeof(complex<float>)
      + (lvh.size() + uvh.size() + dvh.size()) * sizeof(complex<short>) + (ls.size() + us.size() + ds.size()) * sizeof(float)
      + (lp.size() + lc.size() + lr.size() + up.size() + uc.size() + ur.size() + parity_h.size()) * sizeof(int);

    if (scope == ilu0::Scope::global) {
      // the gather: every rank sends its sites of the field subset in increasing local order (the same local parity
      // pattern on every rank, since the local extents are even); src and dst place them in the order of the factors
      const int P = comm_size();
      std::vector<int> ps, pp, sh(n, -1), dh(n, -1);
      for (int l = 0; l < nl; l++)
        if (pc_parity < 0 || lparity[l] == pc_parity) {
          ps.push_back(l);
          pp.push_back(lparity[l]);
        }
      n_send = static_cast<int>(ps.size());
      for (int r = 0; r < P; r++) {
        int slot = 0;
        for (int l = 0; l < nl; l++)
          if (pc_parity < 0 || lparity[l] == pc_parity)
            sh[g_all[static_cast<size_t>(r) * nl + l]] = r * n_send + slot++;
      }
      for (int l = 0; l < nl; l++) dh[g_of_l[l]] = l;
      ilu0::upload(pack_sites, ps);
      ilu0::upload(pack_parity, pp);
      ilu0::upload(src, sh);
      ilu0::upload(dst, dh);
    }

    if (timing) {
      start_event = qudaChronoEventCreate();
      stop_event = qudaChronoEventCreate();
    }

    if (const char *dump = getenv("QUDA_COARSE_ILU0_DUMP")) {
      if (comm_size() > 1) errorQuda("QUDA_COARSE_ILU0_DUMP: one rank only");
      dumpReplay(meta, std::string(dump) + "_n" + std::to_string(n) + "_bs" + std::to_string(bs) + ".bin");
    }

    if (!keep_host) {
      A = ilu0::BlockCSR();
      F = ilu0::Factors();
    }

    setup_timer.stop();
    t_setup = setup_timer.last();

    logQuda(QUDA_SUMMARIZE,
            "coarse ILU(0): %d sites (%d x %d x %d x %d), blocks %d x %d, %d blocks (%d lower, %d upper), lexicographic"
            " order, no fill\n",
            n, mdims[0], mdims[1], mdims[2], mdims[3], bs, bs, static_cast<int>(lc.size() + uc.size()) + n,
            static_cast<int>(lc.size()), static_cast<int>(uc.size()));
    if (comm_size() > 1 && scope == ilu0::Scope::local) {
      logQuda(
        QUDA_SUMMARIZE,
        "coarse ILU(0): local scope: rank-local block-Jacobi ILU(0), every rank factors its block of %d sites (%d x"
        " %d x %d x %d) of the %d-rank operator; hops to other ranks are dropped in directions %s%s%s%s\n",
        nl, dims[0], dims[1], dims[2], dims[3], comm_size(), comm_dim(0) > 1 ? "x" : "", comm_dim(1) > 1 ? "y" : "",
        comm_dim(2) > 1 ? "z" : "", comm_dim(3) > 1 ? "t" : "");
    } else if (scope == ilu0::Scope::global) {
      logQuda(
        QUDA_SUMMARIZE,
        "coarse ILU(0): global scope: the operator of all %d ranks, gathered once and factored on every rank (assembly"
        " %.3f s); every application gathers the right-hand sides (%d sites per rank and right-hand side, one host"
        " allgather per call) and solves on every GPU, which keeps its own %d sites\n",
        comm_size(), assemble_timer.last(), n_send, nl);
    }
    if (pc_parity < 0) {
      logQuda(QUDA_SUMMARIZE, "coarse ILU(0): full solve (DiracCoarse): z = (L U)^-1 r\n");
    } else {
      logQuda(QUDA_SUMMARIZE,
              "coarse ILU(0): even-odd solve on the %s sites (DiracCoarsePC, matpc %d): normalization %s, B_p = the %s"
              " block of (L U)^-1 of the full operator\n",
              pc_parity == 0 ? "even" : "odd", mat.Expose()->getMatPCType(), ilu0::norm_str(norm),
              pc_parity == 0 ? "even-even" : "odd-odd");
    }
    logQuda(QUDA_SUMMARIZE,
            "coarse ILU(0): precisions: input fields %s, links %s, factorization double (host), factors complex"
            " %s (GPU), solves with %s sums; %.1f MB of factors; device timing %s; %s\n",
            meta.Precision() == QUDA_DOUBLE_PRECISION ? "double" : meta.Precision() == QUDA_SINGLE_PRECISION ? "single" : "half",
            Yd.Precision() == QUDA_DOUBLE_PRECISION ? "double" : Yd.Precision() == QUDA_SINGLE_PRECISION ? "single" : "half",
            factor_prec == ilu0::FactorPrecision::half ? "half (16-bit fixed point, one scale per block)" : "single",
            kernel == ilu0::Kernel::tc ? "double" : "single", factor_bytes / 1048576.0,
            timing ? "on (QUDA_COARSE_ILU0_TIMING=1)" : "off",
            kernel == ilu0::Kernel::split ? "split batched sweeps (8 threads per component, up to 8 right-hand sides)" :
              kernel == ilu0::Kernel::tc  ? "tensor-core batched sweeps (FP64 mma, up to 8 right-hand sides)" :
              kernel == ilu0::Kernel::batch ? "batched sweeps (up to 8 right-hand sides per launch)" :
                                              "one sweep per right-hand side");
    logQuda(
      QUDA_SUMMARIZE,
      "coarse ILU(0): %d + %d levels (widest %d / %d rows), smallest pivot ratio %.3e, factorization %.3f s, setup"
      " %.3f s\n",
      static_cast<int>(l_level_ptr.size()) - 1, static_cast<int>(u_level_ptr.size()) - 1, l_width, u_width, min_pivot,
      t_factor, t_setup);
  }

  CoarseILU0::~CoarseILU0()
  {
    if (timing) {
      collect();
      qudaEventDestroy(start_event);
      qudaEventDestroy(stop_event);
    }
    if (send_h) pool_pinned_free(send_h);
    if (recv_h) pool_pinned_free(recv_h);
  }

  ilu0::Device CoarseILU0::device() const
  {
    ilu0::Device d;
    d.n = n;
    d.parity = parity.data();
    d.l_ptr = l_ptr.data();
    d.l_col = l_col.data();
    d.l_rows = l_rows.data();
    d.u_ptr = u_ptr.data();
    d.u_col = u_col.data();
    d.u_rows = u_rows.data();
    d.l_val = l_val.data();
    d.u_val = u_val.data();
    d.dinv = dinv.data();
    d.half = factor_prec == ilu0::FactorPrecision::half;
    d.l_val_h = l_val_h.data();
    d.u_val_h = u_val_h.data();
    d.dinv_h = dinv_h.data();
    d.l_scale = l_scale.data();
    d.u_scale = u_scale.data();
    d.dinv_scale = dinv_scale.data();
    d.y = y.data();
    d.w = w.data();
    d.l_level_ptr = &l_level_ptr;
    d.u_level_ptr = &u_level_ptr;
    if (scope == ilu0::Scope::global) {
      d.src = src.data();
      d.dst = dst.data();
      d.n_send = n_send;
      d.pack_sites = pack_sites.data();
      d.pack_parity = pack_parity.data();
    }
    return d;
  }

  void CoarseILU0::collect() const
  {
    if (!timing || !pending) return;
    qudaEventSynchronize(stop_event);
    t_apply += qudaEventElapsedTime(start_event, stop_event);
    pending = false;
  }

  void CoarseILU0::solve(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int p) const
  {
    ilu0::Device d = device();
    // the sweeps: one launch per level for every batch of up to max_batch right-hand sides, or one per right-hand side
    auto sweeps = [&]() {
      if (kernel != ilu0::Kernel::perrhs) {
        for (size_t j0 = 0; j0 < in.size(); j0 += ilu0::max_batch) {
          const size_t j1 = std::min(in.size(), j0 + ilu0::max_batch);
          vector_ref<ColorSpinorField> o(out.begin() + j0, out.begin() + j1);
          vector_ref<const ColorSpinorField> i(in.begin() + j0, in.begin() + j1);
          ilu0::applyDeviceBatch(o, i, d, p, static_cast<int>(j0), kernel);
        }
      } else {
        for (auto j = 0u; j < in.size(); j++) ilu0::applyDevice(out[j], in[j], d, p, static_cast<int>(j));
      }
    };
    if (scope == ilu0::Scope::local) {
      mg_trace::Range t("ilu:sweeps");
      sweeps();
      return;
    }

    // global scope: gather the right-hand sides of all ranks, then solve the whole system on this GPU
    if (p != pc_parity) errorQuda("coarse ILU(0): global factors gather parity %d, not %d", pc_parity, p);
    const int P = comm_size();
    const int nrhs = static_cast<int>(in.size());
    const size_t per = static_cast<size_t>(n_send) * bs;
    const size_t bytes = nrhs * per * sizeof(complex<float>);
    if (send_d.size() < nrhs * per) send_d.resize(nrhs * per);
    if (recv_d.size() < P * nrhs * per) recv_d.resize(P * nrhs * per);
    // GPU-aware gather: the allgather moves the device buffers directly (cray-mpich: GTL and MPICH_GPU_SUPPORT_ENABLED=1).
    // QUDA_COARSE_ILU0_GDR=1|0 sets it for the ILU alone, so that QUDA's halo exchange keeps its default (peer-to-peer
    // within a node); unset, it follows QUDA_ENABLE_GDR
    static const bool gdr = [] {
      const char *e = getenv("QUDA_COARSE_ILU0_GDR");
      return e ? strcmp(e, "1") == 0 : comm_gdr_enabled();
    }();
    if (!gdr && send_h_bytes < bytes) {
      if (send_h) pool_pinned_free(send_h);
      send_h = pool_pinned_malloc(bytes);
      send_h_bytes = bytes;
    }
    if (!gdr && recv_h_bytes < P * bytes) {
      if (recv_h) pool_pinned_free(recv_h);
      recv_h = pool_pinned_malloc(P * bytes);
      recv_h_bytes = P * bytes;
    }

    auto range_gather = std::make_unique<mg_trace::Range>("ilu:gather"); // pack, D2H, allgather, H2D
    host_timer_t timer;
    if (timing) timer.start();
    ilu0::packDevice(send_d.data(), in, d, p);
    if (gdr)
      qudaDeviceSynchronize(); // MPI reads the send buffer: the pack must be done
    else
      qudaMemcpy(send_h, send_d.data(), bytes, qudaMemcpyDeviceToHost);
    if (timing) {
      timer.stop();
      t_pack += timer.last();
      timer.start();
    }
    if (gdr)
      comm_allgather(send_d.data(), recv_d.data(), bytes);
    else
      comm_allgather(send_h, recv_h, bytes);
    if (timing) {
      timer.stop();
      t_comm += timer.last();
      timer.start();
    }
    if (!gdr) qudaMemcpy(recv_d.data(), recv_h, P * bytes, qudaMemcpyHostToDevice);
    if (timing) {
      timer.stop();
      t_h2d += timer.last();
    }
    range_gather.reset();
    d.recv = recv_d.data();
    d.nrhs = nrhs;
    mg_trace::Range t("ilu:sweeps");
    sweeps();
  }

  void CoarseILU0::applyPC(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in, int p,
                           ilu0::Normalization nrm) const
  {
    if (p < 0) {
      solve(out, in, p);
      return;
    }
    const QudaParity parity = p == 0 ? QUDA_EVEN_PARITY : QUDA_ODD_PARITY;
    if (nrm == ilu0::Normalization::left) { // B_p X_p in
      auto tmp = getFieldTmp(out);
      {
        mg_trace::Range t("ilu:clover");
        full.Clover(tmp, in, parity);
      }
      solve(out, tmp, p);
    } else if (nrm == ilu0::Normalization::right) { // X_p B_p in
      auto tmp = getFieldTmp(out);
      solve(tmp, in, p);
      mg_trace::Range t("ilu:clover");
      full.Clover(out, tmp, parity);
    } else { // B_p in
      solve(out, in, p);
    }
  }

  void CoarseILU0::operator()(cvector_ref<ColorSpinorField> &out, cvector_ref<const ColorSpinorField> &in)
  {
    if (out.size() != in.size()) errorQuda("coarse ILU(0): %lu outputs for %lu inputs", out.size(), in.size());
    const QudaSiteSubset subset = pc_parity < 0 ? QUDA_FULL_SITE_SUBSET : QUDA_PARITY_SITE_SUBSET;
    const size_t volume = pc_parity < 0 ? nl : nl / 2;
    for (auto i = 0u; i < in.size(); i++) {
      for (const ColorSpinorField *f : {static_cast<const ColorSpinorField *>(&out[i]), &in[i]}) {
        if (f->Location() != QUDA_CUDA_FIELD_LOCATION || f->SiteSubset() != subset || !f->isNative()
            || f->Volume() != volume || f->Nspin() != nSpin || f->Ncolor() != nColor
            || (f->Precision() != QUDA_SINGLE_PRECISION && f->Precision() != QUDA_DOUBLE_PRECISION
                && f->Precision() != QUDA_HALF_PRECISION))
          errorQuda("coarse ILU(0): unsupported field (location %d, subset %d, volume %lu, Nspin %d, Ncolor %d,"
                    " precision %d); expected subset %d, volume %lu, Nspin %d, Ncolor %d",
                    f->Location(), f->SiteSubset(), f->Volume(), f->Nspin(), f->Ncolor(), f->Precision(), subset,
                    volume, nSpin, nColor);
      }
      if (out[i].Precision() != in[i].Precision()) errorQuda("coarse ILU(0): output and input precisions differ");
    }

    if (timing) {
      collect();
      qudaEventRecord(start_event, device::get_default_stream());
    }
    {
      mg_trace::Scope t(trace_role.c_str(), nullptr); // the application time per role, with QUDA_MG_TIMING=1
      if (in[0].Precision() >= QUDA_SINGLE_PRECISION) {
        applyPC(out, in, pc_parity, norm);
      } else {
        // half-precision coarse fields (a half-precision multigrid): apply in single precision, converting the
        // input and the output; the kernels read and write plain single or double complex values
        mg_trace::Range r("ilu:convert");
        ColorSpinorParam p(in[0]);
        p.create = QUDA_NULL_FIELD_CREATE;
        p.setPrecision(QUDA_SINGLE_PRECISION, QUDA_SINGLE_PRECISION, true);
        std::vector<ColorSpinorField> in_s, out_s;
        in_s.reserve(in.size());
        out_s.reserve(out.size());
        for (auto i = 0u; i < in.size(); i++) {
          in_s.emplace_back(p);
          in_s.back().copy(in[i]);
          out_s.emplace_back(p);
        }
        applyPC(out_s, in_s, pc_parity, norm);
        for (auto i = 0u; i < out.size(); i++) out[i].copy(out_s[i]);
      }
    }
    if (timing) {
      qudaEventRecord(stop_event, device::get_default_stream());
      pending = true;
    }
    n_apply += in.size();
    n_call++;
    rhs_per_call[static_cast<int>(in.size())]++;
  }

  std::vector<ilu0::cdouble> CoarseILU0::gatherVector(const std::vector<ilu0::cdouble> &v, int p) const
  {
    if (scope != ilu0::Scope::global) return v;
    const int P = comm_size();
    const int per = p < 0 ? nl : nl / 2;
    if (v.size() != static_cast<size_t>(per) * bs) errorQuda("coarse ILU(0): gatherVector of %lu values", v.size());
    std::vector<ilu0::cdouble> all(v.size() * P);
    comm_allgather(v.data(), all.data(), v.size() * sizeof(ilu0::cdouble));
    std::vector<ilu0::cdouble> g(static_cast<size_t>(p < 0 ? n : n / 2) * bs, 0.0);
    for (int r = 0; r < P; r++)
      for (int l = 0; l < nl; l++) {
        if (p >= 0 && lparity[l] != p) continue;
        const int k = p < 0 ? l : l / 2;
        const int gi = g_all[static_cast<size_t>(r) * nl + l];
        const int kg = p < 0 ? gi : gi / 2;
        std::copy_n(all.begin() + (static_cast<size_t>(r) * per + k) * bs, bs, g.begin() + static_cast<size_t>(kg) * bs);
      }
    return g;
  }

  std::vector<ilu0::cdouble> CoarseILU0::localPart(const std::vector<ilu0::cdouble> &v, int p) const
  {
    if (scope != ilu0::Scope::global) return v;
    std::vector<ilu0::cdouble> o(static_cast<size_t>(p < 0 ? nl : nl / 2) * bs, 0.0);
    for (int l = 0; l < nl; l++) {
      if (p >= 0 && lparity[l] != p) continue;
      const int k = p < 0 ? l : l / 2;
      const int kg = p < 0 ? g_of_l[l] : g_of_l[l] / 2;
      std::copy_n(v.begin() + static_cast<size_t>(kg) * bs, bs, o.begin() + static_cast<size_t>(k) * bs);
    }
    return o;
  }

  namespace
  {
    ColorSpinorField hostField(const ColorSpinorField &meta, QudaSiteSubset subset)
    {
      ColorSpinorParam p(meta);
      p.location = QUDA_CPU_FIELD_LOCATION;
      p.fieldOrder = QUDA_SPACE_SPIN_COLOR_FIELD_ORDER;
      p.setPrecision(QUDA_DOUBLE_PRECISION);
      p.create = QUDA_ZERO_FIELD_CREATE;
      if (subset == QUDA_PARITY_SITE_SUBSET && meta.SiteSubset() == QUDA_FULL_SITE_SUBSET) {
        p.siteSubset = QUDA_PARITY_SITE_SUBSET;
        p.x[0] /= 2;
      }
      return ColorSpinorField(p);
    }

    ColorSpinorField deviceField(const ColorSpinorField &meta, QudaSiteSubset subset)
    {
      ColorSpinorParam p(meta);
      p.create = QUDA_ZERO_FIELD_CREATE;
      // the application kernels take single or double fields (half fields are converted in operator())
      if (p.Precision() < QUDA_SINGLE_PRECISION) p.setPrecision(QUDA_SINGLE_PRECISION, QUDA_SINGLE_PRECISION, true);
      if (subset == QUDA_PARITY_SITE_SUBSET && meta.SiteSubset() == QUDA_FULL_SITE_SUBSET) {
        p.siteSubset = QUDA_PARITY_SITE_SUBSET;
        p.x[0] /= 2;
      }
      return ColorSpinorField(p);
    }

    std::vector<ilu0::cdouble> randomVector(size_t len, std::mt19937_64 &gen)
    {
      std::normal_distribution<double> gauss(0.0, 1.0);
      std::vector<ilu0::cdouble> v(len);
      for (auto &z : v) z = ilu0::cdouble(gauss(gen), gauss(gen));
      return v;
    }

    /** sqrt(sum of a over the ranks / sum of b over the ranks) */
    double globalRatio(double a, double b)
    {
      comm_allreduce_sum(a);
      comm_allreduce_sum(b);
      return std::sqrt(a / b);
    }
  } // namespace

  double CoarseILU0::verifyOperator(const ColorSpinorField &meta, int n_random, unsigned long seed) const
  {
    if (A.n == 0) errorQuda("coarse ILU(0): verifyOperator needs the host copies (keep_host)");

    ColorSpinorField hx = hostField(meta, QUDA_FULL_SITE_SUBSET), hy = hostField(meta, QUDA_FULL_SITE_SUBSET);
    ColorSpinorField dx = deviceField(meta, QUDA_FULL_SITE_SUBSET), dy = deviceField(meta, QUDA_FULL_SITE_SUBSET);
    DiracM fullM(full);
    const size_t len = static_cast<size_t>(nl) * bs;
    const bool by_rank = scope == ilu0::Scope::local && comm_size() > 1;

    // test vectors of this rank: seeded random ones, then unit vectors on the corner sites of the matrix lattice (the
    // local lattice in the local scope, the global one in the global scope: on the rank that holds the corner)
    auto tests = [&](unsigned long sd) {
      std::vector<std::vector<ilu0::cdouble>> t;
      std::mt19937_64 gen(sd);
      for (int k = 0; k < n_random; k++) t.push_back(randomVector(len, gen));
      for (int corner = 0; corner < 16; corner++) {
        int x[4];
        for (int d = 0; d < 4; d++) x[d] = ((corner >> d) & 1) ? mdims[d] - 1 : 0;
        const int gi = ilu0::lexIndex(x, mdims);
        for (int a : {0, bs - 1}) {
          std::vector<ilu0::cdouble> v(len, 0.0);
          for (int l = 0; l < nl; l++)
            if (g_of_l[l] == gi) v[static_cast<size_t>(l) * bs + a] = 1.0;
          t.push_back(v);
        }
      }
      return t;
    };

    double max_err = 0.0;
    size_t n_tests = 0;
    std::vector<ilu0::cdouble> y_host, y_dev;
    if (by_rank) {
      // rank after rank: the vectors live on rank r, so rows of rank r of the global operator (halo exchange
      // included) are its diagonal block A_rr applied to them
      for (int r = 0; r < comm_size(); r++) {
        const auto t = tests(seed + 7919ul * r);
        n_tests = t.size();
        for (auto &v : t) {
          const std::vector<ilu0::cdouble> vr = comm_rank() == r ? v : std::vector<ilu0::cdouble>(len, 0.0);
          ilu0::hostPut(hx, vr, lparity);
          dx.copy(hx);
          fullM(dy, dx);
          hy.copy(dy);
          ilu0::hostGet(hy, y_dev, lparity);
          if (comm_rank() == r) {
            ilu0::apply(A, vr, y_host);
            max_err = std::max(max_err, std::sqrt(ilu0::diff2(y_host, y_dev) / ilu0::norm2(y_dev)));
          }
        }
      }
      comm_allreduce_max(max_err);
    } else {
      const auto t = tests(seed + 7919ul * comm_rank());
      n_tests = t.size();
      for (auto &v : t) {
        ilu0::hostPut(hx, v, lparity);
        dx.copy(hx);
        fullM(dy, dx);
        hy.copy(dy);
        ilu0::hostGet(hy, y_dev, lparity);
        ilu0::apply(A, gatherVector(v, -1), y_host);
        y_host = localPart(y_host, -1);
        max_err = std::max(max_err, globalRatio(ilu0::diff2(y_host, y_dev), ilu0::norm2(y_dev)));
      }
    }
    logQuda(
      QUDA_SUMMARIZE,
      "coarse ILU(0): assembled operator vs DiracCoarse::M, %lu vectors (%d random, %d corner unit vectors)%s: max"
      " relative error %.3e\n",
      n_tests, n_random, static_cast<int>(n_tests) - n_random,
      by_rank ? " on each rank in turn (rows of that rank vs its block A_rr)" : "", max_err);
    return max_err;
  }

  double CoarseILU0::verifySchur(const ColorSpinorField &meta, int n_random, unsigned long seed) const
  {
    if (A.n == 0) errorQuda("coarse ILU(0): verifySchur needs the host copies (keep_host)");
    if (pc_parity < 0) errorQuda("coarse ILU(0): verifySchur is for even-odd solves");
    if (!hostGlobal()) {
      logQuda(QUDA_SUMMARIZE,
              "coarse ILU(0): DiracCoarsePC::M vs the host Schur complement: skipped (local scope on %d ranks: the host"
              " matrix is this rank's block; the global scope checks it)\n",
              comm_size());
      return 0.0;
    }

    ColorSpinorField hx = hostField(meta, QUDA_PARITY_SITE_SUBSET), hy = hostField(meta, QUDA_PARITY_SITE_SUBSET);
    ColorSpinorField dx = deviceField(meta, QUDA_PARITY_SITE_SUBSET), dy = deviceField(meta, QUDA_PARITY_SITE_SUBSET);
    std::mt19937_64 gen(seed + 7919ul * comm_rank());
    double max_err = 0.0;
    std::vector<ilu0::cdouble> y_host, y_dev;
    for (int k = 0; k < n_random; k++) {
      const auto v = randomVector(static_cast<size_t>(nl / 2) * bs, gen);
      ilu0::hostPut(hx, v, lparity, pc_parity);
      dx.copy(hx);
      mat(dy, dx);
      hy.copy(dy);
      ilu0::hostGet(hy, y_dev, lparity, pc_parity);
      ilu0::schur_apply(A, parity_h, pc_parity, norm, gatherVector(v, pc_parity), y_host);
      y_host = localPart(y_host, pc_parity);
      max_err = std::max(max_err, globalRatio(ilu0::diff2(y_host, y_dev), ilu0::norm2(y_host)));
    }
    logQuda(QUDA_SUMMARIZE,
            "coarse ILU(0): DiracCoarsePC::M vs the Schur complement of the assembled operator (%s), %d random vectors:"
            " max relative error %.3e\n",
            ilu0::norm_str(norm), n_random, max_err);
    return max_err;
  }

  std::array<double, 3> CoarseILU0::verifyOrder(const ColorSpinorField &meta, int n_random, unsigned long seed) const
  {
    if (pc_parity < 0) errorQuda("coarse ILU(0): verifyOrder is for even-odd solves");
    ColorSpinorField hr = hostField(meta, QUDA_PARITY_SITE_SUBSET);
    ColorSpinorField dr = deviceField(meta, QUDA_PARITY_SITE_SUBSET), dz = deviceField(meta, QUDA_PARITY_SITE_SUBSET),
                     dy = deviceField(meta, QUDA_PARITY_SITE_SUBSET);
    std::mt19937_64 gen(seed + 7919ul * comm_rank());
    std::array<double, 3> worst = {0.0, 0.0, 0.0};
    const ilu0::Normalization all[3] = {ilu0::Normalization::left, ilu0::Normalization::none, ilu0::Normalization::right};
    for (int k = 0; k < n_random; k++) {
      ilu0::hostPut(hr, randomVector(static_cast<size_t>(nl / 2) * bs, gen), lparity, pc_parity);
      dr.copy(hr);
      const double r2 = blas::norm2(dr);
      for (int m = 0; m < 3; m++) {
        applyPC(dz, dr, pc_parity, all[m]);
        mat(dy, dz);
        worst[m] = std::max(worst[m], std::sqrt(blas::xmyNorm(dr, dy) / r2));
      }
    }
    logQuda(
      QUDA_SUMMARIZE,
      "coarse ILU(0): |r - K P r| / |r| on %d random vectors for P = B_p X_p: %.3e, B_p: %.3e, X_p B_p: %.3e (this"
      " solve: %s)\n",
      n_random, worst[0], worst[1], worst[2], ilu0::norm_str(norm));
    return worst;
  }

  std::array<double, 2> CoarseILU0::verifyApply(const ColorSpinorField &meta, int n_random, unsigned long seed) const
  {
    if (A.n == 0) errorQuda("coarse ILU(0): verifyApply needs the host copies (keep_host)");
    const int fp = pc_parity;
    const QudaSiteSubset subset = fp < 0 ? QUDA_FULL_SITE_SUBSET : QUDA_PARITY_SITE_SUBSET;
    const size_t len = static_cast<size_t>(fp < 0 ? nl : nl / 2) * bs;
    ColorSpinorField hb = hostField(meta, subset), hz = hostField(meta, subset);
    ColorSpinorField db = deviceField(meta, subset), dz = deviceField(meta, subset);

    std::mt19937_64 gen(seed + 7919ul * comm_rank());
    std::array<double, 2> worst = {0.0, 0.0};
    std::vector<ilu0::cdouble> z_dev, z_host, lu_z;
    for (int k = 0; k < n_random; k++) {
      const auto b = randomVector(len, gen);
      ilu0::hostPut(hb, b, lparity, fp);
      db.copy(hb);
      applyPC(dz, db, fp, norm);
      hz.copy(dz);
      ilu0::hostGet(hz, z_dev, lparity, fp);
      // the host reference with the factors this rank holds: its block (local scope) or the whole operator (global)
      const auto bg = gatherVector(b, fp);
      if (fp < 0) {
        ilu0::host_solve(F, bg, z_host);
        ilu0::host_lu(F, gatherVector(z_dev, fp), lu_z);
        double e = std::sqrt(ilu0::diff2(bg, lu_z) / ilu0::norm2(bg));
        comm_allreduce_max(e);
        worst[1] = std::max(worst[1], e);
      } else {
        ilu0::host_pc(F, A, parity_h, fp, norm, bg, z_host);
      }
      z_host = localPart(z_host, fp);
      worst[0] = std::max(worst[0], globalRatio(ilu0::diff2(z_dev, z_host), ilu0::norm2(z_host)));
    }
    char lu_res[64] = "";
    if (fp < 0) snprintf(lu_res, sizeof(lu_res), ", max |b - L U z| / |b| = %.3e", worst[1]);
    logQuda(
      QUDA_SUMMARIZE,
      "coarse ILU(0): GPU application vs the same factors in double on the host, %d random vectors (%s%s): max |z -"
      " z_host| / |z_host| = %.3e%s\n",
      n_random, fp < 0 ? "full" : ilu0::norm_str(norm),
      scope == ilu0::Scope::global ? ", global scope: gathered input" : "", worst[0], lu_res);
    return worst;
  }

  std::array<double, 2> CoarseILU0::verifySolve(Solver &solver, SolverParam &param, const ColorSpinorField &meta,
                                                double tol, int maxiter, unsigned long seed)
  {
    if (A.n == 0) errorQuda("coarse ILU(0): verifySolve needs the host copies (keep_host)");
    ColorSpinorField hb = hostField(meta, QUDA_FULL_SITE_SUBSET), hx = hostField(meta, QUDA_FULL_SITE_SUBSET);
    ColorSpinorField db = deviceField(meta, QUDA_FULL_SITE_SUBSET), dx = deviceField(meta, QUDA_FULL_SITE_SUBSET),
                     dr = deviceField(meta, QUDA_FULL_SITE_SUBSET);
    std::mt19937_64 gen(seed + 7919ul * comm_rank());
    const auto b = randomVector(static_cast<size_t>(nl) * bs, gen);
    ilu0::hostPut(hb, b, lparity);
    db.copy(hb);

    const double tol0 = param.tol;
    const int maxiter0 = param.maxiter, iter0 = param.iter;
    const long n_apply0 = n_apply, n_call0 = n_call;
    const auto rhs_per_call0 = rhs_per_call;
    param.tol = tol;
    param.maxiter = maxiter;
    param.iter = 0;
    solver(dx, db);
    const int iter = param.iter;
    param.tol = tol0;
    param.maxiter = maxiter0;
    param.iter = iter0;
    n_apply = n_apply0;
    n_call = n_call0;
    rhs_per_call = rhs_per_call0;

    // the true residual: on the device with DiracCoarse::M (field precision), and in double on the host when the host
    // matrix is the whole operator
    DiracM fullM(full);
    fullM(dr, dx);
    const double res_dev = std::sqrt(blas::xmyNorm(db, dr) / blas::norm2(db));
    double res_host = -1.0;
    if (hostGlobal()) {
      hx.copy(dx);
      std::vector<ilu0::cdouble> x, ax;
      ilu0::hostGet(hx, x, lparity);
      const auto bg = gatherVector(b, -1);
      ilu0::apply(A, gatherVector(x, -1), ax);
      res_host = std::sqrt(ilu0::diff2(bg, ax) / ilu0::norm2(bg));
    }
    logQuda(QUDA_SUMMARIZE,
            "coarse ILU(0): a full coarse system solved to %.1e through the coarsest solver (%s): %d iterations, true"
            " residual |b - A x| / |b| = %.3e (double, host) / %.3e (DiracCoarse::M, field precision), after"
            " reconstruction\n",
            tol, pc_parity < 0 ? "GCR + ILU on DiracCoarse" : "prepare, GCR + ILU on DiracCoarsePC, reconstruct", iter,
            res_host, res_dev);
    return {res_host >= 0.0 ? res_host : res_dev, static_cast<double>(iter)};
  }

  void CoarseILU0::dumpReplay(const ColorSpinorField &meta, const std::string &path, int nvec) const
  {
    if (A.n == 0) errorQuda("coarse ILU(0): dumpReplay needs the host copies");
    if (comm_size() > 1) errorQuda("coarse ILU(0): dumpReplay is for one rank");
    ColorSpinorField hb = hostField(meta, QUDA_FULL_SITE_SUBSET), hz = hostField(meta, QUDA_FULL_SITE_SUBSET);
    ColorSpinorField db = deviceField(meta, QUDA_FULL_SITE_SUBSET), dz = deviceField(meta, QUDA_FULL_SITE_SUBSET);
    const size_t len = static_cast<size_t>(n) * bs;
    std::vector<ilu0::cdouble> b(nvec * len), zh(nvec * len), zg(nvec * len), v, z;
    std::mt19937_64 gen(97531);
    const ilu0::Device d = device();
    for (int j = 0; j < nvec; j++) {
      v = randomVector(len, gen);
      std::copy(v.begin(), v.end(), b.begin() + j * len);
      ilu0::host_solve(F, v, z);
      std::copy(z.begin(), z.end(), zh.begin() + j * len);
      ilu0::hostPut(hb, v, lparity);
      db.copy(hb);
      ilu0::applyDevice(dz, db, d, -1); // the full (L U)^{-1}, independent of the even-odd normalization
      hz.copy(dz);
      ilu0::hostGet(hz, z, lparity);
      std::copy(z.begin(), z.end(), zg.begin() + j * len);
    }
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) errorQuda("coarse ILU(0): cannot write %s", path.c_str());
    const int head[8] = {n, bs, static_cast<int>(A.col.size()), nvec, dims[0], dims[1], dims[2], dims[3]};
    bool ok = fwrite("ILU0DUMP", 1, 8, f) == 8 && fwrite(head, sizeof(int), 8, f) == 8
      && fwrite(A.ptr.data(), sizeof(int), A.ptr.size(), f) == A.ptr.size()
      && fwrite(A.col.data(), sizeof(int), A.col.size(), f) == A.col.size()
      && fwrite(A.val.data(), sizeof(ilu0::cdouble), A.val.size(), f) == A.val.size();
    for (auto *x : {&b, &zh, &zg}) ok = ok && fwrite(x->data(), sizeof(ilu0::cdouble), x->size(), f) == x->size();
    fclose(f);
    if (!ok) errorQuda("coarse ILU(0): writing %s failed", path.c_str());
    logQuda(QUDA_SUMMARIZE, "coarse ILU(0): wrote %s (%d sites, blocks %d x %d, %d vectors) for a replay\n", path.c_str(),
            n, bs, bs, nvec);
  }

  void CoarseILU0::printStats() const
  {
    collect();
    std::string hist;
    for (const auto &kv : rhs_per_call) hist += " " + std::to_string(kv.second) + " x " + std::to_string(kv.first);
    logQuda(QUDA_SUMMARIZE,
            "coarse ILU(0): %ld applications on the GPU in %ld calls (calls x right-hand sides:%s); setup %.3f s"
            " (factorization %.3f s); scope %s\n",
            n_apply, n_call, hist.c_str(), t_setup, t_factor,
            scope == ilu0::Scope::global ? "global" :
                                           (comm_size() > 1 ? "local (block Jacobi over the ranks)" : "local"));
    if (timing) {
      logQuda(QUDA_SUMMARIZE, "coarse ILU(0): %.4f s device time, %.4f ms per application (QUDA_COARSE_ILU0_TIMING=1)\n",
              t_apply, n_apply ? 1e3 * t_apply / n_apply : 0.0);
      if (scope == ilu0::Scope::global)
        logQuda(QUDA_SUMMARIZE,
                "coarse ILU(0): gather (host time, QUDA_COARSE_ILU0_TIMING=1): pack + D2H %.4f s, allgather %.4f s, H2D"
                " %.4f s, %.4f ms per call\n",
                t_pack, t_comm, t_h2d, n_call ? 1e3 * (t_pack + t_comm + t_h2d) / n_call : 0.0);
    }
  }

} // namespace quda
