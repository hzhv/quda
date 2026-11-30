# Block ILU(0) preconditioning for QUDA's coarse multigrid levels

This branch adds an optional block ILU(0) preconditioner for the coarse levels of QUDA's Wilson-clover multigrid. It is off by default; with every new option off, QUDA's solves are bitwise unchanged.

Stock QUDA has no ILU; this branch implements one inside QUDA, on QUDA's own fields and kernel framework. It does not call SuperLU_DIST or LUPANAR and needs no dependency beyond Eigen, which QUDA already uses.
- The factorization runs in double precision on the host (Eigen).
- The triangular solves are QUDA CUDA kernels, level scheduled: a row is processed one level after the last row it depends on.

## What it does

| use | option | what happens |
|---|---|---|
| coarsest-level solver | `--mg-coarse-solver-ilu0 L true` (`QudaMultigridParam::coarse_solver_ilu0[L]`) | the coarsest GCR (level L) is preconditioned by the block ILU(0) of the coarse operator |
| ... global on several ranks | `--mg-coarse-solver-ilu0-global L true` (`coarse_solver_ilu0_global[L]`) | every GPU holds the factors of the whole coarsest operator; the right-hand sides are gathered at every application. Default: each rank factors its own diagonal block (block Jacobi over the ranks) |
| smoother of a coarse level | `--mg-smoother-ilu0 L true` (`smoother_ilu0[L]`) | the smoother of level L becomes GCR (`nu_pre` / `nu_post` iterations) preconditioned by the rank-local block ILU(0) of that level's operator |
| near-null setup of a coarse level | `--mg-setup-ilu0 L true` (`setup_ilu0[L]`) | the null-space solver of level L becomes GCR(8) with the same preconditioner |

Details:
- The coarse operator is QUDA's `DiracCoarse` stencil, `(A v)(x) = X(x) v(x) − κ Σ_μ [Y_{μ+4}(x) v(x+μ) + Y_μ(x−μ)† v(x−μ)]`, with dense blocks of 2·Nvec × 2·Nvec per site.
- It is read directly from QUDA's coarse fields `Y` and `X`, and factored in its own sparsity pattern, in lexicographic site order, with no fill.
- **Full and even-odd coarse solves.** For an even-odd coarse solve (`--mg-coarse-solve-type L direct-pc`, i.e. `DiracCoarsePC`) the factors are those of the full operator. The preconditioner of the Schur system on parity p is built from B_p, the parity-p block of (LU)⁻¹:
  - `B_p X_p` for QUDA's symmetric operator X_p⁻¹S (matpc even-even / odd-odd);
  - `B_p` for the asymmetric S.
- **Batches.** All right-hand sides of a multi-RHS solve go through one call. The default kernel applies up to 8 per launch and splits every block product over 8 threads. `QUDA_COARSE_ILU0_KERNEL=batch|perrhs` selects the two simpler kernels, kept for comparison.
- **Lifetime.** The factors are rebuilt whenever the multigrid rebuilds the coarse operators (setup, `updateMultigridQuda`).
- **Checks.** `--verify true` (`run_verify`) adds checks at setup:
  - the assembled matrix against `DiracCoarse::M`, rank by rank for the local scope;
  - `DiracCoarsePC::M` against the host Schur complement;
  - the three possible preconditioner orders;
  - the GPU application against the host factors;
  - a tight coarse solve, with its true residual after reconstruction.
- **Timing.** `QUDA_COARSE_ILU0_TIMING=1` times every application with events. This synchronizes, so it is off by default.

The log confirms what ran:
```
MG level 1 (GPU): Coarsest solver on level 2: inverter 2 (GCR), operator DiracCoarsePC (Schur complement, QUDA_MATPC_SOLUTION), ..., coarse ILU(0) on (global: the operator of all ranks on every GPU), 16 ranks
MG level 2 (GPU): coarse ILU(0): 512 sites (4 x 4 x 4 x 8), blocks 64 x 64, 4608 blocks (2048 lower, 2048 upper), lexicographic order, no fill
MG level 2 (GPU): coarse ILU(0): even-odd solve on the even sites (DiracCoarsePC, matpc 0): normalization left, X_p^-1 S: preconditioner B_p X_p, ...
MG level 1 (GPU): coarse ILU(0): 5416 applications on the GPU in 677 calls (calls x right-hand sides: 677 x 8); ... scope global
```

## Build

The patch is against QUDA develop `7b0449d2c`. It was tested with CUDA 12.9, GCC 12.3, cray-mpich 9.1.0, on A100 (sm_80). A minimal Wilson-clover multigrid build:

```bash
cmake ../quda -DCMAKE_BUILD_TYPE=RELEASE -DQUDA_TARGET_TYPE=CUDA -DQUDA_GPU_ARCH=sm_80 \
  -DQUDA_DIRAC_DEFAULT_OFF=ON -DQUDA_DIRAC_WILSON=ON -DQUDA_DIRAC_CLOVER=ON -DQUDA_MULTIGRID=ON \
  -DQUDA_MULTIGRID_NVEC_LIST=24,32 -DQUDA_MPI=ON
make -j invert_test coarse_ilu0_test
```

- `QUDA_MULTIGRID_NVEC_LIST` must contain 24 and/or 32, the coarse block sizes the ILU supports. The default, 6,24,32, also works.
- `QUDA_MPI=ON` is optional; it is needed for several GPUs. Both configurations were tested.

The ILU is instantiated for Nvec 24 and 32, that is coarse blocks of 48 and 64; other Nvec values stop with a clear error.

## Run

**Unit test.** It uses synthetic coarse operators. The exit code is the number of failed checks.

```bash
tests/coarse_ilu0_test                                       # 1 GPU: about 540 checks
mpirun -n 4  tests/coarse_ilu0_test --gridsize 1 1 2 2       # several ranks: local and global scope (about 110 checks)
mpirun -n 16 tests/coarse_ilu0_test --gridsize 2 2 2 2
```

It checks:
- the assembled matrix against `DiracCoarse::M`;
- the factors against an independent dense point-ILU reference;
- the even-odd Schur system and all three preconditioner orders;
- an exact-LU problem, where the right order makes GCR converge in one iteration;
- eight-RHS solves through prepare / GCR / reconstruct with the FP64 true residual;
- batches against single calls, bitwise, including a zero input and repeated batches;
- on several ranks, each rank's block against the global operator, and the gathered matrix against a reference built independently;
- bad diagonal blocks.

`--ilu-bench N` only times the application kernels on a 4³×8, Nvec-32 coarsest operator.

**Two-level MG, random gauge field, full coarsest operator:**

```bash
A="--dim 16 16 16 16 --dslash-type clover --compute-clover true --clover-csw 1.0 --mass -1.0 \
   --prec double --prec-sloppy single --prec-precondition single --prec-null single \
   --inv-type gcr --inv-multigrid true --ngcrkrylov 16 --niter 400 --tol 1e-10 \
   --solve-type direct --solution-type mat --nsrc 4 --verify true \
   --mg-levels 2 --mg-block-size 0 4 4 4 4 --mg-nvec 0 24 \
   --mg-coarse-solve-type 0 direct --mg-smoother-solve-type 0 direct-pc \
   --mg-coarse-solve-type 1 direct --mg-smoother-solve-type 1 direct-pc \
   --mg-coarse-solver 1 gcr --mg-coarse-solver-tol 1 0.25 --mg-coarse-solver-maxiter 1 200"
tests/invert_test $A                                  # ILU off
tests/invert_test $A --mg-coarse-solver-ilu0 1 true   # ILU on
```

**Three-level even-odd MG, ILU on the coarsest level** (several GPUs):

```bash
... --mg-levels 3 --mg-block-size 0 4 4 4 4 --mg-block-size 1 2 2 2 2 --mg-nvec 0 24 --mg-nvec 1 32 \
    --mg-coarse-solve-type 2 direct-pc --mg-smoother-solve-type 2 direct-pc \
    --mg-coarse-solver 2 gcr --mg-coarse-solver-tol 2 0.25 --mg-coarse-solver-maxiter 2 100 \
    --mg-coarse-solver-ilu0 2 true [--mg-coarse-solver-ilu0-global 2 true]
```

## Reproducing the results

**Two-level MG** (the invert_test command above, 1 A100). The same seeds and the same MG setup in both runs; the iteration counts are reproducible.

| mass | coarse GCR its per RHS, ILU off → on | outer GCR its per RHS, ILU off → on |
|---|---|---|
| −0.5 | 34 → 11 | 9 → 9 |
| −0.9 | ~1950 → ~66 | 19 → 17 |
| −1.0 | ~7900 → ~104 (off: most coarse solves hit the 200 cap) | ~40 → 19 |

With the option off and `QUDA_ENABLE_TUNING=0`, the residual history is bitwise that of stock QUDA.

**A 32³×64 Wilson-clover configuration** (1 stout step of ρ 0.125, csw 1.20536588031793, m −0.235). The problem was solved with a 3-level even-odd hierarchy (32³×64 → 8³×16 → 4³×8, Nvec 24 / 32) on 16 A100s (4 nodes, grid 2 2 2 2), with the gauge field and right-hand sides exported by chroma.

The 80 right-hand sides were solved in 10 batches of 8 with one setup. The runs used a driver that reads chroma's export (links, right-hand sides, probe vectors to check the operator) and is not part of this branch.

The comparison of the coarsest solver with and without the ILU kept everything else fixed, using one process and one multigrid setup:
- the coarse ILU was switched off / on / off between phases with `updateMultigridQuda`;
- `setup_maxiter_refresh` was 0, so the near-null vectors are kept;
- the hierarchy, the null-space basis and the right-hand sides are therefore identical in all phases.

Results (QUDA tol 1e-7, true residuals ≤ 7.5e-8, batches of 8 RHS):

| configuration | s per batch of 8 RHS | coarsest GCR its per batch |
|---|---|---|
| coarsest ILU off | 0.503 ± 0.012 | 124.8 |
| global coarsest ILU, same setup | 0.586 ± 0.016 (+16.5%) | 67.7 |
| block-Jacobi coarsest ILU, same setup | 0.521 ± 0.014 (+3.7%) | 106.8 |

On this problem the ILU halves the coarsest iterations, but the solve gets slower. At 16 sites per GPU a coarsest matvec is very cheap, and an ILU application (34 sequential levels, plus a gather for the global scope) costs more than the matvecs it saves.

The ILU pays off when the coarsest solve is hard and the coarsest lattice per GPU is not tiny. In the two-level case above, at m −1.0, it cut the coarse iterations about 75×.

**Same matrix through LUPANAR.** To check the factorization against an independent ILU(0), the L2 operator of this problem (512 sites, 64×64 blocks) was written out with `QUDA_COARSE_ILU0_DUMP=<prefix>` and given to LUPANAR's block ILU(0) in the same elimination order. Over 8 random vectors:

| comparison | max relative difference |
|---|---|
| LUPANAR (FP64, SIMT and tensor-core kernels) vs this branch's FP64 host factors | 1.7e-15 |
| this branch's FP32 GPU application vs LUPANAR | 6.1e-7 |

Both also have the same level structure: 17 + 17 levels, widest 62 rows.


## Limitations and known issues

- **Backends and sizes.**
  - CUDA only; HIP and SYCL were not built or tested.
  - Coarse blocks of 48 and 64 only (Nvec 24, 32).
  - Coarse fields in single or double precision; half precision is not supported.
- **Arithmetic and ordering.** Lexicographic site order only. The factors and sweeps are in FP32; the factorization is FP64.
- **Where it applies.**
  - Not on the fine level.
  - Not combined with coarsest-level deflation or with a Schwarz smoother on the same level.
  - GCR is required as the coarsest solver.
- **Global scope.**
  - Every GPU stores the factors of the whole coarsest operator: 144 MB for 512 sites with 64×64 blocks, growing linearly with the global coarse volume.
  - Every application does a host-side allgather of the right-hand sides.
  - It is meant for small coarsest grids.
- **Setup.** The host factorization takes about 1.4 s for 512 sites with 64×64 blocks, and is redone at every multigrid update.
- **Tested configurations.** CUDA 12.9 on A100, with and without MPI; 1, 4 and 16 GPUs. The QMP communicator backend got `comm_allgather` but was not tested.
- **QUDA issues met (this revision, multi-GPU builds), all worked around in this code.**
  - `GaugeField::copy` of coarse-geometry fields between host and device also copies the ghost zone. Device → host works when the host field has no ghost zone, which is what the assembly uses. Host → device fails in the bi-directional ghost copy with either reorder location; the unit test uploads through a device field in QDP order instead.
  - An `errorQuda` may hang during the abort.
- **Test defaults.** The test utilities set `setup_maxiter_refresh` to 20, so a plain `updateMultigridQuda` also refines the near-null vectors. Set it to 0 to compare solvers on one fixed hierarchy.

## Next steps (performance, not done yet)

1. **Fewer sequential levels.** The lexicographic order gives 17 + 17 levels on a 4³×8 lattice, and each level is one launch. A parallel ordering (multi-color or nested dissection) would cut that, at the price of a different, possibly weaker, ILU(0).
2. **Fewer launches per call.**
   - Pack all right-hand sides in one launch; the global scope uses one per RHS now.
   - Run the whole sweep as one cooperative kernel with a grid-wide synchronization between levels, as LUPANAR does, or capture the level sequence in a CUDA graph. Now each level is its own launch.
3. **Tensor cores for the block × right-hand-side products.** LUPANAR applies them with FP64 MMA (`mma.sync.m8n8k4.f64`). Here they are FP32 SIMT products, split over 8 threads per component with a warp reduction.
4. **Gather on the device.** Replace the host allgather of the global scope with GPU-aware MPI or NCCL, or skip it with an owner-computes distributed triangular solve.
5. **A cheaper setup.** Factor on the GPU, or keep the factors when the coarse operator has not changed.
6. **Better fits for the coarse problem.**
   - Domain blocks smaller than a rank for the block-Jacobi scope.
   - Combine it with the existing coarsest-level options (deflation, Schwarz).
   - Measure where the trade becomes favourable: larger coarsest lattices per GPU, and lighter masses.
