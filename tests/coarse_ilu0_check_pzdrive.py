#!/usr/bin/env python3
"""Check QUDA's assembled matrix (QUDA_COARSE_ILU0_DUMP of coarse_ilu0_test --ilu-bench-pzdrive) against the generator of
pzdrive3d_qcd (zcreate_matrix_qcd): sites in lexicographic order (x fastest), 64x64 blocks; diagonal block 1 on the
diagonal and 1e-5 off it, the 8 periodic neighbour blocks 1e-5 and 1e-10, all real.
Dump layout: "ILU0DUMP", int32 n, bs, nnzb, nvec, dims[4]; int32 ptr[n+1], col[nnzb]; complex128 val[nnzb][bs][bs]."""
import sys
import numpy as np
path = sys.argv[1]
f = open(path, 'rb')
assert f.read(8) == b'ILU0DUMP'
n, bs, nnzb, nvec, *dims = np.fromfile(f, np.int32, 8)
ptr = np.fromfile(f, np.int32, n + 1)
col = np.fromfile(f, np.int32, nnzb)
off = f.tell()
print('n %d sites, bs %d, nnzb %d blocks, dims %s -> matrix size %d, nonzeros %d' % (n, bs, nnzb, list(dims), n * bs, nnzb * bs * bs))
L = list(dims)
# expected pattern
x = np.arange(n)
c = [x % L[0], (x // L[0]) % L[1], (x // (L[0] * L[1])) % L[2], x // (L[0] * L[1] * L[2])]
def idx(cc): return cc[0] + L[0] * (cc[1] + L[1] * (cc[2] + L[2] * cc[3]))
expect = [x]
for d in range(4):
    for s in (-1, 1):
        cc = list(c); cc[d] = (cc[d] + s) % L[d]; expect.append(idx(cc))
expect = np.sort(np.stack(expect, 1), 1)
assert np.all(np.diff(ptr) == 9), 'not 9 blocks per row'
got = np.sort(col.reshape(n, 9), 1)
print('pattern: every row has the diagonal and its 8 periodic neighbours:', bool(np.array_equal(got, expect)))
# values, in chunks of rows
val = np.memmap(path, np.complex128, 'r', off, (nnzb, bs, bs))
eye = np.eye(bs, dtype=bool)
rows = np.repeat(np.arange(n), 9)
worst = {'diag block, diagonal (1)': 0.0, 'diag block, off-diagonal (1e-5)': 0.0, 'neighbour, diagonal (1e-5)': 0.0,
         'neighbour, off-diagonal (1e-10)': 0.0, 'imaginary parts': 0.0}
for q0 in range(0, nnzb, 4096):
    q1 = min(nnzb, q0 + 4096)
    B = np.asarray(val[q0:q1])
    dg = col[q0:q1] == rows[q0:q1]
    worst['imaginary parts'] = max(worst['imaginary parts'], np.abs(B.imag).max())
    R = B.real
    if dg.any():
        D = R[dg]
        worst['diag block, diagonal (1)'] = max(worst['diag block, diagonal (1)'], np.abs(D[:, eye] - 1.0).max())
        worst['diag block, off-diagonal (1e-5)'] = max(worst['diag block, off-diagonal (1e-5)'], np.abs(D[:, ~eye] / 1e-5 - 1.0).max())
    N = R[~dg]
    worst['neighbour, diagonal (1e-5)'] = max(worst['neighbour, diagonal (1e-5)'], np.abs(N[:, eye] / 1e-5 - 1.0).max())
    worst['neighbour, off-diagonal (1e-10)'] = max(worst['neighbour, off-diagonal (1e-10)'], np.abs(N[:, ~eye] / 1e-10 - 1.0).max())
for k, v in worst.items():
    print('max %s: %.3e' % ('|imag|' if k.startswith('imag') else 'relative deviation, ' + k, v))
