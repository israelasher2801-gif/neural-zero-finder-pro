#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import time
import ctypes
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"

from .solver import solve, NZFResult
from .native_cpp import get_cpp_library

class _GraphColoringCSR:
    def __init__(self, n, indptr, indices):
        self.n = n
        self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
        self.indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.colors, self.num_colors = self._greedy_coloring()

        self.diag_pos = np.zeros(n, dtype=np.int32)
        col_rows = [[] for _ in range(n)]
        col_pos = [[] for _ in range(n)]
        for i in range(n):
            for pos in range(self.indptr[i], self.indptr[i + 1]):
                c = int(self.indices[pos])
                col_rows[c].append(i)
                col_pos[c].append(pos)
                if c == i:
                    self.diag_pos[i] = pos

        self.color_tables = []
        for c in range(self.num_colors):
            cols_c = np.where(self.colors == c)[0]
            r_list, p_list = [], []
            for j in cols_c:
                r_list.extend(col_rows[int(j)])
                p_list.extend(col_pos[int(j)])
            self.color_tables.append((
                cols_c,
                np.ascontiguousarray(r_list, dtype=np.int32),
                np.ascontiguousarray(p_list, dtype=np.int32),
            ))

    def _greedy_coloring(self):
        n = self.n
        indptr, indices = self.indptr, self.indices
        adj = [set() for _ in range(n)]
        for i in range(n):
            cols = indices[indptr[i]:indptr[i + 1]]
            for a in range(len(cols)):
                u = int(cols[a])
                for b in range(a + 1, len(cols)):
                    v = int(cols[b])
                    adj[u].add(v)
                    adj[v].add(u)
        order = sorted(range(n), key=lambda u: len(adj[u]), reverse=True)
        colors = np.full(n, -1, dtype=np.int32)
        max_c = 0
        for u in order:
            used = {colors[v] for v in adj[u] if colors[v] != -1}
            c = 0
            while c in used:
                c += 1
            colors[u] = c
            if c + 1 > max_c:
                max_c = c + 1
        return colors, max_c

def solve_sparse(F, x0, sparsity, tol=1e-9, max_iter=55, max_step=None) -> NZFResult:
    assert 'scipy' not in sys.modules
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=np.float64).copy()
    n = len(x)
    gc = _GraphColoringCSR(n, sparsity[0], sparsity[1])
    lib = get_cpp_library()

    J_data = np.zeros(len(gc.indices), dtype=np.float64)
    lu_buf = np.zeros(len(gc.indices), dtype=np.float64)
    tmp_y = np.zeros(n, dtype=np.float64)
    tmp_z = np.zeros(n, dtype=np.float64)
    tmp_t = np.zeros(n, dtype=np.float64)

    c_int_p = ctypes.POINTER(ctypes.c_int)
    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    if lib is not None:
        p_indptr = gc.indptr.ctypes.data_as(c_int_p)
        p_indices = gc.indices.ctypes.data_as(c_int_p)
        p_diag = gc.diag_pos.ctypes.data_as(c_int_p)
        p_J = J_data.ctypes.data_as(c_dbl_p)
        p_lu = lu_buf.ctypes.data_as(c_dbl_p)

    def assemble_jac(xk, fk):
        eps = 1e-6
        inv_2eps = 0.5 / eps
        for cols_c, r_arr, p_arr in gc.color_tables:
            xp = xk.copy()
            xm = xk.copy()
            xp[cols_c] += eps
            xm[cols_c] -= eps
            df = np.asarray(F(xp), dtype=np.float64) - np.asarray(F(xm), dtype=np.float64)
            J_data[p_arr] = df[r_arr] * inv_2eps

    def matvec(vec, out):
        if lib is not None:
            lib.csr_matvec_cpp(n, p_indptr, p_indices, p_J, vec.ctypes.data_as(c_dbl_p), out.ctypes.data_as(c_dbl_p))
        else:
            row_ids = np.repeat(np.arange(n, dtype=np.int32), np.diff(gc.indptr))
            out[:] = np.bincount(row_ids, weights=J_data * vec[gc.indices], minlength=n)

    def ilu_solve(rhs, out):
        if lib is not None:
            lib.ilu0_solve_cpp(n, p_indptr, p_indices, p_diag, p_lu, rhs.ctypes.data_as(c_dbl_p), out.ctypes.data_as(c_dbl_p))
        else:
            for i in range(n):
                s = np.dot(lu_buf[gc.indptr[i]:gc.diag_pos[i]], out[gc.indices[gc.indptr[i]:gc.diag_pos[i]]])
                out[i] = rhs[i] - s
            for i in range(n - 1, -1, -1):
                s = np.dot(lu_buf[gc.diag_pos[i] + 1:gc.indptr[i + 1]], out[gc.indices[gc.diag_pos[i] + 1:gc.indptr[i + 1]]])
                out[i] = (out[i] - s) / lu_buf[gc.diag_pos[i]]

    f = np.asarray(F(x), dtype=np.float64)
    norm_f = float(np.linalg.norm(f, ord=np.inf))
    nit_done = 0

    for nit in range(1, max_iter + 1):
        if norm_f < tol:
            break
        nit_done = nit
        assemble_jac(x, f)
        # Equilibrage diagonal par ligne CSR pour absorber les sauts d'echelle de 10^14
        row_scales = np.ones(n, dtype=np.float64)
        for i in range(n):
            rmax = float(np.max(np.abs(J_data[gc.indptr[i]:gc.indptr[i + 1]])))
            if rmax > 1e-100:
                row_scales[i] = rmax
                J_data[gc.indptr[i]:gc.indptr[i + 1]] /= rmax
        rhs_scaled = -f / row_scales
        pass

        if lib is not None:
            lib.ilu0_factorize_cpp(n, p_indptr, p_indices, p_diag, p_J, p_lu, 1e-10)
        else:
            lu_buf[:] = J_data
            for i in range(n):
                d_i = gc.diag_pos[i]
                for pos_ik in range(gc.indptr[i], d_i):
                    k = int(gc.indices[pos_ik])
                    piv_k = lu_buf[gc.diag_pos[k]]
                    if abs(piv_k) < 1e-15:
                        piv_k = 1e-10 if piv_k >= 0 else -1e-10
                        lu_buf[gc.diag_pos[k]] = piv_k
                    lik = lu_buf[pos_ik] / piv_k
                    lu_buf[pos_ik] = lik
                    row_k_cols = gc.indices[gc.diag_pos[k] + 1:gc.indptr[k + 1]]
                    row_k_vals = lu_buf[gc.diag_pos[k] + 1:gc.indptr[k + 1]]
                    k_map = dict(zip(row_k_cols.tolist(), row_k_vals.tolist()))
                    for pos_ij in range(pos_ik + 1, gc.indptr[i + 1]):
                        j = int(gc.indices[pos_ij])
                        if j in k_map:
                            lu_buf[pos_ij] -= lik * k_map[j]
                if abs(lu_buf[d_i]) < 1e-15:
                    lu_buf[d_i] = 1e-10 if lu_buf[d_i] >= 0 else -1e-10

        dx = np.zeros(n, dtype=np.float64)
        r = rhs_scaled.copy()
        norm_b = np.linalg.norm(r)
        r_hat = r.copy()
        rho_old = alpha = omega = 1.0
        v = np.zeros(n, dtype=np.float64)
        p = np.zeros(n, dtype=np.float64)
        eta = max(min(1e-3, 0.05 * norm_f), 1e-11)

        for it in range(1, 350):
            rho = float(np.dot(r_hat, r))
            if not np.isfinite(rho) or abs(rho) < 1e-100:
                break
            p = r.copy() if it == 1 else r + (rho / rho_old) * (alpha / omega) * (p - omega * v)
            ilu_solve(p, tmp_y)
            matvec(tmp_y, v)
            denom = float(np.dot(r_hat, v))
            if not np.isfinite(denom) or abs(denom) < 1e-100:
                break
            alpha = rho / denom
            s = r - alpha * v
            if np.linalg.norm(s) <= eta * norm_b:
                dx += alpha * tmp_y
                break
            ilu_solve(s, tmp_z)
            matvec(tmp_z, tmp_t)
            tt = float(np.dot(tmp_t, tmp_t))
            if not np.isfinite(tt) or tt < 1e-100:
                break
            omega = float(np.dot(tmp_t, s)) / tt
            if not np.isfinite(omega) or abs(omega) < 1e-100:
                break
            dx += alpha * tmp_y + omega * tmp_z
            r = s - omega * tmp_t
            if np.linalg.norm(r) <= eta * norm_b:
                break
            rho_old = rho

        if max_step is not None:
            m_dx = float(np.max(np.abs(dx)))
            if m_dx > max_step:
                dx *= (max_step / m_dx)

        merit_curr = float(np.linalg.norm(f / row_scales, ord=np.inf))
        step = 1.0
        for _ in range(22):
            x_tr = x + step * dx
            f_tr = np.asarray(F(x_tr), dtype=np.float64)
            n_tr = float(np.linalg.norm(f_tr, ord=np.inf))
            m_tr = float(np.linalg.norm(f_tr / row_scales, ord=np.inf))
            if np.isfinite(n_tr) and (m_tr < merit_curr or n_tr < norm_f):
                x, f, norm_f = x_tr, f_tr, n_tr
                break
            step *= 0.5

    dt_ms = (time.perf_counter() - t0) * 1000.0
    backend = f"nzf-v25.1-{'cpp' if lib else 'numpy'}-csr-ilu0({gc.num_colors}c)"
    return NZFResult(
        x=x,
        fun=f,
        success=bool(np.isfinite(norm_f) and norm_f < tol),
        norm=norm_f,
        nit=nit_done,
        backend=backend,
        time_ms=dt_ms,
    )

def integrate_dae(F_rhs, u0, t_span, dt_init=1e-12, dt_min=1e-18, dt_max=1e-9, tol=1e-8, mass_diag=None):
    assert 'scipy' not in sys.modules
    t0_wall = time.perf_counter()
    t, t_end = float(t_span[0]), float(t_span[1])
    u_prev2 = None
    u_prev1 = np.asarray(u0, dtype=np.float64).copy()
    m_vec = np.ones_like(u_prev1) if mass_diag is None else np.asarray(mass_diag, dtype=np.float64)
    dt = float(dt_init)
    dt_prev = dt

    times = [t]
    states = [u_prev1.copy()]
    accepted = 0
    rejected = 0

    while t < t_end - 1e-22:
        if t + dt > t_end:
            dt = t_end - t
        t_next = t + dt

        if u_prev2 is None:
            def G(u_next):
                return m_vec * (u_next - u_prev1) - dt * F_rhs(u_next, t_next)
            u_guess = u_prev1.copy()
        else:
            r = dt / dt_prev
            a0 = (1.0 + 2.0 * r) / (1.0 + r)
            a1 = -(1.0 + r)
            a2 = (r * r) / (1.0 + r)
            def G(u_next):
                return m_vec * (a0 * u_next + a1 * u_prev1 + a2 * u_prev2) - dt * F_rhs(u_next, t_next)
            u_guess = u_prev1 + r * (u_prev1 - u_prev2)

        res = solve(G, u_guess, tol=tol)
        if res.success and np.all(np.isfinite(res.x)):
            u_next = res.x
            rel_jump = float(np.max(np.abs(u_next - u_prev1)) / max(1.0, float(np.max(np.abs(u_next)))))
            if rel_jump > 0.75 and dt > dt_min * 2.0:
                dt *= 0.4
                rejected += 1
                continue
            u_prev2 = u_prev1
            u_prev1 = u_next
            dt_prev = dt
            t = t_next
            accepted += 1
            times.append(t)
            states.append(u_next.copy())
            if rel_jump < 0.05:
                dt = min(dt_max, dt * 1.6)
            elif rel_jump < 0.15:
                dt = min(dt_max, dt * 1.2)
        else:
            u_prev2 = None  # Repli BDF1 inconditionnellement stable apres choc raide
            dt *= 0.25
            rejected += 1
            if dt < dt_min:
                raise RuntimeError(f"Echec integration raide a t={t:.3e}s")

    return {
        "t": np.array(times),
        "u": np.array(states),
        "steps_ok": accepted,
        "steps_rej": rejected,
        "time_ms": (time.perf_counter() - t0_wall) * 1000.0,
    }
