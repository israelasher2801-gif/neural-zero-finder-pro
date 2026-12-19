#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import time
import numpy as np

assert 'scipy' not in sys.modules, "Violation de souverainete : SciPy deja charge !"


class SparseGraphExtractor:
    def __init__(self, n, sparsity_pattern=None):
        self.n = n
        if sparsity_pattern is not None:
            self.indptr, self.indices = sparsity_pattern
            self.colors, self.num_colors = self._greedy_coloring()
        else:
            self.indptr = None
            self.indices = None
            self.colors = None
            self.num_colors = 0

    @classmethod
    def from_function(cls, F, x0, eps=1e-7, tol=1e-13):
        n = len(x0)
        f0 = F(x0)
        rows = [[] for _ in range(n)]
        for j in range(n):
            xh = x0.copy()
            h = eps * max(1.0, abs(x0[j]))
            xh[j] += h
            col = (F(xh) - f0) / h
            nz = np.where(np.abs(col) > tol)[0]
            for i in nz:
                rows[i].append(j)
            if j not in rows[j]:
                rows[j].append(j)

        indptr = np.zeros(n + 1, dtype=np.int32)
        indices_list = []
        for i in range(n):
            r = sorted(rows[i])
            indices_list.extend(r)
            indptr[i + 1] = len(indices_list)
        indices = np.array(indices_list, dtype=np.int32)
        return cls(n, (indptr, indices))

    def _greedy_coloring(self):
        n = self.n
        indptr, indices = self.indptr, self.indices
        adj = [set() for _ in range(n)]
        for i in range(n):
            cols_in_row = indices[indptr[i]:indptr[i + 1]]
            for idx_a in range(len(cols_in_row)):
                u = int(cols_in_row[idx_a])
                for idx_b in range(idx_a + 1, len(cols_in_row)):
                    v = int(cols_in_row[idx_b])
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

    def compute_jacobian_csr(self, F, x, f0=None, eps=1e-7):
        if f0 is None:
            f0 = F(x)
        n = self.n
        indptr, indices = self.indptr, self.indices
        data = np.zeros(len(indices), dtype=np.float64)

        if not hasattr(self, '_col_rows'):
            self._col_rows = [[] for _ in range(n)]
            for i in range(n):
                for pos in range(indptr[i], indptr[i + 1]):
                    self._col_rows[int(indices[pos])].append((i, pos))

        for c in range(self.num_colors):
            cols_c = np.where(self.colors == c)[0]
            xh = x.copy()
            steps = np.zeros(len(cols_c), dtype=np.float64)
            for k, j in enumerate(cols_c):
                h = eps * max(1.0, abs(x[j]))
                xh[j] += h
                steps[k] = h

            df = F(xh) - f0
            for k, j in enumerate(cols_c):
                inv_h = 1.0 / steps[k]
                for i, pos in self._col_rows[int(j)]:
                    data[pos] = df[i] * inv_h
        return data


def csr_matvec(indptr, indices, data, x):
    n = len(indptr) - 1
    row_lengths = np.diff(indptr)
    row_ids = np.repeat(np.arange(n, dtype=np.int32), row_lengths)
    prod = data * x[indices]
    return np.bincount(row_ids, weights=prod, minlength=n)


class ILU0Preconditioner:
    def __init__(self, indptr, indices):
        self.n = len(indptr) - 1
        self.indptr = indptr
        self.indices = indices
        self.diag_pos = np.zeros(self.n, dtype=np.int32)
        self.row_maps = []

        for i in range(self.n):
            rmap = {}
            found_diag = False
            for pos in range(indptr[i], indptr[i + 1]):
                col = int(indices[pos])
                rmap[col] = pos
                if col == i:
                    self.diag_pos[i] = pos
                    found_diag = True
            if not found_diag:
                raise ValueError(f"Diagonale manquante ligne {i}")
            self.row_maps.append(rmap)
        self.lu_data = None

    def factorize(self, data, shift=1e-12):
        lu = data.copy()
        n = self.n
        indptr, indices = self.indptr, self.indices
        diag_pos = self.diag_pos
        row_maps = self.row_maps

        for i in range(n):
            d_i = diag_pos[i]
            for pos_ik in range(indptr[i], d_i):
                k = int(indices[pos_ik])
                piv_k = lu[diag_pos[k]]
                if abs(piv_k) < 1e-15:
                    piv_k = shift if piv_k >= 0 else -shift
                    lu[diag_pos[k]] = piv_k

                lik = lu[pos_ik] / piv_k
                lu[pos_ik] = lik

                rmap_k = row_maps[k]
                for pos_ij in range(pos_ik + 1, indptr[i + 1]):
                    j = int(indices[pos_ij])
                    pos_kj = rmap_k.get(j, -1)
                    if pos_kj != -1:
                        lu[pos_ij] -= lik * lu[pos_kj]

            if abs(lu[d_i]) < 1e-15:
                lu[d_i] = shift if lu[d_i] >= 0 else -shift
        self.lu_data = lu

    def solve(self, b):
        n = self.n
        indptr, indices = self.indptr, self.indices
        lu = self.lu_data
        diag_pos = self.diag_pos

        y = b.copy()
        for i in range(n):
            s = 0.0
            for pos in range(indptr[i], diag_pos[i]):
                s += lu[pos] * y[indices[pos]]
            y[i] -= s

        x = y.copy()
        for i in range(n - 1, -1, -1):
            s = 0.0
            for pos in range(diag_pos[i] + 1, indptr[i + 1]):
                s += lu[pos] * x[indices[pos]]
            x[i] = (x[i] - s) / lu[diag_pos[i]]
        return x


def bicgstab_ilu0(indptr, indices, data, b, precond, tol=1e-9, maxiter=250):
    n = len(b)
    x = np.zeros(n, dtype=np.float64)
    r = b.copy()
    norm_b = np.linalg.norm(b)
    if norm_b < 1e-16:
        return x, 0

    r_hat = r.copy()
    rho_old = 1.0
    alpha = 1.0
    omega = 1.0
    v = np.zeros(n, dtype=np.float64)
    p = np.zeros(n, dtype=np.float64)

    for it in range(1, maxiter + 1):
        rho = float(np.dot(r_hat, r))
        if abs(rho) < 1e-30:
            break
        if it == 1:
            p = r.copy()
        else:
            beta = (rho / rho_old) * (alpha / omega)
            p = r + beta * (p - omega * v)

        y = precond.solve(p)
        v = csr_matvec(indptr, indices, data, y)

        denom = float(np.dot(r_hat, v))
        if abs(denom) < 1e-30:
            break
        alpha = rho / denom
        s = r - alpha * v

        if np.linalg.norm(s) <= tol * norm_b:
            x += alpha * y
            return x, it

        z = precond.solve(s)
        t = csr_matvec(indptr, indices, data, z)

        tt = float(np.dot(t, t))
        if tt < 1e-30:
            break
        omega = float(np.dot(t, s)) / tt

        x += alpha * y + omega * z
        r = s - omega * t

        if np.linalg.norm(r) <= tol * norm_b:
            return x, it
        if abs(omega) < 1e-30:
            break
        rho_old = rho

    return x, maxiter


def solve_nzf_unstructured_3d(F, x0, sparsity_pattern=None, tol=1e-9, max_newton=40):
    assert 'scipy' not in sys.modules, "SciPy detecte pendant execution NZF !"
    t0 = time.perf_counter()

    x = x0.astype(np.float64).copy()
    if sparsity_pattern is not None:
        extractor = SparseGraphExtractor(len(x), sparsity_pattern)
    else:
        extractor = SparseGraphExtractor.from_function(F, x)

    precond = ILU0Preconditioner(extractor.indptr, extractor.indices)

    f = F(x)
    norm_f = float(np.linalg.norm(f, ord=np.inf))
    total_krylov_iters = 0

    for nit in range(1, max_newton + 1):
        if norm_f < tol:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "x": x, "success": True, "norm": norm_f,
                "nit": nit - 1, "krylov_iters": total_krylov_iters,
                "colors": extractor.num_colors, "time_ms": dt_ms,
            }

        J_data = extractor.compute_jacobian_csr(F, x, f0=f)
        precond.factorize(J_data, shift=1e-10)

        eta = max(min(1e-2, 0.1 * norm_f), 1e-10)
        dx, k_it = bicgstab_ilu0(
            extractor.indptr, extractor.indices, J_data, -f, precond, tol=eta, maxiter=300
        )
        total_krylov_iters += k_it

        step = 1.0
        accepted = False
        for _ in range(15):
            x_trial = x + step * dx
            f_trial = F(x_trial)
            norm_trial = float(np.linalg.norm(f_trial, ord=np.inf))
            if norm_trial < (1.0 - 1e-4 * step) * norm_f or (step < 0.05 and norm_trial < 1.2 * norm_f):
                x, f, norm_f = x_trial, f_trial, norm_trial
                accepted = True
                break
            step *= 0.5

        if not accepted:
            x = x + 0.05 * dx
            f = F(x)
            norm_f = float(np.linalg.norm(f, ord=np.inf))

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "x": x, "success": norm_f < tol, "norm": norm_f,
        "nit": max_newton, "krylov_iters": total_krylov_iters,
        "colors": extractor.num_colors, "time_ms": dt_ms,
    }


def build_unstructured_3d_tcad_problem(n_nodes=1200, stiffness=12.0, seed=42):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 1.0, n_nodes)
    v = rng.uniform(-1.0, 1.0, n_nodes)
    w = rng.uniform(-1.0, 1.0, n_nodes)

    x_coord = 3.0 * u
    y_coord = v * (1.0 + 0.35 * np.sin(np.pi * u)) + 0.25 * np.cos(2.0 * np.pi * u)
    z_coord = w * (1.0 - 0.25 * u) + 0.15 * np.sin(np.pi * v)
    pts = np.column_stack([x_coord, y_coord, z_coord])

    order = np.argsort(pts[:, 0])
    pts = pts[order]

    adj = [set() for _ in range(n_nodes)]
    window = 120
    k_neighbors = 8
    for i in range(n_nodes):
        lo = max(0, i - window)
        hi = min(n_nodes, i + window)
        diff = pts[lo:hi] - pts[i]
        d2 = np.sum(diff * diff, axis=1)
        local_idx = np.argsort(d2)[1:k_neighbors + 1]
        for idx in local_idx:
            j = lo + int(idx)
            adj[i].add(j)
            adj[j].add(i)

    indptr = np.zeros(n_nodes + 1, dtype=np.int32)
    indices_list = []
    weights_list = []
    diag_weights = np.zeros(n_nodes, dtype=np.float64)

    for i in range(n_nodes):
        nbrs = sorted(adj[i])
        row_cols = sorted(nbrs + [i])
        for c in row_cols:
            indices_list.append(c)
            if c == i:
                weights_list.append(0.0)
            else:
                dist = float(np.linalg.norm(pts[i] - pts[c]))
                w_ij = 1.0 / (dist * dist + 1e-3)
                weights_list.append(-w_ij)
                diag_weights[i] += w_ij
        indptr[i + 1] = len(indices_list)

    indices = np.array(indices_list, dtype=np.int32)
    lap_data = np.array(weights_list, dtype=np.float64)
    for i in range(n_nodes):
        for pos in range(indptr[i], indptr[i + 1]):
            if indices[pos] == i:
                lap_data[pos] = diag_weights[i]

    is_source = pts[:, 0] < 0.25
    is_drain = pts[:, 0] > 2.75
    is_bc = is_source | is_drain
    bc_val = np.zeros(n_nodes, dtype=np.float64)
    bc_val[is_source] = -0.5
    bc_val[is_drain] = 1.5

    doping = np.where(pts[:, 0] < 1.5, -1.0, 1.0)
    scale_lap = 1.0 / np.mean(diag_weights)

    def F(phi):
        res = scale_lap * csr_matvec(indptr, indices, lap_data, phi)
        arg = np.clip(stiffness * (phi - 0.3 * doping), -35.0, 35.0)
        res += 0.25 * (np.exp(arg) - np.exp(-arg)) - doping
        res[is_bc] = phi[is_bc] - bc_val[is_bc]
        return res

    sp_indptr = np.zeros(n_nodes + 1, dtype=np.int32)
    sp_indices = []
    for i in range(n_nodes):
        if is_bc[i]:
            sp_indices.append(i)
        else:
            sp_indices.extend(indices[indptr[i]:indptr[i + 1]])
        sp_indptr[i + 1] = len(sp_indices)

    sparsity = (sp_indptr, np.array(sp_indices, dtype=np.int32))
    x0 = np.zeros(n_nodes, dtype=np.float64)
    return F, x0, sparsity, adj


if __name__ == "__main__":
    print("=" * 82)
    print("NZF PRO v24.8 — DEFI 2 : MAILLAGES 3D NON STRUCTURES + ILU(0) (100 % NUMPY)")
    print("=" * 82)

    scenarios = [
        ("Cas 1 : Canal FinFET 3D (1 500 noeuds, raideur=8)", 1500, 8.0),
        ("Cas 2 : Jonction 3D Raide (3 000 noeuds, raideur=14)", 3000, 14.0),
        ("Cas 3 : Regime Fortement Non Lineaire (5 000 noeuds, raideur=20)", 5000, 20.0),
    ]

    nzf_results = []
    problems = []

    for label, n_nodes, stiff in scenarios:
        F, x0, sparsity, adj = build_unstructured_3d_tcad_problem(n_nodes=n_nodes, stiffness=stiff)
        degrees = [len(a) for a in adj]
        problems.append((label, F, x0, min(degrees), max(degrees)))
        res = solve_nzf_unstructured_3d(F, x0, sparsity_pattern=sparsity, tol=1e-9, max_newton=40)
        nzf_results.append(res)

    import scipy.optimize

    nzf_wins = 0
    scipy_wins = 0

    for idx, (label, F, x0, deg_min, deg_max) in enumerate(problems):
        r_nzf = nzf_results[idx]

        t0_sp = time.perf_counter()
        try:
            sp_sol = scipy.optimize.root(
                F, x0, method="krylov", options={"fatol": 1e-9, "maxiter": 60}
            )
            sp_norm = float(np.linalg.norm(F(sp_sol.x), ord=np.inf))
            sp_ok = bool(sp_norm < 1e-9)
        except Exception:
            sp_norm = float("inf")
            sp_ok = False
        sp_ms = (time.perf_counter() - t0_sp) * 1000.0

        if r_nzf["success"]:
            nzf_wins += 1
        if sp_ok:
            scipy_wins += 1

        print(f"\n[{label}] — Degre graphe 3D : {deg_min} a {deg_max} voisins")
        print(
            f"  -> NZF PRO (Color={r_nzf['colors']}c + ILU0 + BiCGSTAB) : "
            f"{'CONVERGE' if r_nzf['success'] else 'ECHEC'} | "
            f"residu={r_nzf['norm']:.2e} | {r_nzf['time_ms']:.1f} ms "
            f"(Newton={r_nzf['nit']}, Krylov={r_nzf['krylov_iters']})"
        )
        print(
            f"  -> SciPy Krylov (newton_krylov / lgmres)            : "
            f"{'CONVERGE' if sp_ok else 'ECHEC'} | "
            f"residu={sp_norm:.2e} | {sp_ms:.1f} ms"
        )

    print("\n" + "=" * 82)
    print(f"SCORE FINAL DEFI 2 (3D NON STRUCTURE) : NZF PRO = {nzf_wins}/3 vs SciPy = {scipy_wins}/3")
    print("=" * 82)
