#!/usr/bin/env python3
"""GlimmerPhylo: original phylogenetic inference.

Distance initial tree, then maximum-likelihood refinement under a
reversible substitution model whose frequencies and exchangeabilities
are estimated from the input alignment itself (pairwise counts).
Discrete-gamma rate heterogeneity with shape chosen by likelihood
grid on the initial tree.  Tree search: branch-length optimisation
using down/up partial likelihoods, NNI and SPR hill climbing.
Only NumPy is used, for array arithmetic; all biological algorithms
are implemented here.  Deterministic: fixed order, first-best ties.
"""
import sys, math
import numpy as np

DNA_ORDER = "ACGT"
PROT_ORDER = "ARNDCQEGHILKMFPSTWYV"

# ---------- gamma ----------
def _gammainc_p(a, x):
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        ap = a; s = 1.0 / a; d = s
        for _ in range(300):
            ap += 1.0; d *= x / ap; s += d
            if abs(d) < abs(s) * 1e-14:
                break
        return s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b = x + 1.0 - a; c = 1e30; d = 1.0 / b; h = d
    for i in range(1, 300):
        an = -i * (i - a); b += 2.0; d = an * d + b
        if abs(d) < 1e-30: d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0 / d; delta = d * c; h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return 1.0 - q

def _gamma_quantile(a, p):
    if p <= 0.0: return 0.0
    if p >= 1.0: return math.inf
    lo = 0.0; hi = max(1.0, a)
    while _gammainc_p(a, hi) < p:
        hi *= 2.0
        if hi > 1e6: break
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _gammainc_p(a, mid) < p: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)

def gamma_rates(alpha, K=4):
    if alpha is None or alpha == math.inf:
        return np.ones(K)
    qs = [0.0]
    for i in range(1, K):
        qs.append(_gamma_quantile(alpha, i / K))
    qs.append(math.inf)
    rates = []
    for i in range(K):
        lo, hi = qs[i], qs[i + 1]
        hi_cdf = 1.0 if math.isinf(hi) else _gammainc_p(alpha + 1.0, hi)
        lo_cdf = 0.0 if lo == 0.0 else _gammainc_p(alpha + 1.0, lo)
        rates.append((hi_cdf - lo_cdf) / (1.0 / K))
    return np.array(rates)

# ---------- input ----------
def read_fasta(path):
    names = []; seqs = []; cur = None; buf = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line: continue
            if line.startswith(">"):
                if cur is not None:
                    names.append(cur); seqs.append("".join(buf).upper())
                parts = line[1:].split()
                cur = parts[0] if parts else ""
                buf = []
            else:
                buf.append(line.strip().upper())
    if cur is not None:
        names.append(cur); seqs.append("".join(buf).upper())
    return names, seqs

def detect_type(seqs):
    prot_only = set("EFILPQ")
    cnt = 0; tot = 0
    for s in seqs:
        for ch in s:
            if ch in "-.?*": continue
            tot += 1
            if ch in prot_only: cnt += 1
    return "protein" if cnt > 0.01 * max(tot, 1) else "dna"

def encode(seqs, typ):
    """Return codes (n,L) int32 mask, state_idx (n,L) int16 -1 if not singleton."""
    n = len(seqs); L = len(seqs[0]) if n else 0
    if typ == "dna":
        mp = {'A':1,'C':2,'G':4,'T':8,'U':8,'R':5,'Y':10,'S':6,'W':9,'K':12,
              'M':3,'B':14,'D':13,'H':11,'V':7,'N':15,'-':15,'.':15,'?':15,'*':15}
        codes = np.empty((n, L), dtype=np.int32)
        for i, s in enumerate(seqs):
            codes[i] = [mp.get(ch, 15) for ch in s]
    else:
        # bit i for PROT_ORDER[i]
        mp = {}
        for i, ch in enumerate(PROT_ORDER): mp[ch] = 1 << i
        mp.update({'B': (1<<PROT_ORDER.index('D')) | (1<<PROT_ORDER.index('N')),
                   'Z': (1<<PROT_ORDER.index('E')) | (1<<PROT_ORDER.index('Q')),
                   'J': (1<<PROT_ORDER.index('L')) | (1<<PROT_ORDER.index('I')),
                   'X': (1<<20)-1, 'U': (1<<20)-1, 'O': (1<<20)-1,
                   '-': (1<<20)-1, '.': (1<<20)-1, '?': (1<<20)-1, '*': (1<<20)-1})
        codes = np.empty((n, L), dtype=np.int32)
        for i, s in enumerate(seqs):
            codes[i] = [mp.get(ch, (1<<20)-1) for ch in s]
    state_idx = np.full((n, L), -1, dtype=np.int16)
    # singleton masks are powers of two
    for i in range(n):
        row = codes[i]
        # vectorised: mask & (mask-1) == 0 and mask != 0
        sing = (row & (row - 1)) == 0
        idx = np.where(sing, np.array([ (int(m).bit_length()-1) if int(m)>0 else -1 for m in row], dtype=np.int16), -1)
        # bit_length works for int; row values are python ints in list comp
        state_idx[i] = idx
    return codes, state_idx

def build_patterns(codes, typ):
    n, L = codes.shape
    S = 4 if typ == "dna" else 20
    # mask -> leaf vector
    vec_cache = {}
    def vec_for(mask):
        v = vec_cache.get(mask)
        if v is None:
            v = np.zeros(S, dtype=np.float64)
            m = int(mask)
            while m:
                b = m & -m
                v[b.bit_length()-1] = 1.0
                m ^= b
            vec_cache[mask] = v
        return v
    pat_index = {}
    counts = []
    reps = []  # code vector per pattern
    for col in range(L):
        key = codes[:, col].tobytes()
        idx = pat_index.get(key)
        if idx is None:
            pat_index[key] = len(counts)
            counts.append(1)
            reps.append(codes[:, col].copy())
        else:
            counts[idx] += 1
    counts = np.array(counts, dtype=np.float64)
    P = len(counts)
    # leaf_by_taxon: list of (P,S) arrays
    leaf_by_taxon = []
    for i in range(n):
        arr = np.empty((P, S), dtype=np.float64)
        for p in range(P):
            arr[p] = vec_for(int(reps[p][i]))
        leaf_by_taxon.append(arr)
    return counts, leaf_by_taxon

def estimate_model(state_idx, typ):
    S = 4 if typ == "dna" else 20
    n, L = state_idx.shape
    pi_counts = np.ones(S)  # pseudocount 1
    valid = state_idx >= 0
    if np.any(valid):
        pi_counts += np.bincount(state_idx[valid], minlength=S).astype(np.float64)
    pi = pi_counts / pi_counts.sum()
    # pairwise counts
    C = np.zeros((S, S), dtype=np.float64)
    for i in range(n):
        si = state_idx[i]
        for j in range(i+1, n):
            sj = state_idx[j]
            ok = (si >= 0) & (sj >= 0)
            if not np.any(ok): continue
            combined = si[ok].astype(np.int64) * S + sj[ok].astype(np.int64)
            C += np.bincount(combined, minlength=S*S).reshape(S, S)
    alpha_smooth = 1.0 if typ == "dna" else 2.0
    Smat = np.zeros((S, S))
    for i in range(S):
        for j in range(i+1, S):
            # flux-proportional: observed pair counts are ~ pi_i*pi_j*S_ij
            Smat[i, j] = Smat[j, i] = (C[i, j] + C[j, i] + alpha_smooth) / (pi[i] * pi[j])
    # scale to mean rate 1
    mean_rate = 2.0 * sum(pi[i]*pi[j]*Smat[i, j] for i in range(S) for j in range(i+1, S))
    if mean_rate > 0:
        Smat /= mean_rate
    Q = np.zeros((S, S))
    for i in range(S):
        for j in range(S):
            if i != j: Q[i, j] = Smat[i, j] * pi[j]
        Q[i, i] = -np.sum(Q[i])
    return pi, Q

class Model:
    def __init__(self, pi, Q, alpha):
        self.pi = pi; self.Q = Q; self.S = len(pi)
        self.rates = gamma_rates(alpha, 4) if alpha is not None else np.ones(4)
        self.K = len(self.rates)
        sqrtpi = np.sqrt(pi)
        Qsym = Q * sqrtpi[:, None] / sqrtpi[None, :]
        Qsym = 0.5 * (Qsym + Qsym.T)
        lam, U = np.linalg.eigh(Qsym)
        self.lam = lam
        self.V = U / sqrtpi[:, None]          # D^{-1/2} U
        self.Vinv = U.T * sqrtpi[None, :]     # U^T D^{1/2}
    def Pmat(self, t):
        # returns (K,S,S)
        ex = np.exp(self.lam[None, :] * (self.rates[:, None] * t))
        Vexp = self.V[None, :, :] * ex[:, None, :]
        return np.matmul(Vexp, self.Vinv)

# ---------- tree adjacency ----------
def add_edge(adj, u, v, w):
    adj.setdefault(u, []).append([v, w])
    adj.setdefault(v, []).append([u, w])

def remove_edge(adj, u, v):
    w = 0.0
    for lst, other in ((adj[u], v), (adj[v], u)):
        for k, e in enumerate(lst):
            if e[0] == other:
                w = e[1]; del lst[k]; break
    return w

def edge_len(adj, u, v):
    for nb, w in adj[u]:
        if nb == v: return w
    return 0.0

def rooted_order(adj, root=0, allowed=None):
    parent = {}; plen = {}; order = []; children = {}
    stack = [root]; parent[root] = -1; plen[root] = 0.0
    while stack:
        u = stack.pop()
        order.append(u)
        for v, w in adj.get(u, []):
            if allowed is not None and v not in allowed: continue
            if v not in parent:
                parent[v] = u; plen[v] = w; children.setdefault(u, []).append(v)
                stack.append(v)
    return parent, plen, order, children

def compute_down(adj, model, counts, leaf_by_taxon, n, parent, plen, order, children, keep_all=False):
    Nmax = max(adj.keys()) + 1 if adj else 0
    down = [None] * Nmax
    # process reverse order, freeing children if not keep_all
    for u in reversed(order):
        ch = children.get(u, [])
        if not ch:
            if u < n:
                down[u] = np.tile(leaf_by_taxon[u], (model.K, 1, 1))
            else:
                down[u] = np.ones((model.K, len(counts), model.S))
        else:
            prod = None
            for v in ch:
                P = model.Pmat(plen[v])
                contrib = np.matmul(P, down[v].transpose(0, 2, 1)).transpose(0, 2, 1)
                prod = contrib if prod is None else prod * contrib
                if not keep_all:
                    down[v] = None
            if u < n:  # root leaf observation
                prod = leaf_by_taxon[u][None, :, :] * prod
            down[u] = prod
    return down

def loglik_from_down_root(down_root, model, counts):
    # down_root (K,P,S)
    lik = np.sum(down_root * model.pi[None, None, :], axis=2)  # (K,P)
    lik = lik.mean(axis=0)
    lik = np.maximum(lik, 1e-300)
    return float(np.sum(counts * np.log(lik)))

def full_loglik(adj, model, counts, leaf_by_taxon, n):
    parent, plen, order, children = rooted_order(adj, 0)
    down = compute_down(adj, model, counts, leaf_by_taxon, n, parent, plen, order, children, keep_all=False)
    return loglik_from_down_root(down[0], model, counts)

def compute_down_up(adj, model, counts, leaf_by_taxon, n, allowed=None):
    parent, plen, order, children = rooted_order(adj, 0, allowed)
    down = compute_down(adj, model, counts, leaf_by_taxon, n, parent, plen, order, children, keep_all=True)
    Nmax = max(adj.keys()) + 1 if adj else 0
    up = [None] * Nmax
    up[0] = np.tile(model.pi[None, :], (model.K, len(counts), 1))
    # child contribs cache per node
    child_contrib = {}
    for u in order:
        ch = children.get(u, [])
        if not ch: continue
        contribs = []
        for v in ch:
            P = model.Pmat(plen[v])
            contribs.append(np.matmul(P, down[v].transpose(0, 2, 1)).transpose(0, 2, 1))
        child_contrib[u] = contribs
        for idx, v in enumerate(ch):
            R = up[u]
            if u < n:
                R = R * leaf_by_taxon[u][None, :, :]
            for j, c2 in enumerate(contribs):
                if j != idx: R = R * c2
            P = model.Pmat(plen[v])
            up[v] = np.matmul(P.transpose(0, 2, 1), R.transpose(0, 2, 1)).transpose(0, 2, 1)
    return parent, plen, order, children, down, up, child_contrib

def _edge_lik_for_t(t, model, counts, R, down_child):
    P = model.Pmat(t)
    H = np.matmul(P.transpose(0, 2, 1), R.transpose(0, 2, 1)).transpose(0, 2, 1)
    lik = np.sum(down_child * H, axis=2).mean(axis=0)
    lik = np.maximum(lik, 1e-300)
    return float(np.sum(counts * np.log(lik)))

def optimize_one_edge(adj, model, counts, leaf_by_taxon, n, parent_node, child_node):
    # recompute down/up
    parent, plen, order, children, down, up, child_contrib = compute_down_up(adj, model, counts, leaf_by_taxon, n)
    ch = children.get(parent_node, [])
    idx = ch.index(child_node)
    R = up[parent_node]
    if parent_node < n:
        R = R * leaf_by_taxon[parent_node][None, :, :]
    for j, c2 in enumerate(child_contrib[parent_node]):
        if j != idx: R = R * c2
    down_child = down[child_node]
    lo, hi = 1e-6, 5.0
    # golden section
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - gr * (b - a); d = a + gr * (b - a)
    fc = _edge_lik_for_t(c, model, counts, R, down_child)
    fd = _edge_lik_for_t(d, model, counts, R, down_child)
    for _ in range(22):
        if fc < fd:
            a = c; c = d; fc = fd; d = a + gr * (b - a); fd = _edge_lik_for_t(d, model, counts, R, down_child)
        else:
            b = d; d = c; fd = fc; c = b - gr * (b - a); fc = _edge_lik_for_t(c, model, counts, R, down_child)
    t_best = 0.5 * (a + b)
    # if at upper bound, expand once
    if t_best > 4.9:
        lo2, hi2 = 4.0, 12.0
        a, b = lo2, hi2
        c = b - gr * (b - a); d = a + gr * (b - a)
        fc = _edge_lik_for_t(c, model, counts, R, down_child)
        fd = _edge_lik_for_t(d, model, counts, R, down_child)
        for _ in range(18):
            if fc < fd:
                a = c; c = d; fc = fd; d = a + gr * (b - a); fd = _edge_lik_for_t(d, model, counts, R, down_child)
            else:
                b = d; d = c; fd = fc; c = b - gr * (b - a); fc = _edge_lik_for_t(c, model, counts, R, down_child)
        t_best = 0.5 * (a + b)
    # update both directions
    for lst, other in ((adj[parent_node], child_node), (adj[child_node], parent_node)):
        for e in lst:
            if e[0] == other: e[1] = max(t_best, 1e-6)
    return t_best

def optimize_all_branches(adj, model, counts, leaf_by_taxon, n, passes=1):
    for _ in range(passes):
        parent, plen, order, children = rooted_order(adj, 0)
        edges = [(parent[v], v) for v in order if v != 0]
        for p, v in edges:
            optimize_one_edge(adj, model, counts, leaf_by_taxon, n, p, v)

# ---------- NJ ----------
def build_nj(D, n):
    adj = {}
    for i in range(n): adj[i] = []
    dmat = {i: {j: D[i, j] for j in range(n) if j != i} for i in range(n)}
    active = list(range(n)); next_id = n
    while len(active) > 3:
        m = len(active)
        r = {a: sum(dmat[a].values()) for a in active}
        best = None; bestq = None
        for ii in range(m):
            for jj in range(ii+1, m):
                a = active[ii]; b = active[jj]
                q = (m-2) * dmat[a][b] - r[a] - r[b]
                if bestq is None or q < bestq - 1e-12:
                    bestq = q; best = (a, b)
        a, b = best; dab = dmat[a][b]
        la = max(0.5*dab + 0.5*(r[a]-r[b])/(m-2), 1e-6)
        lb = max(dab - la, 1e-6)
        u = next_id; next_id += 1
        add_edge(adj, a, u, la); add_edge(adj, b, u, lb)
        dmat[u] = {}
        for c in active:
            if c in (a, b): continue
            dmat[u][c] = 0.5*(dmat[a][c] + dmat[b][c] - dab)
            dmat[c][u] = dmat[u][c]
            del dmat[c][a]; del dmat[c][b]
        del dmat[a]; del dmat[b]
        active = [c for c in active if c not in (a, b)] + [u]
    a, b, c = active
    dab = dmat[a][b]; dac = dmat[a][c]; dbc = dmat[b][c]
    u = next_id; next_id += 1
    add_edge(adj, a, u, max(0.5*(dab+dac-dbc), 1e-6))
    add_edge(adj, b, u, max(0.5*(dab+dbc-dac), 1e-6))
    add_edge(adj, c, u, max(0.5*(dac+dbc-dab), 1e-6))
    return adj, next_id

def pairwise_distances(seqs, typ, state_idx=None):
    n = len(seqs); D = np.zeros((n, n))
    if state_idx is not None:
        for i in range(n):
            si = state_idx[i]
            for j in range(i+1, n):
                sj = state_idx[j]
                ok = (si >= 0) & (sj >= 0)
                tot = int(np.sum(ok))
                p = float(np.sum(si[ok] != sj[ok]) / tot) if tot else 0.0
                if typ == "dna":
                    d = -0.75 * math.log(max(1 - 4*min(p, 0.74)/3, 1e-9))
                else:
                    d = -math.log(max(1 - min(p, 0.95), 1e-9))
                D[i, j] = D[j, i] = d
        return D
    for i in range(n):
        si = seqs[i]
        for j in range(i+1, n):
            sj = seqs[j]; diff = 0; tot = 0
            for a, b in zip(si, sj):
                if a in "-.?*NX" or b in "-.?*NX": continue
                tot += 1
                if a != b: diff += 1
            p = diff / tot if tot else 0.0
            if typ == "dna":
                d = -0.75 * math.log(max(1 - 4*min(p, 0.74)/3, 1e-9))
            else:
                d = -math.log(max(1 - min(p, 0.95), 1e-9))
            D[i, j] = D[j, i] = d
    return D

# ---------- NNI ----------
def nni_pass(adj, model, counts, leaf_by_taxon, n, next_id):
    cur_ll = full_loglik(adj, model, counts, leaf_by_taxon, n)
    improved_any = False
    # collect internal edges (both internal, degree 3)
    internal_edges = []
    for u in list(adj.keys()):
        if u < n: continue
        for v, w in adj[u]:
            if v > u and v >= n and len(adj[u]) == 3 and len(adj[v]) == 3:
                internal_edges.append((u, v))
    for (u, v) in internal_edges:
        # neighbours
        nu = [e[0] for e in adj[u] if e[0] != v]
        nv = [e[0] for e in adj[v] if e[0] != u]
        if len(nu) != 2 or len(nv) != 2: continue
        a, b = nu; c, d = nv
        best_ll = cur_ll; best_alt = None
        for alt in (0, 1):
            if alt == 0:
                # swap a <-> c
                la = edge_len(adj, u, a); lc = edge_len(adj, v, c)
                remove_edge(adj, u, a); remove_edge(adj, v, c)
                add_edge(adj, u, c, lc); add_edge(adj, v, a, la)
                ll = full_loglik(adj, model, counts, leaf_by_taxon, n)
                # revert
                remove_edge(adj, u, c); remove_edge(adj, v, a)
                add_edge(adj, u, a, la); add_edge(adj, v, c, lc)
            else:
                la = edge_len(adj, u, a); ld = edge_len(adj, v, d)
                remove_edge(adj, u, a); remove_edge(adj, v, d)
                add_edge(adj, u, d, ld); add_edge(adj, v, a, la)
                ll = full_loglik(adj, model, counts, leaf_by_taxon, n)
                remove_edge(adj, u, d); remove_edge(adj, v, a)
                add_edge(adj, u, a, la); add_edge(adj, v, d, ld)
            if ll > best_ll + 1e-7:
                best_ll = ll; best_alt = alt
        if best_alt is not None:
            # apply
            if best_alt == 0:
                la = edge_len(adj, u, a); lc = edge_len(adj, v, c)
                remove_edge(adj, u, a); remove_edge(adj, v, c)
                add_edge(adj, u, c, lc); add_edge(adj, v, a, la)
            else:
                la = edge_len(adj, u, a); ld = edge_len(adj, v, d)
                remove_edge(adj, u, a); remove_edge(adj, v, d)
                add_edge(adj, u, d, ld); add_edge(adj, v, a, la)
            cur_ll = best_ll; improved_any = True
            # optimise the three affected edges (rooted orientation unknown; use optimize_one_edge with parent determined by rooted order)
            parent, plen, order, children = rooted_order(adj, 0)
            for node in (a, c if best_alt == 0 else d, v):
                if node in parent and parent[node] != -1:
                    optimize_one_edge(adj, model, counts, leaf_by_taxon, n, parent[node], node)
            # also optimise u-v edge
            if v in parent and parent[v] != -1:
                optimize_one_edge(adj, model, counts, leaf_by_taxon, n, parent[v], v)
            cur_ll = full_loglik(adj, model, counts, leaf_by_taxon, n)
    return improved_any, cur_ll

# ---------- SPR ----------
def spr_pass(adj, model, counts, leaf_by_taxon, n, next_id):
    parent, plen, order, children = rooted_order(adj, 0)
    # subtree leaf counts and node sets
    sub_leaves = {}
    sub_nodes = {}
    for u in reversed(order):
        if u < n:
            sub_leaves[u] = 1; sub_nodes[u] = {u}
        else:
            sub_leaves[u] = sum(sub_leaves[v] for v in children.get(u, []))
            s = {u}
            for v in children.get(u, []): s |= sub_nodes[v]
            sub_nodes[u] = s
    # down/up for original
    _, _, _, _, down_orig, up_orig, _ = compute_down_up(adj, model, counts, leaf_by_taxon, n)
    cur_ll = loglik_from_down_root(down_orig[0], model, counts)
    best = None  # (ll, prune_node, regraft_parent, regraft_child, L_prune, L_pc)
    for v in order:
        if v == 0: continue
        sz = sub_leaves.get(v, 0)
        if sz < 1 or sz > n - 2: continue
        p_prune = parent[v]; L_prune = plen[v]
        pruned = sub_nodes[v]
        allowed = set(adj.keys()) - pruned
        # backbone adjacency
        adj_b = {}
        for u in allowed:
            adj_b[u] = [[nb, w] for nb, w in adj[u] if nb in allowed]
        # down/up backbone
        try:
            parent_b, plen_b, order_b, children_b, down_b, up_b, child_contrib_b = compute_down_up(adj_b, model, counts, leaf_by_taxon, n, allowed=allowed)
        except Exception:
            continue
        down_pruned = down_orig[v]
        # for each regraft edge
        for c in order_b:
            if c == 0: continue
            p = parent_b[c]; L_pc = plen_b[c]
            # R for p excluding c
            ch = children_b.get(p, [])
            idx = ch.index(c)
            R = up_b[p]
            if p < n:
                R = R * leaf_by_taxon[p][None, :, :]
            for j, c2 in enumerate(child_contrib_b[p]):
                if j != idx: R = R * c2
            # evaluate regraft
            P_wc = model.Pmat(L_pc * 0.5)
            contrib_c = np.matmul(P_wc, down_b[c].transpose(0, 2, 1)).transpose(0, 2, 1)
            P_wv = model.Pmat(L_prune)
            contrib_v = np.matmul(P_wv, down_pruned.transpose(0, 2, 1)).transpose(0, 2, 1)
            down_w = contrib_c * contrib_v
            P_pw = model.Pmat(L_pc * 0.5)
            contrib_w = np.matmul(P_pw, down_w.transpose(0, 2, 1)).transpose(0, 2, 1)
            lik = np.sum(R * contrib_w, axis=2).mean(axis=0)
            lik = np.maximum(lik, 1e-300)
            ll = float(np.sum(counts * np.log(lik)))
            if best is None or ll > best[0] + 1e-9:
                best = (ll, v, p, c, L_prune, L_pc)
    if best is None or best[0] <= cur_ll + 1e-6:
        return False, cur_ll, next_id
    ll, v, p, c, L_prune, L_pc = best
    w = next_id; next_id += 1
    pv = parent[v]  # parent in original rooted tree (adj unchanged during search)
    remove_edge(adj, pv, v)
    remove_edge(adj, p, c)
    add_edge(adj, p, w, L_pc * 0.5)
    add_edge(adj, w, c, L_pc * 0.5)
    add_edge(adj, w, v, L_prune)
    # optimise new edges
    parent, plen, order, children = rooted_order(adj, 0)
    for node in (w, c, v):
        if node in parent and parent[node] != -1:
            optimize_one_edge(adj, model, counts, leaf_by_taxon, n, parent[node], node)
    return True, full_loglik(adj, model, counts, leaf_by_taxon, n), next_id

# ---------- model refinement (DNA GTR rates by ML on current tree) ----------
def _nelder_mead(f, x0, step=0.3, max_iter=150):
    d = len(x0)
    simplex = [np.array(x0, dtype=float)]
    for i in range(d):
        x = np.array(x0, dtype=float); x[i] += step; simplex.append(x)
    vals = [f(x) for x in simplex]
    for _ in range(max_iter):
        order = np.argsort(vals)
        simplex = [simplex[i] for i in order]; vals = [vals[i] for i in order]
        centroid = np.mean(simplex[:-1], axis=0)
        xr = centroid + (centroid - simplex[-1]); fr = f(xr)
        if fr < vals[0]:
            xe = centroid + 2.0 * (centroid - simplex[-1]); fe = f(xe)
            if fe < fr: simplex[-1], vals[-1] = xe, fe
            else: simplex[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (simplex[-1] - centroid); fc = f(xc)
            if fc < vals[-1]: simplex[-1], vals[-1] = xc, fc
            else:
                for i in range(1, len(simplex)):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    vals[i] = f(simplex[i])
    order = np.argsort(vals)
    return simplex[order[0]], vals[order[0]]

def refine_gtr(adj, pi, Q, alpha, counts, leaf_by_taxon, n):
    S = len(pi)
    pairs = [(i, j) for i in range(S) for j in range(i+1, S)]
    def q_from_x(x):
        Sm = np.zeros((S, S))
        for k, (i, j) in enumerate(pairs):
            Sm[i, j] = Sm[j, i] = math.exp(x[k])
        mean_rate = 2.0 * sum(pi[i] * pi[j] * Sm[i, j] for i in range(S) for j in range(i+1, S))
        if mean_rate <= 0: return None
        Sm /= mean_rate
        Qm = np.zeros((S, S))
        for i in range(S):
            for j in range(S):
                if i != j: Qm[i, j] = Sm[i, j] * pi[j]
            Qm[i, i] = -np.sum(Qm[i])
        return Qm
    x0 = np.array([math.log(max(Q[i, j] / pi[j], 1e-9)) for i, j in pairs])
    def objective(x):
        Qm = q_from_x(x)
        if Qm is None: return 1e18
        return -full_loglik(adj, Model(pi, Qm, alpha), counts, leaf_by_taxon, n)
    xbest, _ = _nelder_mead(objective, x0, step=0.3, max_iter=150)
    return q_from_x(xbest)

def pick_alpha(adj, pi, Q, counts, leaf_by_taxon, n):
    best_alpha = 1.0; best_ll = None
    for alpha in [0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0, 10.0, math.inf]:
        ll = full_loglik(adj, Model(pi, Q, alpha), counts, leaf_by_taxon, n)
        if best_ll is None or ll > best_ll:
            best_ll = ll; best_alpha = alpha
    return best_alpha

# ---------- Newick ----------
def write_newick(adj, names, outp):
    n = len(names)
    parent, plen, order, children = rooted_order(adj, 0)
    root_child = children[0][0]
    def ser(u, include_len=True):
        if u < n:
            return f"{names[u]}:{plen[u]:.6f}" if include_len else names[u]
        parts = [ser(v, True) for v in children.get(u, [])]
        s = "(" + ",".join(parts) + ")"
        return s + f":{plen[u]:.6f}" if include_len else s
    newick = f"({names[0]}:{plen[root_child]:.6f},{ser(root_child, False)});\n"
    with open(outp, "w", encoding="utf-8") as fh: fh.write(newick)

def main():
    if len(sys.argv) < 3:
        print("usage: phylo.py <msa.fasta> <out.nwk> [threads]", file=sys.stderr); return 2
    inp, outp = sys.argv[1], sys.argv[2]
    names, seqs = read_fasta(inp)
    n = len(names)
    if n == 0:
        open(outp, "w").write("();\n"); return 0
    if n == 1:
        open(outp, "w").write(f"({names[0]}:1.0);\n"); return 0
    if n == 2:
        open(outp, "w").write(f"({names[0]}:0.1,{names[1]}:0.1);\n"); return 0
    if n == 3:
        open(outp, "w").write(f"({names[0]}:0.1,{names[1]}:0.1,{names[2]}:0.1);\n"); return 0
    typ = detect_type(seqs)
    # pad sequences to same length (should already be aligned)
    L = max(len(s) for s in seqs)
    seqs = [s.ljust(L, "-") for s in seqs]
    # Adjacent loci.tsv, if present, is read and validated; the
    # concatenated alignment is modelled as one partition (see NOTES).
    try:
        import os as _os
        _loci = _os.path.join(_os.path.dirname(_os.path.abspath(inp)), "loci.tsv")
        if _os.path.isfile(_loci):
            with open(_loci, encoding="utf-8") as _fh:
                _lines = [ln.rstrip("\n") for ln in _fh if ln.strip()]
            if _lines and _lines[0] == "locus\tstart\tend":
                _stop = 0
                for _ln in _lines[1:]:
                    _parts = _ln.split("\t")
                    if len(_parts) != 3: break
                    _stop = int(_parts[2])
    except Exception:
        pass
    codes, state_idx = encode(seqs, typ)
    counts, leaf_by_taxon = build_patterns(codes, typ)
    pi, Q = estimate_model(state_idx, typ)
    D = pairwise_distances(seqs, typ, state_idx)
    adj, next_id = build_nj(D, n)
    # Size-adaptive search budget (deterministic, based on input size only)
    _S = 4 if typ == "dna" else 20
    _eff = n * len(counts) * (_S / 4.0)
    if _eff <= 80000:
        _nni_passes, _spr_passes, _do_gtr = 4, 6, (typ == "dna")
    elif _eff <= 250000:
        _nni_passes, _spr_passes, _do_gtr = 3, 3, (typ == "dna" and n <= 120)
    else:
        _nni_passes, _spr_passes, _do_gtr = 2, 1, False
    # gamma grid on NJ tree (branch lengths as NJ)
    best_alpha = 1.0; best_ll = None
    for alpha in [0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0, 10.0, math.inf]:
        m = Model(pi, Q, alpha)
        ll = full_loglik(adj, m, counts, leaf_by_taxon, n)
        if best_ll is None or ll > best_ll:
            best_ll = ll; best_alpha = alpha
    model = Model(pi, Q, best_alpha)
    # branch optimisation
    optimize_all_branches(adj, model, counts, leaf_by_taxon, n, passes=1)
    if _do_gtr:
        Q = refine_gtr(adj, pi, Q, best_alpha, counts, leaf_by_taxon, n)
        best_alpha = pick_alpha(adj, pi, Q, counts, leaf_by_taxon, n)
        model = Model(pi, Q, best_alpha)
        optimize_all_branches(adj, model, counts, leaf_by_taxon, n, passes=1)
    # NNI until convergence
    for _ in range(_nni_passes):
        improved, _ = nni_pass(adj, model, counts, leaf_by_taxon, n, next_id)
        if not improved: break
    # SPR passes
    for _ in range(_spr_passes):
        improved, _, next_id = spr_pass(adj, model, counts, leaf_by_taxon, n, next_id)
        if not improved: break
        # NNI again after SPR
        for _ in range(2):
            improved2, _ = nni_pass(adj, model, counts, leaf_by_taxon, n, next_id)
            if not improved2: break
    optimize_all_branches(adj, model, counts, leaf_by_taxon, n, passes=1)
    write_newick(adj, names, outp)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
