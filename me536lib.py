"""
me536lib: ME536 (Design of Intelligent Machines) helper library, Weeks 3-9.

Colab:
    !wget -q -O me536lib.py https://raw.githubusercontent.com/hpekkan/me536lib/main/me536lib.py
    import me536lib as ml
    ml.Guide()                  # usage guide: conventions, topics, examples
    ml.Example('GridSearch')    # what a function does + example code (run=True runs it)
    ml.Find('laplacian')        # search functions by a word
    ml.Index()                  # every function grouped by topic (one line each)
    help(ml.SortPoints)         # details of one function

Conventions:
    - Data matrices hold one point per COLUMN: X is d x n.
    - Nothing prints unless the function is a display / report helper.
    - Needs numpy, scipy, matplotlib; plotly / pandas / IPython only for the display helpers.
"""

import numpy as np
from scipy.linalg import orth

# ============================================================ display
def Show(M, name='', rows=None, cols=None, maxr=10, maxc=8, dec=3):
    '''
    Displays a matrix or vector as a labelled table with its shape.
    Uses pandas + IPython display in notebooks, falls back to print otherwise.
    Big matrices are cut to maxr x maxc.
    '''
    M = np.asarray(M, dtype=float)
    if M.ndim == 0:
        M = M.reshape(1, 1)
    if M.ndim == 1:
        M = M.reshape(1, -1)
        rows = rows or ['']
    r, c = M.shape
    rows = list(rows) if rows is not None else [f'row {i}' for i in range(r)]
    cols = list(cols) if cols is not None else [f'col {j}' for j in range(c)]
    note = '' if (r <= maxr and c <= maxc) else f'  (showing first {min(r, maxr)} x {min(c, maxc)})'
    title = f'{name}  shape = {r} x {c}{note}'
    try:
        import pandas as pd
        from IPython.display import display, Markdown
        display(Markdown(f'**{title}**'))
        display(pd.DataFrame(M[:maxr, :maxc], index=rows[:maxr], columns=cols[:maxc]).round(dec))
    except Exception:
        print(title)
        print(np.round(M[:maxr, :maxc], dec))


# ============================================================ SVD basics
def ZeroMean(X):
    '''
    Subtracts the mean of every row (i.e. the mean point).
    Returns Xz (d x n, zero mean) and mu (d x 1).
    '''
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    return X - mu, mu


def SVDk(M, k):
    '''
    Best rank-k approximation of M (Eckart-Young), via truncated SVD.
    Returns Mk (same shape as M).
    '''
    U, S, Vt = np.linalg.svd(np.asarray(M, dtype=float), full_matrices=False)
    k = int(max(0, min(k, len(S))))
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]


def Coords(X, k, center=True):
    '''
    Coordinates of the columns of X along the first k left singular vectors.
    center=True removes the mean first (recommended).
    Returns C (k x n), U (d x k), S (all singular values), mu (d x 1, zeros if center=False).
    '''
    X = np.asarray(X, dtype=float)
    if center:
        Xz, mu = ZeroMean(X)
    else:
        Xz, mu = X, np.zeros((X.shape[0], 1))
    U, S, Vt = np.linalg.svd(Xz, full_matrices=False)
    return U[:, :k].T @ Xz, U[:, :k], S, mu


def PCA(X, k):
    '''
    PCA with SVD. X is d x n (columns are samples).
    Returns:
        Y   : k x n scores (coordinates on the principal axes)
        W   : d x k principal directions
        var : explained variance of every component (S^2 / (n-1))
        ratio: explained variance ratio of every component
        mu  : d x 1 mean
    Reconstruction: X_hat = W @ Y + mu
    '''
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    Xz, mu = ZeroMean(X)
    U, S, Vt = np.linalg.svd(Xz, full_matrices=False)
    var = S**2 / max(n - 1, 1)
    ratio = var / var.sum() if var.sum() > 0 else var
    return U[:, :k].T @ Xz, U[:, :k], var, ratio, mu


def Lift(X, d, method='orth', NoiseLevel=0.0, shift=0.0):
    '''
    Moves m x n data X to d dimensions WITHOUT distortion (no italic / shear).
    method: 'orth' (random orthonormal basis) or 'householder' (zero padding + reflection).
    shift : if > 0, adds a random d x 1 displacement (affine), scaled by shift.
    NoiseLevel: Gaussian noise multiplier added at the end.
    Returns Xd (d x n) and the basis B (d x m) used, so that Xd = B @ X (+ shift + noise).
    '''
    X = np.asarray(X, dtype=float)
    m, n = X.shape
    d = int(d)
    if d < m:
        raise ValueError('d must be >= number of rows of X')
    if method == 'householder':
        H = Householder(np.random.randn(d))
        B = H[:, :m]
    else:
        B = orth(np.random.randn(d, m))
    Xd = B @ X
    if shift:
        Xd = Xd + np.random.rand(d, 1) * shift
    if NoiseLevel:
        Xd = Xd + NoiseLevel * np.random.randn(d, n)
    return Xd, B


def Householder(v):
    '''
    Householder reflection H = I - 2 v v^T / (v^T v).
    Symmetric, orthogonal, its own inverse (H @ H = I), det(H) = -1.
    '''
    v = np.asarray(v, dtype=float).reshape(-1, 1)
    return np.eye(len(v)) - 2 * (v @ v.T) / (v.T @ v)


def GramSchmidt(A):
    '''
    Orthonormalizes the columns of A (classical Gram-Schmidt).
    Returns Q with Q^T Q = I (same shape as A, A must have independent columns).
    '''
    A = np.asarray(A, dtype=float)
    Q = np.zeros_like(A)
    for i in range(A.shape[1]):
        v = A[:, i] - Q[:, :i] @ (Q[:, :i].T @ A[:, i])
        Q[:, i] = v / np.linalg.norm(v)
    return Q


def Recover(Xd, k=2):
    '''
    Brings lifted (and possibly shifted / noisy) data back to k dimensions:
    zero mean + SVD, coordinates = diag(S[:k]) @ Vt[:k].
    The result is correct up to a rotation / reflection (use Procrustes to align).
    '''
    C, _, _, _ = Coords(Xd, k, center=True)
    return C


def Procrustes(C, D, center=True):
    '''
    Orthogonal Procrustes: finds the rotation/reflection R minimizing ||R C - D||_F
    (columns of C and D must correspond to the same points).
    Returns aligned (R @ C, centered if center=True), R, and the relative error.
    '''
    C = np.asarray(C, dtype=float)
    D = np.asarray(D, dtype=float)
    if center:
        C, _ = ZeroMean(C)
        D, _ = ZeroMean(D)
    P, _, Zt = np.linalg.svd(D @ C.T)
    R = P @ Zt
    A = R @ C
    err = np.linalg.norm(A - D) / max(np.linalg.norm(D), 1e-300)
    return A, R, err


def MapCheck(Orig, Back):
    '''
    Fits the 2x2 linear map Back[:2] ~ Mmap @ Orig[:2] and reports whether it is a pure
    rotation (singular values [1, 1]) or contains shear ("italic").
    Returns Mmap, its singular values, angle between mapped axes (deg), rotation angle (deg).
    '''
    Mmap = np.asarray(Back, float)[:2] @ np.linalg.pinv(np.asarray(Orig, float)[:2])
    sv = np.linalg.svd(Mmap, compute_uv=False)
    ex, ey = Mmap[:, 0], Mmap[:, 1]
    ang = np.degrees(np.arccos(np.clip(ex @ ey / (np.linalg.norm(ex) * np.linalg.norm(ey)), -1, 1)))
    rot = np.degrees(np.arctan2(Mmap[1, 0], Mmap[0, 0]))
    return Mmap, sv, ang, rot


# ============================================================ rank estimation / denoising
def RankGap(s, skip_first=False):
    '''
    Rank estimate from the largest ratio s_i / s_(i+1) of the singular values s.
    skip_first=True ignores the first gap (useful when the data was not zero-meaned).
    '''
    s = np.asarray(s, dtype=float)
    s = s[s > 0]
    if len(s) < 2:
        return len(s)
    ratio = s[:-1] / s[1:]
    if skip_first and len(ratio) > 1:
        return int(np.argmax(ratio[1:])) + 2
    return int(np.argmax(ratio)) + 1


def RankThreshold(Mn):
    '''
    Rank estimate with the Gavish-Donoho hard threshold for unknown Gaussian noise:
    keep s_i > omega(beta) * median(s), beta = min(d,n)/max(d,n).
    Returns the estimated rank r and the threshold.
    '''
    Mn = np.asarray(Mn, dtype=float)
    d, n = Mn.shape
    s = np.linalg.svd(Mn, compute_uv=False)
    beta = min(d, n) / max(d, n)
    w = 0.56 * beta**3 - 0.95 * beta**2 + 1.82 * beta + 1.43
    thr = w * np.median(s)
    return max(1, int(np.sum(s > thr))), thr


def RankKnownNoise(Mn, nl, factor=1.1):
    '''
    Rank estimate when the noise level nl is known: the largest singular value of a
    d x n Gaussian noise matrix is about nl * (sqrt(n) + sqrt(d)).
    '''
    Mn = np.asarray(Mn, dtype=float)
    d, n = Mn.shape
    s = np.linalg.svd(Mn, compute_uv=False)
    return int(np.sum(s > factor * nl * (np.sqrt(n) + np.sqrt(d))))


def SVD536(Mn, DebugMode=False):
    '''
    Denoises Mn: estimates rank(M) with the Gavish-Donoho threshold and returns the truncated
    SVD of that rank (same shape as Mn). Returns Mn unchanged if anything goes wrong.
    '''
    try:
        Mn = np.asarray(Mn, dtype=float)
        r, thr = RankThreshold(Mn)
        if DebugMode:
            print(f'threshold {thr:.3f} -> estimated rank {r}')
        return SVDk(Mn, r)
    except Exception:
        return Mn


def CUR(M, r):
    '''
    Classical CUR with r columns and r rows (probabilities ~ squared norms, no replacement),
    U = pinv(W) where W is the intersection. Returns C @ U @ R (rank <= r).
    Unstable on noisy data; prefer CUR536 with oversampling.
    '''
    return CUR536(M, r, f=1)


def CUR536(Mn, k, DebugMode=False, f=10):
    '''
    Oversampled CUR: samples f*k columns and f*k rows (prob ~ squared norm, no replacement),
    W = intersection, U = rank-k pseudo-inverse of W (Y_k S_k^-1 X_k^T), returns C @ U @ R
    which has rank k. More sampling (larger f) -> closer to the SVD result.
    Returns Mn unchanged if anything goes wrong.
    '''
    try:
        Mn = np.asarray(Mn, dtype=float)
        d, n = Mn.shape
        k = int(max(1, min(k, d, n)))
        c, r = min(n, f * k), min(d, f * k)

        def pick(sq, m):
            tot = sq.sum()
            if tot <= 0:
                return np.random.choice(len(sq), m, replace=False)
            p = sq / tot
            nz = np.count_nonzero(p)
            if nz >= m:
                return np.random.choice(len(p), m, replace=False, p=p)
            idx = list(np.flatnonzero(p))
            rest = np.setdiff1d(np.arange(len(p)), idx)
            return np.array(idx + list(np.random.choice(rest, m - nz, replace=False)))

        cols = pick(np.sum(Mn**2, axis=0), c)
        rows = pick(np.sum(Mn**2, axis=1), r)
        C = Mn[:, cols]
        R = Mn[rows, :]
        W = Mn[np.ix_(rows, cols)]
        X, s, Yt = np.linalg.svd(W, full_matrices=False)
        keep = min(k, int(np.sum(s > s[0] * 1e-12))) if s[0] > 0 else 0
        U = Yt[:keep].T @ np.diag(1 / s[:keep]) @ X[:, :keep].T
        if DebugMode:
            print(f'C {C.shape}, W {W.shape}, U {U.shape}, R {R.shape}')
        return C @ U @ R
    except Exception:
        return Mn


def PseudoInverse(A, tol=1e-10):
    '''
    Moore-Penrose pseudo-inverse with SVD: A^+ = V S^+ U^T (singular values below tol*s_max are dropped).
    '''
    A = np.asarray(A, dtype=float)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    keep = s > tol * (s[0] if len(s) else 0)
    return Vt[keep].T @ np.diag(1 / s[keep]) @ U[:, keep].T


def LeastSquares(A, b):
    '''Least-squares / minimum-norm solution of A x = b using the SVD pseudo-inverse.'''
    return PseudoInverse(A) @ np.asarray(b, dtype=float)


def LDA(X, labels, k=None):
    '''
    Fisher LDA. X is d x n (columns = samples), labels has n entries.
    Maximizes between-class over within-class scatter: eigenvectors of pinv(Sw) @ Sb.
    Returns W (d x k projection directions, k <= classes-1), Y = W^T X (k x n),
    eigenvalues, Sw, Sb.
    '''
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    d = X.shape[0]
    mu = X.mean(axis=1, keepdims=True)
    Sw = np.zeros((d, d))
    Sb = np.zeros((d, d))
    for c in classes:
        Xc = X[:, labels == c]
        mc = Xc.mean(axis=1, keepdims=True)
        Sw += (Xc - mc) @ (Xc - mc).T
        Sb += Xc.shape[1] * (mc - mu) @ (mc - mu).T
    ev, V = np.linalg.eig(PseudoInverse(Sw) @ Sb)
    order = np.argsort(-ev.real)
    ev, V = ev.real[order], V.real[:, order]
    k = (len(classes) - 1) if k is None else k
    W = V[:, :k]
    W = W / np.linalg.norm(W, axis=0, keepdims=True)
    return W, W.T @ X, ev, Sw, Sb


# ============================================================ graphs
def AdjFromEdges(edges, nodes):
    '''
    Weighted adjacency matrix of an undirected graph.
    edges: list of (a, b) or (a, b, w); nodes: list of node names.
    Returns A (symmetric) and the name -> index dictionary.
    '''
    idx = {c: i for i, c in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)))
    for e in edges:
        a, b = e[0], e[1]
        w = e[2] if len(e) > 2 else 1.0
        A[idx[a], idx[b]] = A[idx[b], idx[a]] = w
    return A, idx


def Laplacian(A, normalized=False):
    '''
    Graph Laplacian L = D - A (D = diagonal of row sums).
    normalized=True gives L_sym = I - D^-1/2 A D^-1/2.
    '''
    A = np.asarray(A, dtype=float)
    deg = A.sum(axis=1)
    L = np.diag(deg) - A
    if normalized:
        dinv = np.where(deg > 0, 1 / np.sqrt(np.maximum(deg, 1e-300)), 0)
        L = np.eye(len(A)) - dinv[:, None] * A * dinv[None, :]
    return L


def CountComponents(L, tol=1e-9):
    '''Number of (near) zero eigenvalues of L = number of connected sub-graphs.'''
    ev = np.linalg.eigvalsh(np.asarray(L, dtype=float))
    return int(np.sum(ev < tol * max(1.0, ev.max())))


def Fiedler(L):
    '''
    Fiedler vector (eigenvector of the 2nd smallest eigenvalue of L) and the two groups by sign.
    Returns f, group (boolean array: True = f > 0), all eigenvalues (ascending).
    '''
    ev, V = np.linalg.eigh(np.asarray(L, dtype=float))
    f = V[:, 1]
    return f, f > 0, ev


def CutEdges(edges, idx, group):
    '''Edges whose two ends fall into different groups (the ones to cut).'''
    return [e for e in edges if group[idx[e[0]]] != group[idx[e[1]]]]


def PairDist2(X):
    '''n x n matrix of squared distances between the columns of X.'''
    X = np.asarray(X, dtype=float)
    sq = np.sum(X**2, axis=0)
    return np.maximum(sq[:, None] + sq[None, :] - 2 * X.T @ X, 0)


def SimilarityGraph(X, sigma=None, eps=None, knn=None):
    '''
    Adjacency matrix from points (columns of X). Choose ONE:
        sigma: Gaussian weights exp(-d^2 / (2 sigma^2))
        eps  : 1 if distance < eps
        knn  : 1 if one is among the k nearest neighbours of the other (symmetrized)
    Default: sigma = median nearest-neighbour distance * 2.
    '''
    D2 = PairDist2(X)
    n = D2.shape[0]
    if eps is not None:
        A = (D2 < eps**2).astype(float)
    elif knn is not None:
        order = np.argsort(D2, axis=1)[:, 1:knn + 1]
        A = np.zeros((n, n))
        A[np.repeat(np.arange(n), knn), order.ravel()] = 1
        A = np.maximum(A, A.T)
    else:
        if sigma is None:
            Dt = D2.copy()
            np.fill_diagonal(Dt, np.inf)
            sigma = 2 * np.median(np.sqrt(Dt.min(axis=1)))
        A = np.exp(-D2 / (2 * sigma**2))
    np.fill_diagonal(A, 0)
    return A


def KMeans536(X, K, iters=100, n_init=10):
    '''
    k-means written by hand (several random starts, the lowest total distance wins).
    X is d x n. Returns labels (n,), centers (d x K), inertia.
    '''
    X = np.asarray(X, dtype=float)
    best = None
    for _ in range(n_init):
        Cn = X[:, np.random.choice(X.shape[1], K, replace=False)]
        for _ in range(iters):
            D2 = np.sum((X[:, :, None] - Cn[:, None, :])**2, axis=0)
            lab = np.argmin(D2, axis=1)
            newC = np.stack([X[:, lab == k].mean(axis=1) if np.any(lab == k) else Cn[:, k]
                             for k in range(K)], axis=1)
            if np.allclose(newC, Cn):
                break
            Cn = newC
        inertia = np.sum((X - Cn[:, lab])**2)
        if best is None or inertia < best[2]:
            best = (lab, Cn, inertia)
    return best


def SpectralClustering(X, K=None, A=None, **graph_kw):
    '''
    Spectral clustering. Give points X (d x n) or a ready adjacency A (n x n).
    Graph: SimilarityGraph(X, **graph_kw); default is a 10-nearest-neighbour graph.
    Uses the normalized Laplacian; the K smallest eigenvectors (rows normalized) go to k-means.
    K = None: the number of clusters is the largest relative jump ev[k] / ev[k-1]
    among the smallest eigenvalues (near-zero ones are floored at 1e-6).
    Returns labels, K, eigenvalues of L (ascending).
    '''
    if A is None:
        if not graph_kw:
            graph_kw = {'knn': min(10, max(1, np.asarray(X).shape[1] - 1))}
        A = SimilarityGraph(X, **graph_kw)
    L = Laplacian(A, normalized=True)
    ev, V = np.linalg.eigh(L)
    if K is None:
        e = ev[:min(len(ev), 16)]
        K = int(np.argmax(e[1:] / np.maximum(e[:-1], 1e-6))) + 1
    E = V[:, :K]
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-300)
    lab, _, _ = KMeans536(E.T, K)
    return lab, K, ev


def ConnectedGroups(A):
    '''
    Connected components of a graph by breadth-first search (no eigenvalues).
    Returns labels (n,) and the number of groups.
    '''
    A = np.asarray(A) > 0
    n = A.shape[0]
    lab = -np.ones(n, dtype=int)
    g = 0
    for s in range(n):
        if lab[s] >= 0:
            continue
        stack = [s]
        lab[s] = g
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(A[i] & (lab < 0)):
                lab[j] = g
                stack.append(j)
        g += 1
    return lab, g


# ============================================================ letters in strings
def SortPoints(M, K=-1, gap_factor=2.5):
    '''
    Clusters the letters of a (rotated, scaled, noisy, shuffled) text and sorts the columns.
    Steps: zero mean -> rotate with U^T (x = reading direction) -> sort by x ->
           cut at the K-1 largest gaps (K given) or at gaps > gap_factor * point spacing (K = -1).
    Returns Ms (columns sorted letter by letter) and MsNum (points per letter).
    The text may come out reversed / mirrored, as the assignment allows.
    '''
    try:
        M = np.asarray(M, dtype=float)[:2, :]
        Mz, _ = ZeroMean(M)
        U, S, Vt = np.linalg.svd(Mz, full_matrices=False)
        P = U.T @ Mz
        order = np.argsort(P[0])
        x = P[0, order]
        g = np.diff(x)
        if K is not None and K > 1:
            cuts = np.sort(np.argsort(g)[len(g) - (K - 1):])
        elif K == 1:
            cuts = np.array([], dtype=int)
        else:
            D2 = PairDist2(P)
            np.fill_diagonal(D2, np.inf)
            step = np.median(np.sqrt(D2.min(axis=1)))
            cuts = np.flatnonzero(g > gap_factor * step)
        bounds = np.concatenate([[0], cuts + 1, [len(x)]])
        return M[:, order], np.diff(bounds).astype(int).tolist()
    except Exception:
        return M, [M.shape[1]]


def ColorizeChars(M, Mnum=None, Title='', figSize=(9, 3)):
    '''Plots 2 x n points; consecutive groups of sizes Mnum get different colors.'''
    import matplotlib.pyplot as plt
    M = np.asarray(M, dtype=float)
    fig, ax = plt.subplots(figsize=figSize)
    if not Mnum:
        ax.plot(M[0], M[1], '*', ms=3)
    else:
        ix = np.concatenate([[0], np.cumsum(Mnum)])
        for i in range(len(Mnum)):
            ax.plot(M[0, ix[i]:ix[i + 1]], M[1, ix[i]:ix[i + 1]], '*', ms=3)
    ax.set_aspect('equal', adjustable='datalim')
    ax.set_title(Title)
    plt.show()


# ============================================================ lines, planes, RANSAC, rooms
def FitLine(P):
    '''
    Total-least-squares line through 2D points P (2 x n) with SVD.
    Returns direction u (unit), point c on the line (2 x 1), normal nrm.
    '''
    Pz, c = ZeroMean(P)
    U, S, Vt = np.linalg.svd(Pz, full_matrices=False)
    return U[:, 0], c, U[:, 1]


def FitPlane(P):
    '''
    Plane through 3D points P (3 x n) with SVD: normal = left singular vector of the smallest
    singular value of the centered points. Returns normal n (unit), point c (3 x 1), singular values.
    Point-to-plane distance: abs(n @ (p - c)).
    '''
    Pz, c = ZeroMean(P)
    U, S, Vt = np.linalg.svd(Pz, full_matrices=False)
    return U[:, -1], c, S


def RansacLine(P, thr, iters=300):
    '''
    RANSAC line in 2D: 2 random points -> line, count inliers (distance < thr), keep the best,
    refit on all inliers with SVD. Returns inlier mask, direction, point on the line.
    '''
    P = np.asarray(P, dtype=float)
    best = None
    for _ in range(iters):
        i, j = np.random.choice(P.shape[1], 2, replace=False)
        t = P[:, j] - P[:, i]
        if np.linalg.norm(t) < 1e-12:
            continue
        nrm = np.array([-t[1], t[0]]) / np.linalg.norm(t)
        inl = np.abs(nrm @ (P - P[:, [i]])) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    u, c, nrm = FitLine(P[:, best])
    inl = np.abs(nrm @ (P - c)) < thr
    return inl, u, c


def RansacPlane(P, thr, iters=300):
    '''
    RANSAC plane in 3D: 3 random points -> plane (cross product), count inliers
    (distance < thr), keep the best, refit on all inliers with SVD.
    Returns inlier mask, normal, point on the plane.
    '''
    P = np.asarray(P, dtype=float)
    best, best_count = None, -1
    for _ in range(iters):
        i = np.random.choice(P.shape[1], 3, replace=False)
        nv = np.cross(P[:, i[1]] - P[:, i[0]], P[:, i[2]] - P[:, i[0]])
        if np.linalg.norm(nv) < 1e-12:
            continue
        nv = nv / np.linalg.norm(nv)
        inl = np.abs(nv @ (P - P[:, [i[0]]])) < thr
        if inl.sum() > best_count:
            best, best_count = inl, inl.sum()
    nv, c, _ = FitPlane(P[:, best])
    inl = np.abs(nv @ (P - c)) < thr
    return inl, nv, c


def _auto_threshold(Room, frac=0.02):
    '''
    Default RANSAC distance threshold: frac (2%) of the room height, where the height is the
    2-98 percentile range of the points along the thinnest principal direction
    (percentiles make it robust to outliers). Pass thr yourself if the noise is large.
    '''
    Pz, _ = ZeroMean(np.asarray(Room, dtype=float))
    U, S, Vt = np.linalg.svd(Pz, full_matrices=False)
    lo, hi = np.percentile(U[:, -1] @ Pz, [2, 98])
    return max(frac * (hi - lo), 1e-9)


def ExtractPlanes(Room, thr=None, min_frac=0.03, iters=400):
    '''
    Repeated RANSAC: finds the biggest plane, removes its points, repeats until the next
    plane has fewer than min_frac of all points. thr = None picks it from the data
    (see _auto_threshold). Returns a list of (points 3 x m, normal, point on plane)
    and the leftover outliers (3 x q).
    '''
    Room = np.asarray(Room, dtype=float)
    if thr is None:
        thr = _auto_threshold(Room)
    P, planes = Room.copy(), []
    while P.shape[1] >= 3:
        inl, nv, c = RansacPlane(P, thr, iters)
        if inl.sum() < min_frac * Room.shape[1]:
            break
        planes.append((P[:, inl], nv, c))
        P = P[:, ~inl]
    return planes, P


def _vertical(planes):
    '''
    Finds the room's vertical direction from the plane normals (works for rotated rooms).
    Candidate: a normal perpendicular to every non-parallel plane. Among candidates, the one
    perpendicular to the most planes wins; ties go to the smallest gap to a parallel plane
    (floor-ceiling distance = room height is much smaller than the room width).
    '''
    N = [p[1] for p in planes]
    best, best_key = np.array([0, 0, 1.0]), None
    for i, n in enumerate(N):
        rest = [m for j, m in enumerate(N) if j != i and abs(n @ m) <= 0.9]
        if not rest or max(abs(n @ m) for m in rest) > 0.2:
            continue
        seps = [abs(n @ (planes[j][2] - planes[i][2]).ravel())
                for j, m in enumerate(N) if j != i and abs(n @ m) > 0.9]
        key = (-len(rest), min(seps) if seps else np.inf)
        if best_key is None or key < best_key:
            best, best_key = n, key
    return best / np.linalg.norm(best)


def RoomEval(Room=None, thr=None):
    '''
    Takes a 3 x N room point cloud and returns
        Walls     : list of 3 x M matrices
        TopBottom : list (up to 2) of 3 x M matrices
        Outliers  : 3 x M matrix
        Volume, SurfaceArea (prism room: floor polygon x height)
    Works for rotated rooms: the vertical is the normal that is perpendicular to every
    non-parallel plane and whose parallel partner is closest (the room height).
    '''
    try:
        if Room is None:
            return [], [], [], -1, -1
        Room = np.asarray(Room, dtype=float)
        if thr is not None:
            planes, Outliers = ExtractPlanes(Room, thr)
        else:
            # try growing thresholds; a too small one splits one noisy plane into
            # several parallel planes very close to each other -> reject and grow
            Pz, _ = ZeroMean(Room)
            U, S, Vt = np.linalg.svd(Pz, full_matrices=False)
            lo, hi = np.percentile(U[:, -1] @ Pz, [2, 98])
            height = hi - lo
            for factor in [1, 1.5, 2.5, 4, 6]:
                planes, Outliers = ExtractPlanes(Room, factor * _auto_threshold(Room))
                split = any(abs(planes[i][1] @ planes[j][1]) > 0.98 and
                            abs(planes[i][1] @ (planes[j][2] - planes[i][2]).ravel()) < 0.2 * height
                            for i in range(len(planes)) for j in range(i + 1, len(planes)))
                if not split:
                    break
        if len(planes) == 0:
            return [], [], Room, -1, -1
        v = _vertical(planes)
        Walls = [p for p in planes if abs(p[1] @ v) < 0.5]
        TB = [p for p in planes if abs(p[1] @ v) >= 0.5]

        e1 = np.cross(v, [1.0, 0, 0])
        if np.linalg.norm(e1) < 1e-6:
            e1 = np.cross(v, [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(v, e1)
        B2 = np.vstack([e1, e2])                           # 2 x 3: floor-plane coordinates

        if len(TB) >= 2:
            h = abs(v @ (TB[0][2] - TB[1][2]).ravel())
        else:
            h = np.ptp(v @ np.hstack([w[0] for w in Walls])) if Walls else -1

        lines = []
        for w in Walls:
            n2 = B2 @ w[1]
            n2 = n2 / np.linalg.norm(n2)
            lines.append((n2, (B2 @ w[2]).ravel()))
        if len(lines) >= 3:
            ctr = np.mean([L[1] for L in lines], axis=0)
            lines.sort(key=lambda L: np.arctan2(L[1][1] - ctr[1], L[1][0] - ctr[0]))
            corners = []
            for i in range(len(lines)):
                n1, c1 = lines[i]
                n2, c2 = lines[(i + 1) % len(lines)]
                corners.append(np.linalg.solve(np.vstack([n1, n2]), [n1 @ c1, n2 @ c2]))
            C = np.array(corners).T
            area = 0.5 * abs(np.sum(C[0] * np.roll(C[1], -1) - C[1] * np.roll(C[0], -1)))
            perim = np.sum(np.linalg.norm(C - np.roll(C, -1, axis=1), axis=0))
            Volume, SurfaceArea = area * h, 2 * area + perim * h
        else:
            Volume, SurfaceArea = -1, -1
        return [w[0] for w in Walls], [t[0] for t in TB], Outliers, Volume, SurfaceArea
    except Exception:
        return [], [], np.zeros((3, 0)), -1, -1


# ============================================================ data loading / plotting helpers
def LoadNpy(url, fname=None):
    '''
    Downloads a .npy file from a URL (e.g. github raw link) and loads it.
    Example: M = LoadNpy('https://github.com/bugrakoku/data4all/raw/refs/heads/main/test03.npy')
    github.com/.../raw/... links are converted to raw.githubusercontent.com automatically.
    '''
    import os
    import urllib.request
    u = url
    if 'github.com' in u and '/raw/' in u:
        u = u.replace('https://github.com/', 'https://raw.githubusercontent.com/')
        u = u.replace('/raw/refs/heads/', '/').replace('/raw/', '/')
    fname = fname or os.path.basename(url)
    try:
        urllib.request.urlretrieve(u, fname)
    except Exception:
        urllib.request.urlretrieve(url, fname)
    return np.load(fname, allow_pickle=True)


def Plot2D(M, title='', Mnum=None, ax=None, ms=3, equal=True):
    '''Scatter of the first two rows of M; Mnum (list of group sizes) colors consecutive groups.'''
    import matplotlib.pyplot as plt
    M = np.asarray(M, dtype=float)
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(9, 4))
    if Mnum:
        ix = np.concatenate([[0], np.cumsum(Mnum)])
        for i in range(len(Mnum)):
            ax.plot(M[0, ix[i]:ix[i + 1]], M[1, ix[i]:ix[i + 1]], '.', ms=ms)
    else:
        ax.plot(M[0], M[1], '.', ms=ms)
    if equal:
        ax.set_aspect('equal', adjustable='datalim')
    ax.set_title(title)
    ax.grid(True)
    if own:
        plt.show()
    return ax


def Plot3D(M, title='', Mnum=None, equal=True):
    '''Plotly 3D scatter of the first three rows of M with true (equal) axis scaling.'''
    import plotly.graph_objects as go
    M = np.asarray(M, dtype=float)
    if M.shape[0] < 3:
        M = np.vstack([M, np.zeros((3 - M.shape[0], M.shape[1]))])
    traces = []
    sizes = Mnum if Mnum else [M.shape[1]]
    ix = np.concatenate([[0], np.cumsum(sizes)])
    for i in range(len(sizes)):
        P = M[:, ix[i]:ix[i + 1]]
        traces.append(go.Scatter3d(x=P[0], y=P[1], z=P[2], mode='markers', marker=dict(size=2), name=str(i)))
    fig = go.Figure(data=traces)
    fig.update_layout(title=title, scene=dict(aspectmode='data' if equal else 'auto'))
    fig.show()


def PlotSV(M_or_s, title='singular values', log=True):
    '''Plots singular values (pass a matrix or the singular values themselves).'''
    import matplotlib.pyplot as plt
    s = np.asarray(M_or_s, dtype=float)
    if s.ndim == 2:
        s = np.linalg.svd(s, compute_uv=False)
    plt.figure(figsize=(8, 3))
    (plt.semilogy if log else plt.plot)(np.arange(1, len(s) + 1), s + (1e-300 if log else 0), 'o-', ms=4)
    plt.xlabel('index (1-based)')
    plt.title(title)
    plt.grid(True)
    plt.show()
    return s


# ============================================================ Week 3-4: vectors, bases, spaces
def ChangeOfBasis(B, v):
    '''
    Coordinates c of v (or of every column of a matrix v) with respect to the basis in the
    columns of B, i.e. solves B c = v. Least-squares if B is not square (e.g. orth basis).
    '''
    B = np.asarray(B, dtype=float)
    v = np.asarray(v, dtype=float)
    if B.shape[0] == B.shape[1] and abs(np.linalg.det(B)) > 1e-12:
        return np.linalg.solve(B, v)
    return PseudoInverse(B) @ v


def SolveInfo(A, b):
    '''
    Rouche-Capelli analysis of A x = b:
        rank(A) == rank([A|b]) == n -> 'unique'
        rank(A) == rank([A|b]) <  n -> 'infinite' (n - rank free parameters)
        rank(A) <  rank([A|b])      -> 'none'
    Returns a dict with ranks, case, a (least-squares / minimum-norm) solution and the residual.
    '''
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(A.shape[0], -1)
    rA = np.linalg.matrix_rank(A)
    rAb = np.linalg.matrix_rank(np.hstack([A, b]))
    n = A.shape[1]
    case = 'none' if rA < rAb else ('unique' if rA == n else 'infinite')
    x = PseudoInverse(A) @ b
    return {'rank(A)': rA, 'rank([A|b])': rAb, 'unknowns': n, 'case': case,
            'free parameters': n - rA if case == 'infinite' else 0,
            'x (pinv)': x.ravel() if x.shape[1] == 1 else x,
            'residual ||Ax-b||': float(np.linalg.norm(A @ x - b))}


def SingularValuesOfSymbolic(f, values):
    '''
    Helper for "for which a is the matrix singular?" questions: f(a) returns the matrix.
    Returns [(a, det, rank)] for each a in values.
    '''
    out = []
    for a in values:
        M = np.asarray(f(a), dtype=float)
        out.append((a, float(np.linalg.det(M)) if M.shape[0] == M.shape[1] else None, np.linalg.matrix_rank(M)))
    return out


def Spaces(M, tol=None):
    '''
    The four fundamental subspaces of M (m x n):
        rank r, dim C(M) = dim R(M) = r, dim N(M) = n - r, dim N(M^T) = m - r
        orthonormal bases: col (m x r), row (n x r), null (n x (n-r)), left_null (m x (m-r))
    Facts: N(M) is orthogonal to R(M); N(M^T) is orthogonal to C(M).
    '''
    M = np.asarray(M, dtype=float)
    m, n = M.shape
    U, s, Vt = np.linalg.svd(M, full_matrices=True)
    if tol is None:
        tol = max(m, n) * np.finfo(float).eps * (s[0] if len(s) else 0)
    r = int(np.sum(s > tol))
    return {'shape': (m, n), 'rank': r, 'dim C(M)': r, 'dim R(M)': r,
            'dim N(M)': n - r, 'dim N(M^T)': m - r,
            'col': U[:, :r], 'row': Vt[:r].T, 'null': Vt[r:].T, 'left_null': U[:, r:]}


def ProjMatrix(A):
    '''
    Orthogonal projection matrix onto the column space of A: P = A (A^T A)^-1 A^T
    (pseudo-inverse used, so dependent columns are fine). P^2 = P, P^T = P.
    For a single vector b: P = b b^T / (b^T b).
    '''
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    return A @ PseudoInverse(A.T @ A) @ A.T


def ProjectOnto(M, A):
    '''
    Projects the columns of M onto span(columns of A).
    Returns: projected points P M (same space), coordinates w.r.t. the columns of A
    ((A^T A)^-1 A^T M), and the orthogonal residual M - P M.
    '''
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    M = np.asarray(M, dtype=float)
    P = ProjMatrix(A)
    return P @ M, PseudoInverse(A.T @ A) @ A.T @ M, M - P @ M


def Reflect(M, A):
    '''Reflection of the columns of M across span(A): (2P - I) M.'''
    P = ProjMatrix(A)
    return (2 * P - np.eye(P.shape[0])) @ np.asarray(M, dtype=float)


def QRBasis(D):
    '''
    Economy QR of D: D = Q R, Q orthonormal basis of the column space (if D has full column
    rank), R upper triangular = coordinates of the columns of D w.r.t. Q.
    '''
    Q, R = np.linalg.qr(np.asarray(D, dtype=float))
    return Q, R


def IsOrthonormal(Q, tol=1e-9):
    '''True if Q^T Q = I (orthonormal columns). For square Q this also means Q^T = Q^-1.'''
    Q = np.asarray(Q, dtype=float)
    return bool(np.allclose(Q.T @ Q, np.eye(Q.shape[1]), atol=tol))


def OuterSum(M, N):
    '''
    M N as a sum of outer products: returns the list [m_i n_i^T] (each rank-1) and their sum.
    '''
    M = np.asarray(M, dtype=float)
    N = np.asarray(N, dtype=float)
    terms = [np.outer(M[:, i], N[i, :]) for i in range(M.shape[1])]
    return terms, sum(terms)


def Norms(v):
    '''
    Vector norms: l0 (number of NON-zero entries, the usual definition), l1, l2, l_inf.
    (Slide note: the course calls l0 the count of zeros/sparsity; both counts are returned.)
    '''
    v = np.asarray(v, dtype=float).ravel()
    return {'l0 (non-zeros)': int(np.count_nonzero(v)), 'zeros': int(v.size - np.count_nonzero(v)),
            'l1': float(np.sum(np.abs(v))), 'l2': float(np.linalg.norm(v)),
            'l2^2': float(v @ v), 'linf': float(np.max(np.abs(v))) if v.size else 0.0}


def CompareNorms(vectors, pairs):
    '''
    Compares norms of named vectors, e.g.
        CompareNorms({'a': [1,2], 'b': [3,4]}, [('a','l1','b','l2'), ('b','l2','a','l2^2')])
    Each pair is (name1, norm1, name2, norm2) with norm in {'l1','l2','l2^2','linf','l0'};
    vectors of different lengths can still be compared (numbers). Returns lines like '||a||_l1 = ||b||_l2'.
    '''
    out = []
    for n1, k1, n2, k2 in pairs:
        key = lambda k: 'l0 (non-zeros)' if k == 'l0' else k
        x = Norms(vectors[n1])[key(k1)]
        y = Norms(vectors[n2])[key(k2)]
        rel = '=' if np.isclose(x, y) else ('>' if x > y else '<')
        out.append(f'||{n1}||_{k1} = {x:.4g} {rel} {y:.4g} = ||{n2}||_{k2}')
    return out


def MatNorms(M):
    '''
    Matrix norms: induced 1 (max column abs sum), induced 2 = spectral (sigma_1),
    induced inf (max row abs sum), Frobenius (sqrt(sum sigma^2)), nuclear (sum sigma),
    max (largest |element|), condition number sigma_max / sigma_min.
    '''
    M = np.asarray(M, dtype=float)
    s = np.linalg.svd(M, compute_uv=False)
    return {'induced 1': float(np.linalg.norm(M, 1)), 'spectral (2)': float(s[0]),
            'induced inf': float(np.linalg.norm(M, np.inf)), 'frobenius': float(np.linalg.norm(M)),
            'nuclear': float(np.sum(s)), 'max': float(np.max(np.abs(M))),
            'cond (s_max/s_min)': float(s[0] / s[-1]) if s[-1] > 0 else np.inf}


# ============================================================ Week 4: subspaces
def Basis(A, tol=None):
    '''Orthonormal basis of the column space of A (via SVD), shape d x rank.'''
    A = np.asarray(A, dtype=float)
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    if tol is None:
        tol = max(A.shape) * np.finfo(float).eps * (s[0] if len(s) else 0)
    return U[:, s > tol]


def PrincipalAngles(A, B, tol=None):
    '''
    Principal angles between span(A) and span(B) (columns are spanning vectors).
    cos(theta_i) = singular values of Qa^T Qb. Returns angles in degrees (ascending),
    the principal vectors in span(A) (columns) and in span(B).
    theta_1 = minimal angle; number of zero angles = dim of the intersection.
    tol: absolute threshold for "zero" singular values when finding the bases.
    '''
    Qa, Qb = Basis(A, tol), Basis(B, tol)
    if Qa.shape[1] == 0 or Qb.shape[1] == 0:
        return np.array([]), Qa, Qb
    Y, c, Zt = np.linalg.svd(Qa.T @ Qb)
    c = np.clip(c, -1, 1)
    k = len(c)
    return np.degrees(np.arccos(c)), Qa @ Y[:, :k], Qb @ Zt.T[:, :k]


def RemovePrincipalDirection(A, B):
    '''
    Course procedure (Week 5 quiz): take the first (smallest) principal angle between S_A and S_B,
    project the points of A onto the part of S_A perpendicular to its principal vector, same for B,
    and report rank([A B]). Call repeatedly to follow "repeat STEP-1".
    Returns updated A, B, rank([A B]) (None for the rank if one subspace is already empty,
    i.e. no principal angle exists -> "cannot be determined").
    '''
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    scale = max(1.0, np.abs(np.hstack([A, B])).max())
    tol = 1e-8 * scale * max(A.shape[1], B.shape[1])
    ang, va, vb = PrincipalAngles(A, B, tol)
    if len(ang) == 0:
        return A, B, None
    pa, pb = va[:, [0]], vb[:, [0]]
    A2 = A - pa @ (pa.T @ A)
    B2 = B - pb @ (pb.T @ B)
    return A2, B2, int(np.linalg.matrix_rank(np.hstack([A2, B2]), tol=tol))


def SubspaceRelation(*mats, ambient=None):
    '''
    Relations between subspaces given by spanning matrices (columns), e.g. SubspaceRelation(P, Q, R).
    Course definitions:
        independent  : dim(S1 + ... + Sk) = dim S1 + ... + dim Sk  (all intersect only at 0, jointly)
        disjoint     : every PAIR intersects only at 0 (pairwise independent)
        complementary: independent AND the sum fills the ambient space
        orthogonal   : every vector of one is perpendicular to every vector of the other (pairs)
    Also returns dims, dim of the sum, pairwise intersection dims, minimal angle and gap for 2 subspaces.
    '''
    Bs = [Basis(M) for M in mats]
    d = ambient or Bs[0].shape[0]
    dims = [B.shape[1] for B in Bs]
    dim_sum = int(np.linalg.matrix_rank(np.hstack(Bs))) if Bs else 0
    pair_int = {}
    for i in range(len(Bs)):
        for j in range(i + 1, len(Bs)):
            pair_int[(i, j)] = dims[i] + dims[j] - int(np.linalg.matrix_rank(np.hstack([Bs[i], Bs[j]])))
    independent = dim_sum == sum(dims)
    disjoint = all(v == 0 for v in pair_int.values())
    orth = all(np.allclose(Bs[i].T @ Bs[j], 0, atol=1e-9) for i in range(len(Bs)) for j in range(i + 1, len(Bs)))
    out = {'dims': dims, 'dim of sum': dim_sum, 'pairwise intersection dims': pair_int,
           'independent': independent, 'disjoint': disjoint,
           'complementary': independent and dim_sum == d, 'orthogonal': orth}
    if len(Bs) == 2:
        ang, _, _ = PrincipalAngles(Bs[0], Bs[1])
        out['principal angles (deg)'] = np.round(ang, 4)
        out['minimal angle (deg)'] = float(ang[0]) if len(ang) else None
        out['gap ||P1-P2||_2'] = float(np.linalg.norm(ProjMatrix(Bs[0]) - ProjMatrix(Bs[1]), 2))
    return out


def Intersection(A, B):
    '''Orthonormal basis of span(A) intersected with span(B) (principal angles equal to 0).'''
    ang, va, vb = PrincipalAngles(A, B)
    keep = ang < 1e-6
    return va[:, keep]


def RandomRankMatrix(m, n, r):
    '''Random m x n matrix of rank r (for testing rank claims numerically).'''
    return np.random.randn(m, r) @ np.random.randn(r, n)


def RankProductBounds(rA, rB, k):
    '''
    For A (m x k) and B (k x n): Sylvester bounds
        max(0, rA + rB - k) <= rank(AB) <= min(rA, rB)
    If the two bounds are equal the rank is determined, otherwise "cannot be determined".
    '''
    lo, hi = max(0, rA + rB - k), min(rA, rB)
    return {'min': lo, 'max': hi, 'determined': lo == hi}


def RankProductSim(m, k, n, rA, rB, trials=2000):
    '''
    Empirically finds which values rank(A B) can take for A (m x k, rank rA), B (k x n, rank rB),
    using random matrices and adversarial alignments. Returns the set of observed ranks.
    '''
    seen = set()
    for t in range(trials):
        A = RandomRankMatrix(m, k, rA)
        if t % 2 == 0:
            B = RandomRankMatrix(k, n, rB)
        else:
            # make B's column space overlap A's null space as much as possible
            N = Spaces(A)['null']
            q = np.random.randint(0, min(rB, N.shape[1]) + 1) if N.shape[1] else 0
            cols = [N[:, :q]] if q else []
            rest = rB - q
            if rest:
                cols.append(np.random.randn(k, rest))
            Bb = np.hstack(cols) if cols else np.zeros((k, 0))
            B = Bb @ np.random.randn(Bb.shape[1], n) if Bb.shape[1] else np.zeros((k, n))
        tol = 1e-9 * max(1.0, np.linalg.norm(A, 2) * np.linalg.norm(B, 2))
        seen.add(int(np.linalg.matrix_rank(A @ B, tol=tol)))
    return sorted(seen)


# ============================================================ Week 5: SVD facts
def SVDInfo(M, k=None):
    '''
    Economy SVD summary: shapes, singular values, rank, sigma_i^2 vs eigenvalues of M^T M,
    energy ratio of the first k values, rank-k errors (Frobenius / spectral / nuclear).
    '''
    M = np.asarray(M, dtype=float)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    r = int(np.sum(s > max(M.shape) * np.finfo(float).eps * (s[0] if len(s) else 0)))
    info = {'U': U.shape, 'S': s.shape, 'Vt': Vt.shape, 'singular values': s, 'rank': r,
            'eig(M^T M) = s^2': s**2, 'energy cumulative': np.cumsum(s**2) / max(np.sum(s**2), 1e-300)}
    if k is not None:
        info[f'rank-{k} error frobenius'] = float(np.sqrt(np.sum(s[k:]**2)))
        info[f'rank-{k} error spectral'] = float(s[k]) if k < len(s) else 0.0
        info[f'rank-{k} error nuclear'] = float(np.sum(s[k:]))
    return info


def EnergyRank(s, keep=0.9):
    '''Rule of thumb: smallest k so that the first k singular values keep `keep` of the energy sum(s^2).'''
    s = np.asarray(s, dtype=float)
    if s.ndim == 2:
        s = np.linalg.svd(s, compute_uv=False)
    e = np.cumsum(s**2) / np.sum(s**2)
    return int(np.searchsorted(e, keep) + 1)


def SVDvsEig(M):
    '''
    Compares eigen-decomposition and SVD of a square M.
    For symmetric PSD M they coincide; for symmetric M singular values = |eigenvalues|;
    in general they differ (eigenvalues alone do NOT give singular values).
    '''
    M = np.asarray(M, dtype=float)
    ev = np.linalg.eigvals(M)
    s = np.linalg.svd(M, compute_uv=False)
    return {'eigenvalues': np.sort_complex(ev)[::-1], 'singular values': s,
            'symmetric': bool(np.allclose(M, M.T)),
            'singular = |eig| ?': bool(np.allclose(np.sort(np.abs(ev)), np.sort(s)))}


def ConditionNumber(M):
    '''sigma_max / sigma_min (inf if singular). Large -> ill-conditioned.'''
    s = np.linalg.svd(np.asarray(M, dtype=float), compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else np.inf


# ============================================================ Week 6: normalization, Mahalanobis
def Normalize(X, method='z'):
    '''
    Feature scaling of every ROW (feature) of X (d x n):
        'z'      : (x - mean) / std       (zero mean, unit std)
        'minmax' : (x - min) / (max - min) in [0, 1]
        'mean'   : (x - mean) / (max - min)
    Returns the scaled matrix and the (shift, scale) used.
    '''
    X = np.asarray(X, dtype=float)
    if method == 'minmax':
        a, b = X.min(axis=1, keepdims=True), np.ptp(X, axis=1, keepdims=True)
    elif method == 'mean':
        a, b = X.mean(axis=1, keepdims=True), np.ptp(X, axis=1, keepdims=True)
    else:
        a, b = X.mean(axis=1, keepdims=True), X.std(axis=1, keepdims=True)
    b = np.where(b == 0, 1, b)
    return (X - a) / b, (a, b)


def Mahalanobis(x, X):
    '''
    Mahalanobis distance of point(s) x (d or d x m) to the cluster X (d x n):
    sqrt((x - mu)^T Sigma^-1 (x - mu)) with the cluster mean and covariance.
    '''
    X = np.asarray(X, dtype=float)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    mu = X.mean(axis=1, keepdims=True)
    Si = PseudoInverse(np.cov(X))
    D = x - mu
    return np.sqrt(np.einsum('ij,ik,kj->j', D, Si, D))


def CircleInHighD(n=100, d=50, r=1.0, noise=0.0, center=False):
    '''n points on a circle (radius r) embedded in R^d with a random orthonormal basis (Week 6 exercise).'''
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    C = r * np.vstack([np.cos(t), np.sin(t)])
    B = orth(np.random.randn(d, 2))
    M = B @ C
    if center:
        M = M + np.random.randn(d, 1)
    return M + noise * np.random.randn(d, n)


def PlanePoints(N=100, v1=None, v2=None, noise=0.0, spread=10.0):
    '''N random points on the plane spanned by v1, v2 in 3D (random if not given), plus noise (Week 3).'''
    v1 = np.random.randn(3) if v1 is None else np.asarray(v1, dtype=float)
    v2 = np.random.randn(3) if v2 is None else np.asarray(v2, dtype=float)
    coef = (np.random.rand(2, N) - 0.5) * spread
    return np.column_stack([v1, v2]) @ coef + noise * np.random.randn(3, N)


# ============================================================ Week 6: CUR (exact / missing data)
def CURExact(M, cols=None, rows=None, r=None):
    '''
    Lossless CUR for a low-rank M (Week 6): C = r columns, R = r rows, W = intersection,
    M = C W^-1 R  (pseudo-inverse used). If cols / rows are not given, the first r
    independent columns / rows are chosen (r = rank(M) if not given).
    Returns M_hat, C, W, R, cols, rows.
    '''
    M = np.asarray(M, dtype=float)
    r = r or np.linalg.matrix_rank(M)
    if cols is None:
        cols = _independent(M, r)
    if rows is None:
        rows = _independent(M.T, r)
    C, R, W = M[:, cols], M[rows, :], M[np.ix_(rows, cols)]
    return C @ PseudoInverse(W) @ R, C, W, R, list(cols), list(rows)


def _independent(M, r):
    '''Indices of the first r linearly independent columns of M (greedy).'''
    idx = []
    for j in range(M.shape[1]):
        if np.linalg.matrix_rank(M[:, idx + [j]]) > len(idx):
            idx.append(j)
        if len(idx) == r:
            break
    return idx


def CURFill(M, missing, r):
    '''
    Fills missing entries of a rank-r matrix with CUR (Week 8 quiz: failed sensor).
    missing: boolean mask (True = unknown) or list of (i, j).
    Picks r complete rows and r complete columns whose intersection W is invertible,
    then estimates every entry as C W^-1 R and replaces only the missing ones.
    Returns the filled matrix, the full estimate, chosen rows, chosen columns.
    '''
    M = np.asarray(M, dtype=float).copy()
    mask = np.zeros(M.shape, dtype=bool)
    if isinstance(missing, np.ndarray) and missing.dtype == bool:
        mask = missing
    else:
        for i, j in missing:
            mask[i, j] = True
    good_rows = [i for i in range(M.shape[0]) if not mask[i].any()]
    good_cols = [j for j in range(M.shape[1]) if not mask[:, j].any()]
    rows = _independent(M[np.ix_(good_rows, good_cols)].T, r)
    rows = [good_rows[i] for i in rows]
    cols = _independent(M[np.ix_(rows, good_cols)], r)
    cols = [good_cols[j] for j in cols]
    C = M[:, cols]           # may contain missing rows -> those rows come from the R side
    R = M[rows, :]
    W = M[np.ix_(rows, cols)]
    Wi = PseudoInverse(W)
    est = np.zeros_like(M)
    for i in range(M.shape[0]):
        # row i = (coefficients of row i on the chosen columns) W^-1 R, using only known columns
        known = [j for j in cols if not mask[i, j]]
        if len(known) == len(cols):
            est[i] = M[i, cols] @ Wi @ R
        else:
            kc = [j for j in range(M.shape[1]) if not mask[i, j]]
            coef = np.linalg.lstsq(R[:, kc].T, M[i, kc], rcond=None)[0]
            est[i] = coef @ R
    out = M.copy()
    out[mask] = est[mask]
    return out, est, rows, cols


# ============================================================ Week 6-8: similarity
def Sigmoid(x, x0=0.0, k=1.0, reverse=False):
    '''
    Smooth switch: 1 / (1 + exp(-k (x - x0))). x0 moves the transition, larger k makes it faster,
    reverse=True flips it (1 for small x, 0 for large x), handy as a similarity f_s(distance).
    '''
    z = -k * (np.asarray(x, dtype=float) - x0)
    if reverse:
        z = -z
    return 1 / (1 + np.exp(np.clip(z, -500, 500)))


def SimilarityMatrix(X, method='gauss', sigma=None, x0=None, k=None):
    '''
    n x n similarity matrix of the columns of X:
        'gauss'   : exp(-d^2 / (2 sigma^2))
        'sigmoid' : reversed sigmoid of the distance (1 when close, 0 when far), switch at x0
        'cos'     : |cosine similarity| (good for subspaces through the origin)
    '''
    X = np.asarray(X, dtype=float)
    D = np.sqrt(PairDist2(X))
    if method == 'cos':
        Xn = X / np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-300)
        return np.abs(Xn.T @ Xn)
    if sigma is None:
        Dt = D.copy()
        np.fill_diagonal(Dt, np.inf)
        sigma = 2 * np.median(Dt.min(axis=1))
    if method == 'sigmoid':
        x0 = 2 * sigma if x0 is None else x0
        k = 5 / sigma if k is None else k
        return Sigmoid(D, x0, k, reverse=True)
    return np.exp(-D**2 / (2 * sigma**2))


def IdealSimilarity(counts):
    '''Ideal (block diagonal) similarity matrix for sorted data with cluster sizes `counts`.'''
    n = int(np.sum(counts))
    S = np.zeros((n, n))
    ix = np.concatenate([[0], np.cumsum(counts)])
    for i in range(len(counts)):
        S[ix[i]:ix[i + 1], ix[i]:ix[i + 1]] = 1
    return S


def SIM(M, r=None):
    '''
    Shape Interaction Matrix (Week 7-8): Q = V_r V_r^T from the SVD of M (columns = points).
    For data from independent subspaces, Q_ij = 0 when points i and j are on different subspaces.
    r = rank: numerical rank for clean data, largest singular-value gap for noisy data.
    Returns |Q| and r.
    '''
    M = np.asarray(M, dtype=float)
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if r is None:
        r = int(np.sum(s > 1e-8 * s[0]))
        if r == len(s) and len(s) > 1 and np.max(s[:-1] / np.maximum(s[1:], 1e-300)) > 5:
            r = RankGap(s)       # noisy data: cut at the largest gap
    V = Vt[:r].T
    return np.abs(V @ V.T), r


def SubspaceClustering(M, K, r=None):
    '''
    Clusters points (columns of M) that come from K subspaces through the origin
    (e.g. points on 2 lines): SIM as similarity -> spectral clustering. Returns labels.
    Reliable on clean or very low-noise data; with noise prefer RANSAC-style fitting.
    '''
    Q, _ = SIM(M, r)
    lab, _, _ = SpectralClustering(None, K=K, A=Q)
    return lab


def IncidenceMatrix(edges, nodes):
    '''
    Incidence matrix B (|E| x |V|): -1 at the start vertex, +1 at the end vertex of each edge
    (weights ignored). For an unweighted graph L = B^T B.
    '''
    idx = {c: i for i, c in enumerate(nodes)}
    B = np.zeros((len(edges), len(nodes)))
    for k, e in enumerate(edges):
        B[k, idx[e[0]]] = -1
        B[k, idx[e[1]]] = 1
    return B


def DegreeMatrix(A):
    '''Diagonal degree matrix (row sums of the adjacency / similarity matrix).'''
    return np.diag(np.asarray(A, dtype=float).sum(axis=1))


# ============================================================ Week 7-8: clustering
def KMeansTrace(X, init_centers, iters=100):
    '''
    k-means with GIVEN initial centers (d x K), returns labels, centers and the history of
    centers per iteration (for hand-tracing quiz questions).
    '''
    X = np.asarray(X, dtype=float)
    Cn = np.asarray(init_centers, dtype=float)
    hist = [Cn.copy()]
    for _ in range(iters):
        lab = np.argmin(np.sum((X[:, :, None] - Cn[:, None, :])**2, axis=0), axis=1)
        newC = np.stack([X[:, lab == k].mean(axis=1) if np.any(lab == k) else Cn[:, k]
                         for k in range(Cn.shape[1])], axis=1)
        hist.append(newC.copy())
        if np.allclose(newC, Cn):
            break
        Cn = newC
    return lab, Cn, hist


def KNN(Xtrain, ytrain, Xnew, k=3):
    '''
    k-nearest-neighbour classification: majority label of the k closest training points
    (columns). Returns predicted labels for the columns of Xnew.
    '''
    Xtrain = np.asarray(Xtrain, dtype=float)
    Xnew = np.asarray(Xnew, dtype=float)
    if Xnew.ndim == 1:
        Xnew = Xnew.reshape(-1, 1)
    ytrain = np.asarray(ytrain)
    out = []
    for j in range(Xnew.shape[1]):
        d = np.linalg.norm(Xtrain - Xnew[:, [j]], axis=0)
        nn = ytrain[np.argsort(d)[:k]]
        vals, cnt = np.unique(nn, return_counts=True)
        out.append(vals[np.argmax(cnt)])
    return np.array(out)


def Agglomerative(X, K=1, linkage='single', D=None):
    '''
    Hierarchical clustering by hand. X is d x n (or give a distance matrix D).
    linkage: 'single' (min distance), 'complete' (max), 'average', 'ward'.
    Returns labels for K clusters and the merge history:
    [(cluster_a, cluster_b, distance, size)] in the order of merging (each start point is a cluster).
    '''
    if D is None:
        D = np.sqrt(PairDist2(X))
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    clusters = {i: [i] for i in range(n)}
    history = []
    labels = None
    if K >= n:
        labels = np.arange(n)
    while len(clusters) > 1:
        keys = list(clusters)
        best = None
        for a_i in range(len(keys)):
            for b_i in range(a_i + 1, len(keys)):
                A, B = clusters[keys[a_i]], clusters[keys[b_i]]
                sub = D[np.ix_(A, B)]
                if linkage == 'single':
                    dist = sub.min()
                elif linkage == 'complete':
                    dist = sub.max()
                elif linkage == 'average':
                    dist = sub.mean()
                else:
                    if X is None:
                        raise ValueError('ward needs X')
                    Xa, Xb = np.asarray(X)[:, A], np.asarray(X)[:, B]
                    ma, mb = Xa.mean(axis=1), Xb.mean(axis=1)
                    dist = np.sqrt(2 * len(A) * len(B) / (len(A) + len(B))) * np.linalg.norm(ma - mb)
                if best is None or dist < best[2] - 1e-12:
                    best = (keys[a_i], keys[b_i], dist)
        a, b, dist = best
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]
        history.append((a, b, float(dist), len(clusters[a])))
        if len(clusters) == K:
            labels = np.zeros(n, dtype=int)
            for c, (key, mem) in enumerate(clusters.items()):
                labels[mem] = c
    if labels is None:
        labels = np.zeros(n, dtype=int)
    return labels, history


def Dendrogram(X, linkage='single', labels=None):
    '''Plots the dendrogram with scipy (same linkage names as Agglomerative). Returns the scipy linkage matrix.'''
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import linkage as _lk, dendrogram
    Z = _lk(np.asarray(X, dtype=float).T, method=linkage)
    plt.figure(figsize=(9, 4))
    dendrogram(Z, labels=labels)
    plt.title(f'dendrogram ({linkage} linkage)')
    plt.show()
    return Z


def DBSCAN536(X, R, n_min):
    '''
    DBSCAN as in the slides. X is d x n.
    core point: at least n_min neighbours within radius R (the point itself not counted).
    Clusters grow from core points through core neighbours; non-core points within R of a core
    point join that core's cluster; the rest are outliers (label -1).
    Returns labels, core mask.
    '''
    X = np.asarray(X, dtype=float)
    n = X.shape[1]
    D = np.sqrt(PairDist2(X))
    nb = (D <= R) & ~np.eye(n, dtype=bool)
    core = nb.sum(axis=1) >= n_min
    lab = -np.ones(n, dtype=int)
    c = 0
    for s in range(n):
        if not core[s] or lab[s] >= 0:
            continue
        stack = [s]
        lab[s] = c
        while stack:
            i = stack.pop()
            for j in np.flatnonzero(nb[i] & core & (lab < 0)):
                lab[j] = c
                stack.append(j)
        c += 1
    for i in np.flatnonzero(~core):
        cores = np.flatnonzero(nb[i] & core)
        if len(cores):
            lab[i] = lab[cores[np.argmin(D[i, cores])]]
    return lab, core


def MatchLabels(y_true, y_pred):
    '''Renames predicted cluster ids to best agree with the true labels (greedy). Returns renamed labels.'''
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = y_pred.copy()
    used = set()
    for p in np.unique(y_pred):
        vals, cnt = np.unique(y_true[y_pred == p], return_counts=True)
        order = np.argsort(-cnt)
        for o in order:
            if vals[o] not in used:
                out[y_pred == p] = vals[o]
                used.add(vals[o])
                break
    return out


def ConfusionMetrics(y_true, y_pred, positive=1):
    '''
    Binary confusion matrix [[TP, FN], [FP, TN]] (rows = actual yes/no, columns = predicted yes/no)
    and accuracy = (TP+TN)/total, precision = TP/(TP+FP), recall = TP/(TP+FN),
    F1 = 2 P R / (P + R).
    '''
    t = np.asarray(y_true) == positive
    p = np.asarray(y_pred) == positive
    TP, TN = int(np.sum(t & p)), int(np.sum(~t & ~p))
    FP, FN = int(np.sum(~t & p)), int(np.sum(t & ~p))
    P = TP / (TP + FP) if TP + FP else 0.0
    Rc = TP / (TP + FN) if TP + FN else 0.0
    return {'matrix [[TP,FN],[FP,TN]]': np.array([[TP, FN], [FP, TN]]),
            'accuracy': (TP + TN) / max(len(t), 1), 'precision': P, 'recall': Rc,
            'F1': 2 * P * Rc / (P + Rc) if P + Rc else 0.0}


def MetricsFromCounts(TP, FN, FP, TN):
    '''Accuracy, precision, recall, F1 from the four confusion-matrix counts.'''
    P = TP / (TP + FP) if TP + FP else 0.0
    Rc = TP / (TP + FN) if TP + FN else 0.0
    return {'accuracy': (TP + TN) / (TP + FN + FP + TN), 'precision': P, 'recall': Rc,
            'F1': 2 * P * Rc / (P + Rc) if P + Rc else 0.0}


def RansacN(p=0.99, e=0.2, s=2):
    '''Number of RANSAC trials N = log(1 - p) / log(1 - (1 - e)^s), rounded up.'''
    return int(np.ceil(np.log(1 - p) / np.log(1 - (1 - e)**s)))


def Ransac(X, s, fit, dist, thr, N=None, p=0.99, e=0.3):
    '''
    Generic RANSAC (Week 7-8): repeat N times -> sample s points, fit(Xs) -> model,
    inliers = dist(model, X) < thr; keep the model with most inliers, refit on its inliers.
    fit(X) returns any model object, dist(model, X) returns an n-vector of distances.
    Returns model, inlier mask.
    '''
    X = np.asarray(X, dtype=float)
    N = N or RansacN(p, e, s)
    best = None
    for _ in range(N):
        idx = np.random.choice(X.shape[1], s, replace=False)
        try:
            model = fit(X[:, idx])
            inl = dist(model, X) < thr
        except Exception:
            continue
        if best is None or inl.sum() > best.sum():
            best = inl
    model = fit(X[:, best])
    return model, dist(model, X) < thr


# ============================================================ Week 9: search
# Grid convention (slides): cells are (row, col), 1-based, row 1 at the top.
# Moves: 4-neighbours, counter-clockwise starting from 6 o'clock: down, right, up, left.
MOVES_CCW6 = [(1, 0), (0, 1), (-1, 0), (0, -1)]
MOVES_CW12 = [(-1, 0), (0, 1), (1, 0), (0, -1)]


def GridNeighbors(cell, cost, moves=MOVES_CCW6):
    '''Reachable neighbours of a 1-based cell on a cost grid (np.inf = unpassable).'''
    r, c = cell
    out = []
    for dr, dc in moves:
        rr, cc = r + dr, c + dc
        if 1 <= rr <= cost.shape[0] and 1 <= cc <= cost.shape[1] and np.isfinite(cost[rr - 1, cc - 1]):
            out.append((rr, cc))
    return out


def MakeGrid(rows, cols, walls=(), costs=None, default=1.0):
    '''
    Cost grid (rows x cols): entering a cell costs its value; walls (list of 1-based (r, c)) = inf.
    costs: dict {(r, c): cost} for special cells (e.g. cost 2 cells).
    '''
    G = np.full((rows, cols), float(default))
    for (r, c) in walls:
        G[r - 1, c - 1] = np.inf
    for (r, c), v in (costs or {}).items():
        G[r - 1, c - 1] = v
    return G


def GridSearch(cost, start, goal, method='bfs', h='manhattan', moves=MOVES_CCW6, limit=None):
    '''
    Search on a grid (Week 9). cost: grid from MakeGrid; start / goal: 1-based (row, col).
    method: 'bfs', 'dfs', 'dls' (depth limited, limit=L), 'iddfs', 'ucs' (uniform cost, g),
            'greedy' (h only), 'astar' (g + h).
    h: 'manhattan', 'euclid', or a function h(cell, goal).
    Ties are broken by insertion order (so the move order matters, as in the slides).
    Returns dict: path (list of cells), cost, expanded (order nodes were expanded),
    tree (child -> parent), found.
    '''
    import heapq
    from collections import deque
    cost = np.asarray(cost, dtype=float)
    if callable(h):
        hf = h
    elif h == 'euclid':
        hf = lambda a, b: float(np.hypot(a[0] - b[0], a[1] - b[1]))
    else:
        hf = lambda a, b: float(abs(a[0] - b[0]) + abs(a[1] - b[1]))
    start, goal = tuple(start), tuple(goal)

    def path_of(parent, node):
        p = [node]
        while parent.get(p[-1]) is not None:
            p.append(parent[p[-1]])
        return p[::-1]

    def path_cost(p):
        return float(sum(cost[r - 1, c - 1] for r, c in p[1:]))

    if method == 'iddfs':
        L = 0
        while L <= cost.size:
            res = GridSearch(cost, start, goal, 'dls', h, moves, L)
            if res['found']:
                res['limit'] = L
                return res
            L += 1
        return res

    parent = {start: None}
    expanded = []
    if method in ('bfs',):
        q = deque([start])
        seen = {start}
        while q:
            n = q.popleft()
            expanded.append(n)
            if n == goal:
                break
            for m in GridNeighbors(n, cost, moves):
                if m not in seen:
                    seen.add(m)
                    parent[m] = n
                    q.append(m)
    elif method == 'dls':
        # depth-limited tree search: no repeated states on the current path only
        def rec(n, depth, onpath):
            expanded.append(n)
            if n == goal:
                return True
            if depth >= limit:
                return False
            for m in GridNeighbors(n, cost, moves):
                if m not in onpath:
                    if rec(m, depth + 1, onpath | {m}):
                        parent[m] = n
                        return True
            return False
        limit = cost.size if limit is None else limit
        if rec(start, 0, {start}):
            pass
        else:
            parent = {start: None}
    elif method == 'dfs':
        stack = [(start, 0)]
        seen = set()
        while stack:
            n, depth = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            expanded.append(n)
            if n == goal:
                break
            for m in reversed(GridNeighbors(n, cost, moves)):
                if m not in seen:
                    parent[m] = n
                    stack.append((m, depth + 1))
    else:
        g = {start: 0.0}
        cnt = 0
        pri = {'ucs': lambda n: g[n], 'greedy': lambda n: hf(n, goal),
               'astar': lambda n: g[n] + hf(n, goal)}[method]
        heap = [(pri(start), cnt, start)]
        closed = set()
        while heap:
            _, _, n = heapq.heappop(heap)
            if n in closed:
                continue
            closed.add(n)
            expanded.append(n)
            if n == goal:
                break
            for m in GridNeighbors(n, cost, moves):
                ng = g[n] + cost[m[0] - 1, m[1] - 1]
                if m not in closed and (m not in g or ng < g[m]):
                    g[m] = ng
                    parent[m] = n
                    cnt += 1
                    heapq.heappush(heap, (pri(m), cnt, m))
    found = goal in expanded and (goal == start or parent.get(goal) is not None)
    path = path_of(parent, goal) if found else []
    return {'found': found, 'path': path, 'cost': path_cost(path) if found else np.inf,
            'expanded': expanded, 'tree': parent}


def ShowGrid(cost, path=(), start=None, goal=None):
    '''Prints the grid: # wall, S start, G goal, * path, numbers = cell cost.'''
    rows = []
    for r in range(cost.shape[0]):
        line = []
        for c in range(cost.shape[1]):
            cell = (r + 1, c + 1)
            if cell == tuple(start or ()):
                s = 'S'
            elif cell == tuple(goal or ()):
                s = 'G'
            elif not np.isfinite(cost[r, c]):
                s = '#'
            elif cell in set(map(tuple, path)):
                s = '*'
            else:
                s = f'{cost[r, c]:g}'
            line.append(f'{s:>3}')
        rows.append(''.join(line))
    print('\n'.join(rows))


def _graph_dict(edges, directed=False):
    G = {}
    for e in edges:
        a, b = e[0], e[1]
        w = e[2] if len(e) > 2 else 1.0
        G.setdefault(a, []).append((b, w))
        G.setdefault(b, [])
        if not directed:
            G[b].append((a, w))
    return G


def Dijkstra(edges, source, directed=False):
    '''
    Shortest paths from source (no negative weights). edges: [(a, b, w)].
    Returns dist dict, parent dict, and a function path(target).
    '''
    import heapq
    G = _graph_dict(edges, directed)
    dist = {v: np.inf for v in G}
    par = {v: None for v in G}
    dist[source] = 0.0
    heap = [(0.0, 0, source)]
    cnt = 0
    done = set()
    while heap:
        d, _, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v, w in G[u]:
            if d + w < dist[v]:
                dist[v] = d + w
                par[v] = u
                cnt += 1
                heapq.heappush(heap, (dist[v], cnt, v))
    def path(t):
        p = [t]
        while par[p[-1]] is not None:
            p.append(par[p[-1]])
        return p[::-1]
    return dist, par, path


def BellmanFord(edges, source, directed=True):
    '''
    Shortest paths allowing negative weights (not negative cycles). Returns dist, parent,
    and has_negative_cycle.
    '''
    G = _graph_dict(edges, directed)
    E = [(u, v, w) for u in G for v, w in G[u]]
    dist = {v: np.inf for v in G}
    par = {v: None for v in G}
    dist[source] = 0.0
    for _ in range(len(G) - 1):
        for u, v, w in E:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                par[v] = u
    neg = any(dist[u] + w < dist[v] - 1e-12 for u, v, w in E)
    return dist, par, neg


def FloydWarshall(edges, nodes=None, directed=False):
    '''All-pairs shortest distances. Returns the distance matrix and the node order.'''
    G = _graph_dict(edges, directed)
    nodes = nodes or sorted(G, key=str)
    ix = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0)
    for u in G:
        for v, w in G[u]:
            D[ix[u], ix[v]] = min(D[ix[u], ix[v]], w)
    for k in range(n):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D, nodes


def Kruskal(edges):
    '''Minimum spanning tree (undirected): sort edges, add if no cycle (union-find). Returns MST edges, total cost.'''
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    mst, total = [], 0.0
    for a, b, w in sorted(edges, key=lambda e: e[2]):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            mst.append((a, b, w))
            total += w
    return mst, total


def Prim(edges, start=None):
    '''Minimum spanning tree (undirected) grown from start, always adding the cheapest edge out of the tree.'''
    import heapq
    G = _graph_dict(edges, directed=False)
    start = start if start is not None else next(iter(G))
    seen = {start}
    heap = [(w, 0, start, v) for v, w in G[start]]
    heapq.heapify(heap)
    cnt = 1
    mst, total = [], 0.0
    while heap and len(seen) < len(G):
        w, _, a, b = heapq.heappop(heap)
        if b in seen:
            continue
        seen.add(b)
        mst.append((a, b, w))
        total += w
        for v, w2 in G[b]:
            if v not in seen:
                cnt += 1
                heapq.heappush(heap, (w2, cnt, b, v))
    return mst, total


def Minimax(payoff, probs=None):
    '''
    Payoff matrix (rows = my actions A_i, columns = opponent actions B_j, + = gain for me).
    Minimax / maximin: pick the row whose WORST case is best.
    If probs (opponent action probabilities) are given, also the expected payoff of each row.
    '''
    P = np.asarray(payoff, dtype=float)
    worst = P.min(axis=1)
    out = {'worst case per action': worst, 'maximin action (0-based)': int(np.argmax(worst)),
           'guaranteed value': float(worst.max()), 'best case per action': P.max(axis=1)}
    if probs is not None:
        ev = P @ np.asarray(probs, dtype=float)
        out['expected per action'] = ev
        out['best expected action (0-based)'] = int(np.argmax(ev))
    return out


# ============================================================ reading text hidden in high-D data
def GridAngle(P):
    '''
    Rotation (mod 90 deg) of 2D pixel-grid data: nearest-neighbour steps lie along the original
    x / y axes, their angles averaged with exp(4 i phi). Returns theta (radians).
    '''
    P = np.asarray(P, dtype=float)[:2]
    D2 = PairDist2(P)
    np.fill_diagonal(D2, np.inf)
    j = np.argmin(D2, axis=1)
    St = P[:, j] - P
    phi = np.arctan2(St[1], St[0])
    return float(np.angle(np.mean(np.exp(4j * phi))) / 4)


def ToPlane(M, center=True, level=True):
    '''
    High-D data that is really 2D (e.g. text lifted to d dims) -> 2 x n coordinates.
    center: remove the mean first (recommended); level: undo the leftover rotation with the
    pixel grid (GridAngle) and make the text wider than tall.
    '''
    M = np.asarray(M, dtype=float)
    X = M - M.mean(axis=1, keepdims=True) if center else M
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    P = U[:, :2].T @ X
    if level and P.shape[1] > 3:
        th = GridAngle(P)
        c, sn = np.cos(th), np.sin(th)
        P = np.array([[c, sn], [-sn, c]]) @ P
        if np.ptp(P[1]) > np.ptp(P[0]):
            P = np.array([[0, -1], [1, 0]]) @ P
    return P


def ReadText(M, center=True, level=True, figsize=(10, 7)):
    '''
    Quiz helper: "project this down to a plane and read the text".
    Prints rank / null space info, projects with ToPlane and plots the 4 possible orientations
    (as is, mirrored left-right, upside down, rotated 180) so one of them reads normally.
    Returns the 2 x n coordinates.
    '''
    import matplotlib.pyplot as plt
    M = np.asarray(M, dtype=float)
    r = np.linalg.matrix_rank(M)
    print(f'M is {M.shape[0]} x {M.shape[1]}, rank = {r}, dim N(M) = {M.shape[1] - r}, dim N(M^T) = {M.shape[0] - r}')
    P = ToPlane(M, center, level)
    fig, ax = plt.subplots(4, 1, figsize=figsize)
    for a, (F, t) in zip(ax, [(np.eye(2), 'as is'), (np.diag([-1, 1]), 'mirrored left-right'),
                              (np.diag([1, -1]), 'upside down'), (-np.eye(2), 'rotated 180')]):
        Q = F @ P
        a.plot(Q[0], Q[1], '.', ms=2)
        a.set_aspect('equal', adjustable='datalim')
        a.set_title(t)
        a.axis('off')
    plt.tight_layout()
    plt.show()
    return P


# ============================================================ Lost in Space assignment (FaceOn, LoseInHighD, Halo)
def _t2m(S):
    '''text2mat from the course utilities (downloads bug_numpy_utils.py if needed).'''
    try:
        from bug_numpy_utils import text2mat
    except ImportError:
        import urllib.request
        urllib.request.urlretrieve('https://raw.githubusercontent.com/bugrakoku/bug_python_utils/main/bug_numpy_utils.py',
                                   'bug_numpy_utils.py')
        from bug_numpy_utils import text2mat
    return text2mat(S)

# ---------------------------------------------------------------- Part I
def _face_frames(E):
    '''
    Returns the 6 faces of the cube [0,E]^3 as (center, a, b) triplets.
    a is the "right" direction and b the "up" direction of the text on that face.
    a x b equals the outward normal, so every face reads correctly from outside the cube.
    '''
    h = E / 2.0
    ex, ey, ez = np.eye(3)
    return [
        (np.array([h, 0.0, h]),  ex,  ez),   # y = 0 (front)
        (np.array([E, h, h]),    ey,  ez),   # x = E (right)
        (np.array([h, E, h]),   -ex,  ez),   # y = E (back)
        (np.array([0.0, h, h]), -ey,  ez),   # x = 0 (left)
        (np.array([h, h, E]),    ex,  ey),   # z = E (top)
        (np.array([h, h, 0.0]),  ex, -ey),   # z = 0 (bottom)
    ]


def _text_on_face(S, E, face_idx):
    '''
    Converts string S into points, centers and scales the text, places it on face face_idx.
    Returns a 3xk matrix (k can be 0 for an empty or blank string).
    '''
    S = str(S)
    if len(S.strip()) == 0:                       # text2mat cannot handle blank strings
        return np.zeros((3, 0))
    T, _ = _t2m(S)
    uv = T[0:2, :].astype(float)                 # text lives on the XY plane, z = 0
    mins, maxs = uv.min(axis=1), uv.max(axis=1)
    uv = uv - ((mins + maxs) / 2.0).reshape(2, 1)  # bounding box center -> (0, 0)
    L = np.max(maxs - mins)                      # longest dimension of the text
    if L > 0 and (L > E or L < 0.6 * E):         # rule given in the docstring
        uv = uv * (0.9 * E / L)
    c, a, b = _face_frames(E)[face_idx]
    return c.reshape(3, 1) + np.outer(a, uv[0, :]) + np.outer(b, uv[1, :])


def FaceOn(StringzIn = [], EdgeSize = 5, NoiseLevel = 0.0):
    '''
    StringzIn should contain 6 strings in it, one string per page
    If there are more, get any 6, if less, only randomize that many faces of the cube

    Edge size is the size of the cube in 3D, one corner being at the origin
    the opposite corner being at (EdgeSize, EdgeSize, EdgeSize)
    Convert the each string to text and place them on the 6 faces of the cube
    The text on each face should fit that face nicely, nicely means, if the text is larger
    than the face scale the largest dimension (i.e. width or height) down to 90% of the cube face,
    if the longest dimension of the text is smaller than 60% of EdgeSize,
    scale it up to fill in the face upto 90%
    If you prefer, to be on the safe side, you can scale all text to 90%
    of the facewidth, i.e. EdgeSize

    NoiseLevel is obvious, before sending RES out, add randn noise on it
    where NoiseLevel is used as a multipler on the random noise

    Once done, function returns two things, the 3xn matrix RES, that contain the data
    which when plotted using CMe() will properly display string on the faces of a cube
    second, a list of 6 numbers SCount, indicating the number of data points on each face
    this list should be ordered with respect to order in RES so that we can print them in color
    in otherwords, when we call CMe(RES, title='Cube', NoColor3D=SCount) it should properly plot data in color

    Implementation (recursive):
        FaceOn([s0, ..., s_{k-1}]) = FaceOn([s0, ..., s_{k-2}]) followed by s_{k-1} on face k-1
        Base case: an empty list gives an empty 3x0 matrix and an empty count list.
        Noise is added once per point, at the level that creates that face.
    '''
    if isinstance(StringzIn, str):               # a single string is treated as a list of one
        StringzIn = [StringzIn]
    StringzIn = list(StringzIn)[:6]              # more than 6: keep the first 6
    if len(StringzIn) == 0 or EdgeSize <= 0:     # base case of the recursion
        return np.zeros((3, 0)), []

    RES_rest, SCount_rest = FaceOn(StringzIn[:-1], EdgeSize, NoiseLevel)   # recursive call
    face = _text_on_face(StringzIn[-1], EdgeSize, len(StringzIn) - 1)
    if NoiseLevel != 0:
        face = face + NoiseLevel * np.random.randn(*face.shape)
    RES = np.hstack([RES_rest, face])
    SCount = SCount_rest + [face.shape[1]]
    return RES, SCount


# ---------------------------------------------------------------- LoseInHighD
def LoseInHighD(S, d = 10, NoiseLevel = 0.0):
    '''
    This function takes in a string or a matrix (i.e. a numpy array)
    if S is string, converts string into a data matrix,

    The funciton projects this matrix to a higher dimension, i.e. to d-dimensional space
    Note that M is 3xn originally, when returned it should be dxn,
    hence, columns of the resulting matrix lives in d-dimensional space
    If NoiseLevel is not zero, np.random.randn() * NoiseLevel should be added to the matrix before returning it

    Implementation: an orthonormal basis Q (d x m) is drawn at random and RES = Q @ M.
    Q has orthonormal columns, so lengths and angles are preserved (Q^T Q = I);
    the text is only rotated into the high dimensional space, never sheared.
    '''
    if isinstance(S, str):
        M, _ = _t2m(S) if len(S.strip()) > 0 else (np.zeros((3, 1)), None)
    else:
        M = np.array(S, dtype=float)
    if M.ndim == 1:
        M = M.reshape(-1, 1)
    m, n = M.shape
    d = int(d)
    if d >= m:
        Q, _ = np.linalg.qr(np.random.randn(d, m))   # d x m, orthonormal columns
        RES = Q @ M
    else:
        print(f'LoseInHighD: d = {d} is smaller than the original dimension {m}, data is projected down instead')
        Q, _ = np.linalg.qr(np.random.randn(m, m))
        RES = Q[:d, :] @ M
    if NoiseLevel != 0:
        RES = RES + NoiseLevel * np.random.randn(*RES.shape)
    return RES


# ---------------------------------------------------------------- Halo
def _decorrelate_by_duplicates(T, max_steps=None):
    '''
    T is 2xn. Some columns are duplicated (identical points, so the plot does not change)
    until the centered x and y rows are (numerically) orthogonal.
    Returns the centered 2xN matrix with the duplicates included.
    '''
    n = T.shape[1]
    w = np.ones(n)
    max_steps = 20 * n if max_steps is None else max_steps
    for _ in range(max_steps):
        W = w.sum()
        mu = (T @ w) / W
        Tc = T - mu.reshape(2, 1)
        c = np.sum(w * Tc[0] * Tc[1])                 # cross term that has to vanish
        scale = np.sum(w * Tc[0]**2) + np.sum(w * Tc[1]**2)
        if abs(c) <= 1e-12 * scale:
            break
        gain = (W / (W + 1.0)) * Tc[0] * Tc[1]        # effect of one extra copy of each point
        j = np.argmin(np.abs(c + gain))
        if abs(c + gain[j]) >= abs(c):
            break
        w[j] += 1
    T_dup = np.repeat(T, w.astype(int), axis=1)
    return T_dup - T_dup.mean(axis=1, keepdims=True)


def Halo(S = "Almost Over", d = 33):
    '''
    Function accepts one string and a dimension
    String, as above, should be converted to a datamatrix using _t2m()
    then it should be moved to a high dimensional space
    Somehow, you should also generate an ellipse around the text but here is the catch
    When the function is finished, it will return a dxn matrix RES and a list
    The list will contain 4 numbers
    h1, h2, d1, d2

    If I project RES onto left singular values that correspond to h1, h2, an ellipse on a plane will be plotted
    similarly if I project RES onto left singular values that correspond to d1, d2, strig S will be plotted
    If I merge these 2 dimensional data matrices propery (hstack or concatenate etc) and plot, a plot similar to
    what we have seen in section 'How about a frame around the text' will be plotted.

    Last catch is that h1, h2, d1, d2 are not consequtive, no pair can be one after the other,
    and all of them are larger than 1, no ordering is implied,
    it is upto you to decide where they will be within d dimensions

    Conventions of this implementation:
      - h1, h2, d1, d2 are 0-based Python indices, ready for U[:, [h1, h2]] where
        U, s, Vt = np.linalg.svd(RES). All of them are >= 2 (so they are > 1 in both
        0-based and 1-based counting) and no two of them differ by 1.
      - h1 / d1 carry the horizontal axis, h2 / d2 the vertical axis.
      - Every column of RES carries one text point (in the d1, d2 directions) AND one ellipse
        point (in the h1, h2 directions), so both projections have the same n columns and
        np.hstack([U[:,[h1,h2]].T @ RES, U[:,[d1,d2]].T @ RES]) gives the framed text.
      - d must be at least 9 (positions 2, 4, 6, 8 at minimum); smaller d is raised to 9.

    Construction: RES = U_full @ diag(sigma) @ V_full^T is assembled directly from its SVD.
      - text: centered, a few points duplicated so that the x and y rows are orthogonal
        (otherwise the SVD would return the principal axes and the text would come back rotated)
      - the text set is used twice; the ellipse points of the second copy are the antipodes of
        the first copy, which makes the ellipse rows exactly orthogonal to the text rows
      - ellipse parameters t_j = pi j / N make the two ellipse rows orthogonal to each other
      - the remaining d-4 singular directions are random "decoy" components whose singular
        values are interleaved with the four real ones to push them to the chosen positions
    '''
    S = str(S)
    if len(S.strip()) == 0:
        print('Halo: empty string received, "Almost Over" is used instead')
        S = "Almost Over"
    d = int(d)
    if d < 9:
        print(f'Halo: d = {d} is too small for 4 non-consecutive indices > 1, d = 9 is used')
        d = 9

    # --- text: centered and decorrelated
    T, _ = _t2m(S)
    T = _decorrelate_by_duplicates(T[0:2, :].astype(float))
    nx, ny = np.linalg.norm(T[0]), np.linalg.norm(T[1])
    if max(nx, ny) / max(min(nx, ny), 1e-12) < 1.02:
        # perfectly "square" text (e.g. '.'): x and y would get equal singular values and the
        # SVD could rotate the text freely; a 4% vertical stretch removes the tie (no shear)
        T[1] = T[1] * 1.04
    while 2 * T.shape[1] < d + 1:                 # very short text: need at least d columns
        T = np.hstack([T, T])
    N = T.shape[1]

    # --- ellipse around the text, computed from the text extent
    hx = np.max(np.abs(T[0])) + 1e-9
    hy = np.max(np.abs(T[1])) + 1e-9
    yr = 1.6 * hy + 2.0
    xr = 1.08 * hx / np.sqrt(1.0 - (hy / yr)**2) + 2.0

    t = np.pi * np.arange(N) / N
    Ea = np.vstack([xr * np.cos(t), yr * np.sin(t)])
    E = np.hstack([Ea, -Ea])                      # antipodal second half
    TT = np.hstack([T, T])                        # text used twice
    rows = {'h1': E[0], 'h2': E[1], 'd1': TT[0], 'd2': TT[1]}

    # keep the four singular values clearly apart (only the ellipse size is adjusted)
    for _ in range(200):
        sv = {k: np.linalg.norm(v) for k, v in rows.items()}
        close = [(a, b) for a in sv for b in sv if a < b and
                 max(sv[a], sv[b]) / min(sv[a], sv[b]) < 1.02 and 'h' in a + b]
        if not close:
            break
        a, b = close[0]
        k = 'h1' if 'h1' in (a, b) else 'h2'     # enlarging the ellipse keeps it around the text
        rows[k] = rows[k] * 1.03
    sv = {k: np.linalg.norm(v) for k, v in rows.items()}

    # --- choose 4 positions in {2, ..., d-1}, pairwise at least 2 apart
    while True:
        pos = np.sort(np.random.choice(np.arange(2, d), 4, replace=False))
        if np.all(np.diff(pos) >= 2):
            break
    order = sorted(sv, key=lambda k: -sv[k])      # largest singular value first
    where = {k: int(p) for k, p in zip(order, pos)}

    # --- singular values for all d positions (strictly decreasing)
    sig = np.zeros(d)
    for k in order:
        sig[where[k]] = sv[k]
    anchors = [(where[k], sv[k]) for k in order]
    p0, s0 = anchors[0]
    for i in range(p0):                           # decoys above the largest real value
        sig[i] = s0 * 1.25 ** (p0 - i)
    for (pa, sa), (pb, sb) in zip(anchors[:-1], anchors[1:]):
        for i in range(pa + 1, pb):               # geometric interpolation in between
            sig[i] = sa * (sb / sa) ** ((i - pa) / (pb - pa))
    pl, sl = anchors[-1]
    for i in range(pl + 1, d):                    # decoys below the smallest real value
        sig[i] = sl * 0.75 ** (i - pl)

    # --- right singular vectors: the 4 real ones + random orthonormal complement
    V = np.zeros((2 * N, d))
    real = np.column_stack([rows[k] / sv[k] for k in order])
    Z = np.random.randn(2 * N, d - 4)
    Z = Z - real @ (real.T @ Z)
    Z, _ = np.linalg.qr(Z)
    Z = Z - real @ (real.T @ Z)                   # second pass for numerical safety
    Z, _ = np.linalg.qr(Z)
    decoy = iter(range(d - 4))
    for i in range(d):
        k = [kk for kk in order if where[kk] == i]
        V[:, i] = real[:, order.index(k[0])] if k else Z[:, next(decoy)]

    # --- left singular vectors: random orthonormal basis of R^d
    Ufull, _ = np.linalg.qr(np.random.randn(d, d))

    RES = Ufull @ np.diag(sig) @ V.T
    h1, h2, d1, d2 = where['h1'], where['h2'], where['d1'], where['d2']
    return RES, [h1, h2, d1, d2]


# ============================================================ built-in guide with runnable examples
_GUIDE_INTRO = """
ME536 LIBRARY GUIDE
===================
Conventions:
  * Every COLUMN of a data matrix is one point: X.shape = (dimension d, number of points n).
  * Functions return results; print them with print(...) or show a matrix with ml.Show(M, 'name').
  * Examples that use text2mat or GetARoom need the course files first:
      !wget -q https://raw.githubusercontent.com/bugrakoku/bug_python_utils/main/bug_numpy_utils.py
      !wget -q https://raw.githubusercontent.com/bugrakoku/bug_python_utils/main/me536utils_getAroom.py

Most useful calls:
  ml.Guide()                 -> this page
  ml.Guide('graph')          -> one topic: every function with description + example
  ml.Example('GridSearch')   -> what a function does + copy-paste example
  ml.Example('GridSearch', run=True)  -> also runs the example and shows the output
  ml.Find('cut')             -> functions whose name or description contains the word
  ml.Index()                 -> one-line list of every function

Topics (open with ml.Guide('...')):
  'basics'     : change of basis, Ax = b, rank, fundamental spaces, projection, norms
  'subspace'   : independent / disjoint / complementary, principal angles, rank(AB)
  'svd'        : SVD, rank estimation, rank-k approximation, PCA, LDA, pseudo-inverse
  'cur'        : CUR, filling missing data, SVD536 / CUR536
  'text'       : reading text hidden in high-D data, lift / recover / align, italic check
  'graph'      : similarity, sigmoid, Laplacian, Fiedler, SIM
  'cluster'    : k-means, kNN, hierarchical, DBSCAN, spectral, metrics
  'ransac'     : RANSAC, line / plane fitting, rooms (RoomEval)
  'search'     : grid BFS / DFS / UCS / A*, Dijkstra, MST, minimax
  'assignment' : FaceOn, LoseInHighD, Halo, SortPoints
"""

_GUIDE_TOPICS = {
    'basics': ['ChangeOfBasis', 'SolveInfo', 'SingularValuesOfSymbolic', 'Spaces', 'ProjMatrix', 'ProjectOnto',
               'Reflect', 'GramSchmidt', 'QRBasis', 'Householder', 'IsOrthonormal', 'OuterSum', 'Norms',
               'CompareNorms', 'MatNorms', 'Show', 'Plot2D', 'Plot3D', 'LoadNpy'],
    'subspace': ['Basis', 'SubspaceRelation', 'PrincipalAngles', 'Intersection', 'RemovePrincipalDirection',
                 'RandomRankMatrix', 'RankProductBounds', 'RankProductSim'],
    'svd': ['ZeroMean', 'SVDk', 'Coords', 'SVDInfo', 'PlotSV', 'EnergyRank', 'RankGap', 'RankThreshold',
            'RankKnownNoise', 'SVDvsEig', 'ConditionNumber', 'PseudoInverse', 'LeastSquares', 'PCA', 'LDA',
            'Normalize', 'Mahalanobis', 'CircleInHighD', 'PlanePoints'],
    'cur': ['CURExact', 'CUR', 'CUR536', 'CURFill', 'SVD536'],
    'text': ['ReadText', 'ToPlane', 'GridAngle', 'Lift', 'Recover', 'Procrustes', 'MapCheck'],
    'graph': ['AdjFromEdges', 'DegreeMatrix', 'IncidenceMatrix', 'Laplacian', 'CountComponents', 'Fiedler',
              'CutEdges', 'ConnectedGroups', 'Sigmoid', 'PairDist2', 'SimilarityMatrix', 'SimilarityGraph',
              'IdealSimilarity', 'SIM', 'SubspaceClustering'],
    'cluster': ['KMeansTrace', 'KMeans536', 'KNN', 'Agglomerative', 'Dendrogram', 'DBSCAN536', 'SpectralClustering',
                'MatchLabels', 'ConfusionMetrics', 'MetricsFromCounts'],
    'ransac': ['RansacN', 'Ransac', 'FitLine', 'FitPlane', 'RansacLine', 'RansacPlane', 'ExtractPlanes', 'RoomEval'],
    'search': ['MakeGrid', 'ShowGrid', 'GridNeighbors', 'GridSearch', 'Dijkstra', 'BellmanFord', 'FloydWarshall',
               'Prim', 'Kruskal', 'Minimax'],
    'assignment': ['FaceOn', 'LoseInHighD', 'Halo', 'SortPoints', 'ColorizeChars'],
}
_TOPIC_ALIASES = {'temel': 'basics', 'altuzay': 'subspace', 'yazi': 'text', 'graf': 'graph', 'kume': 'cluster',
                  'arama': 'search', 'odev': 'assignment', 'graphs': 'graph', 'clustering': 'cluster',
                  'assignments': 'assignment', 'basic': 'basics', 'subspaces': 'subspace'}

# name: (description, example code)
_EXAMPLES = {
# ---------------------------------------------------------------- basics
'ChangeOfBasis': ("""Writes a vector in a given basis: solves B c = v (basis vectors are the COLUMNS of B).
Input: B, v (a vector, or a matrix whose columns are points). Output: coordinates c.""",
"""B = [[1, 0], [3, 2]]          # b1 = [1, 3], b2 = [0, 2] as COLUMNS
v = [4, 18]
c = ml.ChangeOfBasis(B, v)
print('x, y =', c)              # [4. 3.]"""),
'SolveInfo': ("""A x = b: unique / infinitely many / no solution? Compares rank(A) with rank([A|b]).
Output dict: 'case' ('unique' | 'infinite' | 'none'), the ranks, number of free parameters, pinv solution, residual.""",
"""A = [[4, 2, 3], [14, 7, 4], [0, 0, 2]]
info = ml.SolveInfo(A, [11, 6, 10])
print(info['case'], '| rank(A) =', info['rank(A)'], '| rank([A|b]) =', info['rank([A|b])'])"""),
'SingularValuesOfSymbolic': ("""'For which a is the matrix singular?': f(a) returns the matrix, the values are tried one by one.
Output: [(a, determinant, rank), ...]. Entries with det = 0 are the answer.""",
"""f = lambda a: [[4, 2, 3], [14, a, 4], [0, 0, 1]]
res = ml.SingularValuesOfSymbolic(f, range(0, 15))
print([a for a, det, r in res if abs(det) < 1e-9])     # [7]"""),
'Spaces': ("""The four fundamental subspaces: rank, dim C(M) = dim R(M) = rank, dim N(M) = n - rank, dim N(M^T) = m - rank,
and an orthonormal basis of each. Facts: N(M) is orthogonal to the row space; N(M^T) to the column space.""",
"""M = np.outer([3, 2, 1, 1, 2, 3], [5, 4, 0, 4, 5, 6])
sp = ml.Spaces(M)
print('rank', sp['rank'], '| dim N(M)', sp['dim N(M)'], '| null space basis shape', sp['null'].shape)"""),
'ProjMatrix': ("""Orthogonal projection matrix onto the column space of A: P = A (A^T A)^-1 A^T. For one vector b: P = b b^T / (b^T b).
Properties: P @ P = P, P^T = P.""",
"""P = ml.ProjMatrix([1, 3])
ml.Show(P, 'P')                 # [[0.1 0.3] [0.3 0.9]]
print('P@P = P ?', np.allclose(P @ P, P))"""),
'ProjectOnto': ("""Projects the columns of M onto span(A). Output: (projected points P M, coefficients w.r.t. the columns of A, orthogonal residual).""",
"""M = np.array([[10, 5, 20, 15, 25], [10, 25, 30, 15, 15]], float)
PM, coef, resid = ml.ProjectOnto(M, [1, 3])
print('5th column:', PM[:, 4])  # [ 7. 21.]"""),
'Reflect': ("""Reflects the columns of M across span(A): (2P - I) M.""",
"""print(ml.Reflect([[1], [0]], [1, 1]).ravel())     # point on the x axis reflected across y = x -> [0, 1]"""),
'GramSchmidt': ("""Orthonormalizes the columns (classical Gram-Schmidt). Output Q with Q^T Q = I.""",
"""Q = ml.GramSchmidt(np.random.randn(7, 3))
print('Q^T Q = I ?', np.allclose(Q.T @ Q, np.eye(3)))"""),
'QRBasis': ("""D = Q R (economy QR). Q: orthonormal basis of the column space, R: coordinates of D w.r.t. Q (upper triangular).""",
"""D = np.random.randn(3, 2)
Q, R = ml.QRBasis(D)
print(Q.shape, R.shape, np.allclose(Q @ R, D))"""),
'Householder': ("""Householder reflection H = I - 2 v v^T / (v^T v). Symmetric, orthogonal, its own inverse (H @ H = I), det = -1.
Use: move data to high D without distortion and come back exactly with the same H.""",
"""H = ml.Householder(np.random.randn(7))
T = np.random.randn(3, 10)
T7 = H @ np.vstack([T, np.zeros((4, 10))])        # 3D -> 7D
print('exact return:', np.allclose((H @ T7)[:3], T))"""),
'IsOrthonormal': ("""Is Q^T Q = I? (columns are unit length and mutually perpendicular)""",
"""print(ml.IsOrthonormal(ml.orth(np.random.randn(5, 2))), ml.IsOrthonormal(np.random.randn(5, 2)))"""),
'OuterSum': ("""Writes M N as a sum of outer products; every term is a rank-1 matrix.""",
"""terms, total = ml.OuterSum([[3, 5], [1, 1]], [[2, 1], [1, 3]])
for t in terms: print(t)
print('sum =', total)           # [[11 18] [3 4]]"""),
'Norms': ("""Vector norms: l1 (sum of abs), l2 (Euclidean), l2^2, linf (largest abs), l0 (number of non-zeros) and number of zeros.""",
"""print(ml.Norms([3, 4, 0]))"""),
'CompareNorms': ("""Compares norms (=, <, >). Each pair: (vector1, norm1, vector2, norm2); norm in 'l1', 'l2', 'l2^2', 'linf', 'l0'.""",
"""v = {'a': [1, 2], 'b': [3, 4], 'f': [1, 1, 5]}
for line in ml.CompareNorms(v, [('f', 'linf', 'b', 'l2'), ('b', 'l2', 'a', 'l2^2'), ('b', 'l1', 'b', 'linf')]):
    print(line)"""),
'MatNorms': ("""Matrix norms: induced-1 (largest column abs sum), spectral (sigma_1), induced-inf (largest row abs sum),
Frobenius, nuclear (sum of sigma), max element, condition number sigma_max / sigma_min.""",
"""print(ml.MatNorms([[1, 2], [3, 4]]))"""),
'Show': ("""Shows a matrix as a labelled table with its shape in the title. Big matrices show the first 10 x 8 part.""",
"""ml.Show(np.arange(6).reshape(2, 3), 'M', rows=['x', 'y'], cols=['p1', 'p2', 'p3'])"""),
'Plot2D': ("""Plots the first two rows with equal axis scaling. Mnum = group sizes colors consecutive groups.""",
"""X = np.hstack([np.random.randn(2, 20), np.random.randn(2, 20) + 5])
ml.Plot2D(X, 'two groups', Mnum=[20, 20])"""),
'Plot3D': ("""Plotly 3D plot with true axis proportions (no fake 'italic' look from stretched axes).""",
"""ml.Plot3D(np.random.randn(3, 100), 'point cloud')"""),
'LoadNpy': ("""Downloads a .npy file from a URL and loads it (github '/raw/' links are converted automatically).""",
"""M = ml.LoadNpy('https://github.com/bugrakoku/data4all/raw/refs/heads/main/test03.npy')
print(M.shape)"""),
# ---------------------------------------------------------------- subspace
'Basis': ("""Orthonormal basis of the column space (via SVD). Number of columns = rank.""",
"""print(ml.Basis(ml.RandomRankMatrix(5, 20, 2)).shape)      # (5, 2)"""),
'SubspaceRelation': ("""Relation between subspaces (each given by spanning columns):
independent = dim(sum) = sum of dims; disjoint = every pair meets only at 0;
complementary = independent and the sum fills the ambient space; orthogonal = mutually perpendicular.
For two subspaces it also gives the principal angles, minimal angle and gap ||P1 - P2||.""",
"""B = ml.Basis(np.random.randn(5, 5))
P = B[:, :3] @ np.random.randn(3, 100)          # 3-dimensional
Q = B[:, 3:] @ np.random.randn(2, 80)           # 2-dimensional
r = ml.SubspaceRelation(P, Q, ambient=5)
print(r['independent'], r['disjoint'], r['complementary'], r['orthogonal'], r['gap ||P1-P2||_2'])"""),
'PrincipalAngles': ("""Principal angles between two subspaces (degrees, ascending) and the principal vectors.
Number of zero angles = dimension of the intersection; the first angle = minimal angle.""",
"""A = np.random.randn(10, 3); B = np.hstack([A[:, [0]], np.random.randn(10, 1)])   # 1 shared direction
ang, va, vb = ml.PrincipalAngles(A, B)
print(ang.round(2))"""),
'Intersection': ("""Orthonormal basis of the intersection of two subspaces.""",
"""A = np.random.randn(6, 3); B = np.hstack([A[:, [1]], np.random.randn(6, 2)])
print('intersection dim:', ml.Intersection(A, B).shape[1])"""),
'RemovePrincipalDirection': ("""Week 5 quiz step: remove the direction of the smallest principal angle from A and B, return rank([A B]).
Call it again to follow 'repeat STEP-1'. None = no angle left (cannot be determined).""",
"""S = ml.Basis(np.random.randn(10, 5))
A = S @ np.random.randn(5, 100)                                   # rank 5
B = np.hstack([S[:, [0]], np.random.randn(10, 1)]) @ np.random.randn(2, 150)   # rank 2, 1 shared direction
for step in range(3):
    A, B, rc = ml.RemovePrincipalDirection(A, B)
    print('step', step + 1, 'rank(C) =', rc)"""),
'RandomRankMatrix': ("""Random m x n matrix of rank r (to test claims numerically).""",
"""M = ml.RandomRankMatrix(10, 100, 5)
print(np.linalg.matrix_rank(M))"""),
'RankProductBounds': ("""A (m x k, rank rA), B (k x n, rank rB): max(0, rA + rB - k) <= rank(AB) <= min(rA, rB).
'determined' True means the rank is fixed, otherwise 'cannot be determined'.""",
"""print(ml.RankProductBounds(rA=3, rB=7, k=7))     # A 5x7, B 7x9"""),
'RankProductSim': ("""Finds the values rank(AB) can take with random experiments (to check the bounds).""",
"""print(ml.RankProductSim(m=5, k=7, n=9, rA=3, rB=5, trials=300))     # [1, 2, 3]"""),
# ---------------------------------------------------------------- svd
'ZeroMean': ("""Subtracts the mean of every row (the mean point). ALWAYS do this before SVD / PCA. Output: (Xz, mu).""",
"""X = np.random.randn(3, 50) + 10
Xz, mu = ml.ZeroMean(X)
print(mu.ravel().round(2), Xz.mean(axis=1).round(10))"""),
'SVDk': ("""Best rank-k approximation (Eckart-Young): U_k S_k V_k^T.""",
"""M = np.random.randn(6, 8)
M2 = ml.SVDk(M, 2)
print(np.linalg.matrix_rank(M2), round(np.linalg.norm(M - M2), 4))"""),
'Coords': ("""Coordinates along the first k left singular vectors (k x n). center=True removes the mean.
Output: (C, U_k, all singular values, mean).""",
"""X = ml.Lift(np.random.randn(2, 30), 10, shift=5)[0]
C, Uk, S, mu = ml.Coords(X, 2)
print(C.shape, S[:4].round(3))"""),
'SVDInfo': ("""SVD summary: shapes, singular values, rank, sigma^2 = eig(M^T M), cumulative energy, rank-k errors
(Frobenius = sqrt(sigma_{k+1}^2 + ...), spectral = sigma_{k+1}, nuclear = sigma_{k+1} + ...).""",
"""info = ml.SVDInfo(ml.RandomRankMatrix(6, 20, 3) + 0.01 * np.random.randn(6, 20), k=3)
print(info['singular values'].round(3)); print(info['rank-3 error frobenius'])"""),
'PlotSV': ("""Plots the singular values (log scale); give a matrix or the singular values.""",
"""s = ml.PlotSV(ml.RandomRankMatrix(10, 50, 3) + 0.01 * np.random.randn(10, 50))"""),
'EnergyRank': ("""Rule of thumb: smallest k that keeps the `keep` fraction (e.g. 90%) of the energy sum(sigma^2).""",
"""print(ml.EnergyRank([10, 5, 1, 0.1], keep=0.9))"""),
'RankGap': ("""Rank estimate: largest ratio s_i / s_{i+1} of consecutive singular values. skip_first=True ignores the first gap
(without mean removal the first singular value is huge).""",
"""print(ml.RankGap([50, 40, 30, 0.2, 0.1]))        # 3"""),
'RankThreshold': ("""Rank estimate for unknown noise level (Gavish-Donoho): s > omega(beta) * median(s). Output: (rank, threshold).""",
"""Mn = ml.RandomRankMatrix(100, 500, 7) + np.random.randn(100, 500)
print(ml.RankThreshold(Mn))"""),
'RankKnownNoise': ("""Known noise level nl: count s > 1.1 * nl * (sqrt(n) + sqrt(d)).""",
"""Mn = ml.RandomRankMatrix(100, 500, 7) + 0.5 * np.random.randn(100, 500)
print(ml.RankKnownNoise(Mn, 0.5))"""),
'SVDvsEig': ("""Compares eigenvalues and singular values. For a symmetric matrix singular = |eigen|; in general they DIFFER.""",
"""print(ml.SVDvsEig([[9, 100], [0, 25]]))"""),
'ConditionNumber': ("""Condition number sigma_max / sigma_min. Large -> ill-conditioned.""",
"""print(ml.ConditionNumber([[1, 1], [1, 1.0001]]))"""),
'PseudoInverse': ("""Pseudo-inverse A^+ = V S^+ U^T (via SVD). Works for non-square and singular matrices.""",
"""A = np.random.randn(5, 3)
print(np.allclose(ml.PseudoInverse(A), np.linalg.pinv(A)))"""),
'LeastSquares': ("""x = A^+ b for A x = b: least squares if overdetermined, minimum-norm solution if underdetermined.""",
"""A = np.random.randn(6, 2); b = np.random.randn(6)
print(ml.LeastSquares(A, b))"""),
'PCA': ("""PCA via SVD (mean removed). Output: (Y k x n scores, W d x k directions, variances, explained ratio, mean).
Reconstruction: W @ Y + mu.""",
"""X = np.diag([5, 1, 0.1]) @ np.random.randn(3, 200)
Y, W, var, ratio, mu = ml.PCA(X, 2)
print(ratio.round(3))"""),
'LDA': ("""Fisher LDA (supervised): directions that best separate the classes, eig(Sw^-1 Sb). Output: (W, W^T X, eigenvalues, Sw, Sb).""",
"""X = np.hstack([np.random.randn(2, 50), np.random.randn(2, 50) + [[3], [3]]])
y = np.r_[np.zeros(50), np.ones(50)]
W, Y, ev, Sw, Sb = ml.LDA(X, y)
print(W.ravel().round(3))"""),
'Normalize': ("""Feature scaling (every ROW is a feature): 'z' (mean 0, std 1), 'minmax' ([0, 1]), 'mean'.""",
"""X = [[26, 71, 28], [1, 0, 0], [0, 0.3, 0.01]]
Xs, (shift, scale) = ml.Normalize(X, 'minmax')
ml.Show(Xs, 'minmax')"""),
'Mahalanobis': ("""Mahalanobis distance of a point to a cluster: sqrt((x-mu)^T Sigma^-1 (x-mu)). Takes the cluster spread into account.""",
"""cluster = np.diag([5, 0.5]) @ np.random.randn(2, 500)
print(ml.Mahalanobis(np.array([[5, 0], [0, 5.]]), cluster).round(2))   # (5,0) close, (0,5) far"""),
'CircleInHighD': ("""Points on a circle embedded in R^d (Week 6 exercise).""",
"""M = ml.CircleInHighD(100, 50)
ml.Plot2D(ml.Recover(M, 2), 'R^50 -> 2D circle')"""),
'PlanePoints': ("""N points on the plane spanned by v1, v2 in 3D + noise (Week 3 exercise).""",
"""P = ml.PlanePoints(100, [1, 0, 0], [0, 1, 1], noise=0.05)
print(P.shape, np.linalg.svd(P, compute_uv=False).round(2))"""),
# ---------------------------------------------------------------- cur
'CURExact': ("""Lossless CUR (low rank): r columns (C), r rows (R), intersection W; M = C W^-1 R.
Output: (M_hat, C, W, R, chosen columns, chosen rows).""",
"""M = ml.RandomRankMatrix(5, 7, 2)
Mh, C, W, R, cols, rows = ml.CURExact(M)
print(cols, rows, np.allclose(Mh, M))"""),
'CUR': ("""Classical CUR: r columns + r rows (probability ~ squared norm), U = pinv(W). Output has rank r.""",
"""M = np.random.rand(20, 1000)
print(np.linalg.matrix_rank(ml.CUR(M, 5)))"""),
'CUR536': ("""Oversampled CUR for noisy data: f*k columns and rows, rank-k pseudo-inverse of W. Output rank is exactly k.
Larger f -> closer to the SVD result.""",
"""M = ml.RandomRankMatrix(100, 1000, 5); Mn = M + np.random.randn(100, 1000)
print(round(np.linalg.norm(M - ml.CUR536(Mn, 5)), 1), round(np.linalg.norm(M - Mn), 1))"""),
'CURFill': ("""Fills missing entries with CUR (Week 8 quiz: failed sensor). missing: [(row, col), ...] (0-based)
or a boolean mask (True = missing); r = rank of the matrix. Output: (filled, full estimate, rows used, columns used).""",
"""M = np.array([[30, 24, 36, 39, 18], [8, 6, 9, 9, 4], [14, 12, 18, 21, 10], [46, 34, 0, 0, 0]], float)
filled, est, rows, cols = ml.CURFill(M, [(3, 2), (3, 3), (3, 4)], r=2)
print(filled[3])                # [46. 34. 51. 50. 22.]"""),
'SVD536': ("""Denoises a matrix: estimates the rank with the Gavish-Donoho threshold and truncates the SVD there.""",
"""M = ml.RandomRankMatrix(100, 1000, 5); Mn = M + np.random.randn(100, 1000)
print(round(np.linalg.norm(M - ml.SVD536(Mn)), 1), 'vs noisy', round(np.linalg.norm(M - Mn), 1))"""),
# ---------------------------------------------------------------- text
'ReadText': ("""'Project this down to a plane and read the text': prints rank / null space dims, plots 4 orientations (one reads normally).""",
"""M = ml.LoadNpy('https://github.com/bugrakoku/data4all/raw/refs/heads/main/test03.npy')
P = ml.ReadText(M)              # 'lahana'"""),
'ToPlane': ("""High-D data that is really 2D -> 2 x n coordinates: remove the mean + SVD + level it with the pixel grid.""",
"""T = np.array([[0, 1, 2, 3, 0, 0], [0, 0, 0, 0, 1, 2.]])
P = ml.ToPlane(ml.Lift(T, 8)[0])
print(P.round(2))"""),
'GridAngle': ("""Rotation of 2D pixel-grid data (modulo 90 degrees, radians).""",
"""t = np.radians(20); R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
G = np.array([[x, y] for x in range(5) for y in range(3)], float).T
print(round(np.degrees(ml.GridAngle(R @ G)), 2))     # 20"""),
'Lift': ("""Moves data to d dimensions without distortion (no italic). method='orth' or 'householder'; shift = random offset;
NoiseLevel = noise. Output: (Xd, B), Xd = B X (+ offset + noise).""",
"""X = np.random.randn(2, 50)
Xd, B = ml.Lift(X, 10, shift=10, NoiseLevel=0.01)
print(Xd.shape, ml.IsOrthonormal(B))"""),
'Recover': ("""Brings lifted (shifted / noisy) data back to k dimensions: remove the mean + SVD.
The result may be rotated / mirrored; align it with Procrustes.""",
"""D = np.diag([5, 1]) @ np.random.randn(2, 100)
C = ml.Recover(ml.Lift(D, 10, shift=10)[0], 2)
print(C.shape)"""),
'Procrustes': ("""The rotation / reflection R that best fits C onto D (minimizes ||R C - D||). Output: (aligned, R, relative error).""",
"""D = np.diag([5, 1]) @ np.random.randn(2, 100)
C = ml.Recover(ml.Lift(D, 10, shift=10)[0], 2)
A, R, err = ml.Procrustes(C, D)
print(round(err, 6), 'det(R) =', round(np.linalg.det(R), 3))"""),
'MapCheck': ("""Is the recovered text only rotated, or italic (sheared)? Singular values of the 2x2 map = [1, 1] -> pure rotation.
Output: (map, singular values, angle between mapped axes, rotation angle).""",
"""T = np.random.randn(3, 200); T[2] = 0
for L in [ml.orth(np.random.randn(7, 3)), np.random.randn(7, 3)]:
    print(ml.MapCheck(T, ml.Recover(L @ T, 2))[1].round(3))"""),
# ---------------------------------------------------------------- graph
'AdjFromEdges': ("""Adjacency matrix A from an edge list (undirected, weighted). Edge: (a, b) or (a, b, weight).
Output: (A, name -> index dict).""",
"""A, idx = ml.AdjFromEdges([('A', 'B', 2), ('B', 'C', 1)], ['A', 'B', 'C'])
ml.Show(A, 'A', rows=list('ABC'), cols=list('ABC'))"""),
'DegreeMatrix': ("""Degree matrix D: row sums of A on the diagonal.""",
"""A, _ = ml.AdjFromEdges([('A', 'B'), ('B', 'C')], list('ABC'))
print(ml.DegreeMatrix(A))"""),
'IncidenceMatrix': ("""Incidence matrix B (edges x vertices): -1 at the start, +1 at the end. For an unweighted graph L = B^T B.""",
"""B = ml.IncidenceMatrix([('A', 'B'), ('B', 'C')], list('ABC'))
print(B); print(B.T @ B)"""),
'Laplacian': ("""Graph Laplacian L = D - A (rows sum to 0). normalized=True: I - D^-1/2 A D^-1/2.""",
"""A, _ = ml.AdjFromEdges([('A', 'B', 1), ('B', 'E', 1), ('D', 'C', 1)], list('ABCDE'))
ml.Show(ml.Laplacian(A), 'L', rows=list('ABCDE'), cols=list('ABCDE'))"""),
'CountComponents': ("""Number of zero eigenvalues of L = number of connected sub-graphs.""",
"""A, _ = ml.AdjFromEdges([('A', 'B'), ('B', 'E'), ('D', 'C')], list('ABCDE'))
print(ml.CountComponents(ml.Laplacian(A)))         # 2"""),
'Fiedler': ("""Fiedler vector (eigenvector of the 2nd smallest eigenvalue) and the two groups by its sign. Output: (f, group, all eigenvalues).
A small second eigenvalue = two weakly connected clusters.""",
"""edges = [('A', 'B', 3.7), ('B', 'E', 1.9), ('D', 'C', 2.0), ('D', 'B', 0.01), ('C', 'A', 0.03)]
A, idx = ml.AdjFromEdges(edges, list('ABCDE'))
f, group, ev = ml.Fiedler(ml.Laplacian(A))
print(ev.round(4), [c for c in 'ABCDE' if group[idx[c]]])"""),
'CutEdges': ("""Edges whose ends fall into different Fiedler groups = the edges to cut.""",
"""edges = [('A', 'B', 3.7), ('B', 'E', 1.9), ('D', 'C', 2.0), ('D', 'B', 0.01), ('C', 'A', 0.03)]
A, idx = ml.AdjFromEdges(edges, list('ABCDE'))
f, group, ev = ml.Fiedler(ml.Laplacian(A))
print(ml.CutEdges(edges, idx, group))     # [('D','B',0.01), ('C','A',0.03)]"""),
'ConnectedGroups': ("""Connected components (breadth-first search, no eigenvalues). Output: (labels, number of groups).""",
"""X = np.hstack([np.random.rand(2, 20), np.random.rand(2, 20) + 5])
lab, g = ml.ConnectedGroups(ml.SimilarityGraph(X, eps=1.0))
print(g)"""),
'Sigmoid': ("""Smooth switch 1 / (1 + exp(-k (x - x0))): x0 = where it switches, k = how fast, reverse=True flips it
(close = 1, far = 0). Used as a similarity function f_s(distance).""",
"""print(ml.Sigmoid([0, 5, 10], x0=5, k=2).round(3), ml.Sigmoid([0, 5, 10], x0=5, k=2, reverse=True).round(3))"""),
'PairDist2': ("""Squared distances between columns (n x n).""",
"""print(ml.PairDist2(np.array([[0, 3], [0, 4.]])))     # [[0 25] [25 0]]"""),
'SimilarityMatrix': ("""Similarity matrix: 'gauss' exp(-d^2 / 2 sigma^2), 'sigmoid' (reversed sigmoid), 'cos' (|cosine|).""",
"""X = np.hstack([np.random.randn(2, 5), np.random.randn(2, 5) + 8])
ml.Show(ml.SimilarityMatrix(X, 'gauss'), 'S', maxc=10)"""),
'SimilarityGraph': ("""Adjacency from points: sigma= (Gaussian), eps= (1 within radius), knn= (k nearest neighbours). Pick one.""",
"""X = np.random.randn(2, 30)
print(ml.SimilarityGraph(X, knn=5).sum(axis=1)[:5])"""),
'IdealSimilarity': ("""Ideal (block diagonal) similarity matrix of sorted data, from the cluster sizes.""",
"""print(ml.IdealSimilarity([3, 2]))"""),
'SIM': ("""Shape Interaction Matrix Q = V_r V_r^T (absolute value). Q_ij = 0 for points on different (independent) subspaces. Output: (Q, r).""",
"""M = np.hstack([np.array([[1], [2.]]) @ np.random.randn(1, 5), np.array([[2], [-1.]]) @ np.random.randn(1, 5)])
Q, r = ml.SIM(M)
ml.Show(Q, 'SIM', maxc=10)"""),
'SubspaceClustering': ("""Separates points from K subspaces through the origin (e.g. 2 lines): SIM + spectral clustering.
Reliable on clean / very low-noise data.""",
"""L1 = np.array([[1], [2.]]) @ np.random.randn(1, 40); L2 = np.array([[2], [1.]]) @ np.random.randn(1, 40)
M = np.hstack([L1, L2])
lab = ml.SubspaceClustering(M, 2)
print(lab[:5], lab[-5:])"""),
# ---------------------------------------------------------------- cluster
'KMeansTrace': ("""k-means with initial centers GIVEN (d x K); returns the centers of every iteration (hand-tracing questions).
Output: (labels, final centers, list of center history).""",
"""X = np.array([[1, 2, 8, 9, 1], [1, 1, 8, 9, 2.]])
lab, C, hist = ml.KMeansTrace(X, X[:, [0, 1]])
for i, Ci in enumerate(hist): print('iteration', i, Ci.T.round(2).tolist())
print('labels', lab)"""),
'KMeans536': ("""k-means written by hand (n_init random starts, lowest total distance wins). Output: (labels, centers, inertia).""",
"""X = np.hstack([np.random.randn(2, 30), np.random.randn(2, 30) + 8])
lab, C, inertia = ml.KMeans536(X, 2)
print(np.bincount(lab), C.round(2))"""),
'KNN': ("""k-nearest-neighbour classification: majority label of the k closest training points.""",
"""X = np.array([[0, 1, 0, 8, 9, 8], [0, 0, 1, 8, 8, 9.]]); y = [0, 0, 0, 1, 1, 1]
print(ml.KNN(X, y, np.array([[1, 7], [1, 7.]]), k=3))     # [0 1]"""),
'Agglomerative': ("""Hierarchical clustering: linkage 'single' (closest), 'complete' (farthest), 'average', 'ward'.
Output: (labels for K clusters, merge history [(cluster_a, cluster_b, distance, new size), ...]). Points are numbered from 0.""",
"""X = np.array([[0, 1, 5, 6, 12], [0, 0, 0, 1, 0.]])
lab, hist = ml.Agglomerative(X, K=2, linkage='complete')
print(lab); [print(h) for h in hist]"""),
'Dendrogram': ("""Plots a dendrogram (scipy); labels gives the point names.""",
"""X = np.array([[0, 1, 5, 6, 12], [0, 0, 0, 1, 0.]])
Z = ml.Dendrogram(X, 'single', labels=['1', '2', '3', '4', '5'])"""),
'DBSCAN536': ("""DBSCAN: radius R, neighbour count n_min. Clusters grow from core points, the rest join the nearest core point,
points with no core neighbour are outliers (-1). Output: (labels, core mask).""",
"""X = np.hstack([np.random.randn(2, 30), np.random.randn(2, 30) + 8, [[20], [20]]])
lab, core = ml.DBSCAN536(X, R=2.0, n_min=4)
print('clusters:', len(set(lab[lab >= 0])), 'outliers:', np.sum(lab == -1))"""),
'SpectralClustering': ("""Spectral clustering. Give points X or a ready adjacency A=...; K=None finds K from the eigenvalue gap.
Output: (labels, K, eigenvalues).""",
"""X = np.hstack([np.random.randn(2, 40), np.random.randn(2, 40) + [[9], [0]], np.random.randn(2, 40) + [[4], [8]]])
lab, K, ev = ml.SpectralClustering(X)
print('K =', K, np.bincount(lab))"""),
'MatchLabels': ("""Renames predicted cluster ids to match the true labels (before computing metrics).""",
"""print(ml.MatchLabels([0, 0, 1, 1], [1, 1, 0, 0]))     # [0 0 1 1]"""),
'ConfusionMetrics': ("""Binary confusion matrix [[TP, FN], [FP, TN]] + accuracy, precision, recall, F1.""",
"""print(ml.ConfusionMetrics([1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 1, 0]))"""),
'MetricsFromCounts': ("""Metrics from counts: accuracy = (TP+TN)/total, precision = TP/(TP+FP), recall = TP/(TP+FN), F1.""",
"""print(ml.MetricsFromCounts(TP=50, FN=10, FP=5, TN=35))"""),
# ---------------------------------------------------------------- ransac
'RansacN': ("""Number of RANSAC trials N = log(1-p) / log(1-(1-e)^s). p: desired success probability, e: outlier ratio,
s: points per model (line 2, plane 3).""",
"""print(ml.RansacN(p=0.999, e=0.15, s=2))"""),
'Ransac': ("""Generic RANSAC: fit(Xs) returns a model, dist(model, X) returns distances. Output: (model, inlier mask).""",
"""t = np.linspace(0, 10, 60)
X = np.hstack([np.vstack([t, 3 * t - 2]), np.random.rand(2, 15) * 30])
fit = lambda P: np.polyfit(P[0], P[1], 1)                    # (slope, intercept)
dist = lambda m, P: np.abs(np.polyval(m, P[0]) - P[1])
model, inl = ml.Ransac(X, s=2, fit=fit, dist=dist, thr=0.5)
print(model.round(3), inl.sum())"""),
'FitLine': ("""Line through 2D points with SVD (total least squares). Output: (direction, point on line, normal).""",
"""t = np.linspace(0, 5, 20); P = np.vstack([t, 2 * t + 1])
u, c, nrm = ml.FitLine(P)
print('slope =', round(u[1] / u[0], 3))"""),
'FitPlane': ("""Plane through 3D points with SVD: normal = left singular vector of the smallest singular value. Distance = |n @ (p - c)|.
Output: (normal, point on plane, singular values).""",
"""P = ml.PlanePoints(50, [1, 0, 0], [0, 1, 0])
n, c, s = ml.FitPlane(P)
print(n.round(3), s.round(3))"""),
'RansacLine': ("""RANSAC 2D line: 2 random points -> line -> count inliers -> refit the best with SVD.
Output: (inlier mask, direction, point).""",
"""t = np.linspace(0, 10, 100)
P = np.hstack([np.vstack([t, 2 * t + 1]) + 0.05 * np.random.randn(2, 100), np.random.rand(2, 20) * 20])
inl, u, c = ml.RansacLine(P, thr=0.3)
print('slope', round(u[1] / u[0], 3), 'inliers', inl.sum())"""),
'RansacPlane': ("""RANSAC 3D plane (3 points, cross product). Output: (inlier mask, normal, point).""",
"""P = np.hstack([ml.PlanePoints(100, [1, 0, 0], [0, 1, 0], 0.01), np.random.randn(3, 20) * 5])
inl, n, c = ml.RansacPlane(P, thr=0.1)
print(n.round(3), inl.sum())"""),
'ExtractPlanes': ("""Repeated RANSAC: find the biggest plane, remove its points, repeat. Output: ([(points, normal, point)], outliers).""",
"""from me536utils_getAroom import GetARoom
Room = GetARoom(nWalls=4, addBottom=True, addTop=True, noiseMultiplier=1)[0]
planes, out = ml.ExtractPlanes(Room)
print([p[0].shape[1] for p in planes], out.shape[1])"""),
'RoomEval': ("""Room assignment: walls, floor / ceiling, outliers, volume, surface area (works for rotated rooms too).
For very noisy rooms give the threshold: thr=20.""",
"""from me536utils_getAroom import GetARoom
Room = GetARoom(nWalls=5, addBottom=True, addTop=True, noiseMultiplier=1, outlierPercent=0.02, shuffleColumns=True)[0]
Walls, TopBottom, Outliers, Volume, Area = ml.RoomEval(Room)
print(len(Walls), len(TopBottom), Outliers.shape[1], f'{Volume:.4g}', f'{Area:.4g}')"""),
# ---------------------------------------------------------------- search
'MakeGrid': ("""Cost grid: cost of entering each cell; walls = unpassable cells; costs = special costs {(row, col): cost}.
Cells are 1-based (row, col), row 1 at the top.""",
"""G = ml.MakeGrid(5, 5, walls=[(2, 2), (3, 2)], costs={(4, 3): 2})
ml.ShowGrid(G)"""),
'ShowGrid': ("""Prints the grid: # wall, S start, G goal, * path, number = cost.""",
"""G = ml.MakeGrid(3, 4, walls=[(2, 2)])
r = ml.GridSearch(G, (3, 1), (1, 4), 'bfs')
ml.ShowGrid(G, r['path'], (3, 1), (1, 4))"""),
'GridNeighbors': ("""Reachable neighbours of a cell in move order (default: counter-clockwise from 6 o'clock: down, right, up, left).""",
"""G = ml.MakeGrid(5, 5)
print(ml.GridNeighbors((4, 2), G))      # [(5,2), (4,3), (3,2), (4,1)]"""),
'GridSearch': ("""Grid search. method: 'bfs', 'dfs', 'dls' (limit=L), 'iddfs', 'ucs', 'greedy', 'astar'.
h: 'manhattan' | 'euclid' | a function. Output dict: 'path', 'cost', 'expanded' (expansion order), 'tree' (child -> parent).
Different move order: moves=ml.MOVES_CW12 or your own list [(dr, dc), ...].""",
"""G = ml.MakeGrid(5, 5, walls=[(2, 2), (3, 2), (3, 3), (2, 4)], costs={(4, 3): 3, (4, 4): 3})
for m in ['bfs', 'dfs', 'ucs', 'astar']:
    r = ml.GridSearch(G, (4, 2), (1, 3), m)
    print(m, 'cost', r['cost'], 'expanded', len(r['expanded']), r['path'])
print('BFS expansion order:', ml.GridSearch(G, (4, 2), (1, 3), 'bfs')['expanded'])"""),
'Dijkstra': ("""Shortest paths (no negative weights). Edge: (a, b, w); directed=True for directed. Output: (dist, parent, path(target) function).""",
"""E = [('A', 'B', 4), ('A', 'C', 2), ('B', 'C', 1), ('B', 'D', 5), ('C', 'D', 8), ('D', 'E', 2)]
dist, par, path = ml.Dijkstra(E, 'A')
print(dist, path('E'))"""),
'BellmanFord': ("""Shortest paths allowing negative edges (no negative cycle). Output: (dist, parent, has negative cycle).""",
"""print(ml.BellmanFord([('a', 'b', 4), ('a', 'c', 5), ('c', 'b', -3), ('b', 'd', 2)], 'a'))"""),
'FloydWarshall': ("""Shortest distance between every pair of nodes. Output: (D, node order).""",
"""D, order = ml.FloydWarshall([('A', 'B', 4), ('B', 'C', 1), ('A', 'C', 7)])
ml.Show(D, 'D', rows=order, cols=order)"""),
'Prim': ("""Minimum spanning tree grown from start (always the cheapest edge leaving the tree). Output: (edges, total cost).""",
"""E = [('A', 'B', 4), ('A', 'C', 2), ('B', 'C', 1), ('B', 'D', 5), ('C', 'D', 8)]
print(ml.Prim(E, 'A'))"""),
'Kruskal': ("""Minimum spanning tree: sort edges cheapest first, add the ones that make no cycle. Output: (edges, total cost).""",
"""E = [('A', 'B', 4), ('A', 'C', 2), ('B', 'C', 1), ('B', 'D', 5), ('C', 'D', 8)]
print(ml.Kruskal(E))"""),
'Minimax': ("""Payoff matrix (rows = my actions, columns = opponent, + = gain). Maximin: the row whose worst case is best.
probs = opponent probabilities adds the expected payoff. Action numbers are 0-based.""",
"""P = [[5, -3, 9, -2], [4, -5, -1, 1], [4, 0, -2, -3]]
print(ml.Minimax(P, probs=[0.4, 0.3, 0.2, 0.1]))"""),
# ---------------------------------------------------------------- assignment
'FaceOn': ("""Lost in Space assignment: puts 6 strings on the faces of a cube (recursive). Output: (RES 3 x n, points per face).""",
"""RES, SCount = ml.FaceOn(['Bir', 'Iki', 'Uc', 'Dort', 'Bes', 'Alti'], EdgeSize=5)
print(RES.shape, SCount)"""),
'LoseInHighD': ("""Moves a string or matrix to d dimensions with an orthonormal basis (+ noise). Output: d x n.""",
"""r = ml.LoseInHighD('Well hello', 25)
print(r.shape, np.linalg.matrix_rank(r))"""),
'Halo': ("""Text + an ellipse around it in d dims; projecting on h1, h2 gives the ellipse, d1, d2 the text (0-based, all > 1, none adjacent).""",
"""RES, (h1, h2, d1, d2) = ml.Halo('Almost Over', 33)
U, s, Vt = np.linalg.svd(RES, full_matrices=False)
ml.Plot2D(np.hstack([U[:, [h1, h2]].T @ RES, U[:, [d1, d2]].T @ RES]), f'h={h1},{h2} d={d1},{d2}')"""),
'SortPoints': ("""Clusters and sorts letters (rotated, scaled, noisy, shuffled text). K=-1 finds the number of letters itself.
Output: (sorted matrix, points per letter).""",
"""from bug_numpy_utils import text2mat
T, Tnum = text2mat('ahanda boyle')
V = ml.orth(np.random.rand(2, 2)) @ (T[:2] + 0.3 * np.random.randn(2, T.shape[1]))
V = V[:, np.random.permutation(V.shape[1])]
Ms, num = ml.SortPoints(V, len(Tnum))
print(num == Tnum or num == Tnum[::-1]); ml.ColorizeChars(Ms, num, 'letters')"""),
'ColorizeChars': ("""Plots 2 x n points; with Mnum consecutive groups get different colors.""",
"""ml.ColorizeChars(np.random.randn(2, 40), [20, 20], 'two colors')"""),
}


def Guide(topic=None):
    '''Prints the usage guide (ml.Guide()) or one topic with all its examples (ml.Guide('graph')).'''
    if topic is None:
        print(_GUIDE_INTRO)
        return
    key = _TOPIC_ALIASES.get(topic.lower(), topic.lower())
    names = _GUIDE_TOPICS.get(key)
    if names is None:
        print(f"Unknown topic {topic!r}. Topics: {', '.join(_GUIDE_TOPICS)}")
        return
    print(f'========== {key} ==========')
    for n in names:
        Example(n)


def Example(name, run=False):
    '''Prints what a function does and a copy-paste example; run=True also executes the example.'''
    if name not in _EXAMPLES:
        print(f'No function named {name!r}. Functions mentioning it:')
        Find(name)
        return
    desc, code = _EXAMPLES[name]
    print(f'--- ml.{name}')
    print(desc.strip())
    print('Example:')
    print('    ' + code.strip().replace('\n', '\n    '))
    print()
    if run:
        import sys
        ns = {'np': np, 'ml': sys.modules[__name__]}
        try:
            import matplotlib.pyplot as plt
            ns['plt'] = plt
        except Exception:
            pass
        exec(code, ns)


def Find(word):
    '''Lists functions whose name, guide description or docstring contains `word` (case-insensitive).'''
    w = word.lower()
    g = globals()
    found = []
    for n in sorted(set(_EXAMPLES) | set(__all__)):
        text = (n + ' ' + _EXAMPLES.get(n, ('', ''))[0] + ' ' + (getattr(g.get(n), '__doc__', '') or '')).lower()
        if w in text:
            found.append(n)
    for n in found:
        first = _EXAMPLES[n][0].strip().split('\n')[0] if n in _EXAMPLES else (g[n].__doc__ or '').strip().split('\n')[0]
        print(f'  {n:26s} {first}')
    if not found:
        print('Nothing found. See ml.Guide() for the topics.')
    return found


# ============================================================ index
_TOPICS = [
    ('Guide', ['Guide', 'Example', 'Find']),
    ('Display / data', ['Show', 'Plot2D', 'Plot3D', 'PlotSV', 'LoadNpy', 'ColorizeChars']),
    ('Week 3-4 vectors, bases, spaces', ['ChangeOfBasis', 'SolveInfo', 'Spaces', 'ProjMatrix', 'ProjectOnto',
        'Reflect', 'GramSchmidt', 'QRBasis', 'Householder', 'IsOrthonormal', 'OuterSum', 'Norms',
        'CompareNorms', 'MatNorms', 'SingularValuesOfSymbolic']),
    ('Week 4 subspaces', ['Basis', 'SubspaceRelation', 'PrincipalAngles', 'Intersection',
        'RemovePrincipalDirection', 'RandomRankMatrix', 'RankProductBounds', 'RankProductSim']),
    ('Week 5 SVD', ['ZeroMean', 'SVDk', 'Coords', 'SVDInfo', 'EnergyRank', 'RankGap', 'RankThreshold',
        'RankKnownNoise', 'SVDvsEig', 'ConditionNumber']),
    ('Week 6 pinv, PCA, LDA, CUR', ['PseudoInverse', 'LeastSquares', 'PCA', 'LDA', 'Normalize', 'Mahalanobis',
        'CURExact', 'CUR', 'CUR536', 'CURFill', 'SVD536', 'CircleInHighD', 'PlanePoints']),
    ('Lift / recover / align', ['Lift', 'Recover', 'Procrustes', 'MapCheck', 'ToPlane', 'GridAngle', 'ReadText']),
    ('Similarity and graphs', ['Sigmoid', 'SimilarityMatrix', 'IdealSimilarity', 'SIM', 'PairDist2',
        'SimilarityGraph', 'AdjFromEdges', 'DegreeMatrix', 'IncidenceMatrix', 'Laplacian',
        'CountComponents', 'Fiedler', 'CutEdges', 'ConnectedGroups']),
    ('Week 7-8 clustering', ['KMeans536', 'KMeansTrace', 'KNN', 'Agglomerative', 'Dendrogram', 'DBSCAN536',
        'SpectralClustering', 'SubspaceClustering', 'SortPoints', 'MatchLabels', 'ConfusionMetrics',
        'MetricsFromCounts']),
    ('RANSAC / planes / room', ['RansacN', 'Ransac', 'FitLine', 'FitPlane', 'RansacLine', 'RansacPlane',
        'ExtractPlanes', 'RoomEval']),
    ('Week 9 search', ['MakeGrid', 'ShowGrid', 'GridNeighbors', 'GridSearch', 'Dijkstra', 'BellmanFord',
        'FloydWarshall', 'Prim', 'Kruskal', 'Minimax']),
    ('Assignments', ['FaceOn', 'LoseInHighD', 'Halo']),
]


def Index(topic=None):
    '''Prints every function grouped by topic with the first line of its docstring.'''
    g = globals()
    for name, funcs in _TOPICS:
        if topic and topic.lower() not in name.lower():
            continue
        print(f'\n== {name}')
        for f in funcs:
            doc = (g[f].__doc__ or '').strip().split('\n')[0]
            print(f'  {f:26s} {doc}')


__all__ = sorted({f for _, fs in _TOPICS for f in fs} | {'Index'})
