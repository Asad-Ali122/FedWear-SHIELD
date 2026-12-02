"""DF-Shield (reputation-based screening that works under secure aggregation),
robust-aggregation baselines (Median, Trimmed mean, Krum, Multi-Krum, FLTrust) and the attacks."""
from .config import *
from .config import _norm


def _js(p, q, eps=1e-8):
    p = np.clip(p, eps, 1); q = np.clip(q, eps, 1); m = 0.5 * (p + q)
    return 0.5 * np.sum(p * np.log(p / m), -1) + 0.5 * np.sum(q * np.log(q / m), -1)

def _robust_z(v, floor_frac=0.05, floor_abs=1e-6):
    med = np.median(v); mad = np.median(np.abs(v - med))
    return (v - med) / (1.4826 * max(mad, floor_frac * abs(med), floor_abs))

DF_DEBUG = None
def df_shield(ids, norms, fps, cfg, fp_global=None, gains=None, rep=None, probe_y=None, max_exclude=None, progress=0.0):
    """DF-Shield v3. Per round, each uploading device produces EVIDENCE (True/False) from five checks that use
    only statistics compatible with secure aggregation (one scalar norm, one scalar own-validation gain and a
    soft-label fingerprint on the public probe; the update itself is never revealed):
      (a) self-audit : the update raises the device's OWN validation loss (smoothed ratio to the loss of the
                       model it received) above a tolerance that grows with training progress AND above the
                       cohort median; loss, not macro-F1, because small validation sets make F1 too noisy.
      (a') probe audit: robust z of the cross-entropy of the fingerprint against the public probe LABELS > k,
                       computed by the SERVER from the fingerprint, so it needs no trust in the device
                       (the probe is the labelled public calibration set).
      (b) norm       : two-sided robust z > k  (amplified updates, and suspiciously small ALIE-type updates)
      (c) fingerprint: robust z of JS divergence from the consensus > k   (behavioural outliers, label flips)
      (d) shift      : robust z of 1 - cos(prediction shift, median shift) > k   (updates that push predictions
                       against the majority, e.g. norm-matched sign flips)
      (e) sybil      : the fingerprint is a near-duplicate of another device's (colluding attackers send
                       the same vector; honest non-IID devices never do)
    Evidence is accumulated in a per-device REPUTATION r <- beta*r + (1-beta)*evidence, because faulty devices
    stay faulty. A device is excluded only on repeated evidence (r > rep_thr), or at once if its update is
    non-finite or at least `instant_checks` checks agree in the same round; r also down-weights the device
    client-side before masking.
    All thresholds are dimensionless (z-scores, relative duplicates, F1 points)."""
    m = len(ids); rep = {} if rep is None else rep
    if m < 4: return set(), {}, rep
    k = cfg['k']
    ev = np.zeros(m, bool); why = [[] for _ in range(m)]
    # a poisoned update can corrupt BatchNorm statistics and produce NaN/inf outputs; that is itself evidence,
    # and it must never contaminate the statistics of the other devices (NaN > k is always False)
    Fp = np.stack(fps).astype(np.float64)
    nonfinite = ~np.isfinite(Fp).reshape(m, -1).all(1) | ~np.isfinite(np.asarray(norms, float))
    Fp[~np.isfinite(Fp)] = 1.0 / Fp.shape[-1]
    Fp = np.clip(Fp, 1e-8, 1); Fp = Fp / Fp.sum(-1, keepdims=True)
    nv = np.asarray(norms, float); nv[~np.isfinite(nv)] = np.nanmax(np.where(np.isfinite(nv), nv, np.nan)) * 1e3 if np.isfinite(nv).any() else 1.0
    zn = _robust_z(nv)
    cons = np.median(Fp, 0); cons = cons / cons.sum(-1, keepdims=True)
    js = np.array([_js(Fp[i], cons).mean() for i in range(m)]); zf = _robust_z(js, floor_abs=cfg.get('js_floor', 0.01))
    zs = np.zeros(m)
    if fp_global is not None:
        Sh = (Fp - fp_global[None]).reshape(m, -1); ref = np.median(Sh, 0); rn = np.linalg.norm(ref)
        if rn > 1e-9:
            zs = _robust_z(1.0 - Sh @ ref / (np.linalg.norm(Sh, axis=1) * rn + 1e-12), floor_abs=0.05)
    J = np.full((m, m), np.inf)
    for i in range(m):
        for j in range(i + 1, m): J[i, j] = J[j, i] = _js(Fp[i], Fp[j]).mean()
    minJ = J.min(1); med_minJ = np.median(minJ)
    checks = [('non-finite', nonfinite), ('norm', np.abs(zn) > k), ('fingerprint', zf > k), ('shift', zs > k),
              ('sybil', minJ < cfg['sybil_frac'] * med_minJ)]
    if gains is not None and len(gains) == m:
        # gains = (L_uploaded + eps) / (L_received + eps): a SMOOTHED loss ratio, so near-zero losses late in
        # training cannot blow it up. The tolerance grows with training progress (local models fit their own
        # small validation sets more tightly later on), and a device is only flagged if it is also clearly
        # worse than the cohort median in that round.
        g = np.asarray(gains, float)
        tol = cfg['audit_tol'] + (cfg.get('audit_tol_late', cfg['audit_tol']) - cfg['audit_tol']) * float(np.clip(progress, 0, 1))
        checks.append(('self-audit', (g > 1.0 + tol) & (g > np.median(g) + tol)))
    zp = np.zeros(m); pratio = np.ones(m)
    if probe_y is not None and len(probe_y) == Fp.shape[1]:
        _ce = lambda P: -np.log(np.clip(P[np.arange(len(probe_y)), probe_y], 1e-8, 1)).mean()
        pce = np.array([_ce(Fp[i]) for i in range(m)])
        zp = _robust_z(pce, floor_abs=cfg.get('probe_floor', 0.05)); checks.append(('probe-audit', zp > k))
    nhit = np.zeros(m, int)
    for name, hit in checks:
        ev |= hit; nhit += hit.astype(int)
        for i in np.where(hit)[0]: why[i].append(name)
    b = cfg['rep_beta']
    for i, c in enumerate(ids):
        rep[c] = b * rep.get(c, 0.0) + (1 - b) * float(ev[i])
    # excluded only on REPEATED evidence (reputation above rep_thr needs suspicious rounds in a row), or at once
    # for a broken (non-finite) update or when at least `instant_checks` independent checks agree this round
    flagged = [c for i, c in enumerate(ids)
               if rep[c] > cfg['rep_thr'] or nonfinite[i] or nhit[i] >= cfg.get('instant_checks', 3)]
    cap = int(np.floor(cfg['max_frac'] * m))
    if max_exclude is not None: cap = min(cap, max(0, max_exclude))   # never exclude more than SecAgg can recover
    if len(flagged) > cap: flagged = sorted(flagged, key=lambda c: -rep[c])[:cap]
    info = dict(z_norm=zn.tolist(), z_fp=zf.tolist(), z_shift=zs.tolist(), z_probe=zp.tolist(), probe_ratio=pratio.tolist(), evidence=ev.tolist(),
                why=why, rep=[rep[c] for c in ids])
    return set(flagged), info, rep

def robust_rule(rule, D, w, n_byz, root_delta=None):
    """D: [m, d] update matrix; w: [m] size weights (sum 1). Returns aggregated update [d]."""
    m = D.shape[0]
    if rule == 'fedavg': return (D * w[:, None]).sum(0)
    if rule == 'median': return D.median(0).values
    if rule == 'trimmed':
        b = max(1, int(np.floor(0.2 * m))) if m > 4 else 0
        srt = D.sort(0).values
        return srt[b:m - b].mean(0) if m - 2 * b > 0 else srt.mean(0)
    if rule in ('krum', 'multikrum'):
        f = max(n_byz, 1); k = max(1, m - f - 2)
        dist = torch.cdist(D, D) ** 2
        scores = torch.stack([dist[i][torch.arange(m, device=D.device) != i].sort().values[:k].sum() for i in range(m)])
        order = scores.argsort()
        sel = order[:1] if rule == 'krum' else order[:max(1, m - f)]
        return D[sel].mean(0)
    if rule == 'fltrust':
        g0 = root_delta; g0n = g0.norm() + 1e-12
        cos = (D @ g0) / (D.norm(dim=1) * g0n + 1e-12)
        ts = F.relu(cos)
        if ts.sum() <= 0: return torch.zeros_like(g0)
        Dn = D * (g0n / (D.norm(dim=1, keepdim=True) + 1e-12))
        return (ts[:, None] * Dn).sum(0) / ts.sum()
    raise ValueError(rule)

def alie_z(n, f):
    s = int(np.floor(n / 2 + 1)) - f
    return float(_norm.ppf(max((n - s) / n, 0.51)))

def apply_update_attack(kind, deltas, attackers, benign):
    if not attackers or kind in (None, 'label_flip'): return deltas
    B = torch.stack([deltas[c] for c in benign]) if benign else None
    mu = B.mean(0) if B is not None else 0; sd = B.std(0) if (B is not None and len(benign) > 1) else 0
    med_norm = float(B.norm(dim=1).median()) if B is not None else 1.0
    out = dict(deltas)
    for c in attackers:
        if kind == 'sign_flip_x5':        out[c] = -5.0 * deltas[c]
        elif kind == 'sign_flip_matched': out[c] = -deltas[c]
        elif kind == 'gaussian_matched':  r = torch.randn_like(deltas[c]); out[c] = r / r.norm() * med_norm
        elif kind == 'alie':              out[c] = mu - alie_z(len(deltas), len(attackers)) * sd
        elif kind == 'ipm':               out[c] = -0.5 * mu
        else: raise ValueError(kind)
    return out
