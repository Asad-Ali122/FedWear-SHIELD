"""RS-SecAgg: recoverable, privately weighted secure aggregation over a fixed-point ring.

* Pairwise masks from Diffie-Hellman agreement (simulated in a 127-bit prime field; X25519 in deployment).
* Arithmetic in the ring of 32-bit integers with 20 fractional bits: masks cancel exactly.
* Each client Shamir-shares its secret (t-of-n). Clients that drop out after masking, or that DF-Shield
  excludes after upload, are removed by reconstructing their secret from at least t survivors.
"""
from .config import *


P_FIELD = 2 ** 127 - 1; G_GEN = 3

def _shamir_share(secret, holders, t, rng):
    coeffs = [secret] + [rng.randrange(1, P_FIELD) for _ in range(t - 1)]
    shares = {}
    for i, h in enumerate(holders):
        x = i + 1; y = 0
        for c in reversed(coeffs): y = (y * x + c) % P_FIELD
        shares[h] = (x, y)
    return shares

def _shamir_reconstruct(pts):
    s = 0
    for j, (xj, yj) in enumerate(pts):
        num, den = 1, 1
        for m, (xm, _) in enumerate(pts):
            if m != j: num = num * (-xm) % P_FIELD; den = den * (xj - xm) % P_FIELD
        s = (s + yj * num * pow(den, P_FIELD - 2, P_FIELD)) % P_FIELD
    return s

class RSSecAgg:
    def __init__(self, ring_bits=32, frac_bits=20, threshold_frac=0.5, seed=0):
        self.M = 2 ** ring_bits; self.SCALE = 2 ** frac_bits; self.tf = threshold_frac
        self.rng = random.Random(seed); self.log = []

    def _mask(self, shared_secret, D):
        seed = int(hashlib.sha256(str(shared_secret).encode()).hexdigest()[:15], 16)
        g = torch.Generator(); g.manual_seed(seed)
        return torch.randint(0, self.M, (D,), generator=g, dtype=torch.int64)

    def aggregate(self, payloads, participants, dropped=(), excluded=()):
        """payloads: {cid: float vector} for clients that UPLOADED (participants minus dropped).
        Returns (sum over survivors as float vector on DEVICE, info) or (None, info) if aborted."""
        t0 = time.time()
        part = sorted(participants); D = next(iter(payloads.values())).numel()
        sk = {c: self.rng.randrange(2, P_FIELD - 2) for c in part}
        pk = {c: pow(G_GEN, sk[c], P_FIELD) for c in part}
        t = max(2, int(math.floor(self.tf * len(part))) + 1)
        shares = {c: _shamir_share(sk[c], part, t, self.rng) for c in part}
        # --- client side: encode + mask ---
        lim = (self.M // 2) / self.SCALE
        tot = sum(float(v.abs().max()) for v in payloads.values())
        if tot >= lim:
            print(f'  [RS-SecAgg] warning: |sum| bound {tot:.1f} >= ring limit {lim:.1f}; values clipped')
        masks = {}
        def pair(i, j):
            k = (min(i, j), max(i, j))
            if k not in masks: masks[k] = self._mask(pow(pk[k[1]], sk[k[0]], P_FIELD), D)
            return masks[k]
        msgs = {}
        for i, v in payloads.items():
            q = torch.round(v.detach().float().cpu().clamp(-lim / len(payloads), lim / len(payloads)) * self.SCALE).to(torch.int64)
            y = torch.remainder(q, self.M)
            for j in part:
                if j == i: continue
                y = y + pair(i, j) if i < j else y - pair(i, j)
                y = torch.remainder(y, self.M)
            msgs[i] = y
        # --- server side: sum survivors, recover masks of dropped / excluded ---
        survivors = [c for c in part if c in msgs and c not in set(excluded)]
        gone = [c for c in part if c not in survivors]
        if len(survivors) < t:
            return None, dict(aborted=True, survivors=len(survivors), t=t)
        S = torch.zeros(D, dtype=torch.int64)
        for i in survivors: S = torch.remainder(S + msgs[i], self.M)
        for j in gone:
            sk_j = _shamir_reconstruct([shares[j][h] for h in survivors[:t]])
            assert sk_j == sk[j]
            for i in survivors:
                m = self._mask(pow(pk[i], sk_j, P_FIELD), D)
                S = torch.remainder(S - m if i < j else S + m, self.M)
        S = torch.where(S >= self.M // 2, S - self.M, S).double() / self.SCALE
        info = dict(aborted=False, survivors=len(survivors), recovered=len(gone), t=t, time_s=time.time() - t0,
                    bytes_per_client=D * (int(math.log2(self.M)) // 8) + len(part) * 2 * 16 + 32)
        return S.float().to(DEVICE), info

# self-check: exact sum with 2 dropped + 1 excluded client
