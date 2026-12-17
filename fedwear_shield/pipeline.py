"""Experimental pipeline: loads the configured dataset, builds the federated partition and defines
the federated engine (eight baselines, FedWear-SHIELD and the Byzantine defences).

Importing this module loads the data (as configured in fedwear_shield.config), so set the
FEDWEAR_* environment variables, or use the scripts in experiments/, before importing it.
"""
from .config import *
from .config import _norm
from .datasets import *
from .datasets import _runs, _clean
from .models import *
from .secagg import *
from .dfshield import *
from .dfshield import _js, _robust_z

# ----------------------------------------------------------------------------- data
_t0 = time.time()
if DATASET == 'pamap2':
    RAW, CLASS_NAMES, GROUPS = load_pamap2(DATA_ROOT, DS_CFG['downsample'], DS_CFG.get('sensors', 'wrist'))
elif DATASET == 'mhealth':
    RAW, CLASS_NAMES, GROUPS = load_mhealth(DATA_ROOT, DS_CFG['downsample'])
else:
    RAW, CLASS_NAMES, GROUPS = load_wisdm(DATA_ROOT, DS_CFG['downsample'])
assert len(RAW) > 0, f'No subjects found under {DATA_ROOT}. Check DATA_ROOT in Cell 2.'
NC = len(CLASS_NAMES); GROUP_NAMES = list(GROUPS.keys()); GROUP_IDX = [GROUPS[g] for g in GROUP_NAMES]
print(f'Loaded {len(RAW)} subjects, {NC} classes, sensor groups {GROUP_NAMES} in {time.time()-_t0:.0f}s')

def build_fed(subject_ids, seed=0):
    W, S = DS_CFG['window'], DS_CFG['step']; gap = W // 4
    rng = np.random.RandomState(seed)
    clients, pubX, pubY = {}, [], []
    for sid in subject_ids:
        r = window_subject(RAW[sid], W, S, CFG['split'], gap)
        Xtr, ytr = r['train']
        if len(ytr) < 10:
            print(f'  subject {sid}: only {len(ytr)} train windows -> not a client'); continue
        keep = np.ones(len(ytr), bool)
        for c in np.unique(ytr):
            idx = np.where(ytr == c)[0]
            if len(idx) >= CFG['public_per_class'] + 5:
                keep[rng.choice(idx, CFG['public_per_class'], replace=False)] = False
        sc = StandardScaler().fit(Xtr[keep].reshape(-1, Xtr.shape[2]))
        tf = lambda X: sc.transform(X.reshape(-1, X.shape[2])).reshape(X.shape).astype(np.float32) if len(X) else X
        pubX.append(tf(Xtr[~keep])); pubY.append(ytr[~keep])
        counts = np.bincount(ytr[keep], minlength=NC)
        clients[sid] = dict(Xtr=tf(Xtr[keep]), ytr=ytr[keep], Xva=tf(r['val'][0]), yva=r['val'][1],
                            Xte=tf(r['test'][0]), yte=r['test'][1], counts=counts, scaler=sc)
    PX = np.concatenate(pubX) if pubX else np.zeros((0, W, len(sum(GROUP_IDX, []))), np.float32)
    PY = np.concatenate(pubY) if pubY else np.zeros(0, np.int64)
    return dict(clients=clients, public=dict(X=PX, y=PY), W=W)

def to_device_fed(fed):
    total = sum(c['Xtr'].nbytes + c['Xva'].nbytes + c['Xte'].nbytes for c in fed['clients'].values())
    dev = DEVICE if total < 1.5e9 else torch.device('cpu')
    for c in fed['clients'].values():
        for k in ('Xtr', 'Xva', 'Xte'):
            c[k + '_t'] = torch.from_numpy(c[k]).to(dev)
        for k in ('ytr', 'yva', 'yte'):
            c[k + '_t'] = torch.from_numpy(c[k]).to(dev)
    fed['public']['X_t'] = torch.from_numpy(fed['public']['X']).to(DEVICE)
    fed['public']['y_t'] = torch.from_numpy(fed['public']['y']).to(DEVICE)
    return fed

FED = to_device_fed(build_fed(sorted(RAW.keys())))
CLIENT_IDS = sorted(FED['clients'].keys())
C_IN = FED['clients'][CLIENT_IDS[0]]['Xtr'].shape[2]
print(f'{len(CLIENT_IDS)} clients | {C_IN} channels | window {FED["W"]} | public set {len(FED["public"]["y"])} windows')
_rows = []
for cid in CLIENT_IDS:
    c = FED['clients'][cid]
    _rows.append(dict(client=cid, train=len(c['ytr']), val=len(c['yva']), test=len(c['yte']),
                      classes_train=int((c['counts'] > 0).sum()), classes_test=len(np.unique(c['yte']))))
CLIENT_TABLE = pd.DataFrame(_rows); print(CLIENT_TABLE.to_string(index=False))
CLIENT_TABLE.to_csv(os.path.join(TAB_DIR, 'client_statistics.csv'), index=False)

# leakage self-check: no identical window may appear in two splits of the same client
for cid in CLIENT_IDS[:3]:
    c = FED['clients'][cid]
    h = lambda X: set(hashlib.md5(x.tobytes()).hexdigest() for x in X)
    assert not (h(c['Xtr']) & h(c['Xte'])) and not (h(c['Xva']) & h(c['Xte'])), 'split leakage!'
print('Leakage self-check passed (no shared windows between train/val/test).')


def make_model(name):
    return build_model(name, C_IN, NC, FED['W'], CFG['dast_base'])


# ----------------------------------------------------------------------------- helpers
def float_keys(model): return [k for k, v in model.state_dict().items() if torch.is_floating_point(v)]
def bn_key_set(model):
    names = [n for n, m in model.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    return set(k for k in model.state_dict() if any(k.startswith(n + '.') for n in names))

def sd_to_vec(sd, keys): return torch.cat([sd[k].detach().float().reshape(-1) for k in keys])
def vec_to_sd(vec, ref_sd, keys):
    out, i = OrderedDict(), 0
    for k in keys:
        n = ref_sd[k].numel(); out[k] = vec[i:i + n].view_as(ref_sd[k]).to(ref_sd[k].dtype); i += n
    return out

def key_mask(model, keys, pred):
    sd = model.state_dict()
    return torch.cat([torch.full((sd[k].numel(),), 1.0 if pred(k) else 0.0) for k in keys]).to(DEVICE)

def load_vec(model, vec, keys, extra=None):
    sd = model.state_dict(); new = vec_to_sd(vec, sd, keys)
    if extra: new.update(extra)
    model.load_state_dict(new, strict=False)

def apply_missing(xb, gidx):
    """Zero (= mean-impute, data are standardised) one sensor group per window; gidx = -1 keeps all."""
    if gidx is None: return xb
    xb = xb.clone()
    for g in np.unique(gidx):
        if g < 0: continue
        rows = torch.as_tensor(np.where(gidx == g)[0], device=xb.device)
        xb[rows[:, None], :, torch.as_tensor(GROUP_IDX[g], device=xb.device)[None, :]] = 0.0
    return xb

def missing_masks(seed, p):
    rng = np.random.RandomState(10_000 + seed)
    out = {}
    for cid in CLIENT_IDS:
        n = len(FED['clients'][cid]['yte'])
        g = rng.randint(0, len(GROUP_IDX), n); g[rng.rand(n) >= p] = -1
        out[cid] = g
    return out

@torch.no_grad()
def predict(model, X, gidx=None, bs=256):
    model.eval(); out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEVICE)
        xb = apply_missing(xb, None if gidx is None else gidx[i:i + bs])
        out.append(model(xb)[0].argmax(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0, np.int64)

def metrics(y, p):
    return dict(accuracy=float(accuracy_score(y, p)), f1_macro=float(f1_score(y, p, average='macro', zero_division=0)),
                f1_weighted=float(f1_score(y, p, average='weighted', zero_division=0)),
                balanced_acc=float(balanced_accuracy_score(y, p)), kappa=float(cohen_kappa_score(y, p)),
                mcc=float(matthews_corrcoef(y, p)))

def evaluate(model_for, masks=None, split='te'):
    """model_for(cid) returns the model deployed on client cid (global, or personalised)."""
    ys, ps, per = [], [], {}
    for cid in CLIENT_IDS:
        c = FED['clients'][cid]; X, y = c[f'X{split}_t'], c[f'y{split}']
        if len(y) == 0: continue
        p = predict(model_for(cid), X, None if masks is None else masks[cid])
        ys.append(y); ps.append(p)
        if len(np.unique(y)) >= 2 and len(y) >= 5:       # client-level stats need >= 2 classes
            per[cid] = float(f1_score(y, p, average='macro', zero_division=0))
    y, p = np.concatenate(ys), np.concatenate(ps)
    m = metrics(y, p); m['per_client_f1'] = per
    m['cm'] = confusion_matrix(y, p, labels=list(range(NC))).tolist()
    return m


# ----------------------------------------------------------------------------- federated engine
#   local recipe            server rule
#   fedavg   CE               size-weighted mean            (McMahan 2017)
#   fedavgm  CE               mean + server momentum         (Hsu 2019)
#   fedprox  CE + prox        mean                           (Li 2020)
#   scaffold CE + c-c_i       mean + control variates        (Karimireddy 2020)
#   fedbn    CE               mean of non-BN layers          (Li 2021)
#   feddyn   CE + dyn reg     dynamic regularisation         (Acar 2021)
#   moon     CE + contrastive mean                           (Li 2021)
#   fedlc    calibrated CE    mean                           (Zhang 2022)
#   ditto    CE (+personal)   mean, personalised eval        (Li 2021)  [optional]
#   ours     CAL + MSA        PQA + DF-Shield + RS-SecAgg + server momentum
#   byz_<rule>  CAL + MSA     robust rule on plaintext updates (Byzantine study only)

def sensor_group_dropout(xb, p):
    if p <= 0: return xb
    B = xb.shape[0]; hit = torch.rand(B, device=xb.device) < p
    if not hit.any(): return xb
    xb = xb.clone(); g = torch.randint(0, len(GROUP_IDX), (B,), device=xb.device)
    for gi, ch in enumerate(GROUP_IDX):
        rows = torch.where(hit & (g == gi))[0]
        if len(rows): xb[rows[:, None], :, torch.as_tensor(ch, device=xb.device)[None, :]] = 0.0
    return xb

def local_train(model, cid, recipe, st, epochs, flip=False, opts=None, gmodel=None, prevmodel=None):
    c = FED['clients'][cid]; X, y = c['Xtr_t'], c['ytr_t']
    if flip: y = (NC - 1) - y
    opt = torch.optim.Adam(model.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    names = [n for n, _ in model.named_parameters()]
    if recipe in ('prox', 'dyn', 'ditto'):
        anchor = {n: p.detach().clone() for n, p in (gmodel if recipe == 'ditto' else model).named_parameters()}
    if recipe == 'ours' and opts['coverage']:
        log_prior = client_log_prior(cid, opts.get('coverage_mode', 'absent'))
    if recipe == 'lc':
        lc_off = CFG['fedlc_tau'] * torch.as_tensor(np.maximum(c['counts'], 1), dtype=torch.float32, device=DEVICE) ** -0.25
    steps, n, bs = 0, len(y), CFG['batch_size']
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=X.device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2: continue
            xb, yb = X[idx].to(DEVICE), y[idx].to(DEVICE)
            if recipe == 'ours': xb = sensor_group_dropout(xb, opts['sensor_dropout'])
            opt.zero_grad()
            logits, feat = model(xb)
            if recipe == 'ours' and opts['coverage']: loss = F.cross_entropy(logits + log_prior, yb)
            elif recipe == 'lc':                      loss = F.cross_entropy(logits - lc_off, yb)
            else:                                     loss = F.cross_entropy(logits, yb)
            if recipe in ('prox', 'ditto'):
                lam = CFG['fedprox_mu'] if recipe == 'prox' else CFG['ditto_lambda']
                loss = loss + 0.5 * lam * sum(((p - anchor[nm]) ** 2).sum() for nm, p in model.named_parameters())
            if recipe == 'dyn':
                gi = st['dyn_grad'][cid]; a = CFG['feddyn_alpha']
                loss = loss - sum((p * gi[nm]).sum() for nm, p in model.named_parameters()) \
                       + 0.5 * a * sum(((p - anchor[nm]) ** 2).sum() for nm, p in model.named_parameters())
            if recipe == 'moon':
                with torch.no_grad():
                    zg = gmodel(xb)[1]; zp = prevmodel(xb)[1]
                pos = F.cosine_similarity(feat, zg, -1) / CFG['moon_tau']
                neg = F.cosine_similarity(feat, zp, -1) / CFG['moon_tau']
                loss = loss + CFG['moon_mu'] * F.cross_entropy(torch.stack([pos, neg], 1),
                                                             torch.zeros(len(yb), dtype=torch.long, device=DEVICE))
            loss.backward()
            if recipe == 'scaffold':
                for nm, p in model.named_parameters():
                    if p.grad is not None: p.grad.add_(st['c_glob'][nm] - st['c_loc'][cid][nm])
            nn.utils.clip_grad_norm_(model.parameters(), CFG['grad_clip'])
            opt.step(); steps += 1
    return steps

METHOD_SPEC = {
    'fedavg':   ('ce', 'mean'),     'fedavgm': ('ce', 'mom'),    'fedprox': ('prox', 'mean'),
    'scaffold': ('scaffold', 'scaffold'), 'fedbn': ('ce', 'bn'), 'feddyn': ('dyn', 'dyn'),
    'moon':     ('moon', 'mean'),   'fedlc':   ('lc', 'mean'),   'ditto':   ('ce', 'mean'),
    'ours':     ('ours', 'ours'),
}
METHOD_LABEL = {'fedavg': 'FedAvg', 'fedavgm': 'FedAvgM', 'fedprox': 'FedProx', 'scaffold': 'SCAFFOLD',
                'fedbn': 'FedBN', 'feddyn': 'FedDyn', 'moon': 'MOON', 'fedlc': 'FedLC', 'ditto': 'Ditto',
                'ours': 'FedWear-SHIELD (ours)'}

def local_val_f1(model, cid, flip=False):
    c = FED['clients'][cid]
    if len(c['yva']) == 0: return 0.0
    yv = (NC - 1) - c['yva'] if flip else c['yva']
    return float(f1_score(yv, predict(model, c['Xva_t']), average='macro', zero_division=0))

@torch.no_grad()
def local_val_loss(model, cid, flip=False, log_prior=None):
    c = FED['clients'][cid]
    if len(c['yva']) == 0: return 0.0
    model.eval(); tot = 0.0; X = c['Xva_t']; y = torch.as_tensor((NC - 1) - c['yva'] if flip else c['yva'], device=DEVICE)
    for i in range(0, len(y), 256):
        lg = model(X[i:i + 256].to(DEVICE))[0]
        if log_prior is not None: lg = lg + log_prior
        tot += float(F.cross_entropy(lg, y[i:i + 256], reduction='sum'))
    return tot / len(y)

def client_log_prior(cid, mode='absent'):
    """CAL logit offset used during local training.
    'absent' : only activities the device has never recorded get a large negative offset, so local training
               does not push their logits down (it cannot learn them, but it should not forget them);
               recorded activities are trained with plain cross-entropy.
    'prior'  : full balanced-softmax offset log(pi_c) for every class."""
    cnt = torch.as_tensor(FED['clients'][cid]['counts'], dtype=torch.float32, device=DEVICE)
    if mode == 'prior': return torch.log(cnt / cnt.sum() + 1e-6)
    return torch.where(cnt > 0, torch.zeros_like(cnt), torch.full_like(cnt, -12.0))

def quality_score(model, cid, opts, flip=False, f1v=None):
    """Computed on-device by the attested client runtime on the model it actually uploads (same trust
    assumption as the norm and fingerprint), so a poisoned update cannot claim a high weight."""
    c = FED['clients'][cid]
    f1v = local_val_f1(model, cid, flip) if f1v is None else f1v
    p = c['counts'] / max(c['counts'].sum(), 1); p = p[p > 0]
    H = float(-(p * np.log(p)).sum() / np.log(NC))
    sz = min(1.0, math.log1p(c['counts'].sum()) / math.log1p(DS_CFG['n_ref']))
    q = opts['alpha'] * f1v + opts['beta'] * H + opts['gamma'] * sz
    return math.exp(opts['tau'] * q)                         # bounded in [1, e^tau]

def run_fl(method, backbone, seed, rounds=None, scenario='ideal', opts=None, exp='main',
           attack=None, attack_frac=None, track=True, verbose=False, ckpt_path=None):
    rounds = rounds or CFG['rounds']; sc = SCENARIOS[scenario]
    attack = sc['attack'] if attack is None else attack
    attack_frac = sc['attack_frac'] if attack_frac is None else attack_frac
    if method.startswith('byz_'): recipe, rule = 'ours', method[4:]
    else: recipe, rule = METHOD_SPEC[method]
    if recipe == 'ours': opts = dict(CFG['ours'], **(opts or {}))
    set_seed(seed)
    model = make_model(backbone); gmodel = make_model(backbone) if recipe in ('moon',) or method == 'ditto' else None
    prevmodel = make_model(backbone) if recipe == 'moon' else None
    FK = float_keys(model); gsd0 = copy.deepcopy(model.state_dict())
    gvec = sd_to_vec(gsd0, FK).to(DEVICE)
    pset = set(n for n, _ in model.named_parameters())
    pmask = key_mask(model, FK, lambda k: k in pset)
    bnk = bn_key_set(model); bnmask = key_mask(model, FK, lambda k: k in bnk)
    pnames = [n for n, _ in model.named_parameters()]
    st = dict(mom=torch.zeros_like(gvec), personal={}, prev={}, bn={})
    if rule == 'scaffold':
        st['c_glob'] = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        st['c_loc'] = {c: {n: torch.zeros_like(p) for n, p in model.named_parameters()} for c in CLIENT_IDS}
    if rule == 'dyn':
        st['dyn_grad'] = {c: {n: torch.zeros_like(p) for n, p in model.named_parameters()} for c in CLIENT_IDS}
        st['h'] = torch.zeros_like(gvec)
    sagg = RSSecAgg(**CFG['secagg'], seed=seed) if (recipe == 'ours' and rule == 'ours' and opts['secure_agg']) else None
    env = np.random.RandomState(seed * 7919 + 1)
    n_att = int(round(attack_frac * len(CLIENT_IDS))) if attack else 0
    attackers = set(env.choice(CLIENT_IDS, n_att, replace=False).tolist()) if n_att else set()
    masks = missing_masks(seed, sc['missing_p']) if sc['missing_p'] > 0 else None
    n_sel = max(2, int(round(DS_CFG['participation'] * len(CLIENT_IDS))))
    probe = FED['public']['X_t'][:CFG['shield']['probe_size']]
    hist = dict(round=[], f1=[], acc=[]); det = dict(tp=0, fp=0, pos=0, neg=0); sec_log = []
    t_start = time.time(); start_rnd = 1
    if ckpt_path and os.path.exists(ckpt_path):                  # ---- resume from mid-run checkpoint
        try:
            ck = _tload(ckpt_path)
            gvec, st, hist, det, sec_log = ck['gvec'].to(DEVICE), ck['st'], ck['hist'], ck['det'], ck['sec_log']
            env.set_state(ck['env']); np.random.set_state(ck['np']); random.setstate(ck['py'])
            torch.set_rng_state(ck['torch'])
            if torch.cuda.is_available() and ck.get('cuda') is not None: torch.cuda.set_rng_state_all(ck['cuda'])
            if sagg is not None and ck.get('sagg') is not None: sagg.rng.setstate(ck['sagg'])
            t_start -= ck.get('elapsed', 0.0); start_rnd = ck['rnd'] + 1
            print(f'    resumed {os.path.basename(ckpt_path)} at round {start_rnd}/{rounds}')
        except Exception as e:
            print(f'    [checkpoint unreadable, restarting this run] {e}'); start_rnd = 1

    def deployed(cid):                      # model a client actually uses at test time
        if method == 'fedbn' and cid in st['bn']:
            load_vec(model, gvec, FK, extra=st['bn'][cid]); return model
        if method == 'ditto' and cid in st['personal']:
            model.load_state_dict(st['personal'][cid]); return model
        load_vec(model, gvec, FK); return model

    for rnd in range(start_rnd, rounds + 1):
        sel = sorted(env.choice(CLIENT_IDS, n_sel, replace=False).tolist())
        drop = set(c for c, u in zip(sel, env.rand(len(sel))) if u < sc['dropout'])
        g_sd = vec_to_sd(gvec, model.state_dict(), FK)
        if gmodel is not None: load_vec(gmodel, gvec, FK); gmodel.eval()
        deltas, sizes, scores, steps_k = {}, {}, {}, {}
        for cid in sel:
            extra = st['bn'].get(cid) if rule == 'bn' else None
            load_vec(model, gvec, FK, extra=extra)
            if recipe == 'moon':
                prevmodel.load_state_dict(st['prev'].get(cid, model.state_dict())); prevmodel.eval()
            steps_k[cid] = local_train(model, cid, recipe, st, CFG['local_epochs'], flip=(cid in attackers and attack == 'label_flip'),
                                       opts=opts, gmodel=gmodel, prevmodel=prevmodel)
            lsd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if recipe == 'moon': st['prev'][cid] = copy.deepcopy(lsd)
            if rule == 'bn': st['bn'][cid] = {k: lsd[k].clone() for k in bnk}
            if method == 'ditto':
                pm = st['personal'].get(cid, copy.deepcopy(g_sd))
                model.load_state_dict(pm, strict=False); local_train(model, cid, 'ditto', st, CFG['local_epochs'], gmodel=gmodel)
                st['personal'][cid] = {k: v.detach().clone() for k, v in model.state_dict().items()}; model.load_state_dict(lsd)
            if rule == 'scaffold' and cid not in drop:
                # SCAFFOLD option I (Karimireddy et al. 2020, Eq. 4): c_i+ = local gradient at the global model.
                # Option II assumes plain SGD; with Adam it diverges, so option I is used for every run.
                load_vec(model, gvec, FK); model.train(); model.zero_grad()
                Xc, yc = FED['clients'][cid]['Xtr_t'], FED['clients'][cid]['ytr_t']; ncl = len(yc)
                for i in range(0, ncl, CFG['batch_size']):
                    xb, yb = Xc[i:i + CFG['batch_size']].to(DEVICE), yc[i:i + CFG['batch_size']].to(DEVICE)
                    if len(yb) < 2: continue
                    (F.cross_entropy(model(xb)[0], yb) * len(yb) / ncl).backward()
                newc = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in model.named_parameters()}
                model.zero_grad(); model.load_state_dict(lsd)
                st.setdefault('dc', {})[cid] = {n: newc[n] - st['c_loc'][cid][n] for n in pnames}
                st['c_loc'][cid] = newc
            if rule == 'dyn' and cid not in drop:
                for n in pnames:
                    st['dyn_grad'][cid][n] = st['dyn_grad'][cid][n] - CFG['feddyn_alpha'] * (lsd[n].float() - g_sd[n].float())
            if cid not in drop:
                deltas[cid] = sd_to_vec(lsd, FK).to(DEVICE) - gvec
                sizes[cid] = float(FED['clients'][cid]['counts'].sum())
        up = sorted(deltas.keys())
        if len(up) == 0: continue
        deltas = apply_update_attack(attack, deltas, [c for c in up if c in attackers], [c for c in up if c not in attackers])
        wsz = torch.tensor([sizes[c] for c in up], device=DEVICE); wsz = wsz / wsz.sum()
        D = torch.stack([deltas[c] for c in up])

        if rule == 'mean' or (rule == 'bn'):
            agg = (D * wsz[:, None]).sum(0)
            if rule == 'bn': agg = agg * (1 - bnmask)
            gvec = gvec + agg
        elif rule == 'mom':
            agg = (D * wsz[:, None]).sum(0)
            st['mom'] = CFG['fedavgm_beta'] * st['mom'] + agg * pmask
            gvec = gvec + st['mom'] + agg * (1 - pmask)
        elif rule == 'scaffold':
            gvec = gvec + D.mean(0)
            for n in pnames:
                st['c_glob'][n] = st['c_glob'][n] + (len(up) / len(CLIENT_IDS)) * torch.stack([st['dc'][c][n] for c in up]).mean(0)
            st['dc'] = {}
        elif rule == 'dyn':
            a = CFG['feddyn_alpha']
            st['h'] = st['h'] - a * (D.sum(0) / len(CLIENT_IDS)) * pmask
            gvec = gvec + D.mean(0) - (st['h'] / a) * pmask
        elif rule in ('median', 'trimmed', 'krum', 'multikrum', 'fltrust', 'fedavg'):
            root = None
            if rule == 'fltrust':
                load_vec(model, gvec, FK); Xr, yr = FED['public']['X_t'], FED['public']['y_t']
                opt = torch.optim.Adam(model.parameters(), lr=CFG['lr']); model.train()
                for _ in range(CFG['local_epochs']):
                    perm = torch.randperm(len(yr), device=Xr.device)
                    for i in range(0, len(yr), CFG['batch_size']):
                        idx = perm[i:i + CFG['batch_size']]
                        if len(idx) < 2: continue
                        opt.zero_grad(); F.cross_entropy(model(Xr[idx])[0], yr[idx]).backward(); opt.step()
                root = sd_to_vec(model.state_dict(), FK).to(DEVICE) - gvec
            gvec = gvec + robust_rule(rule, D, wsz, len([c for c in up if c in attackers]), root)
        elif rule == 'ours':
            flagged = set(); norms, fps, gains = [], [], []
            rep_prev = dict(st.get('rep') or {})
            fp_g = None; f1g = {}
            lf = lambda c: (c in attackers and attack == 'label_flip')   # a faulty device's own labels are corrupted too
            if opts['df_shield']:
                load_vec(model, gvec, FK); model.eval()
                with torch.no_grad(): fp_g = torch.softmax(model(probe)[0], -1).cpu().numpy()
                lp = (lambda c: client_log_prior(c, opts.get('coverage_mode', 'absent'))) if opts['coverage'] else (lambda c: None)
                for c in up: f1g[c] = local_val_loss(model, c, lf(c), lp(c))   # own-validation loss of the RECEIVED model
            for c in up:                                   # everything below is computed on the UPLOADED model
                load_vec(model, gvec + deltas[c], FK); model.eval()
                f1u = local_val_f1(model, c, lf(c))
                if opts['df_shield']:
                    _eps = CFG['shield'].get('loss_floor', 0.10)
                    _lr = (local_val_loss(model, c, lf(c), lp(c)) + _eps) / (f1g[c] + _eps)          # smoothed loss ratio
                    gains.append(_lr if np.isfinite(_lr) else 1e6)
                if opts['quality']:
                    scores[c] = quality_score(model, c, opts, f1v=f1u)
                else:
                    scores[c] = float(FED['clients'][c]['counts'].sum()) / DS_CFG['n_ref']
                if opts['df_shield']:
                    norms.append(float((deltas[c] * pmask).norm()))
                    with torch.no_grad(): fps.append(torch.softmax(model(probe)[0], -1).cpu().numpy())
            if opts['df_shield']:
                t_need = max(2, int(math.floor(CFG['secagg']['threshold_frac'] * len(sel))) + 1) if sagg is not None else 1
                flagged, _dfi, st['rep'] = df_shield(up, norms, fps, CFG['shield'], fp_global=fp_g, gains=gains, rep=st.get('rep'),
                                                     probe_y=FED['public']['y'][:CFG['shield']['probe_size']],
                                                     max_exclude=len(up) - t_need, progress=(rnd - 1) / max(rounds - 1, 1))
                if DF_DEBUG is not None: DF_DEBUG.append(dict(rnd=rnd, ids=up, att=sorted(attackers), gains=gains, flagged=sorted(flagged), **_dfi))
                att_up = [c for c in up if c in attackers]
                det['tp'] += len(flagged & set(att_up)); det['fp'] += len(flagged - set(att_up))
                det['pos'] += len(att_up); det['neg'] += len(up) - len(att_up)
            # client-side pre-scaling by the reputation the server published BEFORE this round (works under masking)
            rw = {c: scores[c] * max(0.0, 1.0 - rep_prev.get(c, 0.0)) + 1e-6 for c in up}
            payload = {c: torch.cat([rw[c] * deltas[c], torch.tensor([rw[c]], device=DEVICE)]) for c in up}
            if sagg is not None:
                s, info = sagg.aggregate(payload, sel, dropped=drop, excluded=flagged); sec_log.append(info)
                if s is None: continue
            else:
                keep = [c for c in up if c not in flagged] or up
                s = torch.stack([payload[c] for c in keep]).sum(0)
            agg = s[:-1] / s[-1]
            st['mom'] = opts['server_momentum'] * st['mom'] + agg * pmask
            gvec = gvec + st['mom'] + agg * (1 - pmask)
        else:
            raise ValueError(rule)

        if track and (rnd % CFG['eval_every'] == 0 or rnd == rounds):
            m = evaluate(deployed, masks)
            hist['round'].append(rnd); hist['f1'].append(m['f1_macro']); hist['acc'].append(m['accuracy'])
            if verbose: print(f'    [{method}|{scenario}|s{seed}] round {rnd:3d}  acc={m["accuracy"]:.4f}  F1={m["f1_macro"]:.4f}')

        if ckpt_path and CFG['ckpt_every'] and rnd % CFG['ckpt_every'] == 0 and rnd < rounds:
            _atomic_save(dict(rnd=rnd, gvec=gvec.detach(), st=st, hist=hist, det=det, sec_log=sec_log,
                              env=env.get_state(), np=np.random.get_state(), py=random.getstate(),
                              torch=torch.get_rng_state(),
                              cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                              sagg=sagg.rng.getstate() if sagg is not None else None,
                              elapsed=time.time() - t_start), ckpt_path)

    final = evaluate(deployed, masks)
    res = dict(method=method, backbone=backbone, scenario=scenario, seed=seed, rounds=rounds, exp=exp,
               attack=attack, attack_frac=attack_frac, attackers=sorted(attackers), final=final, history=hist,
               time_s=time.time() - t_start, params=n_params(model),
               detection=dict(tpr=det['tp'] / det['pos'] if det['pos'] else None,
                              fpr=det['fp'] / det['neg'] if det['neg'] else None),
               secagg=dict(rounds=len(sec_log), aborted=sum(1 for s in sec_log if s.get('aborted')),
                           mean_time_s=float(np.mean([s['time_s'] for s in sec_log if not s.get('aborted')])) if sec_log else None,
                           bytes_per_client=(sec_log[-1].get('bytes_per_client') if sec_log else None),
                           mean_recovered=float(np.mean([s.get('recovered', 0) for s in sec_log])) if sec_log else None))
    res['impl'] = IMPL_VERSION.get(method, 1)
    res['_state'] = (gvec.detach().cpu(), FK)
    return res

# ---------- result store: every finished run = one JSON; unfinished runs = one .ckpt ----------
IMPL_VERSION = {'scaffold': 2, 'ours': 5}   # bump a method here to re-run ONLY that method's cached results
# scaffold v2 = option-I control variates (stable with Adam); ours v4 = DF-Shield v3 + CAL-absent + SecAgg-safe exclusion cap;
# ours v5 = calibrated DF-Shield (smoothed, scheduled, cohort-relative self-audit; floored z-scores; repeated-evidence exclusion)

def _atomic_json(obj, fn):
    tmp = fn + '.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f)
    os.replace(tmp, fn)            # a crash can never leave a half-written results file

def _atomic_save(obj, fn):
    tmp = fn + '.tmp'; torch.save(obj, tmp); os.replace(tmp, fn)

def _tload(fn):
    try: return torch.load(fn, map_location=DEVICE, weights_only=False)
    except TypeError: return torch.load(fn, map_location=DEVICE)       # PyTorch < 1.13.x/2.x API

def _load_json(fn):
    try:
        with open(fn) as f: return json.load(f)
    except Exception:
        print(f'  [corrupt result file removed, will re-run] {fn}'); os.remove(fn); return None

def run_cached(exp, method, backbone, seed, scenario='ideal', **kw):
    tag = kw.pop('tag', '')
    fn = os.path.join(RES_DIR, exp, f'{method}__{backbone}__{scenario}__s{seed}{tag}.json')
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    if os.path.exists(fn) and not CFG['force_rerun']:
        r = _load_json(fn)
        if r is not None and r.get('impl', 1) >= IMPL_VERSION.get(method, 1):
            return r
    ck = fn[:-5] + '.ckpt'
    r = run_fl(method, backbone, seed, scenario=scenario, exp=exp, ckpt_path=ck, **kw)
    r.pop('_state', None)
    _atomic_json(r, fn)
    if os.path.exists(ck): os.remove(ck)
    det = r['detection']; extra = f"  TPR={det['tpr']:.2f} FPR={det['fpr']:.2f}" if det['tpr'] is not None else ''
    print(f'  {exp:<10} {method:<14} {BACKBONE_LABEL.get(backbone, backbone):<12} {scenario:<9} s{seed}{tag}  '
          f'acc={r["final"]["accuracy"]:.4f}  F1={r["final"]["f1_macro"]:.4f}  ({r["time_s"]:.0f}s){extra}')
    return r

def load_runs(exp):
    out = []
    for fn in glob.glob(os.path.join(RES_DIR, exp, '*.json')):
        r = _load_json(fn)
        if r is not None and r.get('impl', 1) >= IMPL_VERSION.get(r.get('method'), 1): out.append(r)
    return out

def resume_status():
    print(f'Results folder: {RES_DIR}')
    for d in sorted(glob.glob(os.path.join(RES_DIR, '*'))):
        if not os.path.isdir(d): continue
        done = len(glob.glob(os.path.join(d, '*.json'))); part = glob.glob(os.path.join(d, '*.ckpt'))
        print(f'  {os.path.basename(d):<12} finished runs: {done:4d}' + (f'   in-progress: {[os.path.basename(p) for p in part]}' if part else ''))
    for m in IMPL_VERSION:
        stale = []
        for f in glob.glob(os.path.join(RES_DIR, '*', f'{m}__*.json')):
            r = _load_json(f)
            if isinstance(r, dict) and r.get('impl', 1) < IMPL_VERSION[m]: stale.append(f)
        if stale: print(f'  note: {len(stale)} old "{m}" results will be re-run with the corrected implementation')

print('Federated engine ready:', ', '.join(METHOD_LABEL[m] for m in CFG['methods']))
resume_status()


# ----------------------------------------------------------------------------- reference bounds
def train_central(backbone, seed, epochs):
    set_seed(seed); m = make_model(backbone)
    X = torch.cat([FED['clients'][c]['Xtr_t'] for c in CLIENT_IDS]); y = torch.cat([FED['clients'][c]['ytr_t'] for c in CLIENT_IDS])
    opt = torch.optim.Adam(m.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
    for _ in range(epochs):
        m.train(); perm = torch.randperm(len(y), device=X.device)
        for i in range(0, len(y), CFG['batch_size']):
            idx = perm[i:i + CFG['batch_size']]
            if len(idx) < 2: continue
            opt.zero_grad(); F.cross_entropy(m(X[idx].to(DEVICE))[0], y[idx].to(DEVICE)).backward()
            nn.utils.clip_grad_norm_(m.parameters(), CFG['grad_clip']); opt.step()
    return evaluate(lambda cid: m)

def train_local_only(backbone, seed, epochs):
    set_seed(seed); models = {}
    for cid in CLIENT_IDS:
        m = make_model(backbone); opt = torch.optim.Adam(m.parameters(), lr=CFG['lr'], weight_decay=CFG['weight_decay'])
        c = FED['clients'][cid]
        for _ in range(epochs):
            m.train(); perm = torch.randperm(len(c['ytr']), device=c['Xtr_t'].device)
            for i in range(0, len(perm), CFG['batch_size']):
                idx = perm[i:i + CFG['batch_size']]
                if len(idx) < 2: continue
                opt.zero_grad(); F.cross_entropy(m(c['Xtr_t'][idx].to(DEVICE))[0], c['ytr_t'][idx].to(DEVICE)).backward(); opt.step()
        models[cid] = m
    return evaluate(lambda cid: models[cid])
