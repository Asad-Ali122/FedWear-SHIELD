"""Full experimental protocol (PAMAP2 by default): reference bounds, main comparison with eight federated
baselines in three deployment scenarios, backbone comparison, ablation, sensitivity (quality weights and
DF-Shield thresholds), faulty-device study,
RS-SecAgg benchmark, then all tables, figures and a summary JSON.

Every finished run is cached as JSON under <out>/results, so the script can be stopped and restarted.

Examples
  python experiments/run_pamap2.py --data-root data/PAMAP2_Dataset/Protocol --quick
  python experiments/run_pamap2.py --data-root data/PAMAP2_Dataset/Protocol
  python experiments/run_pamap2.py --only main,byzantine
  python experiments/run_pamap2.py --report-only
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data-root', default=None, help='folder with subject101.dat ... subject109.dat')
ap.add_argument('--out', default=None, help='output folder (default: ./runs/<dataset>)')
ap.add_argument('--quick', action='store_true', help='tiny smoke test that checks everything runs (minutes)')
ap.add_argument('--dataset', default='pamap2', choices=['pamap2', 'mhealth', 'wisdm'],
                help='run the PAMAP2 protocol on another dataset (default: pamap2)')
ap.add_argument('--only', default=None,
                help='comma-separated subset of: reference,main,backbones,ablation,sensitivity,shield_sensitivity,byzantine,secagg,loso')
ap.add_argument('--report-only', action='store_true', help='skip training; rebuild tables and figures from saved runs')
ap.add_argument('--methods', default=None, help='comma-separated subset of methods (default: all eight baselines + ours)')
ap.add_argument('--seeds', type=int, default=None, help='number of seeds (paper: 5)')
args = ap.parse_args()
os.environ['FEDWEAR_DATASET'] = args.dataset
if args.data_root: os.environ['FEDWEAR_DATA_ROOT'] = args.data_root
if args.out:       os.environ['FEDWEAR_OUT'] = args.out
if args.quick:     os.environ['FEDWEAR_QUICK'] = '1'

from fedwear_shield.pipeline import *                      # loads data and defines the engine
from fedwear_shield.pipeline import _atomic_json, _load_json

if args.methods: CFG['methods'] = [m.strip() for m in args.methods.split(',')]
if args.seeds:   CFG['seeds'] = list(range(args.seeds))
_FLAGS = {'reference': ('centralized', 'local_only'), 'main': ('main',), 'backbones': ('backbones',),
          'ablation': ('ablation',), 'sensitivity': ('sensitivity',), 'byzantine': ('byzantine',),
          'secagg': ('secagg_bench',), 'loso': ('loso',), 'shield_sensitivity': ('shield_sens',)}
if args.report_only:
    for k in CFG['run']: CFG['run'][k] = False
elif args.only:
    keep = set(sum((_FLAGS[x.strip()] for x in args.only.split(',')), ()))
    for k in CFG['run']: CFG['run'][k] = k in keep
CFG['run'].setdefault('shield_sens', False)
print('experiments enabled:', [k for k, v in CFG['run'].items() if v])


# ================================================================================================
# Reference bounds: centralised (upper) and local-only (lower) training on the same split
# ================================================================================================
REF = {}
_ref_fn = os.path.join(RES_DIR, 'reference.json')
if os.path.exists(_ref_fn) and not CFG['force_rerun']:
    REF = _load_json(_ref_fn) or {}
for bb in sorted(set([CFG['baseline_backbone'], 'dastnet'])):
    for s in CFG['seeds'][:3]:
        if CFG['run']['centralized'] and f'central|{bb}|{s}' not in REF:
            REF[f'central|{bb}|{s}'] = train_central(bb, s, CFG['central_epochs']); _atomic_json(REF, _ref_fn)
        if CFG['run']['local_only'] and f'local|{bb}|{s}' not in REF:
            REF[f'local|{bb}|{s}'] = train_local_only(bb, s, CFG['local_only_epochs']); _atomic_json(REF, _ref_fn)
for k, v in sorted(REF.items()):
    print(f'  {k:<28} acc={v["accuracy"]:.4f}  F1={v["f1_macro"]:.4f}')


# ================================================================================================
# Experiment A: main comparison, all methods x three scenarios x seeds
# ================================================================================================
# Baselines use CFG['baseline_backbone'] in their published form; ours uses DAST-Net.
if CFG['run']['main']:
    for scn in CFG['scenarios']:
        print(f'--- scenario: {scn} ({SCENARIOS[scn]["label"]}) ---')
        for s in CFG['seeds']:
            for mth in CFG['methods']:
                bb = 'dastnet' if mth == 'ours' else CFG['baseline_backbone']
                run_cached('main', mth, bb, s, scenario=scn)
                if CFG['run_same_backbone_baselines'] and mth != 'ours':
                    run_cached('main_samebb', mth, 'dastnet', s, scenario=scn)


# ================================================================================================
# Experiment B: backbone comparison under plain FedAvg (best case)
# ================================================================================================
if CFG['run']['backbones']:
    for s in CFG['seeds'][:3]:
        for bb in CFG['backbones']:
            run_cached('backbones', 'fedavg', bb, s, scenario='ideal')


# ================================================================================================
# Experiment C: ablation of the proposed framework (best and average case)
# ================================================================================================
ABLATIONS = {
    'full':           dict(),
    'no_CAL':         dict(coverage=False),
    'CAL_prior':      dict(coverage_mode='prior'),    # full balanced-softmax variant of CAL
    'no_MSA':         dict(sensor_dropout=0.0),
    'no_PQA':         dict(quality=False),            # size weights (FedAvg) instead of quality scores
    'no_momentum':    dict(server_momentum=0.0),
    'no_DFShield':    dict(df_shield=False),
    'no_SecAgg':      dict(secure_agg=False),         # plaintext: shows RS-SecAgg is lossless
}
ABL_LABEL = {'full': 'Full model', 'no_CAL': 'w/o CAL (coverage-aware loss)', 'CAL_prior': 'CAL as full balanced softmax', 'no_MSA': 'w/o MSA (sensor dropout)',
             'no_PQA': 'w/o PQA (size weights)', 'no_momentum': 'w/o server momentum',
             'no_DFShield': 'w/o DF-Shield', 'no_SecAgg': 'w/o RS-SecAgg (plaintext)',
             'ours_on_baseline_bb': f'Ours on {BACKBONE_LABEL[CFG["baseline_backbone"]]} backbone',
             'fedavg_dastnet': 'FedAvg + DAST-Net (backbone only)'}
if CFG['run']['ablation']:
    for scn in ['ideal', 'realistic']:
        for s in CFG['seeds'][:3]:
            for name, o in ABLATIONS.items():
                run_cached('ablation', 'ours', 'dastnet', s, scenario=scn, opts=o, tag=f'__{name}')
            run_cached('ablation', 'ours', CFG['baseline_backbone'], s, scenario=scn, tag='__ours_on_baseline_bb')
            run_cached('ablation', 'fedavg', 'dastnet', s, scenario=scn, tag='__fedavg_dastnet')


# ================================================================================================
# Experiment D: sensitivity of the private quality weights
# ================================================================================================
SENS_GRID = [dict(alpha=0.4, beta=0.3, gamma=0.3), dict(alpha=0.6, beta=0.2, gamma=0.2), dict(alpha=0.2, beta=0.4, gamma=0.4),
             dict(alpha=1/3, beta=1/3, gamma=1/3), dict(alpha=0.4, beta=0.3, gamma=0.3, tau=0.5), dict(alpha=0.4, beta=0.3, gamma=0.3, tau=2.0)]
if CFG['run']['sensitivity']:
    for i, o in enumerate(SENS_GRID):
        for s in CFG['seeds'][:3]:
            run_cached('sensitivity', 'ours', 'dastnet', s, scenario='realistic', opts=o, tag=f'__g{i}')


# ================================================================================================
# Experiment D2: sensitivity of the DF-Shield thresholds (Results 4.8, Table 14)
# ================================================================================================
# One parameter is changed at a time around the default (kappa = 3, delta_0 = 0.02, beta_r = 0.75),
# in the best case (cost of false alarms) and the worst case (benefit of detection), seeds 0-2.
SHIELD_GRID = [('k', 2.0), ('k', 2.5), ('k', 3.0), ('k', 3.5), ('k', 4.0),
               ('audit_tol', 0.01), ('audit_tol', 0.05),
               ('rep_beta', 0.5), ('rep_beta', 0.9)]
SHIELD_DEFAULT = dict(CFG['shield'])
SHIELD_NAME = {'k': 'kappa', 'audit_tol': 'delta0', 'rep_beta': 'beta_r'}
def _shield_tag(p, v): return f'__{p}={v:g}'
if CFG['run'].get('shield_sens'):
    for p, v in SHIELD_GRID:
        for scn in ('ideal', 'adverse'):
            for s in CFG['seeds'][:3]:
                CFG['shield'] = dict(SHIELD_DEFAULT, **{p: v})
                try:
                    run_cached('shield_sens', 'ours', 'dastnet', s, scenario=scn, tag=_shield_tag(p, v))
                finally:
                    CFG['shield'] = dict(SHIELD_DEFAULT)


# ================================================================================================
# Experiment E: faulty-device (Byzantine) study; only the server rule differs
# ================================================================================================
# (CAL + MSA on DAST-Net) for every defence, so the comparison is not confounded.
# Note: Median/Trimmed/Krum/Multi-Krum/FLTrust need plaintext individual updates (incompatible with secure
# aggregation); DF-Shield runs inside RS-SecAgg.
if CFG['run']['byzantine']:
    B = CFG['byz']
    for atk in B['attacks']:
        for fr in B['fracs']:
            if fr == 0.0 and atk != B['attacks'][0]: continue          # no-attack rows computed once
            for s in B['seeds']:
                for dfn in B['defenses']:
                    mth = 'ours' if dfn == 'ours' else f'byz_{dfn}'
                    run_cached('byzantine', mth, 'dastnet', s, scenario='ideal', rounds=B['rounds'],
                               attack=atk if fr > 0 else None, attack_frac=fr, track=False, tag=f'__{atk}__{fr:.2f}')


# ================================================================================================
# Experiment F: RS-SecAgg cost and dropout recovery on the real DAST-Net size
# ================================================================================================
SECAGG_BENCH = []
if CFG['run']['secagg_bench']:
    _m = make_model('dastnet'); Dsz = sum(v.numel() for k, v in _m.state_dict().items() if torch.is_floating_point(v)) + 1
    nC = len(CLIENT_IDS); ids = list(range(nC))
    for drop_rate in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        for rep in range(3):
            rng = np.random.RandomState(rep); vec = {i: torch.randn(Dsz) * 0.01 for i in ids}
            dropped = set(rng.choice(ids, int(round(drop_rate * nC)), replace=False).tolist()) if drop_rate > 0 else set()
            sa = RSSecAgg(**CFG['secagg'], seed=rep)
            s, info = sa.aggregate({i: vec[i] for i in ids if i not in dropped}, ids, dropped=dropped)
            err = None if s is None else float((s.cpu() - sum(vec[i] for i in ids if i not in dropped)).abs().max())
            SECAGG_BENCH.append(dict(drop_rate=drop_rate, rep=rep, aborted=info['aborted'], max_err=err,
                                     time_s=info.get('time_s'), recovered=info.get('recovered'),
                                     overhead_pct=(100 * (info.get('bytes_per_client', 0) - 4 * Dsz) / (4 * Dsz)) if not info['aborted'] else None))
    df = pd.DataFrame(SECAGG_BENCH); df.to_csv(os.path.join(TAB_DIR, 'secagg_benchmark.csv'), index=False)
    print(df.groupby('drop_rate')[['max_err', 'time_s', 'recovered', 'overhead_pct']].mean().round(6).to_string())


# ================================================================================================
# Experiment G (optional, off by default): leave-one-subject-out new-user test
# ================================================================================================
LOSO = []
def few_shot(model_state, backbone, held, k, steps):
    m = make_model(backbone); m.load_state_dict(model_state)
    c = FED['clients'][held]
    if k > 0:
        idx = np.concatenate([np.where(c['ytr'] == cl)[0][:k] for cl in np.unique(c['ytr'])])
        X, y = c['Xtr_t'][torch.as_tensor(idx, device=c['Xtr_t'].device)], c['ytr_t'][torch.as_tensor(idx, device=c['ytr_t'].device)]
        opt = torch.optim.Adam(m.parameters(), lr=CFG['lr'] * 0.5)
        m.train()
        for _ in range(steps):
            opt.zero_grad(); F.cross_entropy(m(X.to(DEVICE))[0], y.to(DEVICE)).backward(); opt.step()
    p = predict(m, c['Xte_t'])
    return float(f1_score(c['yte'], p, average='macro', zero_division=0))

if CFG['run']['loso']:
    _FED_FULL, _IDS_FULL = FED, CLIENT_IDS
    for held in _IDS_FULL:
        if len(np.unique(_FED_FULL['clients'][held]['yte'])) < 3: continue
        CLIENT_IDS = [c for c in _IDS_FULL if c != held]   # held-out user never takes part in training
        for mth in ['fedavg', 'ours']:
            bb = 'dastnet' if mth == 'ours' else CFG['baseline_backbone']
            for s in CFG['loso']['seeds']:
                lf = os.path.join(RES_DIR, 'loso', f'{mth}__{bb}__held{held}__s{s}.json'); os.makedirs(os.path.dirname(lf), exist_ok=True)
                rows = _load_json(lf) if os.path.exists(lf) else None
                if rows is None:
                    r = run_fl(mth, bb, s, rounds=CFG['loso']['rounds'], scenario='ideal', exp='loso', track=False,
                               ckpt_path=lf[:-5] + '.ckpt')
                    gv, FK = r['_state']; _m = make_model(bb); sd = _m.state_dict(); sd.update(vec_to_sd(gv.to(DEVICE), sd, FK))
                    rows = [dict(held=held, method=mth, seed=s, shots=k, f1=few_shot(sd, bb, held, k, CFG['loso']['ft_steps']))
                            for k in CFG['loso']['shots']]
                    _atomic_json(rows, lf)
                    if os.path.exists(lf[:-5] + '.ckpt'): os.remove(lf[:-5] + '.ckpt')
                LOSO.extend(rows)
        print(f'  LOSO held-out {held}: ' + ', '.join(f"{d['method']}@{d['shots']}={d['f1']:.3f}" for d in LOSO if d['held'] == held))
    FED, CLIENT_IDS = _FED_FULL, _IDS_FULL
    pd.DataFrame(LOSO).to_csv(os.path.join(TAB_DIR, 'loso_fewshot.csv'), index=False)


# ================================================================================================
# Tables: best / average / worst case, worst client and Wilcoxon tests
# ================================================================================================
def summarize(runs, keyf):
    rows = defaultdict(list)
    for r in runs: rows[keyf(r)].append(r)
    out = []
    for k, rs in rows.items():
        f1 = np.array([r['final']['f1_macro'] for r in rs]); acc = np.array([r['final']['accuracy'] for r in rs])
        pcs = [list(r['final']['per_client_f1'].values()) for r in rs]
        out.append(dict(key=k, n_seeds=len(rs),
                        acc_mean=acc.mean() * 100, acc_std=acc.std() * 100,
                        f1_mean=f1.mean() * 100, f1_std=f1.std() * 100, f1_best=f1.max() * 100, f1_worst=f1.min() * 100,
                        kappa=np.mean([r['final']['kappa'] for r in rs]), mcc=np.mean([r['final']['mcc'] for r in rs]),
                        client_avg=np.mean([np.mean(p) for p in pcs if p]) * 100,
                        client_worst=np.mean([np.min(p) for p in pcs if p]) * 100,
                        client_best=np.mean([np.max(p) for p in pcs if p]) * 100,
                        client_std=np.mean([np.std(p) for p in pcs if p]) * 100,
                        time_s=np.mean([r['time_s'] for r in rs])))
    return pd.DataFrame(out)

def paired_test(runs, scn, base):
    """Wilcoxon signed-rank on paired (seed, client) macro-F1: ours vs a baseline."""
    a = {(r['seed'], c): v for r in runs if r['method'] == 'ours' and r['scenario'] == scn for c, v in r['final']['per_client_f1'].items()}
    b = {(r['seed'], c): v for r in runs if r['method'] == base and r['scenario'] == scn for c, v in r['final']['per_client_f1'].items()}
    ks = sorted(set(a) & set(b))
    if len(ks) < 6: return float('nan')
    d = np.array([a[k] - b[k] for k in ks])
    if np.allclose(d, 0): return 1.0
    try: return float(wilcoxon(d).pvalue)
    except Exception: return float('nan')

MAIN = load_runs('main')
if MAIN:
    T = summarize(MAIN, lambda r: (r['scenario'], r['method']))
    T['scenario'] = T['key'].apply(lambda k: k[0]); T['method'] = T['key'].apply(lambda k: k[1])
    T['p_vs_ours'] = [paired_test(MAIN, s, m) if m != 'ours' else np.nan for s, m in zip(T['scenario'], T['method'])]
    T['rank'] = T.groupby('scenario')['f1_mean'].rank(ascending=False)
    T = T.drop(columns='key').sort_values(['scenario', 'f1_mean'], ascending=[True, False])
    T.to_csv(os.path.join(TAB_DIR, 'tableA_main_best_avg_worst.csv'), index=False)
    pd.set_option('display.width', 250)
    for scn in CFG['scenarios']:
        sub = T[T.scenario == scn]
        print(f'\n=== {scn.upper()} ({SCENARIOS[scn]["label"]}) — macro-F1 % over {sub.n_seeds.max()} seeds ===')
        print(sub[['method', 'acc_mean', 'f1_mean', 'f1_std', 'f1_best', 'f1_worst', 'client_avg', 'client_worst',
                   'client_best', 'kappa', 'p_vs_ours', 'rank']].round(3).to_string(index=False))
    avg_rank = T.groupby('method')['rank'].mean().sort_values()
    print('\nAverage rank across scenarios (1 = best):'); print(avg_rank.round(2).to_string())

    # LaTeX: one row per method, best/avg/worst for each scenario
    lines = []
    for m in CFG['methods']:
        cells = []
        for scn in CFG['scenarios']:
            r = T[(T.method == m) & (T.scenario == scn)]
            if len(r) == 0: cells += ['--'] * 4; continue
            r = r.iloc[0]
            cells += [f'{r.f1_mean:.2f}$\\pm${r.f1_std:.2f}', f'{r.f1_best:.2f}', f'{r.f1_worst:.2f}', f'{r.client_worst:.2f}']
        bb = 'DAST-Net' if m == 'ours' else BACKBONE_LABEL[CFG['baseline_backbone']]
        lines.append(f'{METHOD_LABEL[m]} ({bb}) & ' + ' & '.join(cells) + ' \\\\')
    open(os.path.join(TAB_DIR, 'tableA_main.tex'), 'w').write('\n'.join(lines))
    print(f'\nLaTeX rows -> {TAB_DIR}/tableA_main.tex  (columns per scenario: mean±std | best seed | worst seed | worst client)')

    # sanity: FL should not beat centralised training on a leak-free split
    cent = [v['f1_macro'] for k, v in REF.items() if k.startswith('central|dastnet')]
    ours_ideal = T[(T.method == 'ours') & (T.scenario == 'ideal')]
    if cent and len(ours_ideal):
        gap = ours_ideal.f1_mean.iloc[0] - 100 * np.mean(cent)
        print(f'\nSanity: ours(ideal) - centralised DAST-Net = {gap:+.2f} pp ' +
              ('(OK)' if gap <= 1.0 else '-> WARNING: FL above centralised; check for leakage or under-trained centralised model'))

# ---- Table A2: SAME-backbone comparison (every baseline on DAST-Net). Reviewers will ask for this table:
#      it separates the gain of the federated method from the gain of the backbone.
SB = load_runs('main_samebb')
if SB and MAIN:
    SBR = SB + [r for r in MAIN if r['method'] == 'ours']
    T2 = summarize(SBR, lambda r: (r['scenario'], r['method']))
    T2['scenario'] = T2['key'].apply(lambda k: k[0]); T2['method'] = T2['key'].apply(lambda k: k[1])
    T2['p_vs_ours'] = [paired_test(SBR, s_, m_) if m_ != 'ours' else np.nan for s_, m_ in zip(T2['scenario'], T2['method'])]
    T2['rank'] = T2.groupby('scenario')['f1_mean'].rank(ascending=False)
    T2 = T2.drop(columns='key').sort_values(['scenario', 'f1_mean'], ascending=[True, False])
    T2.to_csv(os.path.join(TAB_DIR, 'tableA2_same_backbone.csv'), index=False)
    for scn in CFG['scenarios']:
        sub = T2[T2.scenario == scn]
        print(f'\n=== SAME BACKBONE (all DAST-Net) — {scn.upper()} ({SCENARIOS[scn]["label"]}) ===')
        print(sub[['method', 'n_seeds', 'acc_mean', 'f1_mean', 'f1_std', 'f1_best', 'f1_worst', 'client_avg', 'client_worst', 'p_vs_ours', 'rank']].round(3).to_string(index=False))


# ================================================================================================
# Tables: backbones, ablation, sensitivity, Byzantine study
# ================================================================================================
BB = load_runs('backbones')
if BB:
    TB = summarize(BB, lambda r: r['backbone']); TB['backbone'] = TB['key'].map(BACKBONE_LABEL)
    TB['params'] = [next(r['params'] for r in BB if r['backbone'] == k) for k in TB['key']]
    TB = TB.drop(columns='key').sort_values('f1_mean', ascending=False)
    TB.to_csv(os.path.join(TAB_DIR, 'tableB_backbones.csv'), index=False)
    print('=== Backbones under FedAvg (ideal) ==='); print(TB[['backbone', 'params', 'acc_mean', 'f1_mean', 'f1_std', 'f1_best', 'f1_worst', 'client_worst']].round(2).to_string(index=False))

AB = load_runs('ablation')
if AB:
    # recover variant name from file names
    AB = []
    for fn in glob.glob(os.path.join(RES_DIR, 'ablation', '*.json')):
        r = _load_json(fn)
        if r is None or r.get('impl', 1) < IMPL_VERSION.get(r['method'], 1): continue
        r['_variant'] = os.path.basename(fn).split('__')[-1].replace('.json', ''); AB.append(r)
    TC = summarize(AB, lambda r: (r['scenario'], r['_variant']))
    TC['scenario'] = TC['key'].apply(lambda k: k[0]); TC['variant'] = TC['key'].apply(lambda k: ABL_LABEL.get(k[1], k[1]))
    full = TC[TC['key'].apply(lambda k: k[1] == 'full')].set_index('scenario')['f1_mean']
    TC['delta_f1'] = TC.apply(lambda r: r.f1_mean - full.get(r.scenario, np.nan), axis=1)
    TC = TC.drop(columns='key').sort_values(['scenario', 'f1_mean'], ascending=[True, False])
    TC.to_csv(os.path.join(TAB_DIR, 'tableC_ablation.csv'), index=False)
    print('\n=== Ablation ==='); print(TC[['scenario', 'variant', 'f1_mean', 'f1_std', 'f1_worst', 'client_worst', 'delta_f1']].round(2).to_string(index=False))

SE = []
for fn in glob.glob(os.path.join(RES_DIR, 'sensitivity', '*.json')):
    r = _load_json(fn)
    if r is None or r.get('impl', 1) < IMPL_VERSION.get(r['method'], 1): continue
    r['_g'] = int(os.path.basename(fn).split('__g')[-1].replace('.json', '')); SE.append(r)
if SE:
    TS = summarize(SE, lambda r: r['_g']); TS['setting'] = TS['key'].apply(lambda g: str(SENS_GRID[g]))
    TS.drop(columns='key').to_csv(os.path.join(TAB_DIR, 'tableD_sensitivity.csv'), index=False)
    print('\n=== PQA sensitivity (realistic) ==='); print(TS[['setting', 'f1_mean', 'f1_std', 'client_worst']].round(2).to_string(index=False))

SH = []
for fn in glob.glob(os.path.join(RES_DIR, 'shield_sens', '*.json')):
    r = _load_json(fn)
    if r is None or r.get('impl', 1) < IMPL_VERSION.get(r['method'], 1): continue
    p, v = os.path.basename(fn)[:-5].split('__')[-1].split('=')
    pcs = list(r['final']['per_client_f1'].values()); det = r['detection']
    SH.append(dict(param=p, value=float(v), scenario=r['scenario'], seed=r['seed'],
                   f1=r['final']['f1_macro'] * 100, worst_client=min(pcs) * 100 if pcs else np.nan,
                   tpr=det['tpr'] * 100 if det.get('tpr') is not None else np.nan,
                   fpr=det['fpr'] * 100 if det.get('fpr') is not None else np.nan))
if SH:
    SHD = pd.DataFrame(SH).sort_values(['param', 'value', 'scenario', 'seed'])
    SHD.to_csv(os.path.join(TAB_DIR, 'shield_sensitivity.csv'), index=False)
    M = SHD.groupby(['param', 'value', 'scenario']).mean(numeric_only=True).reset_index()
    D0 = M[(M.param == 'k') & (M.value == SHIELD_DEFAULT['k'])]
    def _g(par, val, scn, col):
        x = (D0 if (par, val) == ('default', 0) else M[(M.param == par) & (M.value == val)])
        x = x[x.scenario == scn][col]
        return float(x.iloc[0]) if len(x) else np.nan
    rows = []
    _def = ('default', 0)
    blocks = [[('k', 2.0), ('k', 2.5), _def, ('k', 3.5), ('k', 4.0)],
              [('audit_tol', 0.01), _def, ('audit_tol', 0.05)],
              [('rep_beta', 0.5), _def, ('rep_beta', 0.9)]]
    sym = {'k': r'$\kappa$', 'audit_tol': r'$\delta_0$', 'rep_beta': r'$\beta_r$'}
    lab_def = r'default ($\kappa=3$, $\delta_0=0.02$, $\beta_r=0.75$)'
    tex = [r'\begin{tabularx}{\textwidth}{>{\raggedright\arraybackslash}p{4.2cm}CCCCCC}', r'\toprule',
           r' & \multicolumn{2}{c}{\textbf{Best case}} & \multicolumn{4}{c}{\textbf{Worst case}} \\',
           r'\cmidrule(lr){2-3}\cmidrule(lr){4-7}',
           r'\textbf{Setting} & \textbf{Macro-F1} & \textbf{FPR} & \textbf{Macro-F1} & \textbf{Worst client} & \textbf{TPR} & \textbf{FPR} \\',
           r'\midrule']
    for bi, blk in enumerate(blocks):
        if bi: tex.append(r'\midrule')
        for par, val in blk:
            vals = [_g(par, val, 'ideal', 'f1'), _g(par, val, 'ideal', 'fpr'), _g(par, val, 'adverse', 'f1'),
                    _g(par, val, 'adverse', 'worst_client'), _g(par, val, 'adverse', 'tpr'), _g(par, val, 'adverse', 'fpr')]
            name = lab_def if par == 'default' else f'{sym[par]} $= {val:g}$'
            rows.append(dict(setting='default' if par == 'default' else f'{SHIELD_NAME[par]}={val:g}',
                             best_f1=vals[0], best_fpr=vals[1], worst_f1=vals[2], worst_client=vals[3], worst_tpr=vals[4], worst_fpr=vals[5]))
            tex.append(f'{name} & {vals[0]:.2f} & {vals[1]:.1f} & {vals[2]:.2f} & {vals[3]:.2f} & {vals[4]:.1f} & {vals[5]:.1f} \\\\')
    tex += [r'\bottomrule', r'\end{tabularx}']
    TSH = pd.DataFrame(rows); TSH.to_csv(os.path.join(TAB_DIR, 'tableF_shield_sensitivity.csv'), index=False)
    with open(os.path.join(TAB_DIR, 'tableF_shield_sensitivity.tex'), 'w') as f: f.write('\n'.join(tex) + '\n')
    print('\n=== DF-Shield threshold sensitivity (best / worst case) ==='); print(TSH.round(2).to_string(index=False))

BZ = load_runs('byzantine')
if BZ:
    rows = []
    for fn in glob.glob(os.path.join(RES_DIR, 'byzantine', '*.json')):
        r = _load_json(fn)
        if r is None or r.get('impl', 1) < IMPL_VERSION.get(r['method'], 1): continue
        parts = os.path.basename(fn).replace('.json', '').split('__')
        rows.append(dict(defense=r['method'].replace('byz_', ''), attack=parts[-2], frac=float(parts[-1]), seed=r['seed'],
                         f1=r['final']['f1_macro'] * 100, tpr=r['detection']['tpr'], fpr=r['detection']['fpr']))
    TBZ = pd.DataFrame(rows)
    base = TBZ[TBZ.frac == 0.0]
    for atk in CFG['byz']['attacks']:
        b2 = base.copy(); b2['attack'] = atk
        TBZ = pd.concat([TBZ[~((TBZ.frac == 0.0) & (TBZ.attack == atk))], b2])
    TBZ = TBZ.groupby(['attack', 'frac', 'defense']).agg(f1=('f1', 'mean'), f1_worst=('f1', 'min'), tpr=('tpr', 'mean'), fpr=('fpr', 'mean')).reset_index()
    TBZ.to_csv(os.path.join(TAB_DIR, 'tableE_byzantine.csv'), index=False)
    piv = TBZ.pivot_table(index=['attack', 'frac'], columns='defense', values='f1').round(2)
    print('\n=== Byzantine robustness: macro-F1 % (rows: attack, fraction of attackers) ==='); print(piv.to_string())
    print('\nDF-Shield detection (TPR / FPR):')
    print(TBZ[TBZ.defense == 'ours'][['attack', 'frac', 'tpr', 'fpr']].round(3).to_string(index=False))


# ================================================================================================
# Figures (PDF + PNG, white background)
# ================================================================================================
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 10, 'axes.labelsize': 10,
                     'legend.fontsize': 8, 'savefig.dpi': 600, 'savefig.bbox': 'tight', 'figure.facecolor': 'white',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.3})
PAL = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C', '#CCB974', '#64B5CD']
def _color(m): return '#C0392B' if m == 'ours' else PAL[CFG['methods'].index(m) % len(PAL)] if m in CFG['methods'] else '#555555'
def _save(fig, name):
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'))
    plt.close(fig); print('  saved', name)

if MAIN:
    # Fig 1 — best / average / worst case per method and scenario
    fig, axes = plt.subplots(1, len(CFG['scenarios']), figsize=(4.2 * len(CFG['scenarios']), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, scn in zip(axes, CFG['scenarios']):
        sub = T[T.scenario == scn].set_index('method').reindex([m for m in CFG['methods'] if m in set(T.method)])
        x = np.arange(len(sub))
        ax.bar(x, sub.f1_mean, color=[_color(m) for m in sub.index], alpha=0.85)
        ax.errorbar(x, sub.f1_mean, yerr=[sub.f1_mean - sub.f1_worst, sub.f1_best - sub.f1_mean], fmt='none', ecolor='k', capsize=3, lw=1)
        ax.scatter(x, sub.client_worst, marker='v', color='k', s=18, zorder=3, label='worst client')
        ax.set_xticks(x); ax.set_xticklabels([METHOD_LABEL[m].split(' ')[0] if m != 'ours' else 'Ours' for m in sub.index], rotation=45, ha='right')
        ax.set_title(f'{SCENARIOS[scn]["label"]} ({scn})'); ax.set_ylim(max(0, np.nanmin(sub.client_worst) - 10), 100)
    axes[0].set_ylabel('Macro-F1 (%)'); axes[-1].legend(loc='upper right')
    fig.suptitle('Bar = mean over seeds, whisker = worst to best seed, triangle = worst client', fontsize=9, y=1.02)
    plt.tight_layout(); _save(fig, 'fig1_best_avg_worst')

    # Fig 2 — convergence (ideal)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for m in CFG['methods']:
        rs = [r for r in MAIN if r['method'] == m and r['scenario'] == 'ideal' and r['history']['round']]
        if not rs: continue
        L = min(len(r['history']['f1']) for r in rs); y = np.mean([r['history']['f1'][:L] for r in rs], 0) * 100
        ax.plot(rs[0]['history']['round'][:L], y, color=_color(m), lw=2.2 if m == 'ours' else 1.2, label=METHOD_LABEL[m])
    ax.set_xlabel('Communication round'); ax.set_ylabel('Macro-F1 (%)'); ax.legend(ncol=2, fontsize=7)
    plt.tight_layout(); _save(fig, 'fig2_convergence_ideal')

    # Fig 3 — scenario degradation
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    for m in CFG['methods']:
        ys = [T[(T.method == m) & (T.scenario == s)].f1_mean.mean() for s in CFG['scenarios']]
        ax.plot(range(len(ys)), ys, marker='o', color=_color(m), lw=2.2 if m == 'ours' else 1.0, label=METHOD_LABEL[m])
    ax.set_xticks(range(len(CFG['scenarios']))); ax.set_xticklabels([SCENARIOS[s]['label'] for s in CFG['scenarios']])
    ax.set_ylabel('Macro-F1 (%)'); ax.legend(fontsize=7, ncol=2); plt.tight_layout(); _save(fig, 'fig3_scenario_degradation')

    # Fig 4 — per-client F1 distribution (average case)
    scn = 'realistic' if 'realistic' in CFG['scenarios'] else CFG['scenarios'][0]
    data, labels = [], []
    for m in CFG['methods']:
        v = [x for r in MAIN if r['method'] == m and r['scenario'] == scn for x in r['final']['per_client_f1'].values()]
        if v: data.append(np.array(v) * 100); labels.append('Ours' if m == 'ours' else METHOD_LABEL[m])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bp = ax.boxplot(data, patch_artist=True, showmeans=True); ax.set_xticks(range(1, len(labels) + 1)); ax.set_xticklabels(labels)
    for patch, l in zip(bp['boxes'], labels): patch.set_facecolor('#F5B7B1' if l == 'Ours' else '#D6EAF8')
    ax.set_ylabel('Per-client macro-F1 (%)'); plt.xticks(rotation=45, ha='right'); plt.tight_layout(); _save(fig, 'fig4_per_client_box')

    # Fig 5 — confusion matrix of ours (ideal, seed 0)
    r0 = [r for r in MAIN if r['method'] == 'ours' and r['scenario'] == 'ideal']
    if r0:
        cm = np.array(r0[0]['final']['cm'], float); cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(6, 5.2)); im = ax.imshow(cm, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(NC)); ax.set_yticks(range(NC)); ax.set_xticklabels(CLASS_NAMES, rotation=60, ha='right', fontsize=8)
        ax.set_yticklabels(CLASS_NAMES, fontsize=8); ax.grid(False)
        for i in range(NC):
            for j in range(NC):
                if cm[i, j] > 0.005: ax.text(j, i, f'{cm[i, j]:.2f}', ha='center', va='center', fontsize=6, color='white' if cm[i, j] > 0.5 else 'black')
        ax.set_xlabel('Predicted'); ax.set_ylabel('True'); plt.colorbar(im, ax=ax, shrink=0.8); plt.tight_layout(); _save(fig, 'fig5_confusion_ours')

if BZ:
    atks = CFG['byz']['attacks']
    fig, axes = plt.subplots(1, len(atks), figsize=(3.3 * len(atks), 3.2), sharey=True); axes = np.atleast_1d(axes)
    for ax, atk in zip(axes, atks):
        for dfn in CFG['byz']['defenses']:
            sub = TBZ[(TBZ.attack == atk) & (TBZ.defense == dfn)].sort_values('frac')
            ax.plot(sub.frac * 100, sub.f1, marker='o', lw=2.2 if dfn == 'ours' else 1.0,
                    color='#C0392B' if dfn == 'ours' else None, label='DF-Shield (ours)' if dfn == 'ours' else dfn)
        ax.set_title(atk); ax.set_xlabel('Attackers (%)')
    axes[0].set_ylabel('Macro-F1 (%)'); axes[-1].legend(fontsize=7); plt.tight_layout(); _save(fig, 'fig6_byzantine')

if SECAGG_BENCH:
    df = pd.DataFrame(SECAGG_BENCH).groupby('drop_rate').mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(figsize=(4.5, 3.2)); ax.plot(df.drop_rate * 100, df.time_s, marker='o', color='#C0392B')
    ax.set_xlabel('Clients dropped after masking (%)'); ax.set_ylabel('Aggregation time per round (s)')
    plt.tight_layout(); _save(fig, 'fig7_secagg_dropout')

if AB:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    for ax, scn in zip(axes, ['ideal', 'realistic']):
        sub = TC[TC.scenario == scn].sort_values('f1_mean')
        ax.barh(sub.variant, sub.f1_mean, xerr=sub.f1_std, color=['#C0392B' if v == 'Full model' else '#95A5A6' for v in sub.variant])
        ax.set_title(SCENARIOS[scn]['label']); ax.set_xlabel('Macro-F1 (%)')
        ax.set_xlim(max(0, sub.f1_mean.min() - 10), min(100, sub.f1_mean.max() + 5))
    plt.tight_layout(); _save(fig, 'fig8_ablation')


# ================================================================================================
# Summary JSON: single source for every number in the manuscript
# ================================================================================================
SUMMARY = dict(dataset=DATASET, clients=len(CLIENT_IDS), classes=NC, channels=C_IN, window=FED['W'],
               config={k: v for k, v in CFG.items() if k != 'run'}, scenarios=SCENARIOS,
               reference={k: {m: v[m] for m in ('accuracy', 'f1_macro')} for k, v in REF.items()})
if MAIN: SUMMARY['main'] = T.to_dict(orient='records')
if BB: SUMMARY['backbones'] = TB.to_dict(orient='records')
if AB: SUMMARY['ablation'] = TC.to_dict(orient='records')
if BZ: SUMMARY['byzantine'] = TBZ.to_dict(orient='records')
if SECAGG_BENCH: SUMMARY['secagg'] = SECAGG_BENCH
if SH: SUMMARY['shield_sensitivity'] = TSH.to_dict(orient='records')
if LOSO: SUMMARY['loso'] = LOSO
with open(os.path.join(OUT_DIR, 'paper_numbers.json'), 'w') as f:
    json.dump(SUMMARY, f, indent=2, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
print(f'Saved {OUT_DIR}/paper_numbers.json — fill every table in the paper from this file only.')
if MAIN:
    o = T[T.method == 'ours'].set_index('scenario')
    for scn in CFG['scenarios']:
        if scn in o.index:
            r = o.loc[scn]
            print(f'  Ours, {SCENARIOS[scn]["label"]:<12}: macro-F1 {r.f1_mean:.2f} ± {r.f1_std:.2f} '
                  f'(best seed {r.f1_best:.2f}, worst seed {r.f1_worst:.2f}, worst client {r.client_worst:.2f}), rank {r["rank"]:.0f}')
