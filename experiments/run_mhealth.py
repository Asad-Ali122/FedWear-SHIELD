"""MHEALTH study with the same protocol as PAMAP2: all methods on the DAST-Net backbone, 50 rounds,
three deployment scenarios, centralised reference and the faulty-device study, then tables and figure.

Every finished run is saved as JSON, so the script can be stopped and restarted.

Examples
  python experiments/run_mhealth.py --data-root data/MHEALTHDATASET --quick
  python experiments/run_mhealth.py --data-root data/MHEALTHDATASET
  python experiments/run_mhealth.py --worker 0 --n-workers 2     # and --worker 1 on a second GPU
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--data-root', default=None, help='folder with mHealth_subject1.log ... mHealth_subject10.log')
ap.add_argument('--out', default=None, help='output folder (default: ./runs/<dataset>)')
ap.add_argument('--quick', action='store_true', help='tiny smoke test that checks everything runs (minutes)')
ap.add_argument('--seeds', type=int, default=5, help='number of seeds (paper: 5)')
ap.add_argument('--no-byzantine', action='store_true', help='run only the main comparison')
ap.add_argument('--worker', type=int, default=0, help='index of this process when splitting jobs over GPUs')
ap.add_argument('--n-workers', type=int, default=1, help='number of processes sharing the job list')
ap.add_argument('--report-only', action='store_true', help='skip training; rebuild tables and figure from saved runs')
args = ap.parse_args()
os.environ['FEDWEAR_DATASET'] = 'mhealth'
if args.data_root: os.environ['FEDWEAR_DATA_ROOT'] = args.data_root
if args.out:       os.environ['FEDWEAR_OUT'] = args.out
if args.quick:     os.environ['FEDWEAR_QUICK'] = '1'

from fedwear_shield.pipeline import *                      # loads data and defines the engine
from fedwear_shield.pipeline import _atomic_json, _load_json


# ================================================================================================
# Runs
# ================================================================================================
# Every finished run is saved as JSON: if the kernel dies, run this cell again and finished runs are skipped.
BACKBONE = 'dastnet'          # same backbone for EVERY method, as in the PAMAP2 same-backbone table
ROUNDS   = 50                 # as PAMAP2
SEEDS    = list(range(args.seeds))
METHODS  = ['fedavg', 'fedavgm', 'fedprox', 'scaffold', 'fedbn', 'feddyn', 'moon', 'fedlc', 'ours']   # all 8 baselines + ours
RUN_BYZANTINE = not args.no_byzantine          # Byzantine study as in PAMAP2 (set False to run only the main comparison)
BYZ_ROUNDS    = 30
BYZ_SEEDS     = [0, 1]
BYZ_ATTACKS   = ['label_flip', 'sign_flip_matched', 'sign_flip_x5', 'alie', 'ipm']
BYZ_FRACS     = [0.1, 0.2, 0.3]            # 1, 2, 3 of 10 devices faulty
BYZ_DEFENCES  = ['byz_fedavg', 'byz_median', 'byz_trimmed', 'byz_krum', 'byz_multikrum', 'byz_fltrust', 'ours']
CENTRAL_EPOCHS = 60
WORKER, N_WORKERS = args.worker, args.n_workers   # several GPUs: process k of n runs jobs with index % n == k
if QUICK:
    ROUNDS, BYZ_ROUNDS, CENTRAL_EPOCHS, SEEDS = 2, 2, 2, [0]
    METHODS, BYZ_SEEDS, BYZ_ATTACKS, BYZ_FRACS, BYZ_DEFENCES = ['fedavg', 'ours'], [0], ['label_flip'], [0.3], ['byz_fedavg', 'ours']

JOBS = []
for s in SEEDS:                                   # 1) main comparison: 9 methods x 3 scenarios x seeds
    for sc in ['ideal', 'realistic', 'adverse']:
        for m in METHODS:
            JOBS.append(dict(exp='main', method=m, scenario=sc, seed=s, rounds=ROUNDS))
for s in SEEDS[:3]:                               # 2) centralised upper reference
    JOBS.append(dict(exp='central', method='central', scenario='ideal', seed=s, rounds=CENTRAL_EPOCHS))
if RUN_BYZANTINE:                                 # 3) Byzantine study: only the server rule changes
    for s in BYZ_SEEDS:
        for a, f in [(None, 0.0)] + [(a, f) for a in BYZ_ATTACKS for f in BYZ_FRACS]:
            for d in BYZ_DEFENCES:
                JOBS.append(dict(exp='byz', method=d, scenario='ideal', seed=s, attack=a or 'none', frac=f, rounds=BYZ_ROUNDS))

MH_DIR = os.path.join(OUT_DIR, f'mh_runs_{BACKBONE}_r{ROUNDS}')
os.makedirs(MH_DIR, exist_ok=True)
print(f'{len(JOBS)} runs -> {MH_DIR}')
for i, j in enumerate([] if args.report_only else JOBS):
    key = '__'.join(str(j[k]) for k in sorted(j) if k != 'rounds')
    fn = os.path.join(MH_DIR, key + '.json')
    if i % N_WORKERS != WORKER or os.path.exists(fn):
        continue
    t0 = time.time()
    if j['exp'] == 'central':
        m = train_central(BACKBONE, j['seed'], j['rounds'])
        res = dict(job=j, final=m, time_s=time.time() - t0)
    else:
        kw = dict(attack=None if j['attack'] == 'none' else j['attack'], attack_frac=j['frac']) if j['exp'] == 'byz' else {}
        r = run_fl(j['method'], BACKBONE, j['seed'], rounds=j['rounds'], scenario=j['scenario'], **kw)
        r.pop('_state', None)
        res = dict(job=j, final=r['final'], history=r['history'], detection=r['detection'], secagg=r['secagg'],
                   attackers=r['attackers'], time_s=r['time_s'], params=r['params'])
    _atomic_json(res, fn)
    print(f"[{i + 1:>3}/{len(JOBS)}] {key:<60} F1={res['final']['f1_macro']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
print('All runs finished.')

# ================================================================================================
# Tables: best / average / worst case, worst client, Wilcoxon test, Byzantine study
# ================================================================================================
LAB = {'fedavg': 'FedAvg', 'fedavgm': 'FedAvgM', 'fedprox': 'FedProx', 'scaffold': 'SCAFFOLD', 'fedbn': 'FedBN', 'feddyn': 'FedDyn',
       'moon': 'MOON', 'fedlc': 'FedLC', 'ours': 'FedWear-SHIELD'}
SCN = [('ideal', 'Best case'), ('realistic', 'Average case'), ('adverse', 'Worst case')]
runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(MH_DIR, '*.json')))]
main = [r for r in runs if r['job']['exp'] == 'main']

def paired_p(s, m):
    a, b = [], []
    for r in main:
        if r['job']['scenario'] != s or r['job']['method'] != 'ours': continue
        o = [x for x in main if x['job']['scenario'] == s and x['job']['method'] == m and x['job']['seed'] == r['job']['seed']]
        if not o: continue
        for c, v in r['final']['per_client_f1'].items():
            if c in o[0]['final']['per_client_f1']:
                a.append(v); b.append(o[0]['final']['per_client_f1'][c])
    d = np.array(a) - np.array(b)
    if len(d) < 5 or np.allclose(d, 0): return np.nan
    try: return float(wilcoxon(d).pvalue)
    except Exception: return np.nan

rows = []
for s, sl in SCN:
    for m in METHODS:
        rr = [r for r in main if r['job']['method'] == m and r['job']['scenario'] == s]
        if not rr: continue
        f1 = np.array([100 * r['final']['f1_macro'] for r in rr])
        pc = [np.array(list(r['final']['per_client_f1'].values())) * 100 for r in rr]
        row = dict(scenario=sl, method=LAB[m], seeds=len(rr),
                   acc=np.mean([100 * r['final']['accuracy'] for r in rr]), f1_mean=f1.mean(),
                   f1_std=f1.std(ddof=1) if len(f1) > 1 else 0.0, f1_best=f1.max(), f1_worst=f1.min(),
                   client_avg=np.mean([p.mean() for p in pc]), client_worst=np.mean([p.min() for p in pc]),
                   p_vs_ours=np.nan if m == 'ours' else paired_p(s, m))
        if m == 'ours':
            t = [r['detection']['tpr'] for r in rr if r['detection']['tpr'] is not None]
            f = [r['detection']['fpr'] for r in rr if r['detection']['fpr'] is not None]
            row['DF-Shield TPR %'] = 100 * np.mean(t) if t else np.nan
            row['DF-Shield FPR %'] = 100 * np.mean(f) if f else np.nan
        rows.append(row)
MH_MAIN = pd.DataFrame(rows)
MH_MAIN.to_csv(os.path.join(TAB_DIR, 'mhealth_main.csv'), index=False)
for s, sl in SCN:
    print(f'\n=== MHEALTH — {sl} (macro-F1 %, {len(SEEDS)} seeds, backbone {BACKBONE}) ===')
    print(MH_MAIN[MH_MAIN.scenario == sl].drop(columns='scenario').round(3).to_string(index=False))

byz = [r for r in runs if r['job']['exp'] == 'byz']
if byz:
    MH_BYZ = pd.DataFrame([dict(defense=r['job']['method'].replace('byz_', ''), attack=r['job']['attack'], frac=r['job']['frac'], seed=r['job']['seed'],
                                f1=100 * r['final']['f1_macro'],
                                tpr=100 * r['detection']['tpr'] if r['detection']['tpr'] is not None else np.nan,
                                fpr=100 * r['detection']['fpr'] if r['detection']['fpr'] is not None else np.nan) for r in byz])
    MH_BYZ.to_csv(os.path.join(TAB_DIR, 'mhealth_byzantine.csv'), index=False)
    BYZ_TAB = MH_BYZ.groupby(['attack', 'frac', 'defense']).agg(f1=('f1', 'mean'), tpr=('tpr', 'mean'), fpr=('fpr', 'mean')).reset_index()
    BYZ_TAB.to_csv(os.path.join(TAB_DIR, 'mhealth_byzantine_mean.csv'), index=False)
    print(f'\n=== Byzantine study: macro-F1 % (mean over {len(BYZ_SEEDS)} seeds; rows: attack, fraction of faulty devices) ===')
    print(BYZ_TAB.pivot_table(index=['attack', 'frac'], columns='defense', values='f1').round(2).to_string())
    print('\nDF-Shield detection (%):'); print(BYZ_TAB[BYZ_TAB.defense == 'ours'][['attack', 'frac', 'tpr', 'fpr']].round(1).to_string(index=False))
cen = [r for r in runs if r['job']['exp'] == 'central']
if cen:
    cf = [100 * r['final']['f1_macro'] for r in cen]
    print(f"\nCentralised {BACKBONE} (upper reference, {len(cf)} seeds): macro-F1 = {np.mean(cf):.2f} +/- {np.std(cf):.2f}%")
print(f'\nTables saved in {TAB_DIR}')

# ================================================================================================
# Figure
# ================================================================================================
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'grid.color': '#e6e6e6', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
COL = {'Best case': '#257de0', 'Average case': '#00b894', 'Worst case': '#f47230'}
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.25))
ax = axs[0]; names = [LAB[m] for m in METHODS]; x = np.arange(len(names)); w = 0.26
for k, (s, sl) in enumerate(SCN):
    sub = MH_MAIN[MH_MAIN.scenario == sl].set_index('method').reindex(names)
    xs = x + (k - 1) * w
    ax.bar(xs, sub.f1_mean, w * 0.92, color=COL[sl], label=sl, edgecolor='white', zorder=2)
    ax.errorbar(xs, sub.f1_mean, yerr=[sub.f1_mean - sub.f1_worst, sub.f1_best - sub.f1_mean], fmt='none', ecolor='#5f6b76', elinewidth=0.8, capsize=1.6, zorder=3)
    ax.scatter(xs, sub.client_worst, marker='v', s=14, color='white', edgecolor='#5f6b76', zorder=4, label='Worst client' if k == 0 else None)
ax.set_xticks(x); ax.set_xticklabels([n.replace('FedWear-SHIELD', 'FedWear-\nSHIELD') for n in names], fontsize=7)
ax.set_ylabel('Macro-F1 (%)'); ax.yaxis.grid(True, zorder=0); ax.set_ylim(max(0, MH_MAIN.client_worst.min() - 10), 101)
ax.set_title(f'(a) Same backbone ({BACKBONE}), {len(SEEDS)} seeds', loc='left')
ax.legend(ncol=4, frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, 1.25))
ax = axs[1]
if byz:
    att = ['none'] + BYZ_ATTACKS; xa = np.arange(len(att)); dl = [d.replace('byz_', '') for d in BYZ_DEFENCES]
    cols = {'fedavg': '#9aa3ad', 'median': '#5f6b76', 'trimmed': '#b9c0c7', 'krum': '#dde1e5', 'multikrum': '#00b894', 'fltrust': '#f47230', 'ours': '#257de0'}
    w2 = 0.8 / len(dl); fmax = max(BYZ_FRACS)
    for k, d in enumerate(dl):
        v = [MH_BYZ[(MH_BYZ.defense == d) & (MH_BYZ.attack == a) & ((MH_BYZ.frac == fmax) | (a == 'none'))].f1.mean() for a in att]
        ax.bar(xa + (k - (len(dl) - 1) / 2) * w2, v, w2 * 0.92, color=cols.get(d, '#888'), label='DF-Shield' if d == 'ours' else d, zorder=2)
    ax.set_xticks(xa); ax.set_xticklabels([a.replace('_', '\n') for a in att], fontsize=7.5); ax.set_ylim(0, 105); ax.yaxis.grid(True, zorder=0)
    ax.set_title(f'(b) {int(fmax * 100)} % faulty devices', loc='left')
    ax.legend(ncol=4, frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, 1.32))
for ext in ('pdf', 'svg', 'png'):
    fig.savefig(os.path.join(FIG_DIR, f'fig_mhealth_results.{ext}'), bbox_inches='tight', dpi=300 if ext == 'png' else None, facecolor='white')
plt.show()
print('Figure saved in', FIG_DIR)
