"""Dataset loaders and the leak-free federated partition.

A "bout" is a contiguous recording of one activity. Each bout is split in time into
[ train 70% | gap | val 10% | gap | test 20% ]; windows are cut inside each part, so no raw sample
is shared between splits. The scaler is fitted on each client's training windows only.
"""
from .config import *


# A "bout" is a contiguous recording of one activity. Splitting happens later, per bout and in time.

def _runs(labels):
    change = np.flatnonzero(np.diff(labels) != 0) + 1
    starts = np.r_[0, change]; ends = np.r_[change, len(labels)]
    return list(zip(starts, ends, labels[starts]))

def _clean(seg):
    seg = pd.DataFrame(seg).interpolate(limit_direction='both').ffill().bfill().values
    return np.nan_to_num(seg).astype(np.float32)

def load_pamap2(root, ds=2, sensors='wrist'):
    acts = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]
    names = ['Lying', 'Sitting', 'Standing', 'Walking', 'Running', 'Cycling', 'Nordic walk',
             'Asc. stairs', 'Desc. stairs', 'Vacuuming', 'Ironing', 'Rope jumping']
    amap = {a: i for i, a in enumerate(acts)}
    # hand IMU: temp(3), acc16 x/y/z (4-6), gyro (10-12), mag (13-15). acc6 (saturates) and the
    # orientation columns (documented as invalid in the PAMAP2 readme) are dropped.
    hand = [3, 4, 5, 6, 10, 11, 12, 13, 14, 15]
    cols = [2] + hand
    groups = {'HR': [0], 'Temp': [1], 'Acc': [2, 3, 4], 'Gyro': [5, 6, 7], 'Mag': [8, 9, 10]}
    if sensors == 'all':
        cols += [c + 17 for c in hand] + [c + 34 for c in hand]
        groups.update({'Chest': list(range(11, 21)), 'Ankle': list(range(21, 31))})
    subjects = {}
    for sid in range(101, 110):
        fp = os.path.join(root, f'subject{sid}.dat')
        if not os.path.exists(fp):
            continue
        raw = pd.read_csv(fp, sep=r'\s+', header=None).values
        bouts = []
        for s, e, a in _runs(raw[:, 1].astype(int)):
            if int(a) in amap:
                bouts.append((_clean(raw[s:e][:, cols])[::ds], amap[int(a)]))
        if bouts:
            subjects[sid] = bouts
    return subjects, names, groups

def load_mhealth(root, ds=1):
    names = ['Standing', 'Sitting', 'Lying', 'Walking', 'Stairs up', 'Waist bends', 'Arm elevation',
             'Knees bending', 'Cycling', 'Jogging', 'Running', 'Jump front-back']
    groups = {'ChestAcc': [0, 1, 2], 'ECG': [3, 4], 'Ankle': list(range(5, 14)), 'Arm': list(range(14, 23))}
    subjects = {}
    for k in range(1, 11):
        fp = os.path.join(root, f'mHealth_subject{k}.log')
        if not os.path.exists(fp):
            continue
        raw = pd.read_csv(fp, sep=r'\s+', header=None).values
        bouts = [(_clean(raw[s:e, :23])[::ds], int(a) - 1) for s, e, a in _runs(raw[:, 23].astype(int)) if a > 0]
        if bouts:
            subjects[k] = bouts
    return subjects, names, groups

def load_wisdm(root, ds=1):
    letters = [c for c in 'ABCDEFGHIJKLMOPQRS']   # 'N' is not used in WISDM-2019
    names = ['Walking', 'Jogging', 'Stairs', 'Sitting', 'Standing', 'Typing', 'Teeth', 'Soup', 'Chips',
             'Pasta', 'Drinking', 'Sandwich', 'Kicking', 'Catch', 'Dribbling', 'Writing', 'Clapping', 'Folding']
    amap = {c: i for i, c in enumerate(letters)}
    groups = {'Acc': [0, 1, 2], 'Gyro': [3, 4, 5]}

    def _read(fp):
        df = pd.read_csv(fp, header=None, names=['sid', 'act', 'ts', 'x', 'y', 'z'], engine='python')
        df['z'] = df['z'].astype(str).str.rstrip(';').astype(float)
        df['ts'] = df['ts'].astype(np.int64)
        return df.sort_values('ts')

    subjects = {}
    for fa in sorted(glob.glob(os.path.join(root, 'accel', 'data_*_accel_watch.txt'))):
        sid = int(os.path.basename(fa).split('_')[1])
        fg = os.path.join(root, 'gyro', f'data_{sid}_gyro_watch.txt')
        if not os.path.exists(fg):
            continue
        try:
            A, G = _read(fa), _read(fg)
        except Exception as e:
            print(f'  WISDM subject {sid}: skipped ({e})'); continue
        bouts = []
        for act, a in A.groupby('act'):
            if act not in amap:
                continue
            g = G[G['act'] == act][['ts', 'x', 'y', 'z']]
            if len(g) == 0:
                continue
            m = pd.merge_asof(a[['ts', 'x', 'y', 'z']], g, on='ts', direction='nearest',
                              tolerance=int(5e7), suffixes=('_a', '_g')).dropna()
            if len(m) > 10:
                bouts.append((m[['x_a', 'y_a', 'z_a', 'x_g', 'y_g', 'z_g']].values.astype(np.float32)[::ds], amap[act]))
        if bouts:
            subjects[sid] = bouts
    return subjects, names, groups


# Per bout: [ train 70% | gap | val 10% | gap | test 20% ]. Windows are cut INSIDE each part, so no raw
# sample is shared between splits. Scaler is fitted on the client's TRAIN windows only.
# A small labelled public calibration set (public_per_class windows per class per client) is removed
# from training data; it is the DF-Shield probe and the FLTrust root set (same data for both, so fair).

def window_subject(bouts, W, S, ratios, gap):
    out = {k: ([], []) for k in ('train', 'val', 'test')}
    for seg, y in bouts:
        T = len(seg); a = int(T * ratios[0]); b = int(T * (ratios[0] + ratios[1]))
        parts = {'train': seg[:max(a - gap, 0)], 'val': seg[a + gap:max(b - gap, a + gap)], 'test': seg[b + gap:]}
        for k, p in parts.items():
            for st in range(0, len(p) - W + 1, S):
                out[k][0].append(p[st:st + W]); out[k][1].append(y)
    res = {}
    for k, (xs, ys) in out.items():
        C = bouts[0][0].shape[1]
        res[k] = (np.stack(xs).astype(np.float32) if xs else np.zeros((0, W, C), np.float32),
                  np.array(ys, np.int64))
    return res
