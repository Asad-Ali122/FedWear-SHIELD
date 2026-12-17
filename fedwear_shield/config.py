"""Imports, device, seeding and the full experimental configuration.

Values can be overridden with environment variables (the scripts in experiments/ set them from
command-line flags): FEDWEAR_DATASET, FEDWEAR_DATA_ROOT, FEDWEAR_OUT, FEDWEAR_QUICK=1.
"""
import os, sys, json, math, time, copy, random, hashlib, warnings, glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict, defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, cohen_kappa_score,
                             matthews_corrcoef, balanced_accuracy_score, confusion_matrix)
from scipy.stats import wilcoxon, norm as _norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


DATASET = os.environ.get('FEDWEAR_DATASET', 'pamap2')   # 'pamap2' | 'mhealth' | 'wisdm'
_DEFAULT_ROOT = {
    'pamap2':  './data/PAMAP2_Dataset/Protocol',      # folder with subject101.dat ... subject109.dat
    'mhealth': './data/MHEALTHDATASET',               # folder with mHealth_subject1.log ... mHealth_subject10.log
    'wisdm':   './data/wisdm-dataset/raw/watch',       # folder with accel/ and gyro/
}
DATA_ROOT = os.environ.get('FEDWEAR_DATA_ROOT') or _DEFAULT_ROOT[DATASET]
QUICK = os.environ.get('FEDWEAR_QUICK', '0') == '1'   # True = tiny smoke test (minutes)
OUT_DIR = os.environ.get('FEDWEAR_OUT') or (f'./runs/{DATASET}' + ('_quick' if QUICK else ''))
RES_DIR = os.path.join(OUT_DIR, 'results'); FIG_DIR = os.path.join(OUT_DIR, 'figures'); TAB_DIR = os.path.join(OUT_DIR, 'tables')
for _d in (RES_DIR, FIG_DIR, TAB_DIR):
    os.makedirs(_d, exist_ok=True)

DS_CFG = {
    # window = 5.12 s at 50 Hz for PAMAP2 (downsampled from 100 Hz)
    'pamap2':  dict(downsample=2, window=256, step=128, participation=1.0, n_ref=600, sensors='wrist'),
    'mhealth': dict(downsample=1, window=128, step=64,  participation=1.0, n_ref=400),
    'wisdm':   dict(downsample=1, window=100, step=50,  participation=0.2, n_ref=600),
}[DATASET]

CFG = dict(
    rounds=50, local_epochs=2, batch_size=64, lr=1e-3, weight_decay=1e-4, grad_clip=5.0,
    seeds=[0, 1, 2, 3, 4], eval_every=5,
    split=(0.7, 0.1, 0.2), public_per_class=2,      # public calibration set (DF-Shield probe / FLTrust root)
    dast_base=64,
    baseline_backbone='deepconvlstm',                # backbone used by ALL FL baselines in Table A
    run_same_backbone_baselines=True,                # also run every baseline on DAST-Net (fair same-backbone table)
    methods=['fedavg', 'fedavgm', 'fedprox', 'scaffold', 'fedbn', 'feddyn', 'moon', 'fedlc', 'ours'],
    scenarios=['ideal', 'realistic', 'adverse'],
    backbones=['cnn1d', 'deepconvlstm', 'tinyhar', 'transformer', 'dastnet'],
    # ---- proposed method ----
    ours=dict(coverage=True, coverage_mode='absent', sensor_dropout=0.3, quality=True, tau=1.0, alpha=0.4, beta=0.3, gamma=0.3,
              server_momentum=0.5, secure_agg=True, df_shield=True),
    shield=dict(k=3.0, audit_tol=0.02, audit_tol_late=0.25, loss_floor=0.10, js_floor=0.01, probe_floor=0.05,
                instant_checks=3, sybil_frac=0.1, rep_beta=0.75, rep_thr=0.75, max_frac=0.5, probe_size=128),
    secagg=dict(ring_bits=32, frac_bits=20, threshold_frac=0.5),
    # ---- baseline hyper-parameters (values from the original papers) ----
    fedprox_mu=0.01, fedavgm_beta=0.9, feddyn_alpha=0.01, moon_mu=1.0, moon_tau=0.5,
    fedlc_tau=1.0, ditto_lambda=0.1,
    # ---- Byzantine study ----
    byz=dict(rounds=30, seeds=[0, 1],
             attacks=['label_flip', 'sign_flip_matched', 'alie', 'ipm', 'sign_flip_x5'],
             fracs=[0.0, 0.12, 0.23, 0.34],
             defenses=['fedavg', 'median', 'trimmed', 'krum', 'multikrum', 'fltrust', 'ours']),
    # ---- other experiments ----
    central_epochs=60, local_only_epochs=60,
    loso=dict(rounds=30, seeds=[0], shots=[0, 1, 3, 5], ft_steps=30),
    run=dict(main=True, backbones=True, ablation=True, sensitivity=True, byzantine=True,
             secagg_bench=True, centralized=True, local_only=True, loso=False,
             shield_sens=True),
    force_rerun=False,
    ckpt_every=5,          # mid-run checkpoint every N rounds (resume after crash / restart)
)
SCENARIOS = {
    'ideal':     dict(label='Best case',    dropout=0.0, attack=None,         attack_frac=0.0,  missing_p=0.0),
    'realistic': dict(label='Average case', dropout=0.2, attack=None,         attack_frac=0.0,  missing_p=0.3),
    'adverse':   dict(label='Worst case',   dropout=0.3, attack='label_flip', attack_frac=0.22, missing_p=0.6),
}
if QUICK:
    CFG.update(rounds=3, local_epochs=1, seeds=[0, 1], eval_every=1, dast_base=16,
               central_epochs=2, local_only_epochs=2)
    CFG['byz'].update(rounds=2, seeds=[0], attacks=['label_flip', 'alie', 'sign_flip_x5'], fracs=[0.0, 0.23])
    CFG['loso'].update(rounds=2, shots=[0, 1])
    CFG['run']['loso'] = True
print(f'DATASET={DATASET}  QUICK={QUICK}  rounds={CFG["rounds"]}  seeds={CFG["seeds"]}')
print(f'Results -> {OUT_DIR}')
