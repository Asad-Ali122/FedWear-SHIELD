"""Fast unit tests that need no dataset:  pytest -q"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from fedwear_shield.models import build_model
from fedwear_shield.secagg import RSSecAgg


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def test_dastnet_sizes_match_paper():
    assert n_params(build_model('dastnet', 11, 12, 256, 64, 'cpu')) == 504_534   # PAMAP2, wrist unit
    assert n_params(build_model('dastnet', 23, 12, 128, 64, 'cpu')) == 509_466   # MHEALTH


def test_all_backbones_forward():
    x = torch.randn(4, 128, 23)
    for name in ['dastnet', 'cnn1d', 'deepconvlstm', 'tinyhar', 'transformer']:
        logits, feat = build_model(name, 23, 12, 128, 64, 'cpu')(x)
        assert logits.shape == (4, 12) and feat.shape[0] == 4


def _check(dropped, excluded, n=9, d=5000, seed=0):
    ids = list(range(n))
    v = {i: torch.randn(d) * 0.1 for i in ids}
    sa = RSSecAgg(ring_bits=32, frac_bits=20, threshold_frac=0.5, seed=seed)
    s, info = sa.aggregate({i: v[i] for i in ids if i not in dropped}, ids, dropped=dropped, excluded=excluded)
    true = sum(v[i] for i in ids if i not in set(dropped) | set(excluded))
    assert not info['aborted']
    assert float((s.cpu() - true).abs().max()) < 1e-5          # fixed-point quantisation only
    return info


def test_secagg_exact_without_faults():
    _check(dropped=(), excluded=())


def test_secagg_recovers_dropped_and_excluded_devices():
    info = _check(dropped=(2, 5), excluded=(7,))
    assert info['recovered'] == 3


def test_secagg_upload_overhead_is_tiny():
    info = _check(dropped=(), excluded=(), d=500_000)
    assert (info['bytes_per_client'] - 4 * 500_000) / (4 * 500_000) < 0.001
