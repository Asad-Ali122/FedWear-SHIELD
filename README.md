# FedWear-SHIELD

**Fault-Tolerant Federated Learning with Secure Aggregation for Wearable Health Sensor Networks**

FedWear-SHIELD trains one activity-recognition model across many wearable users without collecting their data. It keeps working when the deployment goes wrong in three common ways:

- a **sensor stops working**;
- a **device drops out** in the middle of a round;
- a **device is faulty or malicious**.

Throughout, the server never sees an individual model update.

![FedWear-SHIELD overview](docs/framework.png)

The framework makes three contributions that form one pipeline:

| # | Component | What it does | Code |
|---|---|---|---|
| 1 | **Fault-tolerant local learning** | DAST-Net trained with missing-sensor augmentation (MSA) and a coverage-aware loss (CAL). Each device also computes screening statistics that reveal nothing about its update. | `fedwear_shield/models.py`, `local_train` in `pipeline.py` |
| 2 | **RS-SecAgg** | Secure aggregation with private quality weights. It can remove the masks of devices that **drop out** and of devices **excluded after upload**, so the server learns only the weighted sum. | `fedwear_shield/secagg.py` |
| 3 | **DF-Shield** | Reputation-based screening that uses only the statistics from 1. It decides which devices RS-SecAgg excludes or down-weights. | `fedwear_shield/dfshield.py` |

## Main results

Macro-F1 (%) over 5 seeds. All federated methods use the same DAST-Net backbone and the same leak-free temporal split.

| Dataset | Scenario | Best of 8 baselines | FedWear-SHIELD |
|---|---|---|---|
| PAMAP2 | Best case (no faults) | 86.20 (FedBN) | 82.45 |
| PAMAP2 | Average case | 80.67 | 80.76 |
| PAMAP2 | **Worst case** | 64.46 (FedLC) | **76.31** (+11.85) |
| MHEALTH | Best case | 99.48 (FedAvg) | 99.83 |
| MHEALTH | Average case | 93.24 (FedProx) | **98.66** (+5.42) |
| MHEALTH | **Worst case** | 79.47 (SCAFFOLD) | **95.77** (+16.30) |

- **Faulty-device study** (five attacks, up to one third of devices faulty): DF-Shield excludes 86.7–98.3% of faulty uploads on PAMAP2 and 86.7–100% on MHEALTH, without seeing any update.
- **RS-SecAgg** reproduces the plaintext sum to within 3.6 × 10⁻⁶ and adds 0.016% to the upload size.

Every table in the paper is in [`results/`](results/).

## Installation

```bash
git clone https://github.com/Asad-Ali122/FedWear-SHIELD.git
cd FedWear-SHIELD
conda env create -f environment.yml && conda activate fedwear     # or: pip install -r requirements.txt
pytest -q                                                          # 5 unit tests, no data needed
```

Python 3.9 or later and PyTorch 1.13 or later are required (the paper used PyTorch 1.13.1 with CUDA 11.7). A GPU is recommended for the full protocol; the unit tests and the `--quick` runs work on a CPU.

## Data

Both datasets are public (UCI Machine Learning Repository).

```bash
bash scripts/download_data.sh          # creates data/PAMAP2_Dataset/Protocol and data/MHEALTHDATASET
```

If you download them manually, see [`data/README.md`](data/README.md).

## Reproducing the paper

```bash
# 1) smoke test, a few minutes: checks that everything runs
python experiments/run_mhealth.py --data-root data/MHEALTHDATASET --quick

# 2) PAMAP2: all experiments, then tables, figures and a summary JSON
python experiments/run_pamap2.py --data-root data/PAMAP2_Dataset/Protocol

# 3) MHEALTH: same protocol (main comparison, centralised reference, faulty-device study)
python experiments/run_mhealth.py --data-root data/MHEALTHDATASET
```

- Every finished run is cached as JSON, so a stopped job resumes where it left off.
- Useful options:
  - `--only main,byzantine` runs a subset of the PAMAP2 experiments
    (choices: `reference, main, backbones, ablation, sensitivity, shield_sensitivity, byzantine, secagg`).
  - `--report-only` rebuilds the tables and figures from the saved runs.
  - `--worker k --n-workers n` splits the MHEALTH jobs over several GPUs.
- The full protocol takes roughly 1–2 GPU-days per dataset. All settings, with the values used in the paper, are in [`fedwear_shield/config.py`](fedwear_shield/config.py).

| Experiment | Script | Paper |
|---|---|---|
| Main comparison, 8 baselines × 3 scenarios | `run_pamap2.py`, `run_mhealth.py` | Results 4.1 |
| Faulty-device study vs 6 robust aggregators | both scripts | Results 4.2 |
| Ablation | `run_pamap2.py --only ablation` | Results 4.4 |
| Backbone comparison | `run_pamap2.py --only backbones` | Results 4.5 |
| RS-SecAgg cost and recovery | `run_pamap2.py --only secagg` | Results 4.6 |
| Sensitivity of the quality weights | `run_pamap2.py --only sensitivity` | Results 4.7, Figure 11 |
| Sensitivity of the DF-Shield thresholds (κ, δ₀, β_r) | `run_pamap2.py --only shield_sensitivity` | Results 4.8, Table 14 |

The notebooks in [`notebooks/`](notebooks/) contain the same code in one file per dataset, for Jupyter or Colab. The DF-Shield threshold sensitivity (Results 4.8) is run only by `run_pamap2.py`.

### DF-Shield threshold sensitivity (Results 4.8, Table 14)

One DF-Shield parameter is changed at a time around the default (κ = 3, δ₀ = 0.02, β_r = 0.75) on PAMAP2,
in the best and worst case, with seeds 0–2:

| Parameter | Values | Name in `config.py` (`CFG['shield']`) |
|---|---|---|
| z-score threshold κ | 2, 2.5, 3, 3.5, 4 | `k` |
| initial self-audit tolerance δ₀ | 0.01, 0.02, 0.05 | `audit_tol` |
| reputation memory β_r | 0.5, 0.75, 0.9 | `rep_beta` |

```bash
python experiments/run_pamap2.py --data-root data/PAMAP2_Dataset/Protocol --only shield_sensitivity
```

This writes `shield_sensitivity.csv` (one row per setting, scenario and seed) and
`tableF_shield_sensitivity.csv` / `.tex` (the means in Table 14). The values reported in the paper are in
[`results/pamap2/`](results/pamap2/).

## Repository structure

```
fedwear_shield/
  config.py      all hyper-parameters, scenarios and experiment switches
  datasets.py    PAMAP2 / MHEALTH / WISDM loaders, leak-free temporal windowing
  models.py      DAST-Net and the 1D-CNN, DeepConvLSTM, TinyHAR and Transformer backbones
  secagg.py      RS-SecAgg
  dfshield.py    DF-Shield, robust aggregation rules (Median, Trimmed mean, Krum, Multi-Krum, FLTrust), attacks
  pipeline.py    federated partition, local training (MSA, CAL), 8 baselines, FedWear-SHIELD, references
experiments/     run_pamap2.py, run_mhealth.py
results/         the CSV tables reported in the paper (and the LaTeX source of Table 14)
notebooks/       single-notebook versions
tests/           unit tests (model sizes, secure-aggregation exactness and recovery)
```

## Baselines

All baselines are re-implemented in one engine with their published hyper-parameters and run on the same backbone and split:

- FedAvg (McMahan et al., 2017)
- FedAvgM (Hsu et al., 2019)
- FedProx (Li et al., 2020)
- SCAFFOLD (Karimireddy et al., 2020)
- FedBN (Li et al., 2021)
- FedDyn (Acar et al., 2021)
- MOON (Li et al., 2021)
- FedLC (Zhang et al., 2022)

Byzantine defences: coordinate-wise Median, Trimmed mean, Krum, Multi-Krum and FLTrust.

## Notes on the implementation

- The key agreement in RS-SecAgg is simulated in a 127-bit prime field so that experiments run quickly. A deployment would use X25519 and authenticated channels. The masking, ring arithmetic, Shamir recovery and decoding are the same as described in the paper.
- The code simulates all clients in one process. No data leave the machine.

## Citation

If you use this code, please cite:

```bibtex
@article{fedwearshield2026,
  title   = {FedWear-SHIELD: Fault-Tolerant Federated Learning with Secure Aggregation for Wearable Health Sensor Networks},
  author  = {Ali, Asad and Huang, Jianjun},
  journal = {Sensors},
  year    = {2026},
  note    = {under review}
}
```

## License

MIT, see [LICENSE](LICENSE). The datasets keep their own UCI licences (CC BY 4.0).
