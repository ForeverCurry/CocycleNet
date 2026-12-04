# CocycleNet

Code and experiment records for *Stability-Guaranteed and Structure-Preserving Cocycle Networks for Learning Complex Dynamics*.

This release includes the benchmark arrays, one archived CocycleNet checkpoint per system, parameter-based training and ablation entry points, and the paper's reported experiment results. The included result verification reruns the Pendulum checkpoint through the public evaluator.

## Repository layout

```text
configs/                         benchmark and model configurations
models/CocycleNet.py             parameter-controlled CocycleNet
models/latent-cocyclenet.py      encoder-operator-decoder variant
models/cocycle_operator.py       shared gate and evolution operators
exp/run.py                       training and checkpoint evaluation CLI
dataset/                         benchmark arrays and shared trajectory generator
checkpoints/                     selected CocycleNet weights and protocols
scripts/paper/                   benchmark training entry points
scripts/ablations/               parameter-driven ablation entry points
results/pendulum_50s/            public-run output and source comparison
```

Large benchmark archives and the KS checkpoint are tracked with Git LFS. Install Git LFS before cloning, run `git lfs pull`, then run `bash dataset/KS/assemble.sh` to assemble and verify the KS array. [Dataset files, hashes, and splits](dataset/README.md)

## Setup and commands

Use Python 3.10 or newer and install a PyTorch build for the available CPU or CUDA runtime.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Imports and `--help` do not start training, inference, or file writes. Training runs create timestamped output directories with resolved configuration, source/data hashes, training history, checkpoint selection, and strict reload verification.

### Generate benchmark data

```bash
python -m dataset.generate --system pendulum --output runs/data/pendulum
python -m dataset.generate --system lorenz --output runs/data/lorenz
python -m dataset.generate --system ks --output runs/data/ks
python -m dataset.generate --system pendulum-test-50s \
  --source dataset/Pendulum/Pendulum.npy --output runs/data/pendulum-test-50s
```

The first three commands generate 20,000 trajectories each using the default benchmark shapes. The fourth rebuilds the 50-second test array from the archived Pendulum test split. Each command writes its array, numerical protocol, and checksum under the specified directory. [Generation settings and options](dataset/README.md#generate-benchmark-data)

## Experiments and paper results

The values in the following tables are transcribed from the manuscript. Pendulum VPT is in seconds. Lorenz-63 and KS VPT are in Lyapunov times. Values are mean ± standard deviation across test trajectories.

### Prediction and distribution

| System | Model | VPT | RMSE | Wasserstein-1 |
| --- | --- | ---: | ---: | ---: |
| Pendulum | LRAN | 2.5 ± 3.4 | 1.386 ± 0.644 | 0.169 ± 0.059 |
| Pendulum | DeepKoopman | 44.9 ± 11.9 | 0.094 ± 0.299 | 0.0113 ± 0.0121 |
| Pendulum | MNO | 46.0 ± 10.8 | 0.057 ± 0.193 | 0.0064 ± 0.0135 |
| Pendulum | CocycleNet | 50.0 ± 0.0 | 0.001 ± 0.002 | 0.000748 ± 0.000828 |
| Lorenz-63 | LRAN | 0.6 ± 0.6 | 11.164 ± 6.767 | 9.03 ± 0.25 |
| Lorenz-63 | DeepKoopman | 1.0 ± 0.6 | 43.218 ± 14.062 | 30.21 ± 0.09 |
| Lorenz-63 | MNO | 1.9 ± 1.6 | 9.098 ± 2.273 | 0.51 ± 0.18 |
| Lorenz-63 | CocycleNet | 6.2 ± 1.4 | 3.636 ± 2.273 | 0.38 ± 0.10 |
| KS | LRAN | 0.0 ± 0.3 | 1.11 ± 0.36 | 8944.73 ± 5963.81 |
| KS | DeepKoopman | 2.4 ± 3.1 | 1.16 ± 0.32 | 3.30 ± 0.67 |
| KS | MNO | 12.4 ± 3.7 | 0.33 ± 0.35 | 1.58 ± 0.62 |
| KS | CocycleNet | 12.3 ± 3.9 | 0.34 ± 0.38 | 1.62 ± 0.88 |

The shared CocycleNet training command is [`scripts/paper/train_benchmarks.sh`](scripts/paper/train_benchmarks.sh), with per-system settings in [`configs/`](configs/). Comparison implementations are in [`models/LRAN.py`](models/LRAN.py), [`models/deepkoopman.py`](models/deepkoopman.py), and [`models/MNO.py`](models/MNO.py). The table above records paper values.

### Lyapunov spectra

The paper estimates finite-time spectra with the Benettin algorithm and discrete QR factorization. CocycleNet's reported mean ± SD and per-exponent MAE are listed below.

| System | λ₁ mean ± SD | MAE(λ₁) | λ₂ mean ± SD | MAE(λ₂) | λ₃ mean ± SD | MAE(λ₃) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pendulum | 0.032 ± 0.014 | 2.1e-5 | -0.032 ± 0.014 | 1.0e-6 | n/a | n/a |
| Lorenz-63 | 0.91 ± 0.01 | 1.6e-3 | -0.00 ± 0.00 | 2.5e-4 | -11.5 ± 0.1 | 3.0 |
| KS | 0.012 ± 0.018 | 4e-4 | 0.004 ± 0.005 | 0.010 | 0.003 ± 0.001 | 0.014 |

### Dynamical interpretability

| Return-time benchmark | Model | Valid returns | MAE (ms) | Max error (ms) |
| --- | --- | ---: | ---: | ---: |
| Pendulum | LRAN | 100 / 100 | 800.502 | 1742.191 |
| Pendulum | DeepKoopman | 100 / 100 | 4.220 | 25.326 |
| Pendulum | MNO | 100 / 100 | 2.193 | 10.540 |
| Pendulum | CocycleNet | 100 / 100 | 0.031 | 0.177 |
| Lorenz-63 | LRAN | 72 / 100 | 288.44 | 1433.32 |
| Lorenz-63 | DeepKoopman | 100 / 100 | 323.82 | 3241.76 |
| Lorenz-63 | MNO | 100 / 100 | 82.00 | 1208.55 |
| Lorenz-63 | CocycleNet | 100 / 100 | 1.09 | 73.06 |

| Benchmark | Generator-induced speed MAE | Mean reference speed | Relative MAE | Mean absolute symmetry residual |
| --- | ---: | ---: | ---: | ---: |
| Pendulum | 0.0034 | 0.9593 | 0.35% | 8.56e-6 |
| Lorenz-63 | 1.3146 | 85.9921 | 1.53% | 8.75e-3 |

### Structural ablation

| Variant | Pendulum RMSE / VPT | Lorenz-63 RMSE / VPT | KS RMSE / VPT |
| --- | ---: | ---: | ---: |
| No convex mixing | 0.4 ± 1.2 / 38.3 ± 13.8 | 7.8 ± 2.1 / 3.1 ± 1.5 | 1.7 ± 0.1 / 0.2 ± 0.0 |
| Euler | 0.004 ± 0.015 / 49.6 ± 2.7 | 3.8 ± 2.3 / 6.1 ± 1.5 | 0.3 ± 0.4 / 12.3 ± 4.0 |
| Direct matrix | 0.0020 ± 0.0028 / 50.0 ± 0.1 | 4.2 ± 2.4 / 5.9 ± 1.5 | 0.5 ± 0.4 / 9.5 ± 3.7 |
| Latent CocycleNet | 0.03 ± 0.10 / 47.6 ± 7.8 | 5.1 ± 2.5 / 5.3 ± 1.6 | 0.8 ± 0.5 / 6.1 ± 4.4 |
| Full CocycleNet | 0.0011 ± 0.0017 / 50.0 ± 0.0 | 3.6 ± 2.3 / 6.2 ± 1.4 | 0.3 ± 0.4 / 12.3 ± 3.9 |

### Cayley coefficient sensitivity

| System | α | RMSE | VPT | Maximum learned generator norm |
| --- | ---: | ---: | ---: | ---: |
| Pendulum | 0.01 | 0.007 ± 0.040 | 49.2 ± 4.1 | 2.93 |
| Pendulum | 0.05 | 0.001 ± 0.002 | 50.0 ± 0.0 | 0.55 |
| Pendulum | 0.10 | 0.004 ± 0.013 | 49.7 ± 2.3 | 0.88 |
| Lorenz-63 | 0.01 | 5.04 ± 2.30 | 5.3 ± 1.5 | 11.95 |
| Lorenz-63 | 0.05 | 3.64 ± 2.27 | 6.2 ± 1.4 | 3.03 |
| Lorenz-63 | 0.10 | 4.61 ± 2.51 | 5.7 ± 1.6 | 2.40 |
| KS | 0.01 | 0.37 ± 0.43 | 12.0 ± 4.0 | 71.14 |
| KS | 0.05 | 0.34 ± 0.38 | 12.3 ± 3.9 | 16.50 |
| KS | 0.10 | 0.34 ± 0.38 | 12.3 ± 3.9 | 8.95 |

## Shell entry points

### Main prediction experiments

Train the CocycleNet models using the benchmark configurations for the prediction table above.

```bash
bash scripts/paper/train_pendulum.sh
bash scripts/paper/train_lorenz.sh
bash scripts/paper/train_ks.sh
```

Set `DEVICE` to select a device and `PENDULUM_DATA`, `LORENZ_DATA`, or `KS_DATA` to use another array. The scripts also accept the training CLI options. For example, `bash scripts/paper/train_pendulum.sh --data runs/data/pendulum/data.npy` trains on a freshly generated array. The archived experiment configurations explicitly use `complex=false` and record the coordinate counts in their checkpoint protocols.

### Evaluate the released checkpoints

```bash
bash scripts/paper/evaluate_released.sh pendulum
bash scripts/paper/evaluate_released.sh lorenz
bash scripts/paper/evaluate_released.sh ks
```

Pendulum uses 4,000 trajectories at 1,001 points through 50 seconds. Lorenz-63 uses 1,000 points per trajectory and KS uses 75. All three commands report trajectory RMSE and VPT at normalized thresholds 0.1 and 0.2. Set `PENDULUM_TEST_DATA=runs/data/pendulum-test-50s/data.npy` to evaluate the rebuilt test array. The evaluation arguments include `--output`, `--batch-size`, and `--checkpoint` for alternate runs. [Training and evaluation script index](scripts/README.md)

### Structural ablation and Cayley sensitivity

```bash
bash scripts/ablations/run_structural.sh pendulum
bash scripts/ablations/run_structural.sh lorenz
bash scripts/ablations/run_structural.sh ks

bash scripts/paper/alpha_sweep.sh configs/pendulum.json
bash scripts/paper/alpha_sweep.sh configs/lorenz.json
bash scripts/paper/alpha_sweep.sh configs/ks.json
```

Each structural batch runs signed mixing, Euler evolution, and direct-matrix training. To run one variant, use `bash scripts/ablations/run_config.sh configs/pendulum.json no_convex`, substituting `euler` or `direct_matrix` as needed. [Configuration overrides](scripts/ablations/README.md)

The paper's latent result uses the shared implementation in `models/latent-cocyclenet.py`. The public commands cover CocycleNet training, prediction metrics, and the listed parameter ablations. The latent training recipe, baseline experiment commands, and analysis commands are still pending.

## Released checkpoints and verification

| System | Checkpoint | Complex dimensions / stored real coordinates | Source SHA256 |
| --- | --- | --- | --- |
| Pendulum | [`best.pt`](checkpoints/pendulum/CocycleNet/best.pt) | 0 / 2 | `b0be23d48292f7642cb2d15491ac79b06fc24a2c1cd0022d979fbbf9dbfa9bf6` |
| Lorenz-63 | [`best.pt`](checkpoints/lorenz/CocycleNet/best.pt) | 0 / 3 | `ba2c84e9763cc327d1c32ad9f83e4e7f5803cb432983e57a9d0ea29ad36d43ee` |
| KS | [`best.pt`](checkpoints/KS/CocycleNet/best.pt) | 0 / 128 | `704cdc2ea9317ba24a3fb103cd6aa4c83e7f57720b535d3bca39aee596952de3` |

The Pendulum checkpoint is the all-Kaiming run used for the paper's `Full` Pendulum result. Its protocol, data identities, and 50-second public-run evidence are in [`checkpoints/pendulum/CocycleNet/protocol.json`](checkpoints/pendulum/CocycleNet/protocol.json) and [`results/pendulum_50s/`](results/pendulum_50s/). The CocycleNet class defaults to `complex=true`. The archived checkpoints explicitly record their real-coordinate settings. Radius norms and thresholds are recorded per checkpoint. The complete checkpoint index is in [`checkpoints/README.md`](checkpoints/README.md).

The validation in this release ran in the `koopa` container on an RTX 3090. The Pendulum public entry point produced future RMSE `0.0011106879301293062 ± 0.0016754209763466036`. VPT at thresholds 0.1 and 0.2 was `50.0 ± 0.0 s`, with 4,000/4,000 trajectories right-censored at 50 seconds. The public per-time RMSE array exactly matches the source-project array. See [`source_comparison.json`](results/pendulum_50s/source_comparison.json).

## Code and result scope

The paper values above are manuscript results. The public-run comparison independently verifies the Pendulum checkpoint and its saved per-trajectory error array. The public CLI trains CocycleNet and supports its parameter ablations. The article's LRAN, DeepKoopman, MNO, spectral, distributional, return-time, speed, and symmetry values are listed above as reported results. Each checkpoint protocol identifies the archived artifact and its source.

## Citation and license

This repository is released under the MIT License, available in [`LICENSE`](LICENSE).
