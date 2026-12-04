# Benchmark data

The benchmark archives use Git LFS. Install Git LFS before cloning or pulling the repository. The 6.14 GB KS archive is stored as four parts, each smaller than 2 GB. Assemble them into the array expected by the KS configuration and verify its SHA256 with the following command. [GitHub LFS size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage)

```bash
git lfs pull
bash dataset/KS/assemble.sh
```

| File | Shape and dtype | SHA256 | Sampling used by the configurations |
| --- | --- | --- | --- |
| `Pendulum/Pendulum.npy` | `(20000,1000,2)`, float64 | `4efa9e6b20a3a12c99c31597cf45593e35c491b4b37e76e7501c63522f00b6f3` | stride 5, `dt=0.05 s` |
| `Pendulum/test_50s/test.npy` | `(4000,5001,2)`, float64 | `dad52c426abb902e99e9dbff4c19e8b916eca791cefecfda432afa4367c7329a` | test-only extension, stride 5, 1,001 points through 50 s |
| `Lorenz/Lorenz.npy` | `(20000,1401,3)`, float64 | `a0167ec385feefb684fed7ac18794eeb77f59279eff55948b5e50a5a5378e078` | stride 1, `dt=0.01 s` |
| `KS/KS_8pi.npy` | `(20000,300,128)`, float64 | `8a414519d972af3419f1e14742c30c9a2e7e4a39d52bab84db5543eaa6d86cc6` | stride 4, `dt=1.0` |

Each full benchmark array is split by trajectory into train `[0,14000)`, validation `[14000,16000)`, and test `[16000,20000)`. The model configurations select their training, validation, and test prefixes as recorded in `configs/*.json`.

The Pendulum 50-second file preserves the original 1,000 test-prefix frames byte-for-byte and extends the 4,000 test trajectories from `t=9.99 s` to `t=50 s`. Generation used float64 batched RK4 with internal step `0.001 s`. [Archived protocol and verification](Pendulum/test_50s/README.md)

Pass alternate arrays using `--data PATH`. For a test-only array, add `--test-only` to the evaluation command.

## Generate benchmark data

Run the shared Python entry point from the repository root. Each command creates a new output directory containing `data.npy`, `protocol.json`, and `status.json`. The protocol records the seed, integration and sampling settings, data shape, and software and generator identities. The completed status records the array's SHA256.

```bash
python -m dataset.generate --system pendulum --output runs/data/pendulum
python -m dataset.generate --system lorenz --output runs/data/lorenz
python -m dataset.generate --system ks --output runs/data/ks
python -m dataset.generate --system pendulum-test-50s \
  --source dataset/Pendulum/Pendulum.npy --output runs/data/pendulum-test-50s
```

| System | Default seed | Default sampling and stored window |
| --- | ---: | --- |
| Pendulum | 0 | RK45 at `rtol=1e-10` and `atol=1e-12`. Store 1,000 points at intervals of 0.01 through time 9.99. Initial states follow the paper's bounds and energy filter. |
| Lorenz-63 | 42 | RK45 at the same tolerances. Start recording after a 10-unit burn-in and store 1,401 points at intervals of 0.01 through time 14.00 relative to the first stored frame. |
| KS | 2025 | Fourier ETDRK4 on 128 points over a periodic interval of length `8π`, with 2/3 dealiasing and random modes 1–3. Start recording after 20 steps and store 300 points at intervals of 0.25. [Kassam and Trefethen (2005)](https://doi.org/10.1137/S1064827502410633) |
| Pendulum 50-second test | Source test split | Copy frames through 9.99 seconds and continue with RK4 at step 0.001 seconds. Store 5,001 points at intervals of 0.01 through 50 seconds. |

The first three commands default to 20,000 trajectories and accept `--trajectories`, `--points`, and `--seed`. For a short check, use `--trajectories 4 --points 20`. Pendulum and Lorenz-63 also support `--workers 8` to integrate trajectories across eight CPU processes while preserving their order. To generate fresh Pendulum trajectories through 50 seconds, use `--system pendulum --points 5001`. The full benchmark configurations expect the default array shapes.

The two generated Pendulum arrays matched their archives byte-for-byte using NumPy 2.2.6 and SciPy 1.16.0. The Lorenz-63 and KS generators were checked on two full-length trajectories each. Use the archived Lorenz-63 and KS arrays for checkpoint comparisons with the paper. [Pendulum regeneration evidence](../results/pendulum_50s/source_comparison.json)
