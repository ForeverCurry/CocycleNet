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
