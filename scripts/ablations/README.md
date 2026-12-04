# Ablations

Run the signed mixing, Euler, and direct-matrix variants for one benchmark with `bash scripts/ablations/run_structural.sh pendulum`. The same command accepts `lorenz` and `ks`. It uses the main experiment configuration and changes settings through `--set`. The common runner records the resolved configuration, source hashes, data hash, selected checkpoint, and validation history in a new run directory.

| Variant | Configuration override |
| --- | --- |
| `no_convex` | `model.mixing="signed"` |
| `euler` | `model.evolution="euler"` |
| `direct_matrix` | `model.dynamics="direct_k"` and `training.gate_noise.enabled=false`. The direct gate emits a transition matrix. |

Run one variant with `bash scripts/ablations/run_config.sh configs/pendulum.json euler`. The common runner also accepts `alpha_0p01`, `alpha_0p05`, `alpha_0p10`, `complex_state`, and `stable_gate_output`. The complex option requires an even number of stored coordinates.

Run from any working directory with `bash scripts/ablations/pendulum/no_convex.sh`, `euler.sh`, `direct_matrix.sh`, `alpha_0p01.sh`, `complex_state.sh`, or `stable_gate_output.sh`. Set `PENDULUM_SOURCE_DATA=/path/to/Pendulum.npy` to use a source-project copy. These scripts train independent runs; they do not overwrite the released checkpoint.

`model.cayley_coefficient` multiplies `model.delta_t` inside the Cayley transform. The Pendulum release configuration uses `0.5 x 0.1 = alpha 0.05`; `alpha_0p01.sh` changes the coefficient to `0.1` while keeping all other settings fixed. `complex_state.sh` explicitly switches two stored real coordinates to one complex dimension. The default Pendulum configuration sets `complex=false` to match the released checkpoint.
