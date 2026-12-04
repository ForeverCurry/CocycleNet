# Scripts

- Train with the system script for [Pendulum](paper/train_pendulum.sh), [Lorenz-63](paper/train_lorenz.sh), or [KS](paper/train_ks.sh). To run all three in sequence, use [`paper/train_benchmarks.sh`](paper/train_benchmarks.sh).
- Run `bash scripts/paper/evaluate_released.sh SYSTEM` with `pendulum`, `lorenz`, or `ks` to evaluate its archived checkpoint. Pass additional options such as `--output runs/evaluation` or `--batch-size 64`. [Released checkpoint evaluator](paper/evaluate_released.sh)
- [`paper/evaluate_benchmark.sh`](paper/evaluate_benchmark.sh) evaluates a selected checkpoint and benchmark split with explicit sampling arguments.
- [`ablations/`](ablations/README.md) contains structural ablations implemented as model-parameter overrides.
- [`paper/alpha_sweep.sh`](paper/alpha_sweep.sh) runs the three Cayley parameter settings for a benchmark.
- [`recipes/`](recipes/README.md) retains the Pendulum training and evaluation wrappers.
- Generate new trajectories with `python -m dataset.generate`. [Data generation commands](../dataset/README.md#generate-benchmark-data)

The Python module entry point is `python -m exp.run`. Importing it or requesting `--help` performs no training, inference, or output writes.
