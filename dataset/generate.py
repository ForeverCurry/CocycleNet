"""Generate benchmark trajectories and record the numerical protocol."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp


SYSTEMS = {
    "pendulum": (2, 1000, 0.01, 0),
    "lorenz": (3, 1401, 0.01, 42),
    "ks": (128, 300, 0.25, 2025),
}
PENDULUM_LOW = (-3.1, -2.0)
PENDULUM_HIGH = (3.1, 2.0)
PENDULUM_ENERGY_LIMIT = 0.99
LORENZ_LOW = (-18.0, -20.0, 0.0)
LORENZ_HIGH = (18.0, 20.0, 50.0)
LORENZ_BURN_IN = 10.0
ODE_SOLVER = {"method": "RK45", "rtol": 1e-10, "atol": 1e-12}
KS_LENGTH = 8 * np.pi
KS_SPIN_UP = 20
KS_MODES = (1, 2, 3)
KS_CONTOUR_POINTS = 32
CONTINUATION_SUBSTEPS = 10
BENCHMARK_TRAJECTORIES = 20_000
PENDULUM_TEST_START = 16_000
PENDULUM_TEST_POINTS = 5_001


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, record: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _pendulum_initial_conditions(count: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    initial = np.empty((count, 2), dtype=np.float64)
    filled = 0
    while filled < count:
        candidates = rng.uniform(PENDULUM_LOW, PENDULUM_HIGH, (1024, 2))
        theta, omega = candidates.T
        energy = 0.5 * omega**2 - np.cos(theta)
        accepted = candidates[energy < PENDULUM_ENERGY_LIMIT][: count - filled]
        initial[filled : filled + len(accepted)] = accepted
        filled += len(accepted)
    return initial


def _pendulum_rhs(state: np.ndarray) -> np.ndarray:
    return np.stack((state[..., 1], -np.sin(state[..., 0])), axis=-1)


def _pendulum_ode_rhs(_time: float, state: np.ndarray) -> tuple[float, float]:
    theta, omega = state
    return omega, -np.sin(theta)


def _lorenz_rhs(_time: float, state: np.ndarray) -> tuple[float, float, float]:
    x, y, z = state
    return 10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z


def _solve_ode(state: np.ndarray, *, times: np.ndarray, rhs) -> np.ndarray:
    if times[-1] == 0.0:
        return state[None, :]
    solution = solve_ivp(rhs, (0.0, times[-1]), state, t_eval=times, **ODE_SOLVER)
    if not solution.success or not np.isfinite(solution.y).all():
        raise RuntimeError(f"ODE integration failed: {solution.message}")
    return solution.y.T


def _generate_ode(system: str, output: np.ndarray, dt: float, seed: int, workers: int) -> None:
    times = np.arange(output.shape[1]) * dt
    if system == "pendulum":
        initial = _pendulum_initial_conditions(len(output), seed)
        rhs = _pendulum_ode_rhs
    else:
        rng = np.random.RandomState(seed)
        initial = rng.uniform(LORENZ_LOW, LORENZ_HIGH, (len(output), 3))
        times += LORENZ_BURN_IN
        rhs = _lorenz_rhs

    solve = partial(_solve_ode, times=times, rhs=rhs)
    if workers == 1:
        for index, trajectory in enumerate(map(solve, initial)):
            output[index] = trajectory
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for index, trajectory in enumerate(pool.map(solve, initial, chunksize=16)):
                output[index] = trajectory


def _generate_ks(output: np.ndarray, dt: float, seed: int) -> None:
    _, points, grid_size = output.shape
    modes = np.arange(grid_size // 2 + 1)
    wavenumbers = 2 * np.pi * modes / KS_LENGTH
    linear = wavenumbers**2 - wavenumbers**4
    exponential = np.exp(dt * linear)
    half_exponential = np.exp(0.5 * dt * linear)

    # Evaluate the ETDRK4 coefficients on the upper semicircle for a real linear operator.
    nodes = np.exp(1j * np.pi * (np.arange(KS_CONTOUR_POINTS) + 0.5) / KS_CONTOUR_POINTS)
    z = dt * linear[:, None] + nodes
    exp_z = np.exp(z)
    q = dt * np.mean(np.expm1(z / 2) / z, axis=1).real
    f1 = dt * np.mean((-4 - z + exp_z * (4 - 3 * z + z**2)) / z**3, axis=1).real
    f2 = dt * np.mean((2 + z + exp_z * (z - 2)) / z**3, axis=1).real
    f3 = dt * np.mean((-4 - 3 * z - z**2 + exp_z * (4 - z)) / z**3, axis=1).real
    multiplier = -0.5j * wavenumbers * (modes <= grid_size // 3)

    def field(spectrum):
        return np.fft.irfft(spectrum, n=grid_size, axis=-1)

    def nonlinear(spectrum):
        return multiplier * np.fft.rfft(field(spectrum) ** 2, axis=-1)

    def step(spectrum):
        n0 = nonlinear(spectrum)
        a = half_exponential * spectrum + q * n0
        na = nonlinear(a)
        b = half_exponential * spectrum + q * na
        nb = nonlinear(b)
        c = half_exponential * a + q * (2 * nb - n0)
        return exponential * spectrum + f1 * n0 + 2 * f2 * (na + nb) + f3 * nonlinear(c)

    rng = np.random.RandomState(seed)
    for first in range(0, len(output), 64):
        batch = output[first : first + 64]
        amplitudes = rng.standard_normal((len(batch), len(KS_MODES), 2))
        spectrum = np.zeros((len(batch), len(modes)), dtype=np.complex128)
        spectrum[:, KS_MODES] = amplitudes[..., 0] + 1j * amplitudes[..., 1]
        for _ in range(KS_SPIN_UP):
            spectrum = step(spectrum)
        batch[:, 0] = field(spectrum)
        for frame in range(1, points):
            spectrum = step(spectrum)
            batch[:, frame] = field(spectrum)
        if not np.isfinite(batch).all():
            raise RuntimeError(f"KS integration produced nonfinite values in batch starting at {first}")


def _extend_pendulum(source: np.ndarray, output: np.ndarray, dt: float) -> None:
    source = source[PENDULUM_TEST_START:]
    prefix_points = source.shape[1]
    if not np.isfinite(source).all():
        raise ValueError("The source Pendulum test array contains nonfinite values")
    output[:, :prefix_points] = source
    state = source[:, -1].copy()
    h = dt / CONTINUATION_SUBSTEPS
    for frame in range(prefix_points, output.shape[1]):
        for _ in range(CONTINUATION_SUBSTEPS):
            a = _pendulum_rhs(state)
            b = _pendulum_rhs(state + h * a / 2)
            c = _pendulum_rhs(state + h * b / 2)
            d = _pendulum_rhs(state + h * c)
            state = state + (h / 6) * (a + 2 * b + 2 * c + d)
        if not np.isfinite(state).all():
            raise RuntimeError(f"Pendulum integration produced nonfinite values at frame {frame}")
        output[:, frame] = state


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", choices=(*SYSTEMS, "pendulum-test-50s"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for data.npy and its protocol")
    parser.add_argument("--trajectories", type=int, help="number of trajectories, default 20000")
    parser.add_argument("--points", type=int, help="number of stored points per trajectory")
    parser.add_argument("--seed", type=int, help="MT19937 seed for initial conditions")
    parser.add_argument("--workers", type=int, default=1, help="ODE worker processes for pendulum or lorenz")
    parser.add_argument("--source", type=Path, help="full Pendulum array for pendulum-test-50s")
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.workers != 1 and args.system not in ("pendulum", "lorenz")):
        parser.error("--workers must be positive and applies only to pendulum or lorenz")

    source = None
    if args.system == "pendulum-test-50s":
        if args.source is None or any(value is not None for value in (args.trajectories, args.points, args.seed)):
            parser.error("pendulum-test-50s requires --source and uses fixed trajectories and points")
        source = np.load(args.source, mmap_mode="r", allow_pickle=False)
        if source.shape != (BENCHMARK_TRAJECTORIES, 1000, 2) or source.dtype != np.float64:
            parser.error("--source must be a float64 Pendulum array with shape (20000, 1000, 2)")
        shape = (BENCHMARK_TRAJECTORIES - PENDULUM_TEST_START, PENDULUM_TEST_POINTS, 2)
        dt = SYSTEMS["pendulum"][2]
        parameters = {
            "method": "RK4", "integration_dt": dt / CONTINUATION_SUBSTEPS,
            "source": str(args.source.resolve()), "source_sha256": _sha256(args.source),
            "test_indices": [PENDULUM_TEST_START, BENCHMARK_TRAJECTORIES],
            "preserved_points": source.shape[1],
        }
    else:
        if args.source is not None:
            parser.error("--source is only used with pendulum-test-50s")
        dimension, default_points, dt, default_seed = SYSTEMS[args.system]
        count = BENCHMARK_TRAJECTORIES if args.trajectories is None else args.trajectories
        points = default_points if args.points is None else args.points
        seed = default_seed if args.seed is None else args.seed
        if count < 1 or points < 1 or not 0 <= seed < 2**32:
            parser.error("counts must be positive and seed must be in [0, 2**32)")
        shape = (count, points, dimension)
        parameters = {"rng": "MT19937", "seed": seed}
        if args.system == "pendulum":
            parameters.update(ODE_SOLVER, workers=args.workers, initial_bounds=[PENDULUM_LOW, PENDULUM_HIGH],
                              initial_energy_max_exclusive=PENDULUM_ENERGY_LIMIT)
        elif args.system == "lorenz":
            parameters.update(ODE_SOLVER, workers=args.workers, initial_bounds=[LORENZ_LOW, LORENZ_HIGH],
                              burn_in_time=LORENZ_BURN_IN, sigma=10, rho=28, beta=8 / 3)
        else:
            parameters.update(method="ETDRK4", integration_dt=dt, periodic_length=KS_LENGTH,
                              spin_up_steps=KS_SPIN_UP, dealiasing="2/3", initial_modes=KS_MODES,
                              initial_fourier_component_std=1.0, contour_points=KS_CONTOUR_POINTS)
        if count == BENCHMARK_TRAJECTORIES:
            parameters["splits"] = {"train": [0, 14000], "validation": [14000, 16000], "test": [16000, 20000]}

    args.output.mkdir(parents=True, exist_ok=False)
    status = args.output / "status.json"
    temporary = args.output / "data.partial.npy"
    final = args.output / "data.npy"
    try:
        _write_json(args.output / "protocol.json", {
            "system": args.system, "shape": shape, "dtype": "float64", "sample_dt": dt,
            "last_sample_time": (shape[1] - 1) * dt, "parameters": parameters,
            "generator_sha256": _sha256(Path(__file__)), "numpy": np.__version__, "scipy": scipy.__version__,
        })
        _write_json(status, {"phase": "generating"})
        output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float64, shape=shape)
        if source is not None:
            _extend_pendulum(source, output, dt)
        elif args.system == "ks":
            _generate_ks(output, dt, seed)
        else:
            _generate_ode(args.system, output, dt, seed, args.workers)
        output.flush()
        del output
        digest = _sha256(temporary)
        temporary.rename(final)
        _write_json(status, {"phase": "completed", "data_sha256": digest})
    except (Exception, KeyboardInterrupt) as error:
        temporary.unlink(missing_ok=True)
        _write_json(status, {"phase": "failed", "error": repr(error)})
        raise
    print(f"Saved {final} with shape {shape} (SHA256 {digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
