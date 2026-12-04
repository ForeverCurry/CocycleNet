"""Training and evaluation utilities for CocycleNet."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from models.CocycleNet import CocycleNet
from models.modules.operators import NoisySoftmax


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    "exp/experiment.py",
    "exp/run.py",
    "models/CocycleNet.py",
    "models/cocycle_operator.py",
    "models/latent-cocyclenet.py",
    "models/modules/operators.py",
    "models/modules/normalizer.py",
)


class UpdateScheduledSoftmax(NoisySoftmax):
    """Advance gate-noise decay once per optimizer update, independent of chunking."""

    def __init__(self, initial_std=1.0, final_std=0.0, decay_updates=109000,
                 seed=902025):
        super().__init__(initial_std, final_std, decay_updates)
        self.noise_seed = int(seed)
        self.updates = 0
        self._rng = None
        self._rng_device = None

    def set_updates(self, updates):
        if updates < 0:
            raise ValueError("updates must be nonnegative")
        self.updates = int(updates)
        self.step.fill_(self.updates)

    def get_current_std(self):
        ratio = min(self.updates / self.total_steps, 1.0)
        return self.init_std + ratio * (self.final_std - self.init_std)

    def step_forward(self):
        pass

    def _generator(self, device):
        device = torch.device(device)
        if self._rng is None:
            self._rng = torch.Generator(device=device).manual_seed(self.noise_seed)
            self._rng_device = device
        if self._rng_device != device:
            raise RuntimeError("Gate-noise generator cannot migrate between devices")
        return self._rng

    def forward(self, logits, split_index):
        sigma = self.get_current_std() if self.training else 0.0
        if sigma:
            noise = torch.randn(logits.shape, generator=self._generator(logits.device),
                                device=logits.device, dtype=logits.dtype)
            logits = logits + sigma * noise
        return torch.cat((logits[:, :split_index].softmax(-1),
                          logits[:, split_index:].softmax(-1)), dim=-1)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n")
    temporary.replace(path)


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def build_model(config: dict) -> CocycleNet:
    allowed = {
        "state_dim", "r0", "r1", "beta", "delta_t", "input_mean", "input_std",
        "num_experts", "complex", "gate_hidden_dim", "gate_layers", "gate_activation",
        "gate_norm", "gate_norm_eps", "gate_norm_affine", "gate_init", "gate_stable",
        "mixing", "evolution", "dynamics", "cayley_coefficient", "radius_norm",
        "compile_operator",
    }
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown model settings: {sorted(unknown)}")
    return CocycleNet(**config)


def load_split(config: dict, split: str, *, data_path: Path | None = None,
               points: int | None = None, downsample: int | None = None,
               test_only=False) -> tuple[np.ndarray, np.ndarray, Path]:
    dataset = config["dataset"]
    path = resolve_path(data_path or dataset["path"])
    raw = np.load(path, mmap_mode="r")
    stride = int(downsample or dataset["downsample"])
    count = int(points or dataset[f"{split}_points"])
    if stride < 1 or count < 2:
        raise ValueError("downsample must be positive and points must be at least two")
    if test_only:
        if raw.ndim != 3 or raw.shape[-1] != config["model"]["state_dim"]:
            raise ValueError(f"Unexpected test-only dataset shape: {raw.shape}")
        start, stop = 0, len(raw)
    else:
        if list(raw.shape) != dataset["shape"]:
            raise ValueError(f"Dataset shape mismatch: {list(raw.shape)} != {dataset['shape']}")
        start, stop = dataset["splits"][split]
    rows = np.asarray(raw[start:stop, :count * stride:stride], dtype=np.float32)
    if rows.shape != (stop - start, count, config["model"]["state_dim"]):
        raise ValueError(f"Selected trajectory shape is inconsistent: {rows.shape}")
    if not np.isfinite(rows).all():
        raise ValueError(f"Nonfinite values found in {path}")
    return rows, np.arange(start, stop, dtype=np.int64), path


def _fresh_output(path: Path) -> Path:
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty run directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _source_hashes() -> dict[str, str]:
    return {name: digest(ROOT / name) for name in SOURCE_FILES}


def _device_record(device: torch.device) -> dict:
    record = {"device": str(device), "torch": torch.__version__,
              "numpy": np.__version__, "cuda": torch.version.cuda}
    if device.type == "cuda":
        record["gpu"] = torch.cuda.get_device_name(device)
    return record


def _validate(model, data, batch_size):
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for target in data.split(batch_size):
            prediction = model.rollout(target[:, 0], target.shape[1])
            residual = model.normalize(prediction) - model.normalize(target)
            if not torch.isfinite(residual).all():
                return None
            total += residual.double().square().sum().item()
            count += residual.numel()
    return total / count


def _one_step_loss(model, batch, microbatch):
    dimension = batch.shape[-1]
    inputs = model.normalize(batch[:, :-1]).reshape(-1, dimension)
    targets = model.normalize(batch[:, 1:]).reshape_as(inputs)
    pair_count = len(inputs)
    total = 0.0
    for left in range(0, pair_count, microbatch):
        x = inputs[left:left + microbatch]
        y = targets[left:left + microbatch]
        fraction = len(x) / pair_count
        prediction = model.step_normalized(x)
        loss = ((prediction - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-12)).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite one-step relative L2 loss")
        total += float(loss.detach()) * fraction
        (loss * fraction).backward()
    if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
           for parameter in model.parameters()):
        raise FloatingPointError("Nonfinite training gradient")
    return total, pair_count


def train(config: dict, output: Path, device_name="cuda:0", threads=4,
          data_path: Path | None = None) -> dict:
    output = _fresh_output(output)
    training = config["training"]
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.set_device(device)
    torch.set_num_threads(int(threads))
    seed_everything(int(training["seed"]))

    train_np, train_indices, selected_data = load_split(config, "train", data_path=data_path)
    val_np, val_indices, _ = load_split(config, "validation", data_path=selected_data)
    data_hash = digest(selected_data)
    train_data = torch.from_numpy(train_np).to(device)
    validation_data = torch.from_numpy(val_np).to(device)

    model = build_model(config["model"]).to(device)
    noise_config = training.get("gate_noise", {})
    noise_enabled = noise_config.get("enabled", False) and model.operator.dynamics != "direct_k"
    if noise_enabled:
        model.operator.opt.softmax = UpdateScheduledSoftmax(
            initial_std=noise_config["initial_std"],
            final_std=noise_config["final_std"],
            decay_updates=noise_config["decay_updates"],
            seed=noise_config["seed"],
        ).to(device)

    batch_size = int(training["batch_trajectories"])
    microbatch = int(training.get("pair_microbatch", 1024))
    steps = int(training.get("steps_per_epoch", len(train_data) // batch_size))
    epochs = int(training["epochs"])
    if steps < 1 or steps > len(train_data) // batch_size:
        raise ValueError("steps_per_epoch must fit complete trajectory batches")

    protocol = {
        "status": "training",
        "experiment": config["name"],
        "system": config["system"],
        "configuration": config,
        "data": {"path": str(selected_data), "sha256": data_hash,
                 "shape": list(np.load(selected_data, mmap_mode="r").shape),
                 "train_indices": [int(train_indices[0]), int(train_indices[-1]) + 1],
                 "validation_indices": [int(val_indices[0]), int(val_indices[-1]) + 1]},
        "source_sha256": _source_hashes(),
        "runtime": _device_record(device),
        "created_unix": time.time(),
    }
    write_json(output / "protocol.json", protocol)
    protocol_hash = digest(output / "protocol.json")
    write_json(output / "config.json", config)
    write_json(output / "status.json", {"phase": "training", "epoch": 0,
                                         "total_epochs": epochs})

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]),
                                  weight_decay=float(training["weight_decay"]))
    warmup = int(training.get("warmup_epochs", 0))

    def lr_factor(epoch):
        if warmup and epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / max(epochs - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    order_generator = torch.Generator(device=device).manual_seed(int(training["seed"]))
    best_score, best_epoch = float("inf"), None
    updates = 0
    history = []
    started = time.perf_counter()
    validation_every = int(training["validate_every"])
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            order = torch.randperm(len(train_data), generator=order_generator, device=device)
            mean_loss = 0.0
            for batch_index in range(steps):
                begin = batch_index * batch_size
                batch = train_data[order[begin:begin + batch_size]]
                optimizer.zero_grad(set_to_none=True)
                if noise_enabled:
                    model.operator.opt.softmax.set_updates(updates)
                loss, _ = _one_step_loss(model, batch, microbatch)
                optimizer.step()
                updates += 1
                if noise_enabled:
                    model.operator.opt.softmax.set_updates(updates)
                mean_loss += loss / steps
            scheduler.step()

            validation_mse = None
            if epoch % validation_every == 0 or epoch == epochs:
                validation_mse = _validate(model, validation_data, batch_size)
                history.append({"epoch": epoch, "validation_mse": validation_mse})
                if validation_mse is not None and validation_mse < best_score:
                    best_score, best_epoch = validation_mse, epoch
                    payload = {"state_dict": model.state_dict(), "epoch": epoch,
                               "validation_mse": validation_mse,
                               "protocol_sha256": protocol_hash}
                    if noise_enabled:
                        payload["noise_state"] = {
                            "completed_updates": updates,
                            "noise_seed": int(noise_config["seed"]),
                            "decay_updates": int(noise_config["decay_updates"]),
                        }
                    temporary = output / "best.pt.tmp"
                    torch.save(payload, temporary)
                    temporary.replace(output / "best.pt")

            progress = {"phase": "training", "epoch": epoch, "total_epochs": epochs,
                        "optimizer_updates": updates, "mean_one_step_relative_l2": mean_loss,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                        "validation_mse": validation_mse, "best_epoch": best_epoch,
                        "best_validation_mse": best_score if best_epoch is not None else None,
                        "elapsed_seconds": time.perf_counter() - started,
                        "updated_unix": time.time()}
            write_json(output / "status.json", progress)
            with (output / "training.jsonl").open("a") as stream:
                stream.write(json.dumps(progress, allow_nan=False) + "\n")
            print(json.dumps(progress, allow_nan=False), flush=True)

        if best_epoch is None:
            raise FloatingPointError("No finite validation checkpoint was produced")
        payload = torch.load(output / "best.pt", map_location=device, weights_only=True)
        selected = build_model(config["model"]).to(device)
        selected.load_state_dict(payload["state_dict"], strict=True)
        selected.eval()
        reloaded_score = _validate(selected, validation_data, batch_size)
        if reloaded_score is None or not math.isclose(reloaded_score, best_score,
                                                      rel_tol=1e-6, abs_tol=1e-10):
            raise RuntimeError("Strict checkpoint reload did not reproduce validation MSE")
        write_json(output / "checkpoint_reload.json", {
            "passed": True, "strict": True, "selected_epoch": best_epoch,
            "selected_validation_mse": best_score,
            "reloaded_validation_mse": reloaded_score,
            "checkpoint_sha256": digest(output / "best.pt"),
        })
        write_json(output / "validation_history.json", {
            "scores": history, "selected_epoch": best_epoch,
            "selected_mse": best_score,
        })
        result = {"status": "completed", "system": config["system"],
                  "best_epoch": best_epoch, "best_validation_mse": best_score,
                  "optimizer_updates": updates, "training_seconds": time.perf_counter() - started,
                  "checkpoint": "best.pt", "checkpoint_sha256": digest(output / "best.pt"),
                  "protocol_sha256": protocol_hash}
        write_json(output / "result.json", result)
        write_json(output / "status.json", {"phase": "completed", **result})
        return result
    except Exception as error:
        write_json(output / "status.json", {"phase": "failed", "error": repr(error),
                                             "updated_unix": time.time()})
        raise


def _describe(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return {
        "n": int(values.size),
        "finite_n": int(finite.size),
        "nonfinite_n": int(values.size - finite.size),
        "mean": float(finite.mean()) if finite.size else None,
        "std_ddof1": float(finite.std(ddof=1)) if finite.size > 1 else None,
        "median": float(np.median(finite)) if finite.size else None,
    }


@torch.inference_mode()
def evaluate(config: dict, checkpoint: Path, output: Path, *, data_path=None,
             points=None, downsample=None, test_only=False, device_name="cuda:0",
             batch_size=128) -> dict:
    output = _fresh_output(output)
    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        torch.cuda.set_device(device)

    truth, indices, selected_data = load_split(
        config, "test", data_path=data_path, points=points,
        downsample=downsample, test_only=test_only)
    checkpoint = Path(checkpoint).resolve()
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if "state_dict" not in payload:
        raise ValueError("Expected a public CocycleNet checkpoint with a state_dict")
    model = build_model(config["model"]).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()

    point_count = truth.shape[1]
    dt = float(config["dataset"]["physical_dt"])
    vpt_dt = float(config["dataset"].get("vpt_dt", dt))
    reference_std = float(config["dataset"]["reference_std"])
    error = np.full((len(truth), point_count), np.nan, dtype=np.float64)
    invalid = np.ones((len(truth), point_count), dtype=bool)
    predictions = []
    started = time.perf_counter()
    for left in range(0, len(truth), batch_size):
        target = truth[left:left + batch_size]
        initial = torch.as_tensor(target[:, 0].copy(), device=device)
        prediction = model.rollout(initial, target.shape[1]).cpu().numpy()
        predictions.append(prediction)
        with np.errstate(over="ignore", invalid="ignore"):
            residual = prediction.astype(np.float64) - target.astype(np.float64)
            error[left:left + len(target)] = np.sqrt(np.mean(residual ** 2, axis=-1))
        invalid[left:left + len(target)] = ~np.isfinite(prediction).all(axis=-1)
        print(f"EVALUATION samples={left + len(target)}/{len(truth)}", flush=True)

    prediction = np.concatenate(predictions, axis=0)
    invalid |= ~np.isfinite(error)
    finite_trajectory = ~invalid.any(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        squared = (prediction[:, 1:].astype(np.float64) - truth[:, 1:].astype(np.float64)) ** 2
        trajectory_rmse = np.sqrt(np.mean(squared, axis=(1, 2)))
    trajectory_rmse[~finite_trajectory] = np.nan
    cap = dt * (point_count - 1)
    metrics = {}
    event_times = {}
    for threshold in (0.1, 0.2):
        event = (error >= threshold * reference_std) | invalid
        censored = ~event.any(axis=1)
        first = np.where(censored, point_count - 1, event.argmax(axis=1))
        values = first.astype(np.float64) * vpt_dt
        values[censored] = cap if vpt_dt == dt else cap * (vpt_dt / dt)
        event_times[f"vpt_{threshold:.1f}"] = values
        event_times[f"censored_{threshold:.1f}"] = censored
        metrics[f"vpt_{threshold:.1f}"] = {
            **_describe(values),
            "censored_count": int(censored.sum()),
            "censored_fraction": float(censored.mean()),
            "threshold_physical_rmse": threshold * reference_std,
        }

    result = {
        "status": "completed",
        "system": config["system"],
        "model": "CocycleNet",
        "sample_count": int(len(truth)),
        "trajectory_rmse_future": _describe(trajectory_rmse),
        "metrics": metrics,
        "nonfinite_trajectories": int((~finite_trajectory).sum()),
        "time": {"physical_sample_interval": dt, "vpt_step": vpt_dt,
                 "last_sample_time": dt * (point_count - 1), "vpt_cap": cap},
        "uncertainty": "sample standard deviation across test trajectories (ddof=1); one training seed",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": digest(checkpoint),
        "data": {"path": str(selected_data), "sha256": digest(selected_data),
                 "shape": list(np.load(selected_data, mmap_mode="r").shape),
                 "selected_points": point_count, "downsample": int(downsample or config["dataset"]["downsample"])},
        "indices": [int(indices[0]), int(indices[-1]) + 1],
        "runtime": _device_record(device),
        "evaluation_seconds": time.perf_counter() - started,
    }
    np.savez_compressed(output / "per_trajectory.npz", rmse=error, invalid=invalid,
                        trajectory_rmse=trajectory_rmse, test_indices=indices,
                        **event_times)
    write_json(output / "config.json", config)
    write_json(output / "result.json", result)
    write_json(output / "status.json", {"phase": "completed", "result": "result.json"})
    return result
