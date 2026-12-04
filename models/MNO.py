"""Native one-step MNO baselines used in the paper comparisons."""

import torch
from torch import nn
from torch.nn import functional as F


class DenseNet(nn.Module):
    def __init__(self, dimension, activation="relu"):
        super().__init__()
        if activation not in ("relu", "silu"):
            raise ValueError(f"Unsupported DenseNet activation: {activation}")
        width = dimension * 50
        sizes = [dimension] + [width] * 6 + [dimension]
        layers = []
        for index, (incoming, outgoing) in enumerate(zip(sizes, sizes[1:])):
            layers.append(nn.Linear(incoming, outgoing))
            if index < len(sizes) - 2:
                layers.append(nn.ReLU() if activation == "relu" else nn.SiLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, state):
        return self.layers(state)


class SpectralConv1d(nn.Module):
    def __init__(self, incoming, outgoing, modes):
        super().__init__()
        self.outgoing = outgoing
        self.modes = modes
        self.weight = nn.Parameter(
            torch.rand(incoming, outgoing, modes, dtype=torch.cfloat)
            / (incoming * outgoing)
        )

    def forward(self, state):
        spectrum = torch.fft.rfft(state, dim=-1, norm="ortho")
        output = spectrum.new_zeros(state.shape[0], self.outgoing, spectrum.shape[-1])
        output[..., :self.modes] = torch.einsum(
            "bik,iok->bok", spectrum[..., :self.modes], self.weight
        )
        return torch.fft.irfft(output, n=state.shape[-1], dim=-1, norm="ortho")


class FNO1d(nn.Module):
    def __init__(self, points=128, modes=None, widths=None, head_widths=None):
        super().__init__()
        widths = [32, 48, 64, 64, 80] if widths is None else list(widths)
        head_widths = [160, 160] if head_widths is None else list(head_widths)
        if len(widths) < 2 or any(type(width) is not int or width < 1
                                  for width in widths + head_widths):
            raise ValueError("FNO requires at least two positive block widths")
        blocks = len(widths) - 1
        if modes is None and blocks > 4:
            raise ValueError("More than four FNO blocks requires explicit modes")
        modes = [20, 15, 10, 10][:blocks] if modes is None else [int(modes)] * blocks
        if min(modes) < 1 or max(modes) > points // 2 + 1:
            raise ValueError("Fourier modes exceed available rFFT coefficients")

        self.register_buffer("grid", torch.arange(points, dtype=torch.float32) / points)
        self.lift = nn.Linear(2, widths[0])
        self.spectral = nn.ModuleList(
            SpectralConv1d(left, right, count)
            for left, right, count in zip(widths, widths[1:], modes)
        )
        self.local = nn.ModuleList(nn.Conv1d(left, right, 1)
                                   for left, right in zip(widths, widths[1:]))
        dimensions = [widths[-1], *head_widths, 1]
        head = []
        for index, (incoming, outgoing) in enumerate(zip(dimensions, dimensions[1:])):
            head.append(nn.Linear(incoming, outgoing))
            if index < len(dimensions) - 2:
                head.append(nn.SELU())
        self.head = nn.Sequential(*head)

    def forward(self, state):
        state = torch.stack((state, self.grid.expand_as(state)), dim=-1)
        state = self.lift(state).transpose(1, 2)
        for index, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            state = spectral(state) + local(state)
            if index < len(self.spectral) - 1:
                state = F.selu(state)
        return self.head(state.transpose(1, 2)).squeeze(-1)


class MNO(nn.Module):
    """One-step MNO model with native autoregressive rollout."""

    def __init__(self, system, *, architecture="native", fourier_modes=None,
                 fno_widths=None, fno_head_widths=None, dense_activation="relu"):
        super().__init__()
        dimensions = {"Pendulum": 2, "Lorenz": 3, "KS": 128}
        if system not in dimensions:
            raise ValueError(f"Unsupported MNO system: {system}")
        dimension = dimensions[system]
        if architecture != "native":
            raise ValueError("Only the native MNO baseline is included")
        if dense_activation != "relu" and system == "KS":
            raise ValueError("DenseNet activation applies only to Pendulum and Lorenz")
        if (fno_widths is not None or fno_head_widths is not None) and system != "KS":
            raise ValueError("FNO width settings apply only to KS")

        if system == "KS":
            self.network = FNO1d(modes=fourier_modes, widths=fno_widths,
                                 head_widths=fno_head_widths)
        else:
            self.network = DenseNet(dimension, dense_activation)
        mean = [0.0, 0.0, 23.5] if system == "Lorenz" else [0.0]
        std = {"Pendulum": 1.0, "Lorenz": 14.0, "KS": 1.4}[system]
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def encode(self, state):
        return (state - self.mean) / self.std

    def decode(self, state):
        return state * self.std + self.mean

    def step(self, state):
        return self.decode(self.network(self.encode(state)))

    def rollout(self, initial_state, points):
        if points < 1:
            raise ValueError("points must be positive")
        if initial_state.ndim == 3:
            initial_state = initial_state[:, 0]
        encoded = self.encode(initial_state)
        states = [initial_state]
        for _ in range(points - 1):
            encoded = self.network(encoded)
            states.append(self.decode(encoded))
        return torch.stack(states, dim=1)
