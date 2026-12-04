"""Periodic one-dimensional FNO encoder and decoder for KS state fields."""

import torch
from torch import nn
from torch.nn import functional as F


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x):
        spectrum = torch.fft.rfft(x, dim=-1, norm="ortho")
        output = spectrum.new_zeros(x.shape[0], self.out_channels, spectrum.shape[-1])
        retained = min(self.modes, spectrum.shape[-1])
        output[..., :retained] = torch.einsum(
            "bik,iok->bok", spectrum[..., :retained], self.weight[..., :retained]
        )
        return torch.fft.irfft(output, n=x.shape[-1], dim=-1, norm="ortho")


class PeriodicFNO1d(nn.Module):
    """FNO1d with configurable field channels and no coordinate feature channel."""

    def __init__(self, in_channels, out_channels, points=128, widths=(32, 48, 64, 64, 80), modes=(20, 15, 10, 10), linear_head=False):
        super().__init__()
        widths, modes = tuple(widths), tuple(modes)
        if len(modes) != len(widths) - 1 or not modes or min(widths + modes) <= 0:
            raise ValueError('Expected positive widths and one mode count per block')
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.points = points
        self.lift = nn.Linear(in_channels, widths[0])
        self.spectral = nn.ModuleList(
            SpectralConv1d(a, b, k) for a, b, k in zip(widths, widths[1:], modes)
        )
        self.local = nn.ModuleList(nn.Conv1d(a, b, 1) for a, b in zip(widths, widths[1:]))
        self.head = nn.Linear(widths[-1], out_channels) if linear_head else nn.Sequential(
            nn.Linear(widths[-1], 160), nn.SELU(),
            nn.Linear(160, 160), nn.SELU(),
            nn.Linear(160, out_channels),
        )

    def forward(self, field):
        if field.ndim != 3 or field.shape[1:] != (self.points, self.in_channels):
            raise ValueError(
                f"Expected [batch, {self.points}, {self.in_channels}], got {tuple(field.shape)}"
            )
        features = self.lift(field).transpose(1, 2)
        for index, (spectral, local) in enumerate(zip(self.spectral, self.local)):
            features = spectral(features) + local(features)
            if index < len(self.spectral) - 1:
                features = F.selu(features)
        return self.head(features.transpose(1, 2))


def real_fourier_coordinates(field, layout="interleaved"):
    """Encode an even-length real field as an orthonormal real Fourier vector.

    The input ends in [points, channels]. Per channel, coordinates are ordered
    as DC, (Re/Im) pairs for positive interior modes, then Nyquist.
    """
    if field.ndim < 2:
        raise ValueError("Expected a tensor ending in [points, channels]")
    points, channels = field.shape[-2:]
    if points <= 0 or points % 2 or channels <= 0:
        raise ValueError("Real Fourier coordinates require positive channels and even points")
    if not field.is_floating_point():
        raise TypeError("Real Fourier coordinates require a real floating-point field")

    spectrum = torch.fft.rfft(field, dim=-2, norm="ortho")
    return fourier_spectrum_to_coordinates(spectrum, layout)


def fourier_spectrum_to_coordinates(spectrum, layout="interleaved"):
    """Pack rFFT coefficients into N*C independent, Parseval real coordinates."""
    if spectrum.shape[-2] < 2 or not spectrum.is_complex():
        raise ValueError("Expected complex rFFT coefficients with even positive grid size")
    if layout == "complex_block":
        # Each half has N*C/2 coordinates. Pair DC with Nyquist to retain N*C
        # independent real coordinates; all interior pairs are native modes.
        real = torch.cat((spectrum[..., :1, :].real,
                          (2.0 ** 0.5) * spectrum[..., 1:-1, :].real), dim=-2)
        imag = torch.cat((spectrum[..., -1:, :].real,
                          (2.0 ** 0.5) * spectrum[..., 1:-1, :].imag), dim=-2)
        return torch.cat((real.transpose(-2, -1).flatten(start_dim=-2),
                          imag.transpose(-2, -1).flatten(start_dim=-2)), dim=-1)
    if layout != "interleaved":
        raise ValueError(f"Unsupported Fourier layout: {layout}")
    dc = spectrum[..., :1, :].real
    nyquist = spectrum[..., -1:, :].real
    interior = torch.stack((spectrum[..., 1:-1, :].real,
                            spectrum[..., 1:-1, :].imag), dim=-2)
    interior = (interior * (2.0 ** 0.5)).flatten(start_dim=-3, end_dim=-2)
    coordinates = torch.cat((dc, interior, nyquist), dim=-2)
    return coordinates.transpose(-2, -1).flatten(start_dim=-2)


def inverse_real_fourier_coordinates(coordinates, points, channels, layout="interleaved"):
    """Decode the coordinate order produced by real_fourier_coordinates."""
    spectrum = coordinates_to_fourier_spectrum(coordinates, points, channels, layout)
    return torch.fft.irfft(spectrum, n=points, dim=-2, norm="ortho")


def coordinates_to_fourier_spectrum(coordinates, points, channels, layout="interleaved"):
    """Unpack real coordinates without an unnecessary inverse/forward FFT pair."""
    if points <= 0 or points % 2 or channels <= 0:
        raise ValueError("Real Fourier coordinates require positive channels and even points")
    if coordinates.ndim < 1 or coordinates.shape[-1] != points * channels:
        raise ValueError(
            f"Expected last dimension {points * channels}, got {tuple(coordinates.shape)}"
        )
    if not coordinates.is_floating_point():
        raise TypeError("Real Fourier coordinates require a real floating-point tensor")

    if layout == "complex_block":
        real, imag = coordinates.chunk(2, dim=-1)
        real = real.reshape(*coordinates.shape[:-1], channels, points // 2).transpose(-2, -1)
        imag = imag.reshape(*coordinates.shape[:-1], channels, points // 2).transpose(-2, -1)
        dc = torch.complex(real[..., :1, :], torch.zeros_like(real[..., :1, :]))
        interior = torch.complex(real[..., 1:, :], imag[..., 1:, :]) / (2.0 ** 0.5)
        nyquist = torch.complex(imag[..., :1, :], torch.zeros_like(imag[..., :1, :]))
        return torch.cat((dc, interior, nyquist), dim=-2)
    if layout != "interleaved":
        raise ValueError(f"Unsupported Fourier layout: {layout}")
    values = coordinates.reshape(*coordinates.shape[:-1], channels, points).transpose(-2, -1)
    dc = torch.complex(values[..., :1, :], torch.zeros_like(values[..., :1, :]))
    pairs = values[..., 1:-1, :].reshape(
        *values.shape[:-2], points // 2 - 1, 2, channels
    ) / (2.0 ** 0.5)
    interior = torch.complex(pairs[..., 0, :], pairs[..., 1, :])
    nyquist = torch.complex(values[..., -1:, :], torch.zeros_like(values[..., -1:, :]))
    spectrum = torch.cat((dc, interior, nyquist), dim=-2)
    return spectrum
