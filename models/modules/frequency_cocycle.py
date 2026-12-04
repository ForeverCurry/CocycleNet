"""Shared complex channel experts and a local gate for each rFFT frequency."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from models.fno_codec import coordinates_to_fourier_spectrum, fourier_spectrum_to_coordinates
from models.modules.operators import Ada_opt, radial_dissipation_strength


class FrequencyMixture(Ada_opt):
    """Reuse expert/gate initialization, with softmax on the last axis of B,F,E."""

    def __init__(self, args):
        super().__init__(
            2 * args.codec_channels, args.hidden_dim, args.gate_layers,
            args.num_skew, args.num_self, args.num_sym, False, True,
            gate_activation=getattr(args, 'gate_act', 'Silu'),
            gate_norm=getattr(args, 'gate_norm', 'none'),
            gate_norm_eps=getattr(args, 'gate_norm_eps', 1e-5),
            gate_norm_affine=getattr(args, 'gate_norm_affine', False),
            gate_init=getattr(args, 'gate_init', None),
            noise_seed=getattr(args, 'ablation_noise_seed', None),
        )

    def probabilities(self, spectrum):
        # Raw orthonormal coefficients, without the Parseval packing sqrt(2).
        logits = self.gate(torch.cat((spectrum.real, spectrum.imag), dim=-1))
        if self.training:
            if self.noise_seed is None:
                noise = torch.randn_like(logits)
            else:
                rng = torch.Generator(device=logits.device)
                rng.manual_seed(self.noise_seed + int(self.softmax.step))
                noise = torch.randn(logits.shape, generator=rng,
                                    device=logits.device, dtype=logits.dtype)
            logits = logits + noise * self.softmax.get_current_std()
            self.softmax.step_forward()
        return logits.softmax(dim=-1)

    def get_matrix(self, z, delta_t, generators, x=None):
        raise NotImplementedError('Use probabilities(spectrum); no global latent matrix exists')


class FrequencyCocycle(nn.Module):
    """Frequency-local Cayley updates with optional shared global RMS dissipation.

    External states use N*C independent real Fourier coordinates. Interior modes
    use [Re(C), Im(C)] complex blocks; DC/Nyquist use real C-dimensional solves.
    """

    def __init__(self, args):
        super().__init__()
        if (not args.complex or args.cartesian_dec
                or getattr(args, 'mixing', 'convex') != 'convex'
                or getattr(args, 'evolution', 'cayley') != 'cayley'
                or getattr(args, 'dynamics', 'generator_mix') != 'generator_mix'):
            raise ValueError('frequency_channel requires complex=True, general convex experts and Cayley')
        if args.num_sym or args.num_self or args.num_skew < 1:
            raise ValueError('frequency_channel uses num_skew>0 general complex experts, num_self=num_sym=0')
        self.points = args.enc_in
        self.channels = args.codec_channels
        self.layout = getattr(args, 'latent_fourier_layout', 'interleaved')
        if self.points < 4 or self.points % 2 or self.channels < 1:
            raise ValueError('Expected even points>=4 and positive channels')
        if args.dynamic_dim != self.points * self.channels:
            raise ValueError('dynamic_dim must equal points*channels')
        self.delta_t = args.delta_t
        self.step = args.seq_len
        self.activation_checkpoint = getattr(args, 'frequency_checkpoint', True)
        self.dynamics = 'generator_mix'
        self.evolution = 'cayley'
        self.dissipative_beta = float(getattr(args, 'dissipative_beta', 0.0))
        self.dissipative_r0 = getattr(args, 'dissipative_r0', None)
        self.dissipative_r1 = getattr(args, 'dissipative_r1', None)
        if self.delta_t <= 0 or self.dissipative_beta < 0:
            raise ValueError('Require positive delta_t and nonnegative dissipative_beta')
        if self.dissipative_beta:
            if (self.dissipative_r0 is None or self.dissipative_r1 is None
                    or not 0 < self.dissipative_r0 < self.dissipative_r1
                    or .5 * self.delta_t * self.dissipative_beta >= 1):
                raise ValueError('Invalid RMS dissipation radii or Cayley step')
        self.opt = FrequencyMixture(args)
        # Delayed import avoids a module cycle while reusing the existing solver.
        from models.cocycle_operator import CayleyEvolution
        self.cayley = CayleyEvolution(2 * self.channels)
        self.endpoint_cayley = CayleyEvolution(self.channels)
        self.gate_prob_recording = False
        self.gate_probs_all_steps = []
        self.dissipative_gate_fraction = None

    def _dissipation_strength(self, coordinates):
        return radial_dissipation_strength(coordinates, self.dissipative_r0, self.dissipative_r1)

    def _solve(self, matrices, vectors, solver, strength):
        matrices = self.delta_t * matrices
        if strength is not None:
            weight = strength[:, None, None, None]
            matrices = ((1 - weight) * matrices
                        - self.delta_t * self.dissipative_beta * weight * solver.I)
        shape = vectors.shape
        return solver(matrices.reshape(-1, solver.dim, solver.dim),
                      vectors.reshape(-1, solver.dim)).reshape(shape)

    def advance(self, spectrum, coordinates, generators):
        probabilities = self.opt.probabilities(spectrum)
        strength = self._dissipation_strength(coordinates) if self.dissipative_beta else None
        # Keep stochastic gate/noise scheduling outside recomputation. Only the
        # deterministic mixtures and solves are recomputed during backward.
        if self.activation_checkpoint and self.training and torch.is_grad_enabled():
            result = checkpoint(self._evolve, spectrum, probabilities, strength, generators,
                                use_reentrant=False)
        else:
            result = self._evolve(spectrum, probabilities, strength, generators)
        return result, probabilities, strength

    def _evolve(self, spectrum, probabilities, strength, generators):
        c = self.channels
        interior_matrices = torch.einsum('bfe,eij->bfij', probabilities[:, 1:-1], generators)
        vectors = torch.cat((spectrum[:, 1:-1].real, spectrum[:, 1:-1].imag), dim=-1)
        interior = self._solve(interior_matrices, vectors, self.cayley, strength)
        interior = torch.complex(interior[..., :c], interior[..., c:])
        # Endpoints have no imaginary degree of freedom: solve Re(G) directly.
        endpoint_matrices = torch.einsum('bfe,eij->bfij', probabilities[:, [0, -1]],
                                         generators[:, :c, :c])
        endpoints = self._solve(endpoint_matrices, spectrum[:, [0, -1]].real,
                                self.endpoint_cayley, strength)
        endpoints = torch.complex(endpoints, torch.zeros_like(endpoints))
        result = torch.cat((endpoints[:, :1], interior, endpoints[:, 1:]), dim=1)
        return result

    def forward(self, x, step=None):
        steps = self.step if step is None else step
        if x.ndim != 3 or x.shape[-1] != self.points * self.channels or steps < 1:
            raise ValueError('Expected [B,T,N*C] coordinates and steps>=1')
        generators = self.opt.get_expert_generators()
        coordinates = x[:, 0]
        spectrum = coordinates_to_fourier_spectrum(coordinates, self.points, self.channels, self.layout)
        states, recorded, active = [coordinates], [], []
        for _ in range(steps - 1):
            spectrum, weights, strength = self.advance(spectrum, coordinates, generators)
            coordinates = fourier_spectrum_to_coordinates(spectrum, self.layout)
            states.append(coordinates)
            if self.gate_prob_recording:
                recorded.append(weights.detach())
            if strength is not None:
                active.append((strength > 0).to(x.dtype).mean().detach())
        self.dissipative_gate_fraction = torch.stack(active).mean() if active else None
        if self.gate_prob_recording and recorded:
            self.gate_probs_all_steps.append(torch.stack(recorded, dim=1))
        return torch.stack(states, dim=1)

    def get_transition(self):
        """Expert interior transitions only, for the existing expert logger."""
        return self.cayley.cayley_matrix(self.delta_t * self.opt.get_expert_generators())


class SpatialChannelCocycle(FrequencyCocycle):
    """Shared pointwise complex dynamics on real codec channels, without FFT.

    At each point, the first C/2 channels are real parts and the remaining
    C/2 are imaginary parts. All points use the same experts and local gate.
    """

    def __init__(self, args):
        import copy
        if args.codec_channels % 2:
            raise ValueError('spatial_channel requires an even number of real codec channels')
        local_args = copy.copy(args)
        local_args.codec_channels = args.codec_channels // 2
        local_args.dynamic_dim = args.enc_in * local_args.codec_channels
        super().__init__(local_args)
        self.real_channels = args.codec_channels

    def _evolve(self, field, probabilities, strength, generators):
        matrices = torch.einsum('bxe,eij->bxij', probabilities, generators)
        vectors = torch.cat((field.real, field.imag), dim=-1)
        updated = self._solve(matrices, vectors, self.cayley, strength)
        return torch.complex(updated[..., :self.channels], updated[..., self.channels:])

    def forward(self, x, step=None):
        steps = self.step if step is None else step
        if x.ndim != 3 or x.shape[-1] != self.points * self.real_channels or steps < 1:
            raise ValueError('Expected [B,T,N*C] spatial coordinates and steps>=1')
        generators = self.opt.get_expert_generators()
        coordinates = x[:, 0]
        states, recorded, active = [coordinates], [], []
        for _ in range(steps - 1):
            field = coordinates.reshape(-1, self.points, self.real_channels)
            field = torch.complex(field[..., :self.channels], field[..., self.channels:])
            field, weights, strength = self.advance(field, coordinates, generators)
            coordinates = torch.cat((field.real, field.imag), dim=-1).flatten(1)
            states.append(coordinates)
            if self.gate_prob_recording:
                recorded.append(weights.detach())
            if strength is not None:
                active.append((strength > 0).to(x.dtype).mean().detach())
        self.dissipative_gate_fraction = torch.stack(active).mean() if active else None
        if self.gate_prob_recording and recorded:
            self.gate_probs_all_steps.append(torch.stack(recorded, dim=1))
        return torch.stack(states, dim=1)
