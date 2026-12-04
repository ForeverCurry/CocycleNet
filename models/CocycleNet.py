"""Parameter-controlled CocycleNet model."""

from argparse import Namespace
import math

import torch
from torch import nn

from models.cocycle_operator import Cocycle_block
from models.modules.operators import radial_dissipation_strength


class CocycleNet(nn.Module):
    """State-dependent generator model with a configurable real-coordinate API."""

    def __init__(self, state_dim=2, *, r0=1.0, r1=5.0, beta=1.0,
                 delta_t=0.1, input_mean=0.0, input_std=1.0,
                 num_experts=12, complex=True, gate_hidden_dim=128,
                 gate_layers=4, gate_activation="Silu", gate_norm="none",
                 gate_norm_eps=1e-5, gate_norm_affine=False, gate_init=None,
                 gate_stable=True, mixing="convex", evolution="cayley",
                 dynamics="generator_mix", cayley_coefficient=0.5,
                 radius_norm="euclidean", compile_operator=False):
        super().__init__()
        if state_dim < 1:
            raise ValueError("state_dim must be positive")
        if complex and state_dim % 2:
            raise ValueError("complex=True requires an even number of stored real coordinates")
        if not 0 < r0 < r1:
            raise ValueError("Require 0 < r0 < r1")
        if beta < 0 or delta_t <= 0 or input_std <= 0:
            raise ValueError("beta must be nonnegative; delta_t and input_std must be positive")
        if num_experts < 1 or gate_hidden_dim < 1 or gate_layers < 1:
            raise ValueError("num_experts, gate_hidden_dim and gate_layers must be positive")
        if radius_norm not in ("euclidean", "rms"):
            raise ValueError("radius_norm must be 'euclidean' or 'rms'")
        if mixing not in ("convex", "signed"):
            raise ValueError("mixing must be 'convex' or 'signed'")
        if evolution not in ("cayley", "euler"):
            raise ValueError("evolution must be 'cayley' or 'euler'")
        if dynamics not in ("generator_mix", "direct_k"):
            raise ValueError("dynamics must be 'generator_mix' or 'direct_k'")

        self.dimension = int(state_dim)
        self.real_coordinates = self.dimension
        self.complex = bool(complex)
        self.complex_dimensions = self.dimension // 2 if self.complex else 0
        self.r0 = float(r0)
        self.r1 = float(r1)
        self.radius_norm = radius_norm
        self.beta = float(beta)
        self.delta_t = float(delta_t)
        self.cayley_coefficient = float(cayley_coefficient)
        self.num_experts = int(num_experts)
        self.gate_hidden_dim = int(gate_hidden_dim)
        self.gate_layers = int(gate_layers)

        mean = torch.as_tensor(input_mean, dtype=torch.float32)
        std = torch.as_tensor(input_std, dtype=torch.float32)
        if mean.numel() not in (1, self.dimension) or std.numel() not in (1, self.dimension):
            raise ValueError("input_mean and input_std must be scalars or state_dim-sized vectors")
        self.register_buffer("input_mean", mean)
        self.register_buffer("input_std", std)

        internal_scale = math.sqrt(self.dimension) if radius_norm == "euclidean" else 1.0
        args = Namespace(
            dynamic_dim=self.dimension,
            hidden_dim=self.gate_hidden_dim,
            gate_layers=self.gate_layers,
            num_skew=self.num_experts,
            num_self=0,
            num_sym=0,
            cartesian_dec=False,
            complex=self.complex,
            gate_act=gate_activation,
            gate_norm=gate_norm,
            gate_norm_eps=float(gate_norm_eps),
            gate_norm_affine=bool(gate_norm_affine),
            gate_init=gate_init,
            gate_stable=bool(gate_stable),
            mixing=mixing,
            ablation_noise_seed=None,
            dynamics=dynamics,
            evolution=evolution,
            dissipative_beta=self.beta,
            dissipative_r0=self.r0 / internal_scale,
            dissipative_r1=self.r1 / internal_scale,
            delta_t=self.delta_t,
            cayley_coefficient=self.cayley_coefficient,
            compile_operator=bool(compile_operator),
            seq_len=2,
        )
        self.operator = Cocycle_block(args)
        self.operator.opt = getattr(self.operator.opt, "_orig_mod", self.operator.opt)
        softmax = getattr(self.operator.opt, "softmax", None)
        if softmax is not None:
            softmax.init_std = 0.0
            softmax.final_std = 0.0
        self.last_gate_strengths = None

    @property
    def radius_rms(self):
        scale = math.sqrt(self.dimension) if self.radius_norm == "euclidean" else 1.0
        return self.r0 / scale, self.r1 / scale

    def normalize(self, x):
        return (x - self.input_mean) / self.input_std

    def load_state_dict(self, state_dict, strict=True):
        if "input_mean" not in state_dict:
            state_dict = state_dict.copy()
            state_dict["input_mean"] = self.input_mean.detach().clone()
        return super().load_state_dict(state_dict, strict=strict)

    def denormalize(self, x):
        return x * self.input_std + self.input_mean

    def gate_strength(self, normalized_state):
        return radial_dissipation_strength(normalized_state, *self.radius_rms)

    def step_normalized(self, normalized_state):
        if normalized_state.ndim != 2 or normalized_state.shape[-1] != self.dimension:
            raise ValueError(f"Expected normalized state with shape [B, {self.dimension}]")
        states = self.operator(normalized_state[:, None], step=2)
        self.last_gate_strengths = self.gate_strength(normalized_state).detach()[:, None]
        return states[:, 1]

    def step(self, state):
        """Advance states shaped ``[B, state_dim]`` by one model step."""
        return self.denormalize(self.step_normalized(self.normalize(state)))

    def rollout(self, x0, points):
        """Return ``[B, points, state_dim]`` and preserve the initial state."""
        if points < 1:
            raise ValueError("points must be positive")
        if x0.ndim == 3:
            x0 = x0[:, 0]
        if x0.ndim != 2 or x0.shape[-1] != self.dimension:
            raise ValueError(f"Expected initial state with shape [B, {self.dimension}]")

        normalized = self.normalize(x0)
        states = self.operator(normalized[:, None], step=points)
        if points > 1:
            self.last_gate_strengths = self.gate_strength(states[:, :-1]).detach()
            future = self.denormalize(states[:, 1:])
        else:
            self.last_gate_strengths = normalized.new_empty((len(x0), 0))
            future = x0.new_empty((len(x0), 0, self.dimension))
        return torch.cat((x0[:, None], future), dim=1)
