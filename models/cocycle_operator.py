import torch
import torch.nn as nn
# import torch.nn.functional as F
from models.modules.operators import MLP, Ada_opt, radial_dissipation_strength

class CayleyEvolution(nn.Module):
    def __init__(self, dim, coefficient=0.5):
        super().__init__()
        self.dim = dim
        self.coefficient = float(coefficient)
        # Cache the identity matrix to avoid allocating it on every forward pass.
        self.register_buffer('I', torch.eye(dim))

    def forward(self, G, z):
        """
        G: [Batch, D, D], a generator already scaled by delta_t.
        z: [Batch, D], the current state.
        Returns the next state.
        """
        # G has already been scaled by the model step.
        # Solve the linear system instead of forming an explicit inverse.
        # (I - alpha G) @ z_next = (I + alpha G) @ z_now
        
        batch_size = G.shape[0]
        # Expand the cached identity to match the batch.
        I_batch = self.I.unsqueeze(0).expand(batch_size, -1, -1)
        
        # Construct the left and right Cayley factors.
        A_left = I_batch - self.coefficient * G
        A_right = I_batch + self.coefficient * G
        
        # Compute the right-hand side with shape [B, D, 1].
        b = torch.bmm(A_right, z.unsqueeze(-1))
        
        return torch.linalg.solve(A_left, b).squeeze(-1)
    def cayley_matrix(self, G):
        """
        Compute the Cayley transform of G.

        Args:
            G: A generator with shape [D, D] or [B, D, D].

        Returns a Cayley matrix with the same shape as G.
        """
        # Normalize the input to a batched matrix.
        if G.dim() == 2:
            # Add a batch dimension for one matrix.
            G = G.unsqueeze(0)
            batch_size = 1
            single = True
        elif G.dim() == 3:
            batch_size = G.shape[0]
            single = False
        else:
            raise ValueError("G must be a 2D or 3D tensor")

        # Expand the identity to match the batch.
        I_batch = self.I.unsqueeze(0).expand(batch_size, -1, -1)

        # Construct the left and right factors.
        A_left = I_batch - self.coefficient * G
        A_right = I_batch + self.coefficient * G

        # Solve A_left @ C = A_right for the Cayley matrix.
        C = torch.linalg.solve(A_left, A_right)

        # Remove the batch dimension for a single input matrix.
        if single:
            C = C.squeeze(0)
        return C
    
class ComplexBlockMLP(MLP):
    """Output a flattened real representation of an unconstrained complex matrix."""
    def __init__(self, dim, width):
        super().__init__(dim, dim * dim // 2, width, 2, 'Silu', stable=True)
        self.matrix_dim = dim

    def forward(self, z):
        n = self.matrix_dim // 2
        parts = super().forward(z).reshape(-1, 2, n, n)
        real, imag = parts[:, 0], parts[:, 1]
        return torch.cat((torch.cat((real, -imag), dim=-1),
                          torch.cat((imag, real), dim=-1)), dim=-2).flatten(1)


class DirectK(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.dynamic_dim
        # Baseline gate has two Linear layers; experts are general real matrices.
        target = (d + 1) * args.hidden_dim + (args.hidden_dim + 1) * args.num_skew + args.num_skew * d * d
        complex_blocks = getattr(args, 'direct_k_complex', False)
        output_dim = d * d
        if complex_blocks:
            if not args.complex or args.cartesian_dec or d % 2:
                raise ValueError('complex Direct-K requires even dimension and general complex experts')
            if args.gate_layers != 2:
                raise ValueError('complex Direct-K capacity matching currently requires gate_layers=2')
            experts = args.num_skew + args.num_self + args.num_sym
            output_dim = d * d // 2
            target = ((d + 1) * args.hidden_dim + (args.hidden_dim + 1) * experts
                      + experts * output_dim)
        width = min(range(1, target + 1), key=lambda h: (abs((d + 1) * h + (h + 1) * output_dim - target), h))
        self.width = width
        self.gate = (ComplexBlockMLP(d, width) if complex_blocks else
                     MLP(d, d*d, width, 2, 'Silu', stable=True))
        self.experts = nn.ModuleList()
        self.num_experts = 0
    def get_expert_generators(self):
        return None

class Cocycle_block(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.evolution = getattr(args, 'evolution', 'cayley')
        self.dynamics = getattr(args, 'dynamics', 'generator_mix')
        self.cayley_coefficient = float(getattr(args, 'cayley_coefficient', 0.5))
        self.dissipative_beta = float(getattr(args, 'dissipative_beta', 0.0))
        self.dissipative_r0 = getattr(args, 'dissipative_r0', None)
        self.dissipative_r1 = getattr(args, 'dissipative_r1', None)
        if self.dissipative_beta < 0:
            raise ValueError('dissipative_beta must be nonnegative')
        if self.dissipative_beta > 0:
            if self.dissipative_r0 is None or self.dissipative_r1 is None:
                raise ValueError('dissipative_r0 and dissipative_r1 are required')
            if not 0 < self.dissipative_r0 < self.dissipative_r1:
                raise ValueError('require 0 < dissipative_r0 < dissipative_r1')
            if self.cayley_coefficient * args.delta_t * self.dissipative_beta >= 1:
                raise ValueError('require cayley_coefficient * delta_t * dissipative_beta < 1')
        if self.dynamics == "direct_k":
            opt = DirectK(args)
        else:
            opt = Ada_opt(
                args.dynamic_dim, args.hidden_dim, args.gate_layers,
                args.num_skew, args.num_self, args.num_sym, args.cartesian_dec, args.complex,
                gate_activation=getattr(args, 'gate_act', 'Silu'),
                gate_norm=getattr(args, 'gate_norm', 'none'),
                gate_norm_eps=getattr(args, 'gate_norm_eps', 1e-5),
                gate_norm_affine=getattr(args, 'gate_norm_affine', False),
                gate_init=getattr(args, 'gate_init', None),
                mixing=getattr(args, 'mixing', 'convex'),
                noise_seed=getattr(args, 'ablation_noise_seed', None),
                gate_stable=getattr(args, 'gate_stable', True))
        if getattr(args, 'compile_operator', True):
            opt = torch.compile(opt, mode="reduce-overhead")
        self.opt = opt
        self.cov_loss = None
        self.step = args.seq_len
        self.delta_t = args.delta_t
        self.cayley = CayleyEvolution(args.dynamic_dim, self.cayley_coefficient)
        # self.t = torch.linspace(0.,1., steps = self.step)
        self.gate_prob_recording = False
        self.gate_probs_all_steps = []
        self.dissipative_gate_fraction = None

    def _dissipation_strength(self, z):
        """Smooth radial gate with r0/r1 measured in RMS over real latent coordinates."""
        return radial_dissipation_strength(z, self.dissipative_r0, self.dissipative_r1)

    def _apply_dissipation(self, G, z):
        strength = self._dissipation_strength(z)
        weight = strength[:, None, None]
        identity = self.cayley.I.to(dtype=G.dtype)
        return ((1 - weight) * G - self.delta_t * self.dissipative_beta * weight * identity,
                strength)

    def forward(self, x, step=None):
        B, _, D = x.shape     
        if step is not None:
            self.step = step

        generators = self.opt.get_expert_generators()
        z_all = torch.empty((B, self.step, D), device=x.device, dtype=x.dtype)
        z_all[:, 0] = x[:, 0]
        if self.gate_prob_recording:
            weights = torch.empty(
                (B, self.step - 1, self.opt.num_experts),
                device=x.device,
                dtype=x.dtype
            )
        current_z = x[:, 0]
        self.dissipative_gate_fraction = None
        active_fractions = []
        for t in range(self.step-1):
            if self.dynamics == "direct_k":
                G = self.delta_t * self.opt.gate(current_z).reshape(B, D, D)
                weight = current_z.new_empty((B, 0))
            else:
                G, weight = self.opt.get_matrix(current_z, self.delta_t, generators)
            if self.dissipative_beta > 0:
                if self.dynamics == "direct_k":
                    strength = self._dissipation_strength(current_z)
                    q = ((1-self.cayley_coefficient*self.delta_t*self.dissipative_beta)
                         /(1+self.cayley_coefficient*self.delta_t*self.dissipative_beta))
                    G = (1-strength[:,None,None])*G + strength[:,None,None]*(q-1)*self.cayley.I
                else:
                    G, strength = self._apply_dissipation(G, current_z)
                active_fractions.append((strength > 0).float().mean().detach())

            # expGt = torch.linalg.matrix_exp(G)
            # Advance the current state with the selected update rule.
            # current_z = current_z + torch.bmm(expGt, current_z.unsqueeze(-1)).squeeze(-1)
            if self.evolution == "euler" or self.dynamics == "direct_k":
                current_z = current_z + torch.bmm(G, current_z.unsqueeze(-1)).squeeze(-1)
            else:
                current_z = self.cayley(G, current_z)
            # current_z = torch.bmm(expGt, current_z.unsqueeze(-1)).squeeze(-1)
            # z_all.append(current_z)
            z_all[:, t+1] = current_z
            if self.gate_prob_recording:
                weights[:, t] = weight
        if self.gate_prob_recording:
            self.gate_probs_all_steps.append(weights.detach())
        if active_fractions:
            self.dissipative_gate_fraction = torch.stack(active_fractions).mean()
        return z_all
        # return  torch.stack(z_all, dim=1)
    def get_transition(self):
        if self.dynamics == "direct_k":
            z = self.cayley.I.new_zeros((1, self.cayley.dim))
            return self.cayley.I + self.delta_t*self.opt.gate(z).reshape(1,self.cayley.dim,self.cayley.dim)
        generators = self.opt.get_expert_generators()
        if self.evolution == "euler":
            return self.cayley.I + self.delta_t*generators
        return self.cayley.cayley_matrix(self.delta_t * generators)
        # return torch.linalg.matrix_exp(self.delta_t * self.opt.get_expert_generators())

