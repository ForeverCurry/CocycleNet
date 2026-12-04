import torch
import torch.nn as nn
import torch.nn.functional as F
# from torchdiffeq import odeint_adjoint, odeint
# from entmax import entmax15
from math import sqrt
from models.modules.loss import SVDVolumeLoss


def radial_dissipation_strength(z, r0, r1):
    """Smooth radial switch; radii are RMS over independent real coordinates."""
    scaled = ((z.square().mean(dim=-1) - r0 ** 2) / (r1 ** 2 - r0 ** 2)).clamp(0, 1)
    return scaled ** 3 * (scaled * (6 * scaled - 15) + 10)

class MLP(nn.Module):
    '''
    Multilayer perceptron to encode/decode high dimension representation of sequential data
    '''
    def __init__(self, 
                 f_in, 
                 f_out, 
                 hidden_dim=128, 
                 hidden_layers=2, 
                 activation='Silu',
                 stable=False,
                 normalization='none', norm_eps=1e-5, norm_affine=False,
                 initialization=None): 
        super(MLP, self).__init__()
        self.f_in = f_in
        self.f_out = f_out
        self.hidden_dim = hidden_dim
        self.hidden_layers = hidden_layers
        self.activation_type = activation
        self.initialization_type = initialization or activation
        if normalization not in ('none', 'layernorm'):
            raise ValueError(normalization)
        if activation == 'Silu':
            self.activation = nn.SiLU()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        else:
            raise NotImplementedError
        self.stable = stable
        if hidden_layers>1:
            layers = [nn.Linear(self.f_in, self.hidden_dim)]
            if normalization == 'layernorm':
                layers.append(nn.LayerNorm(hidden_dim, eps=norm_eps, elementwise_affine=norm_affine))
            layers.append(self.activation)
            for _ in range(self.hidden_layers-2):
                layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
                if normalization == 'layernorm':
                    layers.append(nn.LayerNorm(hidden_dim, eps=norm_eps, elementwise_affine=norm_affine))
                layers.append(self.activation)
            
            layers += [nn.Linear(hidden_dim, f_out)]
        else:
            layers = [nn.Linear(self.f_in, self.f_out)]

        self.layers = nn.Sequential(*layers)
        self._init_weights()
      
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self.initialization_type == 'Silu':
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif self.initialization_type == 'relu':
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif self.initialization_type == 'tanh':
                    nn.init.xavier_normal_(m.weight)

                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # A smaller final-layer initialization can stabilize early predictions.
        if isinstance(self.layers[-1], nn.Linear) and self.stable:
            nn.init.normal_(self.layers[-1].weight, mean=0, std=0.01)
    def forward(self, x):
        # x:     B x S x f_in
        # y:     B x S x f_out
        y = self.layers(x)
        return y
    
class Symplectic_opt(nn.Module):
    """Full symplectic expert parameterized with a Lie algebra and Cayley transform."""
    def __init__(self, dim):
        super().__init__()
        # Learnable parameters for Lie algebra
        self._cached_S = None
        self._cache_valid = False

        if dim % 2==0:
            n = dim // 2
            # self.d = 2 * n
        else:
            raise ValueError
        
        # Parameterize the full Lie algebra with A, B, and C.
        self.A = nn.Parameter(torch.randn(n, n)/sqrt(n))
        
        # Parameterize symmetric B and C with their lower triangles.
        self.B = nn.Parameter(torch.randn(n, n)/sqrt(n))
        self.C = nn.Parameter(torch.randn(n, n)/sqrt(n))
        
    def get_matrix(self,force_recompute=False):
        """Build the full Lie algebra matrix K = [[A, B], [C, -A^T]]."""
        if not self._cache_valid or force_recompute:
            # Enforce symmetry in B and C.
            B = (self.B + self.B.t()) * 0.5
            C = (self.C + self.C.t()) * 0.5
            # Assemble the block matrix.
            top = torch.cat([self.A, B], dim=1)
            bottom = torch.cat([C, -self.A.t()], dim=1)
            self._cached_S = torch.cat([top, bottom], dim=0)
            self._cache_valid = True
        return self._cached_S

    def invalidate_cache(self):
        self._cache_valid = False

    def eval(self):
        super().eval()
        self.invalidate_cache()

class SkewAdjoint_opt(nn.Module):
    """Unitary expert parameterized by a skew-Hermitian generator."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        if dim % 2==0:
            n = dim // 2
        else:
            raise ValueError
        self._cached_U = None
        self._cache_valid = False

        # Store the learnable complex matrix as separate real and imaginary parts.
        self.real = nn.Parameter(torch.randn(n, n)/sqrt(n))
        self.imag = nn.Parameter(torch.randn(n, n)/sqrt(n))

    def get_matrix(self, force_recompute=False):
        """Build the skew-Hermitian Lie algebra generator H."""
        if not self._cache_valid or force_recompute:
            # Build the skew-symmetric real component.
            A = 0.5 * (self.real - self.real.t())
            # Build the symmetric imaginary component.
            B = 0.5 * (self.imag + self.imag.t())
            top = torch.cat([A, -B], dim=1)
            bottom = torch.cat([B, A], dim=1)
            self._cached_U = torch.cat([top, bottom], dim=0)
            self._cache_valid = True
        return self._cached_U
    
    def invalidate_cache(self):
        self._cache_valid = False

    def eval(self):
        super().eval()
        self.invalidate_cache()
    
class SelfAdjoint_opt(nn.Module):
    """Unitary expert parameterized by a Hermitian generator."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        if dim % 2==0:
            n = dim // 2
            # self.d = 2 * n
        else:
            raise ValueError
        self._cached_U = None
        self._cache_valid = False

        # Store the learnable complex matrix as separate real and imaginary parts.
        self.real = nn.Parameter(torch.randn(n, n)/sqrt(n))
        self.imag = nn.Parameter(torch.randn(n, n)/sqrt(n))

    def get_matrix(self, force_recompute=False):
        """Build the Hermitian Lie algebra generator H."""
        if not self._cache_valid or force_recompute:
            # Build the skew-symmetric real component.
            A = 0.5 * (self.real + self.real.t())
            # Build the symmetric imaginary component.
            B = 0.5 * (self.imag - self.imag.t())
            top = torch.cat([A, -B], dim=1)
            bottom = torch.cat([B, A], dim=1)
            self._cached_U = torch.cat([top, bottom], dim=0)
            self._cache_valid = True
        return self._cached_U
    
    def invalidate_cache(self):
        self._cache_valid = False

    def eval(self):
        super().eval()
        self.invalidate_cache()

class complex_opt(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

        if dim % 2==0:
            n = dim // 2
        else:
            raise ValueError
        
        self._cached_U = None
        self._cache_valid = False

        # Store the learnable complex matrix as separate real and imaginary parts.
        self.real = nn.Parameter(torch.randn(n, n)/sqrt(n))
        self.imag = nn.Parameter(torch.randn(n, n)/sqrt(n))

    def get_matrix(self, force_recompute=False):
        if not self._cache_valid or force_recompute:
            top = torch.cat([self.real, -self.imag], dim=1)
            bottom = torch.cat([self.imag, self.real], dim=1)
            self._cached_U = torch.cat([top, bottom], dim=0)
            self._cache_valid = True
        return self._cached_U
    
    def invalidate_cache(self):
        self._cache_valid = False

    def eval(self):
        super().eval()
        self.invalidate_cache()
    
class real_opt(nn.Module):
    def __init__(self, dim):
        super().__init__()
        # self._cached_U = None
        # self._cache_valid = False

        # Store the learnable complex matrix as separate real and imaginary parts.
        self.real = nn.Parameter(torch.randn(dim, dim)/sqrt(dim))

    def get_matrix(self, force_recompute=False):
        # if not self._cache_valid or force_recompute:
        #     self._cached_U = self.real
        #     self._cache_valid = True
        # return self._cached_U
        return self.real
    def invalidate_cache(self):
        self._cache_valid = False

    def eval(self):
        super().eval()
        self.invalidate_cache()

class Ada_opt(nn.Module):
    def __init__(self, embed_dim:int, hidden_dim:int, gate_layers:int, 
                  num_skew:int, num_self:int, num_sym:int, cartesian_dec:bool=False, complex:bool=False,
                  gate_activation='Silu', gate_norm='none', gate_norm_eps=1e-5,
                  gate_norm_affine=False, gate_init=None, mixing="convex", noise_seed=None,
                  gate_stable=True):
        super().__init__()
        self.mixing = mixing
        self.noise_seed = noise_seed
        self.num_skew = num_skew
        self.num_self = num_self
        self.num_sym = num_sym
        self.embed_dim = embed_dim
        self.cd = cartesian_dec
        self.num_experts = self.num_skew + self.num_self + self.num_sym
        # Assemble the expert pool.

        if not complex:
            self.experts = nn.ModuleList([Symplectic_opt(embed_dim) for _ in range(self.num_sym)]+
                [real_opt(embed_dim) for _ in range(self.num_skew + self.num_self)] 
            )
            
        elif self.cd:
            self.experts = nn.ModuleList([SkewAdjoint_opt(embed_dim) for _ in range(self.num_skew)] +
            [SelfAdjoint_opt(embed_dim) for _ in range(self.num_self)]) 
        else:   
            self.experts = nn.ModuleList([complex_opt(embed_dim) for _ in range(self.num_experts)] )


        self.gate = MLP(embed_dim, self.num_experts, hidden_dim, gate_layers,
                        activation=gate_activation, stable=gate_stable, normalization=gate_norm,
                        norm_eps=gate_norm_eps, norm_affine=gate_norm_affine, initialization=gate_init)

        self.softmax = NoisySoftmax()

    def get_expert_generators(self):
        return torch.stack([exp.get_matrix(force_recompute=True) for exp in self.experts], dim=0).contiguous()


    def get_matrix(self, z, delta_t, generators, x=None):
        x_ = z if x is None else torch.cat([x, z], dim=-1)

        gate_logits = self.gate(x_)
        split_idx = self.num_skew if self.cd else self.num_sym
        if self.mixing == "signed":
            expert_probs = gate_logits
            if self.training:
                if self.noise_seed is None:
                    noise = torch.randn_like(gate_logits)
                else:
                    rng = torch.Generator(device=z.device).manual_seed(self.noise_seed + int(self.softmax.step))
                    noise = torch.randn(gate_logits.shape, generator=rng, device=z.device, dtype=z.dtype)
                expert_probs = expert_probs + noise * self.softmax.get_current_std()
                self.softmax.step_forward()
        elif self.training:
            if self.noise_seed is None:
                expert_probs = self.softmax(gate_logits, split_idx)
            else:
                rng = torch.Generator(device=z.device).manual_seed(self.noise_seed + int(self.softmax.step))
                noisy = gate_logits + torch.randn(gate_logits.shape, generator=rng, device=z.device, dtype=z.dtype) * self.softmax.get_current_std()
                expert_probs = F.softmax(noisy, dim=-1)
            self.softmax.step_forward()
        else:
            left = F.softmax(gate_logits[:, :split_idx], dim=-1)
            right = F.softmax(gate_logits[:, split_idx:], dim=-1)
            expert_probs = torch.cat([left, right], dim=-1)

        K_soft = torch.einsum('be,edj->bdj', expert_probs, generators)

        return delta_t * K_soft, expert_probs  # [B, D, D]

    
class NoisySoftmax(nn.Module):
    def __init__(self, init_std=1.0, final_std=0.0, total_steps=15000):
        super().__init__()
        self.init_std = init_std
        self.final_std = final_std
        self.total_steps = total_steps
        self.register_buffer('step', torch.tensor(0))

    def forward(self, logits, num_skew):
        # Compute the noise standard deviation for this step.
        current_std = self.get_current_std()
        noise = torch.randn_like(logits) * current_std
        noisy_logits = logits + noise
        return torch.cat((F.softmax(noisy_logits[:,:num_skew], dim=-1), 
                         F.softmax(noisy_logits[:,num_skew:], dim=-1)),dim=-1)

    def get_current_std(self):
        ratio = (self.step.float() / self.total_steps).clamp(0, 1)
        return self.init_std * (1 - ratio) + self.final_std * ratio

    def step_forward(self):
        self.step += 1
