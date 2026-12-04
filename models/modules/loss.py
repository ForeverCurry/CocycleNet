import torch
import torch.nn as nn

def compute_vpt(pred, true, threshold, dt=1.0, mode='mean'):
    # RMSE per dimension
    error = torch.sqrt(torch.mean((pred - true)**2, dim=-1)) 
    exceed = error >= threshold  # (Batch, Step) -> Boolean

    # Find the first index that crosses the threshold.
    vpt_indices = torch.argmax(exceed.to(torch.int), dim=1) 

    # Check whether any point crossed the threshold because argmax returns zero otherwise.
    any_exceed = torch.any(exceed, dim=1)
    
    # Use the trajectory length when no point crosses the threshold.
    vpt_indices = torch.where(any_exceed, vpt_indices, torch.tensor(error.shape[1], device=error.device))
    vpt_time = vpt_indices.float() * dt 

    if mode == 'mean':
        return vpt_time.mean()
    else:
        return vpt_time


class NRMSELoss(nn.Module):
    def __init__(self, normalize_by='mean', eps=1e-5):
        """
        normalize_by: Use the mean or standard deviation as the NRMSE denominator.
        eps: Small value used to avoid division by zero.
        """
        super(NRMSELoss, self).__init__()
        self.normalize_by = normalize_by
        self.eps = eps

    def forward(self, pred, target):
        nmse = torch.mean(torch.norm(pred - target,dim=-1)/ torch.norm(target,dim=-1).clamp(min=self.eps))
        nrmse = torch.sqrt(nmse)
        return nrmse
    
class RMSELoss(nn.Module):
    def __init__(self):
        super(RMSELoss, self).__init__()

    def forward(self, pred, target):
        mse = torch.mean((pred - target)**2,dim=(0,2))
        rmse = torch.sqrt(mse)
        return rmse

    
class MSRELoss(nn.Module):
    def __init__(self, eps=1e-5):

        super(MSRELoss, self).__init__()
        self.eps = eps

    def forward(self, pred, target):
        """Return mean squared relative error for each time step."""
        # Compute the error norm with shape [B, T].
        error_norm = torch.norm(pred - target, p=2, dim=-1)
        
        # Compute the target norm with shape [B, T].
        target_norm = torch.norm(target, p=2, dim=-1)
        
        # Compute squared relative error while avoiding division by zero.
        relative_sq_error = (error_norm / target_norm.clamp(min=self.eps)) ** 2
        
        # Average over the batch dimension and retain time.
        msre = torch.mean(relative_sq_error, dim=0)
        return msre
    
class BatchPairwiseDistanceLoss(nn.Module):
    """Compute pairwise expert distances in a vectorized operation."""
    def __init__(self, normalize=False):
        super().__init__()
        self.normalize = normalize
        
    def forward(self, experts):
        # Flatten each expert's weights.
        weights =  experts.flatten(start_dim=1)
        # weights = torch.cat([e.weight.view(e.weight.size(0), -1) for e in experts])
        
        if self.normalize:
            weights = weights / (torch.norm(weights, dim=1, keepdim=True) + 1e-8)
        
        # Compute all pairwise distances.
        diff = weights.unsqueeze(0) - weights.unsqueeze(1)
        dist_matrix = torch.norm(diff, p=2, dim=-1)
        
        # Keep each unordered pair once and omit the diagonal.
        triu_indices = torch.triu_indices(dist_matrix.size(0), dist_matrix.size(1), offset=1)
        distances = dist_matrix[triu_indices[0], triu_indices[1]]
        
        avg_distance = distances.mean() if len(distances) > 0 else torch.tensor(0.0)
        return torch.exp(-avg_distance)
    
class SVDVolumeLoss(nn.Module):
    """Estimate expert volume with singular values."""
    def __init__(self, eps=1e-8, normalize=False):
        super().__init__()
        self.eps = eps
        self.normalize = normalize
        
    def forward(self, experts):
        k, n, _ = experts.shape
        weights = experts.flatten(start_dim=1)
        
        if self.normalize:
            weights = weights / (torch.norm(weights, dim=1, keepdim=True).mean()).clamp(self.eps)
        
        # Center the expert weights at the first expert.
        diff = weights[1:] - weights[0:1]
        
        # Compute singular values.
        S = torch.linalg.svdvals(diff.T)

        d = min(k - 1, weights.shape[1])
        sigmas = S[:d]
        # The volume is proportional to the product of singular values.
        # volume = torch.mean(1.0/(1.0+torch.log1p(sigmas)))
        volume = -torch.mean(torch.log1p(sigmas))
        return volume  
    
class HsLoss1D(object):
    def __init__(self, rel=False, p=2, k=1, a=None, group=False, size_average=True, reduction=True):
        super(HsLoss1D, self).__init__()
        self.r = rel
        self.p = p
        self.k = k
        self.group = group
        self.reduction = reduction
        self.size_average = size_average

        if a is None:
            a = [1.] * k
        self.a = a
    
    def _rel(self, x, y):
        # Normalize each batch item independently.
        num_examples = x.size()[0]
        # diff = x.reshape(num_examples, -1) - y.reshape(num_examples, -1)
        # diff_norms = torch.sqrt(torch.mean(diff**2))
        diff_norms = torch.norm(x.reshape(num_examples, -1) - y.reshape(num_examples, -1), self.p, 1)
        y_norms = torch.norm(y.reshape(num_examples, -1), self.p, 1)
        if self.reduction:
            if self.size_average:
                if self.r:
                    # return torch.mean(diff_norms) / torch.mean(y_norms).clamp(1e-5)
                    return torch.mean(diff_norms / y_norms)
                else:
                    return torch.mean(diff_norms)
            else:
                if self.r:
                    # return torch.mean(diff_norms) / torch.mean(y_norms).clamp(1e-5)
                    return torch.mean(diff_norms / y_norms)
                else:
                    return torch.mean(diff_norms)
        return diff_norms 
    
    def __call__(self, x, y, a=None):
        # x and y have shape [batch, time, channels] or [batch, time].
        # The time axis is dimension 1.
        nt = x.size()[1]
        k = self.k
        a = self.a

        # Treat each channel as a separate one-dimensional signal.
        x = x.view(x.shape[0], nt, -1)
        y = y.view(y.shape[0], nt, -1)

        # Create the temporal wavenumber vector.
        k_t = torch.cat((torch.arange(start=0, end=nt//2, step=1, device=x.device), torch.arange(start=-nt//2, end=0, step=1, device=x.device)), 0).reshape(1, nt, 1)
        k_t = torch.abs(k_t).float()

        # Transform along the temporal axis.
        x = torch.fft.fftn(x, dim=[1], norm='ortho')
        y = torch.fft.fftn(y, dim=[1], norm='ortho')

        if not self.group:
            weight = torch.ones_like(k_t)
            if k >= 1:
                weight += a[0]**2 * (k_t**2)
            if k >= 2:
                weight += a[1]**2 * (k_t**4)
            weight = torch.sqrt(weight)
            loss = self._rel(x * weight, y * weight)
        else:
            loss = self._rel(x, y)
            if k >= 1:
                weight = a[0] * k_t  # In one dimension, |xi| equals k_t.
                loss += self._rel(x * weight, y * weight)
            if k >= 2:
                weight = a[1] * (k_t**2)
                loss += self._rel(x * weight, y * weight)
            loss = loss / (k+1)

        return loss
    
class HsLoss(object):
    """
    Sobolev-space loss (H^s norm loss) for spatiotemporal PDE data.
    Supports input of shape [B, T, C],
    where T = time dimension, C = spatial discretization dimension.

    Args:
        p: Lp-norm type (default=2)
        k: Sobolev order (1 -> first derivative penalty, etc.)
        a: list of weights for each derivative order
        group: whether to balance terms across derivative orders
        size_average: whether to average across batch
        reduction: whether to return scalar (else per-sample)
    """
    def __init__(self, rel=False, p=2, k=1, a=None, group=False, size_average=True, reduction=True):
        super().__init__()
        self.r = rel
        assert p > 0 and k >= 0
        self.p = p
        self.k = k
        self.group = group
        self.size_average = size_average
        self.reduction = reduction

        if a is None:
            a = [1.0] * k
        self.a = a

    # def _rel_norm(self, x, y):
    #     """Compute relative Lp error per batch."""
    #     B = x.size(0)
    #     diff_norms = torch.norm(x.reshape(B, -1) - y.reshape(B, -1), p=self.p, dim=1)
    #     y_norms = torch.norm(y.reshape(B, -1), p=self.p, dim=1)
    #     rel = diff_norms / (y_norms + 1e-12)
    #     # rel = diff_norms 
    #     if self.reduction:
    #         return rel.mean() if self.size_average else rel.sum()
    #     return rel
    def _rel(self, x, y):
        num_examples = x.size()[0]
        diff_norms = torch.norm(x.reshape(num_examples, -1) - y.reshape(num_examples, -1), self.p, 1)
        y_norms = torch.norm(y.reshape(num_examples, -1), self.p, 1)
        if self.reduction:
            if self.size_average:
                if self.r:
                    # return torch.mean(diff_norms) / torch.mean(y_norms).clamp(1e-5)
                    return torch.mean(diff_norms / y_norms)
                else:
                    return torch.mean(diff_norms)
            else:
                if self.r:
                    # return torch.mean(diff_norms) / torch.mean(y_norms).clamp(1e-5)
                    return torch.mean(diff_norms / y_norms)
                else:
                    return torch.mean(diff_norms)
        return diff_norms 
    
    def __call__(self, x, y):
        """
        x, y: tensors of shape [B, T, C]
        representing predicted and ground-truth PDE solutions.
        """
        assert x.shape == y.shape, "x and y must have the same shape"
        B, T, C = x.shape
        device = x.device

        # Build frequency coordinates for time and space.
        k_t = torch.cat((
            torch.arange(0, T // 2, device=device),
            torch.arange(-T // 2, 0, device=device)
        )).abs().reshape(1, T, 1)

        k_x = torch.cat((
            torch.arange(0, C // 2, device=device),
            torch.arange(-C // 2, 0, device=device)
        )).abs().reshape(1, 1, C)

        # Build the two-dimensional wavenumber grid.
        k_t2 = k_t ** 2
        k_x2 = k_x ** 2

        # Apply a two-dimensional FFT over time and space.
        x_hat = torch.fft.fftn(x, dim=[1, 2],norm='ortho')
        y_hat = torch.fft.fftn(y, dim=[1, 2],norm='ortho')

        # Compute the weighted spectral error.
        if not self.group:
            weight = torch.ones_like(x_hat.real)
            if self.k >= 1:
                weight += (self.a[0] ** 2) * (k_t2 + k_x2)
            if self.k >= 2:
                weight += (self.a[1] ** 2) * (k_t2 ** 2 + 2 * k_t2 * k_x2 + k_x2 ** 2)
            weight = torch.sqrt(weight)
            loss = self._rel(x_hat * weight, y_hat * weight)
        else:
            loss = self._rel(x_hat, y_hat)
            if self.k >= 1:
                weight = self.a[0] * torch.sqrt(k_t2 + k_x2)
                loss += self._rel(x_hat * weight, y_hat * weight)
            if self.k >= 2:
                weight = self.a[1] * torch.sqrt(k_t2 ** 2 + 2 * k_t2 * k_x2 + k_x2 ** 2)
                loss += self._rel(x_hat * weight, y_hat * weight)
            loss = loss / (self.k + 1)

        return loss
class FieldHsLoss:
    """Relative time/space Sobolev norm for [B,T,X,C], never weighting channels."""

    def __init__(self, rel=True, k=1, eps=1e-8):
        if k not in (0, 1, 2) or eps <= 0:
            raise ValueError('FieldHsLoss supports k=0/1/2 and eps>0')
        self.rel, self.k, self.eps = rel, k, eps
        self.denominator_clamp_fraction = None

    def __call__(self, prediction, target):
        if prediction.ndim != 4 or prediction.shape != target.shape:
            raise ValueError('Expected matching [B,T,X,C] fields')
        _, times, points, _ = prediction.shape
        options = dict(device=prediction.device, dtype=prediction.dtype)
        kt = torch.fft.fftfreq(times, d=1 / times, **options).reshape(1, times, 1, 1)
        kx = torch.fft.fftfreq(points, d=1 / points, **options).reshape(1, 1, points, 1)
        squared = kt.square() + kx.square()
        weight = torch.ones_like(squared)
        if self.k >= 1:
            weight = weight + squared
        if self.k >= 2:
            weight = weight + squared.square()
        weight = weight.sqrt()
        diff = torch.fft.fftn(prediction - target, dim=(1, 2), norm='ortho') * weight
        truth = torch.fft.fftn(target, dim=(1, 2), norm='ortho') * weight
        numerator = torch.linalg.vector_norm(diff.flatten(1), dim=1)
        denominator = torch.linalg.vector_norm(truth.flatten(1), dim=1)
        self.denominator_clamp_fraction = (denominator < self.eps).to(prediction.dtype).mean().detach()
        return (numerator / denominator.clamp_min(self.eps)).mean() if self.rel else numerator.mean()


class LpLoss(object):
    def __init__(self, p=2, size_average=True, reduction=True):
        super(LpLoss, self).__init__()

        #Dimension and Lp-norm type are postive
        assert p > 0

        self.p = p
        self.reduction = reduction
        self.size_average = size_average

    def rel(self, x, y, std):
        num_examples = x.size()[0]

        diff_norms = torch.norm(x.reshape(num_examples,-1) - y.reshape(num_examples,-1), self.p, 1)
        y_norms = torch.norm(y.reshape(num_examples,-1), self.p, 1)

        if std == True:
            return torch.std(diff_norms / y_norms)

        if self.reduction:
            if self.size_average:
                return torch.mean(diff_norms / y_norms)
            else:
                return torch.sum(diff_norms / y_norms)
        return diff_norms / y_norms


    def __call__(self, x, y, std=False):
        return self.rel(x, y, std)
