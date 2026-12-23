"""
Unsupervised manifold-constrained whitening losses for GeoAlign Stream 2 (ISMS).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ISMSLoss(nn.Module):
    """Objective for the Intrinsic Structure Mining Stream (ISMS):
    1. Semantic preservation: MSE reconstruction (+ optional cosine loss)
    2. Stiefel / manifold row-orthogonality: || W W^T - I ||_F^2 / d
    3. Statistical independence / channel decorrelation: || offdiag(Corr(z)) ||_F^2 / d
    4. Non-Gaussianity (FastICA negentropy proxy): -E[log cosh(z_norm)]
    """

    def __init__(
        self,
        recon_w: float = 1.0,
        cos_w: float = 0.0,
        ortho_w: float = 1.0,
        indep_w: float = 0.1,
        ica_w: float = 0.05,
    ):
        super().__init__()
        self.recon_w = float(recon_w)
        self.cos_w = float(cos_w)
        self.ortho_w = float(ortho_w)
        self.indep_w = float(indep_w)
        self.ica_w = float(ica_w)

    def forward(self, model: nn.Module, x: torch.Tensor, z: torch.Tensor, recon: torch.Tensor):
        # 1. Reconstruction fidelity
        loss_mse = F.mse_loss(recon, x)
        loss_cos = (1.0 - F.cosine_similarity(recon, x, dim=-1)).mean()
        loss_recon = loss_mse + self.cos_w * loss_cos

        # 2. Row-orthogonality constraint on encoder weights W: [latent_dim, input_dim]
        # Normalize by latent dim d (not d^2) so gradient matches reconstruction scale.
        W = model.encoder.weight
        d = float(W.shape[0])
        gram = W @ W.T
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        ortho_diff = gram - eye
        loss_ortho = (ortho_diff ** 2).sum() / d
        ortho_err = ortho_diff.abs().mean()

        # 3. Off-diagonal channel decorrelation + 4. FastICA non-Gaussianity proxy
        bs = z.shape[0]
        if bs > 1:
            z_mean = z.mean(dim=0, keepdim=True)
            z_std = z.std(dim=0, keepdim=True) + 1e-5
            z_norm = (z - z_mean) / z_std
            corr = (z_norm.T @ z_norm) / float(bs - 1)
            diag_mask = torch.eye(corr.shape[0], device=corr.device, dtype=torch.bool)
            off_diag = corr.masked_fill(diag_mask, 0.0)
            loss_indep = (off_diag ** 2).sum() / d
            off_diag_abs = off_diag.abs().sum() / float(max(1, corr.numel() - corr.shape[0]))
            loss_ica = -torch.log(torch.cosh(z_norm.clamp(-10.0, 10.0))).mean()
        else:
            loss_indep = z.new_tensor(0.0)
            off_diag_abs = z.new_tensor(0.0)
            loss_ica = z.new_tensor(0.0)

        total = (
            self.recon_w * loss_recon
            + self.ortho_w * loss_ortho
            + self.indep_w * loss_indep
            + self.ica_w * loss_ica
        )
        metrics = {
            'total': float(total.item()),
            'loss_recon': float(loss_recon.item()),
            'loss_mse': float(loss_mse.item()),
            'loss_cos': float(loss_cos.item()),
            'loss_ortho': float(loss_ortho.item()),
            'loss_indep': float(loss_indep.item()),
            'loss_ica': float(loss_ica.item()),
            'ortho_err': float(ortho_err.item()),
            'off_diag_abs': float(off_diag_abs.item()),
        }
        return total, metrics
