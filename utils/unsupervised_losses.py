"""
Unsupervised manifold-constrained whitening losses for GeoAlign Stream 2 (ISMS).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ISMSLoss(nn.Module):
    """Objective for the Intrinsic Structure Mining Stream (ISMS):
    1. Semantic preservation: MSE reconstruction + cosine reconstruction loss
    2. Manifold orthogonality: || W W^T - I ||_F^2 on encoder weight matrix
    3. Statistical independence / channel decorrelation: squared off-diagonal
       elements of the standardized latent correlation matrix (Barlow/VICReg style)
    """

    def __init__(self, recon_w: float = 1.0, cos_w: float = 0.5, ortho_w: float = 1.0, indep_w: float = 0.1):
        super().__init__()
        self.recon_w = float(recon_w)
        self.cos_w = float(cos_w)
        self.ortho_w = float(ortho_w)
        self.indep_w = float(indep_w)

    def forward(self, model: nn.Module, x: torch.Tensor, z: torch.Tensor, recon: torch.Tensor):
        # 1. Reconstruction fidelity
        loss_mse = F.mse_loss(recon, x)
        loss_cos = (1.0 - F.cosine_similarity(recon, x, dim=-1)).mean()
        loss_recon = loss_mse + self.cos_w * loss_cos

        # 2. Row-orthogonality constraint on encoder weights W: [latent_dim, input_dim]
        W = model.encoder.weight
        gram = W @ W.T
        eye = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
        ortho_diff = gram - eye
        loss_ortho = (ortho_diff ** 2).mean()
        ortho_err = ortho_diff.abs().mean()

        # 3. Off-diagonal channel decorrelation on batch latent z: [B, latent_dim]
        bs = z.shape[0]
        if bs > 1:
            z_mean = z.mean(dim=0, keepdim=True)
            z_std = z.std(dim=0, keepdim=True) + 1e-5
            z_norm = (z - z_mean) / z_std
            corr = (z_norm.T @ z_norm) / float(bs - 1)
            diag_mask = torch.eye(corr.shape[0], device=corr.device, dtype=torch.bool)
            off_diag = corr.masked_fill(diag_mask, 0.0)
            loss_indep = (off_diag ** 2).mean()
            off_diag_abs = off_diag.abs().sum() / float(max(1, corr.numel() - corr.shape[0]))
        else:
            loss_indep = z.new_tensor(0.0)
            off_diag_abs = z.new_tensor(0.0)

        total = self.recon_w * loss_recon + self.ortho_w * loss_ortho + self.indep_w * loss_indep
        metrics = {
            'total': float(total.item()),
            'loss_recon': float(loss_recon.item()),
            'loss_mse': float(loss_mse.item()),
            'loss_cos': float(loss_cos.item()),
            'loss_ortho': float(loss_ortho.item()),
            'loss_indep': float(loss_indep.item()),
            'ortho_err': float(ortho_err.item()),
            'off_diag_abs': float(off_diag_abs.item()),
        }
        return total, metrics
