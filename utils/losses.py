"""
Loss functions for GeoAlign Stream 1 (AGRA MoE + OTCA Sinkhorn + DAMO).

Adapted from Collebt/EM-CVGL's CycleAELoss and extended with all parameters
exposed in GeoAlign's configs/base_stream1.yml and models/autoenc_moe.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.utils import LOSS


def log_sinkhorn(sim_mat: torch.Tensor, eps: float = 0.1, iters: int = 3) -> torch.Tensor:
    """Numerically stable log-domain Sinkhorn-Knopp optimal transport scaling.

    Args:
        sim_mat: Similarity matrix of shape [M, N].
        eps: Entropic regularization temperature (> 0). Smaller -> sharper assignment.
        iters: Number of alternating row/column normalization steps.

    Returns:
        Log-domain transport matrix log_Q of shape [M, N].
    """
    eps_safe = max(float(eps), 1e-4)
    log_Q = sim_mat / eps_safe
    for _ in range(max(1, int(iters))):
        log_Q = log_Q - torch.logsumexp(log_Q, dim=-1, keepdim=True)
        log_Q = log_Q - torch.logsumexp(log_Q, dim=-2, keepdim=True)
    return log_Q


def filter_InfoNCE(sim_mat, sim_mat2, logit_scale, loss_fn, label1, label2):
    """Symmetric InfoNCE loss over reliability-filtered mutual-NN pairs."""
    losses = []
    if sim_mat.shape[0] > 0:
        losses.append(loss_fn(logit_scale * sim_mat, label1))
    if sim_mat2.shape[0] > 0:
        losses.append(loss_fn(logit_scale * sim_mat2, label2))
    if not losses:
        return sim_mat.new_tensor(0.0)
    return sum(losses) / len(losses)


@LOSS.register
class CycleAELoss(nn.Module):
    """Combined GeoAlign Stream 1 unsupervised alignment loss:
    - Self-reconstruction (idt_w) & cycle-consistency (lambda_A, lambda_B)
    - Latent feature cycle constraint (feat_w)
    - OTCA: Sinkhorn curriculum soft pseudo-label bidirectional distillation (distill_w)
    - DAMO: Mutual-NN reliability-filtered symmetric InfoNCE (mutual_match, keep_neg, pseudo_thr)
    - MoE load-balancing auxiliary loss (lambda_moe)
    """

    def __init__(self, weight, args, recorder, device):
        super().__init__()
        self.loss_function = nn.CrossEntropyLoss(label_smoothing=float(args.train.label_smoothing))
        self.recon_fn = nn.L1Loss()
        self.cycle_fn = nn.L1Loss()
        self.fea_cyc_fn = nn.MSELoss()

        self.device = device
        self.w = weight
        self.recorder = recorder

        self.dro_num = int(getattr(args.train, 'dro_num', 1))
        self.lambda_A = float(getattr(args.train, 'lambda_A', 1.0))
        self.lambda_B = float(getattr(args.train, 'lambda_B', 1.0))
        self.idt_w = float(getattr(args.train, 'idt_w', 1.0))
        self.feat_w = float(getattr(args.train, 'feat_w', 0.001))
        self.lambda_moe = float(getattr(args.train, 'lambda_moe', 0.01))
        self.distill_w = float(getattr(args.train, 'distill_w', 1.05))

        # OTCA Sinkhorn curriculum annealing parameters
        self.sinkhorn_eps_start = float(getattr(args.train, 'sinkhorn_eps_start', 0.2))
        self.sinkhorn_eps_end = float(getattr(args.train, 'sinkhorn_eps_end', 0.05))
        self.sinkhorn_iters = int(getattr(args.train, 'sinkhorn_iters', 3))

        # DAMO mutual matching & threshold filtering parameters
        self.thr = float(getattr(args.train, 'pseudo_thr', 0.2))
        self.mutual_match = bool(getattr(args.train, 'mutual_match', True))
        self.keep_neg = bool(getattr(args.train, 'keep_neg', True))

    def _current_eps(self, args) -> float:
        if args is None:
            return self.sinkhorn_eps_start
        this_epoch = int(getattr(args.train, 'this_epoch', 0))
        total_epochs = int(getattr(args.train, 'epochs', 1))
        prog = min(1.0, max(0.0, this_epoch / max(1, total_epochs - 1)))
        return self.sinkhorn_eps_start + prog * (self.sinkhorn_eps_end - self.sinkhorn_eps_start)

    def forward(self, data, logit_scale, args=None):
        fake_AA = data['fake_AA']
        fake_BB = data['fake_BB']
        fake_ABA = data.get('fake_ABA', None)
        fake_BAB = data.get('fake_BAB', None)

        enc_a = data['enc_a']
        enc_b = data['enc_b']
        enc_ba = data.get('enc_ba', None)

        norm_src = data.get('norm_src', F.normalize(data['x_s'], dim=-1))
        norm_tgt = data.get('norm_tgt', F.normalize(data['x_t'].squeeze(1) if data['x_t'].dim() == 3 else data['x_t'], dim=-1))

        A_id = data['y_s']
        B_id = data['y_t']
        if B_id.dim() > 1:
            B_id = B_id.reshape(-1)

        # Cross-view cosine similarity matrix (enc_a, enc_b are L2-normalized)
        sim_mat = torch.einsum('md,nd->mn', enc_a, enc_b)
        m, n = sim_mat.shape
        B_id_eff = B_id[:n]

        if self.dro_num > 1 and n % self.dro_num == 0:
            sim_mat_mean = sim_mat.reshape(m, n // self.dro_num, self.dro_num).mean(-1)
            B_id_eff = B_id_eff.reshape(n // self.dro_num, self.dro_num)[:, 0]
        else:
            sim_mat_mean = sim_mat
        n_eff = sim_mat_mean.shape[1]

        # Clamp logit scale temperature for numerical stability
        logit_scale_exp = logit_scale['t'].exp().clamp(max=100.0)

        # 1. Self-reconstruction & cycle-consistency losses
        loss_recon_A = self.idt_w * self.recon_fn(fake_AA, norm_src)
        loss_recon_B = self.idt_w * self.recon_fn(fake_BB, norm_tgt)
        loss_cyc_A = self.lambda_A * self.cycle_fn(fake_ABA, norm_src) if fake_ABA is not None else sim_mat.new_tensor(0.0)
        loss_cyc_B = self.lambda_B * self.cycle_fn(fake_BAB, norm_tgt) if fake_BAB is not None else sim_mat.new_tensor(0.0)
        loss_feat = self.feat_w * self.fea_cyc_fn(enc_ba, enc_b.detach()) if enc_ba is not None else sim_mat.new_tensor(0.0)

        # 2. OTCA: Z-scored, confidence-gated Sinkhorn bidirectional soft distillation.
        # Real DINOv3 GeM features lie in a narrow cone (raw sim ~0.988 +/- 0.004).
        # Z-scoring inside Sinkhorn breaks the narrow cone using the exact config
        # schedule (sinkhorn_eps_start=0.20 -> sinkhorn_eps_end=0.05), while gating
        # distillation to confident rows (max prob > pseudo_thr) prevents flat
        # uniform targets from collapsing cosine similarities.
        eps = self._current_eps(args)
        with torch.no_grad():
            s_det = sim_mat_mean.detach()
            z_sim = (s_det - s_det.mean()) / s_det.std().clamp(min=1e-4)
            log_Q = log_sinkhorn(z_sim, eps=eps, iters=self.sinkhorn_iters)
            P_s2d = F.softmax(log_Q, dim=-1)
            P_d2s = F.softmax(log_Q.T, dim=-1)
            p_max_1 = P_s2d.max(dim=-1).values
            p_max_2 = P_d2s.max(dim=-1).values
            conf_1 = p_max_1 > self.thr
            conf_2 = p_max_2 > self.thr
            p_max = 0.5 * (p_max_1.mean().item() + p_max_2.mean().item())

        ld_terms = []
        if conf_1.any():
            ld_terms.append(
                -(P_s2d[conf_1] * F.log_softmax(logit_scale_exp * sim_mat_mean[conf_1], dim=-1)).sum(dim=-1).mean()
            )
        if conf_2.any():
            ld_terms.append(
                -(P_d2s[conf_2] * F.log_softmax(logit_scale_exp * sim_mat_mean.T[conf_2], dim=-1)).sum(dim=-1).mean()
            )
        loss_distill = sum(ld_terms) / len(ld_terms) if ld_terms else sim_mat_mean.new_tensor(0.0)

        # 3. DAMO: Mutual-NN reliability-filtered InfoNCE
        score_raw, retri_idx = sim_mat_mean.max(dim=-1)
        score_T_raw, retri_idx_T = sim_mat_mean.T.max(dim=-1)

        # Ground-truth pair mask strictly for logging real_acc (never used for backprop)
        gt_mask = A_id.unsqueeze(1) == B_id_eff.unsqueeze(0)

        arange_m = torch.arange(m, device=sim_mat_mean.device)
        arange_n = torch.arange(n_eff, device=sim_mat_mean.device)
        mutual_mask = (retri_idx_T[retri_idx] == arange_m)
        mutual_mask_T = (retri_idx[retri_idx_T] == arange_n)

        if self.mutual_match:
            if mutual_mask.sum() > 10 and mutual_mask_T.sum() > 10:
                sel_mat = sim_mat_mean[mutual_mask]
                if self.keep_neg:
                    sel_mat_T = sim_mat_mean.T[mutual_mask_T]
                    gt_mask_sel = gt_mask[mutual_mask]
                else:
                    sel_mat_T = sel_mat.T[mutual_mask_T]
                    sel_mat = sel_mat_T.T
                    gt_mask_sel = (gt_mask[mutual_mask].T)[mutual_mask_T].T
                score, sel_idx = sel_mat.max(dim=-1)
                score_T, sel_idx_T = sel_mat_T.max(dim=-1)

                keep1 = score > self.thr
                keep2 = score_T > self.thr
                sel_mat_f, labels1 = sel_mat[keep1], sel_idx[keep1]
                sel_mat_T_f, labels2 = sel_mat_T[keep2], sel_idx_T[keep2]
                loss_pseudo = filter_InfoNCE(sel_mat_f, sel_mat_T_f, logit_scale_exp, self.loss_function, labels1, labels2)
            else:
                # Do NOT fall back to unverified full-batch nearest neighbors when mutual matching
                # has too few pairs — let OTCA distillation and reconstruction stabilize first.
                loss_pseudo = sim_mat_mean.new_tensor(0.0)
                keep1 = None
                gt_mask_sel = None
                labels1 = None
        else:
            sel_mat, sel_mat_T = sim_mat_mean, sim_mat_mean.T
            score, sel_idx = score_raw, retri_idx
            score_T, sel_idx_T = score_T_raw, retri_idx_T
            gt_mask_sel = gt_mask

            keep1 = score > self.thr
            keep2 = score_T > self.thr
            sel_mat_f, labels1 = sel_mat[keep1], sel_idx[keep1]
            sel_mat_T_f, labels2 = sel_mat_T[keep2], sel_idx_T[keep2]
            loss_pseudo = filter_InfoNCE(sel_mat_f, sel_mat_T_f, logit_scale_exp, self.loss_function, labels1, labels2)

        # 4. MoE load-balancing auxiliary loss
        aux_loss = data.get('aux_loss', sim_mat.new_tensor(0.0))
        if not torch.is_tensor(aux_loss):
            aux_loss = sim_mat.new_tensor(float(aux_loss))
        loss_moe = self.lambda_moe * aux_loss

        # Compute pseudo-label accuracy strictly for monitoring (does not affect gradients)
        with torch.no_grad():
            n_matched = int(keep1.sum().item()) if keep1 is not None else 0
            if n_matched > 0 and gt_mask_sel is not None and labels1 is not None:
                gt_has_pair = gt_mask_sel[keep1].any(dim=-1)
                if gt_has_pair.any():
                    _, gt_idx = gt_mask_sel[keep1].max(dim=-1)
                    correct = (labels1[gt_has_pair] == gt_idx[gt_has_pair]).float().sum().item()
                    real_acc = correct / float(n_matched)
                else:
                    real_acc = 0.0
            else:
                real_acc = 0.0

        bs = args.train.batch_size if args is not None else m
        self.recorder.update('Lrec_A', loss_recon_A.item(), bs, type='f')
        self.recorder.update('Lrec_B', loss_recon_B.item(), bs, type='f')
        self.recorder.update('Lcyc', (loss_cyc_A + loss_cyc_B).item(), bs, type='f')
        self.recorder.update('Ldist', loss_distill.item(), bs, type='f')
        self.recorder.update('Lpseudo', loss_pseudo.item(), bs, type='f')
        self.recorder.update('Lmoe', loss_moe.item(), bs, type='f')
        self.recorder.update('real_acc', real_acc, bs, type='%')
        self.recorder.update('eps', eps, 1, type='f')
        self.recorder.update('p_max', p_max, 1, type='f')
        self.recorder.update('matched', float(n_matched), 1, type='d')

        final_loss = (
            loss_pseudo
            + self.distill_w * loss_distill
            + loss_recon_A
            + loss_recon_B
            + loss_cyc_A
            + loss_cyc_B
            + loss_feat
            + loss_moe
        ) * self.w
        return final_loss
