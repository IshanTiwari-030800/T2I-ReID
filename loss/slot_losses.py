"""Losses of the slot-retrieval model (plain module, not nbdev-generated). Grounding labels are used only here."""

import torch
import torch.nn.functional as F

__all__ = ['sdm_rect', 'partial_positive_phrase_loss', 'box_losses', 'visibility_loss']


def sdm_rect(sim, row_pids, col_pids, temperature=0.02, eps=1e-8):
    """One direction of SDM (IRRA) for rectangular sim [R, C]: KL(softmax(sim / T) || uniform over same-pid columns).
    sdm_loss_from_sim(S, pids) == sdm_rect(S, p, p) + sdm_rect(S.t(), p, p)."""
    labels = (row_pids[:, None] == col_pids[None, :]).float()
    target = labels / labels.sum(1, keepdim=True)
    logits = sim.float() / temperature
    return (logits.softmax(1) * (logits.log_softmax(1) - torch.log(target + eps))).sum(1).mean()


def partial_positive_phrase_loss(score, phrase_pid, image_pid, pos_mask, temperature=0.02):
    """score [J, N] phrase scores against every (gathered) image. Positives: same-id images where the phrase is
    visible (pos_mask). Same-id images not marked visible (absent or unknown) are ignored. Other ids: negatives.
    Multi-positive InfoNCE: -log(sum_pos exp / sum_(pos+neg) exp), averaged over phrases with >= 1 positive."""
    same = phrase_pid[:, None] == image_pid[None, :]
    keep = pos_mask | ~same
    logits = (score.float() / temperature).masked_fill(~keep, float('-inf'))
    pos_logits = logits.masked_fill(~pos_mask, float('-inf'))
    valid = pos_mask.any(1)
    if not valid.any():
        return score.sum() * 0
    loss = torch.logsumexp(logits[valid], 1) - torch.logsumexp(pos_logits[valid], 1)
    return loss.mean()


def soft_inside(points, boxes, box_mask, tau):
    """points [..., 2]; boxes [P, B, 4]; box_mask [P, B] -> soft membership of each point in the union of the pair's
    boxes: max over boxes of sigma((x-x1)/tau) sigma((x2-x)/tau) sigma((y-y1)/tau) sigma((y2-y)/tau).
    points leading dim must be P."""
    P = boxes.shape[0]
    extra = points.dim() - 2                                           # dims between P and xy
    x, y = points[..., 0].unsqueeze(-1), points[..., 1].unsqueeze(-1)   # [P, ..., 1]
    bx = boxes.view(P, *([1] * extra), boxes.shape[1], 4)
    m = (torch.sigmoid((x - bx[..., 0]) / tau) * torch.sigmoid((bx[..., 2] - x) / tau) *
         torch.sigmoid((y - bx[..., 1]) / tau) * torch.sigmoid((bx[..., 3] - y) / tau))
    m = m.masked_fill(~box_mask.view(P, *([1] * extra), -1), 0)
    return m.max(-1).values


def box_losses(a, locations, weights, refs, boxes, box_mask, tau=0.02, eps=1e-6):
    """Visible (phrase, image) pairs with boxes.
    a [P, K] phrase->slot assignment (detached by the caller); locations [P, K, H, L, M, 2], weights [P, K, H, L, M]
    of the pair's image (one decoder layer); refs [P, K, 2] refined reference points of that layer.
    L_box = -sum_k a_k log(mean_h sum_(l,m) w * inside(point) + eps); L_ref = sum_k a_k * min_box |ref_k - centre|_1."""
    inside = soft_inside(locations.float(), boxes, box_mask, tau)          # [P, K, H, L, M]
    frac = (weights.float() * inside).sum((-1, -2)).mean(-1)                  # [P, K], in [0, 1]
    l_box = -(a * torch.log(frac + eps)).sum(-1).mean()
    centres = (boxes[..., :2] + boxes[..., 2:]) / 2                         # [P, B, 2]
    dist = (refs.float()[:, :, None] - centres[:, None]).abs().sum(-1)      # [P, K, B]
    dist = dist.masked_fill(~box_mask[:, None], float('inf')).min(-1).values
    l_ref = (a * dist).sum(-1).mean()
    return l_box, l_ref, (a * frac).sum(-1).mean().detach()


def visibility_loss(w, label, eps=1e-6):
    """BCE between w_j (phrase visibility confidence for an image) and the grounding label."""
    return F.binary_cross_entropy(w.float().clamp(eps, 1 - eps), label.float())
