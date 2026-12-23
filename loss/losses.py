"""Training objectives for T2I-ReID (plain module, not nbdev-generated)."""

import torch
import torch.nn.functional as F

__all__ = ['sdm_loss', 'sdm_loss_from_sim', 'id_loss', 'pseudo_text_losses']


def sdm_loss(image_feat, text_feat, pids, temperature=0.02, eps=1e-8):

    """Similarity Distribution Matching (IRRA, CVPR'23).

    Softmax over the in-batch cosine similarities (text→image and image→text) is pulled, via KL, towards a target
    that spreads the mass uniformly over every same-pid sample, so other images of the same vehicle are not negatives.
    image_feat, text_feat: [B, D] (unnormalised); pids: [B].
    """

    sim = F.normalize(text_feat.float(), dim=-1) @ F.normalize(image_feat.float(), dim=-1).t()
    return sdm_loss_from_sim(sim, pids, temperature, eps)


def sdm_loss_from_sim(sim, pids, temperature=0.02, eps=1e-8):

    """SDM on a precomputed [B, B] cosine-similarity matrix, sim[i, j] = s(caption i, image j). Rows give the
    text→image direction, columns the image→text one. Used when the score of a pair can't be factorised into two
    independent embeddings (e.g. the text-guided model, whose image vector depends on the caption)."""

    labels = (pids[:, None] == pids[None, :]).float()
    target = labels / labels.sum(dim=1, keepdim=True)                    # symmetric, so it serves both directions

    t2i = sim.float() / temperature
    kl = lambda logits: (logits.softmax(1) * (logits.log_softmax(1) - torch.log(target + eps))).sum(1).mean()
    return kl(t2i) + kl(t2i.t())


def id_loss(image_logits, text_logits, pids):

    """ID classification on both modalities through a shared classifier (train-time only), averaged as in IRRA."""
    
    return (F.cross_entropy(image_logits.float(), pids) + F.cross_entropy(text_logits.float(), pids)) / 2


def pseudo_text_losses(pseudo, null, text_feat, pids, margin=0.1):

    """Anti-cheating terms of the pseudo-text model (Experiment 4). The targets are detached caption embeddings.

    pseudo [B, B, D]: pseudo[i, j] is the pseudo caption of image j written for query i. null [B, D]: image-only
    pseudo captions. text_feat [B, D]: the real caption embeddings (caption j describes image j).

    ground: every pseudo caption must match its own image's caption embedding, whatever the query was.
    copy:   for a query of another vehicle, the pseudo caption must be closer to its image's caption than to the query
            by `margin`; writing the query back out is penalised.
    Returns (ground, copy, stats) with stats = copy_cos / own_cos (mean cosine to the query / to the image's own
    caption over different-vehicle pairs) and cond_shift (1 - cos between conditioned and image-only pseudo caption).
    """

    t = F.normalize(text_feat.detach().float(), dim=-1)
    p = F.normalize(pseudo.float(), dim=-1)
    p0 = F.normalize(null.float(), dim=-1)
    to_own = torch.einsum('ijd,jd->ij', p, t)                            # cos(pseudo[i, j], caption j)
    to_query = torch.einsum('ijd,id->ij', p, t)                          # cos(pseudo[i, j], caption i)
    ground = ((1 - to_own).mean() + (1 - (p0 * t).sum(-1)).mean()) / 2
    neg = pids[:, None] != pids[None, :]
    copy = F.relu(to_query - to_own + margin)[neg].mean() if neg.any() else ground.new_zeros(())
    with torch.no_grad():
        stats = {'copy_cos': to_query[neg].mean().item() if neg.any() else 0.0,
                 'own_cos': to_own[neg].mean().item() if neg.any() else 0.0,
                 'cond_shift': (1 - torch.einsum('ijd,jd->ij', p, p0)).mean().item()}
    return ground, copy, stats
