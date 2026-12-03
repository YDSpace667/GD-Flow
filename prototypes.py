"""全局 KMeans 分组及真实观测支撑的原型估计、簇身份对齐。

不读取标签，不把共识填充值计入目标视图原型坐标。KMeans 在 CPU
使用独立 random_state，避免改变训练的 NumPy/PyTorch 随机流。
"""
from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def align_cluster_assignments(previous: torch.Tensor, current: torch.Tensor,
                              num_clusters: int):
    """最大化样本重合，对齐伪簇编号；不接收真实类别。

    返回 aligned[N]、new_to_old[K]、匹配后的样本重合率。
    """
    if (previous.ndim != 1 or current.shape != previous.shape or not len(previous)
            or num_clusters < 1):
        raise ValueError("assignments must have the same nonempty shape [N]")
    for values in (previous, current):
        if (not torch.isfinite(values).all() or (values != values.round()).any()
                or (values < 0).any() or (values >= num_clusters).any()):
            raise ValueError("assignments must contain integer cluster IDs in [0,K)")
    previous, current = previous.detach().cpu().long(), current.detach().cpu().long()
    table = torch.bincount(previous * num_clusters + current,
                           minlength=num_clusters ** 2).reshape(num_clusters, num_clusters)
    old_ids, new_ids = linear_sum_assignment(-table.numpy())
    mapping = torch.empty(num_clusters, dtype=torch.long)
    mapping[torch.from_numpy(new_ids)] = torch.from_numpy(old_ids)
    aligned = mapping[current]
    return aligned, mapping, float((aligned == previous).float().mean())


@torch.no_grad()
def estimate_aligned_prototypes(observed_latents, completed_latents, mask,
                                previous_assignments, num_clusters, seed=42, n_init=20):
    """当前补全用于分组，真实观测用于坐标；再映射到上一版簇身份。"""
    if previous_assignments.shape != (len(mask),):
        raise ValueError("previous assignments must follow the same global sample order")
    p, counts, assignments = initialize_fixed_prototypes(
        observed_latents, completed_latents, mask, num_clusters, seed=seed, n_init=n_init)
    aligned, mapping, overlap = align_cluster_assignments(previous_assignments, assignments, num_clusters)
    # mapping[new] = old; restore each old slot using its corresponding new slot.
    old_to_new = mapping.argsort()
    return p[:, old_to_new], counts[:, old_to_new], aligned, {
        "assignment_overlap": overlap, "new_to_old": mapping.tolist(),
    }


@torch.no_grad()
def observed_prototypes_for_assignments(observed_latents, mask, assignments, num_clusters):
    """固定簇身份，在当前编码器坐标中重新估计真实观测中心，不重新聚类。"""
    if not observed_latents or observed_latents[0].ndim != 2:
        raise ValueError("expected nonempty latent list [V x [N,d]]")
    n, d = observed_latents[0].shape
    if mask.shape != (n, len(observed_latents)) or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("mask must have shape [N,V] and be binary")
    if (assignments.shape != (n,) or num_clusters < 1 or not torch.isfinite(assignments).all()
            or (assignments != assignments.round()).any()
            or (assignments < 0).any() or (assignments >= num_clusters).any()):
        raise ValueError("assignments must contain global integer cluster IDs [N]")
    assignments = assignments.detach().cpu().long()
    observed = mask.detach().cpu().bool()
    prototypes = torch.zeros(len(observed_latents), num_clusters, d)
    counts = torch.zeros(len(observed_latents), num_clusters, dtype=torch.long)
    for v, z in enumerate(observed_latents):
        if z.shape != (n, d):
            raise ValueError("all latent views must share shape [N,d]")
        values = z.detach().cpu().float()[observed[:, v]]
        if not torch.isfinite(values).all():
            raise ValueError("observed latent coordinates must be finite")
        ids = assignments[observed[:, v]]
        counts[v].index_add_(0, ids, torch.ones_like(ids))
        prototypes[v].index_add_(0, ids, F.normalize(values, dim=-1))
        prototypes[v] /= counts[v].clamp_min(1)[:, None]
    return prototypes, counts


@torch.no_grad()
def initialize_fixed_prototypes(
    observed_latents: Sequence[torch.Tensor],
    consensus_latents: Sequence[torch.Tensor],
    mask: torch.Tensor,
    num_clusters: int,
    seed: int = 42,
    n_init: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 prototypes[V,K,d]、真实观测 counts[V,K]、全局 assignments[N]。"""
    if not observed_latents or len(observed_latents) != len(consensus_latents):
        raise ValueError("observed and consensus latents need the same nonzero view count")
    first = observed_latents[0]
    if first.ndim != 2 or min(first.shape) < 1:
        raise ValueError("latents must have nonempty shape [N, d]")
    n, d = first.shape
    v_count = len(observed_latents)
    if mask.shape != (n, v_count) or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("mask must be binary with shape [N, V]")
    if not isinstance(num_clusters, int) or not 1 <= num_clusters <= n:
        raise ValueError("num_clusters must lie between 1 and N")
    if not isinstance(n_init, int) or n_init < 1:
        raise ValueError("n_init must be positive")
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must lie in [0, 2**32)")
    observed = mask.detach().cpu().bool()
    values, completed = [], []
    for v, (z, fill) in enumerate(zip(observed_latents, consensus_latents)):
        if z.shape != (n, d) or fill.shape != (n, d):
            raise ValueError("all latent views must share shape [N, d]")
        z, fill = z.detach().cpu().float(), fill.detach().cpu().float()
        if not torch.isfinite(z[observed[:, v]]).all():
            raise ValueError("real observed latents must be finite")
        # Always preserve genuine observations, even if caller supplied different fills there.
        full = torch.where(observed[:, v:v+1], z, fill)
        if not torch.isfinite(full).all():
            raise ValueError("consensus-completed latents must be finite")
        values.append(z)
        completed.append(F.normalize(full, dim=-1))
    features = np.ascontiguousarray(torch.cat(completed, dim=-1).numpy())
    assignments = torch.from_numpy(KMeans(n_clusters=num_clusters, n_init=n_init,
                                          random_state=seed).fit_predict(features).astype(np.int64))
    prototypes, counts = observed_prototypes_for_assignments(values, observed, assignments, num_clusters)
    return prototypes, counts, assignments
