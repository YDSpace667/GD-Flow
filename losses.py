"""GeoFlow-IMVC 的重构、CFM 与簇分配 KL 损失。

所有损失均只监督目标视图可观测的样本。先在每个视图内取平均，
再对有效视图取加权平均；无观测样本的视图不进入归一化分母。
CFM 的时间、起点噪声和速度回归由 models.MultiViewCFMManager 负责。
簇分配 KL 对有真实辅助视图的模拟缺失目标筛选可靠教师后积分，
教师与原型均不接受梯度，不计算生成终点 MSE。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Sequence

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from models import MultiViewCFMManager, PrototypeSemanticFusion

__all__ = ["masked_reconstruction_loss", "multiview_cfm_loss",
           "prototype_teacher_assignments", "prototype_assignment_kl_loss",
           "multiview_cluster_loss"]


def prototype_assignment_kl_loss(predictions, prototypes, valid_prototypes,
                                 teacher_weights, reliability, temperature=0.2):
    """KL(q_teacher || p_generated); teacher/prototypes/membership are constants."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('cluster temperature must be finite and positive')
    if (predictions.ndim != 2 or prototypes.ndim != 2
            or predictions.shape[1] != prototypes.shape[1]
            or teacher_weights.shape != (len(predictions), len(prototypes))
            or valid_prototypes.shape != (len(prototypes),)
            or reliability.shape != (len(predictions),)):
        raise ValueError('invalid cluster assignment loss shapes')
    valid = valid_prototypes.to(predictions.device).bool() & (prototypes.detach().norm(dim=-1) > 1e-8)
    active = reliability.detach().to(predictions.device).bool()
    if int(valid.sum()) < 2 or not active.any():
        return predictions[:0].sum()
    q = teacher_weights.detach()[active]
    if (not torch.isfinite(q).all() or (q < 0).any()
            or not torch.allclose(q.sum(-1), torch.ones_like(q[:, 0]), atol=1e-5)
            or (q[:, ~valid] != 0).any()):
        raise ValueError('teacher probabilities must sum to one on valid prototypes')
    logits = F.normalize(predictions[active], dim=-1) @ F.normalize(prototypes.detach(), dim=-1).T
    # Select valid columns to avoid undefined 0 * (-inf) in KL.
    log_p = F.log_softmax(logits[:, valid] / temperature, dim=-1)
    return F.kl_div(log_p, q[:, valid], reduction='batchmean')


def multiview_cluster_loss(
    cfm_manager, semantic_model, z_list, c_intra_list, conditions, mask,
    max_samples_per_view=32, generator=None, teacher_temperature=0.2,
    confidence_margin=0.1,
):
    """One hidden target per sample; integrate reliable teachers for KL only.

    Caller supplies target-hidden conditions/priors. Native missing targets and
    targets without another real observed view never supervise generation.
    Teachers and prototypes are constants. No endpoint feature MSE is computed.
    """
    if max_samples_per_view < 1:
        raise ValueError('cluster sample cap must be positive')
    if semantic_model is None:
        raise ValueError('cluster assignment loss requires semantic prototypes')
    generator = generator if generator is not None else torch.Generator().manual_seed(0)
    if generator.device.type != 'cpu':
        raise ValueError('cluster sampling requires a CPU generator')
    observed = _validate_mask(mask, len(z_list[0]), cfm_manager.num_views)
    eligible = observed.detach().cpu() & (observed.detach().cpu().sum(1, keepdim=True) >= 2)
    scores = torch.rand(eligible.shape, generator=generator).masked_fill(~eligible, -1.)
    selected_view = scores.argmax(1)
    has_target = eligible.any(1)
    cluster_losses = []
    counts = {'cluster_eligible_count': int(has_target.sum()), 'cluster_candidate_count': 0,
              'cluster_sampled_count': 0, 'cluster_reliable_count': 0, 'cluster_active_views': 0}
    for v in range(cfm_manager.num_views):
        rows = torch.where(has_target & (selected_view == v))[0].to(z_list[v].device)
        if not len(rows):
            continue
        p = semantic_model.prototypes[v].detach()
        valid = semantic_model.valid_prototypes[v]
        q, reliable = prototype_teacher_assignments(
            z_list[v][rows].detach(), p, valid, teacher_temperature, confidence_margin)
        counts['cluster_candidate_count'] += len(rows)
        counts['cluster_reliable_count'] += int(reliable.sum())
        positions = torch.where(reliable)[0]
        if len(positions) > max_samples_per_view:
            chosen = torch.randperm(len(positions), generator=generator)[:max_samples_per_view]
            positions = positions[chosen.to(positions.device)]
        if not len(positions):
            continue
        selected_rows = rows[positions]
        prior = c_intra_list[v][selected_rows].detach()
        predicted = cfm_manager.generate_endpoint(v, prior, conditions[v][selected_rows])
        cluster_losses.append(prototype_assignment_kl_loss(
            predicted, p, valid, q[positions], torch.ones(len(positions), dtype=torch.bool,
                                                       device=predicted.device), teacher_temperature))
        counts['cluster_sampled_count'] += len(positions)
    zero = sum(c[:0].sum() for c in conditions)
    counts['cluster_active_views'] = len(cluster_losses)
    return torch.stack(cluster_losses).mean() if cluster_losses else zero, counts


@torch.no_grad()
def prototype_teacher_assignments(
    targets: torch.Tensor, prototypes: torch.Tensor, valid_prototypes: torch.Tensor,
    temperature: float = 0.2, confidence_margin: float = 0.1,
):
    """真实观测目标的软教师及可靠性掩码，不返回可学习监督。

    调用者须先选真实观测行。有效原型少于两个、目标范数近零、
    Top-1/Top-2 概率差不超过阈值时跳过。
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("teacher temperature must be finite and positive")
    if not math.isfinite(confidence_margin) or not 0 <= confidence_margin < 1:
        raise ValueError("confidence_margin must be in [0, 1)")
    if (targets.ndim != 2 or prototypes.ndim != 2
            or targets.shape[1] != prototypes.shape[1]
            or valid_prototypes.shape != (len(prototypes),)):
        raise ValueError("teacher inputs must have shapes [B,d], [K,d], [K]")
    if not ((valid_prototypes == 0) | (valid_prototypes == 1)).all():
        raise ValueError("valid_prototypes must be binary")
    if targets.device != prototypes.device or targets.dtype != prototypes.dtype:
        raise ValueError("targets and prototypes must share device and dtype")
    if not torch.isfinite(targets).all() or not torch.isfinite(prototypes).all():
        raise ValueError("teacher inputs must be finite")
    valid = valid_prototypes.to(device=targets.device).bool() & (prototypes.norm(dim=-1) > 1e-8)
    q = targets.new_zeros((len(targets), len(prototypes)))
    reliable = torch.zeros(len(targets), device=targets.device, dtype=torch.bool)
    if int(valid.sum()) < 2 or not len(targets):
        return q, reliable
    logits = F.normalize(targets, dim=-1) @ F.normalize(prototypes, dim=-1).T
    q = (logits / temperature).masked_fill(~valid[None, :], float('-inf')).softmax(dim=-1)
    top = q.topk(2, dim=-1).values
    reliable = (targets.norm(dim=-1) > 1e-8) & ((top[:, 0] - top[:, 1]) > confidence_margin)
    return q, reliable


def _validate_mask(mask: torch.Tensor, batch_size: int, num_views: int) -> torch.Tensor:
    if mask.shape != (batch_size, num_views):
        raise ValueError(f"mask must have shape [{batch_size}, {num_views}]")
    if mask.dtype == torch.bool:
        return mask
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("mask must contain only 0 (missing) or 1 (observed)")
    return mask.bool()


def _weighted_view_mean(
    losses: Sequence[torch.Tensor],
    observed: torch.Tensor,
    view_weights: Optional[Sequence[float]],
) -> torch.Tensor:
    """仅将有观测且权重大于零的视图计入加权均值。"""
    stacked = torch.stack(list(losses))
    if view_weights is None:
        weights = torch.ones_like(stacked)
    else:
        weights = torch.as_tensor(
            view_weights, dtype=stacked.dtype, device=stacked.device
        )
        if weights.shape != stacked.shape:
            raise ValueError("view_weights must contain one weight per view")
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("view_weights must be finite and non-negative")
    active = observed.any(dim=0).to(stacked.device) & (weights > 0)
    active_weights = weights * active.to(weights.dtype)
    # Keep the empty-view zero connected without a GPU-to-CPU branch or
    # dynamic boolean indexing. Preserve fractional view-weight semantics.
    denominator = active_weights.sum()
    safe_denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    return (torch.where(active, stacked, torch.zeros_like(stacked)) * active_weights).sum() / safe_denominator


def masked_reconstruction_loss(
    reconstructions: Sequence[torch.Tensor],
    views: Sequence[torch.Tensor],
    mask: torch.Tensor,
    view_weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """计算各视图可观测位置的重构 MSE，返回标量损失。

    Args:
        reconstructions: 自编码器输出 xr_spec，各项形状为 [B, D_v]。
        views: 原始模型输入或 xs_spec，各项形状为 [B, D_v]。
        mask: 二值观测掩码 [B, V]，可直接传入 batch["mask"]。
        view_weights: 可选的非负视图权重；默认各有效视图等权。

    每个视图的 MSE 同时按有效样本数和特征维度取平均，避免高维
    视图支配损失。通过索引选出观测行，缺失填充值不参与运算。
    若全部视图均无观测，返回可反向传播的零损失。
    """
    num_views = len(views)
    if num_views == 0 or len(reconstructions) != num_views:
        raise ValueError("views and reconstructions must have the same nonzero length")
    if views[0].ndim != 2:
        raise ValueError("each view must be a 2-D tensor")
    batch_size = views[0].shape[0]
    observed = _validate_mask(mask, batch_size, num_views)
    device = reconstructions[0].device
    losses = []
    for v, (prediction, target) in enumerate(zip(reconstructions, views)):
        if (target.ndim != 2 or target.shape[0] != batch_size
                or target.shape[1] == 0 or prediction.shape != target.shape):
            raise ValueError(f"view {v} and its reconstruction must share shape [B, D_v]")
        if prediction.device != device or target.device != device:
            raise ValueError("all views and reconstructions must be on the same device")
        valid = observed[:, v].to(device)
        if valid.any():
            losses.append(F.mse_loss(prediction[valid], target[valid]))
        else:
            losses.append(prediction[:0].sum())
    return _weighted_view_mean(losses, observed, view_weights)


def multiview_cfm_loss(
    cfm_manager: MultiViewCFMManager,
    z_list: Sequence[torch.Tensor],
    c_intra_list: Sequence[torch.Tensor],
    c_cross_list: Sequence[torch.Tensor],
    mask: torch.Tensor,
    view_weights: Optional[Sequence[float]] = None,
    return_details: bool = False,
):
    """汇总各视图的条件流匹配速度回归损失。

    Args:
        cfm_manager: models.MultiViewCFMManager 实例。
        z_list: 当前 batch 的目标潜变量，各项为 [B, z_dim]。
        c_intra_list: 各目标视图的跨视图 consensus 先验，各项为 [B, z_dim]。
            当前实现中它由 cache.get_batch(batch["indices"], v, device) 取得，
            并与当前潜变量使用相同的样本顺序、设备和 dtype。
        c_cross_list: 按 target_v 分别动态计算的条件，各项为
            [B, condition_dim]；不能对所有目标视图复用同一条件。
        mask: 二值观测掩码 [B, V]。
        view_weights: 可选的非负视图权重；默认各有效视图等权。
        return_details: 返回 (loss, details)，能量与损失采用相同有效视图权重。

    每个视图以 c_intra 为流起点，以真实潜表示为终点。只有目标视图
    可观测的行参与监督。
    保留现有管理器对编码器、条件网络和速度场的梯度行为。
    """
    num_views = cfm_manager.num_views
    if any(len(items) != num_views for items in (z_list, c_intra_list, c_cross_list)):
        raise ValueError("z_list, c_intra_list and c_cross_list must have num_views entries")
    if z_list[0].ndim != 2:
        raise ValueError("each latent view must be a 2-D tensor")
    batch_size = z_list[0].shape[0]
    observed = _validate_mask(mask, batch_size, num_views)
    device, dtype = z_list[0].device, z_list[0].dtype
    losses, energies = [], []
    for v in range(num_views):
        if z_list[v].shape != (batch_size, cfm_manager.z_dim):
            raise ValueError("each latent view must have shape [B, z_dim]")
        if any(t.device != device or t.dtype != dtype for t in (
            z_list[v], c_intra_list[v], c_cross_list[v]
        )):
            raise ValueError("all latents, priors and conditions must share device and dtype")
        result = cfm_manager.compute_view_cfm_loss(
            target_v=v,
            z_1=z_list[v],
            c_intra=c_intra_list[v],
            c_cross=c_cross_list[v],
            observed_mask=observed[:, v],
            return_details=return_details,
        )
        if return_details:
            loss, details = result
            losses.append(loss)
            energies.append(details['target_velocity_energy'])
        else:
            losses.append(result)
    loss = _weighted_view_mean(losses, observed, view_weights)
    if return_details:
        return loss, {'target_velocity_energy': _weighted_view_mean(energies, observed, view_weights)}
    return loss
