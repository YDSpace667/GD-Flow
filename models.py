from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================================
# 1. 基础表征网络组件 (Encoder / Decoder)
# =========================================================================

class Encoder(nn.Module):
    """单个视图的多层感知机编码器。"""

    def __init__(self, input_dim: int, z_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 2048),
            nn.ReLU(),
            nn.Linear(2048, z_dim),
        )
        self.norm = nn.LayerNorm(z_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        z = self.norm(z)
        return z


class Decoder(nn.Module):
    """单个视图的多层感知机解码器。"""

    def __init__(self, input_dim: int, z_dim: int) -> None:
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(z_dim, 2048),
            nn.ReLU(),
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)  # [N, z_dim] -> [N, input_dim]


class AutoEncoders(nn.Module):
    """多视图自编码器集合。"""

    def __init__(self, view_num: int, view_dims: Sequence[int], z_dim: int) -> None:
        super().__init__()
        self.view_num = view_num
        self.z_dim = z_dim
        self.encoders = nn.ModuleList([
            Encoder(view_dims[v], z_dim) for v in range(view_num)
        ])
        self.decoders = nn.ModuleList([
            Decoder(view_dims[v], z_dim) for v in range(view_num)
        ])

    def forward(
        self,
        xs: Sequence[torch.Tensor],
        mask: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        """前向计算各视图潜在表征与重构特征。

        参数:
            xs: 各视图特征张量列表，长度为 V，每项形状为 [N, D_v]
            mask: 缺失掩码矩阵 [N, V] (或者长度为 V 的列表，每项为 [N])

        返回:
            xr_spec: 重构出的特征列表 [V x [N, D_v]]
            z_spec: 屏蔽了缺失项的潜特征列表 [V x [N, z_dim]]
            xs_spec: 严格掩蔽后的输入特征列表 [V x [N, D_v]]
        """
        if len(xs) != self.view_num:
            raise ValueError(f"Expected {self.view_num} views, got {len(xs)}")

        # 统一转为 [N, V] 的张量表示
        if isinstance(mask, (list, tuple)):
            if len(mask) != self.view_num:
                raise ValueError(f"Expected {self.view_num} mask columns, got {len(mask)}")
            mask_mat = torch.stack(mask, dim=1).float()
        else:
            mask_mat = mask.float()
        if mask_mat.ndim != 2 or mask_mat.shape[1] != self.view_num:
            raise ValueError(
                f"mask must have shape [batch, {self.view_num}], got {tuple(mask_mat.shape)}"
            )
        if any(x.ndim != 2 or x.shape[0] != mask_mat.shape[0] for x in xs):
            raise ValueError("Every view must be a 2-D tensor with the same batch size")
        mask_mat = mask_mat.to(device=xs[0].device)

        z_list, xs_spec = [], []

        for v in range(self.view_num):
            m_v = mask_mat[:, v : v + 1]  # [N, 1]
            valid_input = (xs[v] * m_v).float()  # 严格将缺失样本清零
            xs_spec.append(valid_input)
            z = self.encoders[v](valid_input)
            z_list.append(z)

        # 潜特征缺失置零: mask == 0 的样本在潜在空间同样保持零向量
        z_spec = [z_list[v] * mask_mat[:, v : v + 1] for v in range(self.view_num)]

        xr_spec = []
        for v in range(self.view_num):
            # Decode the masked latent representation so a missing view also
            # remains isolated in the reconstruction path.
            xr = self.decoders[v](z_spec[v])
            xr_spec.append(xr)

        return xr_spec, z_spec, xs_spec


# =========================================================================
# 2. 跨视图条件融合网络
# =========================================================================

class CrossViewCondition(nn.Module):
    """逐视图投影、均匀聚合并拼接辅助视图的跨视图条件网络。

    各视图通过独立投影层映射，缺失辅助视图由共识先验填充，
    辅助视图等权融合后经 MLP 得到条件表示。
    """

    def __init__(
        self,
        num_views: int,
        latent_dim: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.latent_dim = latent_dim
        self.out_dim = out_dim

        # 模态独立投影头，对齐 Domain Gap
        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Linear(latent_dim, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.GELU(),
            )
            for _ in range(num_views)
        ])

        # 拼接降维 MLP: (V - 1) * latent_dim -> out_dim
        # Keep a one-dimensional placeholder for the degenerate single-view
        # case; forward() returns an exact zero condition there.
        concat_in_dim = max((num_views - 1) * latent_dim, 1)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(concat_in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(
        self,
        z_list: Sequence[torch.Tensor],
        mask: torch.Tensor,
        target_v: int,
        prefilled_list: Optional[Sequence[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """为目标视图 target_v 构造跨模态引导条件 c_cross。

        参数:
            z_list: 各视图潜表征列表 [V x [B, latent_dim]] (可直接传入 AutoEncoder 的 z_spec)
            mask: 原始观测掩码矩阵 [B, V]，预填充不改变观测身份。
            target_v: 目标视图索引 (0 <= target_v < V)
            prefilled_list: 可选共识预填充 [V x [B, latent_dim]]；仅替换缺失
                辅助位置，并使这些估计参与条件融合。省略时保持原掩码行为。
                共识先验填充缺失辅助位置。

        返回:
            c_cross: 融合后的条件向量 [B, out_dim]
        """
        if not 0 <= target_v < self.num_views:
            raise IndexError(f"target_v must be in [0, {self.num_views}), got {target_v}")
        if len(z_list) != self.num_views:
            raise ValueError(f"Expected {self.num_views} latent views, got {len(z_list)}")
        if mask.ndim != 2 or mask.shape[1] != self.num_views:
            raise ValueError(
                f"mask must have shape [batch, {self.num_views}], got {tuple(mask.shape)}"
            )
        batch_size = z_list[0].shape[0]
        if any(z.ndim != 2 or z.shape[0] != batch_size or z.shape[1] != self.latent_dim
               for z in z_list):
            raise ValueError("Every latent view must have shape [batch, latent_dim]")
        if mask.shape[0] != batch_size:
            raise ValueError("mask and latent views must have the same batch size")

        mask = mask.to(device=z_list[0].device)
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("mask must be binary")
        if prefilled_list is None or len(prefilled_list) != self.num_views:
            raise ValueError("one consensus prefill tensor per view is required")
        if any(p.shape != z.shape for p, z in zip(prefilled_list, z_list)):
            raise ValueError("prefilled tensors must match latent view shapes")
        # 屏蔽目标视图自身，其余真实观测或共识填充值均可作为条件。
        # (a) 屏蔽目标视图自身（不能充当自身条件）
        # 提供预填充时，其他视图的真实观测与共识估计均可作为条件。
        # 原始 mask 继续用于监督和输出替换，不能将估计标为真实观测。
        valid_mask = torch.ones_like(mask, dtype=torch.bool)
        valid_mask[:, target_v] = False
        has_auxiliary_view = valid_mask.any(dim=1)
        weights = valid_mask.to(z_list[0].dtype)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)

        # 投影各辅助视图并进行样本级均匀加权。
        gated_feats = []
        for u in range(self.num_views):
            if u == target_v:
                continue
            source = z_list[u]
            source = torch.where(mask[:, u:u+1].bool(), source,
                                 prefilled_list[u].detach().to(source))
            source = torch.where(valid_mask[:, u:u+1], source, torch.zeros_like(source))
            if not torch.isfinite(source).all():
                raise ValueError("auxiliary features must be finite")
            feat_u = self.proj[u](source)   # [B, latent_dim]
            w_u = weights[:, u : u + 1]       # [B, 1]
            gated_feat_u = feat_u * w_u
            gated_feats.append(gated_feat_u)

        # 按通道拼接互补特征。
        if not gated_feats:
            return torch.zeros(
                batch_size,
                self.out_dim,
                device=z_list[0].device,
                dtype=z_list[0].dtype,
            )
        concat_feats = torch.cat(gated_feats, dim=-1)

        # 通过 Fusion MLP 提取跨视图条件。
        c_cross = self.fusion_mlp(concat_feats)
        return c_cross * has_auxiliary_view[:, None].to(c_cross.dtype)


    def forward_all(self, z_list, mask, prefilled_by_target):
        """Fuse all targets with target-excluded consensus fills.

        The frozen training cache validates fixed inputs once. Each source
        projection handles all other targets in one call, and the fusion MLP
        handles all targets in one call. LayerNorm remains per sample.
        """
        v = self.num_views
        if (len(z_list) != v or len(prefilled_by_target) != v
                or mask.shape != (len(z_list[0]), v)):
            raise ValueError("invalid all-view condition inputs")
        if v < 2:
            return [z_list[0].new_zeros((len(mask), self.out_dim))]
        if any(len(p) != v for p in prefilled_by_target):
            raise ValueError("one prefilled tensor per target/source pair is required")
        b = len(mask)
        channels = [[] for _ in range(v)]
        weights = torch.full((v, v), 1 / max(v - 1, 1),
                             dtype=z_list[0].dtype, device=z_list[0].device)
        weights.fill_diagonal_(0)
        for u in range(v):
            targets = [t for t in range(v) if t != u]
            fills = torch.stack([prefilled_by_target[t][u].detach() for t in targets])
            sources = torch.where(mask[None, :, u:u+1].bool(), z_list[u][None], fills)
            projected = self.proj[u](sources.reshape(-1, self.latent_dim))
            projected = projected.reshape(v - 1, b, self.latent_dim)
            for j, target in enumerate(targets):
                channels[target].append(projected[j] * weights[target, u])
        inputs = torch.cat([torch.cat(parts, dim=-1) for parts in channels], dim=0)
        return list(self.fusion_mlp(inputs).split(b, dim=0))


# =========================================================================
# 1. 连续时间步嵌入模块 (参考 OPTION 的正弦编码与 MLP)
# =========================================================================

class PrototypeSemanticFusion(nn.Module):
    """全局簇身份下的目标视图原型语义条件，原型不接受梯度。

    原型由真实观测潜变量计算并以 buffer 保存。Cintra 查询原型，
    投影后的语义向量与 Ccross 逐维融合；不使用当前目标真值作为查询。
    """

    def __init__(self, num_views: int, num_clusters: int, latent_dim: int,
                 condition_dim: int, temperature: float = 0.2,
                 gate_init: float = 0.8) -> None:
        super().__init__()
        if min(num_views, num_clusters, latent_dim, condition_dim) < 1:
            raise ValueError("semantic fusion dimensions must be positive")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("prototype temperature must be finite and positive")
        if not math.isfinite(gate_init) or not 0 < gate_init < 1:
            raise ValueError("gate_init must lie strictly between 0 and 1")
        self.num_views = num_views
        self.num_clusters = num_clusters
        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        # Keep inference-critical scalar configuration in state_dict as well.
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self.register_buffer("prototypes", torch.zeros(num_views, num_clusters, latent_dim))
        self.register_buffer("prototype_counts", torch.zeros(num_views, num_clusters, dtype=torch.long))
        self.register_buffer("valid_prototypes", torch.zeros(num_views, num_clusters, dtype=torch.bool))
        self.register_buffer("initialized", torch.tensor(False))
        self.semantic_proj = nn.ModuleList([
            nn.Sequential(nn.Linear(latent_dim, condition_dim), nn.LayerNorm(condition_dim),
                          nn.GELU(), nn.Linear(condition_dim, condition_dim))
            for _ in range(num_views)
        ])
        self.gates = nn.ModuleList([
            nn.Linear(2 * condition_dim, condition_dim) for _ in range(num_views)
        ])
        for gate in self.gates:
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, math.log(gate_init / (1 - gate_init)))

    @torch.no_grad()
    def set_prototypes(self, prototypes: torch.Tensor, counts: torch.Tensor) -> None:
        """只允许初始化一次；重建模型或加载 checkpoint 可恢复另一组原型。"""
        if self.initialized.item():
            raise RuntimeError("fixed prototypes are already initialized")
        if prototypes.shape != self.prototypes.shape or counts.shape != self.prototype_counts.shape:
            raise ValueError("prototype/count shapes do not match the semantic model")
        if not torch.isfinite(prototypes).all():
            raise ValueError("prototypes must be finite")
        if (not torch.isfinite(counts).all() or (counts < 0).any()
                or (counts != counts.round()).any()):
            raise ValueError("prototype counts must be non-negative integers")
        values = prototypes.detach().to(self.prototypes)
        numbers = counts.detach().to(self.prototype_counts)
        valid = (numbers > 0) & (values.norm(dim=-1) > 1e-8)
        self.prototypes.copy_(torch.where(valid[..., None], values, torch.zeros_like(values)))
        self.prototype_counts.copy_(numbers)
        self.valid_prototypes.copy_(valid)
        self.initialized.fill_(True)

    @torch.no_grad()
    def synchronize_coordinates(self, prototypes: torch.Tensor, counts: torch.Tensor) -> None:
        """编码器变化时按固定簇身份重定位中心；不是梯度学习或跨坐标 EMA。"""
        if not self.initialized.item():
            raise RuntimeError("initialize prototypes before coordinate synchronization")
        if prototypes.shape != self.prototypes.shape or counts.shape != self.prototype_counts.shape:
            raise ValueError("prototype/count shapes do not match semantic model")
        if (not torch.isfinite(prototypes).all() or not torch.isfinite(counts).all()
                or (counts < 0).any() or (counts != counts.round()).any()):
            raise ValueError("prototype coordinates/counts must be finite and valid")
        values, numbers = prototypes.detach().to(self.prototypes), counts.detach().to(self.prototype_counts)
        valid = (numbers > 0) & (values.norm(dim=-1) > 1e-8)
        self.prototypes.copy_(torch.where(valid[..., None], values, torch.zeros_like(values)))
        self.prototype_counts.copy_(numbers)
        self.valid_prototypes.copy_(valid)

    @torch.no_grad()
    def update_prototypes_ema(self, prototypes: torch.Tensor, counts: torch.Tensor,
                              momentum: float = 0.9, min_observations: int = 1):
        """轮次间更新 buffer；空簇/无效候选保留旧中心，计数记录当前支撑。"""
        if not self.initialized.item():
            raise RuntimeError("initialize prototypes before EMA updates")
        if not math.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError("EMA momentum must be finite and in [0,1)")
        if not isinstance(min_observations, int) or min_observations < 1:
            raise ValueError("min_observations must be positive")
        if prototypes.shape != self.prototypes.shape or counts.shape != self.prototype_counts.shape:
            raise ValueError("prototype/count shapes do not match semantic model")
        if (not torch.isfinite(prototypes).all() or not torch.isfinite(counts).all()
                or (counts < 0).any() or (counts != counts.round()).any()):
            raise ValueError("EMA candidates must be finite with non-negative integer counts")
        candidate = prototypes.detach().to(self.prototypes)
        counts = counts.detach().to(self.prototype_counts)
        supported = (counts >= min_observations) & (candidate.norm(dim=-1) > 1e-8)
        blended = momentum * self.prototypes + (1 - momentum) * candidate
        updated = torch.where(self.valid_prototypes[..., None], blended, candidate)
        supported &= updated.norm(dim=-1) > 1e-8
        old = self.prototypes.clone()
        newly_valid = supported & ~self.valid_prototypes
        self.prototypes.copy_(torch.where(supported[..., None], updated, old))
        self.valid_prototypes.logical_or_(supported)
        self.prototype_counts.copy_(counts)
        movement = (self.prototypes - old).norm(dim=-1)
        return {
            "updated_count": int(supported.sum()),
            "skipped_count": int((~supported).sum()),
            "newly_valid_count": int(newly_valid.sum()),
            "movement_mean": float(movement.mean()), "movement_max": float(movement.max()),
            "movement_per_prototype": movement.cpu().tolist(),
            "observed_counts": counts.cpu().tolist(),
            "valid_per_view": self.valid_prototypes.sum(-1).cpu().tolist(),
        }

    def forward(self, c_cross: torch.Tensor, c_intra: torch.Tensor, target_v: int,
                return_details: bool = False):
        if not 0 <= target_v < self.num_views:
            raise IndexError("invalid target view for semantic fusion")
        if not self.initialized.item():
            raise RuntimeError("initialize or load fixed prototypes before semantic fusion")
        if (c_cross.ndim != 2 or c_cross.shape[1] != self.condition_dim
                or c_intra.shape != (c_cross.shape[0], self.latent_dim)):
            raise ValueError("semantic inputs must have shapes [B, condition_dim] and [B, latent_dim]")
        if (c_cross.device != self.prototypes.device or c_intra.device != c_cross.device
                or c_cross.dtype != self.prototypes.dtype or c_intra.dtype != c_cross.dtype):
            raise ValueError("semantic inputs and model must share device and dtype")
        if not torch.isfinite(c_cross).all() or not torch.isfinite(c_intra).all():
            raise ValueError("semantic inputs must be finite")
        valid = self.valid_prototypes[target_v]
        # Queries and prototypes are fixed evidence, not trainable targets.
        query = c_intra.detach()
        active = query.norm(dim=-1) > 1e-8
        active = active & valid.any()
        weights = c_cross.new_zeros((len(c_cross), self.num_clusters))
        gate = torch.ones_like(c_cross)
        semantic_contribution = torch.zeros_like(c_cross)
        if active.any():
            p = self.prototypes[target_v]
            logits = F.normalize(query, dim=-1) @ F.normalize(p, dim=-1).T
            logits = (logits / self.temperature).masked_fill(~valid[None, :], float("-inf"))
            weights = torch.where(active[:, None], logits.softmax(dim=-1), weights)
            semantic = self.semantic_proj[target_v](weights @ p)
            learned_gate = torch.sigmoid(self.gates[target_v](torch.cat([c_cross, semantic], dim=-1)))
            gate = torch.where(active[:, None], learned_gate, gate)
            semantic_contribution = (1 - gate) * semantic
        fused = gate * c_cross + semantic_contribution
        if not return_details:
            return fused
        # Diagnostics never retain the training graph.
        entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1)
        details = {
            "weights": weights.detach(), "gate": gate.detach(), "active": active.detach(),
            "entropy": entropy.detach(),
            "semantic_contribution_norm": semantic_contribution.detach().norm(dim=-1),
        }
        return fused, details


class SinusoidalTimeEmbedding(nn.Module):
    """连续时间标量 t in [0, 1] 的高维正弦位置编码。"""

    def __init__(self, time_dim: int) -> None:
        super().__init__()
        if time_dim < 4 or time_dim % 2 != 0:
            raise ValueError("time_dim must be an even integer of at least 4")
        self.time_dim = time_dim
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        参数:
            t: 形状为 [B] 或 [B, 1] 的时间张量
        返回:
            t_emb: 形状为 [B, time_dim] 的高维表征
        """
        if t.ndim == 2:
            t = t.squeeze(-1)
        device = t.device
        half_dim = self.time_dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = t[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        return self.mlp(embeddings)


# =========================================================================
# 2. 残差条件速度块 (Residual Velocity Block)
# =========================================================================

class ResidualVelocityBlock(nn.Module):
    """融合了时间嵌入与跨模态条件的残差速度层。"""

    def __init__(self, dim: int, time_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.linear1 = nn.Linear(dim, dim)
        self.time_proj = nn.Linear(time_dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.linear2 = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        return self.forward_with_time(x, self.time_proj(F.silu(t_emb)))

    def forward_with_time(self, x: torch.Tensor, time_bias: torch.Tensor) -> torch.Tensor:
        """Accept an already projected time bias, including broadcast [1,H]."""
        h = self.norm1(x)
        h = F.silu(self.linear1(h))
        # 注入时间连续特征调制
        h = h + time_bias
        h = self.norm2(h)
        h = self.dropout(F.silu(self.linear2(h)))
        return x + h


# =========================================================================
# 3. 单视图条件速度场网络 (Conditional Vector Field Network)
# =========================================================================

class ConditionalVectorField(nn.Module):
    """预测流匹配速度场 v_theta(x_t, t, c_cross)。"""

    def __init__(
        self,
        z_dim: int,
        condition_dim: int,
        hidden_dim: int = 256,
        time_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.time_embed = SinusoidalTimeEmbedding(time_dim)

        # 输入为当前流状态 x_t 与跨视图条件 c_cross 拼接
        self.input_proj = nn.Linear(z_dim + condition_dim, hidden_dim)

        # 堆叠残差块
        self.blocks = nn.ModuleList([
            ResidualVelocityBlock(hidden_dim, time_dim, dropout)
            for _ in range(num_layers)
        ])

        # 输出速度场维度与潜空间一致 [B, z_dim]
        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, z_dim),
        )

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        c_cross: torch.Tensor,
    ) -> torch.Tensor:
        t_emb = self.time_embed(t)
        # 拼接状态与跨模态互补条件
        context = torch.cat([x_t, c_cross], dim=-1)
        h = self.input_proj(context)
        for block in self.blocks:
            h = block(h, t_emb)
        return self.output_proj(h)

    def prepare_time_grid(self, times):
        """Project each integration time once, shared by all samples in a step.

        Do not detach: endpoint KL still differentiates through the time MLP
        and every block's time projection.
        """
        embedding = F.silu(self.time_embed(times))
        return [block.time_proj(embedding) for block in self.blocks]

    def forward_on_grid(self, x, condition, time_biases, step):
        h = self.input_proj(torch.cat([x, condition], dim=-1))
        for block, bias in zip(self.blocks, time_biases):
            h = block.forward_with_time(h, bias[step:step+1])
        return self.output_proj(h)


# =========================================================================
# 4. 几何先验驱动的少步欧拉 ODE 采样器 (Geometry-Prior ODE Solver)
# =========================================================================

class GeometryPriorODESolver:
    """从跨视图共识先验出发进行欧拉 ODE 数值积分。"""

    def __init__(self, num_steps: int = 10) -> None:
        if num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        self.num_steps = num_steps

    @torch.no_grad()
    def solve(
        self,
        vector_field: nn.Module,
        x_0: torch.Tensor,
        c_cross: torch.Tensor,
        t_start: float = 0.0,
        t_end: float = 1.0,
    ) -> torch.Tensor:
        """推理接口；与训练接口使用同一 Euler 更新，仅关闭计算图。"""
        return self.solve_differentiable(vector_field, x_0, c_cross, t_start, t_end)

    def solve_differentiable(
        self,
        vector_field: nn.Module,
        x_0: torch.Tensor,
        c_cross: torch.Tensor,
        t_start: float = 0.0,
        t_end: float = 1.0,
    ) -> torch.Tensor:
        """
        参数:
            vector_field: 当前视图的速度预测网络 v_theta
            x_0: 带噪流匹配起点 [B, z_dim]
            c_cross: 跨视图融合条件 [B, condition_dim]
        返回:
            x_1: 补全后的高保真潜在表征 [B, z_dim]
        """
        dt = (t_end - t_start) / self.num_steps
        x = x_0.clone()
        batch_size = x.shape[0]
        device = x.device

        if isinstance(vector_field, ConditionalVectorField):
            # Identical scalar time values to the generic Euler loop, without
            # recomputing the same time embedding B times at every step.
            times = x.new_tensor([t_start + i * dt for i in range(self.num_steps)])
            biases = vector_field.prepare_time_grid(times)
            for i in range(self.num_steps):
                x = x + dt * vector_field.forward_on_grid(x, c_cross, biases, i)
            return x

        for i in range(self.num_steps):
            t = t_start + i * dt
            t_tensor = torch.full((batch_size,), t, device=device, dtype=x.dtype)
            v_pred = vector_field(x, t_tensor, c_cross)
            x = x + dt * v_pred

        return x


# =========================================================================
# 5. 条件流匹配损失计算与训练引擎 (FlowMatchingManager)
# =========================================================================

class MultiViewCFMManager(nn.Module):
    """多视图条件流匹配动力学管理器与损失引擎。

    核心公式:
        x_0 = c_intra，其中 c_intra 为跨视图 consensus prior
        终点: x_1 = z^(v)   (目标模态编码器真实潜在表征)
        轨迹: x_t = (1 - t) * x_0 + t * x_1
        目标速度: u_t = x_1 - x_0
        损失: || v_theta(x_t, t, c_cross) - (x_1 - x_0) ||^2
    """

    def __init__(
        self,
        num_views: int,
        z_dim: int,
        condition_dim: int,
        hidden_dim: int = 256,
        time_dim: int = 64,
        num_layers: int = 4,
        dropout: float = 0.1,
        ode_steps: int = 10,
    ) -> None:
        super().__init__()
        if num_views < 1 or z_dim < 1 or condition_dim < 0:
            raise ValueError("num_views and z_dim must be positive; condition_dim cannot be negative")
        self.num_views = num_views
        self.z_dim = z_dim
        self.condition_dim = condition_dim
        self.ode_steps = ode_steps

        # 为各视图配备专属的速度场网络，避免模态同质化坍缩
        self.velocity_nets = nn.ModuleList([
            ConditionalVectorField(
                z_dim=z_dim,
                condition_dim=condition_dim,
                hidden_dim=hidden_dim,
                time_dim=time_dim,
                num_layers=num_layers,
                dropout=dropout,
            )
            for _ in range(num_views)
        ])

        self.solver = GeometryPriorODESolver(num_steps=ode_steps)

    def compute_view_cfm_loss(
        self,
        target_v: int,
        z_1: torch.Tensor,
        c_intra: torch.Tensor,
        c_cross: torch.Tensor,
        observed_mask: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, dict]:
        """计算目标视图 target_v 在可观测样本子集上的 CFM 速度场回归损失。

        参数:
            target_v: 当前学习的目标视图索引
            z_1: 真实潜在表征 [B, z_dim]
            c_intra: CFM 起点先验 [B, z_dim]；当前缓存实现为跨视图 consensus anchor
            c_cross: 跨视图条件 [B, condition_dim]
            observed_mask: 当前视图的二值有效掩码 [B] (1 为可见，0 为缺失)
            return_details: 同时返回本次实际采样起点对应的目标速度能量，不额外采样。
        """
        if not 0 <= target_v < self.num_views:
            raise IndexError(f"target_v must be in [0, {self.num_views}), got {target_v}")
        if z_1.ndim != 2 or z_1.shape[1] != self.z_dim:
            raise ValueError(f"z_1 must have shape [B, {self.z_dim}]")
        if c_intra.shape != z_1.shape:
            raise ValueError("c_intra must have the same shape as z_1")
        if (c_cross.ndim != 2 or c_cross.shape[0] != z_1.shape[0]
                or c_cross.shape[1] != self.condition_dim):
            raise ValueError(
                f"c_cross must have shape [B, {self.condition_dim}]"
            )
        if observed_mask.ndim != 1 or observed_mask.shape[0] != z_1.shape[0]:
            raise ValueError("observed_mask must have shape [B]")
        valid_idx = torch.where(observed_mask.to(device=z_1.device).bool())[0]
        if valid_idx.numel() == 0:
            loss = next(self.velocity_nets[target_v].parameters()).sum() * 0.0
            return (loss, {"target_velocity_energy": loss.detach()}) if return_details else loss

        # 仅针对目标视图实际存在的样本进行流匹配监督
        z_1_valid = z_1[valid_idx]
        x_0_valid = c_intra[valid_idx]
        c_cross_valid = c_cross[valid_idx]
        num_valid = valid_idx.shape[0]

        # 1. 均匀采样时间步 t ~ U[0, 1]
        t = torch.rand(num_valid, device=z_1.device)

        # 2. 配对样本的直线插值状态 x_t: (1 - t) * x_0 + t * x_1
        t_expand = t.unsqueeze(-1)
        x_t = (1.0 - t_expand) * x_0_valid + t_expand * z_1_valid

        # 3. 真实解析目标速度场: d(x_t)/dt = x_1 - x_0
        u_t_target = z_1_valid - x_0_valid

        # 4. 预测速度并计算均方误差损失
        v_pred = self.velocity_nets[target_v](x_t, t, c_cross_valid)
        loss = F.mse_loss(v_pred, u_t_target)

        if return_details:
            return loss, {"target_velocity_energy": u_t_target.detach().square().mean()}
        return loss

    def generate_endpoint(
        self, target_v: int, c_intra: torch.Tensor, condition: torch.Tensor,
    ) -> torch.Tensor:
        """训练辅助损失用的可微完整终点，不接收目标真值。

        临时关闭速度网络 Dropout 并保留 Autograd，最后恢复原模式。
        """
        if not 0 <= target_v < self.num_views:
            raise IndexError("invalid target view")
        if c_intra.ndim != 2 or c_intra.shape[1] != self.z_dim:
            raise ValueError("c_intra must have shape [B, z_dim]")
        if condition.shape != (len(c_intra), self.condition_dim):
            raise ValueError("condition must have shape [B, condition_dim]")
        if condition.device != c_intra.device or condition.dtype != c_intra.dtype:
            raise ValueError("prior and condition must share device and dtype")
        if not torch.isfinite(c_intra).all() or not torch.isfinite(condition).all():
            raise ValueError("prior and condition must be finite")
        vector_field = self.velocity_nets[target_v]
        modes = [(module, module.training) for module in vector_field.modules()]
        vector_field.eval()
        try:
            return self.solver.solve_differentiable(vector_field, c_intra, condition)
        finally:
            for module, was_training in modes:
                module.training = was_training

    @torch.no_grad()
    def impute_missing(
        self,
        target_v: int,
        c_intra: torch.Tensor,
        c_cross: torch.Tensor,
        missing_mask: torch.Tensor,
    ) -> torch.Tensor:
        """为目标视图 target_v 中缺失的样本执行几何先验引导的 ODE 积分补全。

        参数:
            target_v: 待补全的视图索引
            c_intra: 全局跨视图 consensus 先验 [B, z_dim]
            c_cross: 全局跨模态条件 [B, condition_dim]
            missing_mask: 缺失布尔张量 [B] (True 表示缺失需要填补)
        返回:
            imputed_z: 仅对缺失位置完成积分推演补全的表征 [num_missing, z_dim]，
                行顺序与 missing_mask 中的 True 位置一致。
        """
        if not 0 <= target_v < self.num_views:
            raise IndexError(f"target_v must be in [0, {self.num_views}), got {target_v}")
        if c_intra.ndim != 2 or c_intra.shape[1] != self.z_dim:
            raise ValueError(f"c_intra must have shape [B, {self.z_dim}]")
        if (c_cross.ndim != 2 or c_cross.shape[0] != c_intra.shape[0]
                or c_cross.shape[1] != self.condition_dim):
            raise ValueError(
                f"c_cross must have shape [B, {self.condition_dim}]"
            )
        if missing_mask.ndim != 1 or missing_mask.shape[0] != c_intra.shape[0]:
            raise ValueError("missing_mask must have shape [B]")
        missing_mask = missing_mask.to(device=c_intra.device).bool()
        missing_indices = torch.where(missing_mask)[0]
        if missing_indices.numel() == 0:
            return c_intra.new_empty((0, self.z_dim))

        x_0_miss = c_intra[missing_indices]
        c_cross_miss = c_cross[missing_indices]

        # 从共识先验出发求解 ODE 到补全终点
        vector_field = self.velocity_nets[target_v]
        was_training = vector_field.training
        vector_field.eval()
        try:
            imputed_miss = self.solver.solve(
                vector_field=vector_field,
                x_0=x_0_miss,
                c_cross=c_cross_miss,
                t_start=0.0,
                t_end=1.0,
            )
        finally:
            vector_field.train(was_training)
        return imputed_miss
