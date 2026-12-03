"""GeoFlow-IMVC 的传导式聚类评估。

流程：全量观测编码 -> 独立评估几何缓存 -> 缺失潜变量补全 ->
逐视图 L2 归一化并拼接 -> 全局 K-means -> ACC / NMI / ARI。

输入为 dataloader.create_dataloader 返回的完整数据集 DataLoader。
样本编号必须覆盖 [0, N)，允许 shuffle，但不允许丢弃或重复样本。
真实类别只用于最终指标，簇数由实验配置或 dataset.num_classes 指定。
评估默认构建几何缓存，冻结编码器时可复用训练缓存；结束后恢复模型模式
和随机数状态。模型应事先移动到同一设备，本模块不迁移模型参数。

调用示例：
    result = evaluate(
        autoencoder, condition_model, cfm_manager, eval_loader,
        num_clusters=dataset.num_classes,
        geometry_kwargs={"graph_backend": "auto", "graph_k": 15},
    )
    print(result["metrics"])
"""

from __future__ import annotations

from contextlib import contextmanager
import math
import random
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from torch.utils.data import DataLoader

from geometry_priors import GeometryPriorCache
from models import AutoEncoders, CrossViewCondition, MultiViewCFMManager, PrototypeSemanticFusion


__all__ = [
    "encode_full_dataset",
    "complete_consensus_latents",
    "complete_multiview_latents",
    "build_clustering_features",
    "compute_clustering_metrics",
    "evaluate_latent_clustering",
    "evaluate",
    "FrozenEvaluationData",
]

Device = Union[str, torch.device]


class FrozenEvaluationData:
    """Bind fixed encoding/geometry to the exact frozen encoder and dataset.

    No final Ccross or generated latents are cached: those depend on trainable
    parameters and are recomputed at each evaluation. Tensor versions catch
    ordinary parameter updates/load_state_dict after this object is created.
    """
    def __init__(self, autoencoder: AutoEncoders, dataset: Any,
                 cache: GeometryPriorCache, labels: torch.Tensor) -> None:
        if any(p.requires_grad for p in autoencoder.parameters()):
            raise ValueError("evaluation reuse requires a frozen autoencoder")
        if not cache.ready or cache.z_global is None or cache.observed_mask is None:
            raise ValueError("evaluation reuse requires a populated geometry cache")
        n = len(dataset)
        if labels.shape != (n,) or labels.dtype != torch.long:
            raise ValueError("cached labels must be a long tensor [N]")
        if cache.observed_mask.shape != (n, autoencoder.view_num):
            raise ValueError("cached dataset/encoder dimensions do not match")
        if any(z.shape != (n, autoencoder.z_dim) for z in cache.z_global):
            raise ValueError("cached latent dimensions do not match encoder")
        self.autoencoder, self.dataset, self.cache = autoencoder, dataset, cache
        self.labels = labels.detach().cpu().clone()
        self.signature = self._signature()
        self.refresh_count = cache.refresh_count
        self.validate(autoencoder, dataset)

    def _signature(self) -> tuple:
        return tuple((id(t), t._version, t.device, t.dtype)
                     for t in list(self.autoencoder.parameters()) + list(self.autoencoder.buffers()))

    def validate(self, autoencoder: AutoEncoders, dataset: Any) -> None:
        if (autoencoder is not self.autoencoder or dataset is not self.dataset
                or any(p.requires_grad for p in autoencoder.parameters())
                or self.signature != self._signature()):
            raise ValueError("frozen evaluation source changed; rebuild encoding and geometry")
        cache = self.cache
        if not cache.ready or cache.refresh_count != self.refresh_count or cache.z_global is None:
            raise ValueError("evaluation geometry was refreshed/cleared; rebuild evaluation data")
        mask = getattr(dataset, 'mask', None)
        labels = getattr(dataset, 'labels', None)
        if mask is None or not torch.equal(mask.detach().cpu().bool(), cache.observed_mask.cpu()):
            raise ValueError("cached observation mask does not match the dataset")
        if labels is None or not torch.equal(torch.as_tensor(labels).cpu(), self.labels):
            raise ValueError("cached labels do not match the dataset order")


@contextmanager
def _evaluation_mode(*models: torch.nn.Module) -> Iterator[None]:
    # 保存每个子模块的状态，兼容部分子模块原本处于 eval 的训练模型。
    modules = {module for model in models for module in model.modules()}
    states = {module: module.training for module in modules}
    try:
        for model in models:
            model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, was_training in states.items():
            module.training = was_training


@contextmanager
def _fixed_random_state(seed: int, dataloader: DataLoader) -> Iterator[None]:
    """隔离 Python、NumPy、Torch 以及 DataLoader 的显式 Generator。"""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    generators = {}
    for obj in (dataloader, dataloader.sampler,
                getattr(dataloader.batch_sampler, "sampler", None)):
        generator = getattr(obj, "generator", None)
        if isinstance(generator, torch.Generator):
            generators[id(generator)] = (generator, generator.get_state())
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            for generator, _ in generators.values():
                generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for generator, state in generators.values():
            generator.set_state(state)


def _model_device(model: torch.nn.Module, requested: Optional[Device] = None) -> torch.device:
    actual = next(model.parameters()).device
    device = actual if requested is None else torch.device(requested)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if actual != device or any(p.device != device for p in model.parameters()):
        raise ValueError("Move all model parameters to the requested device before evaluation")
    return device


def _validate_latents(
    z_list: Sequence[torch.Tensor], mask: torch.Tensor
) -> torch.Tensor:
    if len(z_list) == 0 or z_list[0].ndim != 2:
        raise ValueError("z_list must contain latent matrices [N, d]")
    n, d = z_list[0].shape
    if n == 0 or d == 0:
        raise ValueError("latent matrices must be non-empty")
    if any(z.shape != (n, d) for z in z_list):
        raise ValueError("all latent views must share shape [N, d]")
    if mask.shape != (n, len(z_list)) or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("mask must be a binary matrix [N, V]")
    if not mask.bool().any(dim=1).all():
        raise ValueError("each sample must have at least one observed view")
    if any(not torch.isfinite(z).all() for z in z_list):
        raise ValueError("latent matrices contain NaN or infinite values")
    return mask.detach().cpu().bool()


@torch.no_grad()
def encode_full_dataset(
    autoencoder: AutoEncoders,
    dataloader: DataLoader,
    device: Optional[Device] = None,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """按全局索引收集潜变量、观测 mask 和标签，全部存于 CPU。

    缺失输入和缺失潜变量严格置零；只运行编码器，不计算解码重构。
    输入 DataLoader 必须完整覆盖其 dataset，不能使用子集的原始编号。
    调用时自动暂设编码器为 eval，返回后恢复原模式。
    """
    n = len(dataloader.dataset)
    if n == 0 or dataloader.drop_last:
        raise ValueError("evaluation requires a non-empty full DataLoader with drop_last=False")
    device = _model_device(autoencoder, device)
    dtype = next(autoencoder.parameters()).dtype
    num_views = autoencoder.view_num
    z_global = [torch.zeros(n, autoencoder.z_dim, dtype=dtype) for _ in range(num_views)]
    mask_global = torch.zeros(n, num_views, dtype=torch.bool)
    labels_global = torch.empty(n, dtype=torch.long)
    seen = torch.zeros(n, dtype=torch.bool)
    with _evaluation_mode(autoencoder):
        for batch in dataloader:
            indices = batch["indices"].detach().cpu()
            if indices.ndim != 1 or indices.dtype != torch.long:
                raise ValueError("batch['indices'] must be a 1-D torch.long tensor")
            if (indices < 0).any() or (indices >= n).any():
                raise IndexError("global indices must lie in [0, len(dataset))")
            if indices.unique().numel() != indices.numel() or seen[indices].any():
                raise ValueError("evaluation DataLoader must not repeat samples")
            b = indices.numel()
            mask = batch["mask"].detach().cpu()
            if mask.shape != (b, num_views) or not ((mask == 0) | (mask == 1)).all():
                raise ValueError("batch['mask'] must be a binary matrix [B, V]")
            mask = mask.bool()
            if not mask.any(dim=1).all():
                raise ValueError("each sample must have at least one observed view")
            views = batch["views"]
            if len(views) != num_views:
                raise ValueError("DataLoader and autoencoder must have the same number of views")
            labels = batch["labels"].detach().cpu()
            if labels.shape != (b,) or labels.dtype != torch.long:
                raise ValueError("batch['labels'] must be a 1-D torch.long tensor")
            for v, x in enumerate(views):
                if x.ndim != 2 or x.shape[0] != b:
                    raise ValueError("each batch view must have shape [B, D_v]")
                valid = mask[:, v:v + 1].to(device)
                x = x.to(device=device, dtype=dtype)
                x = torch.where(valid, x, torch.zeros_like(x))
                if not torch.isfinite(x).all():
                    raise ValueError("observed input features must be finite")
                z = autoencoder.encoders[v](x)
                z = torch.where(valid, z, torch.zeros_like(z))
                if not torch.isfinite(z).all():
                    raise ValueError("encoder produced non-finite latent features")
                z_global[v][indices] = z.cpu()
            mask_global[indices] = mask
            labels_global[indices] = labels
            seen[indices] = True
    if not seen.all():
        raise ValueError("evaluation DataLoader did not cover every dataset sample")
    dataset_mask = getattr(dataloader.dataset, "mask", None)
    if dataset_mask is not None and not torch.equal(mask_global, dataset_mask.detach().cpu()):
        raise ValueError("DataLoader mask differs from the fixed dataset mask")
    return z_global, mask_global, labels_global


@torch.no_grad()
def complete_consensus_latents(
    z_list: Sequence[torch.Tensor],
    mask: torch.Tensor,
    cache: GeometryPriorCache,
) -> List[torch.Tensor]:
    """直接用共识锚点补全缺失潜变量；保留观测行，不加噪声、不运行 CFM。

    cache 必须由相同全局样本顺序的 z_list 和 mask 构建。
    返回独立的 CPU 张量，不修改输入潜变量、mask 或几何缓存。
    """
    observed = _validate_latents(z_list, mask)
    n, d = z_list[0].shape
    if not cache.ready or cache.c_intra is None:
        raise RuntimeError("refresh the geometry cache before consensus imputation")
    if cache.c_intra.shape != (len(z_list), n, d):
        raise ValueError("cache shape does not match the global latent matrices")
    completed = []
    for v, z in enumerate(z_list):
        latent = z.detach().cpu().clone()
        missing = ~observed[:, v]
        prior = cache.c_intra[v].detach().cpu()[missing].to(dtype=latent.dtype)
        if not torch.isfinite(prior).all():
            raise ValueError(f"view {v} consensus prior contains non-finite values")
        latent[missing] = prior
        completed.append(latent)
    return completed


@torch.no_grad()
def complete_multiview_latents(
    z_list: Sequence[torch.Tensor],
    mask: torch.Tensor,
    cache: GeometryPriorCache,
    condition_model: CrossViewCondition,
    cfm_manager: MultiViewCFMManager,
    batch_size: int = 256,
    device: Optional[Device] = None,
    semantic_model: Optional[PrototypeSemanticFusion] = None,
) -> List[torch.Tensor]:
    """Complete missing latent rows from consensus priors with conditional flow matching."""
    observed = _validate_latents(z_list, mask)
    n, d = z_list[0].shape
    num_views = len(z_list)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not cache.ready or cache.c_intra is None:
        raise RuntimeError("refresh the geometry cache before imputation")
    if cache.c_intra.shape != (num_views, n, d):
        raise ValueError("cache shape does not match the global latent matrices")
    if (condition_model.num_views != num_views or condition_model.latent_dim != d
            or cfm_manager.num_views != num_views or cfm_manager.z_dim != d
            or condition_model.out_dim != cfm_manager.condition_dim):
        raise ValueError("condition model, CFM manager and latent dimensions do not match")
    device = _model_device(condition_model, device)
    _model_device(cfm_manager, device)
    dtype = next(condition_model.parameters()).dtype
    if semantic_model is None:
        raise ValueError("the trained prototype fusion model is required for completion")
    _model_device(semantic_model, device)
    if (semantic_model.num_views != num_views or semantic_model.latent_dim != d
            or semantic_model.condition_dim != cfm_manager.condition_dim
            or semantic_model.prototypes.dtype != dtype
            or not semantic_model.initialized.item()):
        raise ValueError("prototype fusion model does not match the completion model")
    if next(cfm_manager.parameters()).dtype != dtype:
        raise ValueError("condition model and CFM manager must share dtype")

    original = [z.detach().cpu() for z in z_list]
    prefilled = complete_consensus_latents(original, observed, cache)
    completed = [z.clone() for z in original]
    models = (condition_model, cfm_manager, semantic_model)
    with _evaluation_mode(*models):
        for v in range(num_views):
            if observed[:, v].all():
                continue
            for start in range(0, n, batch_size):
                stop = min(start + batch_size, n)
                missing = ~observed[start:stop, v]
                if not missing.any():
                    continue
                indices = torch.arange(start, stop, dtype=torch.long)
                z_batch = [z[start:stop].to(device=device, dtype=dtype) for z in original]
                mask_batch = observed[start:stop].to(device)
                fills = [z[start:stop].to(device=device, dtype=dtype) for z in prefilled]
                c_intra, _ = cache.get_batch(indices, v, device=device)
                c_cross = condition_model(z_batch, mask_batch, v, prefilled_list=fills)
                c_fuse = semantic_model(c_cross, c_intra.to(dtype=dtype), v)
                imputed = cfm_manager.impute_missing(
                    target_v=v,
                    c_intra=c_intra.to(dtype=dtype),
                    c_cross=c_fuse,
                    missing_mask=missing.to(device),
                )
                if not torch.isfinite(imputed).all():
                    raise ValueError(f"view {v} imputation produced non-finite values")
                completed[v][indices[missing]] = imputed.cpu().to(completed[v].dtype)
    return completed


@torch.no_grad()
def build_clustering_features(completed: Sequence[torch.Tensor]) -> np.ndarray:
    """各视图分别 L2 归一化并拼接，返回全局 float32 特征 [N, V*d]。"""
    if len(completed) == 0 or completed[0].ndim != 2:
        raise ValueError("completed must contain latent matrices [N, d]")
    n = completed[0].shape[0]
    normalized = []
    for z in completed:
        if z.ndim != 2 or z.shape[0] != n or n == 0 or z.shape[1] == 0:
            raise ValueError("all completed views must have non-empty aligned samples")
        if not torch.isfinite(z).all():
            raise ValueError("completed latent matrices must be finite")
        normalized.append(F.normalize(z.detach().cpu().float(), dim=1, eps=1e-12))
    return np.ascontiguousarray(torch.cat(normalized, dim=1).numpy())


def _label_array(labels: Union[np.ndarray, torch.Tensor], name: str) -> np.ndarray:
    if isinstance(labels, torch.Tensor):
        labels = labels.detach().cpu().numpy()
    values = np.asarray(labels)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D label array")
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite numeric labels")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name} must contain integer labels")
    return values


def compute_clustering_metrics(
    labels: Union[np.ndarray, torch.Tensor],
    predictions: Union[np.ndarray, torch.Tensor],
) -> Dict[str, float]:
    """返回 [0, 1] 的 ACC/NMI 及 [-1, 1] 的 ARI。

    ACC 使用匈牙利算法对齐簇编号，支持不连续、负数类别编号和
    预测簇数与真实类别数不同的情形。NMI/ARI 直接使用原始分组。
    """
    truth = _label_array(labels, "labels")
    predicted = _label_array(predictions, "predictions")
    if truth.shape != predicted.shape:
        raise ValueError("labels and predictions must have the same shape")
    true_values, true_ids = np.unique(truth, return_inverse=True)
    pred_values, pred_ids = np.unique(predicted, return_inverse=True)
    counts = np.zeros((true_values.size, pred_values.size), dtype=np.int64)
    np.add.at(counts, (true_ids, pred_ids), 1)
    rows, cols = linear_sum_assignment(-counts)
    return {
        "ACC": float(counts[rows, cols].sum() / truth.size),
        "NMI": float(normalized_mutual_info_score(truth, predicted, average_method="arithmetic")),
        "ARI": float(adjusted_rand_score(truth, predicted)),
    }


@torch.no_grad()
def evaluate_latent_clustering(
    latents: Sequence[torch.Tensor],
    labels: Union[np.ndarray, torch.Tensor],
    num_clusters: int,
    seed: int = 42,
    kmeans_n_init: int = 20,
) -> Dict[str, Any]:
    """对已准备好的潜特征统一执行逐视图 L2 归一化、拼接和 K-means。

    零填充、直接共识补全和 CFM 补全共享此流程。类别只用于指标，
    num_clusters 必须显式指定；K-means 使用独立的随机种子。
    """
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if not isinstance(kmeans_n_init, int) or kmeans_n_init < 1:
        raise ValueError("kmeans_n_init must be a positive integer")
    features = build_clustering_features(latents)
    truth = _label_array(labels, "labels")
    if truth.shape != (features.shape[0],):
        raise ValueError("labels must match the number of latent samples")
    if (not isinstance(num_clusters, (int, np.integer))
            or not 1 <= num_clusters <= features.shape[0]):
        raise ValueError("num_clusters must be an integer between 1 and num_samples")
    predictions = KMeans(
        n_clusters=int(num_clusters), n_init=kmeans_n_init, random_state=seed
    ).fit_predict(features)
    result: Dict[str, Any] = {
        "metrics": compute_clustering_metrics(truth, predictions),
        "predicted_labels": predictions,
        "labels": truth.copy(),
        "num_samples": features.shape[0],
        "num_views": len(latents),
        "num_clusters": int(num_clusters),
        "seed": seed,
    }
    return result


@torch.no_grad()
def evaluate(
    autoencoder: AutoEncoders,
    condition_model: CrossViewCondition,
    cfm_manager: MultiViewCFMManager,
    dataloader: DataLoader,
    num_clusters: Optional[int] = None,
    batch_size: int = 256,
    device: Optional[Device] = None,
    seed: int = 42,
    geometry_kwargs: Optional[Dict[str, Any]] = None,
    kmeans_n_init: int = 20,
    frozen_data: Optional[FrozenEvaluationData] = None,
    semantic_model: Optional[PrototypeSemanticFusion] = None,
) -> Dict[str, Any]:
    """Encode, geometrically prefill, flow-complete, and cluster the full dataset."""
    if not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if num_clusters is None:
        num_clusters = getattr(dataloader.dataset, "num_classes", None)
    if (not isinstance(num_clusters, (int, np.integer))
            or not 1 <= num_clusters <= len(dataloader.dataset)):
        raise ValueError("num_clusters must be between 1 and len(dataset)")
    if not isinstance(kmeans_n_init, int) or kmeans_n_init < 1:
        raise ValueError("kmeans_n_init must be positive")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if semantic_model is None:
        raise ValueError("the trained prototype fusion model is required for evaluation")

    device = _model_device(autoencoder, device)
    _model_device(condition_model, device)
    _model_device(cfm_manager, device)
    _model_device(semantic_model, device)
    cache_config = dict(geometry_kwargs or {})
    cache_config.setdefault("cache_device", "cpu")
    with _fixed_random_state(seed, dataloader), _evaluation_mode(
        autoencoder, condition_model, cfm_manager, semantic_model
    ):
        if frozen_data is None:
            z_global, mask, labels = encode_full_dataset(autoencoder, dataloader, device)
            cache = GeometryPriorCache(**cache_config)
            cache.refresh(z_global, mask)
        else:
            frozen_data.validate(autoencoder, dataloader.dataset)
            cache = frozen_data.cache
            for name, value in cache_config.items():
                cached_value = getattr(cache, name)
                if name == "cache_device":
                    value = torch.device(value)
                if cached_value != value:
                    raise ValueError(f"cached geometry setting {name} does not match evaluation")
            z_global, mask, labels = cache.z_global, cache.observed_mask, frozen_data.labels
        completed = complete_multiview_latents(
            z_global, mask, cache, condition_model, cfm_manager,
            batch_size=batch_size, device=device,
            semantic_model=semantic_model,
        )
        result = evaluate_latent_clustering(
            completed, labels, int(num_clusters), seed=seed,
            kmeans_n_init=kmeans_n_init,
        )
        result["imputed_counts"] = (~mask).sum(dim=0).tolist()
    return result
