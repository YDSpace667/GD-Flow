"""Geometry priors for GeoFlow-IMVC.

This module builds sparse per-view neighbourhoods and uses their uniformly
weighted cross-view evidence to create coarse latent completion anchors.
Observation masks remain explicit, so a missing feature is never treated as
a valid neighbour.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F


Tensor = torch.Tensor


@dataclass
class SparseKNNGraph:
    """Sparse kNN graph kept as fixed-width neighbour lists.

    ``neighbor_indices`` and ``neighbor_weights`` have shape ``[N, K]``.
    ``-1`` indices and zero weights are padding and never represent an edge.
    The representation avoids materialising a dense ``[N, N]`` matrix.
    """

    neighbor_indices: Tensor
    neighbor_weights: Tensor
    observed_mask: Tensor

    def __post_init__(self) -> None:
        if self.neighbor_indices.ndim != 2:
            raise ValueError("neighbor_indices must have shape [N, K]")
        if self.neighbor_weights.shape != self.neighbor_indices.shape:
            raise ValueError("neighbor_weights must have the same shape as neighbor_indices")
        if self.neighbor_indices.dtype != torch.long:
            raise TypeError("neighbor_indices must use torch.long dtype")
        if self.neighbor_indices.device != self.neighbor_weights.device:
            raise ValueError("neighbor_indices and neighbor_weights must be on the same device")
        if self.observed_mask.ndim != 1 or self.observed_mask.shape[0] != self.num_nodes:
            raise ValueError("observed_mask must have shape [N]")
        if self.observed_mask.device != self.neighbor_indices.device:
            raise ValueError("observed_mask and neighbour tensors must be on the same device")
        if (self.neighbor_indices < -1).any() or (
            self.neighbor_indices >= self.num_nodes
        ).any():
            raise ValueError("neighbor_indices must be -1 padding or valid node indices")
        if not torch.isfinite(self.neighbor_weights.float()).all():
            raise ValueError("neighbor_weights must be finite")
        if (self.neighbor_weights < 0).any():
            raise ValueError("neighbor_weights must be non-negative")

    @property
    def num_nodes(self) -> int:
        return int(self.neighbor_indices.shape[0])

    @property
    def k(self) -> int:
        return int(self.neighbor_indices.shape[1])

    def to(self, device: Union[str, torch.device], dtype: Optional[torch.dtype] = None) -> "SparseKNNGraph":
        return SparseKNNGraph(
            self.neighbor_indices.to(device=device),
            self.neighbor_weights.to(device=device, dtype=dtype or self.neighbor_weights.dtype),
            self.observed_mask.to(device=device),
        )

    def sparse_adjacency(self, symmetric: bool = True) -> Tensor:
        """Convert the neighbour lists to a coalesced sparse COO adjacency."""
        indices = self.neighbor_indices
        weights = self.neighbor_weights
        valid = (indices >= 0) & (weights > 0)
        rows = torch.arange(self.num_nodes, device=indices.device)[:, None].expand_as(indices)
        rows = rows[valid]
        cols = indices[valid]
        vals = weights[valid]
        if symmetric and vals.numel():
            rows, cols = torch.cat((rows, cols)), torch.cat((cols, rows))
            vals = torch.cat((vals, vals))
        if vals.numel() == 0:
            return torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.long, device=indices.device),
                torch.empty((0,), dtype=weights.dtype, device=weights.device),
                size=(self.num_nodes, self.num_nodes),
                device=weights.device,
            ).coalesce()
        return torch.sparse_coo_tensor(
            torch.stack((rows, cols)), vals,
            size=(self.num_nodes, self.num_nodes),
            device=weights.device,
        ).coalesce()


def _check_features(features: Tensor, name: str = "features") -> None:
    if features.ndim != 2:
        raise ValueError(f"{name} must have shape [N, D], got {tuple(features.shape)}")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(f"{name} must have non-empty sample and feature dimensions")
    if not torch.isfinite(features).all():
        raise ValueError(f"{name} contains NaN or infinite values")


def _check_mask(mask: Tensor, n: int, num_views: Optional[int] = None) -> Tensor:
    if mask.ndim != 2 or mask.shape[0] != n:
        raise ValueError(f"mask must have shape [{n}, V], got {tuple(mask.shape)}")
    if num_views is not None and mask.shape[1] != num_views:
        raise ValueError(f"mask must have {num_views} views, got {mask.shape[1]}")
    if not torch.isfinite(mask.float()).all():
        raise ValueError("mask contains NaN or infinite values")
    return mask.bool()


def pairwise_similarity(features: Tensor, zero_diagonal: bool = True) -> Tensor:
    """Compute non-negative cosine similarities in [0,1]."""
    _check_features(features)
    normalized = F.normalize(features, dim=1, eps=1e-12)
    similarity = ((normalized @ normalized.t()).add(1.0).mul(0.5)).clamp_min(0.0)
    if zero_diagonal:
        similarity.fill_diagonal_(0.0)
    return similarity


def _cross_similarity(query: Tensor, reference: Tensor) -> Tensor:
    """Compute rectangular cosine similarities in [0,1]."""
    _check_features(query, "query")
    _check_features(reference, "reference")
    if query.shape[1] != reference.shape[1]:
        raise ValueError("query and reference must have the same feature dimension")
    query_normalized = F.normalize(query, dim=1, eps=1e-12)
    reference_normalized = F.normalize(reference, dim=1, eps=1e-12)
    return ((query_normalized @ reference_normalized.t()).add(1.0).mul(0.5)).clamp_min(0.0)


@torch.no_grad()
def build_sparse_knn_graph(
    features: Tensor,
    observed_mask: Optional[Tensor] = None,
    k: int = 20,
    chunk_size: int = 1024,
    backend: str = "auto",
    hnsw_m: int = 32,
    hnsw_ef_search: int = 64,
) -> SparseKNNGraph:
    """Build a memory-bounded sparse kNN graph.

    ``backend='auto'`` uses FAISS HNSW when available and falls back to exact
    chunked search. Both paths store only ``O(N*K)`` edges; the fallback never
    creates a dense ``[N,N]`` matrix. FAISS is optional.
    """
    _check_features(features)
    if k < 1 or chunk_size < 1:
        raise ValueError("k and chunk_size must be positive")
    if backend not in {"auto", "faiss", "chunked"}:
        raise ValueError("backend must be 'auto', 'faiss' or 'chunked'")
    if hnsw_m < 1 or hnsw_ef_search < 1:
        raise ValueError("hnsw_m and hnsw_ef_search must be positive")
    n, dim = features.shape
    if observed_mask is None:
        observed = torch.ones(n, dtype=torch.bool, device=features.device)
    else:
        if observed_mask.ndim != 1 or observed_mask.shape[0] != n:
            raise ValueError("observed_mask must have shape [N]")
        observed = observed_mask.to(device=features.device).bool()
    observed_indices = torch.where(observed)[0]
    k_eff = min(k, max(0, int(observed_indices.numel()) - 1))
    out_indices = torch.full((n, k), -1, dtype=torch.long, device=features.device)
    out_weights = torch.zeros((n, k), dtype=features.dtype, device=features.device)
    if k_eff == 0:
        return SparseKNNGraph(out_indices, out_weights, observed)

    backend_used = backend
    if backend in {"auto", "faiss"}:
        try:
            import faiss  # type: ignore
            import numpy as np

            data = features[observed_indices].detach().float().cpu().numpy()
            faiss.normalize_L2(data)
            index = faiss.IndexHNSWFlat(dim, hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = max(hnsw_ef_search, k_eff + 1)
            index.add(data)
            raw_values, raw_indices = index.search(data, min(k_eff + 1, data.shape[0]))
            raw_values = (raw_values + 1.0) * 0.5
            # Remove self and keep exactly k_eff valid neighbours per observed row.
            local_rows = []
            local_weights = []
            for row in range(data.shape[0]):
                chosen_i, chosen_w = [], []
                for col, weight in zip(raw_indices[row], raw_values[row]):
                    if col < 0 or col == row or not np.isfinite(weight):
                        continue
                    chosen_i.append(int(col))
                    chosen_w.append(float(max(weight, 0.0)))
                    if len(chosen_i) == k_eff:
                        break
                local_rows.append(chosen_i)
                local_weights.append(chosen_w)
            for local_row, (chosen_i, chosen_w) in enumerate(zip(local_rows, local_weights)):
                count = len(chosen_i)
                if count:
                    row = int(observed_indices[local_row])
                    out_indices[row, :count] = observed_indices[torch.tensor(chosen_i, device=features.device)]
                    out_weights[row, :count] = torch.as_tensor(
                        chosen_w, device=features.device, dtype=features.dtype
                    )
            return SparseKNNGraph(out_indices, out_weights, observed)
        except (ImportError, ModuleNotFoundError):
            if backend == "faiss":
                raise
            backend_used = "chunked"
        except Exception:
            if backend == "faiss":
                raise
            backend_used = "chunked"

    if backend_used != "chunked":
        backend_used = "chunked"
    reference = features[observed_indices]
    for start in range(0, reference.shape[0], chunk_size):
        stop = min(start + chunk_size, reference.shape[0])
        block = _cross_similarity(reference[start:stop], reference)
        row_ids = torch.arange(start, stop, device=features.device)
        block[torch.arange(stop - start, device=features.device), row_ids] = 0.0
        values, local_neighbors = torch.topk(block, k=k_eff, dim=1)
        global_rows = observed_indices[start:stop]
        out_indices[global_rows, :k_eff] = observed_indices[local_neighbors]
        out_weights[global_rows, :k_eff] = values.to(out_weights.dtype)
    return SparseKNNGraph(out_indices, out_weights, observed)


def _uniform_auxiliary_weights(sample_mask: Tensor, target_v: int) -> Tensor:
    """Normalize weights uniformly over observed auxiliary views."""
    mask = _check_mask(sample_mask, sample_mask.shape[0])
    if not 0 <= target_v < mask.shape[1]:
        raise IndexError("target_v is outside the observation mask")
    valid = mask.clone()
    valid[:, target_v] = False
    weights = valid.to(torch.float32)
    return weights / weights.sum(1, keepdim=True).clamp_min(1)


@dataclass
class ConsensusResult:
    """Result of consensus neighbour retrieval for one target view."""

    neighbors: Tensor
    weights: Tensor
    anchors: Tensor
    confidence: Tensor


class ConsensusNeighborhoodRetriever:
    """Retrieve cross-view consensus neighbours and target-view anchors."""

    def __init__(
        self,
        k: int = 10,
    ) -> None:
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k

    @torch.no_grad()
    def retrieve(
        self,
        z_list: Sequence[Tensor],
        mask: Tensor,
        target_v: int,
        similarity_matrices: Optional[Sequence[Tensor]] = None,
        sparse_graphs: Optional[Sequence[SparseKNNGraph]] = None,
    ) -> ConsensusResult:
        """Return neighbour indices, normalized weights, anchors and confidence.

        ``z_list`` must contain masked latent tensors ``[N,d]``. Candidate
        neighbours are restricted to samples observed in both the auxiliary
        view and the target view. For an empty candidate set, anchors fall back
        to the mean of observed target latents (or zeros when none exist).
        """
        if not z_list:
            raise ValueError("z_list must contain at least one view")
        n, d = z_list[0].shape
        for index, z in enumerate(z_list):
            _check_features(z, f"z_list[{index}]")
            if z.shape != (n, d):
                raise ValueError("all latent views must have the same [N,d] shape")
            if z.device != z_list[0].device:
                raise ValueError("all latent views must be on the same device")
        mask = _check_mask(mask, n, len(z_list)).to(device=z_list[0].device)
        if not 0 <= target_v < len(z_list):
            raise IndexError("target_v is outside z_list")
        if sparse_graphs is not None:
            return self.retrieve_sparse(z_list, mask, target_v, sparse_graphs)
        if similarity_matrices is None:
            similarity_matrices = [pairwise_similarity(z) for z in z_list]
        if len(similarity_matrices) != len(z_list):
            raise ValueError("similarity_matrices must have one matrix per view")
        for sim in similarity_matrices:
            if sim.shape != (n, n):
                raise ValueError("each similarity matrix must have shape [N,N]")
            if sim.device != z_list[0].device:
                raise ValueError("similarity matrices and latent views must use the same device")
            if not torch.isfinite(sim).all():
                raise ValueError("similarity matrices must contain only finite values")

        compatibility = _uniform_auxiliary_weights(mask, target_v).to(
            device=z_list[0].device, dtype=z_list[0].dtype)

        neighbors = torch.full((n, self.k), -1, dtype=torch.long, device=z_list[0].device)
        weights = torch.zeros((n, self.k), dtype=z_list[0].dtype, device=z_list[0].device)
        anchors = torch.zeros((n, d), dtype=z_list[0].dtype, device=z_list[0].device)
        confidence = torch.zeros(n, dtype=z_list[0].dtype, device=z_list[0].device)
        target_observed = mask[:, target_v]
        target_latent = z_list[target_v]
        observed_target = torch.where(target_observed)[0]
        fallback = target_latent[observed_target].mean(0) if observed_target.numel() else torch.zeros(d, device=z_list[0].device, dtype=z_list[0].dtype)
        target_sum = target_latent[observed_target].sum(0)

        for i in range(n):
            aux = torch.where(mask[i])[0]
            aux = aux[aux != target_v]
            candidate_scores = torch.zeros(n, device=z_list[0].device, dtype=z_list[0].dtype)
            for u in aux.tolist():
                candidate_mask = mask[:, u] & target_observed
                if target_observed[i]:
                    candidate_mask[i] = False
                score = similarity_matrices[u][i].to(candidate_scores.dtype).clamp_min(0.0)
                candidate_scores += (
                    compatibility[i, u]
                    * score
                    * candidate_mask.to(score.dtype)
                )
            valid_candidates = torch.where(candidate_scores > 0)[0]
            if valid_candidates.numel():
                order = torch.argsort(candidate_scores[valid_candidates], descending=True)
                selected = valid_candidates[order[: self.k]]
                selected_weights = candidate_scores[selected]
                total = selected_weights.sum()
                normalized = selected_weights / total.clamp_min(torch.finfo(weights.dtype).eps)
                count = selected.numel()
                neighbors[i, :count] = selected
                weights[i, :count] = normalized
                anchors[i] = normalized @ target_latent[selected]
                confidence[i] = total
            else:
                count = observed_target.numel() - int(target_observed[i])
                anchors[i] = ((target_sum - target_latent[i]) / count if target_observed[i] and count > 0
                              else (torch.zeros_like(fallback) if target_observed[i] else fallback))
        return ConsensusResult(neighbors, weights, anchors, confidence)

    @torch.no_grad()
    def retrieve_sparse(
        self,
        z_list: Sequence[Tensor],
        mask: Tensor,
        target_v: int,
        sparse_graphs: Sequence[SparseKNNGraph],
        query_indices: Optional[Tensor] = None,
        query_mask: Optional[Tensor] = None,
    ) -> ConsensusResult:
        """Retrieve consensus neighbours from sparse per-view kNN lists.

        For each sample, only the union of its stored kNN candidates in the
        available auxiliary views is scored. This changes the global search
        from ``O(N^2)`` candidate comparisons to ``O(N*V*K)`` while preserving
        the target-view and missing-view validity rules.

        query_indices optionally selects global rows; query_mask selects their
        allowed query views. Donor validity always uses the original mask.
        """
        if not z_list:
            raise ValueError("z_list must contain at least one view")
        n, d = z_list[0].shape
        if len(sparse_graphs) != len(z_list):
            raise ValueError("sparse_graphs must have one graph per view")
        for view, graph in zip(z_list, sparse_graphs):
            if view.shape != (n, d) or graph.num_nodes != n:
                raise ValueError("latent views and sparse graphs must share the same [N,d] samples")
            if view.device != z_list[0].device:
                raise ValueError("all latent views must be on the same device")
            if graph.neighbor_indices.device != z_list[0].device:
                raise ValueError("sparse graphs and latent views must use the same device")
        mask = _check_mask(mask, n, len(z_list)).to(device=z_list[0].device)
        if not 0 <= target_v < len(z_list):
            raise IndexError("target_v is outside z_list")
        indices = (torch.arange(n, device=mask.device) if query_indices is None
                   else query_indices.to(device=mask.device, dtype=torch.long))
        if indices.ndim != 1 or (indices.numel() and ((indices < 0) | (indices >= n)).any()):
            raise IndexError("query_indices contain invalid sample indices")
        qmask = mask[indices] if query_mask is None else query_mask.to(mask.device)
        qmask = _check_mask(qmask, len(indices), len(z_list))
        if (qmask & ~mask[indices]).any():
            raise ValueError("query_mask cannot expose originally missing views")
        compatibility = _uniform_auxiliary_weights(qmask, target_v).to(
            device=z_list[0].device, dtype=z_list[0].dtype)

        neighbors = torch.full((len(indices), self.k), -1, dtype=torch.long, device=z_list[0].device)
        weights = torch.zeros((len(indices), self.k), dtype=z_list[0].dtype, device=z_list[0].device)
        anchors = torch.zeros((len(indices), d), dtype=z_list[0].dtype, device=z_list[0].device)
        confidence = torch.zeros(len(indices), dtype=z_list[0].dtype, device=z_list[0].device)
        target_observed = mask[:, target_v]
        target_latent = z_list[target_v]
        observed_target = torch.where(target_observed)[0]
        fallback = (
            target_latent[observed_target].mean(0)
            if observed_target.numel()
            else torch.zeros(d, device=z_list[0].device, dtype=z_list[0].dtype)
        )
        target_sum = target_latent[observed_target].sum(0)

        for row, i in enumerate(indices.tolist()):
            candidate_indices_list = []
            candidate_values_list = []
            aux = torch.where(qmask[row])[0]
            aux = aux[aux != target_v]
            for u in aux.tolist():
                candidate_idx = sparse_graphs[u].neighbor_indices[i]
                candidate_weight = sparse_graphs[u].neighbor_weights[i].to(z_list[0].dtype)
                valid = candidate_idx >= 0
                if valid.any():
                    candidate_idx = candidate_idx[valid]
                    candidate_weight = candidate_weight[valid]
                    valid_target = target_observed[candidate_idx] & mask[candidate_idx, u]
                    if target_observed[i]:
                        valid_target = valid_target & (candidate_idx != i)
                    if valid_target.any():
                        candidate_indices_list.append(candidate_idx[valid_target])
                        candidate_values_list.append(
                            compatibility[row, u] * candidate_weight[valid_target]
                        )
            if candidate_indices_list:
                all_indices = torch.cat(candidate_indices_list)
                all_values = torch.cat(candidate_values_list)
                unique_indices, inverse = torch.unique(all_indices, sorted=False, return_inverse=True)
                candidate_scores = torch.zeros(
                    unique_indices.numel(), device=z_list[0].device, dtype=z_list[0].dtype
                )
                candidate_scores.index_add_(0, inverse, all_values)
                positive = candidate_scores > 0
                unique_indices = unique_indices[positive]
                candidate_scores = candidate_scores[positive]
            else:
                unique_indices = torch.empty(0, dtype=torch.long, device=z_list[0].device)
                candidate_scores = torch.empty(0, dtype=z_list[0].dtype, device=z_list[0].device)
            if unique_indices.numel():
                count = min(self.k, unique_indices.numel())
                selected_weights, selected_positions = torch.topk(candidate_scores, k=count)
                selected = unique_indices[selected_positions]
                normalized = selected_weights / selected_weights.sum().clamp_min(
                    torch.finfo(weights.dtype).eps
                )
                count = selected.numel()
                neighbors[row, :count] = selected
                weights[row, :count] = normalized
                anchors[row] = normalized @ target_latent[selected]
                confidence[row] = selected_weights.sum()
            else:
                # A supervised query may itself be an observed target. Its
                # leave-one-out prior must not contain its truth via the mean.
                if target_observed[i]:
                    count = observed_target.numel() - 1
                    anchors[row] = ((target_sum - target_latent[i]) / count
                                    if count > 0 else torch.zeros_like(fallback))
                else:
                    anchors[row] = fallback
        return ConsensusResult(neighbors, weights, anchors, confidence)


class GeometryPriorCache:
    """Cache sparse per-view neighborhoods and cross-view consensus priors."""

    def __init__(
        self,
        k_neighbors: int = 15,
        graph_k: int = 15,
        graph_chunk_size: int = 1024,
        graph_backend: str = "auto",
        cache_device: Union[str, torch.device] = "cpu",
    ) -> None:
        if k_neighbors < 1 or graph_k < 1:
            raise ValueError("k_neighbors and graph_k must be positive")
        if graph_chunk_size < 1:
            raise ValueError("graph_chunk_size must be positive")
        self.k_neighbors = k_neighbors
        self.graph_k = graph_k
        self.graph_chunk_size = graph_chunk_size
        self.graph_backend = graph_backend
        self.cache_device = torch.device(cache_device)
        self.c_intra: Optional[Tensor] = None
        self.confidence: Optional[Tensor] = None
        self.graphs: Optional[List[SparseKNNGraph]] = None
        self.z_global: Optional[List[Tensor]] = None
        self.observed_mask: Optional[Tensor] = None
        self.condition_priors: Optional[dict] = None
        self.refresh_count = 0

    @property
    def ready(self) -> bool:
        return self.c_intra is not None

    @torch.no_grad()
    def refresh(self, z_list: Sequence[Tensor], mask: Tensor) -> "GeometryPriorCache":
        """Build sparse graphs and consensus anchors for a fixed encoded dataset."""
        if not z_list:
            raise ValueError("z_list must contain at least one view")
        n, latent_dim = z_list[0].shape
        for index, z in enumerate(z_list):
            _check_features(z, f"z_list[{index}]")
            if z.shape != (n, latent_dim):
                raise ValueError("all latent views must share shape [N, latent_dim]")
        mask_work = _check_mask(mask, n, len(z_list)).to(device=z_list[0].device)
        z_work = [z.detach() for z in z_list]
        graphs = [
            build_sparse_knn_graph(
                z_work[v], mask_work[:, v], k=self.graph_k,
                chunk_size=self.graph_chunk_size,
                backend=self.graph_backend,
            )
            for v in range(len(z_work))
        ]
        retriever = ConsensusNeighborhoodRetriever(k=self.k_neighbors)
        consensus = [
            retriever.retrieve(z_work, mask_work, target_v, sparse_graphs=graphs)
            for target_v in range(len(z_work))
        ]
        self.c_intra = torch.stack([item.anchors for item in consensus]).detach().to(self.cache_device)
        self.confidence = torch.stack([item.confidence for item in consensus]).detach().to(self.cache_device)
        self.graphs = [graph.to(self.cache_device) for graph in graphs]
        self.z_global = [z.detach().to(self.cache_device).clone() for z in z_work]
        self.observed_mask = mask_work.detach().to(self.cache_device).clone()
        self.condition_priors = None
        self.refresh_count += 1
        return self

    def get_batch(
        self,
        batch_indices: Tensor,
        target_v: int,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Return consensus prior and retrieval confidence for global indices."""
        if not self.ready or self.c_intra is None or self.confidence is None:
            raise RuntimeError("GeometryPriorCache is empty; call refresh() first")
        if not 0 <= target_v < self.c_intra.shape[0]:
            raise IndexError("target_v is outside the cache")
        indices = batch_indices.to(device=self.c_intra.device, dtype=torch.long)
        if indices.ndim != 1 or (indices.numel() and
                                 ((indices < 0) | (indices >= self.c_intra.shape[1])).any()):
            raise IndexError("batch_indices contain an invalid global sample index")
        prior = self.c_intra[target_v].index_select(0, indices)
        confidence = self.confidence[target_v].index_select(0, indices)
        if device is not None:
            prior = prior.to(device)
            confidence = confidence.to(device)
        return prior, confidence

    @torch.no_grad()
    def get_condition_priors(
        self,
        batch_indices: Tensor,
        target_v: int,
        device: Optional[Union[str, torch.device]] = None,
    ) -> List[Tensor]:
        """Return auxiliary fills with the target query excluded from retrieval."""
        if not self.ready or self.z_global is None or self.observed_mask is None or self.graphs is None:
            raise RuntimeError("refresh the geometry cache before condition prefilling")
        if not 0 <= target_v < self.c_intra.shape[0]:
            raise IndexError("target_v is outside the cache")
        if self.condition_priors is None:
            return self._compute_condition_priors(batch_indices, target_v, device)
        target_prior = self.get_batch(batch_indices, target_v)[0]
        indices = batch_indices.to(device=self.cache_device, dtype=torch.long)
        priors = [target_prior if u == target_v else
                  self.condition_priors[(target_v, u)].index_select(0, indices)
                  for u in range(self.c_intra.shape[0])]
        return [prior.to(device) if device is not None else prior for prior in priors]

    @torch.no_grad()
    def _compute_condition_priors(
        self,
        batch_indices: Tensor,
        target_v: int,
        device: Optional[Union[str, torch.device]] = None,
    ) -> List[Tensor]:
        priors = [self.get_batch(batch_indices, v)[0].clone()
                  for v in range(self.c_intra.shape[0])]
        indices = batch_indices.to(device=self.cache_device, dtype=torch.long)
        observed = self.observed_mask.index_select(0, indices)
        query_mask = observed.clone()
        query_mask[:, target_v] = False
        retriever = ConsensusNeighborhoodRetriever(
            k=self.k_neighbors,
        )
        for auxiliary_v in range(len(priors)):
            if auxiliary_v == target_v:
                continue
            rows = torch.where(observed[:, target_v] & ~observed[:, auxiliary_v])[0]
            if rows.numel():
                result = retriever.retrieve_sparse(
                    self.z_global, self.observed_mask, auxiliary_v, self.graphs,
                    query_indices=indices[rows], query_mask=query_mask[rows],
                )
                priors[auxiliary_v][rows] = result.anchors
        return [prior.to(device) if device is not None else prior for prior in priors]

    @torch.no_grad()
    def prepare_condition_priors(self, chunk_size: int = 1024) -> None:
        """Precompute target-excluded fills in bounded chunks for training."""
        if not self.ready or self.z_global is None or self.observed_mask is None:
            raise RuntimeError("refresh the geometry cache before condition prefilling")
        if not isinstance(chunk_size, int) or chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if self.condition_priors is not None:
            return
        views, samples, _ = self.c_intra.shape
        prepared = {
            (target, auxiliary): torch.empty_like(self.c_intra[auxiliary])
            for target in range(views) for auxiliary in range(views) if auxiliary != target
        }
        for target in range(views):
            for start in range(0, samples, chunk_size):
                stop = min(start + chunk_size, samples)
                indices = torch.arange(start, stop, device=self.cache_device)
                priors = self._compute_condition_priors(indices, target)
                for auxiliary in range(views):
                    if auxiliary != target:
                        prepared[(target, auxiliary)][start:stop] = priors[auxiliary]
        self.condition_priors = prepared

    def clear(self) -> None:
        self.c_intra = None
        self.confidence = None
        self.graphs = None
        self.z_global = None
        self.observed_mask = None
        self.condition_priors = None
