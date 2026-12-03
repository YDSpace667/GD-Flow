"""Train GeoFlow-IMVC and evaluate clustering performance.

Training first fits the masked-view autoencoders, then freezes them and jointly
optimizes conditional flow matching with endpoint cluster-assignment KL.
Sparse geometric priors are cached once, and observed-data-supported cluster
prototypes are periodically updated with EMA.
"""

from __future__ import annotations

import argparse
import csv
import copy
from datetime import datetime
import json
import logging
import math
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time
from typing import Any, Dict, List, Tuple
from uuid import uuid4

from filelock import FileLock
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from dataloader import DEFAULT_DATA_DIR, MultiViewDataset, create_dataloader, get_dataloader
from evaluation import (
    complete_consensus_latents, complete_multiview_latents, encode_full_dataset, evaluate,
    evaluate_latent_clustering, FrozenEvaluationData,
)
from geometry_priors import GeometryPriorCache
from losses import masked_reconstruction_loss, multiview_cfm_loss, multiview_cluster_loss
from models import AutoEncoders, CrossViewCondition, MultiViewCFMManager, PrototypeSemanticFusion
from prototypes import initialize_fixed_prototypes, estimate_aligned_prototypes


class FrozenIndexDataset(Dataset):
    """Frozen-CFM batches carry indices/masks without original input features."""
    def __init__(self, mask: torch.Tensor) -> None:
        self.mask = mask.detach().cpu().bool().clone()

    def __len__(self) -> int:
        return len(self.mask)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return {'indices': index, 'mask': self.mask[index]}


class FrozenTrainingResources:
    """Optional GPU mirror; leave CPU geometry/evaluation resources unchanged."""

    def __init__(self, cache, device, mode='auto', max_mb=512):
        if not cache.ready or cache.z_global is None or cache.condition_priors is None:
            raise ValueError('prepare frozen geometry and auxiliary fills first')
        if mode not in {'auto', 'cpu', 'cuda'} or not math.isfinite(max_mb) or max_mb <= 0:
            raise ValueError('invalid training cache configuration')
        self.cache = cache
        self.refresh_count = cache.refresh_count
        self.device = torch.device(device)
        self.mask_cpu = cache.observed_mask.detach().cpu()
        self.views = len(cache.z_global)
        self.pairs = sorted(cache.condition_priors)
        tensors = cache.z_global + list(cache.c_intra.unbind(0))
        tensors += [cache.condition_priors[pair] for pair in self.pairs]
        if any(not torch.isfinite(x).all() for x in tensors):
            raise ValueError('frozen training resources must be finite')
        self.nbytes = sum(x.numel() * x.element_size() for x in tensors)
        self.nbytes += self.mask_cpu.numel() * self.mask_cpu.element_size()
        self.packed = self.mask_gpu = None
        self.reason = 'CPU cache requested'
        if mode != 'cpu' and self.device.type == 'cuda':
            free, _ = torch.cuda.mem_get_info(self.device)
            budget = min(max_mb * 1024**2, free * 0.1)
            if self.nbytes <= budget:
                try:
                    # Allocate once, then copy channels separately to avoid a
                    # second full temporary GPU copy of a large cache.
                    self.packed = torch.empty((len(tensors), *tensors[0].shape),
                                              dtype=tensors[0].dtype, device=self.device)
                    for row, tensor in zip(self.packed, tensors):
                        row.copy_(tensor)
                    self.mask_gpu = self.mask_cpu.to(self.device)
                    self.reason = 'fixed training tensors resident on GPU'
                except torch.cuda.OutOfMemoryError:
                    self.packed = self.mask_gpu = None
                    if mode == 'cuda':
                        raise
                    self.reason = 'GPU allocation failed; using CPU cache'
            elif mode == 'cuda':
                raise ValueError('training cache exceeds memory budget; increase --training-cache-max-mb or use auto/cpu')
            else:
                self.reason = 'cache exceeds GPU budget; using CPU cache'
        elif mode == 'cuda':
            raise ValueError('CUDA training cache requires a CUDA training device')
        elif mode == 'auto':
            self.reason = 'CPU training device'

    def get_batch(self, indices, mask_cpu):
        if self.refresh_count != self.cache.refresh_count or not self.cache.ready:
            raise ValueError('frozen training cache changed; rebuild training resources')
        indices_cpu = indices.detach().cpu().long()
        if not torch.equal(mask_cpu, self.mask_cpu.index_select(0, indices_cpu)):
            raise ValueError('training mask differs from geometry cache')
        v = self.views
        if self.packed is not None:
            rows = indices_cpu.to(self.device, non_blocking=True)
            values = self.packed.index_select(1, rows).unbind(0)
            z, intra = list(values[:v]), list(values[v:2*v])
            pair_values = dict(zip(self.pairs, values[2*v:]))
            mask = self.mask_gpu.index_select(0, rows)
        else:
            rows = indices_cpu.to(self.cache.cache_device)
            z = [x.index_select(0, rows).to(self.device) for x in self.cache.z_global]
            intra = list(self.cache.c_intra.index_select(1, rows).to(self.device).unbind(0))
            pair_values = {pair: self.cache.condition_priors[pair].index_select(0, rows).to(self.device)
                           for pair in self.pairs}
            mask = mask_cpu.to(self.device, non_blocking=True)
        priors = [[intra[t] if u == t else pair_values[t, u] for u in range(v)]
                  for t in range(v)]
        return z, intra, priors, mask


class ForwardTimer:
    """Time CUDA regions with events; synchronize once when reporting the epoch."""
    def __init__(self, device):
        self.device = device
        self.events = []
        self.cpu_seconds = 0.

    def start(self):
        if self.device.type == 'cuda':
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            self.events.append((begin, end))
            return end
        return time.perf_counter()

    def stop(self, token):
        if self.device.type == 'cuda':
            token.record()
        else:
            self.cpu_seconds += time.perf_counter() - token

    def seconds(self):
        # Caller has completed GPU work before reading event durations.
        return self.cpu_seconds + sum(a.elapsed_time(b) / 1000 for a, b in self.events)


class TqdmLoggingHandler(logging.StreamHandler):
    """Keep occasional log messages readable alongside active progress bars."""
    def emit(self, record):
        try:
            tqdm.write(self.format(record), file=self.stream)
        except Exception:
            self.handleError(record)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate GeoFlow-IMVC.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dataset", default="Scene15")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--missing-rate", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--training-cache-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--training-cache-max-mb", type=float, default=512.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-runs", "--runs", dest="num_runs", type=int, default=5,
                        help="number of independent runs, using consecutive seeds from --seed")
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--joint-epochs", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--z-dim", type=int, default=64)
    parser.add_argument("--condition-dim", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--time-dim", type=int, default=64)
    parser.add_argument("--velocity-layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--ode-steps", type=int, default=10)
    parser.add_argument("--prototype-temperature", type=float, default=0.2)
    parser.add_argument("--prototype-update-interval", type=int, default=5)
    parser.add_argument("--prototype-ema-momentum", type=float, default=0.9)
    parser.add_argument("--prototype-update-warmup", type=int, default=10)
    parser.add_argument("--prototype-min-observations", type=int, default=1)
    parser.add_argument("--semantic-gate-init", type=float, default=0.8)
    parser.add_argument("--cluster-weight", type=float, default=0.2)
    parser.add_argument("--cluster-warmup-epochs", type=int, default=0)
    parser.add_argument("--cluster-ramp-epochs", type=int, default=20)
    parser.add_argument("--cluster-temperature", type=float, default=0.2)
    parser.add_argument("--cluster-confidence-margin", type=float, default=0.1)
    parser.add_argument("--cluster-max-samples", type=int, default=32)
    parser.add_argument("--pretrain-lr", type=float, default=1e-3)
    parser.add_argument("--condition-lr", type=float, default=1e-3)
    parser.add_argument("--cfm-lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--k-neighbors", type=int, default=15)
    parser.add_argument("--graph-k", type=int, default=15)
    parser.add_argument("--graph-backend", choices=("auto", "faiss", "chunked"), default="auto")
    parser.add_argument("--graph-chunk-size", type=int, default=1024)
    parser.add_argument("--num-clusters", type=int, default=None)
    parser.add_argument("--kmeans-n-init", type=int, default=20)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "runs")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if args.condition_dim is None:
        args.condition_dim = args.z_dim
    positive_ints = (
        "batch_size", "eval_interval", "z_dim", "condition_dim", "hidden_dim",
        "time_dim", "velocity_layers", "ode_steps", "k_neighbors", "graph_k",
        "graph_chunk_size", "kmeans_n_init", "prototype_update_interval",
        "prototype_min_observations", "cluster_max_samples",
    )
    for name in positive_ints:
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.pretrain_epochs < 1 or args.joint_epochs < 1 or args.num_workers < 0:
        raise ValueError("pretrain/joint epochs must be positive and num_workers non-negative")
    if args.prototype_update_warmup < 0 or args.cluster_warmup_epochs < 0 or args.cluster_ramp_epochs < 0:
        raise ValueError("warmup and ramp epochs must be non-negative")
    if not math.isfinite(args.training_cache_max_mb) or args.training_cache_max_mb <= 0:
        raise ValueError("training_cache_max_mb must be finite and positive")
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be in [0, 2**32)")
    if args.num_runs < 1:
        raise ValueError("num_runs must be positive")
    if args.seed + args.num_runs > 2**32:
        raise ValueError("the consecutive run seeds must remain below 2**32")
    if not math.isfinite(args.missing_rate) or not 0 <= args.missing_rate <= 1:
        raise ValueError("missing_rate must be in [0, 1]")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError("dropout must be in [0, 1)")
    if args.time_dim < 4 or args.time_dim % 2:
        raise ValueError("time_dim must be even and at least 4")
    if not 0 <= args.prototype_ema_momentum < 1:
        raise ValueError("prototype_ema_momentum must be in [0, 1)")
    if not 0 < args.semantic_gate_init < 1:
        raise ValueError("semantic_gate_init must be in (0, 1)")
    if not 0 <= args.cluster_confidence_margin < 1:
        raise ValueError("cluster_confidence_margin must be in [0, 1)")
    for name in ("pretrain_lr", "condition_lr", "cfm_lr", "prototype_temperature"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not math.isfinite(args.cluster_weight) or args.cluster_weight < 0:
        raise ValueError("cluster_weight must be finite and non-negative")
    if not math.isfinite(args.grad_clip) or args.grad_clip < 0:
        raise ValueError("grad_clip must be finite and non-negative")

def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("this training entry supports CUDA or CPU")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable in this Python environment. Use an environment "
                "with CUDA-enabled PyTorch, or explicitly pass --device cpu."
            )
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {index} does not exist")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    return device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _move_batch(batch: Dict[str, Any], device: torch.device) -> Tuple[List[torch.Tensor], torch.Tensor]:
    views = [x.to(device=device, dtype=torch.float32, non_blocking=True) for x in batch["views"]]
    mask = batch["mask"].to(device=device, non_blocking=True)
    # 标签只在 evaluation.py 中使用，不进入训练损失。
    return views, mask


def _optimizer_step(
    loss: torch.Tensor, optimizer: torch.optim.Optimizer,
    parameters: List[torch.nn.Parameter], grad_clip: float,
) -> None:
    if not torch.isfinite(loss):
        raise FloatingPointError("training loss is NaN or infinite")
    loss.backward()
    if grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip, error_if_nonfinite=True)
    optimizer.step()


def pretrain_one_epoch(
    autoencoder: AutoEncoders, loader: DataLoader,
    optimizer: torch.optim.Optimizer, device: torch.device, grad_clip: float,
) -> Dict[str, float]:
    autoencoder.train()
    parameters = list(autoencoder.parameters())
    loss_sum, count = torch.zeros((), device=device, dtype=torch.float64), 0
    for batch in loader:
        views, mask = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        reconstructions, _, _ = autoencoder(views, mask)
        loss = masked_reconstruction_loss(reconstructions, views, mask)
        _optimizer_step(loss, optimizer, parameters, grad_clip)
        b = mask.shape[0]
        loss_sum += loss.detach().double() * b
        count += b
    if count == 0:
        raise RuntimeError("training DataLoader contains no samples")
    return {"rec_loss": float(loss_sum.cpu()) / count}


def cluster_weight_for_epoch(args: argparse.Namespace, joint_epoch: int) -> float:
    """Linearly ramp the endpoint cluster-assignment KL weight."""
    if joint_epoch <= args.cluster_warmup_epochs:
        return 0.
    progress = (1. if args.cluster_ramp_epochs == 0 else
                min(1., (joint_epoch - args.cluster_warmup_epochs) / args.cluster_ramp_epochs))
    return args.cluster_weight * progress


def should_update_prototypes(args: argparse.Namespace, epoch: int) -> bool:
    elapsed = epoch - args.prototype_update_warmup
    return elapsed > 0 and elapsed % args.prototype_update_interval == 0


def refresh_ema_prototypes(condition_model, cfm_manager, semantic_model, cache,
                           previous_assignments, args, device):
    """Re-cluster completed representations and update observed-data prototypes by EMA."""
    if not cache.ready:
        raise ValueError("prepare frozen geometry before prototype updates")
    # Use local K-means seeds; no loader traversal or
    # stochastic training operations, so model modes and training RNG are preserved.
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    completed = complete_multiview_latents(
        cache.z_global, cache.observed_mask, cache, condition_model, cfm_manager,
        batch_size=args.batch_size, device=device,
        semantic_model=semantic_model,
    )
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    completion_seconds = time.perf_counter() - started
    cluster_started = time.perf_counter()
    p, counts, assignments, details = estimate_aligned_prototypes(
        cache.z_global, completed, cache.observed_mask, previous_assignments,
        semantic_model.num_clusters, seed=args.seed, n_init=args.kmeans_n_init,
    )
    del completed
    clustering_seconds = time.perf_counter() - cluster_started
    update_started = time.perf_counter()
    details.update(semantic_model.update_prototypes_ema(
        p, counts, momentum=args.prototype_ema_momentum,
        min_observations=args.prototype_min_observations))
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    details.update({"completion_seconds": completion_seconds, "clustering_seconds": clustering_seconds,
                    "ema_seconds": time.perf_counter() - update_started,
                    "seconds": time.perf_counter() - started})
    return assignments, details


def train_joint_one_epoch(
    autoencoder: AutoEncoders,
    condition_model: CrossViewCondition,
    cfm_manager: MultiViewCFMManager,
    loader: DataLoader,
    cache: GeometryPriorCache,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    semantic_model: PrototypeSemanticFusion,
    cluster_weight: float,
    cluster_max_samples: int,
    cluster_generator: torch.Generator,
    cluster_temperature: float,
    cluster_confidence_margin: float,
    training_resources: FrozenTrainingResources,
) -> Dict[str, Any]:
    """Optimize the CFM velocity field with the endpoint cluster-assignment KL."""
    if any(parameter.requires_grad for parameter in autoencoder.parameters()):
        raise ValueError("the pretrained autoencoder must remain frozen")
    if not cache.ready or cache.z_global is None or cache.observed_mask is None:
        raise ValueError("prepare the frozen encoding and geometry cache before training")

    autoencoder.eval()
    condition_model.train()
    cfm_manager.train()
    semantic_model.train()
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    cluster_counts = {
        "cluster_eligible_count": 0,
        "cluster_candidate_count": 0,
        "cluster_sampled_count": 0,
        "cluster_reliable_count": 0,
        "cluster_active_views": 0,
    }
    timer = ForwardTimer(device)
    sample_count = 0

    for batch in loader:
        mask_cpu = batch["mask"].detach().cpu().bool()
        z_list, c_intra_list, condition_priors, mask = training_resources.get_batch(
            batch["indices"], mask_cpu)
        optimizer.zero_grad(set_to_none=True)
        c_cross_list = condition_model.forward_all(z_list, mask, condition_priors)
        c_fuse_list = [semantic_model(c_cross_list[v], c_intra_list[v], v)
                       for v in range(autoencoder.view_num)]
        loss_cfm, details = multiview_cfm_loss(
            cfm_manager, z_list, c_intra_list, c_fuse_list, mask, return_details=True)
        token = timer.start()
        loss_cluster, cluster_details = multiview_cluster_loss(
            cfm_manager, semantic_model, z_list, c_intra_list, c_fuse_list, mask,
            max_samples_per_view=cluster_max_samples,
            generator=cluster_generator,
            teacher_temperature=cluster_temperature,
            confidence_margin=cluster_confidence_margin,
        )
        timer.stop(token)
        total_loss = loss_cfm + cluster_weight * loss_cluster
        _optimizer_step(total_loss, optimizer, parameters, grad_clip)

        batch_size = mask.shape[0]
        sums += torch.stack((loss_cfm.detach(), details["target_velocity_energy"],
                             loss_cluster.detach(), total_loss.detach())).double() * batch_size
        sample_count += batch_size
        for key, value in cluster_details.items():
            cluster_counts[key] += value

    if sample_count == 0:
        raise RuntimeError("training DataLoader contains no samples")
    cfm_loss, velocity_energy, cluster_loss, total_loss = (sums / sample_count).cpu().tolist()
    reliable_fraction = cluster_counts["cluster_reliable_count"] / max(
        cluster_counts["cluster_candidate_count"], 1)
    return {
        "cfm_loss": cfm_loss,
        "completion_loss": cfm_loss,
        "target_velocity_energy": velocity_energy,
        "cfm_relative_error": cfm_loss / max(velocity_energy, 1e-12),
        "cluster_loss": cluster_loss,
        "cluster_weight": cluster_weight,
        "weighted_cluster_loss": cluster_weight * cluster_loss,
        "cluster_reliable_fraction": reliable_fraction,
        "cluster_forward_seconds": timer.seconds(),
        "total_loss": total_loss,
        **cluster_counts,
    }

def _data_state(dataset: MultiViewDataset) -> Dict[str, Any]:
    """保存固定 mask 和标准化统计，便于重建同一输入空间。"""
    return {
        "mask": dataset.mask.clone(),
        "view_dims": list(dataset.view_dims),
        "num_samples": len(dataset),
        "num_views": dataset.num_views,
        "num_classes": dataset.num_classes,
        "requested_missing_rate": dataset.requested_missing_rate,
        "actual_missing_rate": dataset.actual_missing_rate,
        "actual_missing_rates": dataset.actual_missing_rates,
        "label_values": torch.from_numpy(dataset.label_values.copy()),
        "scalers": [
            {
                "mean": torch.from_numpy(scaler.mean_.copy()),
                "scale": torch.from_numpy(scaler.scale_.copy()),
                "var": torch.from_numpy(scaler.var_.copy()),
            }
            for scaler in dataset.scalers
        ],
    }


def _save_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _append_history(run_dir: Path, record: Dict[str, Any]) -> None:
    with (run_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def _append_best_result(run_dir: Path, args: argparse.Namespace, summary: Dict[str, Any]) -> Path:
    """Append one completed run; all metrics come from its best-ACC evaluation.

    Runs sharing output_dir share this CSV. Repeated configurations remain
    separate rows, identified by run_id. Metrics are percentages, not fractions.
    """
    path = run_dir.parent / 'best_results.csv'
    metrics = summary['best_metrics']
    row = {
        'dataset': Path(args.dataset).stem,
        'missing_rate': f'{args.missing_rate:g}',
        'seed': args.seed,
        'best_epoch': summary['best_epoch'],
        'ACC_percent': f"{100 * metrics['ACC']:.4f}",
        'NMI_percent': f"{100 * metrics['NMI']:.4f}",
        'ARI_percent': f"{100 * metrics['ARI']:.4f}",
        'run_id': run_dir.name,
    }
    parameters = ('graph_k', 'k_neighbors', 'cluster_weight', 'ode_steps')
    legacy_fields = list(row)
    row.update({name: getattr(args, name) for name in parameters})
    fields = list(row)

    with FileLock(str(path.with_suffix('.csv.lock'))):
        rows = []
        if path.exists():
            with path.open(encoding='utf-8', newline='') as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames not in (None, legacy_fields, fields):
                    raise ValueError(f"Unexpected result columns in {path}")
                rows = list(reader)
            if reader.fieldnames == legacy_fields:
                for previous in rows:
                    config_path = path.parent / previous['run_id'] / 'config.json'
                    config = {}
                    if config_path.is_file():
                        with config_path.open(encoding='utf-8') as handle:
                            config = json.load(handle)
                    previous.update({name: config.get(name, '') for name in parameters})
        rows.append(row)

        temporary = NamedTemporaryFile(
            mode='w', encoding='utf-8', newline='', dir=path.parent,
            prefix='.best_results-', suffix='.tmp', delete=False,
        )
        temporary_path = Path(temporary.name)
        try:
            with temporary as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)
    return path


def run_training(args: argparse.Namespace) -> Path:
    validate_args(args)
    device = resolve_device(args.device)
    seed_everything(args.seed)
    train_loader, dataset = get_dataloader(
        data_dir=args.data_dir, missing_rate=args.missing_rate,
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        seed=args.seed, drop_last=False, dataset_name=args.dataset,
    )
    full_loader = create_dataloader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, drop_last=False,
    )
    num_clusters = dataset.num_classes if args.num_clusters is None else args.num_clusters
    if not 1 <= num_clusters <= len(dataset):
        raise ValueError("num_clusters must lie between 1 and the number of samples")

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]
    run_dir = args.output_dir.expanduser().resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(f"geoflow.{run_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in (TqdmLoggingHandler(), logging.FileHandler(run_dir / "train.log", encoding="utf-8")):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update({
        "resolved_device": str(device), "num_clusters": int(num_clusters),
        "run_dir": str(run_dir), "view_dims": dataset.view_dims,
        "actual_missing_rate": dataset.actual_missing_rate,
        "actual_missing_rates": dataset.actual_missing_rates,
        "autoencoder_policy": "pretrained_then_frozen",
        "completion_method": "conditional_flow_matching",
        "cfm_initial_state": "cross_view_consensus",
        "auxiliary_prefill": "target_excluded_consensus",
        "prototype_update": "ema",
        "view_fusion_weights": "uniform",
    })
    with (run_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, allow_nan=False)

    logger.info("Device: %s%s", device,
                f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "")
    logger.info("Dataset: %s, samples=%d, views=%d, dimensions=%s, clusters=%d",
                args.dataset, len(dataset), dataset.num_views, dataset.view_dims, num_clusters)
    logger.info("Requested missing rate=%.4f, actual=%.4f, per view=%s",
                dataset.requested_missing_rate, dataset.actual_missing_rate, dataset.actual_missing_rates)

    autoencoder = AutoEncoders(dataset.num_views, dataset.view_dims, args.z_dim).to(device)
    condition_model = CrossViewCondition(dataset.num_views, args.z_dim, args.condition_dim).to(device)
    cfm_manager = MultiViewCFMManager(
        num_views=dataset.num_views, z_dim=args.z_dim, condition_dim=args.condition_dim,
        hidden_dim=args.hidden_dim, time_dim=args.time_dim, num_layers=args.velocity_layers,
        dropout=args.dropout, ode_steps=args.ode_steps,
    ).to(device)
    config["completion_parameter_count"] = sum(parameter.numel() for parameter in cfm_manager.parameters())

    data_state = _data_state(dataset)
    pretrain_optimizer = torch.optim.Adam(autoencoder.parameters(), lr=args.pretrain_lr)
    pretrain_progress = tqdm(
        range(1, args.pretrain_epochs + 1),
        desc="AE pretraining",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in pretrain_progress:
        started = time.perf_counter()
        stats = pretrain_one_epoch(autoencoder, train_loader, pretrain_optimizer, device, args.grad_clip)
        elapsed = time.perf_counter() - started
        pretrain_progress.set_postfix(rec_loss=f"{stats['rec_loss']:.4f}", time=f"{elapsed:.1f}s")
        _append_history(run_dir, {"stage": "pretrain", "epoch": epoch, **stats, "seconds": elapsed})
    pretrain_progress.close()
    _save_checkpoint(run_dir / "pretrained_ae.pt", {
        "stage": "pretrain", "epoch": args.pretrain_epochs, "config": config,
        "autoencoder": autoencoder.state_dict(), "data_state": data_state,
    })
    del pretrain_optimizer
    for parameter in autoencoder.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    autoencoder.eval()

    z_global, mask_global, labels_global = encode_full_dataset(autoencoder, full_loader, device)
    cache_config = {
        "k_neighbors": args.k_neighbors,
        "graph_k": args.graph_k,
        "graph_chunk_size": args.graph_chunk_size,
        "graph_backend": args.graph_backend,
        "cache_device": "cpu",
    }
    cache = GeometryPriorCache(**cache_config)
    cache.refresh(z_global, mask_global)

    baseline_metrics = {}

    def record_baseline(name: str, latents: List[torch.Tensor]) -> None:
        result = evaluate_latent_clustering(
            latents, labels_global, int(num_clusters), seed=args.seed,
            kmeans_n_init=args.kmeans_n_init,
        )
        baseline_metrics[name] = dict(result["metrics"])
        logger.info("[Baseline %s] ACC=%.4f NMI=%.4f ARI=%.4f", name,
                    result["metrics"]["ACC"], result["metrics"]["NMI"], result["metrics"]["ARI"])

    record_baseline("zero_fill", z_global)
    consensus_latents = complete_consensus_latents(z_global, mask_global, cache)
    record_baseline("consensus", consensus_latents)

    with torch.random.fork_rng(devices=[]):
        semantic_model = PrototypeSemanticFusion(
            dataset.num_views, int(num_clusters), args.z_dim, args.condition_dim,
            temperature=args.prototype_temperature, gate_init=args.semantic_gate_init,
        ).to(device)
    prototypes, counts, prototype_assignments = initialize_fixed_prototypes(
        z_global, consensus_latents, mask_global, int(num_clusters),
        seed=args.seed, n_init=args.kmeans_n_init,
    )
    semantic_model.set_prototypes(prototypes, counts)
    optimizer = torch.optim.Adam([
        {"params": condition_model.parameters(), "lr": args.condition_lr},
        {"params": cfm_manager.parameters(), "lr": args.cfm_lr},
        {"params": semantic_model.parameters(), "lr": args.condition_lr},
    ])
    np.savez_compressed(run_dir / "prototype_initialization.npz",
                        assignments=prototype_assignments.numpy(), prototypes=prototypes.numpy(),
                        observed_counts=counts.numpy(),
                        valid=semantic_model.valid_prototypes.cpu().numpy())

    cache.prepare_condition_priors(chunk_size=args.graph_chunk_size)
    training_resources = FrozenTrainingResources(
        cache, device, mode=args.training_cache_device, max_mb=args.training_cache_max_mb)
    config["training_cache_device"] = str(device) if training_resources.packed is not None else "cpu"
    config["training_cache_bytes"] = training_resources.nbytes
    with (run_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2, allow_nan=False)
    frozen_data = FrozenEvaluationData(autoencoder, dataset, cache, labels_global)
    frozen_loader = DataLoader(
        FrozenIndexDataset(mask_global), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=False, pin_memory=device.type == "cuda",
    )
    del consensus_latents, z_global, mask_global, labels_global

    cluster_generator = torch.Generator(device="cpu").manual_seed(args.seed + 130363)
    best_metrics, best_epoch = None, None
    prototype_update_count = 0
    prototype_last_update_epoch = 0

    latest_metrics = None
    joint_progress = tqdm(
        range(1, args.joint_epochs + 1),
        desc="Joint training",
        unit="epoch",
        dynamic_ncols=True,
    )
    for epoch in joint_progress:
        started = time.perf_counter()
        cluster_weight = cluster_weight_for_epoch(args, epoch)
        stats = train_joint_one_epoch(
            autoencoder, condition_model, cfm_manager, frozen_loader, cache, optimizer,
            device, args.grad_clip, semantic_model, cluster_weight,
            args.cluster_max_samples, cluster_generator, args.cluster_temperature,
            args.cluster_confidence_margin, training_resources,
        )
        elapsed = time.perf_counter() - started
        progress_metrics = latest_metrics or {"ACC": None, "NMI": None, "ARI": None}
        joint_progress.set_postfix(
            CFM=f"{stats['cfm_loss']:.4f}",
            KL=f"{stats['cluster_loss']:.4f}",
            ACC="--" if progress_metrics["ACC"] is None else f"{progress_metrics['ACC']:.4f}",
            NMI="--" if progress_metrics["NMI"] is None else f"{progress_metrics['NMI']:.4f}",
            ARI="--" if progress_metrics["ARI"] is None else f"{progress_metrics['ARI']:.4f}",
            refresh=False,
        )
        if should_update_prototypes(args, epoch):
            prototype_assignments, details = refresh_ema_prototypes(
                condition_model, cfm_manager, semantic_model, cache,
                prototype_assignments, args, device,
            )
            prototype_update_count += 1
            prototype_last_update_epoch = epoch
            logger.info("[Prototype EMA %03d] moved_mean=%.6f moved_max=%.6f updated=%d skipped=%d",
                        epoch, details["movement_mean"], details["movement_max"],
                        details["updated_count"], details["skipped_count"])
            np.savez_compressed(
                run_dir / "prototype_latest.npz", epoch=epoch,
                assignments=prototype_assignments.numpy(),
                prototypes=semantic_model.prototypes.detach().cpu().numpy(),
                observed_counts=semantic_model.prototype_counts.cpu().numpy(),
                valid=semantic_model.valid_prototypes.cpu().numpy(),
            )
        record = {"stage": "joint", "epoch": epoch, **stats, "seconds": elapsed,
                  "prototype_update_count": prototype_update_count}

        if epoch % args.eval_interval == 0 or epoch == args.joint_epochs:
            eval_started = time.perf_counter()
            result = evaluate(
                autoencoder, condition_model, cfm_manager, full_loader,
                num_clusters=int(num_clusters), batch_size=args.batch_size, device=device,
                seed=args.seed, geometry_kwargs=cache_config, kmeans_n_init=args.kmeans_n_init,
                frozen_data=frozen_data, semantic_model=semantic_model,
            )
            metrics = result["metrics"]
            latest_metrics = dict(metrics)
            record.update(metrics=metrics, evaluation_seconds=time.perf_counter() - eval_started)
            logger.info("[Eval Joint %03d] ACC=%.4f NMI=%.4f ARI=%.4f",
                        epoch, metrics["ACC"], metrics["NMI"], metrics["ARI"])
            joint_progress.set_postfix(
                CFM=f"{stats['cfm_loss']:.4f}",
                KL=f"{stats['cluster_loss']:.4f}",
                ACC=f"{metrics['ACC']:.4f}",
                NMI=f"{metrics['NMI']:.4f}",
                ARI=f"{metrics['ARI']:.4f}",
            )
            improved = best_metrics is None or metrics["ACC"] > best_metrics["ACC"]
            if improved:
                best_metrics, best_epoch = dict(metrics), epoch
            checkpoint = {
                "stage": "joint", "epoch": epoch, "config": config, "data_state": data_state,
                "autoencoder": autoencoder.state_dict(),
                "condition_model": condition_model.state_dict(),
                "cfm_manager": cfm_manager.state_dict(), "optimizer": optimizer.state_dict(),
                "semantic_model": semantic_model.state_dict(),
                "prototype_update_state": {
                    "assignments": prototype_assignments,
                    "update_count": prototype_update_count,
                    "last_update_epoch": prototype_last_update_epoch,
                },
                "cluster_generator_state": cluster_generator.get_state(),
                "training_stats": stats, "metrics": metrics,
                "best_metrics": best_metrics, "best_epoch": best_epoch,
            }
            _save_checkpoint(run_dir / "last.pt", checkpoint)
            np.savez_compressed(run_dir / "last_predictions.npz",
                                predictions=result["predicted_labels"], labels=result["labels"])
            if improved:
                _save_checkpoint(run_dir / "best_acc.pt", checkpoint)
                np.savez_compressed(run_dir / "best_predictions.npz",
                                    predictions=result["predicted_labels"], labels=result["labels"])
        _append_history(run_dir, record)
    joint_progress.close()

    summary = {
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "pretrain_epochs": args.pretrain_epochs,
        "joint_epochs": args.joint_epochs,
        "prototype_update": "ema",
        "prototype_update_count": prototype_update_count,
        "prototype_last_update_epoch": prototype_last_update_epoch,
        "autoencoder_policy": "pretrained_then_frozen",
        "baseline_metrics": baseline_metrics,
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, allow_nan=False)
    logger.info("Finished. Best ACC at joint epoch %d: %s", best_epoch, best_metrics)
    results_file = _append_best_result(run_dir, args, summary)
    logger.info("Best result appended to %s (ACC/NMI/ARI in percent)", results_file)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    return run_dir

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))
    run_dirs = []
    run_metrics = []
    for run_index in range(args.num_runs):
        run_args = copy.copy(args)
        run_args.seed = args.seed + run_index
        print(f"\nRun {run_index + 1}/{args.num_runs} (seed={run_args.seed})")
        run_dir = run_training(run_args)
        run_dirs.append(str(run_dir))
        with (run_dir / "summary.json").open(encoding="utf-8") as handle:
            summary = json.load(handle)
        metrics = summary["best_metrics"]
        run_metrics.append(metrics)
        print(
            f"Final result for run {run_index + 1}/{args.num_runs} "
            f"(seed={run_args.seed}): "
            f"ACC={100 * metrics['ACC']:.2f}, "
            f"NMI={100 * metrics['NMI']:.2f}, "
            f"ARI={100 * metrics['ARI']:.2f}"
        )

    metric_summary = {}
    for metric in ("ACC", "NMI", "ARI"):
        values = np.asarray([run[metric] for run in run_metrics], dtype=np.float64) * 100
        metric_summary[metric] = {
            "mean_percent": float(values.mean()),
            "std_percent": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        }

    print(f"\nSummary across {args.num_runs} runs (mean ± std, %):")
    for metric, values in metric_summary.items():
        print(f"{metric}: {values['mean_percent']:.2f} ± {values['std_percent']:.2f}")

    summary_path = args.output_dir.expanduser().resolve() / (
        f"multi_run_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump({
            "dataset": args.dataset,
            "missing_rate": args.missing_rate,
            "base_seed": args.seed,
            "seeds": [args.seed + i for i in range(args.num_runs)],
            "num_runs": args.num_runs,
            "metric_summary_percent": metric_summary,
            "run_directories": run_dirs,
        }, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
