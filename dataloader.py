"""
dataloader.py
Incomplete Multi-View Clustering Data Loading Module.
Strict Transductive Setting: Missing features are strictly masked (zeroed out)
and never leaked during the training phase.
"""

from __future__ import annotations

from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

import numpy as np
import scipy.io as sio
from scipy import sparse
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "dataset"
ViewArray = Union[np.ndarray, sparse.spmatrix]


def _first_nonempty_cell(value: object) -> object:
    """Return the first non-empty MATLAB cell or the value itself."""
    array = np.asarray(value)
    if array.dtype != object:
        return value
    for cell in array.reshape(-1):
        if cell is not None and np.asarray(cell).size:
            return cell
    raise ValueError("MATLAB cell array does not contain a non-empty value")


def load_mat_views(
    path: Union[str, Path],
    data_key: Optional[str] = None,
    label_key: Optional[str] = None,
) -> Tuple[List[ViewArray], np.ndarray]:
    """Load aligned views and labels from common MATLAB layouts.

    Views may be stored in a MATLAB cell array, one numeric field, or separate
    numbered fields X1, X2, ... (sorted numerically). Each returned view is
    ``[N, D_v]``. Image tensors with the sample axis first or last are flattened
    per sample in NumPy C order. Explicit field names override auto-detection.
    Sparse MATLAB views remain sparse float32 CSR matrices.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"未找到数据集文件: {path}，请确认路径是否正确。")

    mat = sio.loadmat(str(path))
    feature_names = [data_key] if data_key else ["data", "X", "views", "fea", "features"]
    label_names = [label_key] if label_key else ["truelabel", "labels", "Y", "label", "gt"]

    selected_data_key = next((key for key in feature_names if key and key in mat), None)
    selected_label_key = next((key for key in label_names if key and key in mat), None)
    numbered_keys = sorted(
        (key for key in mat if re.fullmatch(r"X[1-9][0-9]*", key)),
        key=lambda key: int(key[1:]),
    ) if data_key is None else []
    if selected_data_key is None and not numbered_keys:
        raise KeyError(f"Could not find feature field; tried {feature_names}"
                       + (" and numbered fields X1, X2, ..." if data_key is None else ""))
    if selected_label_key is None:
        raise KeyError(f"Could not find label field; tried {label_names}")

    labels_raw = np.asarray(_first_nonempty_cell(mat[selected_label_key])).squeeze()
    if labels_raw.ndim != 1:
        labels_raw = labels_raw.reshape(-1)
    if labels_raw.size == 0 or not np.issubdtype(labels_raw.dtype, np.number):
        raise ValueError("MAT labels must be a non-empty numeric vector")
    if not np.isfinite(labels_raw).all():
        raise ValueError("MAT labels contain NaN or infinite values")
    labels = labels_raw.astype(np.int64)
    if not np.array_equal(labels_raw, labels):
        raise ValueError("MAT labels must contain integer class IDs")

    if selected_data_key is None:
        raw_views = [mat[key] for key in numbered_keys]
    else:
        data_raw = np.asarray(mat[selected_data_key])
        if data_raw.dtype == object:
            raw_views = [cell for cell in data_raw.reshape(-1) if np.asarray(cell).size]
        else:
            raw_views = [data_raw]
    if not raw_views:
        raise ValueError("MAT feature field contains no views")

    views: List[ViewArray] = []
    for view_index, raw_view in enumerate(raw_views):
        if sparse.issparse(raw_view):
            # SciPy versions may return sparse arrays or sparse matrices;
            # normalize to the matrix API used by lazy per-row access.
            array = sparse.csr_matrix(raw_view, dtype=np.float32)
            if array.shape[0] == labels.size:
                aligned = array
            elif array.shape[1] == labels.size:
                aligned = array.T
            else:
                raise ValueError(f"view {view_index} has shape {array.shape}, incompatible with {labels.size} labels")
            if aligned.shape[1] == 0 or not np.isfinite(aligned.data).all():
                raise ValueError(f"view {view_index} is empty or contains NaN or infinite values")
            views.append(aligned.tocsr())
            continue
        array = np.asarray(raw_view, dtype=np.float32)
        if array.ndim < 2 or array.size == 0:
            raise ValueError(f"view {view_index} must be a nonempty matrix or image tensor, got {array.shape}")
        if array.shape[0] == labels.size:
            aligned = array
        elif array.shape[-1] == labels.size:
            aligned = np.moveaxis(array, -1, 0)
        else:
            raise ValueError(
                f"view {view_index} has shape {array.shape}, which is incompatible with "
                f"{labels.size} labels"
            )
        if not np.isfinite(aligned).all():
            raise ValueError(f"view {view_index} contains NaN or infinite values")
        views.append(np.ascontiguousarray(aligned.reshape(labels.size, -1), dtype=np.float32))

    return views, labels


class _SparseStandardizedView:
    """Store observed rows sparsely; materialize centered float32 rows on access."""

    def __init__(self, values, observed, scaler):
        self.observed = np.asarray(observed, dtype=bool)
        # Remove missing rows from storage as well as from model inputs.
        self.values = sparse.csr_matrix(values.multiply(self.observed[:, None]))
        self.values.eliminate_zeros()
        self.scaler = scaler
        self.shape = values.shape

    def __getitem__(self, index):
        if not self.observed[index]:
            return torch.zeros(self.shape[1], dtype=torch.float32)
        row = self.values.getrow(index).toarray().ravel()
        # Centering is deferred because centering a full sparse view is dense.
        row -= self.scaler.mean_
        row /= self.scaler.scale_
        return torch.from_numpy(row)


def get_mask(V: int, N: int, inCP: float, seed: int = 42) -> np.ndarray:
  """生成无全零样本的掩码，尽可能保持指定的各视图缺失数。

  优先通过同列交换保持每列 floor(N * inCP) 个缺失位置。
  若观测位置总数不足以覆盖所有样本，则恢复必要的视图，
  允许实际缺失率低于请求值；恢复时优先选择观测数较少的视图。

  参数:
      V: 视图数量 (Number of views)
      N: 样本总数 (Total number of samples)
      inCP: 缺失比例 (Missing rate, [0, 1])
      seed: 随机种子

  返回:
      splitInd: 形状为 [N, V] 的 float32 二值矩阵，每行至少一个 1。
  """
  if V < 1 or N < 1:
    raise ValueError("V and N must be positive integers")
  if not np.isfinite(inCP) or not 0.0 <= inCP <= 1.0:
    raise ValueError("inCP must be a finite number between 0 and 1")

  delNum = int(np.floor(N * inCP))
  if delNum == 0:
    return np.ones((N, V), dtype=np.float32)

  splitInd = np.ones((N, V), dtype=int)
  py_rng = random.Random(seed)
  np_rng = np.random.RandomState(seed)

  # 1. 各视图独立置换并截取前 delNum 个样本置 0
  indCell = [None] * V
  for i in range(V):
    indCell[i] = np_rng.permutation(N)
    splitInd[indCell[i][:delNum], i] = 0

  # 2. 修复 Bug 1: 游标 counter 必须严格从 delNum 开始索引，不跳过任何候选样本
  counter = np.array([delNum] * V)

  # 3. 修复 Bug 2: 严格等额安全补偿置换
  while True:
    zero_rows = np.where(np.sum(splitInd, axis=1) == 0)[0]
    if zero_rows.size == 0:
      break

    bad_sample = zero_rows[0]
    swapped = False

    # 随机打乱视图尝试顺序，避免对特定视图产生选择偏置
    view_candidates = list(range(V))
    py_rng.shuffle(view_candidates)

    for v in view_candidates:
      # 在当前视图后序未挖空的候选名单中寻找安全的替罪样本
      while counter[v] < N:
        sub_sample = indCell[v][counter[v]]
        counter[v] += 1

        # 核心保证：替罪样本当前拥有的可用视图数必须 > 1
        # 这样将其在视图 v 置 0 后，它依然可用，绝不会演变成新的全零样本
        if np.sum(splitInd[sub_sample, :]) > 1:
          splitInd[bad_sample, v] = 1  # 救活全零样本
          splitInd[sub_sample, v] = 0  # 挖掉安全替罪样本，维持该列 delNum 恒定
          swapped = True
          break

      if swapped:
        break

    if not swapped:
      # 无安全交换对象时，只恢复一个视图；尽量平衡各列观测数量。
      observed_counts = splitInd.sum(axis=0)
      least_observed = np.flatnonzero(observed_counts == observed_counts.min())
      restored_view = py_rng.choice(least_observed.tolist())
      splitInd[bad_sample, restored_view] = 1

  return splitInd.astype(np.float32)

class MultiViewDataset(Dataset):
    """Wrap aligned ``[N, D_v]`` views and labels for incomplete-view training.

    View loading stays outside this class so datasets with different file
    formats can share the same masking, scaling and batching behavior.
    Sparse inputs stay sparse internally; observed rows are centered/scaled
    on access and the DataLoader still emits dense float32 batches.
    """

    def __init__(
        self,
        views: Sequence[ViewArray],
        labels: np.ndarray,
        missing_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        labels_raw = np.asarray(labels)
        if labels_raw.ndim == 2 and 1 in labels_raw.shape:
            labels_raw = labels_raw.reshape(-1)
        if labels_raw.ndim != 1 or labels_raw.size == 0:
            raise ValueError("labels must be a nonempty 1-D array or column vector")
        if (not np.issubdtype(labels_raw.dtype, np.number)
                or not np.isfinite(labels_raw).all()):
            raise ValueError("labels must contain finite numeric class IDs")
        labels_int = labels_raw.astype(np.int64)
        if not np.array_equal(labels_raw, labels_int):
            raise ValueError("labels must contain integer class IDs")
        if len(views) == 0:
            raise ValueError("views must contain at least one feature matrix")

        self.num_samples = labels_int.size
        views_raw = []
        for index, view in enumerate(views):
            array = (sparse.csr_matrix(view, dtype=np.float32) if sparse.issparse(view)
                     else np.asarray(view, dtype=np.float32))
            if array.ndim != 2 or array.shape[0] != self.num_samples or array.shape[1] == 0:
                raise ValueError(
                    f"view {index} must have shape [{self.num_samples}, D] with D > 0; "
                    f"got {array.shape}"
                )
            if not np.isfinite(array.data if sparse.issparse(array) else array).all():
                raise ValueError(f"view {index} contains NaN or infinite values")
            views_raw.append(array)

        self.num_views = len(views_raw)
        unique_labels, labels_encoded = np.unique(labels_int, return_inverse=True)
        self.num_classes = int(unique_labels.size)
        self.label_values = unique_labels.astype(np.int64)
        self.view_dims = [view.shape[1] for view in views_raw]
        self.labels = torch.from_numpy(labels_encoded.astype(np.int64))

        mask_np = get_mask(
            V=self.num_views,
            N=self.num_samples,
            inCP=missing_rate,
            seed=seed,
        )
        self.mask = torch.from_numpy(mask_np)
        self.requested_missing_rate = float(missing_rate)
        self.actual_missing_rate = float(np.mean(mask_np == 0))
        self.actual_missing_rates = np.mean(mask_np == 0, axis=0).tolist()

        # Fit each scaler only on observed rows; missing rows remain zero.
        self.views: List[Union[torch.Tensor, _SparseStandardizedView]] = []
        self.scalers: List[StandardScaler] = []
        for v in range(self.num_views):
            raw_v = views_raw[v]
            observed_idx = np.where(mask_np[:, v] == 1)[0]
            if sparse.issparse(raw_v):
                # Compute the same mean/variance on observed rows, including
                # implicit zeros, without allocating a dense full view.
                scaler = StandardScaler(with_mean=False).fit(raw_v[observed_idx])
                self.views.append(_SparseStandardizedView(raw_v, mask_np[:, v] == 1, scaler))
                self.scalers.append(scaler)
                continue
            scaler = StandardScaler()
            norm_v = np.zeros_like(raw_v, dtype=np.float32)
            norm_v[observed_idx] = scaler.fit_transform(raw_v[observed_idx])
            self.views.append(torch.from_numpy(norm_v))
            self.scalers.append(scaler)

        print(
            f"Multi-view dataset loaded: {self.num_samples} samples, {self.num_views} views, {self.num_classes} classes."
        )
        print(f"View Feature Dimensions: {self.view_dims}")
        print(
            f"Requested Missing Rate: {self.requested_missing_rate * 100:.2f}%, "
            f"Actual Missing Rate: {self.actual_missing_rate * 100:.2f}%"
        )
        print(f"Actual Missing Rates per View: {[round(rate, 6) for rate in self.actual_missing_rates]}")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, Union[List[torch.Tensor], torch.Tensor, int]]:
        return {
            # 缺失样本对应位置已经严格被置 0，模型绝对看不到真实值
            "views": [self.views[v][index] for v in range(self.num_views)],
            "mask": self.mask[index],          # 掩码向量 [V]
            "label": int(self.labels[index]),  # 真实类别
            "index": int(index),              # 全局样本索引
        }


def multiview_collate_fn(batch: List[Dict]) -> Dict[str, Union[List[torch.Tensor], torch.Tensor]]:
    """将 Batch 内的数据规整为 Tensor 列表。"""
    num_views = len(batch[0]["views"])

    views = [
        torch.stack([sample["views"][v] for sample in batch])
        for v in range(num_views)
    ]
    masks = torch.stack([sample["mask"] for sample in batch])
    labels = torch.as_tensor([sample["label"] for sample in batch], dtype=torch.long)
    indices = torch.as_tensor([sample["index"] for sample in batch], dtype=torch.long)

    return {
        "views": views,      # List of [B, D_v]
        "mask": masks,        # [B, V]
        "labels": labels,    # [B]
        "indices": indices,  # [B]
    }


def create_dataloader(
    dataset: MultiViewDataset,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 0,
    drop_last: bool = False,
) -> DataLoader:
    """Batch any MultiViewDataset using the shared multi-view output format."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=multiview_collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=drop_last,
    )


def get_dataloader(
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    missing_rate: float = 0.0,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 0,
    seed: int = 42,
    drop_last: bool = False,
    dataset_name: Union[str, Path] = "Mfeat",
) -> Tuple[DataLoader, MultiViewDataset]:
    """Load a named MAT dataset and build a masked Dataset and DataLoader.

    dataset_name accepts the six benchmark datasets Handwritten/Mfeat, Scene15,
    ALOI_100, COIL20, synthetic3d and LandUse-21, or another MAT filename.
    Sparse views are materialized only per sample.
    Relative filenames are resolved under data_dir; absolute paths are accepted.
    Common feature/label keys are detected by load_mat_views automatically.
    The default remains Mfeat for compatibility with existing callers.
    """
    aliases = {"mfeat": "Mfeat.mat", "handwritten": "Mfeat.mat",
               "scene15": "Scene15.mat", "aloi_100": "ALOI_100.mat",
               "coil20": "COIL20.mat", "synthetic3d": "synthetic3d.mat",
               "landuse-21": "LandUse-21.mat"}
    requested = Path(dataset_name)
    if (requested.name == str(requested) and requested.stem.lower() in aliases
            and requested.suffix.lower() in {"", ".mat"}):
        requested = Path(aliases[requested.stem.lower()])
    elif not requested.suffix:
        requested = requested.with_suffix(".mat")
    if requested.suffix.lower() != ".mat":
        raise ValueError("dataset_name must name a MAT dataset (.mat)")
    views, labels = load_mat_views(Path(data_dir) / requested)
    dataset = MultiViewDataset(views, labels, missing_rate=missing_rate, seed=seed)
    return create_dataloader(dataset, batch_size, shuffle, num_workers, drop_last), dataset


if __name__ == "__main__":
    loader, ds = get_dataloader(missing_rate=0.3, batch_size=32)
    batch = next(iter(loader))
    print("\n[Batch Data Loaded Successfully]")
    print(f"Views count: {len(batch['views'])}")
    print(f"View 0 tensor shape: {batch['views'][0].shape}")
    print(f"Mask tensor shape:   {batch['mask'].shape}")
    print(f"First sample mask:   {batch['mask'][0].tolist()}")
