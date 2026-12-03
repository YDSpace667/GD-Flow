"""Check server dependencies, MAT loading, and one CUDA training step per dataset."""

from pathlib import Path
import platform

import torch
import numpy as np
import scipy
import sklearn

from dataloader import DEFAULT_DATA_DIR, get_dataloader
from losses import masked_reconstruction_loss
from models import AutoEncoders


def main():
    print(f"Python: {platform.python_version()}")
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    print(f"NumPy: {np.__version__}; SciPy: {scipy.__version__}; sklearn: {sklearn.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; verify the driver and CUDA-enabled PyTorch.")
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    try:
        import faiss
        print(f"FAISS: {faiss.__version__}")
    except ImportError:
        print("FAISS: unavailable; auto backend falls back to chunked search.")

    paths = sorted(Path(DEFAULT_DATA_DIR).glob("*.mat"))
    if not paths:
        raise FileNotFoundError(f"No MAT datasets in {DEFAULT_DATA_DIR}")
    for path in paths:
        loader, dataset = get_dataloader(
            dataset_name=path.name, missing_rate=0.5, batch_size=32,
            shuffle=False, seed=0,
        )
        batch = next(iter(loader))
        views = [x.to(device) for x in batch["views"]]
        mask = batch["mask"].to(device)
        model = AutoEncoders(len(views), [x.shape[1] for x in views], 64).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)
        reconstructions, _, _ = model(views, mask)
        loss = masked_reconstruction_loss(reconstructions, views, mask)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite loss for {path.name}")
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        print(f"PASS {path.name}: N={len(dataset)}, dims={[x.shape[1] for x in views]}, "
              f"CUDA reconstruction loss={loss.item():.6f}")
        del model, optimizer, views, mask, reconstructions, loss
    print("Server verification passed.")


if __name__ == "__main__":
    main()
