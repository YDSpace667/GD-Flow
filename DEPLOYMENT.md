# GeoFlow-IMVC

This directory contains the main GD-Flow implementation for incomplete multi-view clustering.

## Requirements

Use Python 3.10 or 3.11 and install a PyTorch build compatible with your CUDA driver. Install the remaining dependencies with:

```bash
python -m pip install -r requirements.txt
```

The optional `faiss-cpu` dependency in `requirements-server.txt` enables approximate HNSW neighbor search. Without FAISS, the program uses memory-bounded exact chunked search.

## Run

From this directory, run five independent experiments by default. The runs use consecutive seeds beginning at `--seed`, and each run performs 100-epoch autoencoder pretraining followed by 200 epochs of frozen-autoencoder CFM and clustering-KL training:

```bash
python train.py --dataset Scene15 --missing-rate 0.5 --seed 1 --device cuda:0
```

Set `--num-runs` (or `--runs`) to change the number of independent runs. The program prints each run's final ACC/NMI/ARI and the mean ± standard deviation across runs, then saves the aggregate summary JSON under `runs/`.

Use `--device cpu` when CUDA is unavailable. Results and checkpoints are written to `runs/` by default.

## Included benchmark data

The `dataset/` directory contains the six datasets used in the paper. `Mfeat.mat` is loaded as Handwritten. The other included datasets are Scene15, synthetic3d, COIL20, LandUse-21, and ALOI_100.

## Main modules

- `train.py` runs the training and evaluation workflow.
- `dataloader.py` loads datasets, creates missing-view masks, and standardizes observed data.
- `models.py` defines autoencoders, geometric and prototype conditions, conditional flow networks, and Euler integration.
- `geometry_priors.py` builds sparse neighborhood graphs and cross-view consensus completion priors.
- `losses.py` implements reconstruction, conditional flow matching, and cluster-assignment consistency losses.
- `prototypes.py` initializes and periodically updates cluster prototypes.
- `evaluation.py` completes missing views and computes clustering results.
Run `python verify_server.py` to check CUDA availability, dataset loading, and a reconstruction-training step for each included MAT file.
