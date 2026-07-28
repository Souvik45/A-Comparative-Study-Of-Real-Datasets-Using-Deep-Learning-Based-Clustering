<div align="center">

# Deep Spectral Clustering

**Autoencoder-boosted spectral clustering, benchmarked on MNIST & Fashion-MNIST**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-cross--checked-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

</div>

---

This repository accompanies the paper **"Deep Spectral Clustering"**
(*Sohini Debnath, Soumili Ghosh, Souvik Samanta* — Electronics and Communication Sciences Unit,
Indian Statistical Institute, Kolkata).

We show that feeding a deep autoencoder's learned embedding into spectral clustering — instead of
raw pixels or PCA-reduced features — gives a large, consistent jump in clustering quality, on
**MNIST** and **Fashion-MNIST**. Both spectral clustering and K-Means are implemented **from
scratch** (numpy only) and cross-checked against scikit-learn.

## Table of Contents

- [Highlights](#highlights)
- [Visualizations](#visualizations)
- [Method](#method)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Requirements](#requirements)
- [Usage](#usage)
- [Citation](#citation)

## Highlights

- 🧠 Autoencoder embedding lifts MNIST spectral clustering from **~0.47 ARI → ~0.76 ARI**
- 🔁 Full pipeline compares **Raw pixels → PCA → Autoencoder**, each through **K-Means** and
  **Spectral Clustering**, both implemented from scratch
- ✅ Every from-scratch result is cross-checked against scikit-learn
- 📊 t-SNE visualizations make the separation gain visually obvious, not just numerical

## Visualizations

> Generated directly from the notebooks — see [Usage](#usage) for the one-cell script that
> exports all of these automatically.

### t-SNE: Ground Truth vs. Clusters (MNIST, Autoencoder Features)

<p align="center">
  <img src="visualizations/mnist/06_tsne_kmeans_autoencoder.png" width="90%">
</p>

### Raw vs. PCA vs. Autoencoder — Side by Side

<table>
<tr>
  <td align="center"><b>Raw Pixels</b><br><img src="visualizations/mnist/03_tsne_kmeans_raw.png" width="100%"></td>
  <td align="center"><b>PCA</b><br><img src="visualizations/mnist/04_tsne_kmeans_pca.png" width="100%"></td>
</tr>
<tr>
  <td align="center" colspan="2"><b>Autoencoder Embedding</b><br><img src="visualizations/mnist/06_tsne_kmeans_autoencoder.png" width="60%"></td>
</tr>
</table>

### Spectral Clustering — Fashion-MNIST

<table>
<tr>
  <td align="center"><b>Raw Pixels</b><br><img src="visualizations/fashion_mnist/08_tsne_spectral_raw.png" width="100%"></td>
  <td align="center"><b>Autoencoder Embedding</b><br><img src="visualizations/fashion_mnist/10_tsne_spectral_autoencoder.png" width="100%"></td>
</tr>
</table>

### Autoencoder Training & Results Summary

<table>
<tr>
  <td align="center"><b>Reconstruction Loss</b><br><img src="visualizations/mnist/05_autoencoder_loss_curve.png" width="100%"></td>
  <td align="center"><b>K-Means: ARI/NMI across features</b><br><img src="visualizations/mnist/07_kmeans_results_barchart.png" width="100%"></td>
</tr>
</table>

<p align="center">
  <img src="visualizations/mnist/12_kmeans_vs_spectral_comparison.png" width="70%">
  <br><i>K-Means vs. Spectral Clustering, across feature representations</i>
</p>

<details>
<summary><b>See all 12 exported figures per dataset</b></summary>

| # | File | Description |
|---|------|--------------|
| 01 | `01_sample_digit_grid.png` | Sample images, 2 per class |
| 02 | `02_class_distribution.png` | Class balance in the evaluation subset |
| 03 | `03_tsne_kmeans_raw.png` | t-SNE, ground truth vs. K-Means (raw pixels) |
| 04 | `04_tsne_kmeans_pca.png` | t-SNE, ground truth vs. K-Means (PCA) |
| 05 | `05_autoencoder_loss_curve.png` | Autoencoder train/val reconstruction loss |
| 06 | `06_tsne_kmeans_autoencoder.png` | t-SNE, ground truth vs. K-Means (autoencoder) |
| 07 | `07_kmeans_results_barchart.png` | K-Means ARI/NMI, raw vs. PCA vs. autoencoder |
| 08 | `08_tsne_spectral_raw.png` | t-SNE, ground truth vs. Spectral (raw pixels) |
| 09 | `09_tsne_spectral_pca.png` | t-SNE, ground truth vs. Spectral (PCA) |
| 10 | `10_tsne_spectral_autoencoder.png` | t-SNE, ground truth vs. Spectral (autoencoder) |
| 11 | `11_spectral_results_barchart.png` | Spectral ARI/NMI, raw vs. PCA vs. autoencoder |
| 12 | `12_kmeans_vs_spectral_comparison.png` | Combined K-Means vs. Spectral comparison |

</details>

## Method

- **Autoencoder**: fully-connected `784 → 500 → 500 → 2000 → 10`, ReLU hidden layers, linear
  bottleneck, sigmoid output. Trained with Adam, 50 epochs, batch size 256, in TensorFlow/Keras,
  on the full 70,000-image pool.
- **Clustering**: K-Means and Spectral Clustering implemented **from scratch**. Spectral
  Clustering uses an RBF-weighted k-NN affinity graph with bandwidth set via the median
  heuristic (no per-dataset hand-tuning).
- **Evaluation**: class-balanced subset of 500 samples/class (5,000 total), scored with ARI and
  NMI, cross-checked against scikit-learn, visualized with t-SNE (ground truth vs. predicted
  clusters, Hungarian-aligned for display).

## Results

| Dataset | Features | ARI | NMI |
|---|---|---|---|
| MNIST | Raw / PCA | ~0.46 – 0.48 | — |
| MNIST | Autoencoder embedding | **~0.76** | ~0.82 – 0.83 |
| Fashion-MNIST | Raw / PCA | 0.4372 | 0.6403 |
| Fashion-MNIST | Autoencoder embedding | **0.5380** | 0.6892 |

Full per-branch tables (Raw / PCA / Autoencoder × K-Means / Spectral), % ARI and % NMI
improvement columns, and the scikit-learn cross-check numbers are all in the notebooks.

## Repository Structure

```
deep-spectral-clustering/
├── README.md
├── MNIST_final.ipynb
├── FashionMNIST_final.ipynb
└── visualizations/
    ├── mnist/
    │   ├── 01_sample_digit_grid.png
    │   ├── ...
    │   └── 12_kmeans_vs_spectral_comparison.png
    └── fashion_mnist/
        ├── 01_sample_digit_grid.png
        ├── ...
        └── 12_kmeans_vs_spectral_comparison.png
```

## Requirements

```
numpy
matplotlib
seaborn
scikit-learn
tensorflow
```

## Usage

1. Open a notebook in Google Colab or Jupyter.
2. Run all cells top to bottom.
3. To export every figure automatically, drop this cell right after the imports cell:

   ```python
   import os
   SAVE_DIR = "visualizations"
   os.makedirs(SAVE_DIR, exist_ok=True)
   _PLOT_NAMES = [
       "01_sample_digit_grid", "02_class_distribution", "03_tsne_kmeans_raw",
       "04_tsne_kmeans_pca", "05_autoencoder_loss_curve", "06_tsne_kmeans_autoencoder",
       "07_kmeans_results_barchart", "08_tsne_spectral_raw", "09_tsne_spectral_pca",
       "10_tsne_spectral_autoencoder", "11_spectral_results_barchart",
       "12_kmeans_vs_spectral_comparison",
   ]
   _counter = [0]
   _original_show = plt.show
   def _show_and_save(*args, **kwargs):
       fig = plt.gcf()
       idx = _counter[0]
       name = _PLOT_NAMES[idx] if idx < len(_PLOT_NAMES) else f"figure_{idx+1:02d}"
       fig.savefig(os.path.join(SAVE_DIR, f"{name}.png"), dpi=200, bbox_inches="tight")
       _counter[0] += 1
       return _original_show(*args, **kwargs)
   plt.show = _show_and_save
   ```

4. At the end of the notebook, zip and download:

   ```python
   import shutil
   from google.colab import files
   shutil.make_archive("visualizations", "zip", "visualizations")
   files.download("visualizations.zip")
   ```

5. Unzip into `visualizations/mnist/` (from `MNIST_final.ipynb`) and
   `visualizations/fashion_mnist/` (from `FashionMNIST_final.ipynb`) in the repo.

## Citation

```bibtex
@unpublished{debnath2026deepspectral,
  title  = {Deep Spectral Clustering},
  author = {Debnath, Sohini and Ghosh, Soumili and Samanta, Souvik},
  note   = {Electronics and Communication Sciences Unit, Indian Statistical Institute, Kolkata},
  year   = {2026}
}
```
