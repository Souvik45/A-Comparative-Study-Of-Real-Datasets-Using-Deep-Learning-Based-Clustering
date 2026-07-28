# Deep Spectral Clustering

This repository contains the code accompanying the paper **"Deep Spectral Clustering"**
(Sohini Debnath, Soumili Ghosh, Souvik Samanta — Electronics and Communication Sciences Unit,
Indian Statistical Institute, Kolkata).

The project shows that combining a deep autoencoder with spectral clustering substantially
improves clustering quality over spectral clustering on raw pixels or PCA-reduced features,
evaluated on MNIST and Fashion-MNIST.

## Contents

- `MNIST_final.ipynb` — full pipeline (raw pixels / PCA / autoencoder embeddings, each run
  through from-scratch K-Means and Spectral Clustering) applied to MNIST.
- `FashionMNIST_final.ipynb` — the same pipeline applied to Fashion-MNIST.

## Method

- **Autoencoder**: fully-connected 784-500-500-2000-10 architecture, ReLU hidden layers,
  linear bottleneck, sigmoid output, trained with Adam for 50 epochs (batch size 256) in
  TensorFlow/Keras, on the full 70,000-image pool.
- **Clustering**: K-Means and Spectral Clustering implemented from scratch. Spectral
  Clustering uses an RBF-weighted k-NN affinity graph with bandwidth set via the median
  heuristic.
- **Evaluation**: class-balanced subset of 500 samples/class (5,000 total), scored with
  ARI and NMI, cross-checked against scikit-learn implementations, with t-SNE
  visualizations of ground truth vs. predicted clusters.

## Results

| Dataset       | Features            | ARI    | NMI    |
|---------------|----------------------|--------|--------|
| MNIST         | Raw / PCA            | ~0.46–0.48 | — |
| MNIST         | Autoencoder embedding| ~0.76  | ~0.82–0.83 |
| Fashion-MNIST | Raw / PCA            | 0.4372 | 0.6403 |
| Fashion-MNIST | Autoencoder embedding| 0.5380 | 0.6892 |

(scikit-learn cross-check figures and full per-branch tables are in the notebooks.)

## Requirements

- Python 3.x
- numpy, matplotlib, scikit-learn, tensorflow/keras

## Usage

Open either notebook in Jupyter or Google Colab and run all cells in order.
