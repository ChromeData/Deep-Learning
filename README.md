**Overview**

This repository contains my completed submission for the WGU course **D802 – Deep Learning**.

The project applies deep learning to image classification using the **CIFAR-10** dataset, a standard benchmark of 32x32 color images across ten object categories. The repository implements the data preparation stage of the deep learning workflow: decoding the raw binary dataset, reshaping and normalizing image tensors, and producing clean train, validation, and test splits saved in a model-ready format.

Separating data preparation from model training is deliberate. It makes preprocessing auditable, keeps the splits fixed across every training run, and removes preprocessing time from the training loop.

**Scenario**

CIFAR-10 is distributed as serialized Python pickle batches containing flattened pixel arrays rather than usable image tensors. Before any neural network can be trained on it, the data must be decoded, restructured into proper image dimensions, scaled, and partitioned into non-overlapping sets for training, validation, and testing.

**Project Objectives**

-Decode the raw CIFAR-10 binary batch files into usable arrays

-Reshape flattened pixel data into correct image tensor dimensions

-Normalize pixel values into a range suitable for neural network training

-Produce reproducible, non-overlapping train, validation, and test splits

-Persist prepared data so that every training run consumes identical inputs

**Technical Implementation**

**Batch Decoding**
The five CIFAR-10 training batches and the test batch are deserialized with byte-level encoding and concatenated into unified feature and label arrays.

**Tensor Reshaping**
Each flattened 3072-value row is reshaped into channel-first form and then transposed into the height-width-channel layout expected by standard deep learning frameworks, producing 32x32x3 image tensors.

**Normalization**
Pixel values are cast to 32-bit float and scaled from the 0-255 integer range into the 0-1 range. Normalized inputs stabilize gradient magnitudes and improve convergence during training.

**Split Strategy**
The prepared training pool is divided into training and validation sets using a fixed random seed, guaranteeing that the same split is reproduced on every run. The test set is held out entirely and never touched during training or tuning.

**Persistence**
All six arrays are written to disk as NumPy binary files, allowing training scripts to load prepared tensors directly without repeating preprocessing.

**Skills Demonstrated**

-Deep learning data pipeline construction

-Image tensor manipulation, reshaping, and channel ordering

-Pixel normalization and input scaling for neural networks

-Reproducible train, validation, and test partitioning

-Binary dataset deserialization and decoding

-NumPy array persistence and efficient data handling

-Separation of preprocessing from model training for reproducibility

**How to Run**

```
python scripts/prepare_data.py
```

The script expects the extracted CIFAR-10 batch directory at the project root and writes prepared arrays to the prepared_data directory.

**Repository Contents**

-`scripts/prepare_data.py` – CIFAR-10 decoding, reshaping, normalization, and splitting

-`prepared_data/X_train.npy`, `y_train.npy` – Training images and labels

-`prepared_data/X_val.npy`, `y_val.npy` – Validation images and labels

-`prepared_data/X_test.npy`, `y_test.npy` – Held-out test images and labels

-`paper` – Supporting reference material for the assessment
