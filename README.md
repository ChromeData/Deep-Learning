# CIFAR-10 Image Data Prep

**WGU D802 · Deep Learning**

Gets the CIFAR-10 image dataset (60,000 small color photos in 10 categories) ready for a neural network. The raw files are packed number lists, not images, so they need converting first.

## How it works

1. **Unpack:** reads the 5 training files and 1 test file and joins them together.
2. **Rebuild images:** turns each row of 3,072 numbers into a 32×32 color image.
3. **Scale:** converts pixel values from 0–255 to 0–1, which helps the network train smoothly.
4. **Split:** divides the training images into training and validation sets with a fixed seed, so the split is the same every run. The test set stays untouched.
5. **Save:** writes all six arrays to `.npy` files, so training can load them instantly.

Data prep is kept separate from training on purpose: every training run uses exactly the same inputs.

## Run it

```
python scripts/prepare_data.py
```

Put the extracted CIFAR-10 batch folder in the project root first. Output goes to `prepared_data/`.

## Files

- `scripts/prepare_data.py`: unpacking, reshaping, scaling and splitting
- `prepared_data/`: ready-to-use train, validation and test arrays
- `paper`: supporting material for the assessment

**Built with:** Python, NumPy
