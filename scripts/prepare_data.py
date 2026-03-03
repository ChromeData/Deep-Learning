import os
import pickle
import numpy as np
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(BASE_DIR, "prepared_data")
os.makedirs(OUT_DIR, exist_ok=True)

def unpickle(file_path: str) -> dict:
    with open(file_path, "rb") as fo:
        return pickle.load(fo, encoding="bytes")

def reshape_images(flat: np.ndarray) -> np.ndarray:
    x = flat.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return x

def main():
    cifar_dir = os.path.join(BASE_DIR, "cifar-10-batches-py")

    print("Loading CIFAR-10 from:", cifar_dir)

    train_data = []
    train_labels = []

    for i in range(1, 6):
        batch = unpickle(os.path.join(cifar_dir, f"data_batch_{i}"))
        train_data.append(batch[b"data"])
        train_labels.extend(batch[b"labels"])

    X_train_full = np.concatenate(train_data, axis=0)
    y_train_full = np.array(train_labels)

    test_batch = unpickle(os.path.join(cifar_dir, "test_batch"))
    X_test_flat = test_batch[b"data"]
    y_test = np.array(test_batch[b"labels"])

    X_train_full = reshape_images(X_train_full).astype("float32") / 255.0
    X_test = reshape_images(X_test_flat).astype("float32") / 255.0

    X_train_full = X_train_full[:1000]
    y_train_full = y_train_full[:1000]

    X_test = X_test[:200]
    y_test = y_test[:200]

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42
    )

    print("Shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

    np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(OUT_DIR, "X_val.npy"), X_val)
    np.save(os.path.join(OUT_DIR, "y_val.npy"), y_val)
    np.save(os.path.join(OUT_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(OUT_DIR, "y_test.npy"), y_test)

    print("Prepared dataset saved successfully.")

if __name__ == "__main__":
    main()