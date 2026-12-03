"""Reading the .npy files of prepare_data.py / encode_data.py and feeding batches to the training loop."""
import queue
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class LatentDataset:
    """
    One split of one dataset, memory-mapped:

        <split>_vae.npy        float32 [N, 2C, H, W]   SD-VAE posterior, first half mean, second half std
        <split>_<encoder>.npy  float16 [N, 1 + T, D]   encoder tokens, token 0 = class token
        <split>_labels.npy     int64   [N]
        classes.txt            one class name per line
    """

    def __init__(self, data_dir, dataset, split, encoder, with_features=True):
        folder = Path(data_dir) / dataset
        self.dataset, self.split = dataset, split
        self.vae = np.load(folder / f"{split}_vae.npy", mmap_mode="r")
        self.labels = np.load(folder / f"{split}_labels.npy").astype(np.int32)
        self.feats = np.load(folder / f"{split}_{encoder}.npy", mmap_mode="r") if with_features else None
        self.classes = (folder / "classes.txt").read_text().splitlines()
        n = len(self.labels)
        if self.vae.ndim != 4 or len(self.vae) != n or self.vae.shape[1] % 2:
            raise ValueError(f"{folder}/{split}_vae.npy has shape {self.vae.shape}, expected [{n}, 2C, H, W]")
        if self.feats is not None and (self.feats.ndim != 3 or len(self.feats) != n):
            raise ValueError(f"{folder}/{split}_{encoder}.npy has shape {self.feats.shape}, expected [{n}, 1 + T, D]")
        if self.labels.min() < 0 or self.labels.max() >= len(self.classes):
            raise ValueError(f"{folder}: labels outside 0..{len(self.classes) - 1}")

    def __len__(self):
        return len(self.labels)

    def take(self, idx):
        """Rows `idx` as a dict of numpy arrays: vae (float32), y (int32) and, if loaded, feats (float16)."""
        out = {"vae": np.asarray(self.vae[idx]), "y": self.labels[idx]}
        if self.feats is not None:
            out["feats"] = np.asarray(self.feats[idx])
        return out


class EpochSampler:
    """
    Shuffled epochs without replacement, incomplete last batch dropped (as the SiT data loader).
    The batch of a step depends only on (seed, step), so a resumed run continues the same sequence.
    """

    def __init__(self, n, batch_size, seed):
        if n < batch_size:
            raise ValueError(f"the dataset has {n} samples, fewer than one batch of {batch_size}")
        self.n, self.batch_size, self.seed = n, batch_size, seed
        self.steps_per_epoch = n // batch_size
        self._epoch, self._perm = -1, None

    def indices(self, step):
        epoch, pos = divmod(step, self.steps_per_epoch)
        if epoch != self._epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.n)
            self._epoch = epoch
        return self._perm[pos * self.batch_size : (pos + 1) * self.batch_size]


@dataclass(frozen=True)
class Layout:
    """
    How one batch is processed: on `n_dev` GPUs, each doing `n_micro` forward/backward passes of `micro`
    samples. slots = n_dev * n_micro * micro >= batch_size; the slots beyond batch_size are padding with
    weight 0, so the gradient is exactly that of `batch_size` samples whatever the number of GPUs.
    """

    batch_size: int
    n_dev: int
    n_micro: int
    micro: int

    @property
    def slots(self):
        return self.n_dev * self.n_micro * self.micro


def make_layout(batch_size, n_dev, microbatch_size):
    per_dev = -(-batch_size // n_dev)
    n_micro = -(-per_dev // microbatch_size)
    return Layout(batch_size, n_dev, n_micro, -(-per_dev // n_micro))


def pad_to(batch, slots):
    """
    Repeat the first rows until every array has `slots` rows, and add `w`, the weight of each row
    (1 = real, 0 = padding), and `slot`, its position in the batch (the training step derives the row's
    random numbers from it).
    """
    n = len(batch["y"])
    fill = np.arange(slots) % n
    out = {k: v if slots == n else v[fill] for k, v in batch.items()}
    out["w"] = (np.arange(slots) < n).astype(np.float32)
    out["slot"] = np.arange(slots, dtype=np.int32)
    return out


class Prefetcher:
    """
    Builds the batches of consecutive steps in a background thread, so that reading from disk and copying
    to the GPU overlap with the training step. `make_batch(step)` returns the batch already on the device(s).
    """

    def __init__(self, make_batch, start, stop, depth=2):
        self._make_batch, self._queue, self._closed = make_batch, queue.Queue(maxsize=depth), threading.Event()
        self._thread = threading.Thread(target=self._work, args=(start, stop), daemon=True)
        self._thread.start()

    def _put(self, item):
        while not self._closed.is_set():
            try:
                return self._queue.put(item, timeout=0.2)
            except queue.Full:
                pass

    def _work(self, start, stop):
        try:
            for step in range(start, stop):
                if self._closed.is_set():
                    return
                self._put((step, self._make_batch(step)))
        except BaseException as error:  # handed to the training loop, which re-raises it
            self._put((None, error))

    def get(self, step):
        got, item = self._queue.get()
        if got is None:
            raise item
        assert got == step, f"prefetcher is at step {got}, the training loop at {step}"
        return item

    def close(self):
        self._closed.set()
        while self._thread.is_alive():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            self._thread.join(timeout=0.1)
