"""IDX input, coding and prototype fitting shared with the previous study."""

from hashlib import sha256
import struct
import numpy as np

SEED = 72112028


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(path):
    with path.open("rb") as source:
        return sha256(source.read()).hexdigest()


def read_idx(root, hashes, partition, images):
    n = 60000 if partition == "train" else 10000
    name = partition + ("-images-idx3-ubyte" if images else "-labels-idx1-ubyte")
    path = root / "raw" / name
    require(digest(path) == hashes[name], f"Bad input checksum for {path}")
    expected = (2051, n, 28, 28) if images else (2049, n)
    size = len(expected) * 4
    with path.open("rb") as stream:
        require(
            stream.read(size) == struct.pack(">" + "I" * len(expected), *expected), name
        )
    return np.memmap(path, mode="r", dtype=np.uint8, offset=size, shape=expected[1:])


def permutation(values, *seed):
    return np.random.Generator(np.random.PCG64(list(seed))).permutation(values)


def encode(images):
    blocks = images.reshape(-1, 14, 2, 14, 2).sum(axis=(2, 4), dtype=np.uint16)
    return np.where(blocks.reshape(-1, 196) >= 512, 1, -1).astype(np.int8)


def centers(pool):
    result = pool[:16].copy()
    costs = []
    for _ in range(10):
        distances = np.count_nonzero(pool[:, None, :] != result[None, :, :], axis=2)
        assignment = distances.argmin(axis=1)
        costs.append(int(distances.min(axis=1).sum()))
        counts = np.stack([pool[assignment == j].sum(axis=0) for j in range(16)])
        result = np.where(counts == 0, result, np.sign(counts)).astype(np.int8)
    costs.append(
        int(
            np.count_nonzero(pool[:, None, :] != result[None, :, :], axis=2)
            .min(axis=1)
            .sum()
        )
    )
    require(
        all(b <= a for a, b in zip(costs, costs[1:])), "Training distance increased"
    )
    return result, costs


def train(root, hashes, i):
    images = read_idx(root, hashes, "train", True)
    labels = read_idx(root, hashes, "train", False)
    indices, pools, multi, losses = [], [], [], []
    for k in range(10):
        idx = permutation(np.flatnonzero(labels == k), SEED, i, 0, k)[:2001]
        require(idx.size == 2001, "Too few training images")
        pool = encode(images[idx])
        c, costs = centers(pool)
        indices.append(idx.tolist())
        pools.append(pool)
        multi.append(c)
        losses.append(costs)
    pool = np.stack(pools)
    rows = {
        "pair": pool[:, :2, :].reshape(-1, 196),
        "median": np.sign(pool.sum(axis=1)).astype(np.int8),
        "multi16": np.concatenate(multi),
    }
    train_codes = {p.tobytes() for p in pool.reshape(-1, 196)}
    return rows, train_codes, indices, losses
