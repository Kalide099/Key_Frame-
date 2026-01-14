from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass(frozen=True)
class Selection:
    sampled_index: int
    cluster_id: int
    distance: float


def _pairwise_l2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # returns distances from each row of a to each row of b
    # shape: (a_n, b_n)
    a2 = np.sum(a * a, axis=1, keepdims=True)
    b2 = np.sum(b * b, axis=1, keepdims=True).T
    return np.sqrt(np.maximum(a2 + b2 - 2.0 * (a @ b.T), 0.0))


def select_keyframes_kmeans(
    embeddings: np.ndarray,
    timestamps_sec: list[float],
    num_keyframes: int,
    min_time_delta: float = 0.0,
    random_state: int = 42,
) -> list[Selection]:
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be 2D (n_samples, n_features)")
    n = embeddings.shape[0]
    if n == 0:
        return []

    k = max(1, min(int(num_keyframes), n))

    # Normalize embeddings improves clustering stability
    emb = embeddings.astype(np.float32, copy=False)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-8)

    kmeans = MiniBatchKMeans(
        n_clusters=k,
        random_state=random_state,
        batch_size=min(4096, n),
        n_init="auto",
        reassignment_ratio=0.01,
    )
    labels = kmeans.fit_predict(emb)
    centers = kmeans.cluster_centers_

    # Pick nearest sampled frame to each center
    dists = _pairwise_l2(centers, emb)  # (k, n)
    picks: list[Selection] = []
    used = set()

    for cluster_id in range(k):
        order = np.argsort(dists[cluster_id])
        chosen = None
        for idx in order:
            if int(idx) in used:
                continue
            chosen = int(idx)
            break
        if chosen is None:
            continue
        used.add(chosen)
        picks.append(Selection(sampled_index=chosen, cluster_id=cluster_id, distance=float(dists[cluster_id, chosen])))

    # Sort by time to produce a chronological summary
    picks.sort(key=lambda s: timestamps_sec[s.sampled_index])

    if min_time_delta and min_time_delta > 0:
        filtered: list[Selection] = []
        last_t = None
        for sel in picks:
            t = timestamps_sec[sel.sampled_index]
            if last_t is None or (t - last_t) >= min_time_delta:
                filtered.append(sel)
                last_t = t
        picks = filtered

    return picks
