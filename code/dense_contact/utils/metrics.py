from __future__ import annotations

import numpy as np


def binary_auprc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.float32).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must have the same shape")
    if labels.size == 0:
        return 0.0
    positives = float(np.sum(labels > 0.0))
    if positives <= 0.0:
        return 0.0

    order = np.argsort(-scores)
    sorted_labels = (labels[order] > 0.0).astype(np.float32)
    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1.0 - sorted_labels)
    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / positives
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def topk_recall(labels: np.ndarray, scores: np.ndarray, *, k: int) -> float:
    labels = np.asarray(labels, dtype=np.float32).reshape(-1)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must have the same shape")
    if labels.size == 0:
        return 0.0
    k = max(1, min(int(k), labels.size))
    positive_total = float(np.sum(labels > 0.0))
    if positive_total <= 0.0:
        return 0.0
    topk = np.argpartition(-scores, k - 1)[:k]
    return float(np.sum(labels[topk] > 0.0) / positive_total)


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if x.size < 2:
        return 0.0
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom == 0.0:
        return 0.0
    return float(np.dot(x, y) / denom)

