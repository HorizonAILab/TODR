import numpy as np

METRICS = ("1-HL", "1-OE", "1-Cov", "1-RL", "AP", "AUC", "F1")


def _inputs(scores, labels):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 2 or min(labels.shape) == 0 or scores.shape != labels.shape:
        raise ValueError("Scores and labels must be matching nonempty N x C matrices")
    if (
        not np.isfinite(labels).all()
        or not np.isin(labels, [-1, 0, 1]).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Scores must be finite; labels must be 0/1 or -1/1")
    return scores, labels > 0


def _ordered(scores, positive):
    order = np.argsort(scores, axis=1)[:, ::-1]
    return np.take_along_axis(scores, order, axis=1), np.take_along_axis(positive, order, axis=1)


def _average_precision_rows(positive):
    count = positive.sum(axis=1)
    ranks = np.arange(1, positive.shape[1] + 1, dtype=np.float64)
    numerator = (np.cumsum(positive, axis=1, dtype=np.int64) / ranks * positive).sum(axis=1)
    return np.divide(numerator, count, out=np.zeros(len(count), np.float64), where=count != 0)


def _macro_f1(prediction, positive):
    numerator = 2.0 * np.sum(prediction & positive, axis=0)
    denominator = prediction.sum(axis=0) + positive.sum(axis=0)
    return float(
        np.divide(
            numerator,
            denominator,
            out=np.zeros(len(denominator), np.float64),
            where=denominator != 0,
        ).mean()
    )


def do_metric(y_prob, label, threshold=0.5):
    scores, positive = _inputs(y_prob, label)
    ordered_scores, ordered_positive = _ordered(scores, positive)
    n, c = positive.shape
    prediction = scores > threshold
    worst_rank = (ordered_positive * np.arange(1, c + 1, dtype=np.int64)).max(axis=1)
    ranking_loss = np.zeros(n, np.float64)
    for i, (row, truth) in enumerate(zip(ordered_scores, ordered_positive)):
        p, q = int(truth.sum()), int((~truth).sum())
        if p and q:
            errors = q - np.searchsorted(row[~truth][::-1], row[truth], side="left")
            ranking_loss[i] = errors.sum(dtype=np.int64) / (p * q)
    total_positive = int(ordered_positive.sum())
    total_negative = n * c - total_positive
    auc = float("nan")
    if c > 1 and total_positive and total_negative:
        tp = np.cumsum(ordered_positive.sum(axis=0, dtype=np.int64))
        fp = n * np.arange(1, c + 1, dtype=np.int64) - tp
        tpr, fpr = tp / total_positive, fp / total_negative
        width = fpr[-1] - fpr[0]
        if np.isfinite(width) and width > 0:
            auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5) / width)
    return np.asarray(
        [
            1 - np.mean(prediction != positive),
            1 - np.mean(~positive[np.arange(n), scores.argmax(axis=1)]),
            1 - (worst_rank.mean() - 1) / c,
            1 - ranking_loss.mean(),
            _average_precision_rows(ordered_positive).mean(),
            auc,
            _macro_f1(prediction, positive),
        ],
        dtype=np.float64,
    )


def compute_average_precision_vec(scores, labels):
    scores, positive = _inputs(scores, labels)
    return _average_precision_rows(_ordered(scores, positive)[1])


def compute_average_precision(scores, labels):
    return float(compute_average_precision_vec(scores, labels).mean())


def macro_f1(scores, labels, threshold=0.5):
    scores, positive = _inputs(scores, labels)
    return _macro_f1(scores > threshold, positive)


def search_threshold(scores, labels):
    candidates = [0.5] + [float(t) for t in np.linspace(0.01, 0.95, 95) if not np.isclose(t, 0.5)]
    threshold = max(candidates, key=lambda t: macro_f1(scores, labels, t))
    return threshold, macro_f1(scores, labels, threshold)
