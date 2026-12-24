import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_curve,
)


def calibrate(y, p):
    precision, recall, threshold = precision_recall_curve(y, p)
    return threshold[
        np.argmax((2 * precision * recall / (precision + recall + 1e-12))[:-1])
    ]


def evaluate(y, p, t, threshold):
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    pred = p >= threshold

    def score(mask):
        return f1_score(y[mask], pred[mask], zero_division=0)

    pre, post = score(t < 43), score(t >= 43)
    return dict(
        threshold=threshold,
        F1=score(t >= 41),
        AP=average_precision_score(y, p),
        recall01=tpr[fpr <= 0.01].max(),
        pre=pre,
        post=post,
        drop=pre - post,
    )
