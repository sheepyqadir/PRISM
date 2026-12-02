import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def compute_best_prf(y_true: np.ndarray, scores: np.ndarray):
    precisions, recalls, _ = precision_recall_curve(y_true, scores)
    denom = precisions + recalls
    f1s = np.divide(2.0 * precisions * recalls, denom, out=np.zeros_like(denom), where=denom > 0)
    best_idx = int(np.argmax(f1s))
    aupr = float(average_precision_score(y_true, scores))
    return float(precisions[best_idx]), float(recalls[best_idx]), float(f1s[best_idx]), aupr
