"""Baseline unmixing methods and metrics shared by all experiments."""
import numpy as np
from scipy.optimize import nnls

from generator import CLASSES


def fcls(img, E, delta=1e3):
    """Fully constrained least squares: a>=0, sum(a)=1 (sum via weighted row).

    img: (bands, H, W); E: (classes, bands). Returns (classes, H, W).
    """
    b, h, w = img.shape
    A = np.vstack([E.T, delta * np.ones((1, E.shape[0]))])
    Y = img.reshape(b, -1)
    out = np.empty((E.shape[0], Y.shape[1]))
    for i in range(Y.shape[1]):
        out[:, i], _ = nnls(A, np.append(Y[:, i], delta))
    return out.reshape(E.shape[0], h, w)


def rmse_per_class(pred, true):
    return {c: float(np.sqrt(((pred[k] - true[k]) ** 2).mean())) for k, c in enumerate(CLASSES)}


def fcls_shade(img, E, delta=1e3):
    """FCLS with a photometric shade endmember (all-zero spectrum), the standard
    SMA remedy for brightness variation. Shade fraction is dropped and the real
    class fractions are renormalised to sum to 1."""
    E_aug = np.vstack([E, np.zeros((1, E.shape[1]))])
    a = fcls(img, E_aug, delta)[:-1]
    return a / np.clip(a.sum(0, keepdims=True), 1e-9, None)
