"""
Leitura das representacoes de texto (ex.: tfidf).

Cada split de cada fold fica em <folder>/<split><fold>.gz (svmlight comprimido),
com <split> in {train, test, val}. Cada arquivo contem (X, y).
"""

import os

import numpy as np
from sklearn.datasets import load_svmlight_file


def load_representation(folder, fold, split="train", n_features=None):
    """Carrega (X, y) de <folder>/<split><fold>.gz.

    n_features forca o numero de colunas; sem ele, e inferido pelo maior
    indice presente no arquivo.
    """
    path = os.path.join(folder, f"{split}{fold}.gz")
    return load_svmlight_file(path, dtype=np.float64, n_features=n_features)
