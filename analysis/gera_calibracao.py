"""Gera output_calibracao/<metodo>/Temperature Scaling/<base>/proba.fold_<f>.gz (lido pela Tabela 6).

Temperature Scaling do netcal: uma temperatura por fold, ajustada no proba.val e aplicada no teste.
Uso: python analysis/gera_calibracao.py
"""
import gzip
import os

import numpy as np
import scipy.sparse
from netcal.scaling import TemperatureScaling
from sklearn.datasets import dump_svmlight_file, load_svmlight_file

AQUI = os.path.dirname(os.path.abspath(__file__))
ENTRADA = os.path.join(AQUI, "..", "resources", "output")
SAIDA = os.path.join(AQUI, "output_calibracao")
NOME = "Temperature Scaling"

datasets = ["sentistrength_digg_2L", "sentistrength_myspace_2L", "sentistrength_bbc_2L", "ohsumed", "trec", "twitter"]
metodos = ["llama3.1-8B", "gemma-7b", "Mistral-7B-v0.1", "qwen3-8B", "roberta", "lr"]


def load_proba(file):
    with gzip.open(file, "rb") as filin:
        proba, y = load_svmlight_file(filin, zero_based=False)
    return proba.toarray(), y


for dataset in datasets:
    for metodo in metodos:
        dir_in = f"{ENTRADA}/{metodo}/{dataset}"
        dir_out = f"{SAIDA}/{metodo}/{NOME}/{dataset}"
        os.makedirs(dir_out, exist_ok=True)
        for fold in range(10):
            proba_test, y_test = load_proba(f"{dir_in}/proba.fold_{fold}.gz")
            proba_val, y_val = load_proba(f"{dir_in}/proba.val.fold_{fold}.gz")
            calibrator = TemperatureScaling()
            calibrator.fit(proba_val, y_val)
            proba_cal = calibrator.transform(proba_test)
            if proba_test.shape[1] == 2:  # no binario o netcal devolve so P(classe 1)
                proba_cal = np.vstack((1 - proba_cal, proba_cal)).T
            with gzip.open(f"{dir_out}/proba.fold_{fold}.gz", "wb") as filout:
                dump_svmlight_file(scipy.sparse.csr_matrix(proba_cal), y_test, filout, zero_based=False)
    print(dataset, "ok", flush=True)
