import os
import random

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
import torch
import gc
import time

from sklearn.metrics import confusion_matrix, f1_score
import json

import gzip
from sklearn.datasets import dump_svmlight_file
from src.utils.representation_io import load_representation

def set_seed(seed):
    """see: https://twitter.com/chaitjo/status/1394936019506532353/photo/1
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("Random seed setted.")

def set_seed_from_config(config):
    print(config)
    if "random_seed" in config:
        random_seed = config["random_seed"]
    else:
        random_seed = 123
        print(f"standart seed 123!")
    set_seed(random_seed)
    return random_seed

def get_raw_data_already_splitted_with_val(datadir, fold):

    df_train = pd.read_parquet(f"{datadir}/train_fold_{fold}.parquet")
    df_train['text'] = df_train['text'].str.replace(r'[\n\t\r\\]', ' ',regex=True)
    X_train = list(df_train.text.values)
    y_train = list(df_train.label.values)

    df_test = pd.read_parquet(f"{datadir}/test_fold_{fold}.parquet")
    df_test['text'] = df_test['text'].str.replace(r'[\n\t\r\\]', ' ',regex=True)
    X_test = list(df_test.text.values)
    y_test = list(df_test.label.values)

    df_val = pd.read_parquet(f"{datadir}/val_fold_{fold}.parquet")
    df_val['text'] = df_val['text'].str.replace(r'[\n\t\r\\]', ' ',regex=True)
    X_val = list(df_val.text.values)
    y_val = list(df_val.label.values)

    y_encoder = LabelEncoder().fit(y_train)
    y_train = y_encoder.transform(y_train)
    y_val = y_encoder.transform(y_val)
    y_test = y_encoder.transform(y_test)

    return X_train, y_train, X_test, y_test, X_val, y_val

def get_raw_data_already_splitted(datadir, fold):

    df_train = pd.read_parquet(f"{datadir}/train_fold_{fold}.parquet")
    df_train['text'] = df_train['text'].str.replace(r'[\n\t\r\\]', ' ',regex=True)
    X_train = list(df_train.text.values)
    y_train = list(df_train.label.values)

    df_test = pd.read_parquet(f"{datadir}/test_fold_{fold}.parquet")
    df_test['text'] = df_test['text'].str.replace(r'[\n\t\r\\]', ' ',regex=True)
    X_test = list(df_test.text.values)
    y_test = list(df_test.label.values)

    y_encoder = LabelEncoder().fit(y_train)
    y_train = y_encoder.transform(y_train)
    y_test = y_encoder.transform(y_test)

    return X_train, y_train, X_test, y_test

def get_encoded_representation(datadir, text_representation, fold):

    folder = f"{datadir.rstrip('/')}/{text_representation}"
    X_train, y_train = load_representation(folder, fold, split="train")
    X_test,  y_test  = load_representation(folder, fold, split="test")

    # Alinhamento de n_features entre treino e teste
    if X_train.shape[1] > X_test.shape[1]:
        X_test, y_test = load_representation(folder, fold, split="test", n_features=X_train.shape[1])
    elif X_train.shape[1] < X_test.shape[1]:
        X_train, y_train = load_representation(folder, fold, split="train", n_features=X_test.shape[1])

    y_encoder = LabelEncoder().fit(y_train)
    y_train = y_encoder.transform(y_train)
    y_test = y_encoder.transform(y_test)

    return X_train, y_train, X_test, y_test

def get_encoded_representation_with_val(datadir, text_representation, fold):

    folder = f"{datadir.rstrip('/')}/{text_representation}"
    X_train, y_train = load_representation(folder, fold, split="train")
    X_test,  y_test  = load_representation(folder, fold, split="test")
    X_val,   y_val   = load_representation(folder, fold, split="val")

    n_feature = max(X_train.shape[1], X_test.shape[1], X_val.shape[1])

    if n_feature > X_train.shape[1]:
        X_train, y_train = load_representation(folder, fold, split="train", n_features=n_feature)
    if n_feature > X_test.shape[1]:
        X_test, y_test = load_representation(folder, fold, split="test", n_features=n_feature)
    if n_feature > X_val.shape[1]:
        X_val, y_val = load_representation(folder, fold, split="val", n_features=n_feature)

    y_encoder = LabelEncoder().fit(y_train)
    y_train = y_encoder.transform(y_train)
    y_test = y_encoder.transform(y_test)
    y_val = y_encoder.transform(y_val)

    return X_train, y_train, X_test, y_test, X_val, y_val,


def getdata(config, fold):

    datadir = config.paths.DATA_DIR
    has_validation = config.data.has_validation
    text_representation = config.model.text_representation

    if has_validation == 1 and text_representation == "raw":
        X_train, y_train, X_test, y_test, X_val, y_val = get_raw_data_already_splitted_with_val(datadir, fold)
        return X_train, y_train, X_test, y_test, X_val, y_val.tolist()

    if has_validation == 0 and text_representation == "raw":
        X_train, y_train, X_test, y_test = get_raw_data_already_splitted(datadir, fold)
        return X_train, y_train, X_test, y_test, None, None

    if has_validation == 1 and 'load_representation' in config.model and config.model.load_representation:

        if not (os.path.exists(f"{datadir}/{text_representation}/train{fold}.gz") and \
                os.path.exists(f"{datadir}/{text_representation}/test{fold}.gz") and \
                os.path.exists(f"{datadir}/{text_representation}/val{fold}.gz") ) :

            raise Exception(f"Please, ensure you have train{fold}.gz and test{fold}.gz into the {datadir}/{text_representation}/ directory. Or change your config.model.text_representation to False.")

        X_train, y_train, X_test, y_test, X_val, y_val = get_encoded_representation_with_val(datadir, text_representation, fold) 
        return X_train, y_train, X_test, y_test, X_val, y_val

    if 'load_representation' in config.model and config.model.load_representation:

        if not (os.path.exists(f"{datadir}/{text_representation}/train{fold}.gz") and \
                os.path.exists(f"{datadir}/{text_representation}/test{fold}.gz") ) :

            raise Exception(f"Please, ensure you have train{fold}.gz and test{fold}.gz into the {datadir}/{text_representation}/ directory. Or change your config.model.text_representation to False.")

        X_train, y_train, X_test, y_test = get_encoded_representation(datadir, text_representation, fold) 
        return X_train, y_train, X_test, y_test


def save_proba(file, X, y):
    with gzip.open(file, 'w') as filout:
        dump_svmlight_file(X, y, filout, zero_based=False)

def save_results(config, y_test, y_pred_proba, time_train, time_predict, fold):

    outdir = config.paths.output_dir_full_path

    y_pred = np.argmax(y_pred_proba, axis=-1)
    pd.DataFrame(data={
         "y_test": y_test.tolist(),
         "y_pred": y_pred.tolist(),
    }).to_parquet(f"{outdir}/pred.fold_{fold}.parquet")

    micro = f1_score(y_true=y_test, y_pred=y_pred, average='micro')
    macro = f1_score(y_true=y_test, y_pred=y_pred, average='macro')
    print(micro, macro)
    cm = confusion_matrix(y_test, y_pred).tolist()

    data = {
        "micro": micro,
        "macro": macro,
        "confusion_matrix": cm,
        "time_train": time_train,
        "time_predict": time_predict,
    }

    with open(f"{outdir}/measures.fold_{fold}.json", 'w') as outfile:
        json.dump(data, outfile, indent=4)

    print("Saving proba...")
    save_proba(f"{outdir}/proba.fold_{fold}.gz", y_pred_proba, y_test)
    print("Proba Saved")


def cleanMemory(clf):
    del clf.model
    if hasattr(clf, 'trainer'):
        del clf.trainer
    torch.cuda.empty_cache()
    gc.collect()
    time.sleep(5)
