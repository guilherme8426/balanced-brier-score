import os

from src.model.general import getClassifier
from src.utils.arguments import arguments_classification
from src.utils.utils import cleanMemory, getdata, save_proba, save_results, set_seed_from_config


def main():

    config = arguments_classification()
    fold = config.foldesp
    output_dir = config.paths.output_dir_full_path
    set_seed_from_config(config)

    # Por padrao nao re-treina um fold ja concluido. Passar --overwrite 1 para regerar.
    measures_path = f"{output_dir}/measures.fold_{fold}.json"
    if os.path.exists(measures_path) and not int(config.overwrite):
        print(f"[skip] {measures_path} ja existe (use --overwrite 1 para regerar)")
        return

    X_train, y_train, X_test, y_test, X_val, y_val = getdata(config, fold)

    clf = getClassifier(config.model, config.data.dataset)

    clf.fit(X_train, y_train.tolist(), X_val, y_val)

    y_pred_proba = clf.predict_proba(X_test)
    save_results(config, y_test, y_pred_proba, clf._time_to_train, clf._time_to_predict, fold)

    # As probabilidades da validacao sao usadas para ajustar os calibradores
    if config.data.has_validation:
        y_val_proba = clf.predict_proba(X_val)
        save_proba(f"{output_dir}/proba.val.fold_{fold}.gz", y_val_proba, y_val)

    cleanMemory(clf)

    print("Done.")


if __name__ == "__main__":
    main()
