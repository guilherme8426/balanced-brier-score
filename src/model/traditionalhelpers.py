from sklearn.linear_model import LogisticRegression

base_estimators = {
    'lr': LogisticRegression(),
}

default_params = {
    'lr': {'penalty': 'l2', 'dual': False, 'tol': 0.0001, 'C': 1.0, 'fit_intercept': True,
           'intercept_scaling': 1, 'class_weight': None, 'random_state': None,
           'max_iter': 100, 'verbose': 0, 'warm_start': False, 'n_jobs': -1, 'l1_ratio': None},
}
