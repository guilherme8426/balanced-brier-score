import time

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GridSearchCV

from src.model.traditionalhelpers import base_estimators, default_params


class TraditionalClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, model_config, dataset):

        self.model_config = model_config
        self.model_name = self.model_config.model_tag
        self.dataset = dataset

        self.model = base_estimators[self.model_name]
        self.params = default_params[self.model_name].copy()
        self.model.set_params(**self.params)

        self.grid_time = 0

        print(self.model)

    def fit(self, X, y=None, X_val=None, y_val=None):

        # Grid search com validacao cruzada no treino
        if 'cv' in self.model_config.training_args:
            if 'n_jobs' in self.model_config.training_args:
                n_jobs = self.model_config.training_args.n_jobs
            else:
                n_jobs = -1

            tunning = [dict(self.model_config.training_args.tuning_params)]

            t_init = time.time()

            gs = GridSearchCV(self.model, tunning,
                              n_jobs=n_jobs,
                              cv=self.model_config.training_args.cv,
                              verbose=1,
                              scoring='f1_micro')

            gs.fit(X, y)
            print(gs.best_score_, gs.best_params_)

            self.model.set_params(**gs.best_params_)

            self.grid_time = time.time() - t_init

        print(self.model)
        self.model = clone(self.model)

        print('Fitting')
        t_init = time.time()
        self.model.fit(X, y)
        self._time_to_train = time.time() - t_init
        self._time_to_train += self.grid_time

        return self

    def predict(self, X, y=None):
        print('Predicting')
        t_init = time.time()
        self.y_pred = self.model.predict(X)
        self._time_to_predict = time.time() - t_init
        return self.y_pred

    def predict_proba(self, X, y=None):
        print('Predicting')
        t_init = time.time()
        proba = self.model.predict_proba(X)
        self._time_to_predict = time.time() - t_init
        return proba
