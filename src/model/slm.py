from sklearn.base import BaseEstimator, ClassifierMixin
from src.utils.misc import Documents, Classes
import torch
import numpy as np
import time
from tqdm import tqdm
from torch.optim import Adam
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
from src.model.slmdatahandle import prepare_training_datasets, prepare_inference_datasets, prep_data

class SLMClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, model_config, dataset):

        self.model_config = model_config
        self.dataset = dataset
        self.model_name = model_config['model_name']
        self.model_tag = model_config['model_tag']
        self.max_len = model_config['training_args']['max_len']
        self.learning_rate = model_config['training_args']['lr']
        self.batch_size = model_config['training_args']['batch_size']
        self.num_max_epochs = model_config['training_args']['num_max_epochs']
        self.max_patience = model_config['training_args']['patience']

        self.weight_decay_rate = model_config['training_args']['weight_decay_rate']
        self.min_val_epoch_impro_delta = model_config['training_args']['min_val_epoch_impro_delta']
        self.max_grad_norm = model_config['training_args']['max_grad_norm']

        self.full_finetuning = True
        self.epoch_id = 0

        self.logging_dir = f"logs/{self.model_tag}/{self.dataset}/"
        print(self.logging_dir)

    def load_model(self, model_name, num_training_labels):

        print("Loading model...")

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_training_labels, 
            torch_dtype="auto", 
            device_map="auto", 
        )

        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name,
                                                  do_lower_case=False,
                                                  max_length = self.max_len)

        if self.model_tag == 'roberta' or self.model_tag == 'bart':
            tokenizer.add_prefix_space = True

        print("Model loaded!")

        return model, tokenizer

    def fit(self, X_train: Documents, y_train: Classes, X_val: Documents = None, y_val: Classes = None):
        """Fine-tuning of the pre-trained model.

        Parameters
        ----------
        :param X: Documents
            Documents for training.
        :param y: Classes
            Classes for each document in training.
        """
        gpu_id = 0
        self.device = torch.device(f'cuda:{gpu_id}')

        X_train, y_train, X_val, y_val = prep_data(X_train, y_train, X_val, y_val)

        self.num_classes = len(list(set(y_train)))
        print(self.num_classes)

        self._time_to_train = time.time()

        self.model, self.tokenizer = self.load_model(self.model_name, 
                                                     num_training_labels=len(list(set(y_train))))

        print(self.model_name)

        self.model.to(self.device)

        self.training_loss = []
        self.validation_loss = []
        patience = 0
        best_loss = None

        data_loader_train, data_loader_val = prepare_training_datasets(X_train, y_train, 
                                                                       X_val, y_val, 
                                                                       self.tokenizer, self.max_len, 
                                                                       self.batch_size)

        optimizer = self._set_optimizer()

        while self.epoch_id < self.num_max_epochs:
            self.epoch_id += 1

            self.model.train()

            print(f'epoch: {self.epoch_id}')

            tr_loss = 0
            nb_tr_steps = 0
            for batch in tqdm(data_loader_train, desc="Train"):

                batch = {k:v.type(torch.long).to(self.device) for k,v in batch.items()}
                outputs = self.model(**batch)
                loss, logits = outputs[:2]

                loss.backward()

                tr_loss += loss.item()
                nb_tr_steps += 1

                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(),
                                               max_norm=self.max_grad_norm)

                optimizer.step()
                optimizer.zero_grad()

            self.training_loss.append(tr_loss / nb_tr_steps)
            print(f'train loss: {tr_loss / nb_tr_steps:.4E}')

            self.model.eval()

            vl_loss = 0
            nb_vl_steps = 0
            for batch in tqdm(data_loader_val, desc = "Val"):

                with torch.no_grad():
                    batch = {k:v.type(torch.long).to(self.device) for k,v in batch.items()}
                    outputs = self.model(**batch)
                    loss, logits = outputs[:2]

                vl_loss += loss.item()
                nb_vl_steps += 1

            dev_loss = vl_loss / nb_vl_steps

            if best_loss is None or \
                dev_loss + float(self.min_val_epoch_impro_delta) < best_loss:

                best_loss = dev_loss
                print('val best loss updated: {:.4f}'.format(best_loss))
                # patience nao e zerada: as epocas sem melhora nao precisam ser consecutivas
            else:
                for param_group in optimizer.param_groups:
                    print(param_group['lr'])

                new_lr = optimizer.param_groups[0]['lr']/2
                for g in optimizer.param_groups:
                    g['lr'] = new_lr

                print('patience #{}: reducing the lr to {}'.format(patience, new_lr))
                if patience == self.max_patience:
                    break
                patience+=1

            print(f'val loss: {dev_loss:.4E}')
            self.validation_loss.append(dev_loss)

        self._time_to_train = time.time() - self._time_to_train

        return self

    def softmax(self, x):
        return np.exp(x)/np.sum(np.exp(x),axis=1, keepdims=True)

    def predict_proba(self, X: Documents, isTest=True):
        """Class probability prediction for new documents (using the fitted model).

        Parameters
        ----------
        :param X: Documents
            Documents for prediction.

        Returns
        ----------
        :return y_pred: numpy.ndarray
            Class probability predictions for each document in X.
        """
        if isTest:
            self._time_to_predict = time.time()

        data_loader_test = prepare_inference_datasets(X, self.tokenizer, self.max_len, self.batch_size)

        self.model.eval()

        torch_logits = []
        for batch in tqdm(data_loader_test, desc="Test"):

            with torch.no_grad():
                batch = {k:v.type(torch.long).to(self.device) for k,v in batch.items()}
                outputs = self.model(**batch)
                logits = outputs[0]

            logits = logits.detach().cpu().numpy()
            torch_logits.append(logits)

        torch_logits = np.concatenate(torch_logits)

        proba = self.softmax(torch_logits)

        if isTest:
            self._time_to_predict = time.time() - self._time_to_predict

        return proba

    def score(self, X, y, sample_weight=None):
        pass

    def _set_optimizer(self) -> Adam:
        """Setting the optimizer for the fit method.

        Returns
        ----------
        :return optimizer: Adam
            The Adam optimizer from torch.optim.
        """
        if self.full_finetuning:
            # Fine tune all layer parameters of the pre-trained model
            param_optimizer = list(self.model.named_parameters())
            no_decay = ['bias', 'gamma', 'beta']
            optimizer_grouped_parameters = [
                {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
                 'weight_decay_rate': self.weight_decay_rate},
                {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
                 'weight_decay_rate': 0.0}
            ]
        else:
            # Only fine tune classifier parameters
            param_optimizer = list(self.model.classifier.named_parameters())
            optimizer_grouped_parameters = [
                {'params': [p for n, p in param_optimizer]}
            ]

        optimizer = Adam(optimizer_grouped_parameters, lr=float(self.learning_rate))

        return optimizer
