from sklearn.base import BaseEstimator, ClassifierMixin
from src.utils.misc import Documents, Classes
from src.model.llmhelpers import create_bnb_config, create_peft_config, compute_metrics
from src.model.llmdatahandle import prepare_training_datasets, prepare_inference_datasets

from transformers import TrainingArguments
from transformers import Trainer

from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer
import torch
import numpy as np
import time

class LLMClassifier(BaseEstimator, ClassifierMixin):

    def __init__(self, model_config, dataset):

        self.model_config = model_config
        self.dataset = dataset
        self.model_name = model_config['model_name']
        self.model_tag = model_config['model_tag'] 
        self.max_len = model_config['training_args']['max_len']
        self.learning_rate = float(model_config['training_args']['lr'])
        self.batch_size = model_config['training_args']['batch_size']
        self.num_max_epochs = model_config['training_args']['n_epochs']

        if 'lora' in model_config:
            self.lora_alpha = model_config['lora']['alpha']
            self.lora_dropout = model_config['lora']['dropout']
            self.lora_r = model_config['lora']['r']

        self.logging_dir = f"logs/{self.model_tag}/{self.dataset}/"
        print(self.logging_dir)

    def load_model(self, model_name, num_training_labels):
        """
        Loads model and model tokenizer

        :param model_name: Hugging Face model name
        :param bnb_config: Bitsandbytes configuration
        """

        print("Setting bnb config...")
        # Activate 4-bit precision base model loading
        peft_config = self.model_config['peft_config']
        bnb_config = create_bnb_config(load_in_4bit = peft_config['4bit']['load_in_4bit'], 
                                        bnb_4bit_use_double_quant = peft_config['4bit']['bnb_4bit_use_double_quant'], 
                                        bnb_4bit_quant_type = peft_config['4bit']['bnb_4bit_quant_type'] )

        print("Loading model...")

        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=num_training_labels, 
            torch_dtype="auto", 
            device_map="auto", 
            quantization_config = bnb_config,
        )

        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
                                                    model_name,
                                                  )

        # Set padding token as EOS token
        tokenizer.pad_token = tokenizer.eos_token 
        model.config.pad_token_id = model.config.eos_token_id 

        print("Model loaded!")

        return model, tokenizer

    def fit(self, X_train: Documents, y_train: Classes, 
            X_val: Documents = None, y_val: Classes = None):

        self._time_to_train = time.time()

        self.model, self.tokenizer = self.load_model(self.model_name, 
                                                     num_training_labels=len(list(set(y_train))))

        print(self.model_name)

        train_dataset, val_dataset = prepare_training_datasets(X_train, 
                                                               y_train, 
                                                               X_val, 
                                                               y_val, 
                                                               self.tokenizer, 
                                                               self.max_len)

        training_args = TrainingArguments(output_dir=self.logging_dir,                    
                    per_device_train_batch_size=self.batch_size, 
                    per_device_eval_batch_size=self.batch_size,
                    num_train_epochs=self.num_max_epochs, 
                    eval_strategy="epoch",
                    save_strategy="epoch",
                    learning_rate = self.learning_rate)

        if 'lora' in self.model_config:
            print('Configuring perf....')
            if self.model_name != 'Qwen/Qwen3-8B':
                peft_config = create_peft_config(r=self.lora_r, 
                                            lora_alpha=self.lora_alpha, 
                                            lora_dropout=self.lora_dropout, 
                                            bias=self.model_config['peft_config']['bias'],
                                            task_type=self.model_config['peft_config']['task_type'])
            if self.model_name == 'Qwen/Qwen3-8B':
                peft_config = create_peft_config(r=self.lora_r, 
                                            lora_alpha=self.lora_alpha, 
                                            lora_dropout=self.lora_dropout, 
                                            bias=self.model_config['peft_config']['bias'],
                                            target_modules="all-linear",
                                            task_type= "SEQ_CLS")

            self.model.add_adapter(peft_config, adapter_name="adapter_1")

        print(self.model)

        self.trainer = Trainer( 
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=compute_metrics     
        )

        self.trainer.train()

        self._time_to_train = time.time() - self._time_to_train

    def predict(self, X_test):

        self._time_to_predict = time.time()

        test_dataset = prepare_inference_datasets(X_test, self.tokenizer, self.max_len)

        predictions = self.trainer.predict(test_dataset)
        predictions = np.argmax(predictions.predictions, axis=-1)

        self._time_to_predict = time.time() - self._time_to_predict

        return predictions

    def softmax(self, x):

        return np.exp(x)/np.sum(np.exp(x),axis=1, keepdims=True)

    def predict_proba(self, X, isTest=True):

        if isTest:
            self._time_to_predict = time.time()

        test_dataset = prepare_inference_datasets(X, self.tokenizer, self.max_len)

        predictions = self.trainer.predict(test_dataset)
        predictions = predictions.predictions.tolist()

        if isTest:
            self._time_to_predict = time.time() - self._time_to_predict

        predictions = self.softmax(predictions)

        return predictions
