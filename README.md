# Balanced Brier Score

Code and data for [**When High Accuracy Hides Poor Calibration: Rethinking Confidence Evaluation in Transformer-Based Text Classification with Balanced Brier Score**](https://aclanthology.org/2026.acl-long.2128/) (ACL 2026).

A classifier that is almost always right can get a good Brier Score (BS) or Expected Calibration Error (ECE) even when it is just as confident in its mistakes. The **Balanced Brier Score (BBS)** makes this visible: within each confidence bin, it samples the same number of correct and incorrect predictions, then computes the Brier Score on that balanced set. Lower is better. A bin with only correct or only incorrect predictions is kept whole.

## What is here

| Path | Contents |
|---|---|
| `classification.py`, `src/` | Training and prediction |
| `conf/` | One config per model and per dataset |
| `scripts/train.sh` | Runs every model, dataset and fold |
| `settings/` | Package versions and a script that creates the environment |
| `resources/datasets/` | The six datasets, split into 10 folds (train, validation, test), with TF-IDF features |
| `analysis/` | Calibration, tables and figures |

Results are not included. The steps below generate them.

**Models:** Logistic Regression over TF-IDF, RoBERTa, and four LLMs fine-tuned with 4-bit LoRA: Llama 3.1 8B, Mistral 7B v0.1, Gemma 7B and Qwen3 8B.

| Dataset | Documents | Classes |
|---|---|---|
| `sentistrength_digg_2L` | 782 | 2 |
| `sentistrength_myspace_2L` | 834 | 2 |
| `sentistrength_bbc_2L` | 752 | 2 |
| `trec` | 5,952 | 6 |
| `twitter` | 6,997 | 6 |
| `ohsumed` | 18,302 | 23 |

## Setup

This needs Python 3.10. The script creates `settings/env` with everything used here: training, calibration and notebooks.

```bash
bash settings/setup_env.sh
source settings/env/bin/activate
```

RoBERTa and the LLMs need a CUDA GPU. Llama 3.1 and Gemma are gated on Hugging Face: request access to them, then run `huggingface-cli login` or set the `HF_TOKEN` environment variable.

## Reproducing the analysis

**1. Train.** Finished folds are skipped, so you can stop and restart.

```bash
bash scripts/train.sh

# or only part of it
MODELS="lr roberta" DATASETS="trec" FOLDS="0 1" bash scripts/train.sh
```

Probabilities, predictions and metrics go to `resources/output/<model>/<dataset>/`.

**2. Calibrate.** This fits Temperature Scaling on the validation set of each fold and applies it to the test set.

```bash
python analysis/gera_calibracao.py
```

**3. Tables and figures.** Open these from inside `analysis/`:

- `Tabela.ipynb`: Macro-F1, BS, ECE and BBS, with paired t-tests, plus BBS after Temperature Scaling
- `Graficos.ipynb`: calibration curves and confidence histograms

The notebooks expect all six models, six datasets and ten folds.

## Citation

```bibtex
@inproceedings{fonseca-etal-2026-high,
    title = "When High Accuracy Hides Poor Calibration: Rethinking Confidence Evaluation in Transformer-Based Text Classification with Balanced Brier Score",
    author = "Fonseca, Guilherme  and
      Prenassi, Gabriel  and
      Cunha, Washington  and
      Rocha, Leonardo Chaves Dutra da  and
      Gon{\c{c}}alves, Marcos Andr{\'e}",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.acl-long.2128/",
    doi = "10.18653/v1/2026.acl-long.2128",
    pages = "45888--45900",
    ISBN = "979-8-89176-390-6"
}
```

## License

The code is under the [MIT License](LICENSE). The datasets come from third parties and keep their original terms.
