import argparse
import os

import yaml
from omegaconf import OmegaConf


def get_config(config_dir):
    with open(f"{config_dir}.yaml", 'r', encoding='utf-8') as stream:
        dados = yaml.safe_load(stream)
    return dados


def arguments_classification():
    parser = argparse.ArgumentParser(description='Automatic Text Classification.')
    parser.add_argument("--data_configuration", type=str, required=True)
    parser.add_argument("--model_configuration", type=str, required=True)
    parser.add_argument("--paths_configuration", type=str, default="conf/paths/default")

    parser.add_argument("--foldesp", type=int, required=True)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--overwrite", type=int, default=0)

    args = parser.parse_args()

    args.data = get_config(args.data_configuration)
    args.model = get_config(args.model_configuration)
    args.paths = get_config(args.paths_configuration)

    config = OmegaConf.create(vars(args))

    print(config.paths.output_dir_full_path)
    os.makedirs(config.paths.output_dir_full_path, exist_ok=True)

    return config
