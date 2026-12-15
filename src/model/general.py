from src.model.llm import LLMClassifier
from src.model.slm import SLMClassifier
from src.model.traditional import TraditionalClassifier


def getClassifier(model_config, dataset):
    _type = model_config.type

    if _type == 'llm':
        return LLMClassifier(model_config, dataset)
    if _type == 'slm':
        return SLMClassifier(model_config, dataset)
    if _type == 'traditional':
        return TraditionalClassifier(model_config, dataset)

    raise ValueError(f"Unknown model type: {_type}")
