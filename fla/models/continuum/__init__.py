from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from fla.models.continuum.configuration_continuum import ContinuumConfig
from fla.models.continuum.modeling_continuum import (
    ContinuumForCausalLM,
    ContinuumModel,
    ContinuumPreTrainedModel,
)

AutoConfig.register(ContinuumConfig.model_type, ContinuumConfig, exist_ok=True)
AutoModel.register(ContinuumConfig, ContinuumModel, exist_ok=True)
AutoModelForCausalLM.register(ContinuumConfig, ContinuumForCausalLM, exist_ok=True)

__all__ = [
    'ContinuumConfig',
    'ContinuumForCausalLM',
    'ContinuumModel',
    'ContinuumPreTrainedModel',
]
