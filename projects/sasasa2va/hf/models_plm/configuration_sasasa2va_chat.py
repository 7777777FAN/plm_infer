import copy

import transformers
from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

from transformers.models.perception_lm.configuration_perception_lm import PerceptionLMConfig

logger = logging.get_logger(__name__)

class SaSaSa2VAChatConfigPLM(PerceptionLMConfig):
    model_type = 'sasasa2va_chat'

    def __init__(
            self,
            template=None,
            **kwargs
        ):
        super().__init__(**kwargs)
        self.template = template

    def to_dict(self):
        """
        Serializes this instance to a Python dictionary. Override the default [`~PretrainedConfig.to_dict`].

        Returns:
            `Dict[str, any]`: Dictionary of all the attributes that make up this configuration instance,
        """

        output = super().to_dict()
        output["template"] = self.template

        return output
