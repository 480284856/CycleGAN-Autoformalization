"""
Discriminator
"""

import torch
import transformers
import torch.nn as nn

class Discriminator(nn.Module):
    def __init__(self,
        model_name: str = "AnReu/albert-for-math-ar-base-ft",
        tokenizer_name: str = "albert-base-v2",
        device: str = "cuda"
    ):
        """
        The discriminator is a model that is used to distinguish between real and fake statements.
        For statements, they can be either informal or formal.
        [informal statement, formal statement] -discriminator-> [0, 1]
        0 means informal, 1 means formal.

        Args:
            model_name: The name of the pre-trained model to use.
        """
        super().__init__()
        self.model = transformers.AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_name)
    
    def forward(self, x: torch.Tensor, *args, **kwargs):
        return self.model(x, *args, **kwargs)