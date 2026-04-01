"""
Generator
"""

import torch
import torch.nn as nn
import transformers


class Generator(nn.Module):
    def __init__(self,
        model_name: str = "deepseek-ai/deepseek-math-7b-rl",
        device: str = "cuda"
    ):
        """
        The generator is a model that is used to generate statements.
        For statements, they can be either informal or formal.
        [informal statement, formal statement] -generator-> [formal statement, informal statement]
        ---
        Loss for generator:
            - adversarial loss
            - cycle loss
            - identity loss
        ---
        Reward for generator:
            - R_adv = P(D(G(x)))
            - R_cycle = -Distance(G_F2I(G_I2F(x)), x)
            - R_id = -Distance(G_I2F(f_real), f_real)

        Args:
            model_name: The name of the pre-trained model to use.
        """
        super().__init__()
        self.model = transformers.AutoModelForCausalLM.from_pretrained(model_name).to(device)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)
    
    def generate(self, x: torch.Tensor, *args, **kwargs):
        return self.model.generate(x, *args, **kwargs)
    
    def forward(self, x: torch.Tensor, *args, **kwargs):
        return self.model(x, *args, **kwargs)
    
