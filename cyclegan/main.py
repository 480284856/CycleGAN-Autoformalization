from discriminator import Discriminator
from generator import Generator
import torch
import torch.nn as nn
from trl_trainer import train_trl_ppo
from custom_ppo_trainer import train_custom_ppo
from copy import deepcopy

def train(use_trl=True):
    """
    Main training loop for CycleGAN RL Integration
    """
    print("Initializing Generators and Discriminators...")
    # Generators
    G_I2F = Generator(model_name="Qwen/Qwen3-0.6B") # Informal to Formal
    G_F2I = Generator(model_name="Qwen/Qwen3-0.6B") # Formal to Informal
    
    # We maintain frozen reference models to compute the KL penalty for PPO
    G_I2F_ref = deepcopy(G_I2F)
    G_I2F_ref.eval()
    
    G_F2I_ref = deepcopy(G_F2I)
    G_F2I_ref.eval()

    # Discriminators
    D_F = Discriminator() # Critic for Formal
    D_I = Discriminator() # Critic for Informal
    
    # Mocking dataloaders for illustration
    # Replace these with actual PyTorch DataLoaders yielding dictionaries with "input_ids"
    informal_dataloader = [{"input_ids": torch.randint(0, 1000, (4, 15))}]
    formal_dataloader = [{"input_ids": torch.randint(0, 1000, (4, 15))}]
    tokenizer = G_I2F.tokenizer

    epochs = 5
    
    for epoch in range(epochs):
        print(f"--- Epoch {epoch+1}/{epochs} ---")
        
        # -------------------------------------------------------------
        # STEP 1: Train Discriminators (Standard Supervised Learning)
        # -------------------------------------------------------------
        # (Assuming D optimizers are set up)
        print("Training Discriminators (D_F and D_I)...")
        # - Generate fakes: fake_F = G_I2F(real_I), fake_I = G_F2I(real_F)
        # - Train D_F on (real_F, 1) and (fake_F, 0)
        # - Train D_I on (real_I, 1) and (fake_I, 0)
        # ... discriminator training logic goes here ...
        
        # -------------------------------------------------------------
        # STEP 2: Train Generators using PPO
        # -------------------------------------------------------------
        print("Training Generators via PPO...")
        
        if use_trl:
            from trl import AutoModelForCausalLMWithValueHead
            
            # Wrap the base causals with value heads required by trl's PPOTrainer
            print("Wrapping with TRL Value Heads...")
            G_I2F_policy = AutoModelForCausalLMWithValueHead.from_pretrained(G_I2F.model.config._name_or_path)
            G_F2I_policy = AutoModelForCausalLMWithValueHead.from_pretrained(G_F2I.model.config._name_or_path)
            
            G_I2F_ref_policy = AutoModelForCausalLMWithValueHead.from_pretrained(G_I2F.model.config._name_or_path)
            G_F2I_ref_policy = AutoModelForCausalLMWithValueHead.from_pretrained(G_F2I.model.config._name_or_path)
            
            # Train G_I2F
            train_trl_ppo(
                generator_policy=G_I2F_policy,
                generator_ref=G_I2F_ref_policy,
                discriminator=D_F,
                generator_opposite=G_F2I, # Uses base generator for cycle
                tokenizer=tokenizer,
                dataloader=informal_dataloader,
                epochs=1
            )
            
            # Train G_F2I
            train_trl_ppo(
                generator_policy=G_F2I_policy,
                generator_ref=G_F2I_ref_policy,
                discriminator=D_I,
                generator_opposite=G_I2F,
                tokenizer=tokenizer,
                dataloader=formal_dataloader,
                epochs=1
            )
            
        else:
            print("Using Custom Vanilla PyTorch PPO Trainer...")
            # Train G_I2F
            train_custom_ppo(
                generator_model=G_I2F,
                discriminator=D_F,
                generator_opposite=G_F2I,
                tokenizer=tokenizer,
                dataloader=informal_dataloader,
                epochs=1
            )
            
            # Train G_F2I
            train_custom_ppo(
                generator_model=G_F2I,
                discriminator=D_I,
                generator_opposite=G_I2F,
                tokenizer=tokenizer,
                dataloader=formal_dataloader,
                epochs=1
            )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-custom-ppo", action="store_true", help="Use the custom PyTorch PPO instead of TRL")
    args = parser.parse_args()
    
    train(use_trl=not args.use_custom_ppo)