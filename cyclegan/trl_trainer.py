import torch
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead
from reward_utils import compute_adversarial_reward, compute_cycle_reward, compute_identity_reward

def train_trl_ppo(generator_policy, generator_ref, discriminator, generator_opposite, tokenizer, dataloader, epochs=1):
    """
    Implementation 1: PPO using HuggingFace TRL
    
    Args:
        generator_policy: the Generator model wrapped in an Actor-Critic architecture 
                          (e.g., AutoModelForCausalLMWithValueHead)
        generator_ref: a frozen copy of the generator (to compute KL divergence against)
        discriminator: the target Discriminator
        generator_opposite: the opposite Generator used for Cycle Consistency
        tokenizer: tokenizes input/output
        dataloader: yields batches of real text
    """
    config = PPOConfig(
        model_name="deepseek-math",
        learning_rate=1.41e-5,
        mini_batch_size=4,
        batch_size=16,
        gradient_accumulation_steps=4
    )
    
    # We assume generator_policy is already wrapped with AutoModelForCausalLMWithValueHead
    ppo_trainer = PPOTrainer(
        config=config,
        model=generator_policy,
        ref_model=generator_ref,
        tokenizer=tokenizer
    )

    lambda_adv = 1.0
    lambda_cyc = 1.0
    lambda_id = 0.5
    
    for epoch in range(epochs):
        for batch in dataloader:
            # For simplicity, batch["input_ids"] is the input sequence
            query_tensors = [q for q in batch["input_ids"]]
            
            # 1. GENERATE
            # PPO Trainer expects generating responses one by one or in batch
            generation_kwargs = {
                "min_length": -1,
                "top_k": 0.0,
                "top_p": 1.0,
                "do_sample": True,
                "pad_token_id": tokenizer.pad_token_id,
                "max_new_tokens": 50
            }
            
            response_tensors = ppo_trainer.generate(query_tensors, return_prompt=False, **generation_kwargs)
            
            # Combine query and response context for evaluations
            batch_generated = [torch.cat([q, r]) for q, r in zip(query_tensors, response_tensors)]
            batch_generated_tensor = torch.nn.utils.rnn.pad_sequence(
                batch_generated, batch_first=True, padding_value=tokenizer.pad_token_id
            )
            
            # padded queries for evaluation
            batch_queries_tensor = torch.nn.utils.rnn.pad_sequence(
                query_tensors, batch_first=True, padding_value=tokenizer.pad_token_id
            )

            # 2. COMPUTE REWARDS
            # Adolescant adversarial reward
            r_adv = compute_adversarial_reward(discriminator, batch_generated_tensor)
            
            # Cycle Consistency reward
            r_cyc = compute_cycle_reward(
                generator_opposite, batch_queries_tensor, batch_generated_tensor, tokenizer
            )
            
            # Identity Reward (treating batch as formal for the sake of example)
            r_id = compute_identity_reward(
                generator_policy.pretrained_model, batch_queries_tensor, tokenizer
            )
            
            # Total reward per sample
            total_rewards = lambda_adv * r_adv + lambda_cyc * r_cyc + lambda_id * r_id
            reward_tensors = [total_rewards[i] for i in range(len(total_rewards))]
            
            # 3. PPO STEP
            # ppo_trainer computes the KL penalty automatically based on ref_model,
            # calculates advantage using the ValueHead, and performs the backprop.
            stats = ppo_trainer.step(query_tensors, response_tensors, reward_tensors)
            
            print(f"Batch PPO stats: loss_p={stats['ppo/loss/policy']:.4f}, loss_v={stats['ppo/loss/value']:.4f}, reward={stats['ppo/returns/mean']:.4f}")

    return ppo_trainer.model
