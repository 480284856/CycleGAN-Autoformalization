import torch
import torch.nn as nn
import torch.optim as optim
from reward_utils import compute_adversarial_reward, compute_cycle_reward, compute_identity_reward

class CustomPPOActorCritic(nn.Module):
    def __init__(self, causal_lm_model):
        super().__init__()
        self.actor = causal_lm_model
        # Add a value head to the base causal LM
        hidden_size = self.actor.model.lm_head.in_features
        self.value_head = nn.Linear(hidden_size, 1)
        
    def forward(self, input_ids, attention_mask=None):
        # Forward pass returning both LM logits and Value prediction
        outputs = self.actor(input_ids, attention_mask=attention_mask, output_hidden_states=True)
        logits = outputs.logits
        # Use the last hidden state of the last token as the sequence representation
        # or use per-token value predictions
        last_hidden_state = outputs.hidden_states[-1] 
        # average value of all possible actions under state s_t
        values = self.value_head(last_hidden_state).squeeze(-1)
        return logits, values

def train_custom_ppo(generator_model, discriminator, generator_opposite, tokenizer, dataloader, epochs=1):
    """
    Implementation 2: Custom Vanilla PyTorch PPO
    """
    device = next(generator_model.parameters()).device
    actor_critic = CustomPPOActorCritic(generator_model).to(device)
    optimizer = optim.AdamW(actor_critic.parameters(), lr=1e-5)
    
    # PPO Hyperparameters
    ppo_epochs = 4  # Number of inner updates per batch
    gamma = 0.99
    lam = 0.95
    clip_epsilon = 0.2
    value_coef = 0.5
    entropy_coef = 0.01
    
    lambda_adv = 1.0
    lambda_cyc = 1.0
    lambda_id = 0.5
    
    for epoch in range(epochs):
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(device)
            
            # --- PHASE 1: COLLECT TRAJECTORIES ---
            with torch.no_grad():
                # Generate sequence
                generated_ids = actor_critic.actor.generate(
                    input_ids, max_new_tokens=50, pad_token_id=tokenizer.pad_token_id
                )
                
                # Get logits and values for the generated sequence
                old_logits, old_values = actor_critic(generated_ids)
                
                # We need the log probs of the actions taken
                action_probs = torch.softmax(old_logits, dim=-1)
                # shift generated_ids to match logits predictions
                actions = generated_ids[:, 1:]
                old_log_probs = torch.log(action_probs[:, :-1, :].gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1))
            
            # --- PHASE 2: COMPUTE REWARDS ---
            r_adv = compute_adversarial_reward(discriminator, generated_ids)
            r_cyc = compute_cycle_reward(generator_opposite, input_ids, generated_ids, tokenizer)
            r_id = compute_identity_reward(actor_critic.actor, input_ids, tokenizer)
            
            # Terminal reward for the sequence
            total_rewards = lambda_adv * r_adv + lambda_cyc * r_cyc + lambda_id * r_id
            
            # --- PHASE 3: COMPUTE ADVANTAGES (GAE) ---
            # We assign the terminal reward to the last token, 0 to others
            seq_len = actions.size(1)
            # Shift values to align with actions (positions 0..T-2 predict actions 0..T-2)
            old_values_shifted = old_values[:, :-1]  # [batch, seq_len]
            rewards = torch.zeros_like(old_values_shifted)
            rewards[:, -1] = total_rewards # assigned to the end
            
            returns = torch.zeros_like(rewards)
            advantages = torch.zeros_like(rewards)
            
            last_adv = 0
            for t in reversed(range(seq_len)):
                if t == seq_len - 1:
                    next_val = 0
                else:
                    next_val = old_values_shifted[:, t+1]

                delta = rewards[:, t] + gamma * next_val - old_values_shifted[:, t]
                advantages[:, t] = last_adv = delta + gamma * lam * last_adv
                returns[:, t] = advantages[:, t] + old_values_shifted[:, t]

            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # --- PHASE 4: PPO UPDATE ---
            for ppo_epoch in range(ppo_epochs):
                # Forward pass again to build computation graph
                new_logits, new_values = actor_critic(generated_ids)
                new_action_probs = torch.softmax(new_logits, dim=-1)
                new_log_probs = torch.log(new_action_probs[:, :-1, :].gather(dim=-1, index=actions.unsqueeze(-1)).squeeze(-1))
                
                # Ratio
                ratio = torch.exp(new_log_probs - old_log_probs)

                # Clipped Surrogate Objective
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - clip_epsilon, 1.0 + clip_epsilon) * advantages
                actor_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                critic_loss = value_coef * nn.functional.mse_loss(new_values[:, :-1], returns.detach())

                # Entropy bonus (encourages exploration)
                entropy = -torch.sum(new_action_probs * torch.log(new_action_probs + 1e-10), dim=-1)
                entropy_loss = -entropy_coef * entropy[:, :-1].mean()
                
                loss = actor_loss + critic_loss + entropy_loss
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_critic.parameters(), max_norm=1.0)
                optimizer.step()
                
            # Print after the last inner epoch update for this batch
            print(f"Custom PPO Batch - Actor Loss: {actor_loss.item():.4f}, Critic Loss: {critic_loss.item():.4f}, Reward: {total_rewards.mean().item():.4f}")

    return actor_critic.actor
