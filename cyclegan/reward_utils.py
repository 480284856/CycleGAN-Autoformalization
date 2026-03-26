import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def compute_adversarial_reward(discriminator, generated_tokens, target_label=1):
    """
    R_adv = P(D(G(x)) == target_label)
    target_label=1 usually means we want the discriminator to think it's 'Formal' (or real).
    """
    with torch.no_grad():
        logits = discriminator(generated_tokens).logits
        probs = torch.softmax(logits, dim=-1)
        # Assuming binary classification where index 1 = Formal/Real, index 0 = Informal/Fake
        reward = probs[:, target_label]
    return reward

def _compute_bleu_reward(real_tokens, reconstructed_tokens, tokenizer):
    """
    Helper to compute BLEU score between real and reconstructed texts.
    Returns a tensor of rewards for the batch.
    """
    batch_size = real_tokens.shape[0]
    rewards = []
    
    # decode tokens to strings or lists of strings for BLEU
    real_texts = tokenizer.batch_decode(real_tokens, skip_special_tokens=True)
    rec_texts = tokenizer.batch_decode(reconstructed_tokens, skip_special_tokens=True)
    
    smooth_func = SmoothingFunction().method1
    
    for i in range(batch_size):
        reference = [real_texts[i].split()]
        candidate = rec_texts[i].split()
        # BLEU expects lists of tokens
        score = sentence_bleu(reference, candidate, smoothing_function=smooth_func)
        rewards.append(score)
        
    return torch.tensor(rewards, dtype=torch.float32, device=real_tokens.device)

def compute_cycle_reward(generator_opposite, real_tokens, generated_tokens, tokenizer):
    """
    R_cycle = BLEU(x, G_opposite(G(x)))
    """
    with torch.no_grad():
        # generate reconstructed tokens
        reconstructed_tokens = generator_opposite.generate(generated_tokens)
        
    return _compute_bleu_reward(real_tokens, reconstructed_tokens, tokenizer)

def compute_identity_reward(generator_same, real_tokens, tokenizer):
    """
    R_id = BLEU(f_real, G(f_real))
    """
    with torch.no_grad():
        # passing real formal through G_I2F should yield formal
        identity_tokens = generator_same.generate(real_tokens)
        
    return _compute_bleu_reward(real_tokens, identity_tokens, tokenizer)
