from generator import ResnetGenerator
from discriminator import PatchGANDiscriminator

# 1. Initialize the networks
G_XtoY = ResnetGenerator(input_channels=3, output_channels=3)
F_YtoX = ResnetGenerator(input_channels=3, output_channels=3)
D_X = PatchGANDiscriminator(input_channels=3)
D_Y = PatchGANDiscriminator(input_channels=3)

# 2. Define standard loss metrics
mse_loss = nn.MSELoss() # Adversarial LSGAN loss
l1_loss = nn.L1Loss()   # Cycle & Identity consistency

# 3. Hyperparameters
lambda_cycle = 10.0
lambda_identity = 5.0  # Usually half the cycle weight

def compute_generator_loss(real_X, real_Y):
    # ==========================================
    # 1. Identity Loss (Optional but recommended)
    # ==========================================
    # If we feed domain Y into generator X->Y, it should output identical Y
    id_Y = G_XtoY(real_Y)
    loss_id_Y = l1_loss(id_Y, real_Y) * lambda_identity
    
    # If we feed domain X into generator Y->X, it should output identical X
    id_X = F_YtoX(real_X)
    loss_id_X = l1_loss(id_X, real_X) * lambda_identity
    
    # ==========================================
    # 2. Adversarial Loss (Fooling the Discriminators)
    # ==========================================
    # Generate fakes
    fake_Y = G_XtoY(real_X)
    fake_X = F_YtoX(real_Y)
    
    # Ask discriminators what they think of the fakes
    pred_fake_Y = D_Y(fake_Y)
    pred_fake_X = D_X(fake_X)
    
    # The Generators want the Discriminators to output '1' (True/Real) for fakes
    target_real = torch.ones_like(pred_fake_Y)
    
    loss_G_XtoY = mse_loss(pred_fake_Y, target_real)
    loss_F_YtoX = mse_loss(pred_fake_X, target_real)
    
    # ==========================================
    # 3. Cycle Consistency Loss (The core mechanism)
    # ==========================================
    # Forward cycle: X -> fake_Y -> reconstructed_X
    reconstructed_X = F_YtoX(fake_Y)
    loss_cycle_X = l1_loss(reconstructed_X, real_X) * lambda_cycle
    
    # Backward cycle: Y -> fake_X -> reconstructed_Y
    reconstructed_Y = G_XtoY(fake_X)
    loss_cycle_Y = l1_loss(reconstructed_Y, real_Y) * lambda_cycle
    
    # ==========================================
    # Total Generator Loss
    # ==========================================
    total_G_loss = (loss_G_XtoY + loss_F_YtoX) + \
                   (loss_cycle_X + loss_cycle_Y) + \
                   (loss_id_Y + loss_id_X)
                   
    # We return the fake images so we can use them to train the Discriminators next
    return total_G_loss, fake_X, fake_Y

def compute_discriminator_loss(D, real_img, fake_img, fake_image_pool):
    # Note: In practice, we draw the `fake_img` from a history pool of the last 50 generated 
    # images to prevent the discriminator from oscillating and forgetting past fakes.
    fake_img = fake_image_pool.query(fake_img)
    
    # 1. D evaluates real images (wants to output 1s)
    pred_real = D(real_img)
    target_real = torch.ones_like(pred_real)
    loss_D_real = mse_loss(pred_real, target_real)
    
    # 2. D evaluates fake images (wants to output 0s)
    pred_fake = D(fake_img.detach()) # Detach so we don't backprop into Generator
    target_fake = torch.zeros_like(pred_fake)
    loss_D_fake = mse_loss(pred_fake, target_fake)
    
    # Discriminator loss is the average of how well it detects Reals and Fakes
    total_D_loss = (loss_D_real + loss_D_fake) * 0.5
    return total_D_loss
