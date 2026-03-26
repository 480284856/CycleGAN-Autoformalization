import torch
import torch.nn as nn

class ResnetGenerator(nn.Module):
    def __init__(self, input_channels, output_channels, num_blocks=9):
        super().__init__()
        
        # 1. Initial Convolution
        # Downsamples the image features slightly and increases channel depth
        self.initial = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, kernel_size=7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # 2. Downsampling Steps
        # E.g., two layers of stride-2 convolutions
        self.downsampling = ... 
        
        # 3. Residual Blocks
        # The core of the generator. num_blocks (e.g. 6 or 9) consecutive ResNet blocks 
        # allow the network to learn complex transformations without losing spatial information.
        self.res_blocks = ... 
        
        # 4. Upsampling Steps
        # ConvTranspose2d (Deconvolution) layers to restore the image back to original resolution.
        self.upsampling = ... 
        
        # 5. Output Layer
        # Maps features back to RGB (3 channels) using Tanh activation to keep pixel values between [-1, 1].
        self.output = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_channels, kernel_size=7),
            nn.Tanh()
        )
        
    def forward(self, x):
        # x is an image from domain A
        # Returns a generated image in domain B
        features = self.initial(x)
        features = self.downsampling(features)
        features = self.res_blocks(features)
        features = self.upsampling(features)
        return self.output(features)
