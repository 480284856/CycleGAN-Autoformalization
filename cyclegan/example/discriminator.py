class PatchGANDiscriminator(nn.Module):
    def __init__(self, input_channels):
        super().__init__()
        
        # A sequence of Convolutions (stride=2 for downsampling), 
        # InstanceNorms, and LeakyReLU activations.
        self.model = nn.Sequential(
            # layer 1
            nn.Conv2d(input_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # layer 2
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # ... additional layers ...
            # Final output layer mapping to 1 channel validation map
            nn.Conv2d(512, 1, kernel_size=4, padding=1)
        )
        
    def forward(self, x):
        # x is a full image.
        # Returns a 2D grid of valid/fake predictions (e.g., shape [Batch, 1, 30, 30])
        return self.model(x)
