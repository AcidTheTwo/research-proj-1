import torch
import torch.nn as nn
import copy

class VisualContextEncoder(nn.Module):
    """
    Encodes 144x160 native GameBoy observation frames (x_t) into a compact 128-d latent representation (z_t).
    """
    def __init__(self, in_channels=4, latent_dim=128):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), # -> (B, 32, 35, 39)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),          # -> (B, 64, 16, 18)
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1),          # -> (B, 64, 15, 17)
            nn.ReLU(),
            nn.Flatten(),                                        # -> (B, 64 * 15 * 17 = 16320)
            nn.Linear(64 * 15 * 17, latent_dim)                  # -> (B, latent_dim)
        )

    def forward(self, x):
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        return self.encoder(x)


class TargetEncoderEMA(nn.Module):
    """
    Exponential Moving Average (EMA) updated Target Encoder (f_ξ) for non-generative JEPA predictions.
    """
    def __init__(self, context_encoder: VisualContextEncoder, ema_decay=0.995):
        super().__init__()
        self.target_encoder = copy.deepcopy(context_encoder)
        self.ema_decay = ema_decay
        
        # Target encoder parameters are NOT updated by gradients directly
        for p in self.target_encoder.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def update(self, context_encoder: VisualContextEncoder):
        """EMA Weight Update: ξ <- τ * ξ + (1 - τ) * θ"""
        for param_target, param_context in zip(self.target_encoder.parameters(), context_encoder.parameters()):
            param_target.data.mul_(self.ema_decay).add_(param_context.data, alpha=1.0 - self.ema_decay)

    @torch.no_grad()
    def forward(self, x_next):
        return self.target_encoder(x_next)