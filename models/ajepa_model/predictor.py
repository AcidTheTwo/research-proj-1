import torch
import torch.nn as nn

class ActionConditionedPredictor(nn.Module):
    """
    Action-Conditioned Latent Predictor (g_φ) for A-JEPA.
    
    Predicts the next latent representation ẑ_{t+1} given current visual latent z_t 
    and discrete control action a_t via residual prediction:
        ẑ_{t+1} = z_t + Δz_t
    """
    def __init__(self, latent_dim=256, num_actions=8, action_embed_dim=32, hidden_dim=512):
        super().__init__()
        
        # 1. Action Lookup Table: Maps discrete action int -> 32-d continuous vector
        self.action_embedding = nn.Embedding(
            num_embeddings=num_actions, 
            embedding_dim=action_embed_dim
        )
        
        # 2. Joint Input Dimension = Latent Dim (128) + Action Embed Dim (32) = 160
        joint_input_dim = latent_dim + action_embed_dim
        
        # 3. Predictor Multi-Layer Perceptron (MLP)
        self.predictor_net = nn.Sequential(
            nn.Linear(joint_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)  # Outputs Δz_t (128-d delta)
        )

    def forward(self, z_t: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        Forward pass executing latent transition prediction.
        """
        
        if action.ndim > 1: action = action.squeeze(-1)
        action = action.long()
        
        # Lookup action embedding -> (Batch, action_embed_dim)
        a_emb = self.action_embedding(action)
        
        # Concatenate latent vector and action embedding -> (Batch, joint_input_dim)
        joint_input = torch.cat([z_t, a_emb], dim=-1)
        
        # Compute latent delta: Δz_t
        delta_z = self.predictor_net(joint_input)
        
        # Residual prediction: ẑ_{t+1} = z_t + Δz_t
        z_next_pred = z_t + delta_z
        
        return z_next_pred