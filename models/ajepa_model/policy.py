import torch
import torch.nn as nn
from .encoder import VisualContextEncoder, TargetEncoderEMA
from .predictor import ActionConditionedPredictor

class AJEPAPolicy(nn.Module):
    def __init__(self, in_channels=4, latent_dim=256, num_actions=8, action_embed_dim=32, predictor_hidden_dim=512, lstm_hidden_size=576, ema_decay=0.995):
        super().__init__()
        
        self.lstm_hidden_size = lstm_hidden_size
        self.context_encoder = VisualContextEncoder(in_channels=in_channels, latent_dim=latent_dim)
        self.target_encoder = TargetEncoderEMA(context_encoder=self.context_encoder, ema_decay=ema_decay)
        self.predictor = ActionConditionedPredictor(latent_dim=latent_dim, num_actions= num_actions, action_embed_dim=action_embed_dim, hidden_dim=predictor_hidden_dim)
        
        self.lstm = nn.LSTM(input_size=latent_dim, hidden_size=lstm_hidden_size, num_layers=1)
        for name, param in self.lstm.named_parameters():
            if "bias" in name: nn.init.constant_(param, 0.0)
            elif "weight" in name: nn.init.orthogonal_(param, gain=1.0) # type: ignore[arg-type]
        
        self.actor = nn.Linear(lstm_hidden_size, num_actions)
        nn.init.orthogonal_(self.actor.weight, gain=0.01) # type: ignore[arg-type]
        nn.init.constant_(self.actor.bias, 0.0)
        
        self.critic = nn.Linear(lstm_hidden_size, 1)
        nn.init.orthogonal_(self.critic.weight, gain=1.0) # type: ignore[arg-type]
        nn.init.constant_(self.critic.bias, 0.0)
        
    def get_action_and_value(self, obs, lstm_state, action=None, done=None):
        # Normalize obs
        if obs.ndim == 4:
            T = 1
            B = obs.shape[0]
        elif obs.ndim == 5:
            T, B = obs.shape[:2]
        else: raise ValueError()
        
        obs = obs.reshape(T * B, *obs.shape[-3:])
        z = self.context_encoder(obs)
        z_seq = z.reshape(T, B, -1)
        
        # Step lstm
        if done is None:
            lstm_out, next_lstm_state = self.lstm(z_seq, lstm_state)
        else:
            if done.ndim == 1:
                done = done.reshape(1, B)
            h, c = lstm_state
            outputs = []
            
            for t in range(T):
                mask = (1.0 - done[t].float()).view(1, B, 1)
                h = h * mask
                c = c * mask
                out, (h,c) = self.lstm(z_seq[t:t+1], (h,c))
                outputs.append(out)
                
            lstm_out = torch.cat(outputs, dim=0)
            next_lstm_state = (h, c)
            
        # run actor and critic
        if T == 1:
            lstm_out = lstm_out.squeeze(0)
        logits = self.actor(lstm_out)
        value = self.critic(lstm_out).squeeze(-1)
        
        # sample action & return
        dist = torch.distributions.Categorical(logits=logits)
        if action is None: action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value, next_lstm_state
    
    def compute_jepa_latents(self, obs_t, action_t, obs_next):
        z_t = self.context_encoder(obs_t)
        z_hat_next = self.predictor(z_t, action_t)
        z_target_next = self.target_encoder(obs_next)
        return z_t, z_hat_next, z_target_next
    
    def update_target_encoder(self):
        self.target_encoder.update(self.context_encoder)
        
    def get_initial_lstm_state(self, batch_size, device):
        return (torch.zeros(1, batch_size, self.lstm_hidden_size, device=device), torch.zeros(1, batch_size, self.lstm_hidden_size, device=device))