import gymnasium



class PokeGymWrapper(gymnasium.Env):
    def __init__(self, rom_path="pokemon_red.gb", state_path=None, headless=True, max_episode_steps=20480):
        super().__init__()
        import pokegym
        self.env = pokegym.Environment(rom_path=rom_path, state_path=state_path, headless=headless, save_video=False, quiet=True)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self.env.max_episode_steps = max_episode_steps
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs, info = self.env.reset(seed=seed, options=options)
        if obs.shape != (72, 80, 4):
            obs = self.env.render()
        return obs, info
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(int(action))
        return obs, float(reward), bool(terminated), bool(truncated), info
    
    def close(self):
        if hasattr(self.env, "close"): self.env.close()
        else: self.env.game.stop(save=False)
        
    @property 
    def pyboy(self):
        return self.env.game