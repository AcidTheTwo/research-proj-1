import utils.ram_map as ram_map
import gymnasium

class MetricsWrapper(gymnasium.Wrapper):
    def __init__(self, env, check_interval=1):
        super().__init__(env)
        
        self.check_interval = check_interval
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.visited_coords = set()
        self.milestones_reached = {}
        
    def reset(self, **kwargs):
        self.episode_steps = 0
        self.episode_reward = 0.0
        self.visited_coords.clear()
        self.milestones_reached.clear()
        return self.env.reset(**kwargs)
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.episode_steps += 1
        self.episode_reward += float(reward)
        if self.episode_steps % self.check_interval == 0 or truncated or terminated:
            pyboy = self.env.get_wrapper_attr("pyboy")
            gx, gy, map_id, map_name = ram_map.get_global_player_coords(pyboy)
            self.visited_coords.add((gx, gy, map_id))
            badges = ram_map.get_badge_count(pyboy)
            flags = ram_map.get_event_milestone_flags(pyboy)
            
            for name, reached in flags.items():
                if reached and name not in self.milestones_reached:
                    self.milestones_reached[name] = self.episode_steps
            
            info["metrics"] = {
                "episode_steps": self.episode_steps,
                "episode_reward": self.episode_reward,
                "visited_coords": len(self.visited_coords),
                "badges": badges,
                "map_name": map_name,
                "milestones": dict(self.milestones_reached),
            }
        return obs, float(reward), terminated, truncated, info