from pathlib import Path
import time
import csv
import wandb

class ExperimentLogger():
    def __init__(self, log_dir="logs", run_name="ajepa_run", config=None, use_wandb=False, wandb_project="pokegym-ajepa"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.csv"
        self.milestones_path = self.log_dir / "milestones.csv"
        self.use_wandb = use_wandb
        
        self.first_milestones = {}
        self.start_time = time.time()
        
        if self.use_wandb:
            wandb.init(project=wandb_project, name=run_name, config=config)
            
    def log_step(self, global_step: int, metrics_dict: dict):
        row = {"global_step": global_step, **metrics_dict}
        write_header = not self.metrics_path.exists()
        
        with open(self.metrics_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header: writer.writeheader()
            writer.writerow(row)
            f.flush()
            
        if self.use_wandb:
            wandb.log(metrics_dict, step=global_step)
            
    def check_and_log_milestones(self, global_step: int, env_milestones: dict):
        for name in env_milestones:
            if name not in self.first_milestones:
                self.first_milestones[name] = global_step
                row = {"milestone": name, "global_step": global_step, "wall_time_sec": round(time.time() - self.start_time, 2)}
                print(f"[MILESTONE] {name} reached at step {global_step:,} ({row['wall_time_sec']}s)")
                write_header = not self.milestones_path.exists()
                        
                with open(self.milestones_path, "a", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if write_header: writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    
                if self.use_wandb:
                    wandb.summary[f"milestone/{name}_step"] = global_step
                    
    def close(self):
        if self.use_wandb: wandb.finish()