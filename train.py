import argparse
import os
import time
import yaml

import jax
import jax.numpy as jnp
import flax
import flax.linen as nn
import optax

import wandb

from modeling.SiT import SiT
from modeling.REPA import REPA
from modeling.REG import REG
from modeling.ReDi import ReDi

# ---- Utils ----

def dump_config(*, config, run_dir):
    config_path = os.path.join(run_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.safe_dump(config, f)
        
def init_wandb(*, args):
    pass

# ---- Data ----

def load_data_and_create_loader(*, config):
    # Placeholder function for loading data
    # Replace with actual data loading logic
    return None

def create_data_loader(*, dataset, batch_size):
    # Placeholder function for creating data loaders
    # Replace with actual data loading logic
    return None  

# ---- Models ----

def create_models(*, config): 
    
    models = {}
    
    for backbone_spec in config["models"]["backbones"]: # need to parallelize so sit on different GPUs immediately?
        sit = SiT(backbone_spec=backbone_spec)
        models[backbone_spec] = sit
        
        if config["models"]["REPA"]["enabled"]:
            repa = REPA(backbone_spec=backbone_spec, config=config["models"]["REPA"])
            models[f"{backbone_spec}+REPA"] = repa
        
        if config["models"]["REG"]["enabled"]:
            reg = REG(backbone_spec=backbone_spec, config=config["models"]["REG"])
            models[f"{backbone_spec}+REG"] = reg
        
        if config["models"]["ReDi"]["enabled"]:
            redi = ReDi(backbone_spec=backbone_spec, config=config["models"]["ReDi"])
            models[f"{backbone_spec}+ReDi"] = redi

    return models

# ---- Train ----

def train(*, run_name, model, data_loader, device):


    @jax.jit
    def train_step(params, batch):
        # Placeholder for a single training step
        # Replace with actual training logic
        return params

    pass




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["imagenette", "food101", "both"])
    parser.add_argument("--config", type=str, required=True, help="Path to the configuration YAML file")
    parser.add_argument("--run_dir", type=str, required=True, help="Directory to save run outputs")
    
    args = parser.parse_args()
    config_path = args.config
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
        
    run_dir = args.run_dir
    os.makedirs(run_dir, exist_ok=True)
    dump_config(config=config, run_dir=run_dir)
    
    
    device = config["globals"]["device"]
    
    for seed in config["train"]["seeds"]:
        jax.random.PRNGKey(seed)
    

if __name__ == "__main__":
    
    main()
    
