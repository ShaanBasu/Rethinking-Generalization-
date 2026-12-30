import json
import copy
import os

#Reads the json file base.json and returns a dictionary
def load_base(path):
    with open(path,"r", encoding='utf-8') as file:
        data = json.load(file)
    return data
    
#Makes a deep copy of base.json
def make_run_config(base, p , s):
    config = copy.deepcopy(base)
    run_id = f"p{round(p * 100):03d}_s{s}"
    
    config["noise"] = p
    config["seed_index"] = s
    config["seeds"] = {"subset": 0, "corruption": 100 + s, "init": 200 + s, "shuffle": 300 +s}
    config["run_id"] = run_id
    config["run_dir"] = os.path.join(config["output"]["results_dir"], run_id)
    
    validate(config)
    return config
    
#Checks that the 4 seeds are all different and the batch and max epochs are positive
def validate(cfg):
    assert 1 >= cfg["noise"] >=0 
    
    seeds = list(cfg["seeds"].values())
    assert len(seeds) == 4 and len(set(seeds)) == 4
    
    assert cfg["training"]["batch_size"] > 0
    assert cfg["training"]["max_epochs"] > 0

def save_config(cfg, path):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
        
    with open(path, "w", encoding = "utf-8") as file:
        result = json.dump(cfg, file, indent= 2)
    return result
