import yaml
from typing import Any


def load_yaml(filename:str) -> Any:
    # with open(filename , "r", encoding="utf-8") as data:
    with open(filename , "r") as data:
        return yaml.safe_load(data)

def update_yaml(default_data:str = r"C:\Users\TITAN\Desktop\jwellery\src\tensorflow\config.yaml", data:Any = None):
    default = load_yaml (default_data) 
    if data is not None:
        update = load_yaml(data) 
        for key, value in update.items():
            if key in default:
                if isinstance(default[key], dict) and isinstance(value, dict):
                    update_yaml(default[key], value)
                else:
                    default[key] = value
    return default

default_data = update_yaml()