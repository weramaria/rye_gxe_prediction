import yaml

# cfg instance to yaml log #
# Assuming your class definitions are already imported from cfg.py
from inputdataset_assembly.configs_inputdata_assembly.cfg import cfg, pheno, aggregation, weather, dynamic_soil, static_soil, kinship, marker, fixedValData, valData_paths

def represent_none(self, _):
    return self.represent_scalar('tag:yaml.org,2002:null', '')

yaml.add_representer(type(None), represent_none)

class RecursiveNamespace:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

def serialize_to_yaml(data, yaml_path):
    """Serialize the given data to a YAML file."""
    with open(yaml_path, 'w') as file:
        yaml.dump(data, file, default_flow_style=False, sort_keys=False, allow_unicode=True)

def class_to_dict(obj):
    """Recursively convert class instance to dictionary."""
    if not hasattr(obj, "__dict__"):
        return obj
    result = {}
    for key, val in obj.__dict__.items():
        if key.startswith("__") and key.endswith("__"):
            continue
        element = []
        if isinstance(val, list):
            for item in val:
                element.append(class_to_dict(item))
            result[key] = element
        else:
            result[key] = class_to_dict(val)
    return result

def create_cfg_yaml(cfg_instance, output_yaml_path):
    """Convert cfg instance to YAML and save to file."""
    cfg_dict = class_to_dict(cfg_instance)  # Convert the entire cfg object to a dictionary
    serialize_to_yaml(cfg_dict, output_yaml_path)  # Serialize the dictionary to YAML