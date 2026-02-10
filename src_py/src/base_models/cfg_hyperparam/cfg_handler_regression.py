import yaml
import os

from base_models.cfg_hyperparam.cfg_abstract_class import XGBoostModel,LightGBMModel,NNModel, BaseModelConfig

class cfg_handler:
    def __init__(self):
        ## Parse to relevant class #
        self.NNModel = None
        self.NNModel3 = None
        self.XGBoostModel =  None
        self.LightGBMModel = None
        # Load and parse config #
        self.readFromFile("keras-nn-pipeline/src/base_models/cfg_hyperparam/hyperparam.yaml")

    def readFromFile(self, config_path):
        if os.path.exists(config_path):
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            self.parseConfig(config)
        else:
            print(f"File {config_path} does not exist. Unable to read configuration.")


    def parseConfig(self, config):
        for key1, sets in config.items():
            model_class = globals()[key1]
            model_instance = model_class()
            for key2, params in sets.items():
                if isinstance(params, dict):
                    model_instance.add_set(key2, params)
                    
                    # Recursive parsing for nested dictionaries
                    #attr_name = f"{key1}.{key2}"
                    ## Instantiate the model and assign to the attribute
                    #setattr(self, attr_name, model_class(**params))
            setattr(self, key1, model_instance)

    

if __name__ == "__main__":
    configurator = cfg_handler()
