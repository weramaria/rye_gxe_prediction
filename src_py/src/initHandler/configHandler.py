import os
import yaml

from initHandler.RecursiveNamespace import RecursiveNamespace
from initHandler.config_pipeline import config_pipeline

class configHandler:
    def __init__(self, config):
        self.config = config
        self.pipeline_configClass: config_pipeline  = config_pipeline()
        
        ## Load the YAML config file #

        # Set of all expected parameters (union of both classes' expected params)
        self.expected_params = self.pipeline_configClass.expected_params()
        
        # Parse and assign configurations to both classes
        self.pipeline_configClass = self._parse_config(self.config, self.pipeline_configClass)
        self.pipeline_configClass.atInit()

        # Hand-over pipeline output variables to config_predVisu #
        self.pipeline_to_predVisu()
        
        # Check for undefined parameters in the global config
        self._check_undefined_params()

        # Write to yaml log file #
        self.write_config_log()

    @classmethod
    def from_file(cls, config_path):
        # Load the YAML config file
        with open(config_path, 'r') as file:
            config = yaml.safe_load(file)

        return cls(config)

    def load_yaml(self, path):
        # Load the YAML config file #
        with open(path, 'r') as file:
            config = yaml.safe_load(file)
        return config
             
    def write_config_log(self):
        config_log_path = os.path.join(self.pipeline_configClass.main_outputfolder + self.pipeline_configClass.filenameDir + self.pipeline_configClass.outputname+'/config_log.yaml')
        # Create dir if not yet existent #
        os.makedirs(os.path.dirname(config_log_path), exist_ok=True)

        # Save the configuration to log_config.yaml
        with open(config_log_path, 'w') as log_file:
            yaml.safe_dump(self.config, log_file, default_flow_style=False)

        print('configlog has been saved')
        
    def _parse_config(self, config, config_class):
        config_params = config_class.expected_params()
        # Filter the global config for parameters relevant to this config class
        filtered_config = {key:config[key] for key in config_params if key in config}

        # Parse filtered elements to class attributes #
        # Handle model-specific configurations under self.models
        if hasattr(config_class,'models'):
            models_config = filtered_config.get('models', {})
            for model_name, config in models_config.items():
                model_obj = getattr(config_class.models, model_name, None)
                if model_obj:
                    for key, value in config.items():
                        setattr(model_obj, key, value)

        # Handle other attributes outside of models
        other_configs = {k: v for k, v in filtered_config.items() if k != 'models'}
        for key, value in other_configs.items():
            if isinstance(value, dict):
                # Recursive parsing for nested dictionaries
                value = RecursiveNamespace(**value)
            setattr(config_class, key, value)

        #Perfome config check #
        config_class = config_class.config_check()
        return config_class
        
    def _check_undefined_params(self):
        # Find parameters in the global config that are not expected by either class
        undefined_params = set(self.config.keys()) - self.expected_params
        if undefined_params:
            raise ValueError(f"Undefined parameters in config: {undefined_params}")



if __name__ == "__main__":
    try:
        sub_dir = "keras-nn-pipeline/configfiles/"
        config_name = "Rye12_23NLT_monthlyAgg_LOLO_VP_fixedVal_reprod.yaml"
        config_path = os.path.join(sub_dir, config_name)

        config_handler = configHandler(
            global_config_path=config_path
        )
        
        # Access the parsed configs
        pipeline_configClass = config_handler.pipeline_configClass

        print('end')
        
    except ValueError as e:
        print(e)