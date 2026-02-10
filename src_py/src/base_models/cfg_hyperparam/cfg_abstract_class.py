from abc import ABC, abstractmethod
from base_models.cfg_hyperparam.cfg_interface_regression import XGBoostModel as XGBoostParamSet
from base_models.cfg_hyperparam.cfg_interface_regression import LightGBMModel as LightGBMParamSet
from base_models.cfg_hyperparam.cfg_interface_regression import NNModel as NNParamSet

class BaseModelConfig(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def add_set(self, set_name, params):
        pass

    def __repr__(self):
        attrs = ', '.join(f"{name}={getattr(self, name)}" for name in dir(self) if not name.startswith('_') and not callable(getattr(self, name)))
        return f"{self.__class__.__name__}({attrs})"

class XGBoostModel(BaseModelConfig):
    def add_set(self, set_name, params):
        setattr(self, set_name, XGBoostParamSet(**params))

class LightGBMModel(BaseModelConfig):
    def add_set(self, set_name, params):
        setattr(self, set_name, LightGBMParamSet(**params))

class NNModel(BaseModelConfig):
    def add_set(self, set_name, params):
        setattr(self, set_name, NNParamSet(**params))

