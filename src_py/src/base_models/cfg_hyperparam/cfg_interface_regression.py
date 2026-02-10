import numpy as np
from utils import utils

# Contains only default configs. True configs are in src_py\src\base_models\cfg_hyperparam\hyperparam.yaml.
class XGBoostModel:
    def __init__(self,**kwargs):
        # some random default values #
        #utils.pass_classAttr(kwargs,self)
        self.verbosity = 0
        self.lam = 6.950679543099946
        self.alpha = 2.0150830277740242e-08
        self.max_depth = 10
        self.eta = 0.012982837948263616
        self.subsample = 0.6726451473963857
        self.colsample_bytree = 0.5212226781773179
        self.num_boost_round = 100
        self.loss_function: str = "msed" # "mse"
        self.__dict__.update(kwargs)

    def __repr__(self):
        params = ', '.join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"XGBoostModel({params})"
    
    
class LightGBMModel:
    def __init__(self,**kwargs):
        # Random set of hyper param #
        self.lambda_l1= 7.240758492747013e-07
        self.lambda_l2 = 0.0001392295184229309
        self.num_leaves = 169
        self.feature_fraction = 0.577389248384434
        self.bagging_fraction = 0.7674951585862182
        self.bagging_freq = 1
        self.min_child_samples = 27
        self.max_depth = 20
        self.learning_rate = 0.057217957560784655
        self.min_data_in_leaf = 21
        self.verbose = -1
        self.num_boost_round = 100
        self.loss_function: str = "msed"
        self.__dict__.update(kwargs)

    def __repr__(self):
        params = ', '.join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"LightGBMModel({params})"

class NNModel:
    def __init__(self,**kwargs):
        # Random set of hyper param  #
        self.n_neurons_layer_1 = 2388
        self.n_neurons_layer_2 = 1161
        self.n_neurons_layer_3 = 744
        self.n_neurons_layer_4 = 654
        self.n_neurons_layer_5 = 150
        self.dropout_rate_1 = 0.1636406846
        self.dropout_rate_2 = 0.4247163501
        self.learning_rate = 0.0003995784
        self.l2_reg1 = 0.0017200295
        self.l2_reg2 = 1.1018425811635428e-05
        self.batch_size = 16384 
        self.loss_function: str = "msed" 
        self.__dict__.update(kwargs)

    def __repr__(self):
        params = ', '.join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"NNModel({params})" 

   


