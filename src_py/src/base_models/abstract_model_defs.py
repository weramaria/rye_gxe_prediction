from abc import ABC, abstractmethod
import os
import threading
import pickle
import pandas as pd
import optuna
import re
from typing import Union
import gc

# Self-build libs #
from initHandler.config_pipeline import config_pipeline
from base_models.cfg_hyperparam import cfg_interface_regression as ifReg

# Create abstract class #
class AbstractModelTemplate(ABC):
    def __init__(self, cfHandler: config_pipeline):
        self.cfHandler = cfHandler
        self.model_pathDict = {}
        self.mtx = threading.Lock()
        self.tabnetmodelPtr = None
        self.save_weights_only:bool = True
        self.random_seeds = []
        self.model = []
        self.history_table = pd.DataFrame(columns=["Iteration", "Metric", "Value"])
        self.quantile_reg:bool = False
        self.dom:dict = None
        self.loopInterface:dict = None
        self.basepath:str = None

    def template_method(self,model_name: str, runIdx: int, hyperparams: Union[ifReg.LightGBMModel, ifReg.NNModel, ifReg.XGBoostModel], optHyperparameters: bool, arrs: dict):
        # Template methode defining the sequenze of abstract methods #
        if optHyperparameters:
            self.run_optuna(model_name, runIdx, arrs)
        else:
            self.train_model(model_name, runIdx, hyperparams, arrs)

    def run_optuna(self, model_name, runIdx, arrs: dict):
        study = optuna.create_study(direction='minimize')
        study.optimize(self.get_study_objective(model_name, runIdx, arrs), n_trials=300)
        self.save_optunaOutput(study,model_name,runIdx)

    @abstractmethod
    def get_study_objective(self, model_name, runIdx, arrs: dict):
        pass

    def save_optunaOutput(self,study,model_name,runIdx):
        # Output Results #
        print('Number of finished trials:', len(study.trials))
        print('Best trial:', study.best_trial.params)

        # Overview of all trials conducted #
        optunaTrials_df = study.trials_dataframe()
        path = str(self.cfHandler.main_outputfolder+self.cfHandler.filenameDir+self.cfHandler.outputname + '/model/optuna_'+model_name+'.csv') #correct
        os.makedirs(os.path.dirname(path), exist_ok=True) 
        optunaTrials_df.to_csv(path, index=False)


    @abstractmethod
    def train_model(self, model_name, runIdx, hyperparams, arrs: dict):
        """Model training using fixed hyper parameters"""
        pass
    
    def save_model(self, model, model_name, runIdx):
        if self.quantile_reg:
            path = os.path.join(self.basepath+"_cqr",model_name+"_"+str(self.quantile))
        else: path = os.path.join(self.basepath,model_name)
    
        os.makedirs(os.path.dirname(path), exist_ok=True)

        if bool(re.search(r"NNModel", model_name)):
            self.model.save(path)
        else:
            pickle.dump(model, open(path, 'wb'))
        print(model_name+ ' saved to '+path)
        del model
        gc.collect()


    