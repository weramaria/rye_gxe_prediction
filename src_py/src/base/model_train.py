import time
tInit = time.time()

# Helper libraries
from numpy.random import seed
import numpy as np
import pandas as pd
import os
import threading
import multiprocessing
import tensorflow as tf
import gc

import my_utils

# Self created helper libraries
from utils import helper_preproc
from initHandler import trainingLog
from initHandler.objectsHandler import objectsHandler
from initHandler.config_pipeline import config_pipeline
from initHandler.interface_loop import interface_loop
from base_models import model_classes_classifier
from base_models import model_classes_regression
from base_models.cfg_hyperparam.cfg_handler_regression import cfg_handler
import base_models.custom_loss_tf as cl
from base.train_subprocess_wrapper import run_model_training
from base.train_subprocess_wrapper import call_worker


class model_train:
  def __init__(self,cfHandler:config_pipeline, dom:objectsHandler): #? oder dataset nicht rein?, nur rein wenn es default value haben soll
    self.cfHandler = cfHandler
    self.dom = dom 
    self.mtx = threading.Lock()

    self.tabnetmodelPtr=None # ??
    self.save_weights_only = True
    self.random_seeds = []
    self.history_table = pd.DataFrame(columns=["Iteration","Metric","Value"])

    # load and parse hyper param cfg #
    self.m_params=cfg_handler()
    
  def training(self, loopInterface: interface_loop):
    t0 = time.time()

    # If inference-only, load directly from disk
    if self.cfHandler.runInferenceOnly:
        loopInterface.model_pathDict = my_utils.import_jsonToDict(self.dom.model_pathDict_path)
        dtypelist_dict = helper_preproc.load_dtypelist_dict(self.dom.dtype_listMod_path)
        dtype_list2_mod = helper_preproc.import_dtypelist(str(loopInterface.seed),dtypelist_dict)
        loopInterface.dtype_list2_mod = dtype_list2_mod

        # Reconstruct dtype lists
        loopInterface.dtype_listIn = helper_preproc.updateDtype_list(dtype_list2_mod, self.cfHandler.target_arr)
        loopInterface.dtype_listOut = helper_preproc.updateDtype_list(dtype_list2_mod, self.cfHandler.target_arr, target=True)
        
        # Directly return for inference, skipping training entirely
        return loopInterface
    
    self.loopInterface = loopInterface
    self.performanceMetaTraining= helper_preproc.performanceMeter()
    self.trainLog=trainingLog.trainingLog() # logs e.g. the target var mean in training data across CV's

    # Create arrTrain/Val_in / out #
    for key, value in self.loopInterface.dataset_dict.items():
      if isinstance(value, dict):
          for nested_key, nested_value in value.items():
              setattr(self, f"{key}_{nested_key}", nested_value)

    # create grouping_cln for custom loss #
    self.split_dtype_list()
    # get cln idx of groupvar cln in dtype_list #
    idx_list = []
    for idx,element in enumerate(self.loopInterface.dtype_listIn):
        if hasattr(element, 'header') and element.header in self.cfHandler.loss_grpvar:
            idx_list.append(idx)
    
    # get arrpos_list #
    arrpos_list = []
    for clnIdx in idx_list:
      arrpos = self.loopInterface.dtype_listIn[clnIdx].arrpos
      catlen = len(self.loopInterface.dtype_listIn[clnIdx].cat)
      arrpos_all =list(range(arrpos, arrpos+catlen))
      arrpos_list.extend(arrpos_all)
  
    # Checkpoint folder is used during training for temporary storage of models #
    os.makedirs(self.dom.checkpoint_dir, exist_ok=True)
    # finalModels folder is used for long-term storage of final models #
    os.makedirs(self.dom.model_dir,exist_ok=True)

    if self.dom.base_path in self.dom.model_dir:
       self.basepath = self.dom.model_dir
    else:
      self.basepath = str(self.dom.model_dir+self.cfHandler.filenameDir+self.cfHandler.outputname)

    os.makedirs(self.basepath, exist_ok=True)

    # Needed in model_test # 
    # trainLog not needed to be passed to loopInterface since it will be read from disk in model_test # ???
    self.trainLog.meanTrain = np.nanmean(self.arrTrain_out[:,0])

    # Train mean estimators of all models from cfHandler.active_models #
    self.model_pathDict = self.training_loop()
    
    # Train quantil rgeression model for prediction interval estimation #
    if self.cfHandler.runCrossValidation and self.cfHandler.uncertainty_quant and self.cfHandler.cqr_p:
      # lower and upper quantile regression #
      self.loopInterface.model_pathDict_lq = self.training_loop(self.cfHandler.cqr_p,self.cfHandler.lq)
      self.loopInterface.model_pathDict_uq = self.training_loop(self.cfHandler.cqr_p,self.cfHandler.uq)

    # Needs to be saved on disk because mean of Training data of model is needed to be known when model is deployed #
    # The path stays the same across loop iterations - hence not saved in loopInterface #
    self.trainLog.export_to_json(self.dom.trainLog_dictPath, self.trainLog.__dict__)
    
    # Hand-over model paths to testing and save to json #
    self.loopInterface.model_pathDict = self.model_pathDict
    self.dom.model_pathDict.update(self.model_pathDict) #? also needed for _lq/uq?

    os.makedirs(os.path.dirname(self.dom.model_pathDict_path), exist_ok=True) 
    my_utils.export_dictToJson(self.dom.model_pathDict_path, self.dom.model_pathDict) # this needs to be accessed for model inference only

    # Remove the keys from loopInterface.dataset_dict to release RAM #
    del self.loopInterface.dataset_dict['arrTrain']
    del self.arrTrain_in
    del self.arrTrain_out
    #del loopInterface.dataset_dict['arrVal']
    gc.collect()

    t0=self.performanceMetaTraining.timeMeter(str('models'),tInit,t0)
    return self.loopInterface

  def training_loop(self, qunatile_reg:bool = False, quantile:float=0.05):
    model_pathDict = {}
    for model, model_obj in vars(self.cfHandler.active_models).items():

      # Retrieve the method from class instance (self)
      if self.cfHandler.classifier:
        module = model_classes_classifier
      else:
        module = model_classes_regression
      
      # Check if the class exists in the module
      if not hasattr(module, model):
          raise Exception(f"Class {model} does not exist in module {module.__name__}.")
      
      model_class = getattr(module, model)

      if model_obj.ensemble:
        nRuns = model_obj.nEnsembleRuns
      else: nRuns = 1
      
      # Dynamically access the runOptuna attribute for the model
      model_config = getattr(self.cfHandler.models, model)
      hyperparams = getattr(getattr(self.m_params,model),model_config.hyperparam_set)
      opt_hyperparameters = model_config.runOptuna

      for runIdx in range(nRuns):
        run_suffix = ('_'+str(runIdx)) if nRuns > 1 else ''
        model_name = str(self.loopInterface.seed)+'_'+model+run_suffix # check self.seed, where does it come from, loopInterface?
        # Currently needed only for modularNN and NNModel #
        self.seedScalar=self.loopInterface.seed+runIdx
        self.trainLog.seed = self.loopInterface.seed
        self.trainLog.model_names.append(model_name)
        self.trainLog.model_seeds.append(self.seedScalar)

        dom_data, loop_data, arrs = self.create_trainInputs()

        # Instantiate the model class
        p = multiprocessing.Process(
            target=call_worker,
            args=(
                self.cfHandler.get_serializable_dict(),
                dom_data,
                loop_data,
                arrs,
                model_name,
                model,
                runIdx,
                hyperparams.__dict__,
                opt_hyperparameters
            )
        )
        p.start()
        p.join() 
        
        path = self.basepath + '/' + model_name
        model_pathDict[model_name] = path

    return model_pathDict
  
  def create_trainInputs(self):
    dom_data = {
                "checkpoint_dir": self.dom.checkpoint_dir, 
                "basepath":self.basepath
                }
    
    loop_data = {
        "seed": self.loopInterface.seed,
        "temp_df": self.loopInterface.temp_df  # optional: only if needed in training
    }
    arrs = {
        "arrTrain_in": self.arrTrain_in,
        "arrTrain_out": self.arrTrain_out,
        "arrVal_in": self.arrVal_in,
        "arrVal_out": self.arrVal_out,
        "arrTrain_grouping": self.loopInterface.arrTrain_grouping,
        "arrVal_grouping": self.loopInterface.arrVal_grouping,
        "exVarTest": self.loopInterface.exVarTest
    }
    return dom_data, loop_data, arrs


  def training_loopOld(self, qunatile_reg:bool = False, quantile:float=0.05):
    model_pathDict = {}
    for model, model_obj in vars(self.cfHandler.active_models).items():

      # Retrieve the method from class instance (self)
      if self.cfHandler.classifier:
        module = model_classes_classifier
      else:
        module = model_classes_regression
      
      # Check if the class exists in the module
      if not hasattr(module, model):
          raise Exception(f"Class {model} does not exist in module {module.__name__}.")
      
      model_class = getattr(module, model)

      if model_obj.ensemble:
        nRuns = model_obj.nEnsembleRuns
      else: nRuns = 1
      
      # Dynamically access the runOptuna attribute for the model
      model_config = getattr(self.cfHandler.models, model)
      hyperparams = getattr(getattr(self.m_params,model),model_config.hyperparam_set)
      opt_hyperparameters = model_config.runOptuna

      for runIdx in range(nRuns):
        run_suffix = ('_'+str(runIdx)) if nRuns > 1 else ''
        model_name = str(self.loopInterface.seed)+'_'+model+run_suffix # check self.seed, where does it come from, loopInterface?
        # Currently needed only for modularNN and NNModel #
        self.seedScalar=self.loopInterface.seed+runIdx
        self.trainLog.seed = self.loopInterface.seed
        self.trainLog.model_names.append(model_name)
        self.trainLog.model_seeds.append(self.seedScalar)

        # Instantiate the model class
        model_instance = model_class(self.cfHandler, self)# ,qunatile_reg, quantile)
        #self.test_custom_group_loss(model_instance)
        # Extract the relevant hyper parameter set #
        # Call the template method
        model_instance.template_method(model_name, runIdx=runIdx, hyperparams=hyperparams, optHyperparameters=opt_hyperparameters)
        path = self.basepath + '/' + model_name
        model_pathDict[model_name] = path

    return model_pathDict
  
  
  def split_dtype_list(self):
    ### Create dtype_listIn and dtype_listOut ###
    self.loopInterface.dtype_listIn = helper_preproc.updateDtype_list(self.loopInterface.dtype_list2_mod,self.cfHandler.target_arr)
    self.loopInterface.dtype_listOut= helper_preproc.updateDtype_list(self.loopInterface.dtype_list2_mod,self.cfHandler.target_arr,target=True)


