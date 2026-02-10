# Main script for model_development and for model updating #
# Load libs
import os
import argparse
import random
from csv import reader, writer
import os
import gc

# Load self-build libs
from initHandler.configHandler import configHandler
from initHandler.objectsHandler import objectsHandler
from initHandler.interface_loop import interface_loop
from base.data_preproc_static import preproc_static
from base.data_preproc_dynamic import preproc_dynamic
from base.model_train import model_train
from base.model_test import model_test
from utils import utils


class development:
    def __init__(self) -> None:
        pass

    def main(self, config=None):
        cfHandler = self.initialize_config(config)

        # Create data and object manager (DOM) #
        dom = objectsHandler(cfHandler.pipeline_configClass)
        dom.load_trainset()

        if cfHandler.pipeline_configClass.runTrainingInference:
            dom.load_predset()

        statPreProc = preproc_static(cfHandler.pipeline_configClass, dom)
        cfHandler.pipeline_configClass,dom = statPreProc.main_preproc()

        # CV loop #
        random.seed(dom.seed)
        seedList    = random.sample(range(100,10000),cfHandler.pipeline_configClass.NumberofSplits)
        dynPreProc  = preproc_dynamic(cfHandler.pipeline_configClass,dom)
        trainer     = model_train(cfHandler.pipeline_configClass,dom)
        tester      = model_test(cfHandler.pipeline_configClass,dom)
        
        for sIdx, seed in enumerate(seedList):
            print("Current CV run:"+ str(sIdx))
            loopInterface = interface_loop()
            loopInterface.sIdx = sIdx
            loopInterface.seed = seed
            loopInterface = dynPreProc.main_dynPreproc(loopInterface)   
            loopInterface = trainer.training(loopInterface)
            outputHandler = tester.main_testing(loopInterface)

        del loopInterface
        del outputHandler
        gc.collect()

                
    @staticmethod         
    def initialize_config(config):
        # Check if config is a string path or a dictionary
        if isinstance(config, str) and config:
            return configHandler.from_file(config)
        elif isinstance(config, dict):
            return configHandler(config)
        else:
            raise ValueError("Invalid configuration input")

                                    

    
