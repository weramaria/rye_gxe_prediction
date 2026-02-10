import pandas as pd
import numpy as np
import pickle
import os

import my_utils

from utils import helper_preproc
from initHandler.config_pipeline import config_pipeline
from inputdataset_assembly.configs_inputdata_assembly.cfg import cfg
from inputdataset_assembly.configs_inputdata_assembly import cfg_log
from inputdataset_assembly.main_inputdata_assembly import inputdata_assembly


class objectsHandler:
    def __init__(self,cfHandler:config_pipeline):
        self.cfHandler = cfHandler
        self.seed = 150
        self.trainLog_dictPath = cfHandler.trainLog_dictPath
        self.arr = np.array([[]])
        self.arrVal = np.array([[]])
        self.arrPred = np.array([[]])
        self.header = list()
        self.arrPred_header = list()

        # objects from preproc
        self.dOrg=np.array([[]]) #only when PreProcFilter=True
        self.dOrg_header=np.array([]) #only when PreProcFilter=True
        self.data_locIdx=np.array([])  #dataTrain_locIdx (phenotypic data location index list)
        self.rankVar_groupIdx=np.array([])
        self.data_rowsWithHistenv=np.array([],dtype=bool)
        self.dtype_list2=[{}]
        self.min_max_dict={}
        self.mapLocidxDict={}
        self.locname_yearsDict={}
        self.sum_statsHeader=[]
        self.rowIdx_dOrg=[]
        self.group_indices_dict = {}
        self.geno_boolArr = np.array([[]])
        self.genoAll = np.array([])

        # objects from training #
        self.temp_df = pd.DataFrame()
        self.CNNHistory = list()
        self.model_pathDict = {}

        # static paths from preproc #
        self.arr_pathsDict={} # is populated in data_preproc_static (key = ['arrTrain'/'arrTest'/'arrPred'])
        self.base_path = str(self.cfHandler.main_outputfolder+self.cfHandler.filenameDir+self.cfHandler.outputname)
        self.histEnvdata_csvPath= str(self.base_path+'/histEnvdata.csv')
        self.histEnvdata_npyPath='preprocessing_bin/array_histEnvdata/translated/histEnvdata.npz'
        self.exVar_path = str('preprocessing_bin/testdata_filter/uniqueVals_'+self.cfHandler.filenameDir+'_'+self.cfHandler.var+'_')
        self.mapLocidxDictPath = str(self.base_path+'/preproc_static/mapLocidxDict.pkl')
        self.locname_yearsDictPath = str(self.base_path+'/preproc_static/locname_yearsDict.pkl')
        self.dtype_listPreproc_path = (self.base_path+'/preproc_static/dtypelist2_preproc.json')
        self.dtype_listMod_path = (self.base_path+'/dtypelist2_mod.json')
        self.arrTrain_path = str(self.base_path+'/arrTrain.csv')
        self.arrFeatureCorr = str(self.base_path+'/featureCorrelations.csv')
        self.arrFeatureCorrMat = str(self.base_path+'/featureCorrelations_matrix.csv')
        self.dataset_dict_path = os.path.join(self.base_path+'/preproc_static/dataset_dict.npz')
        self.yaml_logPath = os.path.join(self.base_path+"/assembly_cfg_log.yaml")
        self.dOrg_csvPath = os.path.join(self.base_path+"/dOrg.csv")

        if cfHandler.runInferenceOnly and not cfHandler.runCrossValidation:
            self.trainLog_dictPath = os.path.join(self.cfHandler.main_outputfolder,self.cfHandler.refDir+'/trainingLog_dict.json')
            self.model_dir = os.path.join(self.cfHandler.main_outputfolder,self.cfHandler.refDir+"/models/")
        else:
            self.trainLog_dictPath = str(self.base_path+'/trainingLog_dict.json')
            self.model_dir = str(self.base_path+"/models/") # "C:/tmp/finalModels/"
            
        # static paths from training #
        self.checkpoint_dir = "C:/tmp/checkpoint/"
        self.model_pathDict_path = str(self.base_path+'/model_pathDict.json') # not available 
        self.results_path = str(self.base_path+'/prediction.csv')
        self.NNmodel_historyPath = str(self.base_path+'/NNmodel_history.csv')
        

    def load_domObs_inVisu(self):
        with open(self.mapLocidxDictPath, "rb") as f:
            self.mapLocidxDict = pickle.load(f)
        
        with open(self.locname_yearsDictPath, "rb") as f:
            self.locname_yearsDict = pickle.load(f)

    def load_trainset(self):
        if self.cfHandler.inputassembly:
            # Load and edit cfg #
            inputAssembly_cfg = cfg(self.cfHandler.assemblyCfg_file)
            inputAssembly_cfg.write_output = False
            inputAssembly_cfg.pheno.phenodata_filename = os.path.basename(self.cfHandler.file_trainingSet)
            cfg_log.create_cfg_yaml(inputAssembly_cfg, self.yaml_logPath)

            Assembler = inputdata_assembly(inputAssembly_cfg)
            self.header, self.arr = Assembler.main()
        else:
            path = self.cfHandler.file_trainingSet
            self.arr, self.header = my_utils.load_dataset_NPobj(path)

        self.check_dropCol(self.header)

    def load_predset(self):
        path = self.cfHandler.file_predSet
        if path !="":
            self.arrPred, self.arrPred_header = my_utils.load_dataset_NPobj(path)
        else: print("No prediction set loaded.")
        self.check_dropCol(self.arrPred_header)


    def main_dtypelists(self):
        # Load dtypeLists from productive model path #
        path_dtype_listPreproc = self.cfHandler.dtype_listPreproc_path
        path_dtype_listTraining = self.cfHandler.dtype_listTraining_path
        
        self.dtype_listPreproc = self.get_dtypelist(path_dtype_listPreproc)
        self.dtype_list2_mod = self.get_dtypelist(path_dtype_listTraining)


    def get_dtypelist(self, path):
        # Load dtypeLists from productive model path #
        dtypelist_dict = helper_preproc.load_dtypelist_dict(path)
        seeds = self.get_keys(dtypelist_dict)      
        dtype_list = helper_preproc.import_dtypelist(str(list(seeds)[0]), dtypelist_dict)
        return dtype_list
    
    @staticmethod
    def get_keys(dtypelist_dict:dict):
        # Get keys from dtypelist_dict #
        keys = dtypelist_dict.keys()
        return keys
        
    def check_dropCol(self, header):
        missing_columns = set(self.cfHandler.dropColumns) - set(header)
        if missing_columns:
            raise ValueError(f"Missing columns in header: {missing_columns}")

    def object_check(self):
        if self.cfHandler.runCrossValidation: 
          if not self.cfHandler.filterRandomTestset:
            if self.cfHandler.var not in self.header:
              raise Exception(self.cfHandler.var +" - feature used to split data set into test and train/val is not existing in data")
            
        if len(self.header) == 0:
           self.header = self.arrPred_header
           if len(self.arrPred_header)==0:
                raise Exception("Neither from training set nor from pred set header could be found. Check code.")

    def createPaths(self):
        self.histEnvdata_csvPath= str(self.base_path+'/histEnvdata.csv')
        self.histEnvdata_npyPath='preprocessing_bin/array_histEnvdata/translated/histEnvdata.npz'
        self.exVar_path = str('/preprocessing_bin/testdata_filter/uniqueVals_'+self.cfHandler.file+'_'+self.cfHandler.var+'_')
        self.trainLog_dictPath = str(self.base_path+'/trainingLog_dict.json')

    def get_uniqueClasses(self):
        if self.cfHandler.classifier:
            target_clnIdxList = np.where(np.isin(self.header, self.cfHandler.target_arr))[0]
            if len(target_clnIdxList) > 1:
                raise Exception("Having multiple target variables is not yet implemented for classifier models.")
            self.cfHandler.targetLevels = np.unique(self.arr[:,target_clnIdxList[0]]) # arr of unique levels in target arr

            print("Unique target classes: "+self.cfHandler.targetLevels)

    def get_serializable_dict(self):
        return self.__dict__.copy()
