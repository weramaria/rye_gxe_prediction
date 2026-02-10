import pandas as pd
import numpy as np

class interface_loop:
    def __init__(self):
        self.sIdx:int=None
        self.seed:int = None
        # objects from data_preproc_dynamic #
        self.rowIdx_dOrg=np.array([])
        self.rowIdx_dOrg_train = np.array([])
        self.meanTrain=float
        self.dtype_list2_mod=[{}]
        self.dtype_listIn=[{}]
        self.dtype_listOut=[{}]
        self.history = None
        self.temp_df=pd.DataFrame()
        self.exVarVal = None
        self.exVarTest = [""]
        self.dataset_dict:dict = {}
        self.model_pathDict:dict
        self.model_pathDict_lq:dict
        self.model_pathDict_uq:dict
        self.arrTrain_grouping    =np.array([])
        self.arrVal_grouping      =np.array([])

        # Dicts since every method could be an ensemble consitsing of multiple models #
        self.NNmodel = None
        self.XGBoostModel = None
        self.LightGBMModel = None

    
        # paths from model_train
        self.arrInOut_pathsDict={}

        # classifier objects #
        self.targetLevels:int=None

    def get_serializable_dict(self):
        return self.__dict__.copy()
        
        