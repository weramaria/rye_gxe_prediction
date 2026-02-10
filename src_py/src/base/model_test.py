#Step 1
import numpy as np
import pandas as pd
from numpy import load
from utils import helper_preproc
import seaborn as sns
#from pytorch_tabnet.tab_model import TabNetRegressor
import tensorflow as tf
from tensorflow import keras
from tensorflow.python.client import device_lib
import xgboost
import pickle
import copy
import csv
import gc
import os
import re

from initHandler import trainingLog
from initHandler.config_pipeline import config_pipeline
from initHandler.interface_loop import interface_loop
from initHandler.objectsHandler import objectsHandler
from initHandler.resultsHandler import resultsHandler
from utils import utils

class model_test:
  def __init__(self, cfHandler: config_pipeline, dom: objectsHandler):
    self.cfHandler = cfHandler
    self.dom = dom
    self.ensemble_pattern = "_ensemble"
    self.rank_dOrg = np.array([])
    self.arrTest_locIdxNew = np.array([])
    self.rowIdx_histEnvdata = np.array([])
    self.arrTest_histEnvYears = np.array([])
    self.year_dOrg = np.array([])

  def fitInput_to_histEnvData(self):
    if self.cfHandler.historicalEnvdata:
      dataTest_rowsWithHistenv = copy.deepcopy(self.dom.data_rowsWithHistenv)[self.rowIdx_dOrg]
      self.rowIdx_dOrg = self.rowIdx_dOrg[dataTest_rowsWithHistenv]
      self.arrTest_in = self.arrTest_in[dataTest_rowsWithHistenv]
      self.arrTest_out = self.arrTest_out[dataTest_rowsWithHistenv]

      dataTest_rowsWithHistenv = dataTest_rowsWithHistenv[dataTest_rowsWithHistenv] # Check if all true in this array dj
      if min(dataTest_rowsWithHistenv)!=max(dataTest_rowsWithHistenv):
        raise Exception("All entries in data_rowsWithHistenv must be true since all rows in arrTest must have hist env data available.")
      
  def load_dOrg(self):
    # Read dOrg data #
    with np.load(self.cfHandler.dOrg_npzPath, allow_pickle=True) as data:
      self.dOrg = data['data'][self.rowIdx_dOrg]
      self.dOrg_header = data['header']

  def split_dtype_list(self):
    ### Create dtype_listIn and dtype_listOut ###
    self.dtype_listIn = helper_preproc.updateDtype_list(self.dtype_list2_mod,self.cfHandler.target_arr)
    self.dtype_listOut= helper_preproc.updateDtype_list(self.dtype_list2_mod,self.cfHandler.target_arr,target=True) #unnötig langsam - check function
  
  def get_dOrgClnIdx(self):
    # Get name of original target without rel or rank #
    target_arrOrg = [item.replace("rel_", "").replace("rank_", "").replace("normRank_","") for item in self.cfHandler.target_arr]
    for clnIdx, colname in enumerate(self.dOrg_header):
      if colname == self.cfHandler.layouter.yearvar: # year is missing WHY???
        yearIdx = clnIdx
        self.year_dOrg=self.dOrg[:,yearIdx]
        
      if colname == 'rank_'+target_arrOrg[0]: # check if correct # needs to be org target! 
        rankIdx = clnIdx
        self.rank_dOrg=self.dOrg[:,rankIdx]
    
    if not self.cfHandler.dOrg_in_output:
      self.dOrg = []
      self.dOrg_header = []

  def match_histEnvData(self):
      # Copy to keep unchanged version - TODO: check RAM #
      arrTest_inCopy = copy.deepcopy(self.arrTest_in)
      # Read loc index file for matching of historical Env data #
      arrTest_locIdx = copy.deepcopy(self.dom.data_locIdx)[self.rowIdx_dOrg] # deepcopy because it should remain unchanged in self.dom

      ### Read filtered and translated historical env data ###
      path = self.dom.histEnvdata_npyPath
      with np.load(path, allow_pickle=True) as data:
        histEnvdata = data['data']
        histEnvdata_header = data['header']

      # Save year in seperate column 
      #histEnvdata_locIdx = histEnvdata[:,0].astype(int) # 
      histEnvdata_year = histEnvdata[:,3].astype(int)
      years = np.unique(histEnvdata_year)


      # Get col indices from dynamic historical env data in arrTest_in #
      arrTest_arrpos = np.array([obj.arrpos for obj in self.dtype_listIn])
      arrTest_header = [obj.header for obj in self.dtype_listIn] # check for year
      
      # Find indices of elements in histEnvdata_header in the headers list
      histEnvdata_dtypeIdxList = [arrTest_header.index(col) if col in arrTest_header else -1 for col in histEnvdata_header]
      histEnvdata_dtypeIdxList = np.array(histEnvdata_dtypeIdxList)

      # Remove those columnse from histEnvdata that are not present in arrTest -> -1 in histEnvdata_dtypeIdxList #
      # Get the indices of columns in histEnvdata_header that are NOT marked as -1 in histEnvdata_dtypeIdxList
      mask = histEnvdata_dtypeIdxList != -1
      histEnvdata_header = histEnvdata_header[mask]
      histEnvdata = histEnvdata[:, mask]
      histEnvdata_dtypeIdxList = histEnvdata_dtypeIdxList[mask]

      # Filter col indices of dynamic hist env data in arrTest where the histEnvdata needs to be placed. #
      arrTestDynEnv_arrpos = arrTest_arrpos[histEnvdata_dtypeIdxList]
      # Find the col indices in arrTest that are not in histEnvdata_dtypeIdxList
      arrTest_colRange = np.arange(len(arrTest_inCopy[0]))
      nonHistEnv_indices = np.setdiff1d(arrTest_colRange, arrTestDynEnv_arrpos)

      # Creat empty new arrTest with histenvdata: len(arrTest_histEnv) = len(arrTest)*len(years), len(years) is the number of years in histEnvdata #
      lenYears=len(years)
      self.arrTest_histEnvYears = np.tile(years, len(arrTest_inCopy)) # year column of arrTest_histEnv
      self.arrTest_in = np.full((len(arrTest_inCopy) * lenYears, len(arrTest_inCopy[0])), float('nan'))
      self.arrTest_in[:,nonHistEnv_indices] = np.repeat(arrTest_inCopy[:, nonHistEnv_indices], lenYears,axis=0)
      self.year_dOrg = np.repeat(self.year_dOrg,lenYears) # is this also string?
      self.rowIdx_dOrg = np.repeat(self.rowIdx_dOrg,lenYears)
      if self.cfHandler.getRanks or self.cfHandler.genotype_rank_target:
        self.rank_dOrg = np.repeat(self.rank_dOrg,lenYears) # why is this string???

      self.rankVar_groupIdx = np.repeat(self.rankVar_groupIdx,lenYears)
      self.arrTest_locIdxNew = np.repeat(arrTest_locIdx, lenYears)
      self.arrTest_out = np.repeat(self.arrTest_out, lenYears)

      # Fill arrTest_in with historical weather data #
      placeholder = -1
      self.rowIdx_histEnvdata=np.full(len(self.arrTest_out),placeholder,dtype=int)
      for lidx, line in enumerate(arrTest_inCopy):
        locIdx = arrTest_locIdx[lidx]
        self.arrTest_in[lidx*lenYears:lidx*lenYears+lenYears,arrTestDynEnv_arrpos]=histEnvdata[locIdx*lenYears:locIdx*lenYears+lenYears,:]
        self.rowIdx_histEnvdata[lidx*lenYears:lidx*lenYears+lenYears] = range(locIdx*lenYears,locIdx*lenYears+lenYears)
      
      arrTest_inCopy = None
      del arrTest_inCopy
      gc.collect()

  def checkForEnsemble(self):
    # Check which model pattern occures multiple times and create ensemble for those #
    # Dictionary to count occurrences of each base pattern #
    self.modelnames=copy.deepcopy(self.cfHandler.modelnames)
    pattern_counts = utils.patternCount_dict(self.modelnames)

    # Add "_ensemble" suffix to patterns occurring more than once #
     # Does that work if ensemble should be created for multiple models? #
    for pattern, count in pattern_counts.items():
        if count > 1:
          ens_name = str(pattern + self.ensemble_pattern)
          self.modelnames.append(ens_name) # ensemble models need to be at the last position #
          for no in range(count):
            model_name = str(self.seed)+"_"+pattern+"_"+str(no)
            self.model_pathDict[model_name] = os.path.join(self.dom.model_dir,model_name)
          self.model_pathDict[ens_name]=ens_name

  def load_inputs(self,classInstance: interface_loop):
    self.arrTest_in = classInstance.dataset_dict['arrTest']['in']
    self.arrTest_out = classInstance.dataset_dict['arrTest']['out'].flatten()
    self.rowIdx_dOrg      = copy.deepcopy(classInstance.rowIdx_dOrg)
    self.dtype_list2_mod  = classInstance.dtype_list2_mod # dtype_listFilter from model_train
    self.dtype_listIn = classInstance.dtype_listIn
    self.dtype_listOut = classInstance.dtype_listOut
    self.model_pathDict   = classInstance.model_pathDict
    self.seed = classInstance.seed
    self.exVarTest = classInstance.exVarTest[0]

  def general_preproc(self):
    # trainLog contains the training target mean and other loop dependent parameters of the training data #
    self.trainLog = trainingLog.trainingLog()  # needs to be recovered manually for older models
    pre_dict = utils.import_jsonToDict(self.dom.trainLog_dictPath)

    if self.cfHandler.runInferenceOnly:
      self.seed=str(list(pre_dict.keys())[0])

    self.trainLog.from_dict(pre_dict[str(self.seed)])
    self.fitInput_to_histEnvData()
    self.load_dOrg()
    #self.split_dtype_list()
    self.get_dOrgClnIdx()

    if self.cfHandler.runCrossValidation: giArr = 'group_indices_arr'
    elif self.cfHandler.runInferenceOnly: giArr = 'group_indices_arrTest' 
    else: giArr = 'group_indices_arrPred' 
    self.rankVar_groupIdx = copy.deepcopy(self.dom.group_indices_dict[giArr])[self.rowIdx_dOrg] #self.dom.rankVar_groupIdx, must be from prediction set and not from training set

    self.len_resline = len(self.cfHandler.sum_statsHeader)
    self.checkForEnsemble() # appends ensemble model name if needed

    if self.cfHandler.historicalEnvdata:
      self.match_histEnvData()

    # create empty results array used across all models #
    self.resultsLong=np.empty(shape=(len(self.arrTest_out)*len(self.modelnames),(self.len_resline)+len(self.dOrg_header)),dtype=object)
    self.meanTrain = self.trainLog.meanTrain
    self.meanTrainTrans = (self.meanTrain*self.dtype_listOut[0].sd) + self.dtype_listOut[0].mean

     
  def load_model(self, model_name, path):
    #path = f"{path}/{model_name}"
    # Determine the model type and load accordingly
    if 'CNNModel' in model_name or 'NNModel' in model_name or 'modularNN' in model_name:
      return keras.models.load_model(path)
    else:
      with open(path, 'rb') as file:
        return pickle.load(file)
      
     
  def prep_output(self, classInstance):
    ### at loop end ####    
    header_long = np.hstack((self.cfHandler.sum_statsHeader,self.dOrg_header))
    classInstance.resultsLong = self.resultsLong
    classInstance.header_long = header_long

    # Save results #
    # Check if file exists - if not save header line to first row #
    file_exists = os.path.isfile(self.dom.results_path)
    # Append results directly to the CSV file (file is not overwritten, rows from current run are appended)
    with open(self.dom.results_path, "a", newline="", encoding="latin-1") as f:  # 'w' has been changed to 'a': append mode
      writer = csv.writer(f)
      # If the file does not exist, write the header first #
      if not file_exists:
          writer.writerow(header_long)
      # Then append the data rows #
      writer.writerows(self.resultsLong)
  
  # for CV testing and model updating classInstance = loopInterface #
  # for inference only classInstance = self.dom #

  def main_testing(self, classInstance: interface_loop):
    outputHandler = resultsHandler()
    self.load_inputs(classInstance)
    self.general_preproc()

    for midx, (key, path) in enumerate(self.model_pathDict.items()): #here model_ensemble must already be existing #
      model_name = self.modelnames[midx]
      self.predict(midx, model_name, path) #
      if self.cfHandler.runCrossValidation and not self.cfHandler.classifier:
        self.CVmetrics(midx,key)

    self.prep_output(outputHandler) # check if outputHandler contains the desired outputs

    del self.arrTest_in
    del self.arrTest_out
    gc.collect()

    return outputHandler


  def create_operationsList(self, model_name, clnIdx_dict, start_idx, end_idx):
    if self.cfHandler.genotype_rank_target:
      minVal = self.dom.group_indices_dict['min_max_arr']['min_values'][0] # self.dom.group_indices_dict['min_max_arrTest']['min_values'][0]
      maxVal = self.dom.group_indices_dict['min_max_arr']['max_values'][0] # self.dom.group_indices_dict['min_max_arrTest']['max_values'][0]

    if any("rel_" in item for item in self.cfHandler.target_arr):
      decimal_roundTarget = 3 # dont know if it should be 3, or if the rank of the true target should also be caluclated based on the rel_gdy?
    else:
      decimal_roundTarget = 0
    
    operationsList = [
        {'key': self.cfHandler.layouter.modelvar, 'operation': lambda idx, val=model_name: self.resultsLong[start_idx:end_idx, idx].fill(val)},
        {'key': self.cfHandler.layouter.splitvar, 'operation': lambda idx, val=self.exVarTest: self.resultsLong[start_idx:end_idx, idx].fill(val)},
        {'key': self.cfHandler.layouter.seedvar, 'operation': lambda idx, val=self.seed: self.resultsLong[start_idx:end_idx, idx].fill(val)}, #seed aus classInstance
        {'key': self.cfHandler.layouter.targetvar, 'operation': lambda idx, val=self.arrTest_out: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        {'key': self.cfHandler.layouter.rankVar_groupIdxvar, 'operation': lambda idx, val=self.rankVar_groupIdx: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        {'key': self.cfHandler.layouter.rowIdx_dOrgvar, 'operation': lambda idx, val=self.rowIdx_dOrg: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        {'key': self.cfHandler.layouter.locIdxvar, 'operation': lambda idx, val=self.arrTest_locIdxNew: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        {'key': self.cfHandler.layouter.rowIdx_histEnvvar, 'operation': lambda idx, val=self.rowIdx_histEnvdata: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        {'key': self.cfHandler.layouter.yearvar, 'operation': lambda idx, val=self.year_dOrg: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        {'key': self.cfHandler.layouter.hist_yearvar, 'operation': lambda idx, val=self.arrTest_histEnvYears: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        {'key': self.cfHandler.layouter.rankVar_groupIdxHistEnvvar, 'operation': lambda idx: self.calculate_rankVar_groupIdxHistEnv(idx, clnIdx_dict, start_idx, end_idx)},
        {
            'key': self.cfHandler.layouter.pred_targetvar,
            'operation': lambda idx: self.resultsLong[start_idx:end_idx, idx].__setitem__(
                slice(None),
                utils.reverse_normalize(self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.predictionvar]], minVal, maxVal)
                if self.cfHandler.genotype_rank_target else
                (self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.predictionvar]] * self.dtype_listOut[0].sd) + self.dtype_listOut[0].mean
            )
        },
        {
            'key': self.cfHandler.layouter.true_targetvar,
            'operation': lambda idx: self.resultsLong[start_idx:end_idx, idx].__setitem__(
                slice(None),
                utils.reverse_normalize(self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.targetvar]], minVal, maxVal)
                if self.cfHandler.genotype_rank_target else
                (self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.targetvar]] * self.dtype_listOut[0].sd) + self.dtype_listOut[0].mean
            )
        },
        {'key': self.cfHandler.layouter.diff_predtruevar, 'operation': lambda idx: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.predictionvar]] - self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.targetvar]])},
        {'key': self.cfHandler.layouter.diff_meantruevar, 'operation': lambda idx: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), self.meanTrain - self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.targetvar]])},
        {'key': self.cfHandler.layouter.trans_diff_predtruevar, 'operation': lambda idx: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.pred_targetvar]] - self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.true_targetvar]])},
        {'key': self.cfHandler.layouter.trans_diff_meantruevar, 'operation': lambda idx: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), self.meanTrainTrans - self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.true_targetvar]])},
        {'key': self.cfHandler.layouter.rank_predvar, 'operation': lambda idx: self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), utils.calculate_ranks(self.resultsLong[start_idx:end_idx, clnIdx_dict[self.cfHandler.layouter.predictionvar]:clnIdx_dict[self.cfHandler.layouter.predictionvar]+1], clnIdx_dict[self.cfHandler.layouter.rankVar_groupIdxHistEnvvar], decimal_roundTarget).flatten())},
        {'key': self.cfHandler.layouter.rank_truevar, 'operation': lambda idx, val=self.rank_dOrg.astype(float).flatten(): self.resultsLong[start_idx:end_idx, idx].__setitem__(slice(None), val)},
        # Additional operations related to rank prediction and normalization added here
    ]
    return operationsList
  
  def calculate_rankVar_groupIdxHistEnv(self, idx, clnIdx_dict, start_idx, end_idx):
    _, indices = np.unique(self.resultsLong[start_idx:end_idx,[clnIdx_dict[self.cfHandler.layouter.rankVar_groupIdxvar],clnIdx_dict[self.cfHandler.layouter.hist_yearvar]]].astype(float), axis=0, return_inverse=True)
    self.resultsLong[start_idx:end_idx, idx] = indices

  def CVmetrics(self,midx,model_name):
      start_idx=midx*len(self.arrTest_out)
      end_idx=start_idx+len(self.arrTest_out)
      clnIdx_dict = self.cfHandler.sum_statsHeaderDict

      # Print message to show how good the model performace #
      print(model_name)
      print_header = [self.cfHandler.layouter.predictionvar, self.cfHandler.layouter.targetvar, 
                      self.cfHandler.layouter.diff_pred_targetvar,self.cfHandler.layouter.diff_mean_targetvar]
      header_line = "".join(['{:<20}'.format(h) for h in print_header])
      print(header_line)
      
      # Calculate prediction accuracy #
      if self.cfHandler.genotype_rank_target:
        corr = np.corrcoef(np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.targetvar]]),np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.predictionvar]])) # because target (rank) was not transformed and hence must not be back translated
        RMSE = np.mean(abs(np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.diff_predtruevar]])))
        AvRankDev = 100*(RMSE/(1/len(self.arrTest_out)*100))
        print('Average Rank Deviation to true rank: '+str(AvRankDev))

        AvDiff_true_mean=np.mean(abs(np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.diff_meantruevar]])))
        AvRankDevMean= 100*(AvDiff_true_mean/(1/len(self.arrTest_out)*100))
        print('Average Rank Deviation to mean rank: '+str(AvRankDevMean))
        df = pd.DataFrame({'x':np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.targetvar]]),'y':np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.predictionvar]])})
      else:  
        corr = np.corrcoef(np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.true_targetvar]]),np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.pred_targetvar]]))
        RMSE = np.mean(abs(np.float32(self.resultsLong[start_idx:end_idx,clnIdx_dict[self.cfHandler.layouter.trans_diff_predtruevar]])))
        #df = pd.DataFrame({'x':np.float32(self.resultsLong[start_idx:end_idx,7]),'y':np.float32(self.resultsLong[start_idx:end_idx,6])}) # 7=trans_target, 6=trans_output/prediction # what happens with df
      
      print(corr)
      print('RMSE:  '+str(RMSE))
      
      #sns.lmplot(x='x', y='y', data = df) #TODO - add option of grouping variable, hue ="grouping var", https://seaborn.pydata.org/generated/seaborn.lmplot.html
      #path = ('/testing_bin/plots/plot_'+self.file+'_'+self.cfHandler.layouter.modelvar+'_'+str(self.seed)+'.png')
      #plt.savefig(path, dpi=300, bbox_inches='tight')
      #plt.show()

  def predict(self, midx,model_name,path):  
      start_idx=midx*len(self.arrTest_out)
      end_idx=start_idx+len(self.arrTest_out)
      clnIdx_dict = self.cfHandler.sum_statsHeaderDict
      if not self.cfHandler.classifier:
        predictionIdx = clnIdx_dict[self.cfHandler.layouter.predictionvar]

      if self.ensemble_pattern not in model_name:
        model = self.load_model(model_name,path)

        if self.cfHandler.classifier:
          predictionIdx = clnIdx_dict['prediction_0']
          self.resultsLong[start_idx:end_idx,predictionIdx:predictionIdx + len(self.cfHandler.targetLevels)] = model.predict_proba(self.arrTest_in)
        else:
          if "modularNN" in model_name:
            # Create and re-shape the necessary arrays #
            # 1. Create parameter lists #
            weatherPara=utils.concaternat_twoStingLists(self.trainLog.featuresWeather,self.trainLog.dimsWeather)
            soilPara=utils.concaternat_twoStingLists(self.trainLog.featuresSoil,self.trainLog.dimsSoil)

            # 2. Get arrpos of features #
            weatherPara, arrpos_weather = helper_preproc.get_arrposArr_fromClnList(weatherPara, self.dtype_list2_mod)
            soilPara, arrpos_soil = helper_preproc.get_arrposArr_fromClnList(soilPara, self.dtype_list2_mod)
            _, arrpos_management = helper_preproc.get_arrposArr_fromClnList(self.trainLog.managementPara, self.dtype_list2_mod)

            # 3. Reshape the data into a 3D tensor of shape (no of obs, no of dimensions, no of features)
            # Assuming weather data is first, soil data second, management data third in the array
            test_weather = self.arrTest_in[:, arrpos_weather]
            test_weather=utils.reshape_data(test_weather, len(self.trainLog.dimsWeather),len(self.trainLog.featuresWeather))
            test_soil = self.arrTest_in[:, arrpos_soil]
            test_soil=utils.reshape_data(test_soil, len(self.trainLog.dimsSoil),len(self.trainLog.featuresSoil))
            test_management = self.arrTest_in[:, arrpos_management]

            # 4. Run prediction #
            self.resultsLong[start_idx:end_idx, predictionIdx] = model.predict([test_weather, test_soil, test_management]).flatten()
  
          elif "XGBoostModel" in model_name:
            self.resultsLong[start_idx:end_idx, predictionIdx] = model.predict(xgboost.DMatrix(self.arrTest_in)).flatten() 
          else:
            self.resultsLong[start_idx:end_idx,predictionIdx]=model.predict(self.arrTest_in).flatten() # prediction
          
          self.y_pred = self.resultsLong[start_idx:end_idx,predictionIdx]
           
          tf.keras.backend.clear_session()
          del model
          gc.collect()

      else: #ensemle models must be the last one in modelnames
        # Find predictions from all runs of model #
        base_pattern = model_name.split("_ensemble")[0]
        pattern = re.compile(rf"^{re.escape(base_pattern)}\d+$")
        modelIdxList = [index for index, name in enumerate(self.modelnames)
                        if pattern.match(name) and "_ensemble" not in name]

        predictions_tab = np.zeros((len(self.arrTest_out), len(modelIdxList)))
        sumStatsPred = []
        for idx, midxRetro in enumerate(modelIdxList):
          start_idxRetro = midxRetro * len(self.arrTest_out)
          end_idxRetro = start_idxRetro + len(self.arrTest_out)
          # Extract the relevant slice and focus on the third column (index 2)
          prediction_vector = self.resultsLong[start_idxRetro:end_idxRetro, predictionIdx]
          # Summing up the vectors
          predictions_tab[:,idx] = prediction_vector.astype(float)
 
          # Sensitivity analysis #
          sumStatsPred.append({'min':min(prediction_vector),
                               'max':max(prediction_vector),
                               'sd':np.std(prediction_vector)})

        # Calculating the average by dividing the accumulated sum by the count of midx vectors
        avgPrediction = predictions_tab.mean(axis=1)
        self.resultsLong[start_idx:end_idx,predictionIdx] = avgPrediction # prediction
        predictions_tab = np.hstack((predictions_tab,avgPrediction.astype(float).reshape(-1,1)))

        sumStatsPred.append({'min':min(self.resultsLong[start_idx:end_idx,predictionIdx]),
                             'max':max(self.resultsLong[start_idx:end_idx,predictionIdx]),
                             'sd':np.std(self.resultsLong[start_idx:end_idx,predictionIdx])})

        sumStatsPred = pd.DataFrame(sumStatsPred).T
        print(sumStatsPred)

        # Calculate the correlations between predictions - standardized covariance of predictions #
        correlation_matrix = np.corrcoef(predictions_tab, rowvar=False)
        print(correlation_matrix)

      # Create list of operations to be pereformed to fill results table #
      operationsList = self.create_operationsList(model_name,clnIdx_dict,start_idx,end_idx)
      for op in operationsList:
        # Retrieve the index from clnIdx_dict 
        idx = clnIdx_dict.get(op['key'])
        # Operation is only performed if its respective key is available in clnIdx_dict -> dynamic output #
        if idx is not None:
            op['operation'](idx)

      self.resultsLong[start_idx:end_idx,self.len_resline:self.len_resline+len(self.dOrg_header)]=self.dOrg #testen ob funktioniert 
    

    

    

    
