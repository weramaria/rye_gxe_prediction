# This part of data_preproc can be run inside the loop #
# It dynamically removes levels from all datasets that are not available in arrTrain #

import numpy as np
import threading
import random
import json
import copy
import time
import os
from csv import reader, writer

import my_utils

#from utils import utils
from utils import helper_preproc
from initHandler.interface_loop import interface_loop
from initHandler.objectsHandler import objectsHandler
from initHandler.config_pipeline import config_pipeline


class preproc_dynamic():
    def __init__(self,cfHandler:config_pipeline, dom:objectsHandler):
        self.mtx = threading.Lock()
        self.cfHandler = cfHandler
        self.dom = dom
        self.dtype_list2 = self.dom.dtype_listPreproc
        self.PreExVarTest = self.cfHandler.PreExVarTest
        self.tInit = time.time()

    def removeExVar_inCatLevels(self,idx,exVarList):
        if self.cfHandler.randomSelectCount:
          n=self.cfHandler.cat_count
        else:
          n = round(len(self.dtype_list2[idx].cat)*self.cfHandler.cat_proportion)   
        uniqueLevels=copy.deepcopy(self.dtype_list2[idx].cat) #using the deepcopy command the level filted to be used as test set is not deleted from cat in dtype list
        for ex in exVarList:
          uniqueLevels.remove(ex)
        return uniqueLevels, n
    
    def generate_exVar(self, uniqueLevels,n):
        random.seed(self.loopInterface.seed)
        exVar=random.sample(uniqueLevels,n) # if this error occures: "ValueError Sample larger than population or is negative", this is because of number of splits specified in model_loop is greater than number of unique split_variables existing in data
        if self.cfHandler.randomSelectCount:
          n=self.cfHandler.split_count
        else:
          n=round(len(exVar)*self.cfHandler.split_prop)
        random.seed(220498)
        exVarVal = random.sample(exVar,n)
        return exVar, exVarVal
    
    def select_exVar(self):
        PreExVarTest = [levelEx for ex in self.PreExVarTest for levelEx in ex] # flattening the list
        idx = next(idx for idx, dtype in enumerate(self.dtype_list2) if dtype.header == self.cfHandler.var)

        if self.cfHandler.filterFeatureWithRandomSeed:
          if self.cfHandler.onlyMinimalDatasetinTraining:
            uniqueLevels,n =self.removeExVar_inCatLevels(idx,PreExVarTest)
            exVar,exVarVal =self.generate_exVar(uniqueLevels,n)
            exVarTest = list(set(exVar) ^ set(exVarVal))
            ### Export list of uniqueVals (levels that should be filtered) ### Need to be saved externally since will be used in othe runs with same file
            # not needed to be passed to loopInterface since not needed in subsequent modules #
            path = str('preprocessing_bin/testdata_filter/uniqueVals_'+self.cfHandler.filenameDir+'_'+self.cfHandler.var+'_'+str(self.loopInterface.seed)) #Add random seed to file name
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
              json.dump(exVarTest, f, indent=2)     
          else:
            # Load listofFilters from minimalDataset 
            path = str('preprocessing_bin/testdata_filter/uniqueVals_'+self.cfHandler.filenameDir+'_'+self.cfHandler.var+'_'+str(self.loopInterface.seed))
            with open(path, 'r') as f:
              exVarTest = json.load(f)
            uniqueLevels,n =self.removeExVar_inCatLevels(idx,exVarTest)
            exVar,exVarVal =self.generate_exVar(uniqueLevels,n)

          # Add exVarTest to self.PreExVarTest: #
          self.PreExVarTest.append(exVarTest)  
          self.loopInterface.exVarVal = exVarVal 
          self.loopInterface.exVarTest = exVarTest
        else:
          self.loopInterface.exVarTest = [""]
    
    def create_testFilter(self):
        testFilter=helper_preproc.Filterlist(andFilter=False)
        if self.cfHandler.filterFeatureWithRandomSeed:
          if self.cfHandler.split_concatFeature_removeAllLevels:
              parts = self.loopInterface.exVarTest[0].split('_')
              if len(parts) == 2:
                  self.exVarTest1 = [parts[0]]
                  self.exVarTest2 = [parts[1]]
                  print("SplitVar: "+ self.exVarTest1[0] + " and " + self.exVarTest2[0])
              else:
                  # Handle the error case where the format is not as expected
                  raise Exception("Error: Expected string format 'pattern2_pattern2'. Change config split_concatFeature_removeAllLevels")
              testFilter.appendfilter(helper_preproc.filter(self.cfHandler.split_vars[0],uniqueVals=self.exVarTest1,exclude=True,dtype_list=self.dtype_list2))
              testFilter.appendfilter(helper_preproc.filter(self.cfHandler.split_vars[1],uniqueVals=self.exVarTest2,exclude=True,dtype_list=self.dtype_list2))
          else:
            if self.cfHandler.cv_yHat:
               excludeExVar = False
            else:
              excludeExVar = True
            
            testFilter.appendfilter(helper_preproc.filter(self.cfHandler.var,uniqueVals=self.loopInterface.exVarTest,exclude=excludeExVar,dtype_list=self.dtype_list2))
            print(self.loopInterface.exVarTest)

        elif self.cfHandler.filterRandomTestset:
          print("Random Testset - no Testfilter needed")
        else:
          # Manual configuration of training filters #
          testFilter.appendfilter(helper_preproc.filter(self.cfHandler.var, self.cfHandler.var_levels[self.loopInterface.sIdx], exclude=True, dtype_list=self.dtype_list2))  
        return testFilter
    
    def apply_filter(self, filterInstance, arr):
        t0 = time.time()
        # Filtering of dataset into train and test dataset
        # Output: Filtered datasets (filterArr and filterArr_test)
        if self.cfHandler.filterRandomTestset:
          indices = list(range(len(arr)))  # possible since all arrays have the same length
          random.Random(self.loopInterface.seed).shuffle(indices)
          # Use the shuffled indices to reorder each array
          arr = arr[indices]
          self.loopInterface.rowIdx_dOrg = copy.deepcopy(self.dom.rowIdx_dOrg[indices]) # is this altering rowIdx_dOrg? # 
          # Split each array # (sind die :,: so richtig?)
          split_point = round(len(arr) * self.cfHandler.split_percentage)
          filterArr, arrTest = arr[:split_point,:], arr[split_point:,:]
          _, self.loopInterface.rowIdx_dOrg = self.loopInterface.rowIdx_dOrg[:split_point], self.loopInterface.rowIdx_dOrg[split_point:]

        else: # same for randomfeature test and non-randomfeature test?
          if self.cfHandler.onlyMinimalDatasetinTraining or not self.cfHandler.use_onlyMinTestset:
            t0=self.performanceMetaTraining.timeMeter(str('Create exVar filter'),self.tInit,t0)
            filterArr, arrTest, filterListTrue = filterInstance.filterdata(arr,returnFilterList=True) # ???
            self.loopInterface.rowIdx_dOrg=copy.deepcopy(self.dom.rowIdx_dOrg[filterListTrue]) # nicht sicher ob richtig
            
            # Also get reversed filter of dOrg if aso training set should be used as test set  #
            self.loopInterface.rowIdx_dOrg_train = copy.deepcopy(self.dom.rowIdx_dOrg[~filterListTrue])

          else:
            # Creat training data from loaded filter #
            filterArr, arrSub,filterListTrue = filterInstance.filterdata(arr, returnFilterList=True)    # arrSub contains all levels of split variable that have been present in
                                                                    # the test set of the minimal dataset plus additional data of those levels
                                                                    # filtered that have not been present in the minimal dataset
            self.loopInterface.rowIdx_dOrg=copy.deepcopy(self.dom.rowIdx_dOrg[filterListTrue]) # keine Ahnung ob richtig
            # Keep only minimal dataset filter levels in data so that the test datset is the same as for the minimal dataset also with all other
            # data sources #
            testFilterMinDataset=helper_preproc.Filterlist()
            testFilterMinDataset.appendfilter(helper_preproc.filter(self.cfHandler.minfilterVar,uniqueVals=self.cfHandler.minfilterLevel,exclude=True, dtype_list=self.dtype_list2))#excluded part is in testData if True, header=header argument needed?
            _,arrTest,filterListTrue=testFilterMinDataset.filterdata(arrSub,returnFilterList=True)
            # Filter dOrg accordingly #
            self.loopInterface.rowIdx_dOrg=self.loopInterface.rowIdx_dOrg[filterListTrue]
          
          # # If training data consists of cv_yHat only test data should only contain the LOO Loc and year of the respective varCV split #
          if self.cfHandler.cv_yHat: 
            arrTest, filterListTrue = self.cv_yHat_filtering(arrTest)
            # Filter dOrg accordingly #
            self.loopInterface.rowIdx_dOrg=self.loopInterface.rowIdx_dOrg[filterListTrue]


        t0=self.performanceMetaTraining.timeMeter(str('Filtering of dOrg according to arrTest'),self.tInit,t0) 
        return filterArr, arrTest
    
    @staticmethod
    def random_shuffel(arr:np.array,seed:int):
      # Generate a permutation of indices based on the length of the array
      np.random.seed(seed)
      shuffled_indices = np.random.permutation(len(arr))
      print(shuffled_indices)
      arr[:] = arr[shuffled_indices]
      return arr

    @staticmethod
    def random_split(arr,split_percentage:float):
          split_point = round(len(arr) * split_percentage)
          if arr.ndim > 1:
              arrLarge, arrSmall = arr[:split_point, :], arr[split_point:, :]
          else:
              arrLarge, arrSmall = arr[:split_point], arr[split_point:]
          return arrLarge, arrSmall
    
    def train_valSplit(self, filterArr):
        t0=time.time()
        ###  Datasplit into train/val  ###
        if self.cfHandler.create_fixed_and_randomVal:
          # Create random val data #
          filterArr = self.random_shuffel(filterArr, self.loopInterface.seed)
          arrTrainI, arrValI = self.random_split(filterArr, self.cfHandler.split_percentage)

          # Filter rowIdx_dOrg_train accordingly #
          self.loopInterface.rowIdx_dOrg_train = self.random_shuffel(self.loopInterface.rowIdx_dOrg_train, self.loopInterface.seed)
          self.loopInterface.rowIdx_dOrg_train, _ = self.random_split(self.loopInterface.rowIdx_dOrg_train, self.cfHandler.split_percentage)
          
          # Create fixed val data #
          trainFilter=helper_preproc.Filterlist()
          trainFilter.appendfilter(helper_preproc.filter('val_group',uniqueVals=self.loopInterface.exVarTest,exclude=True,dtype_list=self.dtype_list2))
          _, arrValII = trainFilter.filterdata(filterArr)

          # arrTrain is identical for both random and fixed val #
          arrTrain, _, filterListTrue = trainFilter.filterdata(arrTrainI, returnFilterList=True)

          self.loopInterface.rowIdx_dOrg_train = self.loopInterface.rowIdx_dOrg_train[~filterListTrue]

          if self.cfHandler.randomSplitTrainVal:
            arrVal = arrValI
          else: 
            arrVal = arrValII

        elif self.cfHandler.randomSplitTrainVal:
          filterArr = self.random_shuffel(filterArr, self.loopInterface.seed)
          arrTrain, arrVal = self.random_split(filterArr, self.cfHandler.split_percentage, self.loopInterface.seed)
        # check formulation of condition #
        elif self.cfHandler.fixedValData or (not self.cfHandler.valDataAllways and not 
                                             +(self.cfHandler.models.NNModel.active or self.cfHandler.models.CNNModel.active or self.cfHandler.models.tabnet_model.active)):
          # No validation set is created #
          arrTrain = filterArr
          arrVal = self.dom.arrVal #needs to remain unchanged

          if self.cfHandler.cv_yHat:
            # If training data consists of cv_yHat, only data from the matching cv_split should be used during validation #
            cvFilter=helper_preproc.Filterlist(andFilter=False)
            if self.cfHandler.var != "varCV":
               if self.cfHandler.cv_yHatLOYO:
                  cvFilter.appendfilter(helper_preproc.filter("varCV", uniqueVals=self.exVarTest2, exclude=True,dtype_list=self.dtype_list2)) # check exclude true
            else:
              cvFilter.appendfilter(helper_preproc.filter(self.cfHandler.var, uniqueVals=self.loopInterface.exVarTest,exclude=True,dtype_list=self.dtype_list2))

            _, arrVal, filterListTrue=cvFilter.filterdata(arrVal,returnFilterList=True)
            _, arrTrain, filterListTrue=cvFilter.filterdata(arrTrain,returnFilterList=True)

          filterArr = None
        else:
          if self.cfHandler.runCrossValidation:
            trainFilter=helper_preproc.Filterlist()
            trainFilter.appendfilter(helper_preproc.filter(self.cfHandler.var,uniqueVals=self.cfHandler.interface.exVarVal,exclude=True, dtype_list=self.dtype_list2))
            arrTrain, arrVal = trainFilter.filterdata(filterArr)
            arrVal, _ = self.cv_yHat_filtering(arrVal)
            filterArr = None

        t0=self.performanceMetaTraining.timeMeter(str('Filtering of arrTrain and arrVal'),self.tInit,t0)
        return arrTrain, arrVal


    def cv_yHat_filtering(self, arr:np.array):
      filterListTrue = []
      if self.cfHandler.cv_yHat and self.cfHandler.var == "varCV":
        cvFilter=helper_preproc.Filterlist(andFilter=False)
        if self.cfHandler.cv_yHatLOLOYO:
          parts = self.loopInterface.exVarTest[0].split('_')
          if len(parts) == 2:
              exVarLoc = [parts[0]]
              exVarYear = [parts[1]]
              cvFilter.appendfilter(helper_preproc.filter(self.cfHandler.locvar,uniqueVals=exVarLoc,exclude=True,dtype_list=self.dtype_list2))
              cvFilter.appendfilter(helper_preproc.filter(self.cfHandler.yearvar,uniqueVals=exVarYear,exclude=True,dtype_list=self.dtype_list2))
        if self.cfHandler.cv_yHatLOLO:
           exVarLoc = self.loopInterface.exVarTest
           cvFilter.appendfilter(helper_preproc.filter(self.cfHandler.locvar,uniqueVals=exVarLoc,exclude=True,dtype_list=self.dtype_list2))
        if self.cfHandler.cv_yHatLOYO:
           exVarYear = self.loopInterface.exVarTest
           cvFilter.appendfilter(helper_preproc.filter(self.cfHandler.yearvar,uniqueVals=exVarYear,exclude=True,dtype_list=self.dtype_list2))
        # Filter test set #
        _,arr,filterListTrue=cvFilter.filterdata(arr,returnFilterList=True) # check if it works with exclude = False
      return arr, filterListTrue
           

    def train_testSplit(self):
        self.dom.rowIdx_dOrg = np.arange(0, len(self.dom.arr))
    
        self.select_exVar()
        testFilter = self.create_testFilter()
        filterArr, arrTest = self.apply_filter(testFilter, self.dom.arr)
        return filterArr, arrTest
    
    def dropCln_loop(self, dropColumns_list ,dataset_dict,dtype_list):
        for key, dt in dataset_dict.items():
          dt = my_utils.dropCln(dt,dtype_list,dropColumns_list)
          dataset_dict[key] = dt
        return dataset_dict

    def find_nonTraining_levels(self,dataset_dict):
        tNan=time.time()
        t00=time.time()
        # Modify dtype_list and categorical columns according to training dataset and correct fractions in arrays #
        dtype_listFilter = copy.deepcopy(self.dtype_list2_mod)
        deleteCln_list = []
        dropVar = []
        for clnidx, cln in enumerate(dtype_listFilter):
            if cln.type=='categorical':
              t00=time.time()
              for lidx,level in enumerate(self.dtype_list2_mod[clnidx].cat):
                arrpos=self.dtype_list2_mod[clnidx].arrpos+lidx
                # Check if col consists only of 0 meaning that level is not contained in training data &
                # Check if col consists only of 1 meaning that only a single level is contained in the training data &
                # Check if col in trainArr consists only of nan (only fraction values between 0 and 1)
                TFidxA=np.logical_or(dataset_dict['arrTrain'][:,arrpos]==0,np.isnan(dataset_dict['arrTrain'][:,arrpos]))
                TFidxB=np.logical_or(dataset_dict['arrTrain'][:,arrpos]==1,np.isnan(dataset_dict['arrTrain'][:,arrpos]))
                colA=dataset_dict['arrTrain'][TFidxA,arrpos]
                colB=dataset_dict['arrTrain'][TFidxB,arrpos]

                if len(colA)==len(dataset_dict['arrTrain'][:,arrpos]) or len(colB)==len(dataset_dict['arrTrain'][:,arrpos]): # if all elements of column for the respective level are zero or nan this level is not present in the training data and must be deleted
                  deleteCln_list.append((clnidx, arrpos))
                  dtype_listFilter[clnidx].cat.remove(level)

                  # Delete genotype rows from test set and from validation set that are not present in the training data set #
                  if cln.header==self.cfHandler.genotypevar:
                    if self.cfHandler.deleteNewGeno: 
                      # delete unknown genotypes in test data
                      TFidx=dataset_dict['arrTest'][:,arrpos]!=1
                      dataset_dict['arrTest']=dataset_dict['arrTest'][TFidx,:]
                      # delete those genotypes also from dOrg (untranslated test set)
                      self.loopInterface.rowIdx_dOrg=self.loopInterface.rowIdx_dOrg[TFidx]

                      # delete unknown genotypes in val data
                      if len(dataset_dict['arrVal'])!=0:
                        TFidx=dataset_dict['arrVal'][:,arrpos]!=1
                        dataset_dict['arrVal']=dataset_dict['arrVal'][TFidx,:] # delete rows that have this level

            else: # numeric columns
              # Remove those numeric columns that have no variance in the Training data #
              if self.dtype_list2_mod[clnidx].sd == 0:
                dropVar.append(self.dtype_list2_mod[clnidx].header)

        # Sort deletCln_dict in descending order so columns can be deleted correctly #
        deleteCln_list = sorted(deleteCln_list, key=lambda item: item[1], reverse=True)
        tx=self.performanceMetaTraining.timeMeter(str('Replace NaN in not-del col with (new) fraction in all datasets'),self.tInit,tNan)
        tx=self.performanceMetaTraining.timeMeter(str('1 round array and dtypelist correction'),self.tInit,t00)
        dropVar = list(np.unique(dropVar))

        return deleteCln_list, dropVar, dtype_listFilter
    
    def nan_to_fraction(self, deleteCln_list, dataset_dict):
      # Extract all arrpos from the deleteCln_list
      deleteCln = [arrpos for _, arrpos in deleteCln_list]
      for clnidx, cln in enumerate(self.dtype_listFilter):
        if cln.type=='categorical':
          for lidx,level in enumerate(self.dtype_list2_mod[clnidx].cat):
            arrpos=self.dtype_list2_mod[clnidx].arrpos+lidx
            if arrpos not in deleteCln:
                for key, dt in dataset_dict.items():
                    TFidxNan=np.isnan(dt[:,arrpos]) # why only fraction if nan ???
                    if min(TFidxNan)!=max(TFidxNan):  # dont know if this brings performance advantage
                        for bidx,bool in enumerate(TFidxNan):
                            if bool: # also in other columns of variable                 
                                for lidx,level in enumerate(self.dtype_list2_mod[clnidx].cat):
                                    dt[bidx,self.dtype_list2_mod[clnidx].arrpos+lidx] = 1/len(self.dtype_listFilter[clnidx].cat)
                    dataset_dict[key] = dt
      return dataset_dict
    
    def update_arrpos(self, dataset_dict, deleteCln_list, dropVar):
        # Adjust arrpos in dtype list
        for key, value in deleteCln_list:
            item = self.dtype_listFilter[key]
            if item.type == 'categorical':
                if len(item.cat) == 0:
                    dropVar.append(item.header)
                else:
                    # Delete level col from all arrays
                    for keyarr, dt in dataset_dict.items():
                        dataset_dict[keyarr] = np.delete(dt, value, axis=1)
                    # Update cat #
                    levelIdx = value - self.dtype_list2_mod[key].arrpos
                    level = self.dtype_list2_mod[key].cat[levelIdx]
                    self.dtype_list2_mod[key].cat.remove(level)
                    # Update arrpos in dtype_list2_mod #
                    for clnidx2, cln2 in enumerate(self.dtype_list2_mod):
                        if value < self.dtype_list2_mod[clnidx2].arrpos:
                            self.dtype_list2_mod[clnidx2].arrpos -= 1
        dropVar = list(np.unique(dropVar))
        return dataset_dict, dropVar

    def main_CV(self, loopInterface: interface_loop):# nicht sicher ob dom übergeben werden muss
        #self.dom = dom
        self.performanceMetaTraining= helper_preproc.performanceMeter()
        self.loopInterface = loopInterface
        dataset_dict={}  

        ### Generate arrTrain, arrVal and arrTest ##
        filterArr, dataset_dict['arrTest'] = self.train_testSplit()
        dataset_dict['arrTrain'], dataset_dict['arrVal'] = self.train_valSplit(filterArr)

        # arrVal correct, arrTrain correct, arrTest needs to be arrTrain and arrTest appended #
        if self.cfHandler.trainSet_in_testSet:
          dataset_dict['arrTest'] = np.vstack((dataset_dict['arrTest'], dataset_dict['arrTrain']))
          self.loopInterface.rowIdx_dOrg = np.concatenate((self.loopInterface.rowIdx_dOrg, self.loopInterface.rowIdx_dOrg_train))

        # Check which arrays in dataset_dict are emty and delete those from dict #
        # Iterate over the dictionary and remove empty elements
        dataset_dict = my_utils.delete_emptyDictElement(dataset_dict)

        # Create grouping_cln for custom grouping loss #
        self.get_loss_groupingArr(dataset_dict)
        
        # Drop columns #
        dataset_dict = self.dropCln_loop(self.cfHandler.dropColumns, dataset_dict, self.dtype_list2)
        # Update dtype_list2 - remove droped columns #
        self.dtype_list2_mod = helper_preproc.updateDtype_list(self.dtype_list2,self.cfHandler.dropColumns)
        # Excluded those levels from arr that are not availbale in arrTrain #
        deleteCln_list, dropVar, self.dtype_listFilter = self.find_nonTraining_levels(dataset_dict) #check if dataset_dict arrTrain is changed
        # Replace unseen level (all col of feature zero) by fraction or remove row #
        dataset_dict, rowIdxRemain_dict = helper_preproc.unseenLevels_toFractions(self.dtype_list2_mod,dataset_dict,self.cfHandler.varRemoveUnseenLevels) # not sure which dtype list should be handed over here
        self.loopInterface.rowIdx_dOrg = self.loopInterface.rowIdx_dOrg[rowIdxRemain_dict['arrTest']]

        # Make sure grouping arr has the same no of rows as arrTrain and arrVal #
        self.loopInterface.arrTrain_grouping = self.loopInterface.arrTrain_grouping[rowIdxRemain_dict['arrTrain']]
        self.loopInterface.arrVal_grouping = self.loopInterface.arrVal_grouping[rowIdxRemain_dict['arrVal']]
        
        # Replace nan by fraction (1/no of levels of variable) #
        dataset_dict = self.nan_to_fraction(deleteCln_list, dataset_dict) # too slow
        # Update arrpos in dtype_listFilter and remove deleteCln from all arrays in dataset_dict #
        dataset_dict, dropVar = self.update_arrpos(dataset_dict, deleteCln_list, dropVar) # too slow
        # dropVar clns need to be removed both from arr aswell as from dtype_listFilter - use dropCln methode #
        dataset_dict = self.dropCln_loop(dropVar,dataset_dict,self.dtype_list2_mod) # must be mod otherwise not all column are deleted add. from dtype list cat
        # Update dtype_list2 - remove droped columns #
        self.dtype_list2_mod = helper_preproc.updateDtype_list(self.dtype_list2_mod,dropVar)

        # Split arr into in and out arrs #
        dataset_dict = helper_preproc.dataset_dict_loop(dataset_dict,helper_preproc.targetSplit,self.cfHandler.target_arr,self.dtype_list2_mod)

        # Save dtype_list2_mod to disc #
        #helper_preproc.export_dtypelist(str(self.loopInterface.seed),self.dtype_list2_mod, self.dom.dtype_listMod_path)
        if not self.cfHandler.runInferenceOnly:
          helper_preproc.export_dtypelist_append(str(self.loopInterface.seed),self.dtype_list2_mod, self.dom.dtype_listMod_path)
        
        # Transform target from float to integer. If first level is not eaqual to zero then 1 is substracted from all level #
        if self.cfHandler.classifier:
           self.classifier_preproc(dataset_dict,loopInterface)

        # Hand-over dataset_dict to self.loopInterface #
        self.loopInterface.dataset_dict = dataset_dict
        self.loopInterface.dtype_list2_mod = self.dtype_list2_mod

        return self.loopInterface #self.cfHandler, self.dom
    
    def get_arrpos_list(self, clnName_list:list):
        # get cln idx of groupvar cln in dtype_list #
        idx_list = []
        for idx,element in enumerate(self.dtype_list2):
            if hasattr(element, 'header') and element.header in clnName_list:
                idx_list.append(idx)
        # get arrpos_list #
        arrpos_list = []
        for clnIdx in idx_list:
          arrpos = self.dtype_list2[clnIdx].arrpos
          catlen = len(self.dtype_list2[clnIdx].cat)
          arrpos_all =list(range(arrpos, arrpos+catlen))
          arrpos_list.extend(arrpos_all)
        return arrpos_list


    def get_loss_groupingArr(self, dataset_dict):
      arrpos_list = self.get_arrpos_list(self.cfHandler.loss_grpvar)

      arrTrain_grouping = dataset_dict['arrTrain'][:,arrpos_list]
      arrVal_grouping    = dataset_dict['arrVal'][:,arrpos_list]

      # Translate into one-cln arr of int # -> assign one int per group #
      self.loopInterface.arrTrain_grouping =  self.assign_unique_group_ids(arrTrain_grouping)
      self.loopInterface.arrVal_grouping =    self.assign_unique_group_ids(arrVal_grouping)

    
    @staticmethod
    def assign_unique_group_ids(arr):
       """
       Assigns a unique integer ID to each unique group of rows in a NumPy array.
       Args:
           arr: A NumPy array representing the groups.
       Returns:
           A NumPy array of integers, where each integer represents a unique group ID.
       """
       if arr.size == 0:
           return np.array([]) #return empty array if input array is empty

       # Convert rows to strings for easy comparison
       row_strings = [','.join(map(str, row)) for row in arr]

       # Find unique row strings and their indices
       unique_rows, unique_indices = np.unique(row_strings, return_inverse=True)

       print("No of unique groupings for loss: ", str(len(unique_rows)))

       return unique_indices.astype(int)
       

    def mainModelUpdate(self, loopInterface: interface_loop): #Checken, nicht getestet ob funktioniert #
        self.loopInterface = loopInterface
        self.loopInterface.rowIdx_dOrg = np.arange(0, len(self.dom.arrPred)) #Not needed?
        self.performanceMetaTraining= helper_preproc.performanceMeter()
        dataset_dict = {}
        dataset_dict['arrTest'] = self.dom.arrPred

        dataset_dict['arrTrain'], dataset_dict['arrVal'] = self.train_valSplit(self.dom.arr)

        # Check which arrays in dataset_dict are emty and delete those from dict #
        # Iterate over the dictionary and remove empty elements
        dataset_dict = my_utils.delete_emptyDictElement(dataset_dict)
        
        # Drop columns #
        dataset_dict = self.dropCln_loop(self.cfHandler.dropColumns,dataset_dict, self.dtype_list2)
        # Update dtype_list2 #
        self.dtype_list2_mod = helper_preproc.updateDtype_list(self.dtype_list2,self.cfHandler.dropColumns)
        # Excluded those levels from arr that are not availbale in arrTrain #
        deleteCln_list, dropVar, self.dtype_listFilter = self.find_nonTraining_levels(dataset_dict)

        # Replace unseen level (all col of feature zero) by fraction or remove row #
        dataset_dict, rowIdxRemain_dict = helper_preproc.unseenLevels_toFractions(self.dtype_list2_mod,dataset_dict,self.cfHandler.varRemoveUnseenLevels) # not sure which dtype list should be handed over here
        self.loopInterface.rowIdx_dOrg = self.loopInterface.rowIdx_dOrg[rowIdxRemain_dict['arrTest']] # needed here?
        # Replace nan by fraction (1/no of levels of variable) #
        dataset_dict = self.nan_to_fraction(deleteCln_list, dataset_dict)
        # Update arrpos in dtype_listFilter and remove deleteCln from all arrays in dataset_dict #
        dataset_dict, dropVar = self.update_arrpos(dataset_dict, deleteCln_list, dropVar)
        # dropVar clns need to be removed both from arr aswell as from dtype_listFilter - use dropCln methode #
        dataset_dict = self.dropCln_loop(dropVar,dataset_dict,self.dtype_list2_mod)         

        # Update dtype_list2 - remove droped columns #
        self.dtype_list2_mod = helper_preproc.updateDtype_list(self.dtype_list2_mod,dropVar)
        # Save dtype_list2_mod to disc #
        helper_preproc.export_dtypelist(str(loopInterface.seed),self.dtype_list2_mod, self.dom.dtype_listMod_path)

        # Save training arr for checking #
        #with open(self.dom.arrTrain_path, 'w', newline='') as file:
        #  writer = csv.writer(file)
        #  writer.writerows(dataset_dict['arrTrain'])

        # Split arr into in and out arrs #
        dataset_dict = helper_preproc.dataset_dict_loop(dataset_dict,helper_preproc.targetSplit,self.cfHandler.target_arr,self.dtype_list2_mod)

        # Transform target from float to integer. If first level is not eaqual to zero then 1 is substracted from all level #
        if self.cfHandler.classifier:
           self.classifier_preproc(dataset_dict,loopInterface)

        # Hand-over dataset_dict to self.loopInterface #
        self.loopInterface.dataset_dict = dataset_dict
        self.loopInterface.dtype_list2_mod = self.dtype_list2_mod # welche 

        return self.loopInterface
    
    def main_dynPreproc(self,loopInterface: interface_loop):
       if self.cfHandler.runTrainingInference:
           loopInterface = self.mainModelUpdate(loopInterface)
       else:
           loopInterface = self.main_CV(loopInterface) 
       
       return loopInterface
    
    def classifier_preproc(self,dataset_dict,loopInterface):
      # Make class lables integer values and ensure that levels start with zero #
      for key in dataset_dict: 
        dataset_dict[key]['out'] = np.round(dataset_dict[key]['out']).astype(int)
        # This should be done once in static preproc and not seperatly for each array #
        if not np.any(self.cfHandler.targetLevels=="0"):
          dataset_dict[key]['out'] -= 1
      
      return dataset_dict
    

    
