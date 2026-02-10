#Step 1
import time
import numpy as np
import copy
import itertools
from itertools import compress
import json
from operator import itemgetter
import os

import my_utils as mu


### Performance test ###
class performanceMeter:
  def __init__(self,timelist=[]):
    self.timelist = timelist
  def timeMeter(self,name,tInit,t0): #list into which times are appended
    t1org=time.time()
    self.timelist.append([name,(t1org-t0),(t1org-tInit)])
    t0org=time.time()
    if name == 'end':
      return self.timelist,t0org
    else:
      return t0org

### Construct class for: 
#   1. data split (train, val, test) including filtering of data by selected features -> class Filterlist and class filter
#   2. seperating target (=output) from features (=input)
#   3. dropping unused features and update dtype_list2 --> class datasethandler

class Filterlist:
  def __init__(self,andFilter=True):
    self.listofFilters=[]
    self.andFilter=andFilter

  def appendfilter(self,filter):
    self.listofFilters.append(filter)
    
  def filterdata(self,dataset=np.array([]),returnFilterList=False):

    filterdata_perf=[]
    t000=time.time()
    booleanArr=np.empty((len(dataset),len(self.listofFilters)),dtype=bool) 

    for lidx,line in enumerate(dataset):
      t00=time.time()
      t0=time.time()
      for idx,checkfilter in enumerate(self.listofFilters):
        booleanArr[lidx,idx]=checkfilter.checkLine(line) 

    # Combine all Filters bools into a single bool indicating if the filtered element is present or not #
    if len(self.listofFilters) > 1:
      if self.andFilter: 
        booleanList = booleanArr[:,0] & booleanArr[:,1]
      else:
        booleanList = booleanArr[:,0] | booleanArr[:,1]
    else:
      booleanList = booleanArr[:,0]
    
    filterListTrue=[]
    filterListFalse=[]
    for lidx,line in enumerate(booleanList):
      if line:
        filterListTrue.append(lidx)
      else:
        filterListFalse.append(lidx)
      
    t001=time.time()
    name = 'check all line for all filters'
    duration = t001-t000
    filterdata_perf.append([name,duration])
    #print(str(name)+': '+str(duration))

    filterdataset_test=dataset[filterListTrue,:]
    filterdataset_train=dataset[filterListFalse,:]
    if returnFilterList:
      return filterdataset_train, filterdataset_test, booleanList
    else:
      return filterdataset_train, filterdataset_test
      
class filter:
  def __init__(self,cln,uniqueVals=[],high=None,low=None,exclude=True,dtype_list=[]):
    self.cln=cln #Wie sieht cln aus?
    self.dtype_list=dtype_list
    self.uniqueVals=uniqueVals
    self.high=high
    self.low=low
    self.exclude=exclude

    for colidx in range(len(self.dtype_list)):
      if self.dtype_list[colidx].header == self.cln:
        self.arrpos=self.dtype_list[colidx].arrpos
        self.dtype=self.dtype_list[colidx].type
        self.cat=np.array(self.dtype_list[colidx].cat) 
        self.mean=self.dtype_list[colidx].mean
        self.sd=self.dtype_list[colidx].sd
        break


  def checkLine(self,datasetLine=np.array([])):
    filterClnPos=[]
    found=None
    excludeline=None
    valuefound=None
    if self.uniqueVals!=[]:
      for idx,value in enumerate(self.uniqueVals):
        if self.dtype == 'categorical':
          plusidx=np.where(self.cat==value)[0]
          if len(plusidx)<1:
            raise Exception("Error: The value to be filter is not present in the self.cat list.")
          filterClnPos.append(self.arrpos+plusidx)
          valueCln = self.arrpos+plusidx

        if datasetLine[valueCln] == 1:
            found=True
            break
        else:
            found=False
    elif (self.low!=None and self.high!=None):
      if(self.low <= (datasetLine[self.arrpos]*self.sd+self.mean) <= self.high): 
        found = True
      else: found = False

    if self.exclude:
        excludeline= found
    else:
        excludeline= not found
    return excludeline
              
      
class FilterlistFront:
  def __init__(self,andFilter=True,header=[]):
    self.listofFilters=[]
    self.header = header
    self.andFilter=andFilter

  def appendfilter(self,filter):
    self.listofFilters.append(filter)
    
  def filterdata(self,dataset=np.array([]),modifyTarget=False,targetPos=[]): 
    filterdata_perf=[]
    t000=time.time()

    booleanList=np.empty((len(dataset)),dtype=bool)      
    for lidx,line in enumerate(dataset):
      t00=time.time()
      t0=time.time()
      for idx,checkfilter in enumerate(self.listofFilters):
        booleanList[lidx]=checkfilter.checkLineFront(line)
        if self.andFilter:
          if not booleanList[lidx]:
            break
      else:
        continue

    filterListTrue=[]
    filterListFalse=[]
    for lidx,line in enumerate(booleanList):
        if line == True:
          filterListTrue.append(lidx)
        else:
          filterListFalse.append(lidx)


    if modifyTarget:
      filterdataset_test = np.zeros((len(filterListTrue),4*len(targetPos)),dtype=object) # *4 because the array will contain the target, the index of the line of the filtered target, the rank of the target and the normalized rank

      for idx,tidx in enumerate(filterListTrue):
        for clnidx,targetidx in enumerate(targetPos):
          filterdataset_test[idx][clnidx]=dataset[tidx][targetidx]
          filterdataset_test[idx][clnidx+len(targetPos)]=tidx

    else:
      filterdataset_test=np.zeros((len(filterListTrue),len(dataset[0])),dtype=object)
      filterdataset_train=np.zeros((len(filterListFalse),len(dataset[0])),dtype=object)

      for idx,tidx in enumerate(filterListTrue):
        filterdataset_test[idx]=dataset[tidx]

      for idx,tidx in enumerate(filterListFalse): 
        filterdataset_train[idx]=dataset[tidx]

    t001=time.time()
    name = 'check all line for all filters'
    duration = t001-t000
    filterdata_perf.append([name,duration])
    print(str(name)+': '+str(duration))

    if modifyTarget:
      return filterdataset_test
    else: 
      return filterdataset_train, filterdataset_test
    
  def np_filter(self,dataset=np.array([])):
    booleanList=np.empty((len(dataset),len(self.listofFilters)),dtype=bool)

    for idx,filterInstance in enumerate(self.listofFilters):
      clnIdx = np.where(self.header == filterInstance.cln)[0][0]
      booleanList[:,idx] = np.isin(dataset[:, clnIdx].astype(str), filterInstance.uniqueVals) 

    if self.andFilter:
      filter_mask = np.all(booleanList, axis=1)
    else: 
      filter_mask = np.any(booleanList, axis=1)

    arrTrue = dataset[filter_mask]
    arrFalse = dataset[~filter_mask]

    rowIdx_true = np.nonzero(filter_mask)[0]
    rowIdx_false = np.nonzero(~filter_mask)[0]

    print('filtering of arr completed')
    return arrFalse, arrTrue, rowIdx_false, rowIdx_true
    

class filterFront:
  def __init__(self,cln="",dtype="",header=[],uniqueVals=[],high=None,low=None,exclude=True,seed=None,proportion=None):
    self.cln=cln # column name
    self.dtype = dtype
    self.header = header
    self.uniqueVals=uniqueVals
    self.high=high
    self.low=low
    self.exclude=exclude
    self.seed=seed
    self.proportion=proportion

    for colidx,col in enumerate(header):
      if  col == self.cln:
        self.arrpos=colidx
        break


  def checkLineFront(self,datasetLine=np.array([])):
    filterClnPos=[]
    found=None
    excludeline=None
    valuefound=None
    if self.uniqueVals!=[]: #if uniqueVals argument in function call is not empty than a categorical filter shall be applied
      t00=time.time()
      t0=time.time()
      for idx,value in enumerate(self.uniqueVals):
        if self.dtype == 'categorical':
          valueCln = self.arrpos

        if datasetLine[valueCln] == value:
            found=True
            break
        else:
            found=False
        t1 = time.time()
        t0 = time.time()

    elif (self.low!=None and self.high!=None):
      if(self.low <= datasetLine[self.arrpos] <= self.high):
        found = True
      else: found = False

    if self.exclude==True:
        excludeline= found
    else:
        excludeline= not found
    return excludeline 
  

class typeinfo:
  def __init__(self,mean=float('nan'),sd=float('nan'),type="",cat=[],catFrq=[],arrpos=0,header=""):
    self.mean=mean
    self.sd=sd
    self.type=type
    self.cat=cat[:] 
    self.catFrq=catFrq[:]
    self.arrpos=arrpos
    self.header=header
  def getlen_catLevels(self):
    if(self.type=='categorical'):
      return(len(self.cat))
    else:
      return(1)
  def getcatname(self,catidx):
    if(self.cat == []):
      return ''
    else:
      return self.cat[catidx]
    

def addColToDtypeList(dtype_list,addCols_arr,arr,clnIdx):
  for i in range(len(addCols_arr)):
    dtype_list.append(typeinfo())
    dtype_list[len(dtype_list)-1+i].header=addCols_arr[i]
    dtype_list[len(dtype_list)-1+i].type='float'
    dtype_list[len(dtype_list)-1+i].arrpos=clnIdx 
    dtype_list[len(dtype_list)-1+i].cat=[]
    dtype_list[len(dtype_list)-1+i].catFrq=[]
    dtype_list[len(dtype_list)-1+i].mean=round(np.nanmean(arr[:,clnIdx]),15)
    dtype_list[len(dtype_list)-1+i].sd=round(np.nanstd(arr[:,clnIdx]),15)

  return dtype_list

### Update dtypelist (needs no self objects): ###
def updateDtype_list(dtype_listold,dropObjects,target=False):
    dtype_listUpdate = copy.deepcopy(dtype_listold)
    idxList = []
    for col in dropObjects:
      for clnidx in range(len(dtype_listUpdate)):
          if target:
            if dtype_listUpdate[clnidx].header != col:
              if dtype_listUpdate[clnidx].type != 'float':
                n_arrpos = len(dtype_listUpdate[clnidx].cat)
              else: 
                n_arrpos=1
              idxList.append(clnidx)
          else:
            if dtype_listUpdate[clnidx].header == col:
              arrpos = dtype_listUpdate[clnidx].arrpos
              if dtype_listUpdate[clnidx].type != 'float':
                n_arrpos = len(dtype_listUpdate[clnidx].cat)
              else: 
                n_arrpos=1
              Lidx = clnidx
              idxList.append(Lidx)
              
              for colidx in range(len(dtype_listUpdate)):
                if arrpos < dtype_listUpdate[colidx].arrpos:
                  dtype_listUpdate[colidx].arrpos = dtype_listUpdate[colidx].arrpos - n_arrpos

    for idx in sorted(idxList, reverse = True):
      del dtype_listUpdate[idx]
    return dtype_listUpdate

def export_dtypelist(title,dtype_list,path):
  List=[]
  for obj in dtype_list:
    List.append(obj.__dict__)

  if not os.path.exists(os.path.dirname(path)):
        os.makedirs(os.path.dirname(path))
  dtype_dict={title:List}
  mu.export_dictToJson(path, dtype_dict)


def export_dtypelist_append(title,dtype_list,path):
  List=[]
  for obj in dtype_list:
    List.append(obj.__dict__)

  dtype_dict={title:List}
  
  if os.path.exists(path):
      # If the file exists, read its content and append the new data
      with open(path, 'r') as file:
          existing_data = json.load(file)
      
      # Merge existing data with new data
      if title in existing_data:
        raise Exception('Dtype list key is already existing in file on disk. Pls clear dtypelist file for pipiline re-run.')
      else:
          existing_data.update(dtype_dict)
  else:
      # If the file doesn't exist, initialize with new data
      existing_data = dtype_dict
  
  # Write the updated data back to the file
  mu.export_dictToJson(path, dtype_dict)


def load_dtypelist_dict(path):
  dtypelist_dict = mu.import_jsonToDict(path)
  return dtypelist_dict

def import_dtypelist(title, dtypelist_dict):
  dtype_list=dtypelist_dict[title]
  dtype_list2=[]

  for i in range(len(dtype_list)):
    tempobj=typeinfo()
    tempobj.__dict__=dtype_list[i]
    dtype_list2.append(tempobj)
  return dtype_list2


# Standalone Functions #
def determ_arrWidth(dtype_list2,header): #to slow
  headerarr = np.array([])
  arraysize=0
  for typeidx in range(len(dtype_list2)):
    arraysize+=dtype_list2[typeidx].getlen_catLevels()
    for colidx in range(dtype_list2[typeidx].getlen_catLevels()): 
      headerarr = np.append(headerarr,np.array(header[typeidx] + "_" + dtype_list2[typeidx].getcatname(colidx))) 
  return headerarr, arraysize
        

def Ztransformation(onedimArr,mean,sd):
  if sd==0:
    outputArr=0
  else:
    outputArr=(onedimArr-mean)/sd # Z-transformation
  return outputArr

def Ztransform_HistEnvdata(histEnvdata,histEnvdata_header,dtype_list,excludeCols=[]):
  # Create traindata_header #
  traindata_header=[]
  for col in dtype_list:
    traindata_header.append(col.header)

  # Find col index of col from histEnvdata in traindata #
  # Get indices of elements which are not in excludeCols
  header_indices=[idx for idx, header in enumerate(histEnvdata_header) if header not in excludeCols]
  dtype_indices=[traindata_header.index(item) if item in traindata_header else None for item in histEnvdata_header]

  ### Overwrite original cols with translated cols, excludeCols remain untranslated ###
  for colidx in header_indices:
    histEnvdata[:,colidx]=Ztransformation(histEnvdata[:,colidx], dtype_list[dtype_indices[colidx]].mean, dtype_list[dtype_indices[colidx]].sd)
    # Replace nan's with zero since this is mean of Z-transformation #
    histEnvdata[:,colidx]=np.where(np.isnan(histEnvdata[:,colidx]), 0, histEnvdata[:,colidx])
  return histEnvdata

  
def get_startEndIdx(nofCols:int,nofWorker:int):
  sum=0
  colsPerWorker=int(nofCols/(nofWorker-1))
  startidxs=[]
  endidxs=[]
  for wrkIdx in range(nofWorker-1):
    startidxs.append(wrkIdx*colsPerWorker)
    endidxs.append(wrkIdx*colsPerWorker+colsPerWorker-1)
  if(endidxs[len(endidxs)-1]!=nofCols-1):
    startidxs.append(endidxs[len(endidxs)-1]+1)
    endidxs.append(nofCols-1)
  return startidxs,endidxs


def find_targetGroupIndices(cfHandler, data, header):
  if cfHandler.getRanks or cfHandler.genotype_rank_target or cfHandler.make_target_relativ:
    groupCln_num=[]
    _, group_indices = mu.find_uniqueGroups(data, header, groupCln_num, cfHandler.RelRank_var)
  else:
    group_indices = np.array([])
  return group_indices

def unseenLevels_toFractions(dtype_list2,dataset_dict,varRemove=[]):
    """Replace categorical feature levels that have not been present 
    in training data with fraction 1/len(levels of feature). Other 
    alternatives are 1) 0 in all col of feature, 2) add. col for unseen levels"""
    # Create rowIdx_remainDict #
    rowIdx_dict = {}
    for key, arr in dataset_dict.items():
      rowIdx_dict[key] = np.arange(arr.shape[0])

    catIdxs = [idx for idx, element in enumerate(dtype_list2) if element.type == 'categorical']
    for clnIdx in catIdxs:
        levels = dtype_list2[clnIdx].cat
        arrposStart = dtype_list2[clnIdx].arrpos
        arrposEnd = arrposStart + len(levels)
        # Find all rows that contain only zeros #
        for key, arr in dataset_dict.items():
          zeroRowIdxs = (arr[:, arrposStart:arrposEnd] == 0).all(axis=1)
          if dtype_list2[clnIdx].header in varRemove:
            arr = arr[~zeroRowIdxs, :]
            rowIdx_dict[key] = rowIdx_dict[key][~zeroRowIdxs]
          else: 
             arr[zeroRowIdxs, arrposStart:arrposEnd] = 1/len(levels)
          dataset_dict[key] = arr

    return dataset_dict, rowIdx_dict

def targetSplit(data,key,clnName_array,dtype_list):
  delidx_list = []
  for target in clnName_array:
    for colidx in range(len(dtype_list)):
      if dtype_list[colidx].header == target:
        delidx = dtype_list[colidx].arrpos
        if dtype_list[colidx].cat !=[]: # if numeric it should be empty
          for catidx in range(len(dtype_list[colidx].cat)):
            delidx = delidx + catidx
            delidx_list.append(delidx)
        else: delidx_list.append(delidx) 
  
  input_arr=np.delete(data,sorted(delidx_list,reverse=True), axis=1) # target
  output_arr = np.take(data,sorted(delidx_list,reverse=True), axis=1)
  dict_inout = {'in': input_arr, 'out': output_arr}
  
  return dict_inout

def dataset_dict_loop(dataset_dict, func, *args, **kwargs):
    """
    Generalized loop for processing dataset dictionary items with a specified function.
    This version accounts for functions that do not return a value.
    """
    for key, data in dataset_dict.items():
        # Apply the passed function to each item
        result = func(data, key, *args, **kwargs)
        # Only update dataset_dict if the function returns a value
        if result is not None:
            dataset_dict[key] = result
    return dataset_dict

def get_arrposArr_fromClnList(clnList,dtype_list):
  missingFeature = []  # List to track missing features
  found_headers = set()  # Set to track headers that have been matched

  # Using list comprehension to filter and extract arrpos
  arrpos_list = [
      list(range(dtype_obj.arrpos, dtype_obj.arrpos + len(dtype_obj.cat) + 1)) 
      if dtype_obj.cat else [dtype_obj.arrpos]
      for header in clnList
      for dtype_obj in dtype_list
      if dtype_obj.header == header and not found_headers.add(header)  # Track found headers
  ]
  
  # Identify missing features
  missingFeature = [header for header in clnList if header not in found_headers]
  # Update clnList by removing missing features
  clnListNew = [header for header in clnList if header not in missingFeature]
  # Flattening the list of lists into a single list
  arrpos_flat_list = [item for sublist in arrpos_list for item in sublist]
  # Convert the flat list to numpy array
  arrpos_np_array = np.array(arrpos_flat_list)

  # Check if all col are contained #
  if len(clnList) > len(arrpos_flat_list):
    print("features: ", missingFeature,"were not available in arr.")

  return clnListNew , arrpos_np_array

