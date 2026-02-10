import numpy as np
import csv
from scipy.stats import rankdata
import os
import re
import json
from utils.jsonhelper import nparrayEncoder
import pandas as pd
import yaml

import my_utils

# This script contains standalone helper functions only # 

def translateSringToIndex(arr=np.array([[]]), arr_header=np.array([]),groupCln_str=[]):
  # groupCln_str -> contains header names of column of type string
  # groupCln_num -> contains header names of column of type numeric (float or int)
  
  # Create array of indices for each string column and create dict for translation of indices to strings #
  groupClnStr_idx = np.where(np.isin(arr_header, groupCln_str))[0]
  string_idxArr = np.empty((len(arr),len(groupClnStr_idx)),dtype=int)
  uniqueStr_dict = {}

  for i, cln in enumerate(groupCln_str):
    clnIdx = groupClnStr_idx[i]
    unique_stings, string_idxList = np.unique(arr[:,clnIdx],return_inverse=True)
    # Store the unique strings in the dictionary
    uniqueStr_dict[cln] = unique_stings
    # Store the indices in the array
    string_idxArr[:, i] = string_idxList

  return string_idxArr, uniqueStr_dict
  
def calculate_ranks(targetArr=np.array([[]]),group_indices=[],decimal_roundTarget=int):
  # Only works with float arrays (e.g. translated arr) #
  # Step 3: Initialize an array for ranks
  ranks = np.zeros_like(targetArr, dtype=float)
  # Step 4: Calculate ranks within each group and for each target column
  for group in np.unique(group_indices):
      for col in range(len(targetArr[0])):
          # Extract values for the current group and column
          group_mask = group_indices == group # bool output
          values = np.around(targetArr[group_mask, col].astype(float),decimals=decimal_roundTarget)
          ## Sort values and calculate ranks
          #sorted_indices = np.argsort(values) #why does this give the indices and not the sorted values?
          ## Using 'average' method for handling ties in ranks
          #ranks[group_mask,col] = np.argsort(sorted_indices) + 1
          ranks[group_mask, col] = rankdata(-values, method='dense') # -values to reverse the order and assigne rank 1 to the largest value and not to the smallest yield value
  return ranks

def normalize_ranks(ranks):
  min_values=[]
  max_values=[]
  norm_ranks = np.zeros_like(ranks)
  for tidx in range(ranks.shape[1]):
      minT = np.min(ranks[:, tidx])
      maxT = np.max(ranks[:, tidx])
      rangeT = maxT - minT
      min_values.append(minT)
      max_values.append(maxT)
      if rangeT > 0:
        norm_ranks[:, tidx] = (ranks[:, tidx] - minT) / rangeT
      else:
        # Handle the case where all ranks are the same
        norm_ranks[:, tidx] = 1
  min_max_dict = {'min_values': min_values, 'max_values': max_values}
  return norm_ranks, min_max_dict


def reverse_normalize(normRanks,minT,maxT):
  original_value = normRanks*(maxT - minT) + minT # norm_value
  return original_value


def calculate_relative_values(targetArr=np.array([[]]), group_indices=[]):
    # Initialize an array for relative values
    relative_values = np.zeros_like(targetArr, dtype=float)
    sumStats_dict = {"meanVal":[],"sdVal":[],"minVal":[],"maxVal":[],"meanRelVal":[],"sdRelVal":[],"minRelVal":[],"maxRelVal":[]}

    # Get the unique groups
    unique_groups = np.unique(group_indices)
    
    # Loop through each group and perform vectorized operations
    for group in unique_groups:
        group_mask = (group_indices == group)
        
        # Extract values for the current group
        group_values = targetArr[group_mask, :].astype(float)
        
        # Calculate the mean and standard deviation for each column in the group
        group_means = np.mean(group_values, axis=0)
        group_sds = np.std(group_values, axis=0)
        
        # Calculate relative values (element-wise division by group mean)
        relative_values[group_mask, :] = np.divide(group_values, group_means, where=group_means!=0)
    
    return relative_values


def find_uniqueGroups(arr, arr_header, groupCln_num, groupCln_str):
  string_idxArr, uniqueStr_dict = translateSringToIndex(arr, arr_header, groupCln_str)
  groupCln_idx = np.where(np.isin(arr_header,groupCln_num))[0]
  
  unique_groups, group_indices = np.unique(np.column_stack((string_idxArr, arr[:,groupCln_idx].astype(int))),axis=0, return_inverse=True)

  # Check how many rows there are in each group #
  group_counts = np.bincount(group_indices)
  # Create a DataFrame to display the table
  #table_data = {'Group': unique_groups[:, 0], 'Count': group_counts}

  return unique_groups, group_indices


def calculate_progress(futures):
  allFuturesFinished=False
  while(not allFuturesFinished):
      progressTracker=0
      alljobsDone=True
      for index,thrd in enumerate(futures):
          if(thrd.done()):
              progressTracker+=1
          else:
              alljobsDone=False
      allFuturesFinished=alljobsDone
      progress = progressTracker/len(futures)*100
      print("Progress:  "+str(progress)+"%")
      import time
      time.sleep(1)


def compare_lists(list1,list2):
  # Find indices of elements in list1 not in list2
  unique_to_list1 = [i for i, element in enumerate(list1) if element not in list2]
  # Find indices of elements in list2 not in list1
  unique_to_list2 = [i for i, element in enumerate(list2) if element not in list1]
  return unique_to_list1, unique_to_list2


def extendHeader_byModTarget(target_arr, pattern, header=[]):
  target_arrMod=[]
  for target in target_arr:
    target_arrMod.extend([pattern+target])
  header.extend(target_arrMod)
  return target_arrMod, header


def dropCln(dataset,dtype_list,dropColumns=[]):
  delidx_list = []
  for col in dropColumns:
    for colidx in range(len(dtype_list)):
      if dtype_list[colidx].header == col:
        delidx = dtype_list[colidx].arrpos
        if dtype_list[colidx].cat !=[]:
          for catidx in range(len(dtype_list[colidx].cat)):
            delidx2 = delidx + catidx
            delidx_list.append(delidx2)
        else: delidx_list.append(delidx)
  dataset = np.delete(dataset,sorted(delidx_list, reverse=True), axis=1)
  return dataset


def patternCount_dict(list): 
    # Dictionary to count occurrences of each base pattern # 
    pattern_counts = {}
    # Regular expression to identify the base pattern (remove trailing digits and underscores)
    pattern_regex = re.compile(r"(.+?)(\d*)$")
    # Populate pattern_counts with counts of each base pattern
    for name in list:
        match = pattern_regex.match(name)
        if match:
            # Base pattern without the trailing digits
            base_pattern = match.group(1)
            pattern_counts[base_pattern] = pattern_counts.get(base_pattern, 0) + 1
    return pattern_counts


def export_dictToJson(path,dictionary):
  dictionary_string = json.dumps(dictionary, indent=4, cls=nparrayEncoder)
  with open(path, 'w') as file:
    file.write(dictionary_string)


def default_converter(o):
    """A helper function to convert numpy data types to python native data types"""
    if isinstance(o, np.float32):
        return float(o)
    raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')


def import_jsonToDict(path):
  dictionary={}
  with open(path)as f:
    dictionary = json.load(f)
  return dictionary


def reshape_data(arr, num_periods, num_features):
    """Reshape the data into a (samples, periods, features) format"""
    num_features_check = arr.shape[1] // num_periods
    if (num_features != num_features_check): 
       raise Exception("specified number of features and number of dimensions does not match input data")
    reshaped_array = np.empty((arr.shape[0], num_periods, num_features))

    for i in range(num_features):
        for j in range(num_periods):
            index = i * num_periods + j # cln index
            feature_data = arr[:,index]
            reshaped_array[:, j, i] = feature_data

    return reshaped_array


def delete_emptyDictElement(dataset_dict):
  for key, arr in list(dataset_dict.items()):
   if arr.shape[1]==0:
       del dataset_dict[key]
  return dataset_dict


def load_dataset(path):
    sepchar = my_utils.get_file_seperator(path)
    with open(path, newline='', encoding='utf-8-sig') as f: #encoding='latin-1'
        reader = csv.reader(f,delimiter=sepchar)   # txt files
        header = next(reader)            
        data = list(reader)
        
    # Transform into np.array #   
    data = np.array(data,dtype=object)
    return data, header


def read_file_toPandas(filepath, encodingC='utf-8-sig'):
    sepcha = my_utils.get_file_seperator(filepath)
    df = pd.read_table(filepath, sep = sepcha , encoding = encodingC)
    return df


def get_parent_dir(dirs):
    return os.path.commonpath(dirs)


def load_pd_df(path, encoding = 'utf-8-sig'):
    """ Load dataset and apply preprocessing steps """
    sepchar = my_utils.get_file_seperator(path)
    dataAll = pd.read_csv(path, delimiter=sepchar, encoding=encoding)
    return dataAll


def load_yaml(path):
    # Load the YAML config file #
    with open(path, 'r') as file:
        config = yaml.safe_load(file)
    return config
