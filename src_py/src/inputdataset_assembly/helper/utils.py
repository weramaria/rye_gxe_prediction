# Load libraries #
import numpy as np
from itertools import compress
import os,fnmatch
import pandas as pd

# General utility functions #
def load_filelist_asPandas(path,namePattern,multiple_files):
    os.chdir(path)
    # Merge soil data GLX output files #
    output_path = path+'/concaternated_dataAll.txt' 
    output_exists= os.path.isfile(output_path)
    envList = []
    if not output_exists:
        if multiple_files:
            file_list = fnmatch.filter(os.listdir('.'),namePattern)
            for f in file_list:
                wDF=pd.read_table(f, encoding ='utf-8-sig')
                envList.append(wDF)
            envDF = pd.concat(envList, axis=0, ignore_index=True)

            # Save concaternated file #
            envDF.to_csv(output_path, sep='\t', index=False)
        else:
            filepath=path+'/'+namePattern
            envDF = pd.read_table(filepath, encoding ='utf-8-sig')
    else:
        envDF = pd.read_table(output_path, sep='\t', encoding ='utf-8-sig')

    return envDF


def findIdx_closest_value(array, value):
    # convert array to a numpy array
    array = np.array(array)
    # find the absolute difference of each element with the value
    diff = np.abs(array - value)
    # get the index of the minimum difference
    idx = diff.argmin()
    # return the index
    return idx

# Custom function to check if all elements in an object np.array are nan
def all_nan(arr):
    for item in arr:
        if not (isinstance(item, float) and np.isnan(item)):
            return False
    return True

# Merge multiple columns #
def mergeCol(df, colIdxList=[] ,sep=","):
    str_split=np.empty((len(df),1),dtype=object)
    for lineidx, line in enumerate(df):
        str_split[lineidx]=sep.join([str(n) for n in df[lineidx][colIdxList]])
    return str_split  

# Generate list of col indices of 2nd duplicated col to be used to delete this columns #
def del_duplicated_col(header):
  # Initialize an empty list to store unique column names and their indices
  unique_indices = []
  # Create a dictionary to keep track of seen column names and their indices
  seen_columns = {}
  # Iterate through the original array
  for idx, column_name in enumerate(header):
      # If the column name is not in the seen_columns dictionary, it's the first occurrence
      if column_name not in seen_columns:
          unique_indices.append(idx)
          seen_columns[column_name] = idx
  return unique_indices

# Left join weather data to pheno data #
# return array must have same length as pheno array #
def left_join_by(df1,df2,header_df1,header_df2,mergeVars,exludeMissing=False):
    # mergeVars is a list []
    # Find clnidx of key variables to be joined by #
    keyvarIdxList1=[]
    keyvarIdxList2=[]
    for varidx,var in enumerate(mergeVars):
        for clnidx,cln in enumerate(header_df1):
            if var == cln:
                keyvarIdxList1.append(clnidx)
        for clnidx2,cln2 in enumerate(header_df2):
            if var == cln2:
                keyvarIdxList2.append(clnidx2)
    if len(mergeVars)>1:
        df1, header_df1, uniqueKey,filterHeader = appendMergeCol(df1, header_df1, keyvarIdxList1, mergeVars)
        df2, header_df2,uniqueKeySoil,filterHeader = appendMergeCol(df2, header_df2,keyvarIdxList2, mergeVars)
    else:
        uniqueKey=np.unique(df1[:,keyvarIdxList1[0]])
        filterHeader=mergeVars[0]
    for clnidx,cln in enumerate(header_df1):
      if cln == filterHeader:
          keyIdx1=clnidx
          break
    for clnidx,cln in enumerate(header_df2):
      if cln == filterHeader:
          keyIdx2=clnidx
          break
    # Filter dt2 for key variables of line in dt1 #
    jointDF=np.empty((len(df1),len(df1[0])+len(df2[0])),dtype=object)
    removeRowList = []
    listMissingLevels=[]
    for levelidx,level in enumerate(uniqueKey): # unique lat_long level of pheno df
        TFEnvList = df1[:,keyIdx1] == level
        filterLevelList=list(compress(range(len(TFEnvList)), TFEnvList))
        df1Level=df1[filterLevelList,]
        TFidxList=df2[:,keyIdx2]==level
        filteridxList=list(compress(range(len(TFidxList)), TFidxList))
        if len(filteridxList) > 1:
          raise Exception("Number of filtered lines is >1. Lines to be merged cannot be uniquely identified.")
        elif len(filteridxList) <1:
          if exludeMissing:
            removeRowList.extend(filterLevelList)
            listMissingLevels.append(level)
          else:
            jointDF[filterLevelList,len(df1[0]):len(jointDF[0])]=np.nan
            listMissingLevels.append(level)
        else:
          jointDF[filterLevelList,len(df1[0]):len(jointDF[0])]=df2[filteridxList,]
        jointDF[filterLevelList,0:len(df1[0])]=df1Level

    jointDF = np.delete(jointDF,removeRowList, axis=0)
    
    # Delet columns that are double #
    jointHeader = np.hstack((header_df1,header_df2))
    # Check which columns are duplicated #
    unique_indices = del_duplicated_col(jointHeader)
    
    # Delete duplicated columns #
    jointDF = jointDF[:,unique_indices]
    jointHeader = jointHeader[unique_indices]
    
    return jointDF, jointHeader, listMissingLevels #### check missings

def appendMergeCol(df, header_df, keyvarIdxList, mergeVars):
    str_split = mergeCol(df, colIdxList=keyvarIdxList, sep=",")
    uniqueKey=np.unique(str_split)
    filterHeader = "_".join(mergeVars)
    df = np.hstack((str_split, df))
    header_df = np.hstack((filterHeader, header_df))
    return df,header_df,uniqueKey,filterHeader


def get_file_seperator(filepath):
    ext = os.path.splitext(filepath)[1]
    if ext == '.csv': sepcha = "," 
    else: sepcha = "\t"
    return sepcha

def read_file_toPandas(filepath, encodingC='utf-8-sig'):
    sepcha = get_file_seperator(filepath)
    df = pd.read_table(filepath, sep = sepcha , encoding = encodingC)
    return df

