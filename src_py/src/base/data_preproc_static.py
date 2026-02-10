import time
import numpy as np
import csv
from csv import reader, writer
from numpy import savez_compressed
import os
from concurrent.futures import ThreadPoolExecutor
import threading
import pickle
import copy

import my_utils

from utils import helper_preproc
from initHandler.objectsHandler import objectsHandler
from initHandler.config_pipeline import config_pipeline

class preproc_static:
    def __init__(self, cfHandler:config_pipeline, dom:objectsHandler):
      self.cfHandler = cfHandler
      self.dom = dom
      self.mtx = threading.Lock()
      self.data = self.dom.arr
    
    # Only needed for model training #
    def find_targetGroupIndices(self, data, header):
      groupCln_num=[]
      _, group_indices = my_utils.find_uniqueGroups(data, header, groupCln_num, self.cfHandler.RelRank_var)
      return group_indices
    
    # Needed to add historical env data to test/prediction set #    
    def creat_locNameYearDict(self, data):
      # Get col idx of (lat,long) in data (phenotypic data) #
      for clnidx,cln in enumerate(self.dom.header):
        if cln == str(self.cfHandler.latitudevar+"_"+self.cfHandler.longitudevar): # should already be rounded from inputdata_assembly #
          latlongidx = clnidx
        if cln == self.cfHandler.locvar:
          locidx = clnidx
        if cln == self.cfHandler.yearvar:
          yearidx = clnidx

      self.uni_latlong, data_locIdx = np.unique(data[:, latlongidx], return_inverse=True)
      uni_locname, dataTrain_locnameIdx = np.unique(data[:, locidx], return_inverse=True)
      
      # Create a mapping from latitude-longitude index to location name index
      latlong_to_locname_idx = {latlong_idx: locname_idx for latlong_idx, locname_idx in zip(data_locIdx, dataTrain_locnameIdx)}
      # Create a dictionary that maps unique location coordinates to a tuple of index and location name
      mapLocidx = {loc: (idx, uni_locname[latlong_to_locname_idx[idx]]) for idx, loc in enumerate(self.uni_latlong)}

      if len(self.uni_latlong) != len(mapLocidx):
        raise Exception("Multiple locnames match to the same coordinate - check data.")
      self.dom.mapLocidxDict = mapLocidx

      ## Save mapLocidx dict #
      os.makedirs(os.path.dirname(self.dom.mapLocidxDictPath), exist_ok=True)
      with open(self.dom.mapLocidxDictPath, 'wb') as file:
        pickle.dump(mapLocidx, file)

      self.dom.data_locIdx=data_locIdx

      # Required years config #
      required_years = set(range(self.cfHandler.startyear, self.cfHandler.endyear + 1))

      # Creat loc-specific dictionary of intersecting years between histEnvData and phenotypic training data #
      # Initialize a dictionary to hold the location names and corresponding years
      locname_yearsDict = {}
      # Iterate over the unique location names
      for idx, locname in enumerate(uni_locname):
          # Create a boolean mask where dataTrain_locnameIdx matches the current index lidx
          mask = dataTrain_locnameIdx == idx
          # Extract and filter the years for these rows
          years = set(data[mask, yearidx].astype(int).flatten())
          intersected_years = years.intersection(required_years)
          # Store the location name and intersected years in the dictionary
          locname_yearsDict[locname] = intersected_years

      self.dom.locname_yearsDict = locname_yearsDict
      
      os.makedirs(os.path.dirname(self.dom.locname_yearsDictPath), exist_ok=True)
      with open(self.dom.locname_yearsDictPath, 'wb') as file:
        pickle.dump(locname_yearsDict, file)
      

    def initialize_dtypeList(self, data):
      print("Detect dtypes and store in dtype_list. \n")
      t00 = time.time()
      dtype_list=[]
      for i in range(len(self.data[0])):
          dtype_list.append(helper_preproc.typeinfo())
      self.t0=self.performanceMeta.timeMeter(str('Construction empty dtypeList'),self.tInit,t00)
      if self.cfHandler.markercoding012:
        marker_dtype='float'
      else:
        marker_dtype='categorical'

      header_conditions = {
          col_idx: {
              'is_rank': self.dom.header[col_idx].startswith('rank_') or self.dom.header[col_idx].startswith('normRank_'),
              'is_marker': self.dom.header[col_idx].startswith('M_'),
          }
          for col_idx in range(len(dtype_list))
      }
      # Initialize column types based on precomputed header conditions
      for col_idx, conditions in header_conditions.items():
          dtype_list[col_idx].header = self.dom.header[col_idx]
          if conditions['is_rank'] or self.dom.header[col_idx] in self.cfHandler.target_arr:
              dtype_list[col_idx].type = 'float'
          elif conditions['is_marker']:
              dtype_list[col_idx].type = marker_dtype
          else:
              dtype_list[col_idx].type = ''

      nofWorker = min(11, os.cpu_count())
      startidxs,endidxs=helper_preproc.get_startEndIdx(len(dtype_list),nofWorker)
      futures=[]
      with ThreadPoolExecutor(max_workers=nofWorker) as executor:
        for i in range(len(startidxs)):
            future = executor.submit(self.findDatatypesInArrayParalized,data,dtype_list,startidxs[i],endidxs[i])
            futures.append(future)
            
        my_utils.calculate_progress(futures)

      
      self.t0=self.performanceMeta.timeMeter(str('Dtype line check total'),self.tInit,self.t0)
      # Conditioning of determined dtypes #
      # Make integer columns to categorical and empty columns to floats #
      for eleidx in range(len(dtype_list)):
          if dtype_list[eleidx].type == "":
              print(f'Warning: column {dtype_list[eleidx].header} is empty. Remove this column.')
              dtype_list[eleidx].type = 'float'
          elif dtype_list[eleidx].type == 'int64':
              data[:,eleidx] = data[:,eleidx].astype(str)
              dtype_list[eleidx].type = 'categorical'
      self.t0=self.performanceMeta.timeMeter(str('Dtype corrections total'),self.tInit,self.t0)
      self.t0=self.performanceMeta.timeMeter(str('Dtype determination'),self.tInit,t00)

      timeList, self.t0=self.performanceMeta.timeMeter('end',self.tInit,self.t0)
      print(timeList)
      
      return dtype_list
    
    def fill_dtypeList_cat(self, data):
      floatcol=[]
      for typeidx,cln in enumerate(self.dtype_list2):
        t00 = time.time()
        dtype = cln.type
        if(dtype == 'categorical'):
          if type(data)==list:
            cat=np.unique((np.asarray([row[typeidx] for row in data]))) #Mem efficiency? Only because in cat a list object is needed
            cat=cat[(cat!="") & (cat!='nan')]
            cln.cat=cat.tolist()
          else:
            cat=np.unique(data[:,typeidx])
            cat=cat[(cat!="") & (cat!='nan')]
            cln.cat=cat.tolist()
        else:
          floatcol.append(typeidx)
          # Convert non-empty strings to float, and empty strings to NaN
          # Identify empty strings in the column
          empty_mask = data[:, typeidx] == ''

          # Convert empty strings to NaN
          converted_column = data[:, typeidx]
          converted_column[empty_mask] = np.nan
          
          # Create a copy of the column to work with
          converted_column = converted_column.astype(float)
          
          # Assign the converted column back to the original data
          data[:, typeidx] = converted_column  

      tnn=self.performanceMeta.timeMeter(str('Cat levels determ'),self.tInit,t00)
      self.t0=self.performanceMeta.timeMeter(str('Cat levels determ total'),self.tInit,self.t0)
  
      return floatcol, data
    
    def make_floatcol(self, data):
      floatcol=[]
      for typeidx,cln in enumerate(self.dtype_list2):
         dtype = cln.type
         if(dtype != 'categorical'):
          floatcol.append(typeidx)
          data[:,typeidx] = data[:,typeidx].astype(float)
      return floatcol
    
    def fill_dtypeList_arrpos(self):
      # Fill dtype_list2 arrpos (start cln position of variable in new translated array) #
      # Get vector of cln positions of float vaiables #        
      pos = 0
      floatpos=[]
      for element in self.dtype_list2:
        element.arrpos = pos
        pos += element.getlen_catLevels() # geht, weil jedes Element in dtype_list ein class type.info instance ist
        if element.type=='float':
          floatpos.append(element.arrpos)
      return floatpos
    
    def get_floatpos(self):
      floatpos=[]
      for element in self.dtype_list2:
          if element.type=='float':
            floatpos.append(element.arrpos)
      return floatpos
    
    def fill_dtypeList_stats(self,floatcol,data):
      for eleidx in range(len(floatcol)):
        ele = floatcol[eleidx]
        mean=round(np.nanmean(data[:,ele]),15)   #check precision float 64 bit has 16 significant digits
        sd=round(np.nanstd(data[:,ele]),15)      
        self.dtype_list2[ele].mean=mean
        self.dtype_list2[ele].sd=sd


    def paraTranslate_toOneHot(self, data, arr):
      # Translate array to one-hot encoding #
      print("Translation to one-hot encoding with multi threading") 
      NoOfWorkers = 8 # not sure if this is the best num 
      if len(self.dtype_list2)<NoOfWorkers: NoOfWorkers=NoOfWorkers-1
      startidxs,endidxs = helper_preproc.get_startEndIdx(nofCols=len(self.dtype_list2),nofWorker=NoOfWorkers)
        
      futures = []
      with ThreadPoolExecutor(max_workers=NoOfWorkers) as executor:
        for i in range(len(startidxs)):
            future = executor.submit(self.parallel_arrTranslation,arr,data,startidxs[i],endidxs[i])
            futures.append(future)

        my_utils.calculate_progress(futures)

    def zTransformArr(self, floatpos, floatcol, arr):
      for eleidx in range(len(floatpos)):
        t0=time.time()
        ele = floatpos[eleidx]
      
      # Data Standardization by Z-transformation #
        if self.cfHandler.genotype_rank_target or self.cfHandler.classifier: # was hat das mit classifier zu tun?
          if self.dtype_list2[floatcol[eleidx]].header not in self.cfHandler.target_arr: # ranks used as targets or classes will not be Z-transformed
            arr[:,ele] = helper_preproc.Ztransformation(arr[:,ele], self.dtype_list2[floatcol[eleidx]].mean, self.dtype_list2[floatcol[eleidx]].sd)
          else:
            arr[:,ele]=arr[:,ele] # nicht sicher, ob das richtig ist 
        else: # the absolute and relative target is Z-transformed
          arr[:,ele] = helper_preproc.Ztransformation(arr[:,ele], self.dtype_list2[floatcol[eleidx]].mean, self.dtype_list2[floatcol[eleidx]].sd)
      
      # Replace nan's with zero since this is mean of Z-transformation #
      arr[:,floatpos] = np.where(np.isnan(arr[:,floatpos]), 0, arr[:,floatpos])
    
    def save_transArr(self, arr, key):
      # save to npy files   
      if self.cfHandler.FilterCompleteData:
        path=str('preprocessing_bin/array/'+key+'_'+self.cfHandler.filenameDir+'_'+self.cfHandler.filterLevel[0]+'.npy')
        self.dom.arr_pathsDict[key] = path
      else:
        path=str('preprocessing_bin/array/'+key+'_'+self.cfHandler.filenameDir+'.npy')
        self.dom.arr_pathsDict[key] = path

      # Create the directories if they do not exist #
      os.makedirs(os.path.dirname(path), exist_ok=True)
      np.save(path, arr)

    def preproc_histEnvData(self):
      # Column names in histEnvData #
      lat = "lat"
      long = "long"
      year = 'year'
      # Required years config #
      required_years = np.arange(self.cfHandler.startyear, self.cfHandler.endyear + 1)

      # Translate historic weather data centrally and reaload in test script #
      # Reading the file into a NumPy array (all columns turned to float, categorical features and empty cells are read as nan) #
      histEnvdata = np.genfromtxt(self.cfHandler.filepath_histEnvData, delimiter='\t', encoding='utf-8', skip_header=1, dtype=np.float64)
      # Keep the header separately as list #
      with open(self.cfHandler.filepath_histEnvData, 'r', encoding='latin-1') as f:
          histEnvdata_header = f.readline().strip().split('\t')
      
      histEnvdata_header = [item if item != year else 'year_histEnvdata' for item in histEnvdata_header]

      # Delete col that contain only nan values from array and from header #
      nanCols = np.all(np.isnan(histEnvdata), axis=0)

      # Filter out columns with NaN #
      nanColNames = [header for header, has_nan in zip(histEnvdata_header, nanCols) if has_nan]
      histEnvdata_header = [header for header, has_nan in zip(histEnvdata_header, nanCols) if not has_nan]
      histEnvdata = histEnvdata[:,~nanCols]

      # Make sure those cols are also deleted from the training data #
      # Names of cols to be deleted #
      # Keep only those col names that are also present in training data #
      nanColNames = [header for header in nanColNames if header in self.dOrg_header] # Where is dOrg header supposed to come from?
      # Add to dropColumns list and make sure to maintain uniqueness #
      self.cfHandler.dropColumns = list(set(self.cfHandler.dropColumns).union(nanColNames))
      
      # Create latlong col in lat,long format form hist env data #
      found_strings = set()  # Initialize an empty set to keep track of found strings
      for clnidx, cln in enumerate(histEnvdata_header):
          if cln == 'lat':
              latidx = clnidx
              found_strings.add('lat')
          if cln == 'long':
              longidx = clnidx
              found_strings.add('long')
          if cln == "year_histEnvdata":
              yearidx = clnidx
              found_strings.add('year_histEnvdata')
      
          # Check if all strings have been found
          if {'lat', 'long', 'year_histEnvdata'}.issubset(found_strings):
              break  # Break the loop if all strings have been found
            
      lat_str = histEnvdata[:, latidx].astype(str) #TODO rename latitude to lat!!!
      long_str = histEnvdata[:, longidx].astype(str)
      latlong = np.core.defchararray.add(lat_str, np.core.defchararray.add(',', long_str)) # from histenvdata

      # Filter locations (lat,long) from hist env data that are present in phenotypic data #
      filtered_indices = np.isin(latlong, self.uni_latlong)
      missingLoc = self.uni_latlong[~np.isin(self.uni_latlong, latlong)]
      print("Loc in pheno data without historical env data: "+str(missingLoc))

      # Filter historical env data #
      latlong = latlong[filtered_indices] # external filtered latlong column that matches histEnvdata
      histEnvdata = histEnvdata[filtered_indices]
      
      # Check if weather data for defined time frame is available for all locs #
      # Exclude all years from histEnvdata that are not in list "required_years" #
      filtered_indices = np.isin(histEnvdata[:,yearidx].astype(int), required_years) 
      histEnvdata = histEnvdata[filtered_indices]
      latlong = latlong[filtered_indices]
      filteredLoc = np.unique(latlong)

      # Dictionary to hold years present for each loc #
      yearsPerloc = {loc: set() for loc in filteredLoc}

      # Populate the dictionary with years present for each loc
      for loc in filteredLoc:
          indices = np.where(latlong == loc)
          years_at_loc = set(histEnvdata[indices, yearidx].astype(int).flatten())
          yearsPerloc[loc] = years_at_loc

      # Check if all required years are present for each loc
      # loc_year_coverage is a dictionary where the key is the loc (lat,long)
      # and the value is True if all years from 1990 to 2022 are present, False otherwise.
      loc_year_coverage = {loc: np.all(np.isin(required_years, list(years))) for loc, years in yearsPerloc.items()}

      # Remove complete location in histEnvdata if False in loc_year_coverage #
      # Create a mask for rows to keep and filter histEnvdata #
      row_indices = np.array([loc_year_coverage[location] for location in latlong]) # bool array
      histEnvdata = histEnvdata[row_indices]
      latlong = latlong[row_indices]

      # Map location index from phenotypic data to hist env data #
      histEnvdata_locIdx = np.array([self.dom.mapLocidxDict[coordinate][0] for coordinate in latlong],dtype=int)

      # Creat bolean array for filtering of pheno data and exlude all lines which have an index in data_locIdx 
      # which does not exist in histEnvdata for excluding env in test set in model_train when no historical env data available #
      uniHistEnv_locIdx = np.unique(histEnvdata_locIdx)
      data_rowsWithHistenv = np.isin(self.dom.data_locIdx, uniHistEnv_locIdx)
      self.dom.data_rowsWithHistenv = data_rowsWithHistenv

      # Keep only phenotypic and static features in untranslated data #
      removeCols = [item for item in histEnvdata_header if item not in ('lat', 'long')] # to make sure that lat and long are not deleted from dOrg
      delCols = ['latlong_year', 'lat_long_year', 'lat_long'] # not needed in dOrg

      for col in delCols:
       if col in self.dOrg_header.tolist():  # Convert numpy array to list for 'in' check
        removeCols.append(col)

      fixFeatCol = ~np.isin(self.dOrg_header, removeCols) #boolean array # hier ist year drin! muss raus oder anders geschrieben werden!
      self.dOrg_header = self.dOrg_header[fixFeatCol]
      self.dOrg = self.dOrg[:,fixFeatCol]

      # Merge loc index to histenvdata and to header #
      histEnvdata_locIdx = histEnvdata_locIdx.reshape(-1, 1)
      histEnvdata = np.hstack((histEnvdata_locIdx, histEnvdata))
      histEnvdata_header = ['locIdx']+histEnvdata_header
      
      # Order by column 0 (locIdx) and then by column 3 (year)
      # np.lexsort sorts by the last key in the tuple first, so the order of columns is reversed
      sorted_indices = np.lexsort((histEnvdata[:, 3], histEnvdata[:, 0]))
      histEnvdata = histEnvdata[sorted_indices]

      # Save the untranslated array and header #
      os.makedirs(os.path.dirname(self.dom.histEnvdata_csvPath), exist_ok=True)
      np.savez(self.dom.histEnvdata_csvPath, data=histEnvdata, header=histEnvdata_header)

      # Z-transformation of historic env data #  
      excludeCols=['locIdx',lat,long,'year_histEnvdata'] # those columns will not be Z-transformed
      histEnvdata = helper_preproc.Ztransform_HistEnvdata(histEnvdata,histEnvdata_header,self.dom.dtype_listPreproc,excludeCols)
      #output.histEnvdata = histEnvdata
      #output.histEnvdata_header = histEnvdata_header
            
      # Save the translated array and header
      os.makedirs(os.path.dirname(self.dom.histEnvdata_npyPath), exist_ok=True)
      np.savez(self.dom.histEnvdata_npyPath, data=histEnvdata, header=histEnvdata_header)
      
      os.makedirs(os.path.dirname(self.cfHandler.dOrg_csvPath), exist_ok=True)
      with open(self.cfHandler.dOrg_csvPath, "w", newline='',encoding='latin-1') as f:
        writer = csv.writer(f)
        writer.writerows(np.vstack((self.dOrg_header,self.dOrg)))

      os.makedirs(os.path.dirname(self.cfHandler.dOrg_npzPath), exist_ok=True)
      np.savez(self.cfHandler.dOrg_npzPath,data=self.dOrg,header=self.dOrg_header)
      
    def parallel_arrTranslation(self,arr,data,startidx,endidx):
      unseen_levels = {}
      for i in range(endidx-startidx+1):
        actColIdx = startidx+i
        if self.dtype_list2[actColIdx].type =='categorical': 
          for lineidx in range(len(data)):  
            cell = data[lineidx,actColIdx]
            # Wenn diese Funktion zu langsam ist, kann auch beim erstellen der Dtype-list der categorical string in einen Integer übersetzt werden.
            # Dann muss kein string comparison gemacht werden und der Vergleich von cat-level == cell in dieser Funktion sollte deutlich schneller gehen.
            if cell == "" or cell == "nan":
              if self.cfHandler.PreProcFilter:
                for levelidx in range(len(self.dtype_list2[actColIdx].cat)):
                  arr[lineidx,self.dtype_list2[actColIdx].arrpos+levelidx]=(1.0/len(self.dtype_list2[actColIdx].cat))
              else:
                for levelidx in range(len(self.dtype_list2[actColIdx].cat)):
                  arr[lineidx,self.dtype_list2[actColIdx].arrpos+levelidx]=float('nan')

              values_list = self.dtype_list2[actColIdx].cat
              variable_name = self.dtype_list2[actColIdx].header
              try:
                  # Find the index of cell in values_list
                  cell_index = values_list.index(cell)
                  print(f"Position of cell in list: {cell_index}")
              except ValueError:
                  # If cell is not found, add the variable name and cell as a new entry in the unseen_levels dictionary
                  if variable_name not in unseen_levels:
                      unseen_levels[variable_name] = [cell]
                  else:
                      self.mtx.acquire()
                      unseen_levels[variable_name].append(cell)
                      self.mtx.release()
            
            for levelidx in range(len(self.dtype_list2[actColIdx].cat)):
              if self.dtype_list2[actColIdx].cat[levelidx] == cell:
                arr[lineidx,self.dtype_list2[actColIdx].arrpos+levelidx]=1.0 # how to make sure that cell values that do not exist in dtype get fraction value?
                break
        else:
          col_data = data[:, actColIdx]
          col_data = np.where(col_data == "", np.nan, col_data).astype(float)
          arr[:, self.dtype_list2[actColIdx].arrpos] = col_data


      # Ensure only unique entries for each variable_name
      for variable_name in unseen_levels.keys():
          unseen_levels[variable_name] = list(set(unseen_levels[variable_name]))

      # Code here will continue to execute regardless of whether the cell was found or not
      if unseen_levels: print("Unseen levels found:", unseen_levels)
      else: print("No unseen levels found.")


    @staticmethod
    def findDatatypesInArrayParalized(data,dtype_list2,startidx,endidx):
      for i in range(endidx-startidx+1):
        actColIdx=startidx+i
        for actLineIdx in range(len(data)):
          cell=data[actLineIdx,actColIdx]
          ## Skip processing if column type is already determined to be categorical
          #if dtype_list2[actColIdx].type == 'categorical':
          #    break
          if cell == "":
              continue
          # Check if cell is a float (either actual float type or a string that converts to float)
          elif isinstance(cell, float):
            dtype_list2[actColIdx].type = 'float'
            break
          elif isinstance(cell, int):
            dtype_list2[actColIdx].type = 'int64'
            break
          elif cell.isdigit():
              if dtype_list2[actColIdx].type == '':
                  dtype_list2[actColIdx].type = 'int64'
          else:
              try:
                  float(cell)
                  if dtype_list2[actColIdx].type != 'categorical':
                      dtype_list2[actColIdx].type = 'float'
              except ValueError:
                  dtype_list2[actColIdx].type = 'categorical'
                  break

    def create_save_dOrg(self,data):
      # Save dOrg np and txt #
      dOrg = data[:,self.cfHandler.dOrgColumnsIdx] # prüfen, ob das so stimmt
      dOrg_header = np.array(self.dom.header)[self.cfHandler.dOrgColumnsIdx]

      # Create the directories if they do not exist #
      os.makedirs(os.path.dirname(self.cfHandler.dOrg_npzPath), exist_ok=True)
      np.savez(self.cfHandler.dOrg_npzPath, data=dOrg, header=dOrg_header)
      
      os.makedirs(os.path.dirname(self.dom.dOrg_csvPath), exist_ok=True)
      with open(self.dom.dOrg_csvPath, "w", newline='',encoding='latin-1') as f:
        writer = csv.writer(f)
        writer.writerows(np.vstack((dOrg_header,dOrg)))

      return dOrg, dOrg_header
    
    def modify_targetvar(self, dataset_dict):
      decimal_roundedTarget = 0
      targetClnIdx = np.where(np.isin(self.dom.header, self.cfHandler.target_arr))[0]
      genoClnIdx = np.where(self.dom.header == self.cfHandler.genotypevar)[0][0] if self.cfHandler.genotypevar in self.dom.header else None

      for key, dt in dataset_dict.items():
        # Target manipulation of training and prediction set #
        group_indices = self.find_targetGroupIndices(dt, self.dom.header)
        self.dom.group_indices_dict['group_indices_'+key] = group_indices

        if self.cfHandler.getRanks or self.cfHandler.genotype_rank_target:  
          # Get col indices of col from target_arr #
          targetArr = dt[:,targetClnIdx]
          ranks = my_utils.calculate_ranks(targetArr,group_indices,decimal_roundedTarget)
          dt = np.hstack((dt,ranks))
          dataset_dict[key] = dt

          if (len(dataset_dict)>=2 and key == "Training") or len(dataset_dict)<2:
              rankTarget_arr, self.dom.header = my_utils.extendHeader_byModTarget(self.cfHandler.target_arr,'rank_',self.dom.header)
              self.cfHandler.dropColumns.extend(rankTarget_arr)

          if self.cfHandler.genotype_rank_target:
            self.cfHandler.make_target_relativ = False
            normRanks, min_max_dict = my_utils.normalize_ranks(ranks)
            dt = np.hstack((dt,normRanks))
            dataset_dict[key] = dt

            if (len(dataset_dict)>=2 and key == "Training") or len(dataset_dict)<2:
                self.cfHandler.dropColumns.extend(self.cfHandler.target_arr)
                rankNormTarget_arr, self.dom.header = my_utils.extendHeader_byModTarget(self.cfHandler.target_arr,'normRank_', self.dom.header)
                self.cfHandler.target_arr=rankNormTarget_arr
          else:
            min_max_dict={}
          
        else:
          min_max_dict={}
        self.dom.group_indices_dict['min_max_'+key] = min_max_dict # which key is needed in model_test?

        if self.cfHandler.make_target_relativ:
          # Get col indices of col from target_arr #
          targetArr = dt[:,targetClnIdx]
          relValues = my_utils.calculate_relative_values(targetArr, group_indices)
          dt = np.hstack((dt,relValues))
          dataset_dict[key] = dt
          
          ## Add genotype boolean to inform model about "neihgbors" (genotypes of reference for relative yield) #
                    
          if (len(dataset_dict)>=2 and key == "arr") or len(dataset_dict)<2: # maybe here "Training" instead of "arr"
            self.cfHandler.dropColumns.extend(self.cfHandler.target_arr)
            reltarget_arr,self.dom.header = my_utils.extendHeader_byModTarget(self.cfHandler.target_arr,'rel_', self.dom.header)
            self.cfHandler.target_arr=reltarget_arr
        
      return dataset_dict
    
    def get_dOrgColIdxs(self):
      if self.cfHandler.allColumnsInResults:
          self.cfHandler.dOrgColumnsIdx=np.arange(len(self.dom.header))
      else:
          self.cfHandler.dOrgColumnsIdx=np.arange(self.cfHandler.dOrgColumnIdxStart, self.cfHandler.dOrgColumnIdxEnd)

      # Check if number columns to be kept in dOrg do not exceed the number of cln in the dataframe:
      if len(self.cfHandler.dOrgColumnsIdx) > len(self.dom.header):
        raise Exception("Number of cln that should be kept in dOrg exceed the no of available columns")
     
    def init_main(self):
      """Common setup tasks for main def."""
      self.performanceMeta = helper_preproc.performanceMeter()
      self.tInit = time.time()
      # Object check
      self.dom.object_check()
      # Initialize an empty dictionary for datasets
      dataset_dict = {}
      return dataset_dict
       
    def process_data_array(self, data, key, arraysize):
        """Translate and transform data array, including timing measurements."""
        arr = np.zeros((len(data), arraysize))
        self.paraTranslate_toOneHot(data, arr)
        self.zTransformArr(self.floatpos, self.floatcol, arr)
        arr = np.float32(arr)
        return arr
    
    # Here starts the main function #
    def main_preproc(self):
        
        dataset_dict = self.init_main()

        self.dom.object_check()
        self.dom.get_uniqueClasses()
        self.cfHandler.create_sum_statsHeader()

        # check if arrPred has the same columns as arrTrain 
        if len(self.dom.arrPred_header)>0:
          my_utils.check_OneDimArrIdentity(self.dom.header, self.dom.arrPred_header)
    
        #Filter arrTrain if needed#
        if self.cfHandler.FilterCompleteData:
          trainFilter = helper_preproc.FilterlistFront(header=self.dom.header)
          trainFilter.appendfilter(helper_preproc.filterFront(cln=self.cfHandler.filterVar,dtype="categorical",header=self.dom.header,uniqueVals=self.cfHandler.filterLevel)) # check diff exclude=False / True
          _,self.data,_,_ = trainFilter.np_filter(self.data)
        
        dataset_dict['arr'] = self.data
        if not self.cfHandler.runCrossValidation and (self.dom.arrPred.shape != (0,) or self.dom.arrPred.size != 0): # checks if arrPred is empty, only needed if runCrossValidation is false?
          dataset_dict['arrPred'] = self.dom.arrPred
    
        # Modify target variable #
        dataset_dict = self.modify_targetvar(dataset_dict) # check self.data        

        #Assign dataset_dict arr back #
        if len(dataset_dict)>1:
          self.data = dataset_dict['arr'] 
          self.dom.arrPred = dataset_dict['arrPred']
          self.rowIdx_arrPred = np.arange(self.dom.arrPred.shape[0])
        else:
          self.data = dataset_dict['arr']
        self.rowIdx_arr = np.arange(self.data.shape[0])

        self.get_dOrgColIdxs()  # check self.cfHandler
        dataset_dict = {}
        # Create valData if needed # 
        if self.cfHandler.fixedValData:
          valFilter=helper_preproc.FilterlistFront(header=self.dom.header)
          valFilter.appendfilter(helper_preproc.filterFront(cln=self.cfHandler.filterVarValData,dtype="categorical",header=self.dom.header,uniqueVals=self.cfHandler.filterLevelsValData))
          self.data, dataset_dict["arrVal"],self.rowIdx_arr,self.rowIdx_arrVal = valFilter.np_filter(self.data)
             
        dataset_dict["arr"] = self.data

        if self.cfHandler.runCrossValidation:
          # Save dOrg np and txt #
          self.dOrg, self.dOrg_header = self.create_save_dOrg(self.data)
          if self.cfHandler.historicalEnvdata:
            self.creat_locNameYearDict(self.data)
        else:
          # Save dOrg np and txt #
          self.dOrg, self.dOrg_header = self.create_save_dOrg(self.dom.arrPred)
          if self.cfHandler.historicalEnvdata:
            self.creat_locNameYearDict(self.dom.arrPred)

          dataset_dict["arrPred"] = self.dom.arrPred
        t0 = time.time()
        self.dtype_list2 = self.initialize_dtypeList(self.data)
        t1 = time.time()

        
        print(str(t1-t0))
        self.floatcol, self.data = self.fill_dtypeList_cat(self.data)
        self.floatpos = self.fill_dtypeList_arrpos()
        self.fill_dtypeList_stats(self.floatcol,self.data)

        # Needs to get saved on disk to be reloaded in runInferenceOnly #
        self.dom.dtype_listPreproc = self.dtype_list2
        helper_preproc.export_dtypelist("dtype_list",self.dtype_list2, self.dom.dtype_listPreproc_path)

        # Correlation of other numeric columns with target variable #
        self.calculate_corrMatrix()        
        # Determine translated array size (no of cln) #
        t000=time.time()
        _, arraysize = helper_preproc.determ_arrWidth(self.dtype_list2,self.dom.header)  #arr size to small when getRanks = TRUE
        t0=self.performanceMeta.timeMeter(str('Create header arr'),self.tInit,self.t0)

        dataset_dict = helper_preproc.dataset_dict_loop(dataset_dict, self.process_data_array, arraysize) # check self.dom.group_indices_dict
        dataset_dict = helper_preproc.dataset_dict_loop(dataset_dict, self.save_transArr)

        if self.cfHandler.historicalEnvdata:
           self.preproc_histEnvData() # not sure if no return object is needed
          
        my_utils.set_attrFromDict(self.dom, dataset_dict) # boolArr not in dataset?
        np.savez_compressed(self.dom.dataset_dict_path, **dataset_dict, header=self.dom.header)

        return self.cfHandler, self.dom
    

    def calculate_corrMatrix(self):
      # Find cln indices of target and of num features in array #
      targetClnIdx = [np.where(self.dom.header == item)[0][0] if item in self.dom.header else None for item in self.cfHandler.target_arr]
      
      floatcol = copy.deepcopy(self.floatcol)
      if targetClnIdx[0] in floatcol:
        # Remove targetClnIdx from self.floatcolIdx
        floatcol.remove(targetClnIdx[0])

      # get floatcol header #
      floatcol_headers = [self.dom.header[idx] for idx in floatcol]
      # Combine the target column with the columns of interest for correlation computation
      combined_data = np.column_stack((self.data[:,targetClnIdx], self.data[:, floatcol])).astype(float)
      # Calculate the correlation matrix
      correlation_matrix = np.corrcoef(combined_data, rowvar=False)
      # Save complete correlation matrix #
      corrMat_header = self.cfHandler.target_arr+floatcol_headers
      corrMat = np.vstack((corrMat_header,correlation_matrix),dtype=object)
      corrMat = np.hstack((np.array(['feature']+corrMat_header).reshape(-1, 1),corrMat),dtype=object)

      with open(self.dom.arrFeatureCorrMat, "w", newline='',encoding='utf-8') as f:
        writer = csv.writer(f,delimiter=',')
        writer.writerows(corrMat)
      
      # Extract the correlations between the target column and the other columns
      target_correlations = correlation_matrix[0, 1:]

      corr_output = np.empty((len(correlation_matrix)-1,2),dtype='object')
      corr_output[:,0] = floatcol_headers
      corr_output[:,1] = target_correlations

      # Save array #
      header = np.array(['feature','correlation'], dtype=object)
      corr_output = np.vstack((header,corr_output),dtype='object')
      with open(self.dom.arrFeatureCorr, "w", newline='',encoding='utf-8') as f:
        writer = csv.writer(f,delimiter=',')
        writer.writerows(corr_output)
    

    def set_attrFromDict(self, classInstance, dictionary, parent_keys=''):
      for key, value in dictionary.items():
          # Form the new attribute name by concatenating keys (if parent_keys is not empty)
          attr_name = f"{parent_keys}_{key}" if parent_keys else key
          if isinstance(value, dict):
              # If the value is a dictionary, recurse with updated parent_keys
              self.set_attrFromDict(classInstance, value, attr_name)
          else:
              # Set the attribute on the class instance
              setattr(classInstance, attr_name, value)
      return classInstance    
