import numpy as np
import pandas as pd
import re

import my_utils
from inputdataset_assembly.configs_inputdata_assembly.cfg import fixedValData

class create_fixedValData():
    def __init__(self, cfg:fixedValData):
        self.cfg = cfg
    
    
    def load_data(self):
        """ Load dataset and apply preprocessing steps """
        path = self.cfg.valData_paths.subdir + self.cfg.valData_paths.filename
        sepchar = my_utils.get_file_seperator(path)
        dataAll = pd.read_csv(path, delimiter=sepchar, encoding='utf-8-sig')

        return dataAll
    
    def clean_data(self, dataAll):
        # Drop unnecessary columns
        columns_to_drop = [col for col in self.cfg.dropCols if col in dataAll.columns]
        dataAll.drop(columns=columns_to_drop, inplace=True)
        missing_columns = set(self.cfg.dropCols) - set(columns_to_drop)

        print("Missing Columns:", list(missing_columns))

        # Filter data by years to remove
        dataAll = dataAll[~dataAll['year'].isin(self.cfg.removeYears)]

        if self.cfg.rm_predictionset:
            dataPS = dataAll[dataAll['psCln']==1]
            dataAll = dataAll[dataAll['psCln']==0]
        else:
            dataPS = None

        # Select env parameters based on patterns from config
        envParameterPatterns = self.cfg.envParameterPatterns
        self.cfg.envDataClnList = []
        for col in dataAll.columns:
            for pattern in envParameterPatterns:
                if pattern in col:
                    self.cfg.envDataClnList.append(col)
                    break

        clnNamesOI = self.cfg.metaClnList + self.cfg.envDataClnList
        data = dataAll[clnNamesOI].drop_duplicates().dropna()

        data, dataAll, dataPS = self.rm_nan(data, dataAll, dataPS)

        return data, dataAll, dataPS
    
    def rm_nan(self, data, dataAll, dataPS):
        # Check which cols contain NaNs
        cols_with_nans = data.columns[data.isna().any()].tolist()
        print("Columns with NaNs:", cols_with_nans)

        # Check whichs rows contain NaNs #
        # Count of rows containing at least one NaN
        rows_with_nan = data.isna().any(axis=1).sum()
        # Total count of NaNs across the entire DataFrame
        total_nans = data.isna().sum().sum()

        print(f"Number of rows with at least one NaN: {rows_with_nan}")
        print(f"Total number of NaNs across the DataFrame: {total_nans}")
        
        # Removes rows with any NaN values #
        common_columns = dataAll.columns.intersection(data.columns)
        dataAll.dropna(subset=common_columns, inplace=True)
        if dataPS is not None:
            dataPS.dropna(subset=common_columns, inplace=True)
        data.dropna(inplace=True)

        return data, dataAll, dataPS


    def filter_environmental_data(self, data):
        """ Extract relevant environmental variables """
        # Exclude identifier columns to focus on environmental data #
        dataMetaCln = data[self.cfg.metaClnList]
        dataEnv = data.drop(self.cfg.metaClnList, axis=1)

        # Keep only those variables that match a pattern in patternEnvVar # --> manually selectes variables
        patterns = [re.escape(pattern) for pattern in self.cfg.patternsEnvVar]
        pattern_regex = re.compile('|'.join(patterns))
        soilVar_columns = self.cfg.soilVar

        # Filter columns based on whether they match the regex pattern
        filtered_columns = [col for col in dataEnv.columns if pattern_regex.search(col) or col in soilVar_columns]
        dataEnv = dataEnv[filtered_columns]

        return dataEnv, dataMetaCln
    
      
    def create_val_dataset(self, dataAll, dataPS, cv_cln = 'Loc'):
        """ Create validation dataset from fixed validation locations """
        if not getattr(self.cfg, "ValLocs", None):
            raise ValueError("ValLocs must be provided in fixedValData config.")

        dataVal = dataAll[dataAll[cv_cln].isin(self.cfg.ValLocs)]
        dataTrain = dataAll[~dataAll[cv_cln].isin(self.cfg.ValLocs)].copy()

        dataValRand = pd.DataFrame()
        valenvs = self.cfg.random_valenvs if self.cfg.add_random_valenv else []
        if valenvs is None:
            valenvs = []
        # Add addintional env to val data and rm from training #
        dataValenvs = dataTrain[dataTrain['env'].isin(valenvs)]
        dataTrain   = dataTrain[~dataTrain['env'].isin(valenvs)]
        
        # Add val data id col at first position #
        dataTrain.insert(0, 'valData', "0")

        # Combine dataVal and dataValRand #
        # Add val data id col at first position #
        dataValCombined= pd.concat([dataVal, dataValRand, dataValenvs], ignore_index=True)
        dataValCombined.insert(0, 'valData', "1") # 1 means validation set

        if dataPS is not None:
            dataPS.insert(0, 'valData', "0") # 1 means validation set
        
        # Combine train and val data #
        dataTrainVal = pd.concat([dataTrain, dataValCombined, dataPS], ignore_index=True)
        if 'TrialType_country' not in dataTrainVal.columns:
            dataTrainVal.insert(1, 'TrialType_country', dataTrainVal['TrialType'] + '_' + dataTrainVal['Country'])

        return dataTrainVal


    def main(self, dataAll):
        """ Main execution function """
        data, dataAll, dataPS = self.clean_data(dataAll)
        # Load and preprocess data
        self.filter_environmental_data(data)

        # Create validation dataset
        dataTrainVal = self.create_val_dataset(dataAll, dataPS)

        return dataTrainVal

    
    
if __name__ == "__main__":
    cfg = fixedValData() # nicht fertig, cfg muss auch geladen werden
    ValdataCreator = create_fixedValData(cfg)
    ValdataCreator.main_standalone()
