
import pandas as pd
import numpy as np
import os
import time

import my_utils
from get_grouped_CV_metrics import CV_METRICS

# Is called in src_py\src\results_assembly\multioutput_compiler.py #

class dOrg_attacher:
    def __init__(self):
        self.filename = "prediction.csv"
        self.filename_dOrg = "dOrg.csv"
        self.target = None
        self.varCV_cln = "varCV" #"Loc_cv"

        # Cols to add from dOrg #
        self.cols_to_add = [self.varCV_cln,"valData","TrialType_country", "Country", "Breeder", "TrialType", "year", "Loc",
                            "env", "lat", "long",'Trial', "Treatment", "EntryName", "GDY", "usage", "year_NLT1",
                            "Intercept", "Gmain"]

        # Extract cln from dir name #
        self.val_patternDict = {
            'randVal': "random",
            'fixedVal': "designed"
        }
        self.add_patternDict = {
            'none': 'val_only',
            'archi': 'architecture',
            'call': 'callback',
            'ens': 'ensemble'
        }

    def main(self, dir_name):
        pred_df = self.load_pd_df(os.path.join(dir_name,self.filename))
        pred_df = self.clean_model_approach(pred_df)
        dOrg_df = self.load_pd_df(os.path.join(dir_name,self.filename_dOrg),encoding="latin1")
        sel_rows = self.attach_dorg_data(pred_df, dOrg_df)
        pred_df = self.add_columns_based_on_file_name(pred_df, sel_rows, self.filename)

        return pred_df
    

    def clean_model_approach(self, df):
        # Exclude entries with "ensemble" more than once and with NA in 'seed'
        df = df[~df['modelApproach'].str.contains("ensemble.*ensemble", regex=True) | df['seed'].notna()]
        # Remove the seed number from 'modelApproach'
        df['modelApproach'] = df['modelApproach'].str.replace(r"\d+_", "", regex=True)
        return df

    def attach_dorg_data(self, df, dorg):
        selected_rows = dorg.iloc[df['rowIdx_dOrg']]
        return selected_rows

    def add_columns_based_on_file_name(self, df, selected_rows, file_name):
        if "median" in file_name.lower():
            cols_to_add = ["Country", "TrialType", "env", "lat", "long", "GDY", "usage", "year_NLT1"]
        else:
            cols_to_add = self.cols_to_add

        for col in cols_to_add:
            if col in selected_rows.columns:
                df[col] = selected_rows[col].values
            else:
                df[col] = np.nan
        return df

    def check_environmental_yield_mean(self, df):
        return df.groupby(['env', 'Treatment', 'TrialType']).GDY.agg('mean').reset_index(name='mean')

    def check_target_match(self, df, check_mean):
        return pd.merge(df, check_mean, on=['env', 'Treatment', 'TrialType'], how='left')

    def save_data(self, df, dir_name, output_name):
        path_out = f"{dir_name}/{output_name}"
        df.to_csv(path_out, index=False, sep=",")
        print(f"Data saved to {path_out}")

    @staticmethod
    def load_pd_df(path, encoding = 'utf-8-sig'):
        """ Load dataset and apply preprocessing steps """
        sepchar = my_utils.get_file_seperator(path)
        dataAll = pd.read_csv(path, delimiter=sepchar, encoding=encoding)
        return dataAll
    
    @staticmethod
    def extract_values(dirname, val_dict, add_dict):
        """
        Extracts 'val' and 'add_measure' values from a directory name.

        Args:
            dirname (str): The directory name.
            val_dict (dict): Dictionary mapping patterns to 'val' values.
            add_dict (dict): Dictionary mapping patterns to 'add_measure' values.

        Returns:
            tuple: A tuple containing the extracted 'val' and 'add_measure' values, or (None, None) if not found.
        """
        val_value = None
        add_measure_value = None

        for pattern, value in val_dict.items():
            if pattern in dirname:
                val_value = value
                break

        for pattern, value in add_dict.items():
            if pattern in dirname:
                add_measure_value = value
                break

        return val_value, add_measure_value

    def add_dirname_cln(self,df: pd.DataFrame, dirname:str):
        val, add_measure = self.extract_values(dirname, self.val_patternDict, self.add_patternDict)
        df['valset'] = val
        df['add_measure'] = add_measure
        return df

    
if __name__ == '__main__':
    # cgfs
    base_dir = "results_bin/modelLoop/"
    target_dir = "rye_13_24_monthly_yHat_fixedRes_valLoc_blue_paper_LOLO_GDY_pcc/" # cfg

    dir = os.path.join(base_dir, target_dir)

    attacher = dOrg_attacher()
    pred_df = attacher.main(dir)

    meterator = CV_METRICS(pred_df, dir, 'GDY','GDY_predicted','GDY') # cfg
    meterator.main()