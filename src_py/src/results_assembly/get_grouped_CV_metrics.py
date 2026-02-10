import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import itertools
from itertools import combinations
from scipy.spatial.distance import pdist
from collections import OrderedDict
import polars as pl

import my_utils

# Is called in src_py\src\results_assembly\multioutput_compiler.py but can also be run standalone #
# Whenever # cfg is added pls configure the input

class CV_METRICS:
    def __init__(self, df:pd.DataFrame, target_dir:str, target_cln:str, prediction_cln:str, trait_cln:str):
        self.df = df
        # Configs #
        #self.base_dir = "results_bin/modelLoop/"
        self.target_dir = target_dir 
        self.output_file = "rankCompMetrics.txt"
        self.target_cln = target_cln
        self.prediction_cln = prediction_cln
        self.trait_cln = trait_cln
        self.grouping_vars = ['modelApproach', 'environment'] # cfg
        self.additional_columns = []
        self.overfitting_cv = False
        self.VP_only = True
        self.cv_env_only=True
        self.create_environment_cln = True
        self.histEnvData_predictions = False
        self.start_year=2013
        self.LOLOmin = False
        self.filter_models = False
        self.rm_singleYearGeno = True

    @classmethod
    def from_path(cls, df_path, filename, target_cln, prediction_cln, trait_cln):
        path = os.path.join(df_path, filename)
        sepchar = my_utils.get_file_seperator(path)
        df = pl.read_csv(path, separator=sepchar, encoding='latin1').to_pandas()
        return cls(df,df_path, target_cln, prediction_cln, trait_cln)
    
    def main(self):
        self.df = self.customn_wrangling(self.df)
        result_df = self.calculate_group_metrics()
        self.save_data(result_df)
        print('end')

    def compute_sq_diff_groupwise(self, y_true_col, y_pred_col, grouping_vars):
        # Calculate residuals
        self.df["residual"] = self.df[y_true_col] - self.df[y_pred_col]
        # Group-wise mean difference (mean of residuals)
        self.df["mean_residual"] = self.df.groupby(grouping_vars)["residual"].transform("mean")
        # Group-wise square difference from the mean residual
        self.df["sq_diff"] = np.sqrt((self.df["residual"] - self.df["mean_residual"]) ** 2)

        return self.df.drop(columns=["residual", "mean_residual"])

    
    def avg_msed(self, msed_df):
        grouped = self.df.groupby(self.grouping_vars)
        avg_msed = (2*msed_df['sq_diff'].sum())/(len(msed_df)-grouped.ngroups)
        return avg_msed

    def avg_acrossenv_pairdiff(self, combined_df):
        grouped = self.df.groupby(self.grouping_vars)
        avg_grp_size = grouped.size().mean()
        avg_msed = combined_df['sed'].sum()/(len(combined_df['sed'])-(grouped.ngroups*avg_grp_size))
        return avg_msed

    @staticmethod
    def calc_envwise_mean_diff(pairwise_df, target_cln:str):
        env_diff_stats = []

        for env, group in pairwise_df.groupby('environment'):
            Gj = len(pd.unique(group[['EntryName_1', 'EntryName_2']].values.ravel()))

            if Gj < 2:
                continue  # skip environments with <2 genotypes

            mean_diff = group[target_cln].sum() / (Gj * (Gj - 1))
            env_diff_stats.append({'environment': env, 'Gj': Gj, 'mean': mean_diff})

        return pd.DataFrame(env_diff_stats)


    def calc_withinenv_prediction_diff(self, prediction_cln:str):
        df = self.df[['EntryName', prediction_cln, 'environment', 'modelApproach']].drop_duplicates()
        return self._calc_pairwise_diff(df, value_col=prediction_cln, group_cols=['environment', 'modelApproach'], diff_col_name='prediction_diff')


    @staticmethod
    def _calc_pairwise_diff(df, value_col, group_cols, extra_cols=None, diff_col_name='diff'):
        """Generic pairwise absolute diff calculator."""
        extra_cols = extra_cols or []

        pairwise_diff_rows = []

        for group_keys, group in df.groupby(group_cols):
            entries = group[['EntryName', value_col] + extra_cols].drop_duplicates()

            for row1, row2 in combinations(entries.itertuples(index=False), 2):
                pair = {
                    **dict(zip(group_cols, group_keys if isinstance(group_keys, tuple) else (group_keys,))),
                    'EntryName_1': row1.EntryName,
                    'EntryName_2': row2.EntryName,
                    f'{value_col}_1': getattr(row1, value_col),
                    f'{value_col}_2': getattr(row2, value_col),
                    diff_col_name: np.sqrt((getattr(row1, value_col) - getattr(row2, value_col))**2)
                }
                pairwise_diff_rows.append(pair)

        return pd.DataFrame(pairwise_diff_rows)
    

    @staticmethod
    def compute_mean_pairdiff_slow(trait_cln):
        """
        Compute pairwise difference of yield performance between genotypes in the same group "
        Compute all pairwise differences between values in trait_cln.
        Returns only the upper triangle (off-diagonal), i.e., diff(i, j) for i < j.
        
        Parameters:
        - trait_cln: array-like, list or 1D numpy array of trait values

        Returns:
        - diffs: numpy array of pairwise differences (trait_cln[i] - trait_cln[j]) for i < j
        """
        trait_cln = np.asarray(trait_cln)
        n = len(trait_cln)
        
        # Generate all pairs i < j
        idx_pairs = itertools.combinations(range(n), 2)
        
        # Compute the differences
        diffs = np.array([trait_cln[i] - trait_cln[j] for i, j in idx_pairs])
        pairdiff_avg = np.nanmean(diffs**2)

        return pairdiff_avg
    
    @staticmethod
    def compute_mean_pairdiff(trait_cln):
        trait_cln = np.asarray(trait_cln, dtype=np.float64)

        # Compute pairwise differences directly
        diffs = pdist(trait_cln[:, None], metric='euclidean')

        # Equivalent to trait_cln[i] - trait_cln[j] for i < j
        pairdiff_avg = np.nanmean(diffs ** 2)

        return pairdiff_avg
        

    @staticmethod
    def compute_msed(y_true, y_pred):
        """ Compute mean squared error of deviation (MSED) for a group """
        if len(y_true) < 2:
            return np.nan  # Avoid division by zero

        mean_diff = (y_true - y_pred).mean()
        sq_diff = ((y_true - y_pred) - mean_diff) ** 2
        msed_value = (2 * (sq_diff.sum()) / (len(y_true) - 1))
        return msed_value
    
    @staticmethod
    def compute_precision(y_true, y_pred, k_percentage=0.2):
        """Compute precision@k and recall@k for top k_percentage% best samples"""
        k = max(1, int(len(y_true) * k_percentage))  # Ensure at least 1 sample if the group is small

        # Get top 20% actual best-performing samples
        top_actual = y_true.nlargest(k).index # down rounding
        
        # Get top 20% predicted best-performing samples 
        top_predicted = y_pred.nlargest(k).index
        
        # Compute intersection
        intersection = len(set(top_actual) & set(top_predicted))

        precision = intersection / len(top_predicted) if len(top_predicted) > 0 else np.nan
        
        return precision

    def calculate_group_metrics(self):
        no_models = len(np.unique(self.df['modelApproach']))
        no_rows = self.df.shape[0]
        rows_model = no_rows/no_models
        print("No of observations per model: ",str(rows_model))
        # Calculate the correlation within groups
        grouped = self.df.groupby(self.grouping_vars)
        #correlation_df = grouped.apply(lambda x: x[self.target_cln].corr(x[self.prediction_cln])).reset_index(name='correlation')

        correlation_df = grouped.apply(
        lambda x: pd.Series({
                'n': len(x),
                'corr': x[self.target_cln].corr(x[self.prediction_cln]),
                'corrTrait': x[self.prediction_cln].corr(x[self.trait_cln]),
                'corrGmain': x['Gmain'].corr(x[self.target_cln]),
                'corrGmainPred': x['Gmain'].corr(x[self.prediction_cln]),
                'corrGmain_trait': x['Gmain'].corr(x[self.trait_cln]),
                'corrRank': x[self.target_cln].corr(x[self.prediction_cln],method='spearman'),
                'corrRankGmain_trait': x['Gmain'].corr(x[self.trait_cln],method='spearman'),
                'corrRankTrait': x[self.prediction_cln].corr(x[self.trait_cln],method='spearman'),
                'msed': self.compute_msed(x[self.target_cln],x[self.prediction_cln]),
                'msedTrait': self.compute_msed(x[self.trait_cln],x[self.prediction_cln]),
                'msedGmain': self.compute_msed(x[self.trait_cln],x['Gmain']),
                'precisionTrait': self.compute_precision(x[self.trait_cln],x[self.prediction_cln]),
                'precisionGmain': self.compute_precision(x[self.trait_cln],x['Gmain']),
                "grp_mean_pairdiff": self.compute_mean_pairdiff(x[self.trait_cln]),
            })
        ).reset_index()

        # First, dropping duplicates from the original df for merging
        additional_data = self.df[self.grouping_vars + self.additional_columns].drop_duplicates()
        result_df = pd.merge(correlation_df, additional_data, on=self.grouping_vars, how='left')

        avg_corrs = result_df.groupby('modelApproach')[['corrTrait', 'corrGmain']].mean().reset_index()
        print(avg_corrs)

        return result_df
    
    @staticmethod
    def find_different_columns_in_group(df, group_columns:list):
        grouped = df.groupby(group_columns)
        different_columns_by_group = {}

        for group_name, group_df in grouped:
            different_columns = []
            if len(group_df) > 1:  # Only check groups with more than one row
                for col in group_df.columns:
                    if group_df[col].nunique() > 1:
                        different_columns.append(col)
            different_columns_by_group[group_name] = different_columns

        return different_columns_by_group

    @staticmethod
    def filter_df_with_different_columns(df, different_columns_by_group, group_columns:list):
        groups_with_differences = [
            group for group, diff_cols in different_columns_by_group.items() if diff_cols
        ]

        if not groups_with_differences:
            return pd.DataFrame()  # Return empty DataFrame if no groups have differences.

        def is_row_in_group(row, groups_with_differences, group_columns):
            row_group = tuple(row[col] for col in group_columns)
            return row_group in groups_with_differences

        filtered_df = df[df.apply(lambda row: is_row_in_group(row, groups_with_differences, group_columns), axis=1)]
        return filtered_df   

    
    def customn_wrangling(self, df):
        if self.filter_models:
            modelList = ['XGBoostModel','LightGBMModel','NNModel_ensemble']
            modelList = ['NNModel_ensemble']
            df = df[df['modelApproach'].isin(modelList)]

        if self.overfitting_cv:
            # create set column wich indicates if a row is training or calibration set #
            df['set'] = np.where(df['splitvar'] == df['cal_group'], 'calibration', 'training')

        if self.histEnvData_predictions and 'year_histenv' in df.columns:
            df = (
                df[df['year_histenv'] != df['year']]
                .loc[df['year_histenv'] >= df['year'].min()]  # or use another variable for `start_year` if needed
                .groupby(list(OrderedDict.fromkeys([
                            'seed','modelApproach','TrialType_country','TrialType','lat','long','env','Loc','year','Treatment','EntryName',
                            'usage','year_NLT1', self.target_cln, self.trait_cln,'Gmain'
                        ])), as_index=False)
                .agg({
                    self.prediction_cln: 'mean'
                })
            )
        else:
            df = df[df['year_histenv']==df['year']]

        # create yHatGGE if target is yHatGE #
        if self.prediction_cln == "yHatGE_predicted":
            df['yHatGGE_predicted'] = df[self.prediction_cln]+df['Gmain']
            self.prediction_cln = "yHatGGE_predicted"
        
        if self.VP_only:
            df = df[df['TrialType_country'].isin(['VorsprungPlus_de', 'VorsprungPlus_pl'])]
        if self.create_environment_cln:
            df['environment'] = df['env']+'_'+df['Treatment']
        
        if self.LOLOmin:
            df['Loc_cv'] = df['splitVar'].str.split('_', expand=True)[0]
            df = df[df['Loc']==df['Loc_cv']]


        if self.cv_env_only:
            cvenv_path = "data/pheno/env_VP_cvlist.csv"
            sepchar = my_utils.get_file_seperator(cvenv_path)
            cv_list = pd.read_csv(cvenv_path, delimiter=sepchar, encoding="latin1")['varCV_LOLOYO']
            df = df[df['env'].isin(cv_list)]
            # Check which environments are extra or missing #
            envList = list(df['env'].unique())
            extra_envs, missing_envs = self.find_extra_missing_envs(envList, cv_list)
            print("Extra environments: ")
            print(extra_envs)
            print("Missing environments: ")
            print(missing_envs)
        
        if self.rm_singleYearGeno:
            path = "data/pheno/singleYearGeno.csv" 
            sepchar = my_utils.get_file_seperator(path)
            geno_list = pd.read_csv(path, delimiter=sepchar, encoding="latin1")['EntryName']
            df = df[~df['EntryName'].isin(geno_list)]


        df = df.drop_duplicates()
        print('Dataset dimensions: ', df.shape)
        print(str(len(df['environment'].unique())))
        return df
    
    @staticmethod
    def find_extra_missing_envs(envList, cv_list):
        extra_envs = list(set(envList) - set(cv_list))
        missing_envs = list(set(cv_list) - set(envList))

        return extra_envs, missing_envs
    
    def save_data(self, df):
        path_out = os.path.join(self.target_dir,self.output_file)
        df.to_csv(path_out, index=False, sep="\t")
        print(f"Data saved to {path_out}")


    
if __name__ == '__main__':
    # cgfs
    base_dir = "results_bin/modelLoop/" 
    target_dir = "LOYO_cv_msed/" # cfg
    filename = "prediction_dOrg.csv" 
    dir = os.path.join(base_dir, target_dir)

    meterator = CV_METRICS.from_path(dir, filename,'GDY_true','GDY_predicted','GDY') # cfg
    meterator.main()

