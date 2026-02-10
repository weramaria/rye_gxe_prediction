import os
import csv
import time
import pandas as pd

import my_utils

from attach_dOrg import dOrg_attacher
from get_grouped_CV_metrics import CV_METRICS

# 1. Load prediction result from multiple output folders #
# 2. Attach dOrg columns to predictions #
# 3. Write result in append mode to single csv file #
# 4. Call get_grouped_CV_metrics #
# Whenever # cfg is added pls configure the input

class multioutput_compiler:

    def __init__(self, main_dir, outputDir_list:list):
        self.main_dir = main_dir
        self.outputDir_list = outputDir_list
        self.filename = "prediction.csv"
        self.filename_dOrg = "dOrg.csv"
        self.outputDir = os.path.join(self.main_dir, "prediction_dOrg.csv")
        self.cv_yHat = True
        self.splitCln = "varCV"
        self.splitVar = "env" #"year" #"Loc" # cfg 
        self.calc_cv_metrics = True
        self.ts_main_path = "data/pheno/masterfile/yHat/pheno_rye_2012_2024_LOLOYO_CV_fixedRes_paper.csv" # cfg

    def dir_loop(self):
        attacher = dOrg_attacher()
        emptydir_list = self.check_missing_prediction(self.outputDir_list)
        print("The following dir containing no prediction.csv file")
        print(str(emptydir_list))

        # Load yHatCV_phenofile #
        self.ts_main_df = self.load_pd_df(self.ts_main_path,'latin1')

        df_all = []
        for idx, dir in enumerate(self.outputDir_list):
            t0 = time.time()
            print(dir+", "+str(idx))
            df = attacher.main(os.path.join(self.main_dir,dir))
            df = self.data_wrangling(df)
            df = self.filter_splitenv(df)
            df = self.add_missing_gmainCln(df)
            df.to_csv(self.outputDir, mode='a', index=False, header=not os.path.exists(self.outputDir))
            df_all.append(df)
            t1 = time.time()
            print('Iteration time: ',str(t1-t0))
        
        # Calculate env-splecific cross-validation metrics #
        if self.calc_cv_metrics:
            df_all = pd.concat(df_all, ignore_index=True)
            meterator = CV_METRICS(df_all, main_dir, 'yHatGE_true','yHatGE_predicted','GDY') # cfg
            meterator.main()

    def add_missing_gmainCln(self, ps_df):
        nan_mask = pd.isna(ps_df['Gmain'])
        if nan_mask.all():
            splitCln_level = ps_df['splitvar'].unique()
            if len(splitCln_level) > 1:
                raise Exception("There should be a single split level only in each file.")

            cvvar = splitCln_level[0]
            ts_df = self.filter_ts(cvvar)
            ps_df = self.add_gmain_split(ts_df,ps_df)
            return ps_df
        else: return ps_df

        
    def filter_ts(self, cvvar:str):
        # Create training set for current split #
        ts_df = self.ts_main_df[self.ts_main_df[self.splitCln] == cvvar]
        return ts_df
    
    def add_gmain_split(self, ts_df, ps_df):
        # Fill Gmain cln #
        gmain_df = ts_df[['EntryName', 'Gmain']].drop_duplicates()
        ps_df.drop('Gmain', inplace=True, axis=1)
        ps_df = ps_df.merge(gmain_df, on='EntryName', how='left')

        return ps_df

    @staticmethod
    def load_pd_df(path, encoding = 'utf-8-sig'):
        """ Load dataset and apply preprocessing steps """
        sepchar = my_utils.get_file_seperator(path)
        dataAll = pd.read_csv(path, delimiter=sepchar, encoding=encoding)
        return dataAll

    def filter_splitenv(self, pred_df):
        if self.cv_yHat:
            pred_df = pred_df[pred_df['splitvar']==pred_df[self.splitVar]]
            print(str(pred_df.shape))
        return pred_df
    
    @staticmethod
    def get_parent_dir(dirs):
        return os.path.commonpath(dirs)

    def data_wrangling(self, df):
        df.drop('splitvar', inplace=True, axis=1)
        df = df.rename(columns={self.splitCln: 'splitvar'})
        return df
    
    def check_missing_prediction(self, directories):
        missing_prediction = []
        for dir in directories:
            # Check if 'prediction.csv' is in the list of files in the current directory
            dir_path = os.path.join(self.main_dir,dir)
            if "prediction.csv" not in os.listdir(dir_path):
                missing_prediction.append(dir)
        return missing_prediction

if __name__ == '__main__':
    # cgfs
    main_dir = "results_bin/modelLoop/LOEO_cv_yHatGE_blup"  # cfg
    # get outputDirList #
    outputDir_list = [f for f in os.listdir(main_dir) if os.path.isdir(os.path.join(main_dir, f))]

    compiler = multioutput_compiler(main_dir, outputDir_list)
    compiler.dir_loop()
    




