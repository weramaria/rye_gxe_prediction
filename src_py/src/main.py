import pandas as pd
import numpy as np
import os
import argparse
import multiprocessing

from utils import utils
from main_develop import development

# Code for running the cross-validation of ML and DNN models presented in the following manuscript:
# "Tailoring AI and ML Models for Genotype-by-Environment Prediction Leveraging Environmental Covariates: A European Rye Example"
# Code written by:
# Wera Eckhoff, University of Hohenheim, PhD student, wera.eckhoff@gmail.com

# THIS FILE IS NOT MEANT TO BE EXECUTED BECAUSE THE DATASET USED IN THE PUBLICATION IS NOT FREELY AVAILABLE RIGHT NOW.
# THE CODE IS HERE TO TRANSPARENTLY SHOW HOW THE RESULTS IN THE PUBLICATION HAVE BEEN OBTAINED. THE CODE IS CUSTOMIZED TO THE DATASET USED IN THE PUBLICATION.
# TO ADAPT THE CODE TO YOUR DATASET SUBSTANTIAL RE-CONFIGURATION THROUGHOUT THE CODE BASE MAY BE NECESSARY.

class ts_loop:
    def __init__(self, ts_main_path, template_yaml_path):
        self.ts_main_path = ts_main_path
        self.pheno_path = "data/pheno/masterfile/raw_pheno/pheno_rye_2013_2024.csv" # phenotypic data without environmental covariates
        self.template_yaml_path = template_yaml_path 

        self.LOLOYO = False #True
        self.LOLO = False
        self.LOYO = False
        self.LOEO = True

        if self.LOLOYO or self.LOEO:
            self.splitVar = "env"
        elif self.LOLO:
            self.splitVar = "Loc"
        elif self.LOYO:
            self.splitVar= "year"
        
    def main(self):
        self.load_data()
        self.ts_loop()
        pass
    
    def ts_loop(self):
        cv_list = self.ts_main_df[self.splitCln].unique()

        for idx, cvvar in enumerate(cv_list):
            print('CV run: '+str(cvvar)+", "+str(idx))
            # Adjust config yaml #
            self.output_filename = "pheno_rye_2013_2024_"+str(cvvar)+".csv" 
            self.config['file_trainingSet'] = str("data/merged_data/training/"+self.output_filename)
            
            ts_df = self.filter_ts(cvvar)
            ps_df = self.filter_ps(cvvar)
            
            ps_df, clnO_ts = self.edit_ps_cln(ts_df, ps_df, cvvar)
            ps_df = self.simulate_numerics(ts_df, ps_df, clnO_ts)
            print("Training set size: "+ str(ts_df.shape[0]))
            print("Pred set size: "+ str(ps_df.shape[0]))
            
            tsps_df = self.append_ps_to_ts(ts_df, ps_df)
            self.save_output(tsps_df, cvvar)

            developer = development()
            developer.main(self.config)


    def save_output(self, df, cvvar):
        path = os.path.join("data/pheno/masterfile/yHatCV/",self.output_filename)
        df.to_csv(path, sep=',', index=False)
        print("Test df has been writen to: ", path)
            

    def append_ps_to_ts(self, ts_df, ps_df):
        # Identify cln which are missing in ps #
        columns_not_in_ps_df = [col for col in ts_df.columns if col not in ps_df.columns]
        print("Columns in ts_df not in ps_df:",columns_not_in_ps_df)

        # Reorder ps_df using the common columns
        ps_df = ps_df[ts_df.columns]
        # Append #
        tsps_df = pd.concat([ts_df, ps_df], ignore_index=True)

        # Reorder cln #
        new_columns = ['psCln', 'TrialType_country']
        new_order = new_columns + [col for col in tsps_df.columns if col not in new_columns]
        tsps_df = tsps_df[new_order]

        return tsps_df
    

    def adjust_config(self):
        self.config

    def rm_year_11_12(self):
        rm_years = [2011,2012]
        self.ts_main_df = self.ts_main_df[~self.ts_main_df['year'].isin(rm_years)]
        self.pheno_df = self.pheno_df[~self.pheno_df['year'].isin(rm_years)]


    def filter_ts(self, cvvar):
        # Create training set for current split #
        ts_df = self.ts_main_df[self.ts_main_df[self.splitCln] == cvvar]
        return ts_df

    def filter_ps(self, cvvar):
        if self.LOLOYO:
            parts = cvvar.split('_')
            if len(parts) == 2:
                exLoc = parts[0]
                exYear = parts[1]
                print("SplitVar: "+ exLoc + " and " + exYear)
            else:
                # Handle the error case where the format is not as expected
                raise Exception("Error: Expected string format 'pattern2_pattern2'. Change config split_concatFeature_removeAllLevels")
                 
            ps_df = self.pheno_df[(self.pheno_df['Loc'] == exLoc) | (self.pheno_df['year'] == int(exYear))]
            return ps_df


        elif self.LOLO or self.LOEO or self.LOYO:
            ps_df = self.pheno_df[self.pheno_df[self.splitVar] == cvvar]

        return ps_df
    
    def add_gmain_split(self, ts_df, ps_df):
        # Fill Gmain cln #
        gmain_df = ts_df[['EntryName', 'Gmain']].drop_duplicates()
        ps_df = ps_df.merge(gmain_df, on='EntryName', how='left')
        
        # Fill Intercept cln #
        ps_df.loc[:,'Intercept'] = pd.unique(ts_df['Intercept'])[0]

        return ps_df
            
    def add_psCln(self, ts_df, ps_df):
        # Add psCln which is 1 if PS and 0 if TS #
        ts_df.loc[:,'psCln'] = 0
        ps_df.loc[:,'psCln'] = 1
        
        ts_df.loc[:,'TrialType_country'] = ts_df['TrialType']+"_"+ts_df['Country']
        ps_df.loc[:,'TrialType_country'] = ps_df['TrialType']+"_"+ps_df['Country']

        return ts_df, ps_df

    def edit_ps_cln(self, ts_df, ps_df, cvvar):
        ts_df, ps_df = self.add_psCln(ts_df, ps_df)
        ps_df = self.add_gmain_split(ts_df, ps_df)

        clnI = list(set(ps_df.columns).intersection(ts_df.columns))
        clnO_ts = list(set(ts_df.columns) - set(ps_df.columns))
        
        # Keep only intersecting cln in ps_df #
        ps_df = ps_df[clnI]
        # Add clnO_ts to ps_df #
        ps_df.loc[:, self.splitCln] = cvvar
        
        exCln = [self.splitCln,'TrialType_country','Gmain','Intercept']
        clnO_ts = [cln for cln in clnO_ts if cln not in exCln]

        return ps_df, clnO_ts
        

    def load_data(self):
        self.ts_main_df = utils.load_pd_df(self.ts_main_path,'latin1')
        self.pheno_df = utils.load_pd_df(self.pheno_path,'utf-8-sig')
        self.config = utils.load_yaml(self.template_yaml_path)
        pass


    def simulate_numerics(self, ts_df, ps_df, columns):
        '''
        Sample values from same distribution as TS for yHat cln in PS. 
        Mean and sd must be same as in TS.
        # maybe not needed if main_deploy (training + inference) is used #
        '''

        # Iterate over the specified columns
        for cln in columns:
            rand_vals = self.generate_random_values(cln, ts_df, ps_df)
            ps_df.loc[:,cln] = rand_vals

        return ps_df
    
    @staticmethod
    def generate_random_values(cln, ts_df, ps_df):
        if cln in ts_df.columns:
            mean = ts_df[cln].mean()  # Calculate the mean of the cln
            std = ts_df[cln].std()    # Calculate the standard deviation of the cln
            
            #print("Mean and sd TS: ", str(mean),", ",str(std))
            # Generate random values with the same distribution, mean, and std
            random_values = np.random.normal(loc=mean, scale=std, size=ps_df.shape[0])
            #print("Mean and sd rand vals: ", str(random_values.mean()),", ",str(random_values.std()))
            # Add the generated random values to our dictionary
            return random_values

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--ts_main_path", type=str, help="Path to the main time series data CSV")
    parser.add_argument("--template_yaml_path", type=str, help="Path to the YAML config file")
    args = parser.parse_args()

    # Default values if not passed via command line
    ts_main_path = args.ts_main_path or "data/pheno/masterfile/yHat/pheno_rye_2012_2024_LOEO_CV_fixedRes_blup_paper.csv"
    template_yaml_path = args.template_yaml_path or "keras-nn-pipeline/configfiles/Rye13_24NLT_monthlyAgg_yHatCV_LOEO_fixedVal_yHatGE_blup.yaml"

    loopster = ts_loop(ts_main_path,template_yaml_path)
    loopster.main()
