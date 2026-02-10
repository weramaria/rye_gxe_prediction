# Import the modules
import os, fnmatch
import pandas as pd
import numpy as np
import csv
from csv import reader, writer
import time

# Load self build packages
import my_utils

# Load self-build modules
from inputdataset_assembly.configs_inputdata_assembly.cfg import cfg
from inputdataset_assembly.main_valdata_optimization import create_fixedValData
from inputdataset_assembly.base import base_aggregateEnvData
from inputdataset_assembly.helper import utils

class inputdata_assembly:
    def __init__(self, cfHandler: cfg):
        self.cfHandler = cfHandler
        # Set default write_output if not in config
        if not hasattr(self.cfHandler, 'write_output'):
            self.cfHandler.write_output = True
        print(self.cfHandler.pheno.exludeEnvsWithoutEnvdata)
    
    def load_phenoInput(self):
        ##############################################
        #####       Import phenotypic data      ######
        ##############################################
        if not self.cfHandler.pheno.multiple_phenoFiles:
            path=os.path.join(self.cfHandler.pheno.phenodata_path+"/"+self.cfHandler.pheno.phenodata_filename)
            sepchar = my_utils.get_file_seperator(path)
            phenoDF = pd.read_table(path, sep=sepchar, encoding="latin1") #encoding ='latin1'
        else:
            path=self.cfHandler.marker.markerdata_path
            os.chdir(path)
            file_list = fnmatch.filter(os.listdir('.'),self.cfHandler.pheno.phenoPattern)
            phenoDF = pd.concat([pd.read_table(f, encoding ='utf-8-sig') for f in file_list], ignore_index=True)

        # Exlude rows where coordinates are missing #
        phenoDF = phenoDF.dropna(subset=['lat','long'], how='all')
        #phenoDF = np.around(phenoDF[['lat','long']],6)

        if self.cfHandler.weather.addWeatherdata or self.cfHandler.dynamic_soil.addDynSoildata: #and or or?
            # Creat column that contains self.cfHandler.mergeVariables seperated by a comma ['lat','long','year'] #
            phenoDF[['lat','long']] = np.around(phenoDF[['lat','long']],6) # rounding
            # Merge 'lat', 'long', and 'year' columns into 'latlong_year'
            phenoDF['latlong'] = phenoDF['lat'].astype(str) + ',' + phenoDF['long'].astype(str)
            phenoDF['latlong_year'] = phenoDF['lat'].astype(str) + ',' + phenoDF['long'].astype(str) + ',' + phenoDF['year'].astype(str)


        pheno=np.asarray(phenoDF)
        header_pheno = np.asarray(phenoDF.columns)
        return pheno, header_pheno

    def main(self):
        ### Configs ###
        # Overall working directory #
        # Check is not yet implemented #
        editEnvironmentData = base_aggregateEnvData.editEnvironmentData()

        # Load phenotypic data #
        pheno, header_pheno = self.load_phenoInput()

        ##############################################
        #####       Import static soil data      #####
        ##############################################
        if self.cfHandler.static_soil.addStaticSoildata:
            path= os.path.join('data/env_data/soilgrid/'+self.cfHandler.static_soil.filename_soilStat)
            sepchar = my_utils.get_file_seperator(path)
            soilStatDF = pd.read_table(path, sep=sepchar, encoding ='utf-8-sig') #ISO-8859-1
            soilStatDF[['lat','long']] = np.around(soilStatDF[['lat','long']],6)

            # Remove columns not needed, remove rows of coordinates with only missing values and turn into wide-format #
            soilStatDF = base_aggregateEnvData.pivot_widerSoilStat(soilStatDF,self.cfHandler.static_soil.soilStatParameters)
            soilStat=np.asarray(soilStatDF)
            header_soilStat = np.asarray(soilStatDF.columns)
            pheno, header_pheno,listMissingLevels= utils.left_join_by(pheno,soilStat,header_pheno,header_soilStat,
                                                                            mergeVars=["lat","long"],exludeMissing=self.cfHandler.static_soil.exludeLocWithoutSoilStatdata)

        ####################################################################
        ###     Import raw weather and raw dynamic soil data from GLX    ###
        ####################################################################
        env_avg_exists= os.path.isfile(self.cfHandler.path_envAvg)
        t0 = time.time() 
        if self.cfHandler.weather.addWeatherdata and not env_avg_exists:
            #read the path and change working directory
            path = os.path.join('data/env_data/glx_output/output_weather')
            #path = '/data/env_data/glx_output/testWeather'

            weatherDF = utils.load_filelist_asPandas(path, self.cfHandler.weather.namePattern, self.cfHandler.weather.multiple_weatherdatafiles)
            weatherDF = base_aggregateEnvData.process_latlong(weatherDF) # slow

            if not self.cfHandler.dynamic_soil.addDynSoildata:
                envDF = weatherDF
                envParameters = self.cfHandler.weather.weatherParameters
                del weatherDF


        if self.cfHandler.dynamic_soil.addDynSoildata and not env_avg_exists:
            #read the path and change working directory
            path = os.path.join('data/env_data/glx_output/output_soil')
            #path = '/data/env_data/glx_output/testSoil'

            soilDF = utils.load_filelist_asPandas(path, self.cfHandler.dynamic_soil.namePatternSoil,self.cfHandler.dynamic_soil.multiple_soildatafiles)
            soilDF = base_aggregateEnvData.process_latlong(soilDF) # rel. fast (1.5 min)
            if not self.cfHandler.weather.addWeatherdata:
                envDF = soilDF
                envParameters = self.cfHandler.dynamic_soil.soilParameters
                del soilDF
        t1 = time.time()
        print("Time to load concaternated files: "+str(t1-t0))

        if self.cfHandler.weather.addWeatherdata and self.cfHandler.dynamic_soil.addDynSoildata and not env_avg_exists:
            t0 = time.time()
            if not len(weatherDF)==len(soilDF):
               print("Warning: Weather and soil have different length, soil:"+str(len(soilDF)),", weather:"+str(len(weatherDF)))
            # Merge weatherDF and soilDF #
            envDF = pd.merge(weatherDF, soilDF, on=["latlong","lat","long","date"], how="inner")
            envParameters = self.cfHandler.weather.weatherParameters + self.cfHandler.dynamic_soil.soilParameters

            if len(envDF) < max(len(weatherDF),len(soilDF)):
               print("Warning: Some coordinates do not match in soil and weather data.")
            del weatherDF, soilDF
            t1 = time.time()
            print("Time to merge soil and weather df on latlong and date: "+str(t1-t0))

        if self.cfHandler.weather.addWeatherdata or self.cfHandler.dynamic_soil.addDynSoildata:
            if not env_avg_exists:
                t0 = time.time()
                env=np.asarray(envDF)
                header_env = np.asarray(envDF.columns)
                editEnvironmentData.envdata=env
                editEnvironmentData.header_envdata=header_env

                # Create environmental indicies #
                print(env.shape)
                env, header_env, envParameters = editEnvironmentData.createEnvIndicies(envParameters)
                print(env.shape)
                editEnvironmentData.envdata=env
                editEnvironmentData.header_envdata=header_env
                env, header_env=editEnvironmentData.SplitPasteLatLongDate(latlongVar="latlong",dateVar="date") # Takes to long #
                print(env.shape)
                t1 = time.time()
                print("Time to create env stress indicies: "+str(t1-t0)) # this step takes very long!

                # Pass objects to class editEnvironmentData from base_aggregateEnvData.py #
                editEnvironmentData.envdata=env
                editEnvironmentData.header_envdata=header_env
                editEnvironmentData.pheno=pheno
                editEnvironmentData.header_pheno=header_pheno
                editEnvironmentData.seasonStartMonth=self.cfHandler.aggregation.seasonStartMonth
                t1 = time.time()

            ##############################################
            # Create monthly averages of data parameters #
            # Check if the file exists
            if env_avg_exists:
                # File exists, so load it #
                sepchar = my_utils.get_file_seperator(self.cfHandler.path_envAvg)
                with open(self.cfHandler.path_envAvg, newline='') as f:
                    reader_envMeanLong = csv.reader(f, delimiter=sepchar)
                    header_envMeanLong = np.array(next(reader_envMeanLong))
                    envMeanLong = np.asarray(list(reader_envMeanLong))
            else:
                t0= time.time()
                print(f"The file {self.cfHandler.path_envAvg} does not exist. Create monthly averages.")
                envMeanLong, header_envMeanLong = editEnvironmentData.averageParameters_thrdPool(envParameters)
                t1 = time.time()
                print("Time to average env data across time periods: "+str(t1-t0))
                # Save averaged data #
                weatherMean = np.vstack((header_envMeanLong,envMeanLong))
                with open(self.cfHandler.path_envAvg, "w", newline='',encoding='utf-8') as f:
                  writer = csv.writer(f,delimiter='\t')
                  writer.writerows(weatherMean)
                print('Average env data file has been saved to '+ self.cfHandler.path_envAvg)

        #####################################################
        ### Merge phenotypic data with environmental data ###
        #####################################################
        # Merge pheno with environment data #
        phenoEnv, header_phenoEnv, listMissingLevels = utils.left_join_by(
            pheno, envMeanLong, header_pheno, header_envMeanLong, 
            self.cfHandler.mergeVariables, exludeMissing=self.cfHandler.pheno.exludeEnvsWithoutEnvdata
        )

        # Check and delete duplicated columns #
        unique_indices = utils.del_duplicated_col(header_phenoEnv)
        phenoEnv = phenoEnv[:, unique_indices]
        header_phenoEnv = header_phenoEnv[unique_indices]

        # Create fixed validation data #
        if self.cfHandler.pheno.create_fixedValdata:
            t0 = time.time()
            ValdataCreator = create_fixedValData(self.cfHandler.fixedValData)
            phenoEnv = ValdataCreator.main(pd.DataFrame(phenoEnv, columns=header_phenoEnv))
            t1 = time.time()
            print("Create fixed val data: " + str(t1 - t0))
            header_phenoEnv = np.array(phenoEnv.columns, dtype="object")
            phenoEnv = phenoEnv.to_numpy()

        # Save output #
        if self.cfHandler.write_output:
            header_phenoEnv = np.vstack((header_phenoEnv, phenoEnv))
            path = '/data/merged_data/' + self.cfHandler.output_filename
            sepchar = my_utils.get_file_seperator(path)
            with open(path, "w", newline='', encoding='utf-8') as f:
                writer = csv.writer(f, delimiter=sepchar)
                writer.writerows(header_phenoEnv)
            print("Merged dataframe has been saved to " + path)
        else:
            return header_phenoEnv, phenoEnv


if __name__ == "__main__":
    config_path = "rye_pheno_train_2024_paper_LOEO_blup.yaml"
    cfHandler = cfg(config_path)
    assembler = inputdata_assembly(cfHandler)
    assembler.main()
    print('end')
    
    

