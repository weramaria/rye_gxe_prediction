import yaml
import os
import numpy as np

from inputdataset_assembly.configs_inputdata_assembly.RecursiveNamespace import RecursiveNamespace as RecName


class cfg:   
    def __init__(self, assemblyCfg_file=""):
        self.cfg_path = os.path.join("keras-nn-pipeline/src/inputdataset_assembly/configs_inputdata_assembly",assemblyCfg_file)
        # Configs of main_inputdata_assembly script #
        self.negativeCoordinatesAllowed = False  # only if data from southern hemisphere is present true
        self.run_valdata_optimization = True

        self.write_output = True
        self.output_filename = 'training/rye_13_24_monthly_fixedRes_blue_paper_test.csv'

        # Variables in phenotypic data for merge with weather data #
        self.mergeVariables = ['lat','long','year']
        self.genotypeVar = "EntryName" #"genotype"
        self.path_envAvg  = "data/env_data/glx_output/averaged_envdata/env_averaged_2024.txt"

        # 2. Phenotypic data #
        self.pheno = pheno

        # 1. Environmental data #
        self.aggregation= aggregation

        # 1.1. Weather data #
        self.weather = weather

        # 1.2. Dynamic Soil data #
        self.dynamic_soil = dynamic_soil

         # 1.3 Static soil data (source soilgrid) #
        # soilgrid data consists out of 5 layers in depths. Every parameters * depth combination is a unique feature.
        # 1) has to be tuned into wide format #
        # 2) coordinates with only missing values have to be deleted #
        # 3) a function needed to decide weather exclude coordinates with missing features or include

        self.static_soil = static_soil

        # 4. Add column for fixedVal Data #
        self.fixedValData = fixedValData

        self.load_yaml_to_cfg(self.cfg_path)
        
        print("end")

    def load_yaml_to_cfg(self, yaml_path):
        """
        Loads a YAML file and converts it into a `cfg` class instance.
        """
        if not os.path.exists(yaml_path):
            raise Exception(f"Config file does not exist: {yaml_path}")
        else:
            with open(yaml_path, "r") as file:
                yaml_data = yaml.safe_load(file)

            self.cfg_to_class(yaml_data)
            self.process_cfg()
     
    def cfg_to_class(self, d):
        """
        Recursively converts a dictionary to an instance of a class.
        If a key matches an existing class, instantiate it, otherwise assign directly.
        """
        for key, value in d.items():
            # If value is a dictionary and a matching class exists, instantiate it
            if isinstance(value, dict) and hasattr(self, key):
                sub_cls = getattr(self, key)  # Get the class reference
                setattr(self, key, self.dict_to_class(sub_cls, value))  # Recursively assign
            else:
                if isinstance(value, dict):
                    # Recursive parsing for nested dictionaries
                    value = RecName(**value)
                setattr(self, key, value)  # Assign basic values directly

    @staticmethod
    def dict_to_class(cls, d):
        """
        Recursively converts a dictionary to an instance of a class.
        If a key matches an existing class, instantiate it, otherwise assign directly.
        """
        obj = cls()  # Instantiate the main class

        for key, value in d.items():
            # If value is a dictionary and a matching class exists, instantiate it
            if isinstance(value, dict) and hasattr(obj, key):
                sub_cls = getattr(obj, key)  # Get the class reference
                setattr(obj, key, cfg.dict_to_class(sub_cls, value))  # Recursively assign
            else:
                if isinstance(value, dict):
                    # Recursive parsing for nested dictionaries
                    value = RecName(**value)
                setattr(obj, key, value)  # Assign basic values directly
        return obj
    
    def process_cfg(self):
        # Config mod #
        self.path_envAvg =  self.path_envAvg
        self.pheno.phenodata_path = self.pheno.phenodata_path

class pheno:
  def __init__(self):
        self.phenodata_path = "data/pheno/masterfile/yHat/" #*
        self.phenodata_filename  = "pheno_rye_2011_2024_blue_yHat_fixedRes_paper.csv" 
        self.multiple_phenoFiles = False
        self.phenoPattern = ""
        self.exludeEnvsWithoutEnvdata = True
        self.create_fixedValdata = False

class aggregation:
  def __init__(self):
        self.monthly_agg  =  True
        self.costume_agg  =  False
        self.GS_GDD_agg  =  False
        self.seasonStartMonth = 9
        self.startdate = "09-01"
        self.enddate = "07-31"
        self.windowSize = 7

class weather:
   def __init__(self):
        self.addWeatherdata = True
        self.mergedweatherdata_filename = "eu_grid25_weather_2012_2024.txt"
        self.weatherParameters = [
           'air_temp_avg (C)',
           'air_temp_max (C)', 'air_temp_min (C)',
           'dew_point_avg (C)', 'dew_point_max (C)','dew_point_min (C)',
           'cloud_cover_avg (%)', 'cloud_cover_max (%)','cloud_cover_min (%)',
           'long_wave_radiation_avg (W/m^2)',
           'long_wave_radiation_max (W/m^2)',
           'long_wave_radiation_min (W/m^2)','precip_acc_period_adjusted (mm)',
           'relative_humidity_avg (%)', 'relative_humidity_max (%)',
           'relative_humidity_min (%)','short_wave_radiation_avg (W/m^2)',
           'short_wave_radiation_max (W/m^2)',
           'sunshine_duration (hours)']
        self.multiple_weatherdatafiles = False
        self.namePattern = "eu_grid25_weather_2012_2024.txt" 

class dynamic_soil:
   def __init__(self):
        self.addDynSoildata = True
        self.mergedsoildata_filename = "eu_grid25_2012_2024_noIncompleteCoor.txt"
        self.soilParameters  =  ['abs_scaled_paw_soil_moisture_0to10cm (n/a)',
            'abs_scaled_paw_soil_moisture_0to200cm (n/a)',
            'normalized_soil_moisture_0to10cm (n/a)',
            'normalized_soil_moisture_0to200cm (n/a)',
            'soil_moisture_0to10cm (mm)', 'soil_moisture_0to200cm (mm)',
            'soil_temp_0to10cm (C)', 'soil_temp_max_0to10cm (C)',
            'soil_temp_min_0to10cm (C)']
        # Aggregation function of soil #
        self.multiple_soildatafiles = False
        self.namePatternSoil =  "eu_grid25_2012_2024_noIncompleteCoor.txt"

class static_soil:
    def __init__(self):
        self.addStaticSoildata = True
        self.filename_soilStat = 'ts_ps_soilgrid_2024_wide.csv'
        self.exludeLocWithoutSoilStatdata  =  True
        self.soilStatParameters = ["sand","silt","clay","cec","cfvo","soc","phh2o","wv0010","wv0033","wv1500"]
        # Translate soils texture classes into floats of sand, silt clay percentages #
        self.translateSoil  =  False
        self.soilvar = 'Soil'

class fixedValData:
    def __init__(self):
        self.valData_paths = valData_paths()
        self.rm_predictionset = False
        self.dropCols = ['TKG','BR', 'EE', 'FN', 'LOh', 'PH', 'RHY', 'SBW', 'SAW',
                         'MI', 'ERGOT','YellowRipe', 'AZ', 'Soil', 'EntryName_old', 
                         'LocOld','BreederOld','physTrial','field']
        self.removeYears = [2011]
        self.patternsEnvVar = ["soil_moisture_0to10cm (mm)_","normalized_soil_moisture_0to10cm (n/a)_","soil_temp_max_0to10cm (C)_","air_temp_avg (C)_",
                               "air_temp_max (C)_","air_temp_min (C)_","cloud_cover_avg (%)","cloud_cover_max (%)_","precip_acc_period_adjusted (mm)_",
                               "relative_humidity_avg (%)_","short_wave_radiation_avg (W/m^2)_","short_wave_radiation_max (W/m^2)_","sunshine_duration (hours)_"]
        self.soilVar = ['cec_0-5cm','cec_5-15cm','cec_15-30cm',"clay_0-5cm","clay_5-15cm","clay_15-30cm",
                        "sand_0-5cm","sand_5-15cm","sand_15-30cm","soc_0-5cm","soc_5-15cm",
                        'wv0010_0-5cm','wv0010_5-15cm', 'wv0010_15-30cm',
                        'wv0033_0-5cm','wv0033_5-15cm', 'wv0033_15-30cm',
                        'wv1500_0-5cm','wv1500_5-15cm', 'wv1500_15-30cm',
                        ]
        self.split_percentage = 0.90
        self.add_randomValData = True
        self.random_valLocs = True
        self.add_random_valenv = True
        self.ValLocs: list # where selected via k means clustering
        self.metaClnList = ['TrialType','Trial','Loc','lat','long','year','env']
        self.envDataClnList = []
        self.cln_fistEnvVar = 'cec_0-5cm'
        self.seed = np.random.randint(1,1000)
        self.testenv_path = "data/pheno/env_VP_cvlist.csv"
        self.random_valenvs: list # where selected via k means clustering


class valData_paths:
    def __init__(self):
        # Input #
        self.subdir = "data/merged_data/"
        self.filename = 'training/rye_13_24_monthly_yHat_fixedRes_valLoc_blue_paper.csv' 
        self.outputFilenameTrainVal = "training/rye_13_24_monthly_yHat_fixedRes_valEnv_blue_paper.csv"

