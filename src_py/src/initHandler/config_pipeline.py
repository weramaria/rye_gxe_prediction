import os
import toml
import warnings
import numpy as np
from initHandler.RecursiveNamespace import RecursiveNamespace
from initHandler.output_layout import output_layout

class config_pipeline:
    def __init__(self):
        # Main pipeline configs from toml # pipelineType
        self.runCrossValidation=True
        self.runTrainingInference = False
        self.runInferenceOnly = False
        self.visu_ensembleOnly = True
        
        #Model training configs
        self.classifier = False
        self.loss_grpvar = ['Trial','env','Treatment']

        # Input data assembly #
        self.inputassembly= True
        self.assemblyCfg_file = ""

        #LoadData
        self.datasetdir = "C:/Users/ECKHOFF/OneDrive - KWS SAAT SE/Dokumente/Wera/QG/Projects/connected_seeds/"
        self.projectPath = "/rye_yield_pred/"
        self.file_trainingSet = None
        self.file_predSet = None 
        self.main_outputfolder = 'results_bin/modelLoop/'
        self.outputname = "_yHatGGE_histenv_nolalo_10Ens"
        self.refDir:str="" 

        #Uncertainty quant #
        self.uncertainty_quant = False
        self.cv_dir = ""
        self.alpha= 0.1

        # Uncertainty quant methodes #
        self.cvplus=False
        self.cqr_p= True

        #Marker_coding
        self.markerData = False
        self.deleteNewGeno = True
        self.markercoding012 = True

        #preprocConfigs
        self.soilvar = "Soil"
        self.soilclass_to_float = False
        self.genotype_rank_target = False
        self.make_target_relativ = False
        self.getRanks = False
        self.RelRank_var = [ "env", "Treatment", "Trial",]
        self.varRemoveUnseenLevels = ['EntryName']

        #histEnvData
        self.filepath_histEnvData="data/env_data/glx_output/averaged_envdata/env_averaged_2024.txt"
        self.historicalEnvdata = True
        
        # input mapping # 
        self.locvar = "Loc"
        self.yearvar = "year"
        self.latitudevar = "lat"
        self.longitudevar = "long"
        self.genotypevar: str = "EntryName"

        self.startyear = 2013 
        self.endyear = 2024

        #trainConfigs
        self.target_arr = ['yHatGGE'] 
        self.dropSoil = False
        self.dropWeather = False
        self.dropColumns = [ 'GDY',"valData",'TrialType_country', "lat_long_year", "lat_long","TrialType", "year", "Loc", "env",'Trial',"lat", "long",#'Country',
                              'residuals','Intercept', 'Gmain','yHatGL', 'se_yHatGL', 'yHatGY', 'se_yHatGY',"yHatGE", 'se_yHatGE', 'yHat_unex', 'se_yHat_unex',
                              'yHatGGL', 'se_yHatGGL','yHatGGY', 'se_yHatGGY', 'se_yHatGGE', 'yHatL','se_yHatL', 'yHatY', 'se_yHatY', 'yHatE','se_yHatE',
                              'yHat_envUnEx','se_yHat_envUnEx',
                            ]
        
        self.soilPara = [ "abs_scaled_paw_soil_moisture_0to10cm (n/a)_01", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_02", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_03", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_04", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_05", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_06", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_07", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_08", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_09", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_10", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_11", "abs_scaled_paw_soil_moisture_0to10cm (n/a)_12", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_01", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_02", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_03", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_04", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_05", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_06", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_07", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_08", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_09", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_10", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_11", "abs_scaled_paw_soil_moisture_0to200cm (n/a)_12", "normalized_soil_moisture_0to10cm (n/a)_01", "normalized_soil_moisture_0to10cm (n/a)_02", "normalized_soil_moisture_0to10cm (n/a)_03", "normalized_soil_moisture_0to10cm (n/a)_04", "normalized_soil_moisture_0to10cm (n/a)_05", "normalized_soil_moisture_0to10cm (n/a)_06", "normalized_soil_moisture_0to10cm (n/a)_07", "normalized_soil_moisture_0to10cm (n/a)_08", "normalized_soil_moisture_0to10cm (n/a)_09", "normalized_soil_moisture_0to10cm (n/a)_10", "normalized_soil_moisture_0to10cm (n/a)_11", "normalized_soil_moisture_0to10cm (n/a)_12", "normalized_soil_moisture_0to200cm (n/a)_01", "normalized_soil_moisture_0to200cm (n/a)_02", "normalized_soil_moisture_0to200cm (n/a)_03", "normalized_soil_moisture_0to200cm (n/a)_04", "normalized_soil_moisture_0to200cm (n/a)_05", "normalized_soil_moisture_0to200cm (n/a)_06", "normalized_soil_moisture_0to200cm (n/a)_07", "normalized_soil_moisture_0to200cm (n/a)_08", "normalized_soil_moisture_0to200cm (n/a)_09", "normalized_soil_moisture_0to200cm (n/a)_10", "normalized_soil_moisture_0to200cm (n/a)_11", "normalized_soil_moisture_0to200cm (n/a)_12", "soil_moisture_0to10cm (mm)_01", "soil_moisture_0to10cm (mm)_02", "soil_moisture_0to10cm (mm)_03", "soil_moisture_0to10cm (mm)_04", "soil_moisture_0to10cm (mm)_05", "soil_moisture_0to10cm (mm)_06", "soil_moisture_0to10cm (mm)_07", "soil_moisture_0to10cm (mm)_08", "soil_moisture_0to10cm (mm)_09", "soil_moisture_0to10cm (mm)_10", "soil_moisture_0to10cm (mm)_11", "soil_moisture_0to10cm (mm)_12", "soil_moisture_0to200cm (mm)_01", "soil_moisture_0to200cm (mm)_02", "soil_moisture_0to200cm (mm)_03", "soil_moisture_0to200cm (mm)_04", "soil_moisture_0to200cm (mm)_05", "soil_moisture_0to200cm (mm)_06", "soil_moisture_0to200cm (mm)_07", "soil_moisture_0to200cm (mm)_08", "soil_moisture_0to200cm (mm)_09", "soil_moisture_0to200cm (mm)_10", "soil_moisture_0to200cm (mm)_11", "soil_moisture_0to200cm (mm)_12", "soil_temp_0to10cm (C)_01", "soil_temp_0to10cm (C)_02", "soil_temp_0to10cm (C)_03", "soil_temp_0to10cm (C)_04", "soil_temp_0to10cm (C)_05", "soil_temp_0to10cm (C)_06", "soil_temp_0to10cm (C)_07", "soil_temp_0to10cm (C)_08", "soil_temp_0to10cm (C)_09", "soil_temp_0to10cm (C)_10", "soil_temp_0to10cm (C)_11", "soil_temp_0to10cm (C)_12", "soil_temp_max_0to10cm (C)_01", "soil_temp_max_0to10cm (C)_02", "soil_temp_max_0to10cm (C)_03", "soil_temp_max_0to10cm (C)_04", "soil_temp_max_0to10cm (C)_05", "soil_temp_max_0to10cm (C)_06", "soil_temp_max_0to10cm (C)_07", "soil_temp_max_0to10cm (C)_08", "soil_temp_max_0to10cm (C)_09", "soil_temp_max_0to10cm (C)_10", "soil_temp_max_0to10cm (C)_11", "soil_temp_max_0to10cm (C)_12", "soil_temp_min_0to10cm (C)_01", "soil_temp_min_0to10cm (C)_02", "soil_temp_min_0to10cm (C)_03", "soil_temp_min_0to10cm (C)_04", "soil_temp_min_0to10cm (C)_05", "soil_temp_min_0to10cm (C)_06", "soil_temp_min_0to10cm (C)_07", "soil_temp_min_0to10cm (C)_08", "soil_temp_min_0to10cm (C)_09", "soil_temp_min_0to10cm (C)_10", "soil_temp_min_0to10cm (C)_11", "soil_temp_min_0to10cm (C)_12",]
        self.weatherPara = [ "air_temp_avg (C)_01", "air_temp_avg (C)_02", "air_temp_avg (C)_03", "air_temp_avg (C)_04", "air_temp_avg (C)_05", "air_temp_avg (C)_06", "air_temp_avg (C)_07", "air_temp_avg (C)_08", "air_temp_avg (C)_09", "air_temp_avg (C)_10", "air_temp_avg (C)_11", "air_temp_avg (C)_12", "air_temp_max (C)_01", "air_temp_max (C)_02", "air_temp_max (C)_03", "air_temp_max (C)_04", "air_temp_max (C)_05", "air_temp_max (C)_06", "air_temp_max (C)_07", "air_temp_max (C)_08", "air_temp_max (C)_09", "air_temp_max (C)_10", "air_temp_max (C)_11", "air_temp_max (C)_12", "air_temp_min (C)_01", "air_temp_min (C)_02", "air_temp_min (C)_03", "air_temp_min (C)_04", "air_temp_min (C)_05", "air_temp_min (C)_06", "air_temp_min (C)_07", "air_temp_min (C)_08", "air_temp_min (C)_09", "air_temp_min (C)_10", "air_temp_min (C)_11", "air_temp_min (C)_12", "dew_point_avg (C)_01", "dew_point_avg (C)_02", "dew_point_avg (C)_03", "dew_point_avg (C)_04", "dew_point_avg (C)_05", "dew_point_avg (C)_06", "dew_point_avg (C)_07", "dew_point_avg (C)_08", "dew_point_avg (C)_09", "dew_point_avg (C)_10", "dew_point_avg (C)_11", "dew_point_avg (C)_12", "dew_point_max (C)_01", "dew_point_max (C)_02", "dew_point_max (C)_03", "dew_point_max (C)_04", "dew_point_max (C)_05", "dew_point_max (C)_06", "dew_point_max (C)_07", "dew_point_max (C)_08", "dew_point_max (C)_09", "dew_point_max (C)_10", "dew_point_max (C)_11", "dew_point_max (C)_12", "dew_point_min (C)_01", "dew_point_min (C)_02", "dew_point_min (C)_03", "dew_point_min (C)_04", "dew_point_min (C)_05", "dew_point_min (C)_06", "dew_point_min (C)_07", "dew_point_min (C)_08", "dew_point_min (C)_09", "dew_point_min (C)_10", "dew_point_min (C)_11", "dew_point_min (C)_12", "cloud_cover_avg (%)_01", "cloud_cover_avg (%)_02", "cloud_cover_avg (%)_03", "cloud_cover_avg (%)_04", "cloud_cover_avg (%)_05", "cloud_cover_avg (%)_06", "cloud_cover_avg (%)_07", "cloud_cover_avg (%)_08", "cloud_cover_avg (%)_09", "cloud_cover_avg (%)_10", "cloud_cover_avg (%)_11", "cloud_cover_avg (%)_12", "cloud_cover_max (%)_01", "cloud_cover_max (%)_02", "cloud_cover_max (%)_03", "cloud_cover_max (%)_04", "cloud_cover_max (%)_05", "cloud_cover_max (%)_06", "cloud_cover_max (%)_07", "cloud_cover_max (%)_08", "cloud_cover_max (%)_09", "cloud_cover_max (%)_10", "cloud_cover_max (%)_11", "cloud_cover_max (%)_12", "cloud_cover_min (%)_01", "cloud_cover_min (%)_02", "cloud_cover_min (%)_03", "cloud_cover_min (%)_04", "cloud_cover_min (%)_05", "cloud_cover_min (%)_06", "cloud_cover_min (%)_07", "cloud_cover_min (%)_08", "cloud_cover_min (%)_09", "cloud_cover_min (%)_10", "cloud_cover_min (%)_11", "cloud_cover_min (%)_12", "long_wave_radiation_avg (W/m^2)_01", "long_wave_radiation_avg (W/m^2)_02", "long_wave_radiation_avg (W/m^2)_03", "long_wave_radiation_avg (W/m^2)_04", "long_wave_radiation_avg (W/m^2)_05", "long_wave_radiation_avg (W/m^2)_06", "long_wave_radiation_avg (W/m^2)_07", "long_wave_radiation_avg (W/m^2)_08", "long_wave_radiation_avg (W/m^2)_09", "long_wave_radiation_avg (W/m^2)_10", "long_wave_radiation_avg (W/m^2)_11", "long_wave_radiation_avg (W/m^2)_12", "long_wave_radiation_max (W/m^2)_01", "long_wave_radiation_max (W/m^2)_02", "long_wave_radiation_max (W/m^2)_03", "long_wave_radiation_max (W/m^2)_04", "long_wave_radiation_max (W/m^2)_05", "long_wave_radiation_max (W/m^2)_06", "long_wave_radiation_max (W/m^2)_07", "long_wave_radiation_max (W/m^2)_08", "long_wave_radiation_max (W/m^2)_09", "long_wave_radiation_max (W/m^2)_10", "long_wave_radiation_max (W/m^2)_11", "long_wave_radiation_max (W/m^2)_12", "long_wave_radiation_min (W/m^2)_01", "long_wave_radiation_min (W/m^2)_02", "long_wave_radiation_min (W/m^2)_03", "long_wave_radiation_min (W/m^2)_04", "long_wave_radiation_min (W/m^2)_05", "long_wave_radiation_min (W/m^2)_06", "long_wave_radiation_min (W/m^2)_07", "long_wave_radiation_min (W/m^2)_08", "long_wave_radiation_min (W/m^2)_09", "long_wave_radiation_min (W/m^2)_10", "long_wave_radiation_min (W/m^2)_11", "long_wave_radiation_min (W/m^2)_12", "precip_acc_period_adjusted (mm)_01", "precip_acc_period_adjusted (mm)_02", "precip_acc_period_adjusted (mm)_03", "precip_acc_period_adjusted (mm)_04", "precip_acc_period_adjusted (mm)_05", "precip_acc_period_adjusted (mm)_06", "precip_acc_period_adjusted (mm)_07", "precip_acc_period_adjusted (mm)_08", "precip_acc_period_adjusted (mm)_09", "precip_acc_period_adjusted (mm)_10", "precip_acc_period_adjusted (mm)_11", "precip_acc_period_adjusted (mm)_12", "relative_humidity_avg (%)_01", "relative_humidity_avg (%)_02", "relative_humidity_avg (%)_03", "relative_humidity_avg (%)_04", "relative_humidity_avg (%)_05", "relative_humidity_avg (%)_06", "relative_humidity_avg (%)_07", "relative_humidity_avg (%)_08", "relative_humidity_avg (%)_09", "relative_humidity_avg (%)_10", "relative_humidity_avg (%)_11", "relative_humidity_avg (%)_12", "relative_humidity_max (%)_01", "relative_humidity_max (%)_02", "relative_humidity_max (%)_03", "relative_humidity_max (%)_04", "relative_humidity_max (%)_05", "relative_humidity_max (%)_06", "relative_humidity_max (%)_07", "relative_humidity_max (%)_08", "relative_humidity_max (%)_09", "relative_humidity_max (%)_10", "relative_humidity_max (%)_11", "relative_humidity_max (%)_12", "relative_humidity_min (%)_01", "relative_humidity_min (%)_02", "relative_humidity_min (%)_03", "relative_humidity_min (%)_04", "relative_humidity_min (%)_05", "relative_humidity_min (%)_06", "relative_humidity_min (%)_07", "relative_humidity_min (%)_08", "relative_humidity_min (%)_09", "relative_humidity_min (%)_10", "relative_humidity_min (%)_11", "relative_humidity_min (%)_12", "short_wave_radiation_avg (W/m^2)_01", "short_wave_radiation_avg (W/m^2)_02", "short_wave_radiation_avg (W/m^2)_03", "short_wave_radiation_avg (W/m^2)_04", "short_wave_radiation_avg (W/m^2)_05", "short_wave_radiation_avg (W/m^2)_06", "short_wave_radiation_avg (W/m^2)_07", "short_wave_radiation_avg (W/m^2)_08", "short_wave_radiation_avg (W/m^2)_09", "short_wave_radiation_avg (W/m^2)_10", "short_wave_radiation_avg (W/m^2)_11", "short_wave_radiation_avg (W/m^2)_12", "short_wave_radiation_max (W/m^2)_01", "short_wave_radiation_max (W/m^2)_02", "short_wave_radiation_max (W/m^2)_03", "short_wave_radiation_max (W/m^2)_04", "short_wave_radiation_max (W/m^2)_05", "short_wave_radiation_max (W/m^2)_06", "short_wave_radiation_max (W/m^2)_07", "short_wave_radiation_max (W/m^2)_08", "short_wave_radiation_max (W/m^2)_09", "short_wave_radiation_max (W/m^2)_10", "short_wave_radiation_max (W/m^2)_11", "short_wave_radiation_max (W/m^2)_12", "short_wave_radiation_min (W/m^2)_01", "short_wave_radiation_min (W/m^2)_02", "short_wave_radiation_min (W/m^2)_03", "short_wave_radiation_min (W/m^2)_04", "short_wave_radiation_min (W/m^2)_05", "short_wave_radiation_min (W/m^2)_06", "short_wave_radiation_min (W/m^2)_07", "short_wave_radiation_min (W/m^2)_08", "short_wave_radiation_min (W/m^2)_09", "short_wave_radiation_min (W/m^2)_10", "short_wave_radiation_min (W/m^2)_11", "short_wave_radiation_min (W/m^2)_12", "sunshine_duration (hours)_01", "sunshine_duration (hours)_02", "sunshine_duration (hours)_03", "sunshine_duration (hours)_04", "sunshine_duration (hours)_05", "sunshine_duration (hours)_06", "sunshine_duration (hours)_07", "sunshine_duration (hours)_08", "sunshine_duration (hours)_09", "sunshine_duration (hours)_10", "sunshine_duration (hours)_11", "sunshine_duration (hours)_12",'photothermal_quotient_01','photothermal_quotient_02','photothermal_quotient_03','photothermal_quotient_04','photothermal_quotient_05','photothermal_quotient_06','photothermal_quotient_07','photothermal_quotient_08','photothermal_quotient_09','photothermal_quotient_10','photothermal_quotient_11','photothermal_quotient_12',]
        self.soilStaticPara = ['cec_0-5cm', 'cec_15-30cm', 'cec_30-60cm', 'cec_5-15cm', 'cec_60-100cm', 'cfvo_0-5cm', 'cfvo_15-30cm', 'cfvo_30-60cm', 'cfvo_5-15cm', 'cfvo_60-100cm', 'clay_0-5cm', 'clay_15-30cm', 'clay_30-60cm', 'clay_5-15cm', 'clay_60-100cm', 'ocd_0-5cm', 'ocd_15-30cm', 'ocd_30-60cm', 'ocd_5-15cm', 'ocd_60-100cm', 'phh2o_0-5cm', 'phh2o_15-30cm', 'phh2o_30-60cm', 'phh2o_5-15cm', 'phh2o_60-100cm', 'sand_0-5cm', 'sand_15-30cm', 'sand_30-60cm', 'sand_5-15cm', 'sand_60-100cm', 'silt_0-5cm', 'silt_15-30cm', 'silt_30-60cm', 'silt_5-15cm', 'silt_60-100cm', 'soc_0-5cm', 'soc_15-30cm', 'soc_30-60cm', 'soc_5-15cm', 'soc_60-100cm', 'vwc_pf20_0-5cm', 'vwc_pf20_15-30cm', 'vwc_pf20_30-60cm', 'vwc_pf20_5-15cm', 'vwc_pf20_60-100cm',
                               'vwc_pf25_15-30cm', 'vwc_pf25_30-60cm', 'vwc_pf25_5-15cm', 'vwc_pf25_60-100cm', 'vwc_pf42_0-5cm', 'vwc_pf42_15-30cm', 'vwc_pf42_30-60cm', 'vwc_pf42_5-15cm', 'vwc_pf42_60-100cm', 'whc_0-5cm', 'whc_15-30cm', 'whc_30-60cm', 'whc_5-15cm', 'whc_60-100cm',]
        
        self.managementPara = ["EntryName","Treatment","usage","year_NLT1","Country"]
        
        #preprocConfigs.Filter
        self.dtype_listPreproc_path = ""
        self.dtype_listTraining_path = ""
        
        self.minimalDataset = True
        self.onlyMinimalDatasetinTraining = True
        self.use_onlyMinTestset = False
        self.minfilterVar = "TrialType"
        self.minfilterLevel = ["VorsprungPlus"]
        self.CompleteDatainFile = True
        self.FilterCompleteData = False
        self.filterVar = "TrialType"
        self.filterLevel = ["VorsprungPlus"]
        self.PreProcFilter = False
        self.translateArr = True

        # Cross validation #
        self.filterManualTestset = True
        self.var_levels = ['1']
        self.filterRandomTestset = False
        self.filterFeatureWithRandomSeed = False
        self.var = "psCln"
        self.dtype = "categorical"
        self.split_concatFeature_removeAllLevels = False
        self.split_vars = ["Loc","year"]
        self.randomSelectCount = True
        self.cat_count = 1
        self.split_count = 0
        self.cat_proportion = 0.5
        self.split_prop_cat_prop = 0.6
        self.NumberofSplits = 1
        self.create_fixed_and_randomVal = False
        self.trainSet_in_testSet = False 
        self.randomSplitTrainVal = False
        self.split_percentage = 0.9
        self.valDataAllways = False
        self.fixedValData = True
        self.filterVarValData = "valData"
        self.filterLevelsValData = ["1"]
        
        #preprocConfigs.addTestData
        self.multipleTestdata = False
        self.numberaddTestdata = 2
        self.addTestdataSameSourceTraindata = True
        self.addTestfilterVar = "TrialType_country"
        self.addTestfilterLevel = ["OVT_de"]
        
        #Output
        self.dOrg_in_output = False
        self.allColumnsInResults = False
        self.dOrgColumnIdxStart = 0
        self.dOrgColumnIdxEnd = 25
        self.pseudomizeGeno = False
        
        #LoadModel if runInference:
        self.trainLog_dictPath = ""      
        self.model_pathDict =  "" 

        # Define default configuration for each model
        self.models = RecursiveNamespace()
        self.models.NNModel                    = modelConfig(active=False, ensemble=False, nEnsembleRuns=10, nEpochs=50, hyperparam_set="set2", runOptuna=False)
        self.models.XGBoostModel               = modelConfig(active=False, ensemble=False, nEnsembleRuns=10, runOptuna=False)
        self.models.LightGBMModel              = modelConfig(active=False, ensemble=False, nEnsembleRuns=10, runOptuna=False)

        self.PreExVarTest = []
        self.layouter: output_layout
        

    def atInit(self):
        #self.readFromConfig()
        #self.config_check()
        self.getModelNames()
        self.active_models=self.filter_active_models(self.models)
        self.add_inferenceCfg()
        self.layouter = output_layout(self.target_arr[0],self.yearvar)
        
    def add_inferenceCfg(self):
        if self.runInferenceOnly:
            self.dtype_listPreproc_path = os.path.join(self.main_outputfolder, self.refDir,"dtypelist2_preproc.json")
            self.dtype_listTraining_path = os.path.join(self.main_outputfolder, self.refDir,"dtypelist2_mod.json")

    def readFromFile(self):
        if os.path.exists(self.config_path):
            with open(self.config_path, 'r') as toml_file:
                config = toml.load(toml_file)
            self.parseConfig(config)
        else:
            print(f"File {self.config_path} does not exist. Unable to read configuration.")


    def readFromConfig(self):
        # Load config from a TOML file and override the defaults
        try:
            toml_data = toml.load(self.config_path)

            # Handle model-specific configurations under self.models
            models_config = toml_data.get('models', {})
            for model_name, config in models_config.items():
                model_obj = getattr(self.models, model_name, None)
                if model_obj:
                    for key, value in config.items():
                        setattr(model_obj, key, value)

            # Handle other attributes outside of models
            other_configs = {k: v for k, v in toml_data.items() if k != 'models'}
            self.parseConfig(other_configs)
        except FileNotFoundError:
            print(f"File {self.config_path} not found. Using default configurations.")
        except Exception as e:
            print(f"Error loading config: {e}")


    def update_from_dict(self, config_dict, parent_key=''):
        for key, value in config_dict.items():
            full_key = f'{parent_key}.{key}' if parent_key else key
            if isinstance(value, dict):
                self.update_from_dictNoParentDir(value, full_key)
            else:
                if hasattr(self, key):
                    warnings.warn(f"Attribute {key} already exists and will be overwritten.", UserWarning)
                setattr(self, key, value)

    def parseConfig(self, config):
        for key, value in config.items():
            if isinstance(value, dict):
                # Recursive parsing for nested dictionaries
                value = RecursiveNamespace(**value)
            setattr(self, key, value)
              

    def create_sum_statsHeader(self):
        sum_statsHeader = np.array([self.layouter.modelvar,self.layouter.splitvar,self.layouter.seedvar,self.layouter.targetvar,])
        if self.classifier: 
            predictions = np.array(['prediction_' + str(i) for i in range(len(self.targetLevels))])
            sum_statsHeader = np.hstack((sum_statsHeader,predictions))
        else: 
            sum_statsHeader = np.hstack((sum_statsHeader,self.layouter.predictionvar,self.layouter.rankVar_groupIdxvar))

        if not self.classifier:
            if not self.genotype_rank_target:
                sum_statsHeader = np.hstack((sum_statsHeader,self.layouter.pred_targetvar,self.layouter.true_targetvar,
                                             self.layouter.trans_diff_predtruevar,self.layouter.trans_diff_meantruevar))
            else:
                sum_statsHeader = np.hstack((sum_statsHeader,self.layouter.diff_predtruevar, self.layouter.diff_meantruevar,
                                             self.layouter.rank_predvar,self.layouter.rank_truevar))
                
            if self.make_target_relativ or self.genotype_rank_target or self.getRanks:
                if self.historicalEnvdata:
                  sum_statsHeader = np.hstack((sum_statsHeader,self.layouter.rankVar_groupIdxHistEnvvar))

        if not self.dOrg_in_output:
          if self.historicalEnvdata:
            sum_statsHeader= np.hstack((sum_statsHeader,self.layouter.locIdxvar,self.layouter.rowIdx_histEnvvar,self.layouter.yearvar,self.layouter.hist_yearvar))
          sum_statsHeader = np.hstack((sum_statsHeader,self.layouter.rowIdx_dOrgvar)) # always at last position

        # Create a dictionary where the key is the string entry and the value is the index
        sum_statsHeaderDict = {item: index for index, item in enumerate(sum_statsHeader)}

        self.sum_statsHeader = sum_statsHeader
        self.sum_statsHeaderDict = sum_statsHeaderDict 

    def getModelNames(self):
        self.modelnames = []
        # Ensure self.models is properly populated and not just an empty RecursiveNamespace
        if hasattr(self.models, '__dict__'):
            for model_name, model_config in self.models.__dict__.items():
                if model_config.active:
                    if model_config.ensemble:
                        # Generate model names based on nEnsembleRuns
                        for i in range(model_config.nEnsembleRuns):
                            self.modelnames.append(f"{model_name}{i}")
                    else:
                        self.modelnames.append(f"{model_name}")
                        
    @staticmethod
    def filter_active_models(models_namespace):
        active_models_kwargs = {}
        for key, value in vars(models_namespace).items():
            # Check if the value is an instance of RecursiveNamespace
            if isinstance(value, modelConfig):
                # Check if this namespace (model) has the 'active' attribute and if it's set to True
                if getattr(value, 'active', False):
                    # If active, add it to the dictionary for creating a new RecursiveNamespace
                    active_models_kwargs[key] = value
        # Create a new RecursiveNamespace object using only the active models
        return RecursiveNamespace(**active_models_kwargs)
    

    @classmethod
    def expected_params(cls):
        # Create an instance to capture the default attributes
        instance = cls()
        # Use vars() to return the instance's __dict__ keys as the expected params
        return set(vars(instance).keys())
    

    def config_check(self):
        # Adjustments of configs for QC pred #
        if hasattr(self, 'classifier') and self.classifier:
            self.historicalEnvdata = False
            self.genotype_rank_target = False
            self.make_target_relativ = False
            self.getRanks = False
            self.dropSoil = False
            self.dropWeather = False
            self.RelRank_var = []
            self.dropSoil = False
            self.dropWeather = False
        
        # General plausibilization and correcting of configs #
        if hasattr(self, 'genotype_rank_target') and self.genotype_rank_target:
            self.getRanks=False
        if hasattr(self, 'make_target_relativ') and self.make_target_relativ:
          self.genotype_rank_target = False        
        if hasattr(self, 'runInferenceOnly') and self.runInferenceOnly and hasattr(self, 'runCrossValidation') and not self.runCrossValidation:
            self.file_trainingSet = str()
        if hasattr(self, 'runCrossValidation') and self.runCrossValidation:
            self.file_predSet = str()

        if hasattr(self, 'dropSoil'):
            if self.dropSoil and self.dropWeather:
              self.dropColumns=self.dropColumns+self.soilPara + self.weatherPara
            if self.dropSoil and not self.dropWeather:
              self.dropColumns=self.dropColumns+self.soilPara
            if self.dropWeather and not self.dropSoil:
              self.dropColumns=self.dropColumns+self.weatherPara

        if hasattr(self, 'historicalEnvdata') and self.historicalEnvdata:
          self.dOrg_in_output = False
        
        if hasattr(self, 'filterManualTestset') and self.filterManualTestset:
            self.NumberofSplits=len(self.var_levels)

        if hasattr(self, 'runCrossValidation'):
            if not self.runCrossValidation:
                self.NumberofSplits=1
            
        # Check dropColumns for duplication #
        if hasattr(self, 'dropColumns'):
            checkUnique=np.unique(np.asarray(self.dropColumns))
            if len(checkUnique)<len(self.dropColumns):
                raise Exception("Duplicates in dropColumns list. This will lead to dropping of the wrong columns from the dataset.")
        
        if hasattr(self, 'file_predSet'):
            if self.file_predSet == str() or self.file_predSet is None: self.filenameDir  = os.path.splitext(os.path.split(self.file_trainingSet)[1])[0]
            else: self.filenameDir  = os.path.splitext(os.path.split(self.file_predSet)[1])[0]
        else:
            raise Exception("Not defined. No filenameDir gets assigned.")

        self.outputDir = os.path.join(self.main_outputfolder,self.filenameDir+self.outputname)
        self.dOrg_npzPath = os.path.join(self.outputDir+'/dOrg.npz')
        self.dOrg_csvPath = os.path.join(self.outputDir+'/dOrg.csv')
        self.results_path = os.path.join(self.outputDir+'/prediction.csv')
        
        return self

    def get_serializable_dict(self):
        return self.__dict__.copy()
    

class modelConfig:
    def __init__(self, active=False, ensemble=False, nEnsembleRuns=10, nEpochs=None, hyperparam_set=None, runOptuna=False, callback =True):
        self.active = active
        self.ensemble = ensemble
        self.nEnsembleRuns = nEnsembleRuns
        self.nEpochs = nEpochs
        self.hyperparam_set = hyperparam_set
        self.runOptuna = runOptuna 
        self.callback=callback

