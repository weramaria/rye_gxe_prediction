import time
from datetime import datetime, timedelta
import numpy as np
from csv import reader, writer
from numpy import savez_compressed
from numpy import savetxt
from numpy import save
from itertools import compress
import math
from concurrent.futures import ThreadPoolExecutor


# Self-build libs #
from inputdataset_assembly.helper import utils

class editEnvironmentData:
  def __init__(self): #andFilter (intersect of multiple filters), wo muss das spezifiziert werden?
    self.envdata=np.array([])
    self.pheno=np.array([])
    self.header_envdata=np.array([])
    self.header_pheno=np.array([])
    self.seasonStartMonth=9
    self.key=[]
    self.GS_GDD_dict={}

  def createEnvIndicies(self,envParameters):
    self.envdata, self.header_envdata
    idxArr=np.zeros((len(self.envdata),2),object)

    # Calculate photothermal quotient #
    # Likely strongest influence during anthesis to flowering (summer) when temperature raises above optium (19CGrad)
    # since higher temp cause stress and limit photosynthesis #
    # Most likely the PTQ is not meaningful at temp below optimum since the PTQ increases but the photosynthetic activity decreases. 
    # Non-meaningfull parameter from autumn till spring? feature will be deleted for months September to April (only in May,June,July)

    # Find column index #
    Tb = 4  # base temperature
    for clnidx, cln in enumerate(self.header_envdata):
        if cln == 'short_wave_radiation_avg (W/m^2)':
            radIdx = clnidx
        if cln == 'air_temp_avg (C)':
            tempIdx = clnidx
        if cln == 'air_temp_max (C)':
            tempMaxIdx = clnidx       

    # Calulate 1 W/m2 = 0.0864 MJ/m2/day ((24h * 3600sek)/1000000) 
    MJm2Day=self.envdata[:,radIdx]*0.0846
    noZeroTemp=np.where(self.envdata[:,tempIdx]-Tb <= 0, 1,(self.envdata[:,tempIdx]+1))   
    idxArr[:,0]=np.where(noZeroTemp<= 1, 0,MJm2Day/noZeroTemp) # MJ/m2/day quotient

    # Temp >30 CGrad #
    idxArr[:,1]=np.where(self.envdata[:,tempMaxIdx] >=30, self.envdata[:,tempMaxIdx],0)
     
    self.envdata=np.hstack((self.envdata,idxArr))
    self.header_envdata=np.hstack((self.header_envdata,['photothermal_quotient','tempMaxAbove30']))
    envParameters.append('photothermal_quotient')
    envParameters.append('tempMaxAbove30')

    return self.envdata, self.header_envdata, envParameters
  
  # Costume aggregation across fixed temporal window #
  def tempWindow_aggregation(self, windowSize=7, envParameters=[], startdate="09-01", enddate="07-31", exludeEnvsWithoutEnvdata=False): # window size in number of days
    ###################################################################################################
    # 1. Calculate how many days are between the start and the end date to get the number of aggregation periods #
    # Get the current year
    current_year = datetime.now().year
    # Create datetime objects for the start and end dates
    start_date = datetime.strptime(startdate, "%m-%d")
    start_date = start_date.replace(year=current_year)
    end_date = datetime.strptime(enddate, "%m-%d")

    # Check if the end date is in the same year or the next year
    if end_date < start_date:
        end_date = end_date.replace(year=current_year + 1)

    # Calculate the number of days between the two dates
    days_difference = (end_date - start_date).days + 1 # both start date and end date included in the count.

    # Calculate the number of aggregation periods #
    # The calculated values is down rounded so that it will only be aggregated across complete periods. #
    # The last days between start and end date that dont give a complete aggregation window are discarded #

    aggPeriods = math.floor(days_difference/windowSize)
    NoOfDays = aggPeriods * windowSize

    ###################################################################################################

    # Empty list into which environments without weather data are saved #
    list_missingEnvdata=[]
    envParaClnIdxList = []
    for clnidx, cln in enumerate(self.header_envdata):

        if cln == 'date':
          clnidx_date = clnidx 
        if cln == 'latlong_year':
            clnidxEnv_env = clnidx

        # Create list of clnidx of envparameters #
        for pidx, parameter in enumerate(envParameters):
            if parameter == cln:
                envParaClnIdxList.append(clnidx)

    for clnidx, cln in enumerate(self.header_pheno):
        if cln == 'latlong_year':
            clnidxPheno_env = clnidx

    # Unique list of environments in pheno data #
    uni_latlong_year=np.unique(self.pheno[:,clnidxPheno_env])

        # Empty array into which aggregated env data is saved and in the end is merged to phenotypic data #
    arr_aggregated = np.zeros((len(uni_latlong_year),len(envParameters)*aggPeriods))
    header_arrAgg = np.zeros((len(envParameters)*(aggPeriods)),dtype=object)

    # Create header of aggregated env parameters #
    for pidx in range(aggPeriods):
        p_envParam = np.zeros((len(envParameters)),dtype=object)
        for paraidx, param in enumerate(self.header_envdata[envParaClnIdxList]):
            merged_param = "p" + str(pidx) + "_" + param
            p_envParam[paraidx]=merged_param
        header_arrAgg[pidx*len(envParameters):pidx*len(envParameters)+len(envParameters)]=p_envParam
    
    # Loop through unique environments of weather data #
    for envidx, env in enumerate(uni_latlong_year):
        # Get end and start date of the respective year #
        current_year = int(env.split(sep=',')[2])-1
        start_date = datetime.strptime(startdate, "%m-%d")
        start_date = start_date.replace(year=current_year)

        # Get corrected end_date #
        end_date = start_date + timedelta(days=NoOfDays)

        # Filter environment #
        TFEnvList = self.envdata[:,clnidxEnv_env] == env
        filterEnvIdxList=list(compress(range(len(TFEnvList)), TFEnvList))
        envdata_env = self.envdata[filterEnvIdxList,]

        # Check if env data is available #
        if len(envdata_env)==0:
            list_missingEnvdata.append(env)

        if len(envdata_env) > 365:
          raise Exception("Number of filtered lines is >365. This exeeds the max no of days in a year. Check data.")
        
        
        # Sort dates in env data #
        sortedDate = np.array([np.datetime64(date) for date in envdata_env[:, clnidx_date]])
        sortIdx = np.argsort(sortedDate)
        envdata_env = envdata_env[sortIdx]

        # Filters start and end date and exlude all other dates #
        start_idx = np.where(envdata_env[:, clnidx_date] == str(start_date.date()))[0][0]
        end_idx = np.where(envdata_env[:, clnidx_date] == str(end_date.date()))[0][0]
        
        # Slice the array to get the rows within the specified date range
        envdata_env = envdata_env[start_idx:end_idx]
        
        # Loop through aggPeriods and aggeragte env data #
        for pidx in range(aggPeriods):
            arr_aggregated[envidx,pidx*len(envParameters):pidx*len(envParameters)+len(envParameters)] = np.nanmean(envdata_env[pidx*windowSize:pidx*windowSize+(windowSize-1),envParaClnIdxList], axis=0) 

    # Stack name of environment to aggregated env data #
    # Merge columns to env parameters #
    environments = np.empty(shape=(len(uni_latlong_year),3),dtype='O')
    split_entries = [entry.split(',') for entry in uni_latlong_year]
    split_entries = np.array(split_entries, dtype=float)
    # Convert the last column to integer
    environments[:, 0:2] = split_entries[:, 0:2]
    environments[:, 2] = split_entries[:, 2].astype(int)

    # Merge variables to aggregated env data #
    arr_aggregated = np.hstack((environments,arr_aggregated))
    header_arrAgg = np.insert(header_arrAgg, 0, ["lat", "long", "year"])

    return arr_aggregated, header_arrAgg, list_missingEnvdata
   
  # Monthly aggregation #
  def averageParameters(self,envParameters=[],):
    tInit=time.time()
    t0=time.time()
    # Create list of unique Coordinate-Year-Months combination used for filtering #
    envParaClnIdxList = []
    envParaList=[]
    for clnidx, cln in enumerate(self.header_envdata):
        if cln == "latlong_year_month":
            uni_env=np.unique(self.envdata[:,clnidx])
            year_monthidx =clnidx
        if cln == 'latlong_year':
            uni_latlong_year=np.unique(self.envdata[:,clnidx])
            latlong_yearIdx = clnidx
        # Create list of clnidx of envparameters #
        for pidx, parameter in enumerate(envParameters):
            if parameter == cln:
                envParaClnIdxList.append(clnidx)
                envParaList.append(cln)
    # Create list of line indicies which need to be filtered for every unique Year-Month #
    #weatherMean=np.hstack((weatherMean,str_split))
    t1=time.time()
    #print('List of unique Env_months  '+ str(t1-t0))
    t0=time.time()

    for clnidx, cln in enumerate(self.header_envdata):
        if cln == 'month':
            months = np.unique(self.envdata[:,clnidx])
            monthIdx = clnidx

    header_weatherMeanLong=np.empty(shape=4+(len(envParaList)*len(months)),dtype=object) #4 for latlong_year, lat, long, year columns
    header_weatherMeanLong[0:4]=['latlong_year','lat','long','year']
    for varidx, var in enumerate(envParaList):
        for midx, month in enumerate(months):
            #header_weatherMeanLong[4+int(midx)+varidx*len(months)]="{}_{}".format(var,month)
            header_weatherMeanLong[4+varidx+int(midx)*len(envParaList)]="{}_{}".format(var,month)
    
    # Initialize the weatherMeanLong array.
    weatherMeanLong = np.zeros((len(uni_latlong_year), len(envParaList) * len(months) + 4), dtype=object)
    # Create a NumPy structured array from self.envdata for easier column access.
    #structured_data = np.array(self.envdata, dtype=[('latlong', 'f8'), ('date', 'f8'), ('air_temp_avg (C)', 'f8'), ('air_temp_max (C)', 'f8'), ('air_temp_min (C)', 'f8'), ('dew_point_avg (C)', 'f8'), ('dew_point_max (C)', 'f8'), ('dew_point_min (C)', 'f8'), ('cloud_cover_avg (%)', 'f8'), ('cloud_cover_max (%)', 'f8'), ('cloud_cover_min (%)', 'f8'), ('long_wave_radiation_avg (W/m^2)', 'f8'), ('long_wave_radiation_max (W/m^2)', 'f8'), ('long_wave_radiation_min (W/m^2)', 'f8'), ('precip_acc_period_adjusted (mm)', 'f8'), ('relative_humidity_avg (%)', 'f8')])
    
    # Iterate through each unique 'latlong_year' using a loop-less approach.
    for i, latlong_year in enumerate(uni_latlong_year):
        selected_data = self.envdata[self.envdata[:,latlong_yearIdx] == latlong_year]
        for midx,month in enumerate(months):
            # Create a mask for the current month.
            selected_dataMonth = selected_data[selected_data[:,monthIdx] == month]
            if len(selected_dataMonth) > 31:
                raise Exception("Number of filtered lines is >31 or <27. This exeeds the max/min no of days in a month. Check data.")
            # Dont calculate mean for those col that are only nan #
            valid_columns = ~np.all(np.isnan(selected_dataMonth[:,envParaClnIdxList].astype(float)), axis=0)

            # Calculate the monthly mean for the specified environmental parameters.
            #if np.any(valid_columns): # condition checks if there is at least one column not entirly consisting of NaN values
            weatherMeanLong[i, (midx * len(envParaClnIdxList) + 4):(midx * len(envParaClnIdxList) + len(envParaClnIdxList) + 4)][valid_columns] = np.nanmean(selected_dataMonth[:, envParaClnIdxList][:, valid_columns], axis=0)
            weatherMeanLong[i, (midx * len(envParaClnIdxList) + 4):(midx * len(envParaClnIdxList) + len(envParaClnIdxList) + 4)][~valid_columns] = np.nan
            #else:
            #    raise Exception("All parameters NaN. Check data.")

        weatherMeanLong[i][1]=round(float(latlong_year.split(sep=',')[0]),6)
        weatherMeanLong[i][2]=round(float(latlong_year.split(sep=',')[1]),6)
        weatherMeanLong[i][3]=int(latlong_year.split(sep=',')[2])
        weatherMeanLong[i][0]=','.join([str(n) for n in weatherMeanLong[i][1:4]])
 
    t1=time.time()
    print('Total averaging time '+ str(t1-tInit))

    return weatherMeanLong, header_weatherMeanLong
  
  # Monthly aggregation #
  # Sollte überarbeitet werden, denn könnte deutlich schneller sein #
  def averageParameters_thrdPool(self,envParameters=[]):
    tInit=time.time()
    t0=time.time()
    # Create list of unique Coordinate-Year-Months combination used for filtering #
    envParaClnIdxList = []
    envParaList=[]
    for clnidx, cln in enumerate(self.header_envdata):
        if cln == "latlong_year_month":
            uni_env=np.unique(self.envdata[:,clnidx])
            year_monthidx =clnidx
        if cln == 'latlong_year':
            uni_latlong_year=np.unique(self.envdata[:,clnidx])
            latlong_yearIdx = clnidx
        # Create list of clnidx of envparameters #
        for pidx, parameter in enumerate(envParameters):
            if parameter == cln:
                envParaClnIdxList.append(clnidx)
                envParaList.append(cln)
    # Create list of line indicies which need to be filtered for every unique Year-Month #
    t1=time.time()
    t0=time.time()

    for clnidx, cln in enumerate(self.header_envdata):
        if cln == 'month':
            months = np.unique(self.envdata[:,clnidx])
            monthIdx = clnidx

    header_weatherMeanLong=np.empty(shape=4+(len(envParaList)*len(months)),dtype=object)
    header_weatherMeanLong[0:4]=['latlong_year','lat','long','year']
    for varidx, var in enumerate(envParaList):
        for midx, month in enumerate(months):
            #header_weatherMeanLong[4+int(midx)+varidx*len(months)]="{}_{}".format(var,month)
            header_weatherMeanLong[4+varidx+int(midx)*len(envParaList)]="{}_{}".format(var,month)

    # Initialize the weatherMeanLong array.
    vectorized_function = np.vectorize(self.extract_and_round_lat)
    self.weatherMeanLong = np.zeros((len(uni_latlong_year), len(envParaList) * len(months) + 4), dtype=object)
    self.weatherMeanLong[:,1]=vectorized_function(uni_latlong_year,0,float) 
    self.weatherMeanLong[:,2]=vectorized_function(uni_latlong_year,1,float) 
    self.weatherMeanLong[:,3]=vectorized_function(uni_latlong_year,2,int)   
    self.weatherMeanLong[:,0]=uni_latlong_year

    progressTracker=0
    futures=[]
    with ThreadPoolExecutor(max_workers=30) as executor:
        for i, latlong_year in enumerate(uni_latlong_year):
            future = executor.submit(self.calculate_monthMean, i, latlong_year, months, monthIdx,latlong_yearIdx,envParaClnIdxList)
            futures.append(future)

        allFuturesFinished=False
        while(not allFuturesFinished):
            progressTracker=0
            alljobsDone=True
            for index,thrd in enumerate(futures):
                if(thrd.done()):
                    progressTracker+=1
                else:
                    alljobsDone=False
            allFuturesFinished=alljobsDone
            progress = progressTracker/len(futures)*100
            print("Progress:  "+str(progress)+"%")
         
    t1=time.time()
    #print('Total rounding '+ str(t1-t0))
    print('Total averaging time '+ str(t1-tInit))
    return self.weatherMeanLong, header_weatherMeanLong
  
  @staticmethod
  def extract_and_round_lat(entry,idx, dtype=float):
    if dtype==float:
      entry_out = round(float(entry.split(sep=',')[idx]), 6)
    elif dtype==int:
      entry_out =  int(entry.split(sep=',')[idx])
    else:
        print("Other dtypes than int and float are not implemented.")
    return entry_out
  

  def calculate_monthMean(self, i, latlong_year, months, monthIdx,latlong_yearIdx,envParaClnIdxList):
    selected_data = self.envdata[self.envdata[:,latlong_yearIdx] == latlong_year]
    for midx,month in enumerate(months):
        # Create a mask for the current month.
        selected_dataMonth = selected_data[selected_data[:,monthIdx] == month]
        if len(selected_dataMonth) > 31:
            raise Exception("Number of filtered lines is >31 or <27. This exeeds the max/min no of days in a month. Check data.")
        # Dont calculate mean for those col that are only nan #
        valid_columns = ~np.all(np.isnan(selected_dataMonth[:,envParaClnIdxList].astype(float)), axis=0)
        # Calculate the monthly mean for the specified environmental parameters.
        #if np.any(valid_columns): # condition checks if there is at least one column not entirly consisting of NaN values
        self.weatherMeanLong[i, (midx * len(envParaClnIdxList) + 4):(midx * len(envParaClnIdxList) + len(envParaClnIdxList) + 4)][valid_columns] = np.nanmean(selected_dataMonth[:, envParaClnIdxList][:, valid_columns], axis=0)
        self.weatherMeanLong[i, (midx * len(envParaClnIdxList) + 4):(midx * len(envParaClnIdxList) + len(envParaClnIdxList) + 4)][~valid_columns] = np.nan

                   
  def SplitPasteLatLongDate(self, latlongVar="",dateVar=""):
    str_split=np.zeros((len(self.envdata),7),object)
    for clnidx, cln in enumerate(self.header_envdata):
        if cln == latlongVar:
            str_split[:, :2] = np.array([list(map(lambda x: round(float(x), 6), entry.split(','))) for entry in self.envdata[:,clnidx]])

        if cln ==dateVar:
            split_dates = np.array([entry.split('-') for entry in self.envdata[:,clnidx]], dtype=object)

            # Fill the temporary array with the split values
            str_split[:, 3] = split_dates[:, 1]  # Month
            str_split[:, 2] = split_dates[:, 0] + '-' + split_dates[:, 1] # Year_Month
            lat_str = str_split[:, 0].astype('<U9').astype(str)
            long_str = str_split[:, 1].astype('<U9').astype(str)
            yearMonth_str = str_split[:, 2].astype('<U9').astype(str)
            str_split[:, 4] = [f"{lat},{long}-{yearMonth}" for lat, long, yearMonth in zip(lat_str, long_str,yearMonth_str)]

            # Extract year and month as integers
            years = split_dates[:, 0].astype(int)
            months = split_dates[:, 1].astype(int)
            # Add 1 to the year where the month is greater than 9
            years += (months >= self.seasonStartMonth)

            str_split[:, 5] = years.astype(str)   # Year
            str_split[:, 6] = [f"{lat},{long},{year}" for lat, long, year in zip(lat_str, long_str,str_split[:, 5])] #-??

    self.envdata=np.hstack((self.envdata,str_split))
    self.header_envdata=np.hstack((self.header_envdata,['lat','long','year_month','month','latlong_year_month','year','latlong_year']))    
    return self.envdata, self.header_envdata


def process_latlong(df): # test if faster then function above
    # Extract and process latitude and longitude in one step
    latlong_split = df['latlong'].str.extract(r'(?P<lat>-?\d+\.\d+),(?P<long>-?\d+\.\d+)').astype(float).round(6)
    
    # Recombine into 'latlong' with rounded values
    df['latlong'] = latlong_split['lat'].astype(str) + ',' + latlong_split['long'].astype(str)

    return df


def pivot_widerSoilStat(df, parameterColNames):
    # Remove not needed columns #
    keepCols = ['depth', 'lat', 'long'] + parameterColNames
    # Filter only keepCols from df and remove others #
    dfClean = df[keepCols]
    dfClean = dfClean.rename(columns={'sand_adj': 'sand',})

    # Get the list of variable names dynamically
    value_columns = [col for col in dfClean.columns if col not in ['depth', 'lat', 'long']]

    # Pivot the DataFrame to wide format using the dynamic list of value columns
    wide_df = dfClean.pivot(index=['lat', 'long'], columns='depth', values=value_columns)
    # Reset the index to make 'lat' and 'long' as regular columns
    wide_df = wide_df.reset_index()
    # Flatten the multi-level column index
    wide_df.columns = [f'{param}_{depth}' for param, depth in wide_df.columns]

    # Sort columns for better readability
    wide_df = wide_df.rename(columns={'lat_': 'lat','long_':'long'})
    wide_df = wide_df[['lat', 'long'] + sorted(wide_df.columns[2:])]

    # Remove rows with missing values for all value_columns
    value_columns = [col for col in wide_df.columns if col not in ['lat', 'long']]
    wide_dfFiltered = wide_df.dropna(subset=value_columns, how='all')

    return  wide_dfFiltered