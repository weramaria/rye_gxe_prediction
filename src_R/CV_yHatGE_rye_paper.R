# Code for generation GxE target variables yHatGE and yHatGGE presented in the following manuscript:
# "Tailoring AI and ML Models for Genotype-by-Environment Prediction Leveraging Environmental Covariates: A European Rye Example"
# Code written by:
# Wera Eckhoff, University of Hohenheim, PhD student, wera.eckhoff@gmail.com

# THIS FILE IS NOT MEANT TO BE EXECUTED
# BECAUSE THE DATASET USED IN THE PUBLICATION IS NOT FREELY AVAILABLE RIGHT NOW

# THIS FILE IS HERE TO SHOW HOW A LINEAR MIXED MODEL WAS USED TO EXTRACT GXE TARGET VARIABLES
# yHatGE AND yHatGGE IN ALL FOUR EXAMINED CROSS-VALIDATION SCHEMES #

#-----------------------------------------------------------------------------#

rm(list = ls())

script_dir <- dirname(sys.frame(1)$ofile)
project_root <- dirname(script_dir)
setwd(file.path(project_root))

library(tidyverse)
library(dplyr)
library(asreml)
source("helper_extractYhat_paper.R")
options(scipen=1000)
options(digits=10)

#-----------------------------------------------------------------------------#
# Configuration #
filename_input <- "your-phenotype-file.csv"

LOEO <- T # leave one env out
LOYO <- F # leave one year out
LOLO <- F # leave one location out
LOLOYO <- F # leave one location and one year out

outputName <- "your-yHat-output-file.csv"
output_cv_list <- "envCV.csv" # vector of env strings used for cv splits based on env cln

# Columns in final output file #
clnOI_pheno <- c("lat","long",'Country','Loc','year','env',"TrialType", 'Treatment','EntryName','GDY','Trial','physTrial',"year_NLT1","usage","Breeder", 'true_coordinate', 'station')

#------------------------------------------------------------------------------#
# Load data #
dfAll <- read.table(filename_input, sep=",", stringsAsFactors = F, header = T, fileEncoding = "UTF-8-BOM") %>%
  drop_na(GDY) %>% mutate(physTrial=paste0(env,"_",Trial))

if (LOYO){
  cvvar = c("year")
  cv_list <- dfAll %>% filter(TrialType=="VorsprungPlus") %>% distinct(year) %>% arrange(year) %>% pull(year)
}else if (LOLOYO | LOEO){
  cvvar = c("env")
  yearvar = 'year'
  cv_list <- dfAll %>% filter(TrialType=="VorsprungPlus") %>% distinct(env) %>% arrange(env) %>% pull(env)
  write.table(cv_list, pathCVList, row.names = F, col.names = F, quote = F, sep = ",")
}else if (LOLO){
  cvvar = c("Loc")
  cv_list <- dfAll %>% filter(TrialType=="VorsprungPlus") %>% distinct(Loc) %>% arrange(Loc) %>% pull(Loc)
}

df <- dfAll

################################################################################
# Beginning of loop #
################################################################################
df_coeffCV <- NULL
for (i in 1:length(cv_list)){
  cv_ele <- cv_list[i]
  print(paste0("Currently running cross-validation: ",cv_ele, ", ", i))
  
  df <- dfAll %>%
    filter(.data[[cvvar]]!=(cv_ele))
  
  if (LOLOYO){
    
    split_result <- strsplit(cv_ele, "_")[[1]]
    
    # Assign to variables
    ele1 <- split_result[1]
    ele2 <- split_result[2]
    
    df <- df %>%
      filter(Loc!=ele1) %>%
      filter(!!sym(yearvar) != ele2)
  }
  
  print(paste0("The split set has ", nrow(df), " observations."))
  noTrials <- length(unique(df$physTrial))
  print(paste0("There are ", noTrials, " trials (loc:year:TrialType) in the data set."))
  
  noEnv <- length(unique(df$env))
  print(paste0("There are ", noEnv, " env (loc:year) in the data set."))
  
  
  #--------------------------------------------------------------------------#
  # Create model #
  
  factorCols <- c('EntryName','Treatment','Loc','year','env','TrialType',
                  'physTrial','Country','station','Trial','year_NLT1')
  
  for (col in factorCols){
    df[[col]] <- as.factor(df[[col]])
  }
  
  # blup model #
  mod3 <- asreml(fixed = GDY ~ Treatment + Country, 
                 random=~ Loc
                 + year
                 + env
                 + physTrial # trial effect nested in env
                 + Loc:Treatment
                 + year:Treatment
                 + env:Treatment
                 + physTrial:Treatment
                 + EntryName
                 + Treatment:EntryName
                 + Loc:EntryName
                 + year:EntryName
                 + env:EntryName
                 + physTrial:EntryName
                 + env:Treatment:EntryName,
                 data = df, maxit=10000,
                 residual = ~units, # absorbes the highest order interaction physTrial:Treatment:EntryName
                 na.action = na.method(x='include'),
                 workspace="16gb")
  
  
  varcomp <- summary(mod3)$varcomp %>% rownames_to_column()
  
  ################################################################################
  # Create a phenotype value that is consisting out of the genotype main effect 
  # and the genotype x env interaction effects  #
  ################################################################################ 
  
  # create target variables per split #
  sumM1 <- summary(mod3, coef=T)
  dat <- as.data.frame(sumM1$coef.random[grepl('^EntryName_',rownames(sumM1$coef.random)),c(1,2),drop=F])
  
  
  dat$EntryName <- rownames(dat)
  dat$EntryName <- gsub('EntryName_','',dat$EntryName)
  head(dat)
  
  df <- dfAll %>%
    filter(.data[[cvvar]]!=(cv_ele))
  
  if (LOLOYO){
    split_result <- strsplit(cv_ele, "_")[[1]]
    
    # Assign to variables
    ele1 <- split_result[1]
    ele2 <- split_result[2]
    
    df <- df %>%
      filter(Loc!=ele1) %>%
      filter(!!sym(yearvar) != ele2)
  }
  

  pheno <- unique(df[,clnOI_pheno])
  dim(pheno)
  
  pheno$Intercept <- sumM1$coef.fixed['(Intercept)',1]
  
  pheno <- merge(pheno, dat, all.x=T)
  colnames(pheno)[colnames(pheno) == "solution"] <- "G"
  
  ################################################################################
  ################################################################################
  
  coeffsList <- c( "coef.fixed", "coef.random")
  dat2 <- NULL
  for (coeff in  coeffsList){
    # Exclude rows that have 'EntryName_' at the beginning and no additional underscores
    temp <- as.data.frame(sumM1[[coeff]][!grepl('^EntryName_', rownames(sumM1[[coeff]])), c(1,2), drop = F])
    error_col <- grep("error", names(temp))
    names(temp)[error_col] <- "se"
    
    # Filter rows that contain EntryName pattern #
    temp <- temp[grepl('EntryName_', rownames(temp)), c(1,2), drop = F]
    
    # Extract the effect
    temp = create_effectName(temp) # to slow 
    
    # Use effect col to create col for all unique base effects #
    # Extract EntryName
    temp$EntryName <- str_extract(rownames(temp), "(?<=:EntryName_).*$")
    dat2 <- rbind(dat2,temp)
  } 
  
  # Create effects tables #
  effect_tables <- create_effectsTables(dat2)
  # Merge those to phenotypic data #
  yHat <- merge_effect_tables(pheno,effect_tables)
  
  ################################################################################
  
  # Create yHat (rowSums) of interest #
  cols_yHatG <- c("G") # genotype main effect
  cols_yHatGL <- c("L:E","T:E")
  cols_yHatGY <- c("Y:E","E:E","E:T:E")
  cols_yHatGE <- c(cols_yHatGL, cols_yHatGY)
  cols_yHatGGE <- c(cols_yHatG, cols_yHatGE)
  
  # Create a named list
  cols_list <- list(cols_yHatGL = cols_yHatGL,
                    cols_yHatGY = cols_yHatGY,
                    cols_yHatGE = cols_yHatGE, # GxE target variable
                    cols_yHatGGE = cols_yHatGGE) # G + GxE target variable
  
  new_cols <- c()
  for (c in 1:length(cols_list)){
    cols_yHat <- cols_list[[c]]
    name_yHat <- names(cols_list[c]) 
    outputList <- create_yHat(yHat, cols_yHat, name_yHat)
    yHat <- outputList$merged_data
    new_cols <- c(new_cols, outputList$add_cols)
  }
  
  
  # Correlations #
  #write.table(pheno_merged, filename, sep="\t",row.names = F, quote = F,na="")
  colOI <- clnOI_pheno
  colOIyHat <- c("Intercept","yHatG"="G",new_cols)
  
  yHat <- yHat %>%
    select(all_of(c(colOI,colOIyHat))) %>%
    drop_na(yHatG)
  
  dim(yHat)
  
  yHat_main <- yHat %>% left_join(dat)

  # Check if there is a single main effect for each EntryName #
  singleyHatG_check <- yHat_main %>% distinct(EntryName,yHatG)
  
  if (length(unique(singleyHatG_check$EntryName)) != length(singleyHatG_check$EntryName)){
    print("yHatG is not unique. Check data!")
  }
  
  rm_cln = c("physTrial")
  
  yHat_main <- yHat_main %>% select(!all_of(rm_cln)) %>% 
    mutate(varCV=cv_ele) %>% relocate(varCV) %>%
    mutate(lat = sprintf("%.10f", lat), long = sprintf("%.10f", long))
  
  # Check if it's the first iteration
  if (i == 1) {
    # Write the first dataset with header
    write.table(yHat_main, outputName, row.names = FALSE,quote = FALSE,na="",fileEncoding="latin1",sep = ",")
  } else {
    # Append the dataset without the header
    write.table(yHat_main, file = outputName, append = TRUE, row.names = FALSE, 
                quote = FALSE, na = "", fileEncoding = "latin1", col.names = FALSE, sep = ",")
  }
}

# END #
