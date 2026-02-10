# Code for E-BLUP model adapted from Jarquin et al. 2014 and used in the following manuscript:
# "Tailoring AI and ML Models for Genotype-by-Environment Prediction Leveraging Environmental Covariates: A European Rye Example"
# Code written by:
# Wera Eckhoff, University of Hohenheim, PhD student, wera.eckhoff@gmail.com

# THIS FILE IS NOT MEANT TO BE EXECUTED
# BECAUSE THE DATASET USED IN THE PUBLICATION IS NOT FREELY AVAILABLE RIGHT NOW

# THIS FILE IS HERE TO SHOW HOW AN E-BLUP MODEL WAS IMPLEMENTED IN BGLR AND RUN IN CROSS-VALIDATION #

# Rye yield prediction using BGRL #

rm(list=ls())
options(scipen=1000)

# Loading packages
library(tidyverse)
library(tibble)
library(BGLR)
library(dplyr)
library(tidyr)
library(reshape)
library(ggplot2)
library(EMMREML)
library(pls)
library(lme4)

# Set working dir #
setwd(dirname(rstudioapi::getActiveDocumentContext()$path))

# General configs #
inputFile <- "your_pheno+env_data_file.csv" # data input file (containing pheno and environmental data)
pathCVList <- "envCV.csv" # vector of env strings used for cv splits based on env cln, created in CV_yHatGE_rye_paper.R

# Select cross-validation scheme #
LOEO = F
LOLO = F
LOYO = T
LOLOYO = F

nameGenoCol <- "EntryName"
nameLocCol <- "Loc"
nameEnvCol <- "physTrial"
nameTargetCol <- "GDY"
nameTreatmentCol <- "Treatment"
nameYearCol <- "year"
nameCountryCol <- "Country"
nameAgeCol <- "year_NLT1"
startIdxEnv <- 48

# Load the data #
outputName <- "../results_bin/BGLR_2024_LOEO/rye13_24_monthly_LOLO.csv" # output file of predictions

#-----------------------------------------------------------------------------#
# FUNCTIONS #
# create_env_kinship 
#' @description
#' `create_env_kinship` returns the environmental covariances between environments using linear env kinships
#' 
#' @details
#' This function returns the linear covariance matrix between environments based on Jarquin et al. (2014).
#' Environmental variables with any missing data or without variance will be dropped.
#' 
#' @param W Environmental indicators matrix with first column with environment ID and all other columns are env variables
#' @param tol Tolerance value for the variation of variables. Variables with sd < tol will be dropped 
#' @param weights Weight vector for environmental variables. Default is equal weights.
create_env_kinship <- function(W, tol=1e-5, weights=NULL){
  # Add the name of environments as rownames
  rownames(W) <- W[[1]]
  W[[1]] <- NULL
  
  # Quality control for environmental kinships
  # Remove variables with any missing data
  W <- W[,colSums(is.na(W)) == 0]
  # Remove variables without variance
  sdVar <- apply(W, 2, sd)
  W <- W[,sdVar > tol]
  
  # Apply weights if provided
  if(is.null(weights)){
    weights <- rep(1, ncol(W))
  }
  Wmat <- scale(W) * weights
  
  # Linear kinship - Jarquin et al. Theor Appl Genet 127, 595-607 (2014). https://doi.org/10.1007/s00122-013-2243-1
  WWl <- tcrossprod(Wmat)
  envK <- WWl/(sum(diag(WWl))/nrow(WWl))
  
  # Check if matrix is positive definite
  pd <- eigen(envK)
  if(any(pd$values < 1e-8)) envK <- envK + diag(1e-6, nrow(envK))
  
  return(envK)
}

data <- read.table(inputFile, sep=",", header = T, stringsAsFactors = F) %>%
  mutate(physTrial=paste0(env,"_",Trial)) %>% 
  relocate(all_of(nameEnvCol))

if (LOYO){
  cvvar <- c("year")
  cv_list <- c(2016,2017,2018,2019,2020,2021,2022,2023,2024)
}else if (LOLOYO | LOEO){
  cvvar = c("env")
  cv_list = read.table(pathCVList, sep=",", stringsAsFactors = F, header = T, fileEncoding = "UTF-8-BOM")
  cv_list = rev(unique(cv_list$envCV))
}else if (LOLO){
  cvvar = c("Loc")
  cv_list = read.table(pathCVList, sep=",", stringsAsFactors = F, header = T, fileEncoding = "UTF-8-BOM") %>%
    mutate(Loc = sapply(str_split(envCV, "_"), `[`, 1))
  cv_list <- unique(cv_list[[cvvar]])
}

dataP <- data %>% select(c(all_of(cvvar),all_of(nameEnvCol),all_of(nameLocCol),all_of(nameGenoCol),all_of(nameTargetCol),all_of(nameYearCol),Treatment,Country,env,Trial,TrialType,year_NLT1,usage))
dataP <- dataP[order(dataP[[nameEnvCol]], dataP[[nameGenoCol]], decreasing = F),] # reordering of data by env and by genotype within envs

dataE <- data %>% select(c(all_of(nameEnvCol),startIdxEnv:length(colnames(data)))) %>% distinct()
dataE <- dataE[order(dataE[[nameEnvCol]], decreasing = F),]

Wmat <- dataE
rownames(Wmat) <- Wmat[[nameEnvCol]]
Wmat[[nameEnvCol]] <- NULL

# Specifications of BGLR model
# number of iterations
nIter <- 2500
burnIn <- 500 # burnin period
set.seed(12345)
thin = 5

# save folder for iteration outputs
exdir <- TRUE
while(exdir){
  seed <- sample(1:500000000, 1)
  curPath <- paste0('../results_bin/temp_',seed,'/')
  exdir <- dir.exists(curPath)
}
dir.create(curPath)
rm(exdir)


######################################
# Create year incidence matrix #
######################################
dataP[[nameYearCol]] <- as.factor(dataP[[nameYearCol]])
Zy <- model.matrix(~0 + dataP[[nameYearCol]], data = dataP)
colnames(Zy) <- gsub("dataP\\[\\[nameYearCol\\]\\]",'',colnames(Zy)) 

d<-colSums(Zy)
V<-Zy
for(i in 1:ncol(Zy)){ V[,i]<-V[,i]/sqrt(d[i]) } # scaling, for giving each level equal weight
EVD.y <- list(vectors=V,values=d) # now has the same format as the list() produced by eigen() function

######################################
# Create treatment incidence matrix #
######################################
dataP[[nameTreatmentCol]] <- as.factor(dataP[[nameTreatmentCol]])
Zt <- model.matrix(~0 + dataP[[nameTreatmentCol]], data = dataP)
colnames(Zt) <- gsub("dataP\\[\\[nameTreatmentCol\\]\\]",'',colnames(Zt))

d<-colSums(Zt)
V<-Zt
for(i in 1:ncol(Zt)){ V[,i]<-V[,i]/sqrt(d[i]) }
EVD.t <- list(vectors=V,values=d) # now has the same format as the list() produced by eigen() function

######################################
# Create Country incidence matrix #
######################################
dataP[[nameCountryCol]] <- as.factor(dataP[[nameCountryCol]])
Zc <- model.matrix(~0 + dataP[[nameCountryCol]], data = dataP)
colnames(Zc) <- gsub("dataP\\[\\[nameCountryCol\\]\\]",'',colnames(Zc))

d<-colSums(Zc) 
V<-Zc
for(i in 1:ncol(Zc)){ V[,i]<-V[,i]/sqrt(d[i]) } 
EVD.c <- list(vectors=V,values=d) # now has the same format as the list() produced by eigen() function

######################################
# Create age incidence matrix #
######################################
dataP[[nameAgeCol]] <- as.factor(dataP[[nameAgeCol]])
Za <- model.matrix(~0 + dataP[[nameAgeCol]], data = dataP)
colnames(Za) <- gsub("dataP\\[\\[nameAgeCol\\]\\]",'',colnames(Za))

######################################
# Create g genotype incidence matrix #
######################################

dataP[[nameGenoCol]] <- as.factor(dataP[[nameGenoCol]])
Zg <- model.matrix(~0 + dataP[[nameGenoCol]], data = dataP)
colnames(Zg) <- gsub("dataP\\[\\[nameGenoCol\\]\\]",'',colnames(Zg))

d<-colSums(Zg)
V<-Zg
for(i in 1:ncol(Zg)){ V[,i]<-V[,i]/sqrt(d[i]) } 
EVD.g <- list(vectors=V,values=d) # now has the same format as the list() produced by eigen() function
G_g <- tcrossprod(Zg)
dim(G_g)

################################
# Create env incidence matrix #
################################

dataP[[nameEnvCol]] <- as.factor(dataP[[nameEnvCol]])
Ze <- model.matrix(~0 + dataP[[nameEnvCol]], data = dataP)
colnames(Ze) <- gsub("dataP\\[\\[nameEnvCol\\]\\]",'',colnames(Ze))

d<-colSums(Ze)
V<-Ze
for(i in 1:ncol(Ze)){ V[,i]<-V[,i]/sqrt(d[i]) } 
EVD.E <- list(vectors=V,values=d) # now has the same format as the list() produced by eigen() function

#########################################    
# Create environmental kinship matrix   #
#########################################

ERM_lin <- create_env_kinship(dataE) # Note: dataE must be a data.frame, not a tbl_df
dim(ERM_lin)
image(ERM_lin)
write.table(ERM_lin, '../data/envKinship/ERM_linear_kernel.csv', sep = ',',row.names = T, col.names = T, quote=F)
ERM_lin <- as.matrix(ERM_lin) 

# E kinship #
E_K <- Ze %*% tcrossprod(ERM_lin[colnames(Ze),colnames(Ze)], Ze) # RAM intensive (43 GB)
dim(E_K)

save(E_K, file="E_K_24.RData")

EVD_E=eigen(E_K) # very slow (6 h, RAM int)
save(EVD_E, file="EVD_E_24.RData")

#############################
# Create gxE kinship matrix #
#############################
gE_K <- G_g * E_K
EVD_gE=eigen(gE_K) # very slow 27h, high RAM fluctations

save(EVD_gE, file="EVD_gE_24.RData")

# Setup ETA #
ETA1 <- list()
ETA1[[1]]<-list(X=Zt,model="FIXED")
ETA1[[2]]<-list(X=Zc,model="FIXED")
ETA1[[3]]<-list(X=Za,model="FIXED")
ETA1[[4]]<-list(V=EVD.g$vectors,d=EVD.g$values,model='RKHS')
ETA1[[5]]<-list(V=EVD_E$vectors, d=EVD_E$values,model="RKHS") # E kinship kernel
ETA1[[6]]<-list(V=EVD_gE$vectors, d=EVD_gE$values,model="RKHS") # Hadamard product 

ETA <- ETA1

#############################
# train test loop #
############################

for (e in 1:length(cv_list)){
  curEnv <- cv_list[e]
  curPSa <- dataP[[cvvar]] == curEnv #True if obs from prediction set
  
  if (LOLOYO){
    split_result <- strsplit(curEnv, "_")[[1]]
    # Assign to variables
    ele1 <- split_result[1]
    ele2 <- split_result[2]
    curPSa <- (dataP[[nameLocCol]] == ele1) | (dataP[[nameYearCol]] == as.integer(ele2))
  }
  
  dataPcur <- dataP
  yObs_all <- dataPcur[[nameTargetCol]]
  dataPcur$yNA <- dataPcur[[nameTargetCol]]
  dataPcur$yNA[curPSa] <- NA # all entries from prediction set are deleted from training set
  
  cat('\n\n\nCurrent env to be predicted:', curEnv,'\n')
  cat('Originally missing data:', sum(is.na(dataPcur[[nameTargetCol]])), '| missing + PS: ',sum(is.na(dataPcur$yNA)),'\n')
  cat('Size of PS:', sum(is.na(dataPcur$yNA)) - sum(is.na(dataPcur[[nameTargetCol]])),'\n\n\n')
  
  yNA <- dataPcur$yNA
  
  t0 = Sys.time()
  mod <- BGLR(y=yNA, nIter=nIter, burnIn=burnIn, thin=thin, ETA=ETA, saveAt = curPath, verbose = F)
  t1 = Sys.time()
  rtime <- t1 - t0
  print(rtime)
  
  temp.yHat_mod <- dataPcur[curPSa,] # filtering prediction set
  temp.yHat_mod$yHat <- mod$yHat[curPSa]
  temp.yHat_mod$rgg <- cor(yObs_all[curPSa], mod$yHat[curPSa])
  temp.yHat_mod$VG <- mod$ETA$G$varB
  temp.yHat_mod$VE <- mod$ETA$E$varB
  temp.yHat_mod$VGE <- mod$ETA$GE$varB
  temp.yHat_mod$sizeTS <- sum(!is.na(dataPcur$yNA))
  temp.yHat_mod$sizePS <- sum(is.na(dataPcur$yNA))-sum(is.na(dataPcur[[nameTargetCol]]))
  temp.yHat_mod$Run <- 1
  temp.yHat_mod$splitVar <- curEnv
  
  # Check if it's the first iteration
  if (e == 1) {
    # Write the first dataset with header
    write.table(temp.yHat_mod, outputName, row.names = FALSE,quote = FALSE,na="",fileEncoding="latin1",sep = ",")
  } else {
    # Append the dataset without the header
    write.table(temp.yHat_mod, file = outputName, append = TRUE, row.names = FALSE, 
                quote = FALSE, na = "", fileEncoding = "latin1", col.names = FALSE, sep = ",")
  }
  print(paste0(curEnv," acc:  ",cor(temp.yHat_mod[nameTargetCol],temp.yHat_mod$yHat)))
}

#### END ####
