# Genotype-by-Environment Prediction for Rye

This repository contains the code for the methodology presented in the manuscript:

**"Tailoring AI and ML Models for Genotype-by-Environment Prediction Leveraging Environmental Covariates: A European Rye Example"**

Authors:
Wera Eckhoff, Florence Parat, Gennady Bracho-Mujica, Clemens Flamm, Daniela Bustos-Korts, Hans-Peter Piepho

Code written by:
Wera Eckhoff, University of Hohenheim

## Important Disclaimer

**This code is not meant to be executed as-is.** The input dataset used in this publication is currently not publicly available. However, this code serves as a comprehensive template for reproducing the methodology described in the publication with other datasets. Users can adapt the code to their own genotype-by-environment (GxE) prediction datasets.

## Repository Structure

The repository is organized into two independent source folders, one for methodology developed in R and another containing the methodology developed in Python.

### `src_R/` - R Source Code

Contains R scripts for generating GxE target variables using linear mixed models (LMMs) and running cross-valciation of the environmental kinship-based linear mixed model (E-BLUP) adoped from Jarquin et al. 2014 implemented in BGLR.

- **`CV_yHatGE_rye_paper.R`**: Main script for extracting GxE target variables (yHatGE and yHatGGE) using the `asreml` package across four cross-validation schemes:

  - LOEO (Leave-One-Environment-Out)
  - LOYO (Leave-One-Year-Out)
  - LOLO (Leave-One-Location-Out)
  - LOLOYO (Leave-One-Location-and-Year-Out)
- **`helper_extractYhat_paper.R`**: Helper functions for extracting predicted values from mixed models
- **`EGBLUP_yieldPred_paper.R`**: E-BLUP model cross-validation using BGLR package

**Note:** The R scripts operate independently from the Python code.

### `src_py/` - Python Source Code

Contains the main machine learning code for GxE prediction using environmental covariates:

#### Core Modules

- **`src/main.py`**: Main entry point for the prediction pipeline

#### Configuration Management (`src/initHandler/`)

- **`config_pipeline.py`**: Main configuration class for pipeline parameters
- **`configHandler.py`**: Configuration file handler
- **`objectsHandler.py`**: Data object initialization and management
- **`interface_loop.py`**: Cross-validation loop interface
- **`output_layout.py`**: Output formatting and structure
- **`resultsHandler.py`**: Results aggregation and storage
- **`trainingLog.py`**: Training progress logging
- **`RecursiveNamespace.py`**: Recursive namespace for nested configurations

### Configuration Files (`src_py/configfiles/`)

YAML configuration files used by `main.py` to define pipeline parameters for different cross-validation scenarios and target variables:

- **LOEO** (Leave-One-Environment-Out): `*_LOEO_*.yaml`
- **LOYO** (Leave-One-Year-Out): `*_LOYO_*.yaml`
- **LOLO** (Leave-One-Location-Out): `*_LOLO_*.yaml`
- **LOLOYO** (Leave-One-Location-and-Year-Out): `*_LOLOYO_*.yaml`

Each configuration supports different target variables:

- **GDY**: Grain dry yield (raw phenotype)
- **GDY_msed**: Grain dry yield with mean-squared error of a difference as loss function
- **yHatGE**: GxE interaction effect estimate
- **yHatGGE**: Genotype main effect + GxE interaction effect estimate

#### Input Data Assembly (`src/inputdataset_assembly/`)

- **`main_inputdata_assembly.py`**: Main assembly pipeline for input datasets
- **`main_valdata_optimization.py`**: Validation data optimization
- **`pcoa_clustering.py`**: Principal coordinate analysis for environment clustering
- **`run_fixed_valdata.py`**: Fixed validation set creation
- **`base/`**: Base classes for data assembly
- **`configs_inputdata_assembly/`**: Configuration files for data assembly
- **`helper/`**: Helper functions for data assembly

#### Data Preprocessing (`src/base/`)

- **`data_preproc_static.py`**: Static data preprocessing including one-hot encoding, Z-transformation, and feature engineering
- **`data_preproc_dynamic.py`**: Dynamic data preprocessing for temporal features
- **`model_train.py`**: Model training orchestration
- **`model_test.py`**: Model evaluation and testing
- **`train_subprocess_wrapper.py`**: Wrapper for parallel training processes

#### Model Implementations (`src/base_models/`)

- **`abstract_model_defs.py`**: Abstract base classes for model definitions
- **`model_classes_regression.py`**: Regression model implementations (Neural Networks, XGBoost, LightGBM)
- **`helper_model_NN.py`**: Neural network architecture helpers
- **`helper_optuna.py`**: Hyperparameter optimization using Optuna
- **`custom_loss_ml.py`**: Custom loss functions for ML models
- **`custom_loss_tf.py`**: Custom loss functions for TensorFlow/Keras
- **`helper_costumnCallbacks.py`**: Custom Keras callbacks
- **`cfg_hyperparam/`**: Hyperparameter configuration files

#### Results Processing (`src/results_assembly/`)

- **`multioutput_compiler.py`**: Compiles predictions from multiple model outputs
- **`attach_dOrg.py`**: Attaches original data to results
- **`get_grouped_CV_metrics.py`**: Calculates cross-validation metrics with grouping

#### Utilities (`src/utils/`)

- **`utils.py`**: General utility functions for data manipulation
- **`helper_preproc.py`**: Preprocessing helper functions
- **`jsonhelper.py`**: JSON serialization helpers for numpy arrays

### Dependencies

- **`src_py/requirements.txt`**: Python package dependencies including:
  - Machine learning: TensorFlow/Keras, XGBoost, LightGBM, scikit-learn
  - Data processing: NumPy, Pandas, SciPy
  - Optimization: Optuna
  - Utilities: PyYAML, tqdm
