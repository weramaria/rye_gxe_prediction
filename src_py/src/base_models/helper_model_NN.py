import tensorflow as tf
import keras
from tensorflow.keras import layers, regularizers
from scikeras.wrappers import KerasRegressor
from tensorflow.python.ops import math_ops
import numpy as np

from base_models.cfg_hyperparam.cfg_interface_regression import NNModel as NNParamSet


class NN_architecture:
    def __init__(self, nFeatureCols, quantile_reg:bool = False, quantile:float=0.05):
        self.nFeatureCols = nFeatureCols

    # Create new model instance #
    def create_NNmodel(self, hyperparams: NNParamSet): 
        model = tf.keras.Sequential()
        model.add(tf.keras.Input(shape=(self.nFeatureCols,))) 
        model.add(tf.keras.layers.Dense(hyperparams.n_neurons_layer_1, activation='relu',kernel_regularizer=regularizers.l2(hyperparams.l2_reg1)))
        model.add(tf.keras.layers.Dropout(hyperparams.dropout_rate_1))
        model.add(tf.keras.layers.Dense(hyperparams.n_neurons_layer_2,  activation='relu',kernel_regularizer=regularizers.l2(hyperparams.l2_reg1)))
        model.add(tf.keras.layers.Dropout(hyperparams.dropout_rate_2))
        model.add(tf.keras.layers.Dense(hyperparams.n_neurons_layer_3,  activation='relu',kernel_regularizer=regularizers.l2(hyperparams.l2_reg2)))
        model.add(tf.keras.layers.Dense(hyperparams.n_neurons_layer_4,  activation='relu',kernel_regularizer=regularizers.l2(hyperparams.l2_reg2)))
        model.add(tf.keras.layers.Dense(hyperparams.n_neurons_layer_5,  activation='relu',kernel_regularizer=regularizers.l2(hyperparams.l2_reg2)))
        model.add(tf.keras.layers.Dense( 1, activation='linear'))

        return model






