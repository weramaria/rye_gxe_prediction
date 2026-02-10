from abc import ABC, abstractmethod
import threading
import xgboost
from xgboost import XGBRegressor
import lightgbm as lgb
import numpy as np
import pandas as pd
import os
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
from collections import Counter

# Tensorflow and tf.keras
import tensorflow as tf
from tensorflow.keras import layers, regularizers
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout, Activation, MaxPooling1D

# GPU memory growth setup
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

from base_models.abstract_model_defs import AbstractModelTemplate
from base_models import helper_costumnCallbacks
from base_models.helper_model_NN import NN_architecture
from base_models import helper_optuna
from base_models.helper_model_NN import PinballLoss
import base_models.custom_loss_tf as cl
import base_models.custom_loss_ml as cml
from initHandler.config_pipeline import config_pipeline

from base_models.cfg_hyperparam.cfg_interface_regression import XGBoostModel as XGBoostParamSet
from base_models.cfg_hyperparam.cfg_interface_regression import LightGBMModel as LightGBMParamSet
from base_models.cfg_hyperparam.cfg_interface_regression import NNModel as NNParamSet


class XGBoostModel(AbstractModelTemplate):
    def train_model(self, model_name, runIdx, hyperparams: XGBoostParamSet, arrs: dict):
        # Combine training and validation data
        X_train = np.vstack((arrs["arrTrain_in"], arrs["arrVal_in"]))
        y_train = np.vstack((arrs["arrTrain_out"], arrs["arrVal_out"])).flatten()
        # Create XGBoost DMatrix and store grouping in `base_margin`
        dtrain = xgboost.DMatrix(X_train, label=y_train)

        # Get grouping information and ensure proper formatting
        grouping = np.hstack((arrs["arrTrain_grouping"], arrs["arrVal_grouping"])).flatten()
    
        xgb_params = {
            'verbosity': 0,
            'eval_metric': 'rmse',
            'lambda': hyperparams.lam,
            'alpha': hyperparams.alpha,
            'max_depth': hyperparams.max_depth,
            'eta': hyperparams.eta,
            'subsample': hyperparams.subsample,
            'colsample_bytree': hyperparams.colsample_bytree
        }
        if hyperparams.loss_function == "msed":
            obj_fn = cml.create_groupwise_msed(grouping)
            xgb_params.pop("objective", None)
        elif hyperparams.loss_function == "mse":
            obj_fn = None
            xgb_params["objective"] = "reg:squarederror"
        else:
            raise ValueError(f"Unknown loss_function: {hyperparams.loss_function}")

        xgb_model = xgboost.train(xgb_params, dtrain, num_boost_round=100, obj=obj_fn)
        
        self.save_model(xgb_model, model_name, runIdx)


    def get_study_objective(self, model_name, runIdx, arrs: dict):
        return self.objective_factoryXGB(arrs["arrTrain_in"], arrs["arrTrain_out"], arrs["arrTrain_grouping"], arrs["arrVal_in"], arrs["arrVal_out"], arrs["arrVal_grouping"], model_name)


    @staticmethod
    def objective_factoryXGB(arrTrain_in, arrTrain_out, arrTrain_grouping,
                            arrVal_in, arrVal_out, arrVal_grouping,
                            modname, loss_function: str = "msed"):
        def objective(trial):
            # Define base params
            param = {
                'verbosity': 0,
                'booster': 'gbtree',
                'lambda': trial.suggest_loguniform('lambda', 1e-8, 10.0),
                'alpha': trial.suggest_loguniform('alpha', 1e-8, 10.0),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'eta': trial.suggest_loguniform('eta', 0.01, 0.3),
                'subsample': trial.suggest_uniform('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_uniform('colsample_bytree', 0.5, 1.0)
            }

            num_boost_round = trial.suggest_int('num_boost_round', 50, 5000)

            # Prepare DMatrix
            dtrain = xgboost.DMatrix(arrTrain_in, label=arrTrain_out)
            dvalid = xgboost.DMatrix(arrVal_in, label=arrVal_out)

            # Select loss function
            if loss_function == "msed":
                custom_obj = cml.create_groupwise_msed(arrTrain_grouping)
                param.pop("objective", None)  # don't use built-in loss
            elif loss_function == "mse":
                custom_obj = None
                param["objective"] = "reg:squarederror"
            else:
                raise ValueError(f"Unsupported loss_function: {loss_function}")

            # Train the model
            evals_result = {}
            bst = xgboost.train(
                param,
                dtrain,
                num_boost_round=num_boost_round,
                evals=[(dvalid, 'validation')],
                early_stopping_rounds=10,
                evals_result=evals_result,
                verbose_eval=False,
                obj=custom_obj
            )

            # Predict on validation
            preds = bst.predict(dvalid, iteration_range=(0, bst.best_iteration + 1))

            # Evaluate
            if loss_function == "msed":
                score = cml.compute_groupwise_msed(preds, arrVal_out.flatten(), arrVal_grouping)
            else:
                score = np.mean((preds - arrVal_out.flatten()) ** 2)

            return score  # Optuna minimizes this

        return objective


class LightGBMModel(AbstractModelTemplate):
    def train_model(self, model_name: str, runIdx: int, hyperparams: LightGBMParamSet, arrs: dict):
        """ Train LightGBM model using custom group-wise MSED loss. """

        # Define dataset
        X_train = np.vstack((arrs["arrTrain_in"], arrs["arrVal_in"]))
        y_train = np.vstack((arrs["arrTrain_out"], arrs["arrVal_out"]))

        # Separate grouping information
        grouping = np.hstack((arrs["arrTrain_grouping"], arrs["arrVal_grouping"])).flatten()

        # Define LightGBM dataset
        dtrain = lgb.Dataset(X_train, label=y_train)

        # Define hyperparameters
        params = {
            'metric': 'rmse',  # LightGBM requires a built-in metric
            'verbosity': -1,
            'boosting_type': 'gbdt',
            'lambda_l1': hyperparams.lambda_l1,
            'lambda_l2': hyperparams.lambda_l2,
            'num_leaves': hyperparams.num_leaves,
            'feature_fraction': hyperparams.feature_fraction,
            'bagging_fraction': hyperparams.bagging_fraction,
            'bagging_freq': hyperparams.bagging_freq,
            'min_child_samples': hyperparams.min_child_samples,
            'max_depth': hyperparams.max_depth,
            'learning_rate': hyperparams.learning_rate,
            'min_data_in_leaf': hyperparams.min_data_in_leaf
        }

        if hyperparams.loss_function == "msed":
            groupwise_msed_func = cml.create_groupwise_msed(grouping)
            params["objective"] = groupwise_msed_func
        elif hyperparams.loss_function == "mse":
            params["objective"] = "regression"
        else:
            raise ValueError(f"Unknown loss_function: {hyperparams.loss_function}")
        
        # Train LightGBM model with custom loss
        lgb_model = lgb.train(params, dtrain, num_boost_round=hyperparams.num_boost_round)

        self.save_model(lgb_model, model_name, runIdx)

    def get_study_objective(self, model_name, runIdx, arrs: dict):
        """ Return the Optuna objective function for LightGBM. """
        return self.objective_factoryLightGBM(arrs["arrTrain_in"], arrs["arrTrain_out"],
                                              arrs["arrTrain_grouping"],
                                              arrs["arrVal_in"], arrs["arrVal_out"],
                                              arrs["arrVal_grouping"],
                                              model_name)

    @staticmethod
    def objective_factoryLightGBM(arrTrain_in, arrTrain_out, arrTrain_grouping,
                                  arrVal_in, arrVal_out, arrVal_grouping, model_name,loss_function: str = "msed"):
        """ Optuna objective function for minimizing the custom group-wise MSED loss in LightGBM. """

        def objective(trial):
            # Set LightGBM parameters dynamically based on the loss function
            if loss_function == "msed":
                objective_fn = cml.create_groupwise_msed(arrTrain_grouping)
            elif loss_function == "mse":
                objective_fn = "regression"
            else:
                raise ValueError(f"Unsupported loss_function: {loss_function}")

            param = {
                'objective': objective_fn,
                'metric': 'rmse',
                'verbose': -1,
                'boosting_type': 'gbdt',
                'lambda_l1': trial.suggest_loguniform('lambda_l1', 1e-8, 10.0),
                'lambda_l2': trial.suggest_loguniform('lambda_l2', 1e-8, 10.0),
                'num_leaves': trial.suggest_int('num_leaves', 2, 256),
                'feature_fraction': trial.suggest_uniform('feature_fraction', 0.6, 1.0),
                'bagging_fraction': trial.suggest_uniform('bagging_fraction', 0.4, 1.0),
                'bagging_freq': trial.suggest_int('bagging_freq', 1, 7),
                'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
                'max_depth': trial.suggest_int('max_depth', 4, 16),
                'learning_rate': trial.suggest_loguniform('learning_rate', 0.001, 0.1),
                'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 20, 300)
            }
            num_boost_round = trial.suggest_int('num_boost_round', 20, 2000)

            # Prepare datasets
            dtrain = lgb.Dataset(arrTrain_in, label=arrTrain_out)
            dvalid = lgb.Dataset(arrVal_in, label=arrVal_out)

            # Train the model
            gbm = lgb.train(param, dtrain, num_boost_round=num_boost_round,
                            valid_sets=[dvalid],
                            callbacks=[lgb.early_stopping(stopping_rounds=30)])

            # Evaluate performance
            preds = gbm.predict(arrVal_in)

            if loss_function == "msed":
                msed_value = cml.compute_groupwise_msed(preds, arrVal_out.flatten(), arrVal_grouping)
                return msed_value
            else:
                mse_value = np.mean((preds - arrVal_out.flatten()) ** 2)
                return mse_value

        return objective



class NNModel(AbstractModelTemplate):
    def __init__(self, cfHandler: config_pipeline, quantile_reg: bool = False, quantile: float = 0.05):
        super().__init__(cfHandler)  # ✅ inherits all shared fields
        self.quantile_reg = quantile_reg
        self.quantile = quantile
        self.model = None  # Optional: override if needed
        self.scaleValLoss = True
    
    def train_model(self, model_name: str, runIdx: int, hyperparams: NNParamSet, arrs: dict):
        modelCreator = NN_architecture(nFeatureCols=arrs["arrTrain_in"].shape[1],
                                       quantile_reg=self.quantile_reg,
                                       quantile=self.quantile)
        nn_model = self.train_NNmodel(model_name, modelCreator, hyperparams,
                                      arrs["exVarTest"], arrs["arrTrain_in"], arrs["arrTrain_out"],
                                      arrs["arrTrain_grouping"], arrs["arrVal_in"], arrs["arrVal_out"],
                                      arrs["arrVal_grouping"], runIdx)
        self.save_model(nn_model, model_name, runIdx)


    def train_NNmodel(self, model_name, modelCreator: NN_architecture, hyperparams: NNParamSet, exVarTest,
                      arrTrain_in, arrTrain_out, arrTrain_grouping,
                      arrVal_in, arrVal_out, arrVal_grouping, seed=None):
        
        def grouped_batch(dataset, group_ids, approx_batch_size):
            """Group-aware batching with multiple groups per batch (approximate batch_size)."""
            _, counts = np.unique(group_ids, return_counts=True)
            max_group_size = int(counts.max()*1.1)
            # Add group_ids to dataset
            print(group_ids.dtype, group_ids.shape)
            dataset = tf.data.Dataset.from_tensor_slices((dataset[0], dataset[1], group_ids))

            def key_func(x, y, g):
                return tf.cast(g, tf.int64)  # grouping key

            def reduce_func(key, ds):
                return ds.batch(max_group_size) # get all samples of the group at once

            # Step 1: Form a dataset of complete groups
            dataset = dataset.group_by_window(
                key_func=key_func,
                reduce_func=reduce_func,
                window_size=tf.constant(max_group_size, dtype=tf.int64)  # safely larger than any group
            )

            # Step 2: Flatten groups into individual samples again
            dataset = dataset.flat_map(
                lambda x, y, g: tf.data.Dataset.from_tensor_slices((x, y, g))
            )

            # Step 3: Now batch into approx_batch_size chunks
            dataset = dataset.batch(approx_batch_size)

            return dataset

        def get_loss_fn(loss_type, grouping=None):
            if loss_type == "msed":
                def loss_fn(y_true, y_pred, grouping_ids):
                    return cl.custom_msed_loss_grpAvg(y_true, y_pred, grouping_ids)
                return loss_fn
            elif loss_type == "mse":
                base_loss = tf.keras.losses.MeanSquaredError()
                def loss_fn(y_true, y_pred, _grouping_unused=None):
                    return base_loss(y_true, y_pred)
                return loss_fn
            else:
                raise ValueError(f"Unsupported loss function: {loss_type}")
            
        tf.random.set_seed(seed)
        self.model = modelCreator.create_NNmodel(hyperparams)
        optimizer = tf.keras.optimizers.Adam(learning_rate=hyperparams.learning_rate)

        checkpoint_filepath = self.dom.checkpoint_dir + self.cfHandler.filenameDir + self.cfHandler.outputname + '/' + model_name
        os.makedirs(os.path.dirname(checkpoint_filepath), exist_ok=True)

        model_checkpoint_callback = helper_costumnCallbacks.CustomModelCheckpoint(
            filepath=checkpoint_filepath,
            save_weights_only=True,
            verbose=1,
            factor=0.5)

        early_stopping_callback = EarlyStopping(monitor='val_loss', patience=30, verbose=1, restore_best_weights=True)
        callbacks = [model_checkpoint_callback, early_stopping_callback] if self.cfHandler.models.NNModel.callback else []

        train_dataset = grouped_batch(
            dataset=(arrTrain_in, arrTrain_out),
            group_ids=arrTrain_grouping,
            approx_batch_size=hyperparams.batch_size
        )

        val_dataset = grouped_batch(
            dataset=(arrVal_in, arrVal_out),
            group_ids=arrVal_grouping,
            approx_batch_size=len(arrVal_in)
        )

        loss_fn = get_loss_fn(hyperparams.loss_function)

        @tf.function(experimental_relax_shapes=True)
        def train_step(x_batch, y_batch, grouping_batch):
            with tf.GradientTape() as tape:
                y_pred = self.model(x_batch, training=True)
                loss = loss_fn(y_batch, y_pred, grouping_batch)
            gradients = tape.gradient(loss, self.model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
            return loss

        @tf.function(experimental_relax_shapes=True)
        def val_step(x_batch, y_batch, grouping_batch):
            y_pred = self.model(x_batch, training=False)
            return loss_fn(y_batch, y_pred, grouping_batch)
        
        # Initialize tracking variables
        best_val_loss = float("inf")
        best_epoch = 0
        patience_counter = 0  # For early stopping
        last_saved_epoch = 0  # Track when model was last saved

        # Training loop
        for epoch in range(self.cfHandler.models.NNModel.nEpochs):
            train_losses = [train_step(x, y, g).numpy() for x, y, g in train_dataset]
            val_losses = [val_step(x, y, g).numpy() for x, y, g in val_dataset]

            train_loss_avg = np.mean(train_losses)
            val_loss_avg = np.mean(val_losses)

            if epoch == 0:
                if self.scaleValLoss:
                    scaling_factor = min(train_loss_avg / val_loss_avg * 0.9, 1.0)
                else:
                    scaling_factor = 1.0

            # Check early stopping condition
            if val_loss_avg >= best_val_loss:
                patience_counter += 1
            else:
                patience_counter = 0  # Reset counter if validation loss improves
            
            if self.cfHandler.models.NNModel.callback:
                condition = (val_loss_avg*scaling_factor) * model_checkpoint_callback.factor  <= train_loss_avg and val_loss_avg < (best_val_loss*0.995)
                #condition = val_loss_avg * model_checkpoint_callback.factor <= train_loss_avg and val_loss_avg < best_val_loss*0.995
            else:
                condition = val_loss_avg < best_val_loss*0.995 # defines that the improvement needs to be min 0.5 %
            
            # Check if the model improved
            if condition:
                train_loss_best_val = train_loss_avg
                best_epoch = epoch
                last_saved_epoch = epoch
                self.model.save_weights(checkpoint_filepath)  # Save best weights manually
                #print(f"✅ Model weights saved at epoch {epoch+1} (Val Loss: {val_loss_avg})")
                print(f'\nEpoch {epoch+1}: Train loss: {train_loss_avg}, scaling: {scaling_factor}, val loss improved from {scaling_factor*best_val_loss} to {scaling_factor*val_loss_avg}, saving model to {checkpoint_filepath}')
                best_val_loss = val_loss_avg
            else:
                print(f"\nEpoch {epoch+1}: Train Loss: {train_loss_avg}, Val Loss: {val_loss_avg*scaling_factor}")

            if patience_counter >= early_stopping_callback.patience:
                print(f"⏹️ Early stopping triggered at epoch {epoch+1}")
                break  # Stop training


        self.model.load_weights(checkpoint_filepath)
        data = {
            "seed": [str(self.loopInterface.seed)] * 6,
            "keras_seed": [str(seed)] * 6,
            "exVarTest": [exVarTest[0]] * 6,
            "Iteration": [last_saved_epoch] * 6,
            "Metric": [
                "Last Train loss", "Last Val loss", "Minimum Val loss", 
                "Train loss at Min Val loss", "Val loss last saved model", "Train loss last saved model"
            ],
            "Value": [train_loss_avg, val_loss_avg, best_val_loss, train_loss_best_val, best_val_loss, train_loss_best_val],
        }
        
        self.mtx.acquire()
        # Save training history #
        df_to_append = pd.DataFrame(data)
        df_to_append['modelname'] = model_name
        #self.loopInterface.temp_df = pd.concat([self.loopInterface.temp_df, df_to_append], ignore_index=True)
        csv_path = os.path.join(self.basepath+"history_NNtraining.csv")
        write_header = not os.path.exists(csv_path)
        df_to_append.to_csv(csv_path, mode='a', index=False, header=write_header)
        self.mtx.release()
        
        print(pd.DataFrame(data))
        tf.keras.backend.clear_session()
        return self.model

    
    def get_study_objective(self, model_name, runIdx, arrs: dict):
        return self.objective_factoryNNModel(arrs["arrTrain_in"], arrs["arrTrain_out"], arrs["arrTrain_grouping"], arrs["arrVal_in"], arrs["arrVal_out"], arrs["arrVal_grouping"], model_name,self.quantile_reg, self.quantile)
    
    @staticmethod
    def objective_factoryNNModel(arrTrain_in, arrTrain_out, arrTrain_grouping, arrVal_in, arrVal_out, arrVal_grouping, modname, quantile_reg: bool = False, quantile: float = 0.05, loss_function: str = "msed"):
        def grouped_batch(dataset, group_ids, approx_batch_size):
            """Group-aware batching with multiple groups per batch (approximate batch_size)."""
            _, counts = np.unique(group_ids, return_counts=True)
            max_group_size = int(counts.max() * 1.1)  # 10% margin
            
            dataset = tf.data.Dataset.from_tensor_slices((dataset[0], dataset[1], group_ids))

            def key_func(x, y, g):
                return g  # grouping key

            def reduce_func(key, ds):
                return ds.batch(max_group_size)  # capture whole group

            # Step 1: group samples by group id
            dataset = dataset.group_by_window(
                key_func=key_func,
                reduce_func=reduce_func,
                window_size=max_group_size
            )

            # Step 2: flatten groups into samples again
            dataset = dataset.flat_map(
                lambda x, y, g: tf.data.Dataset.from_tensor_slices((x, y, g))
            )

            # Step 3: batch into approx_batch_size batches
            dataset = dataset.batch(approx_batch_size)

            return dataset

        def objective(trial):
            if not all(v >= 10 for v in Counter(arrVal_grouping).values()):
                raise Exception('Groups for group-wise msed are smaller than 10 entries. Please check val dataset.')

            try:
                # ✅ Check group info
                assert arrTrain_in.shape[0] == arrTrain_grouping.shape[0], "Mismatch: arrTrain_in and arrTrain_grouping"
                assert arrVal_in.shape[0] == arrVal_grouping.shape[0], "Mismatch: arrVal_in and arrVal_grouping"

                # 🔹 Optuna hyperparameters
                n_neurons_1 = trial.suggest_int('n_neurons_layer_1', 2500, 4000)
                n_neurons_2 = trial.suggest_int('n_neurons_layer_2', 1500, 3000)
                n_neurons_3 = trial.suggest_int('n_neurons_layer_3', 900, 2000)
                n_neurons_4 = trial.suggest_int('n_neurons_layer_4', 100, 500)
                n_neurons_5 = trial.suggest_int('n_neurons_layer_5', 20, 200)
                dropout_rate_1 = trial.suggest_uniform('dropout_rate_1', 0.2, 0.8)
                dropout_rate_2 = trial.suggest_uniform('dropout_rate_2', 0.1, 0.5)
                lr = trial.suggest_loguniform('learning_rate', 0.0000001, 0.0001)
                l2_reg1 = trial.suggest_loguniform('l2_reg1', 1e-8, 1e-5)
                l2_reg2 = trial.suggest_loguniform('l2_reg2', 1e-8, 1e-5)
                batch_size = trial.suggest_categorical('batch_size', [128,256,512,1024]) #256,1024, 409
                # 🔹 Build model
                input_x = tf.keras.Input(shape=(arrTrain_in.shape[1],), name="input_x")
                input_g = tf.keras.Input(shape=(1,), name="input_g")  # Grouping input

                x = layers.Dense(n_neurons_1, activation='relu', kernel_regularizer=regularizers.l2(l2_reg1))(input_x)
                x = layers.Dropout(dropout_rate_1)(x)
                x = layers.Dense(n_neurons_2, activation='relu', kernel_regularizer=regularizers.l2(l2_reg1))(x)
                x = layers.Dropout(dropout_rate_2)(x)
                x = layers.Dense(n_neurons_3, activation='relu', kernel_regularizer=regularizers.l2(l2_reg2))(x)
                x = layers.Dense(n_neurons_4, activation='relu', kernel_regularizer=regularizers.l2(l2_reg2))(x)
                x = layers.Dense(n_neurons_5, activation='relu', kernel_regularizer=regularizers.l2(l2_reg2))(x)
                output = layers.Dense(1, activation='linear')(x)
                
                model_inputs = [input_x, input_g] if loss_function == "msed" else input_x
                model = tf.keras.Model(inputs=model_inputs, outputs=output)

                # 🔹 Define loss function with batch-wise `grouping_batch`
                if loss_function == "msed":
                    def custom_loss(y_true, y_pred):
                        grouping_batch = tf.stop_gradient(y_true[:, 1:])
                        y_true = y_true[:, 0:1]
                        return cl.custom_msed_loss(y_true, y_pred, grouping_batch)
                elif loss_function == "mse":
                    custom_loss = tf.keras.losses.MeanSquaredError()
                else:
                    raise ValueError(f"Unsupported loss_function: {loss_function}")

                # 🔹 Compile model
                model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                              loss=custom_loss,
                              metrics=['mean_squared_error'])

                # ✅ Correct dataset structure: ((features, grouping), labels_with_grouping
                # --- Dataset formatting ---
                use_grouped_batch = True
                if loss_function == "msed" and use_grouped_batch:
                    def prepare_dataset(X, y, g, batch_sizeParam):
                        dataset = grouped_batch(
                            dataset=(X, y),
                            group_ids=g,
                            approx_batch_size=batch_sizeParam
                        )
                        dataset = dataset.map(lambda x, y, g: (
                            (x, tf.expand_dims(tf.cast(g, tf.float32), axis=-1)),
                            tf.concat([y, tf.expand_dims(tf.cast(g, tf.float32), axis=-1)], axis=-1)
                        ))
                        return dataset
                elif loss_function == "msed" and not use_grouped_batch:
                    def prepare_dataset(X, y, g, batch_sizeParam):
                        return tf.data.Dataset.from_tensor_slices((X, y, g)).batch(batch_sizeParam).map(
                            lambda x, y, g: ((x, tf.expand_dims(tf.cast(g, tf.float32), axis=-1)),
                                            tf.concat([y, tf.expand_dims(tf.cast(g, tf.float32), axis=-1)], axis=-1)))
                else:
                    def prepare_dataset(X, y, g, batch_sizeParam):  # g unused
                        return tf.data.Dataset.from_tensor_slices((X, y)).batch(batch_sizeParam)

                train_dataset = prepare_dataset(arrTrain_in, arrTrain_out, arrTrain_grouping,batch_size)
                val_dataset = prepare_dataset(arrVal_in, arrVal_out, arrVal_grouping,len(arrVal_in))

                # 🔹 Early stopping
                early_stopping_patience = 30
                callbacks = [tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=early_stopping_patience, restore_best_weights=True)]

                # 🔹 Train
                history = model.fit(
                    train_dataset,
                    validation_data=val_dataset,
                    epochs=200,
                    callbacks=callbacks,
                    verbose=0
                )
                # ✅ Return best validation loss
                return min(history.history['val_loss'])

            except tf.errors.InvalidArgumentError as e:
                print("⚠️ Trial failed due to invalid index. Skipping...")
                return float('inf')  # penalty for invalid trial

        return objective
    
