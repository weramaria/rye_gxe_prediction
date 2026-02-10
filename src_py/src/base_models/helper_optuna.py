import tensorflow as tf
import optuna

class OptunaCallback(tf.keras.callbacks.Callback):
    def __init__(self, trial, patience=5, modname=str):
        super().__init__()
        self.trial = trial
        self.patience = patience
        self.modname=modname
        self.best_val_loss = float('inf')
        self.best_weights = None  # To store the best model weights
        self.wait = 0  # Counter for early stopping patience
        self.prune_wait = 0  # Counter for pruning condition patience
        self.should_prune = False  # Flag to indicate if pruning condition has been met
        self.checkpoint_filepath = "C:/tmp/checkpoint/optuna/weights_"+modname
        self.save_weights_only = True


    def on_epoch_end(self, epoch, logs=None):
        val_loss = logs['val_loss']
        train_loss = logs['loss']
        
        # Update best validation loss and weights
        if val_loss < self.best_val_loss:
            self.wait = 0
        else:
            self.wait += 1

        if train_loss <= 0.5 * val_loss:
            if self.prune_wait >= self.patience:
                self.should_prune = True
            else:
                self.prune_wait += 1
        else:
            self.prune_wait = 0  # Reset if condition is not continuously met

        if val_loss < self.best_val_loss and train_loss > 0.5 * val_loss:
            self.best_val_loss = val_loss
            #self.trainLoss_bestValLoss = train_loss
            #self.epoch_bestValLoss = epoch
            self.best_weights = self.model.get_weights()
            print(f'\nEpoch {epoch+1}: Train loss: {train_loss}, val loss improved from {self.best_val_loss} to {val_loss}, saving model to {self.checkpoint_filepath}')
            if self.save_weights_only:
                self.model.save_weights(self.checkpoint_filepath)
            else:
                self.model.save(self.checkpoint_filepath)

        # Early stopping and restoring best weights
        if self.wait >= self.patience:
            self.model.stop_training = True
            print("Restoring model weights from the end of the best epoch.")
            self.model.set_weights(self.best_weights)
        
        # Prune if condition met for specified patience
        if self.should_prune:
            self.model.stop_training = True
            print("Pruning trial because train loss <= 25% val loss for {} epochs.".format(self.patience))
            raise optuna.exceptions.TrialPruned("Pruning trial because train loss <= 25% val loss for {} epochs.".format(self.patience))
        
