import tensorflow as tf
from tensorflow.keras.callbacks import Callback
from sklearn.metrics import mean_squared_error
from keras.models import load_model

class CustomModelCheckpoint(Callback):
    def __init__(self, filepath, save_weights_only=True, verbose=0, factor=0.5):
        super(CustomModelCheckpoint, self).__init__()
        self.filepath = filepath
        self.save_weights_only = save_weights_only
        self.verbose = verbose
        self.factor = factor
        self.best_val_loss = float('inf')
        self.lastEpochSaved_idx = int() 

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        val_loss = logs.get('val_loss')
        train_loss = logs.get('loss')

        if epoch == 0:
            scaling_factor = (train_loss/val_loss*0.9)
            if self.save_weights_only:
                self.model.save_weights(self.filepath)
            else:
                self.model.save(self.filepath)
            
        
        if val_loss and train_loss:
            # Check if validation loss is not more than factor times smaller than the training loss
            # And check if it's the best val_loss so far
            if (val_loss*scaling_factor) * self.factor <= train_loss and val_loss < (self.best_val_loss*scaling_factor):
                # Save the model
                if self.verbose > 0:
                    #print(f'\nCostumn callback')
                    print(f'\nEpoch {epoch+1}: Train loss: {train_loss}, val loss improved from {self.best_val_loss} to {val_loss}, saving model to {self.filepath}')
                if self.save_weights_only:
                    self.model.save_weights(self.filepath)
                else:
                    self.model.save(self.filepath)
                self.best_val_loss = val_loss
                self.lastEpochSaved_idx = epoch
            else:
                if self.verbose > 0:
                    #print(f'\nCostumn callback')
                    print(f'\nEpoch {epoch+1}: Train loss: {train_loss}, val loss did not improve from {self.best_val_loss}')
        else:
            print("Warning: Train or val loss is None, model not saved.")
