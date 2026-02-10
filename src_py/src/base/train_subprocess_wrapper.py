import tensorflow as tf
import gc
from base_models.model_classes_regression import (
    NNModel, LightGBMModel, XGBoostModel
)
from initHandler.config_pipeline import config_pipeline

# Mapping from string name to model class
model_lookup = {
    "NNModel": NNModel,
    "LightGBMModel": LightGBMModel,
    "XGBoostModel": XGBoostModel
}

def reconstruct_instance(cls, state_dict):
    instance = cls.__new__(cls)
    instance.__dict__.update(state_dict)
    return instance

def run_model_training(cfHandler_dict, dom_data, loop_data, arrs, model_name, model_class_name, runIdx, hyperparams_dict, optHyperparameters):
    # Reconstruct config
    cfHandler = reconstruct_instance(config_pipeline, cfHandler_dict)

    # Create minimal dummy dom and loopInterface
    class DummyDOM:
        pass

    class DummyLoopInterface:
        pass

    dom = DummyDOM()
    dom.checkpoint_dir = dom_data["checkpoint_dir"]
    dom.basepath = dom_data['basepath']

    loopInterface = DummyLoopInterface()
    loopInterface.seed = loop_data["seed"]
    loopInterface.temp_df = loop_data.get("temp_df", None)

    # Instantiate model class
    model_class = model_lookup[model_class_name]
    model_instance = model_class(cfHandler)
    model_instance.dom = dom
    model_instance.loopInterface = loopInterface
    model_instance.basepath = dom.basepath

    # Reconstruct hyperparameters from dict
    class DummyHyperparams:
        pass

    hyperparams = DummyHyperparams()
    hyperparams.__dict__.update(hyperparams_dict)

    # Run training
    model_instance.template_method(model_name, runIdx=runIdx, hyperparams=hyperparams, optHyperparameters=optHyperparameters, arrs=arrs)

    # Cleanup
    tf.keras.backend.clear_session()
    del model_instance
    gc.collect()

def call_worker(cfHandler_dict, dom_data, loop_data, arrs, model_name, model_class_name, runIdx, hyperparams_dict, optHyperparameters):
    print(f"🚀 Subprocess started: {model_name} (runIdx={runIdx})")
    run_model_training(cfHandler_dict, dom_data, loop_data, arrs, model_name, model_class_name, runIdx, hyperparams_dict, optHyperparameters)
