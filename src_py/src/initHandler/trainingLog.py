import os
import json

import my_utils as mu

class trainingLog:
    # For each CV round a row containing the training set mean of the response var #
    # and the respective model(s) (multiple if ensemble true) and the keras model seeds #
    def __init__(self):
        self.seed:int = 0
        self.meanTrain:float
        self.model_names=[]
        self.model_seeds=[]
        self.featuresSoil=[]
        self.featuresWeather=[]
        self.dimsWeather=[]
        self.dimsSoil=[]
        self.managementPara=[]

    def from_dict(self, dictionary):
        """
        Update the instance based on the dictionary.
        """
        for key, value in dictionary.items():
            setattr(self, key, value)

    def export_to_json(self, path, dictionary):
        if os.path.exists(path):
            prevDict = mu.import_jsonToDict(path)
            prevDict[str(self.seed)]=dictionary
            # If file exists, open in append mode
            with open(path, "w") as f:
                # Dump dictionary content to the file
                json.dump(prevDict, f, indent=4, default=mu.default_converter)
        else:
            # If file doesn't exist, create it and write the dictionary content
            with open(path, "w") as f:
                json.dump({str(self.seed):dictionary}, f,indent=4, default=mu.default_converter)


if __name__ == "__main__":
    trainLog=trainingLog()
    trainLog.seed = 123
    path = 'results_bin/modelLoop/Rye12_23_monthly_valLoc_noConduct_yHat_LOLO_modularNN/trainingLog_dict.json'
    trainLog.save_to_json(path, trainLog.__dict__)
    trainLog.from_dict(mu.import_jsonToDict(path)[str(trainLog.seed)])
    print("test")


        

