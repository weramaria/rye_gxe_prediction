import numpy as np
import pandas as pd
import os
import csv
import my_utils

class resultsHandler:
    def __init__(self):
        # model test output #
        self.resultsLong = np.array([[]])
        self.header_long = np.array([])


    def read_results_file(self, file_path):
        # Check if the file exists
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"The file {file_path} does not exist.")
    
        self.resultsLong, self.header_long = my_utils.load_dataset_NPobj(file_path)

