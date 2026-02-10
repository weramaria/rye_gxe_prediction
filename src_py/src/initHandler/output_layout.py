
class output_layout:
    def __init__(self, targetName, yearvar):
        # Operation keys
        self.modelvar = 'modelApproach'
        self.splitvar = 'splitvar'
        self.seedvar = 'seed'
        self.targetvar = 'target' # z-transformed target variable e.g. yield
        self.predictionvar = "prediction" # pedicted target variable on z-transformed scale
        self.rankVar_groupIdxvar = 'rankVar_groupIdx'
        self.rowIdx_dOrgvar = 'rowIdx_dOrg'
        self.locIdxvar = 'locIdx'
        self.yearvar = yearvar
        self.hist_yearvar = 'year_histenv'
        self.rankVar_groupIdxHistEnvvar = 'rankVar_groupIdxHistEnv'
        self.pred_targetvar = f"{targetName}_predicted" # trans_prediction target_predvar
        self.true_targetvar = f"{targetName}_true"    # trans_target target_truevar
        self.diff_predtruevar = 'diff_predtrue'
        self.diff_meantruevar = 'diff_meantrue'
        self.trans_diff_predtruevar = 'trans_diff_predtrue'
        self.trans_diff_meantruevar = 'trans_diff_meantrue'
        self.rank_predvar = f"{targetName}_rank_pred"
        self.rank_truevar = f"{targetName}_rank_true"
        self.rowIdx_histEnvvar = "rowIdx_histEnv"
        self.diff_pred_targetvar = "diff_pred_target"
        self.diff_mean_targetvar = "diff_mean_target"