import pandas as pd
import numpy as np

# Illustrative example #
# Constructing 5 illustrative sets

def compute_pairdiff(cln):
    arr = np.asarray(cln)
    i, j = np.triu_indices(len(arr), k=1)
    return arr[i] - arr[j]

def decompose_msed(y_true, y_pred):
    # based on Gauch et al. 2003: https://doi.org/10.2134/agronj2003.1442 and reformulated for MSED #
    # 1: Calc pairwise true and predicted differences #
    true_diff = compute_pairdiff(y_true)
    pred_diff = compute_pairdiff(y_pred)
    true_diff_avg = np.nanmean(true_diff)
    pred_diff_avg = np.nanmean(pred_diff)
    # Center diffs by mean #
    true_diff_cen = true_diff - true_diff_avg
    pred_diff_cen = pred_diff - pred_diff_avg
    # covar of true and pred diffs #
    covar = np.nansum(pred_diff_cen*true_diff_cen)
    ss_pred_diff = np.nansum(pred_diff_cen**2)
    ss_true_diff = np.nansum(true_diff_cen**2)
    var_pred_diff = ss_pred_diff/(len(pred_diff_cen))
    var_true_diff = ss_true_diff/(len(true_diff_cen))
    # Slope #
    b = covar/ss_pred_diff
    # correlation #
    r = covar/(np.sqrt(ss_pred_diff*ss_true_diff))
    b_test = r*(np.sqrt(ss_true_diff)/np.sqrt(ss_pred_diff)) # yes correct
    scale_ratio = (np.sqrt(ss_true_diff)/np.sqrt(ss_pred_diff))
    rel_std = 1/scale_ratio # how big is the spread in the predictions in % of spread in true values
    scale_ratio_test = b/r
    # nonunity slope -> interpretation: the higher the stronger the rescaling
    NU_value = (1-b)**2 * var_pred_diff
    SB_value = (pred_diff_avg-true_diff_avg)**2
    LC_value = (1-(r**2))*var_true_diff
    MSED_value = SB_value + NU_value + LC_value
    
    # Which of the three components is the biggest driver of the MSED #
    relSB = SB_value/MSED_value
    relNU = NU_value/MSED_value
    relLC = LC_value/MSED_value
    return [SB_value,NU_value,LC_value,MSED_value]

def compute_msed(y_true, y_pred):
    """ Compute mean squared error of deviation (MSED) for a group """
    if len(y_true) < 2:
        return np.nan  # Avoid division by zero
    mean_diff = (y_true - y_pred).mean()
    sq_diff = ((y_true - y_pred) - mean_diff) ** 2
    msed_value = (2 * (sq_diff.sum()) / (len(y_true) - 1))
    return msed_value

# Re-define the toy sets with labels
toy_sets = [
    ("Absolute shift", [60, 90, 110], [80, 110, 130]),
    ("Shrinkage", [60, 90, 110], [75, 85, 95]),
    ("Scatter", [60, 90, 110], [80, 82, 100]),
    ("Rank change", [60, 90, 110], [90, 60, 110]),
    ("Rescale of differences", [60, 90, 110], [60, 63, 65])
]

# Convert to long format table
df = []
for set_name, target_vals, pred_vals in toy_sets:
    for i in range(len(target_vals)):
        df.append({
            "Set": set_name,
            "target": target_vals[i],
            "prediction": pred_vals[i]
        })

df = pd.DataFrame(df)

# Create pairwise difference table
pairwise_rows = []
for set_name, y_true, y_pred in toy_sets:
    d_true = compute_pairdiff(np.array(y_true))
    d_pred = compute_pairdiff(np.array(y_pred))
    pairs = [f"{y_true[i]}–{y_true[j]}" for i, j in zip(*np.triu_indices(len(y_true), k=1))]
    for pair_label, dt, dp in zip(pairs, d_true, d_pred):
        pairwise_rows.append({
            "Set": set_name,
            "Pair": pair_label,
            "Δy_true": dt,
            "Δy_pred": dp
        })

df_pairwise = pd.DataFrame(pairwise_rows)


grouped = df.groupby("Set")
df_decomp = grouped.apply(
lambda x: pd.Series({
        'PCC': x['target'].corr(x['prediction']),
        'MSED': compute_msed(x['target'], x['prediction']),
        **dict(zip(
            ['SB','NU','LC','MSED_Gauch'],
            decompose_msed(x['target'], x['prediction'])
        )),
    })
).reset_index()
df_decomp= df_decomp.round(2)
print(df_decomp)


# Write all DataFrames to a single Excel file
with pd.ExcelWriter("data/pheno/paper_stats/msed_decomposition.xlsx") as writer:
    df.to_excel(writer, sheet_name="Original Data", index=False)
    df_pairwise.to_excel(writer, sheet_name="Pairwise Diffs", index=False)
    df_decomp.to_excel(writer, sheet_name="MSED Decomp", index=False)


