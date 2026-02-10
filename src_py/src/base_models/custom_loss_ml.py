import numpy as np
import re

def mse_loss(y_pred, y_val):
    #y_val = dtrain.get_label()
    # l(y_val, y_pred) = (y_val-y_pred)**2
    grad = 2*(y_val-y_pred)
    hess = np.repeat(2,y_val.shape[0])
    print(grad, hess)
    return grad, hess 


def create_groupwise_msed(group_arr):
    """ High-performance group-wise MSED loss function with small group filtering (count < 3) excluded """
    group_arr = np.asarray(group_arr)  # Ensure it's a NumPy array

    # Precompute valid group mapping
    unique_groups, group_counts = np.unique(group_arr, return_counts=True)
    
    # Keep only groups with at least 3 samples
    valid_mask = group_counts >= 3
    valid_groups = unique_groups[valid_mask]
    
    # Map group ID to dense index
    group_id_to_index = {gid: i for i, gid in enumerate(valid_groups)}
    
    # Boolean array marking valid samples
    is_valid_sample = np.isin(group_arr, valid_groups)

    # Final valid group indices for bincount operations
    group_idx = np.array([group_id_to_index[g] if g in group_id_to_index else -1 for g in group_arr])
    
    def groupwise_msed(preds, dtrain):
        labels = dtrain.get_label()
        f_ij_full = labels - preds

        # Only include valid samples
        f_ij = f_ij_full[is_valid_sample]
        idx = group_idx[is_valid_sample]

        # Count samples per valid group again
        group_counts_valid = np.bincount(idx)
        group_sums = np.bincount(idx, weights=f_ij)
        group_means = group_sums / group_counts_valid

        # Map means back to individual samples
        f_bar_j = group_means[idx]

        # Compute gradient
        grad = np.zeros_like(labels)
        hess = np.zeros_like(labels)
        
        denom = group_counts_valid[idx]
        grad_valid = - 2 * ((denom-1)/denom) * (f_ij - f_bar_j)
        hess_valid = 2 * (((denom-1)/denom)**2)

        # Fill in valid sample positions
        grad[is_valid_sample] = grad_valid
        hess[is_valid_sample] = hess_valid.astype(np.float32)

        return grad, hess

    return groupwise_msed



# Compute Custom MSED Loss on Validation Set
def compute_groupwise_msed(preds, labels, groups):
    unique_groups, group_counts = np.unique(groups, return_counts=True)
    
    # Mask to keep only groups with at least 3 samples
    valid_group_mask = group_counts >= 3
    valid_groups = unique_groups[valid_group_mask]
    valid_group_indices = np.isin(groups, valid_groups)
    
    # Filter arrays to only valid groups
    preds = preds[valid_group_indices]
    labels = labels[valid_group_indices]
    groups = groups[valid_group_indices]
    
    # Recompute with filtered groups
    unique_groups, group_counts = np.unique(groups, return_counts=True)
    # Map group ID to index
    group_id_to_index = {group_id: idx for idx, group_id in enumerate(unique_groups)}
    group_idx = np.array([group_id_to_index[g] for g in groups])

    # Calculate group sums and means
    group_sums = np.bincount(group_idx, weights=labels - preds)
    group_means = group_sums / group_counts

    f_bar_j = group_means[group_idx]
    mse_differences = ((labels - preds) - f_bar_j) ** 2
    msed_old = np.mean(2 * mse_differences / (group_counts[group_idx] - 1))
    msed_new = 2 * mse_differences.sum() / (len(mse_differences) - len(unique_groups))
    return msed_new

