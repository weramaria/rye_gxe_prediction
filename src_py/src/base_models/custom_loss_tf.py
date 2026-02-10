import tensorflow as tf

@tf.function
def custom_msed_loss_grpAvg(y_true, y_pred, grouping_cln):
    """ Compute group-wise MSED efficiently with sorted segment IDs """
    
    # Ensure int32 for indexing
    grouping_cln = tf.cast(grouping_cln, tf.int32)
    grouping_cln = tf.squeeze(grouping_cln)
    
    # Unique groups and their corresponding indices
    unique_groups, group_indices = tf.unique(grouping_cln) 
    #unique_groups, group_indices = tf.unique(grouping_cln) # maybe this line needs to be used for none-uptuna training
    
    # Convert to int32 (ensures compatibility with TensorFlow ops)
    group_indices = tf.cast(group_indices, tf.int32)

    # **Sorting indices for segment operations**
    sorted_idx = tf.argsort(group_indices)  # Get sorted index positions
    sorted_group_indices = tf.gather(group_indices, sorted_idx)  # Sort indices
    sorted_y_true = tf.gather(y_true, sorted_idx)  # Reorder y_true
    sorted_y_pred = tf.gather(y_pred, sorted_idx)  # Reorder y_pred

    # Recompute unique group indices after sorting
    sorted_unique_groups, new_group_indices = tf.unique(sorted_group_indices)

    # Compute per-group mean difference
    mean_diff = tf.math.segment_mean(sorted_y_true - sorted_y_pred, new_group_indices)

    # **Fix: Ensure indices match mean_diff's shape**
    valid_indices = tf.minimum(new_group_indices, tf.shape(mean_diff)[0] - 1)

    # Gather mean differences safely
    mean_diff_gathered = tf.gather(mean_diff, valid_indices)

    # Compute squared differences
    sq_diff = tf.math.square((sorted_y_true - sorted_y_pred) - mean_diff_gathered)

    # Compute group sizes
    group_sizes = tf.math.segment_sum(tf.ones_like(sorted_y_true, dtype=tf.float32), new_group_indices)

    # Ensure at least two samples per group
    valid_mask = tf.greater(group_sizes, 2)

    # Compute MSED safely
    msed = tf.where(
        valid_mask,
        (2 * tf.math.segment_sum(sq_diff, new_group_indices)) / tf.maximum(group_sizes - 1, 1.0),  # Prevent div-by-zero
        0.0
    )

    return tf.reduce_mean(msed)

@tf.function
def custom_msed_loss(y_true, y_pred, grouping_cln):
    """ Compute group-wise MSED efficiently with sorted segment IDs """
    
    # Ensure int32 for indexing
    grouping_cln = tf.cast(grouping_cln, tf.int32)
    grouping_cln = tf.squeeze(grouping_cln)
    
    # Unique groups and their corresponding indices
    unique_groups, group_indices = tf.unique(grouping_cln) 
    #unique_groups, group_indices = tf.unique(grouping_cln) # maybe this line needs to be used for none-uptuna training
    
    # Convert to int32 (ensures compatibility with TensorFlow ops)
    group_indices = tf.cast(group_indices, tf.int32)

    # **Sorting indices for segment operations**
    sorted_idx = tf.argsort(group_indices)  # Get sorted index positions
    sorted_group_indices = tf.gather(group_indices, sorted_idx)  # Sort indices
    sorted_y_true = tf.gather(y_true, sorted_idx)  # Reorder y_true
    sorted_y_pred = tf.gather(y_pred, sorted_idx)  # Reorder y_pred

    # Recompute unique group indices after sorting
    sorted_unique_groups, new_group_indices = tf.unique(sorted_group_indices)

    # Compute per-group mean difference
    mean_diff = tf.math.segment_mean(sorted_y_true - sorted_y_pred, new_group_indices)

    # **Fix: Ensure indices match mean_diff's shape**
    valid_indices = tf.minimum(new_group_indices, tf.shape(mean_diff)[0] - 1)

    # Gather mean differences safely
    mean_diff_gathered = tf.gather(mean_diff, valid_indices)

    # Compute squared differences
    sq_diff = tf.math.square((sorted_y_true - sorted_y_pred) - mean_diff_gathered)
    
    # SINGLE SCALER LOSS ##
    # Compute group sizes
    group_sizes = tf.math.segment_sum(tf.ones_like(sorted_y_true, dtype=tf.float32), new_group_indices)
    # Ensure at least two samples per group
    valid_mask = tf.greater(group_sizes, 2)
    # Compute MSED safely # Correct!
    msed = (2.0 * tf.reduce_sum(sq_diff)) / tf.cast((tf.shape(sq_diff)[0] - tf.shape(unique_groups)[0]),tf.float32)

    return msed
