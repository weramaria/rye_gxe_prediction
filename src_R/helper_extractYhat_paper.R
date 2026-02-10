library(tidyverse)


# Helper functions for constructing yHat of interest from asreml model coefficients output #
################################################################################
# Function to extract the specific part after the second colon
extract_third_part <- function(name) {
  parts <- unlist(strsplit(name, ":"))  # Split by colon and convert to vector
  if (length(parts) >= 3) {
    # Extract everything up to the next underscore in the third part
    third_part <- sub("([^_]*)_.*", "\\1", parts[3])
    return(third_part)
  } else {
    return("") 
  }
}

create_effectName <- function(dat){
  # Extract the first part before the first underscore or the end of the string
  first_part <- sapply(strsplit(rownames(dat), "_"), `[`, 1)
  
  # Extract the second part if present (portion between the first colon and the next underscore or end of string)
  second_part <- ifelse(grepl(":", rownames(dat)), 
                        sub("^[^:]*:([^_]*)_.*$", "\\1", rownames(dat)), 
                        "")
  
  # Apply this function to each rowname in dat
  third_part <- sapply(rownames(dat), extract_third_part)
  third_part <- as.character(third_part) 
  
  # Combine parts into a single 'effect' column
  dat$effect <- ifelse(second_part == "" & third_part == "", 
                       first_part, 
                       ifelse(second_part != "" & third_part == "",
                              paste(first_part, second_part, sep = ":"),
                              paste(first_part, second_part, third_part, sep = ":")))
  return(dat) 
}


################################################################################

# Extract initials of effects and interaction effects #
extract_initials <- function(input_string) {
  # Split the string on the colon, if it exists
  parts <- strsplit(input_string, ":", fixed = TRUE)[[1]]
  
  # Extract the first letter of each part and convert to uppercase
  initials <- sapply(parts, function(part) toupper(substr(part, 1, 1)))
  
  # Concatenate initials with a colon if more than one part is present
  if (length(initials) > 1) {
    return(paste(initials, collapse = ":"))
  } else {
    return(initials)
  }
}

################################################################################

create_effectsTables <- function(dat){
  
  # Now split the 'effect' field into up to three parts
  split_effects <- strsplit(dat$effect, ":")
  
  # Assign each part to a new column in dat
  dat$effect1 <- sapply(split_effects, `[`, 1)
  dat$effect2 <- sapply(split_effects, function(x) if(length(x) > 1) x[2] else NA)
  dat$effect3 <- sapply(split_effects, function(x) if(length(x) > 2) x[3] else NA)
  
  # Loop through the unique effects and create separate tables
  unique_effects <- unique(dat$effect)
  effect_tables <- list()
  
  ######
  for (effect in unique_effects) {
    # Subset the data for the current effect
    subset_data <- dat[dat$effect == effect, ]
    effect1 <- unique(subset_data$effect1)
    effect2 <- unique(subset_data$effect2)
    effect3 <- unique(subset_data$effect3)
    
    # Initialize new_table
    new_table <- data.frame(stringsAsFactors = FALSE)
    
    # Process the subset_data to create new_table based on the presence of effect2 and effect3
    if (!is.na(effect3) && effect3 != "") {
      # There is a third part of the effect
      part1 <- sub(paste0("^", effect1, "_(.*?):.*$"), "\\1", rownames(subset_data))
      part2 <- as.character(sapply(rownames(subset_data), function(row) {
        sub(paste0("^.*", effect2, "_(.*?):.*$"), "\\1", row)
      }))
      
      part3 <- as.character(sapply(rownames(subset_data), function(row) {
        sub(paste0("^.*", effect3, "_(.*)$"), "\\1", row)
      }))
      
      new_table <- data.frame(part1, part2, part3, solution = subset_data$solution,
                              se = subset_data$se, stringsAsFactors = FALSE)
      names(new_table) <- c(effect1, effect2, effect3, "solution", "se")
      
    } else if (!is.na(effect2) && effect2 != "") {
      # There is a second part of the effect but no third part
      part1 <- sub(paste0("^", effect1, "_(.*?):.*$"), "\\1", rownames(subset_data))
      part2 <- sub("^([^:]*:[^_]*_)|(:.*)$", "", rownames(subset_data))
      
      new_table <- data.frame(part1, part2, solution = subset_data$solution,
                              se = subset_data$se, stringsAsFactors = FALSE)
      names(new_table) <- c(effect1, effect2, "solution", "se")
      
    } else {
      # There is no second part of the effect, only include effect1
      part1 <- sub(paste0("^", effect1, "_(.*)$"), "\\1", rownames(subset_data))
      new_table <- data.frame(part1, solution = subset_data$solution,
                              se = subset_data$se, stringsAsFactors = FALSE)
      names(new_table) <- c(effect1, "solution", "se")
    }
    
    # Assign the new_table to the list with the name of the effect
    effect_tables[[effect]] <- new_table
  }
  
  table_names <- sapply(names(effect_tables), extract_initials)
  names(effect_tables) <- table_names
  
  return(effect_tables)
}

merge_effect_tables <- function(yHat_main,effect_tables){
  for(i in seq_along(effect_tables)) {
    # Get the name of the table from the names of the effect_tables list
    table_name <- names(effect_tables)[i]
    
    # Rename the 'solution' column to the name of the table
    renamed_table <- effect_tables[[i]] %>%
      rename_with(.fn = ~ case_when(
        .x == "solution" ~ paste0(table_name),
        .x == "se" ~ paste0("se_", table_name),
        TRUE ~ .x
      ), .cols = c("solution", "se")) %>%
      mutate(across(any_of("year"), as.integer))
    
    # Left join with yHat_main
    yHat_main <- yHat_main %>%
      left_join(renamed_table)
  }
  return(yHat_main)
}


create_yHat <- function(merged_data, cols_yHat, name_yHat){
  # Remove "cols_" from the column name
  name_yHat <- gsub("cols_", "", name_yHat)
  
  # Calculate yHat
  merged_data[[name_yHat]] <- rowSums(merged_data[, cols_yHat], na.rm = TRUE)
  
  add_cols <- c(name_yHat)
  
  return(list(merged_data = merged_data, add_cols = add_cols))
}

