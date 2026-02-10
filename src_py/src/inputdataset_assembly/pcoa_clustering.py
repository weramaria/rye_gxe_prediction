from pathlib import Path

import numpy as np
import pandas as pd
import re
from sklearn.cluster import KMeans
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import MinMaxScaler
import yaml
import matplotlib.pyplot as plt

import my_utils
from inputdataset_assembly.configs_inputdata_assembly.cfg import fixedValData


def select_val_locations_stratified(
    data_all: pd.DataFrame,
    pcoa_df: pd.DataFrame,
    cv_cln: str = "Loc",
    target_size_percentage: float = 0.1,
    size_deviation: float = 0.1,
    seed: int | None = None,
    max_iterations: int = 500,
) -> list:
    """Randomly sample complete locations with full cluster coverage.

    Sampling continues until 100% cluster coverage is achieved and the
    selected rows are within the target size ± size_deviation.
    """
    if cv_cln not in data_all.columns:
        raise ValueError(f"Column '{cv_cln}' not found in data_all.")
    if cv_cln not in pcoa_df.columns:
        raise ValueError(f"Column '{cv_cln}' not found in pcoa_df.")

    target_size = int(round(len(data_all) * target_size_percentage))
    min_size = int(round(target_size * (1 - size_deviation)))
    max_size = int(round(target_size * (1 + size_deviation)))

    total_clusters = set(pcoa_df["Cluster"].unique())
    loc_to_clusters = pcoa_df.groupby(cv_cln, sort=True)["Cluster"].apply(lambda s: set(s))
    loc_to_size = data_all.groupby(cv_cln, sort=True).size()

    candidate_locs = sorted(
        [loc for loc in loc_to_clusters.index if loc in loc_to_size.index]
    )
    if not candidate_locs:
        return []

    rng = np.random.default_rng(seed)

    best_selection = []
    best_coverage = 0
    best_size_delta = float("inf")

    for _ in range(max_iterations):
        selected = []
        covered = set()
        size = 0
        for loc in rng.permutation(candidate_locs):
            loc_size = int(loc_to_size[loc])
            loc_clusters = loc_to_clusters[loc]

            if size + loc_size > max_size and covered.issuperset(total_clusters):
                continue

            needs_clusters = not covered.issuperset(total_clusters)
            adds_new_cluster = len(loc_clusters - covered) > 0
            below_min_size = size < min_size
            if (needs_clusters and adds_new_cluster) or below_min_size:
                selected.append(loc)
                covered |= loc_clusters
                size += loc_size

            if covered.issuperset(total_clusters) and min_size <= size <= max_size:
                return selected

        coverage = len(covered) / max(1, len(total_clusters))
        size_delta = abs(size - target_size)
        if coverage > best_coverage or (coverage == best_coverage and size_delta < best_size_delta):
            best_selection = selected
            best_coverage = coverage
            best_size_delta = size_delta

    return best_selection


def random_valdata_split(
    data_all: pd.DataFrame,
    data_train: pd.DataFrame,
    data_val: pd.DataFrame,
    split_percentage: float,
    add_random_valdata: bool,
    seed: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Randomly split remaining training rows into train/val by target proportion."""
    split_percentage_remain = 1 - (
        (len(data_all) * (1 - split_percentage) - len(data_val)) / len(data_all)
    )
    data_val_rand = pd.DataFrame()
    if add_random_valdata:
        data_train_shuffled = data_train.sample(frac=1, random_state=seed)
        split_index = round(len(data_train_shuffled) * split_percentage_remain)
        data_train = data_train_shuffled.iloc[:split_index, :]
        data_val_rand = data_train_shuffled.iloc[split_index:, :]
    return data_train, data_val_rand, split_percentage_remain


def select_random_valenvs(
    data_all: pd.DataFrame,
    pcoa_df: pd.DataFrame,
    cv_cln: str = "env",
    target_size_percentage: float = 0.1,
    add_random_valenv: bool = False,
    testenv_list: list | None = None,
    val_locs: list | None = None,
    seed: int | None = None,
    random_valenvs: list | None = None,
    min_env_count: int = 10,
    per_cluster: int = 3,
) -> list:
    """Select random validation envs from remaining training set."""
    if not add_random_valenv:
        return []
    if random_valenvs:
        return random_valenvs

    testenv_list = testenv_list or []
    val_locs = val_locs or []

    data_all = data_all[~data_all["Loc"].isin(val_locs) & ~data_all["env"].isin(testenv_list)]

    loc_counts = data_all.groupby(cv_cln).size()
    valid_envs = loc_counts[loc_counts >= min_env_count].index
    if len(valid_envs) == 0:
        return []

    filtered_pcoa = pcoa_df[pcoa_df[cv_cln].isin(valid_envs)].copy()
    if filtered_pcoa.empty:
        return []

    rng = np.random.default_rng(seed)

    def _sample_group(group: pd.DataFrame) -> pd.DataFrame:
        n = min(per_cluster, len(group))
        if n == len(group):
            return group
        return group.sample(n=n, random_state=rng)

    sampled_envs = (
        filtered_pcoa.sort_values(["Cluster", cv_cln])
        .groupby("Cluster", group_keys=False, sort=True)
        .apply(_sample_group)[cv_cln]
        .unique()
        .tolist()
    )

    if len(sampled_envs) == 0:
        return []

    return sampled_envs


def elbow_method(pcoa_df: pd.DataFrame, max_clusters: int = 40, seed: int = 0) -> list:
    """Return WCSS values for the elbow method."""
    wcss = []
    for i in range(1, max_clusters):
        kmeans = KMeans(
            n_clusters=i,
            init="k-means++",
            max_iter=300,
            n_init=10,
            random_state=seed,
        )
        kmeans.fit(pcoa_df[["PC1", "PC2"]])
        wcss.append(kmeans.inertia_)
    return wcss


def perform_pcoa_clustering(
    cfg: fixedValData,
    data_env: pd.DataFrame,
    data_meta: pd.DataFrame
    ,
    elbow_plot_path: str | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Perform PCoA + KMeans clustering."""

    scaler = MinMaxScaler()
    data_env_scaled = scaler.fit_transform(data_env)
    distance_matrix = pairwise_distances(data_env_scaled, metric="euclidean")

    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=cfg.seed)
    pcoa_results = mds.fit_transform(distance_matrix)

    explained_variance = np.var(pcoa_results, axis=0) / np.sum(
        np.var(pcoa_results, axis=0)
    )
    pcoa_df = pd.DataFrame(pcoa_results, columns=["PC1", "PC2"]) # exp. var PC1: 0.79284851, PC2:0.20715149])

    elbow_max_clusters = 40
    wcss = elbow_method(pcoa_df, elbow_max_clusters, seed=cfg.seed)
    if elbow_plot_path:
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(wcss) + 1), wcss, marker="o", linestyle="--")
        plt.title("Elbow Method")
        plt.xlabel("Number of clusters")
        plt.ylabel("WCSS")
        plt.xticks(range(1, len(wcss) + 1))
        plt.grid(True)
        plt.tight_layout()
        plot_path = Path(elbow_plot_path)
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(plot_path)
        plt.close()

    data_meta = data_meta.reset_index(drop=True)
    pcoa_df = pcoa_df.reset_index(drop=True)
    pcoa_df[data_meta.columns] = data_meta

    n_clusters = 10  # was determined visually from elbow method plot
    kmeans = KMeans(n_clusters=n_clusters, random_state=cfg.seed)
    cluster_labels = kmeans.fit_predict(pcoa_df[["PC1", "PC2"]])
    cluster_centers = kmeans.cluster_centers_

    pcoa_df["Cluster"] = cluster_labels

    return pcoa_df, n_clusters, cluster_centers, explained_variance


def _prepare_pcoa_inputs(data_all: pd.DataFrame, cfg: fixedValData) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns_to_drop = [col for col in cfg.dropCols if col in data_all.columns]
    data_all = data_all.drop(columns=columns_to_drop)
    data_all = data_all[~data_all["year"].isin(cfg.removeYears)]

    if cfg.rm_predictionset and "psCln" in data_all.columns:
        data_all = data_all[data_all["psCln"] == 0]

    env_parameter_patterns = cfg.envParameterPatterns
    cfg.envDataClnList = []
    for col in data_all.columns:
        for pattern in env_parameter_patterns:
            if pattern in col:
                cfg.envDataClnList.append(col)
                break

    cln_names = cfg.metaClnList + cfg.envDataClnList
    data = data_all[cln_names].drop_duplicates().dropna()

    common_columns = data_all.columns.intersection(data.columns)
    data_all = data_all.dropna(subset=common_columns)
    data = data.dropna()

    data_meta = data[cfg.metaClnList]
    data_env = data.drop(cfg.metaClnList, axis=1)

    patterns = [re.escape(pattern) for pattern in cfg.patternsEnvVar]
    pattern_regex = re.compile("|".join(patterns))
    soil_var_columns = cfg.soilVar
    filtered_columns = [
        col for col in data_env.columns if pattern_regex.search(col) or col in soil_var_columns
    ]
    data_env = data_env[filtered_columns]

    return data_env, data_meta


def run_fixed_valdata_selection(
    cfg: fixedValData,
    input_path: str | None = None,
    output_path: str = "data/merged_data/val/fixed_valdata.yaml",
) -> dict:
    """Standalone clustering + sampling; writes fixed_valdata.yaml."""
    if input_path is None:
        input_path = cfg.valData_paths.subdir + cfg.valData_paths.filename

    sepchar = my_utils.get_file_seperator(input_path)
    data_all = pd.read_csv(input_path, delimiter=sepchar, encoding="utf-8-sig")

    # Make sure test set environments are excluded from the validation set #
    testenv_list = []
    if cfg.testenv_path:
        testenv_list = pd.read_csv(cfg.testenv_path).squeeze().tolist()

    if testenv_list:
        testenv_locs = (
            data_all.loc[data_all["env"].isin(testenv_list), "Loc"]
            .dropna()
            .unique()
            .tolist()
        )
        if testenv_locs:
            data_all = data_all[~data_all["Loc"].isin(testenv_locs)]

    data_env, data_meta = _prepare_pcoa_inputs(data_all, cfg)

    pcoa_df, n_clusters, _, _ = perform_pcoa_clustering(
        cfg,
        data_env,
        data_meta,
        elbow_plot_path="data/merged_data/val/elbow_method.png",
    )

    data_candidates = data_all[~data_all["env"].isin(testenv_list)]

    print(cfg.seed)

    size_deviation = 0.1

    val_locs = select_val_locations_stratified(
        data_all=data_candidates,
        pcoa_df=pcoa_df,
        cv_cln="Loc",
        target_size_percentage=(1 - cfg.split_percentage),
        size_deviation=size_deviation,
        seed=cfg.seed,
    )

    random_valenvs = select_random_valenvs(
        data_all=data_candidates,
        pcoa_df=pcoa_df,
        cv_cln="env",
        add_random_valenv=cfg.add_random_valenv,
        testenv_list=testenv_list,
        val_locs=val_locs,
        seed=cfg.seed,
        random_valenvs=getattr(cfg, "random_valenvs", None),
    )
    if random_valenvs:
        random_valenvs = [env for env in random_valenvs if env not in testenv_list]

    max_val_pct = (1 - cfg.split_percentage) * (1 + size_deviation)
    total_rows = len(data_all)
    max_val_rows = int(np.floor(max_val_pct * total_rows)) if total_rows else 0
    val_loc_rows = int(data_all["Loc"].isin(val_locs).sum())

    if random_valenvs and max_val_rows > 0:
        remaining_rows = max_val_rows - val_loc_rows
        if remaining_rows <= 0:
            random_valenvs = []
        else:
            env_counts = data_all.groupby("env", sort=True).size().to_dict()
            trimmed_envs = []
            used_rows = 0
            for env in sorted(random_valenvs):
                env_rows = int(env_counts.get(env, 0))
                if used_rows + env_rows <= remaining_rows:
                    trimmed_envs.append(env)
                    used_rows += env_rows
            random_valenvs = trimmed_envs

    val_mask = data_all["Loc"].isin(val_locs)
    if random_valenvs:
        val_mask |= data_all["env"].isin(random_valenvs)
    total_rows = len(data_all)
    val_rows = int(val_mask.sum())
    val_pct = (val_rows / total_rows * 100) if total_rows else 0.0
    print(f"Validation set size: {val_rows} / {total_rows} ({val_pct:.2f}%)")

    def _normalize_list(values: list | None) -> list:
        if not values:
            return []
        return [str(v) for v in values]

    payload = {
        "no_of_clusters": int(n_clusters),
        "ValLocs": _normalize_list(val_locs),
        "random_valenvs": _normalize_list(random_valenvs),
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)

    return payload
