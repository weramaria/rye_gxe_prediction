from inputdataset_assembly.configs_inputdata_assembly.cfg import cfg
from inputdataset_assembly.pcoa_clustering import run_fixed_valdata_selection


def main() -> None:
    config = cfg(assemblyCfg_file="rye_pheno_train_GDY_2025_cv_ee.yaml")
    run_fixed_valdata_selection(config.fixedValData)
    print('end')

if __name__ == "__main__":
    main()