# matplotlib crashes for some wild asynchonisation/threading reason if we don't have this
import matplotlib
matplotlib.use('Agg')

import traceback
from pathlib import Path
from parameters import ExperimentConfig
from data_preprocessing_and_analysis import run_experiment
import re




"""
This is a simple way to set up and run experiments with changes to two variables:
1) The random seed - an integer
2) The data partition - i.e. G0, G1, G2, G3, where G0 includes all the data and G1...G3 are partitions of G0
The name format of the experiment configuration files are SEED_G[0-3].json.
"""

def get_config_files():
    experiments_dir = Path("../experiments")
    config_files = sorted(experiments_dir.glob("*.json"))

    if not config_files:
        print(f"No .json config files found in {experiments_dir.resolve()}")
        return

    # check all the files have the expected format
    pattern = re.compile("^[0-9]+_G[0-3].json$")
    unmatched_config_files = [config_file.name for config_file in config_files if not pattern.match(config_file.name)]
    if len(unmatched_config_files) > 0:
        print(f"Found {len(unmatched_config_files)} unmatching config file names: {unmatched_config_files}")
        return

    print(f"Found {len(config_files)} experiment configurations.")
    return config_files


def main():
    config_files = get_config_files()
    if not config_files:
        return

    for config_file in config_files:
        print("\n" + "=" * 60)
        print(f"Running experiment from: {config_file.name}")
        print("=" * 60)

        try:
            cfg = ExperimentConfig.from_json(config_file)
            run_experiment(cfg)
            # Saves config to ../output/<experiment_name>/ only if experiment runs without exception
            cfg.save_to_output()
            print(f"Completed: {cfg.experiment_name} -> Saved to {cfg.output_dir}")
        except Exception as e:
            print(f"FAILED: {config_file.name} with error: {e}")
            traceback.print_exc()


# this is the only one we should be running - don't run if called by another file
if __name__ == "__main__":
    main()