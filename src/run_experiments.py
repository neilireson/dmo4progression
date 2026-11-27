# matplotlib crashes for some wild asynchonisation/threading reason if we don't have this
import matplotlib
matplotlib.use('Agg')

import traceback
from pathlib import Path
from parameters import ExperimentConfig
from data_preprocessing_and_analysis import run_experiment

def main():
    experiments_dir = Path("../experiments")
    config_files = sorted(experiments_dir.glob("*.json"))

    if not config_files:
        print(f"No .json config files found in {experiments_dir.resolve()}")
        return

    print(f"Found {len(config_files)} experiment configurations.")

    for config_file in config_files:
        print("\n" + "=" * 60)
        print(f"Running experiment from: {config_file.name}")
        print("=" * 60)

        try:
            cfg = ExperimentConfig.from_json(config_file)
            cfg.save_to_output()  # Saves config to ../output/<experiment_name>/ - should be G0, G1, etc. but can be renamed in the json file
            run_experiment(cfg)
            print(f"Completed: {cfg.experiment_name} -> Saved to {cfg.output_dir}")
        except Exception as e:
            print(f"FAILED: {config_file.name} with error: {e}")
            traceback.print_exc()

# this is the only one we should be running - don't run if called by another file
if __name__ == "__main__":
    main()