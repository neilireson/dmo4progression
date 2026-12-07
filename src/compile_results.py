import re
from pathlib import Path
from file_utils import get_named_files


def main():
    output_dirs = get_named_files("../output", "*", "^[0-9]+_G[0-3]$")
    if not output_dirs:
        return

    regex = re.compile("^([0-9]+)_(G[0-3])$")
    # collect seed values results
    seed_bins = {}
    for output_dir in output_dirs:
        seed = regex.search(output_dir.name).group(1)
        if seed in seed_bins:
            seed_bins[seed].append(output_dir)
        else:
            seed_bins[seed] = [output_dir]

    incomplete_seeds = []
    for seed, dirs in seed_bins.items():
        # and check whether we have complete sets of G0...G3 directories
        if len(dirs) != 4:
            print(f"Incorrect number of groups ({len(dirs)}) found for seed {seed}")
            incomplete_seeds.append(seed)
        else:
            # check for result files
            has_all_files = True
            for dir in dirs:
                group = regex.search(dir.name).group(2)
                missing_files = []
                for filename in ("all_model_feature_rankings", "hpt_results_log", "test_performance",
                                 "best_model_features", "predictions"):
                    path = dir / (filename + "_" + group + ".csv")
                    if not path.exists():
                        missing_files.append(filename)
                if len(missing_files) > 0:
                    print(f"Missing files for seed {seed}: {', '.join(missing_files)}")
                    has_all_files = False
            if not has_all_files:
                incomplete_seeds.append(seed)

    if len(incomplete_seeds) > 0:
        print(f"Removing incomplete result seeds: {', '.join(incomplete_seeds)}")
        for seed in incomplete_seeds:
            seed_bins.pop(seed)

    print(f"Found {len(seed_bins)} seeds, with all result files")

    for seed, dirs in seed_bins.items():
        # for each group for each ML method output selected features
        for dir in dirs:
            group = regex.search(dir.name).group(2)
            path = dir / ("all_model_feature_rankings_" + group + ".csv")

if __name__ == "__main__":
    main()
