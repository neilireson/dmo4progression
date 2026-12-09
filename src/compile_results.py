import matplotlib.pyplot as plt
import pandas as pd
import re
import seaborn as sns
from file_utils import get_named_files

dirname_regex = re.compile("^([0-9]+)_(G[0-3])$")


def output_selected_features(seed_bins):
    sf_sum = {}
    for seed, dirs in seed_bins.items():
        # for each group for each ML method output selected features
        for dir in dirs:
            group = dirname_regex.search(dir.name).group(2)
            path = dir / ("all_model_selected_features_" + group + ".csv")
            sf = pd.read_csv(path, index_col=0)
            sf = sf.fillna(0).astype(int)
            ml_types = sf.index.to_list()
            for ml_type in ml_types:
                sf_ml = sf.loc[[ml_type]]
                sf_ml.rename(index={ml_type: group}, inplace=True)
                if ml_type in sf_sum:
                    if group in sf_sum[ml_type].index:
                        sf_sum[ml_type] = sf_sum[ml_type].add(sf_ml, fill_value=0).astype(int)
                    else:
                        sf_sum[ml_type] = pd.concat([sf_sum[ml_type], sf_ml])
                else:
                    sf_sum[ml_type] = sf_ml

    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
        for ml_type, sf in sf_sum.items():
            print(ml_type)
            # find columns containing all zeros
            unused_cols = sf.columns[(sf == 0).all(axis=0)].tolist()
            print('Unused dmos: ', unused_cols)
            sf.drop(unused_cols, axis=1, inplace=True)
            print(sf)


def output_selected_features2(seed_bins, best_ml):
    best_ml_fs = {}

    sf_sum = {}
    for seed, dirs in seed_bins.items():
        # for each group for each ML method output selected features
        for dir in dirs:
            group = dirname_regex.search(dir.name).group(2)
            path = dir / ("all_model_selected_features_" + group + ".csv")
            sf = pd.read_csv(path, index_col=0)
            sf = sf.fillna(0).astype(int)
            ml_types = sf.index.to_list()
            for ml_type in ml_types:
                sf_ml = sf.loc[[ml_type]]
                if ml_type in sf_sum:
                    if group in sf_sum[ml_type]:
                        sf_sum[ml_type][group] = sf_sum[ml_type][group].add(sf_ml, fill_value=0).astype(int)
                    else:
                        sf_sum[ml_type][group] = sf_ml
                else:
                    sf_sum[ml_type] = {}
                    sf_sum[ml_type][group] = sf_ml

    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
        for ml_type, sf_groups in sf_sum.items():
            print('\n' + ml_type)
            for group, sf in sf_groups.items():
                print(group)
                # find columns containing all zeros
                unused_cols = sf.columns[(sf == 0).all(axis=0)].tolist()
                print('Unused dmos: ', unused_cols)
                sf.drop(unused_cols, axis=1, inplace=True)
                print(sf)

                if ml_type in best_ml[group]:
                    index = best_ml[group].index(ml_type)
                    if group not in best_ml_fs:
                        best_ml_fs[group] = [None] * len(best_ml[group])
                    best_ml_fs[group][index] = sf

        return best_ml_fs

def output_test_results(seed_bins, top_n):
    tr_sum = {}
    for seed, dirs in seed_bins.items():
        # for each group for each ML method output selected features
        for dir in dirs:
            group = dirname_regex.search(dir.name).group(2)
            path = dir / ("test_performance_" + group + ".csv")
            tr = pd.read_csv(path, index_col=0)
            tr = tr.fillna(0)
            if group in tr_sum:
                tr_sum[group] = tr_sum[group].add(tr, fill_value=0)
            else:
                tr_sum[group] = tr

    best_ml = {}
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
        for group, tr in tr_sum.items():
            print('\n' + group)
            tr = tr.div(len(seed_bins))
            tr = tr.sort_values(by=["recall_macro_mean"], ascending=False)
            best_ml[group] = [tr.index[i] for i in range(top_n)]
            print(tr)

    return best_ml

def main():
    output_dirs = get_named_files("../output", "*", "^[0-9]+_G[0-3]$")
    if not output_dirs:
        return

    # collect seed values results
    seed_bins = {}
    for output_dir in output_dirs:
        seed = dirname_regex.search(output_dir.name).group(1)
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
                group = dirname_regex.search(dir.name).group(2)
                missing_files = []
                for filename in ("all_model_feature_rankings", "all_model_selected_features",
                                 "hpt_results_log", "test_performance", "best_model_features", "predictions"):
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

    top_n = 3
    best_ml = output_test_results(seed_bins, top_n)
    print(f"Top {top_n} ML methods for each group: {best_ml}")
    print('\n')

    best_ml_fs = output_selected_features2(seed_bins, best_ml)
    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
        best_group_ml = None
        for group, best_fs in best_ml_fs.items():
            for fs in best_fs:
                fs.rename(index={fs.index[0]: group + " " + fs.index[0]}, inplace=True)
                if best_group_ml is None:
                    best_group_ml = fs
                else:
                    best_group_ml = pd.concat([best_group_ml, fs])
        best_group_ml = best_group_ml.fillna(0).astype(int)
        best_group_ml = best_group_ml.transpose().sort_index()
        print('\n')
        print(best_group_ml)

        plt.figure(figsize=(7, 7))
        plt.subplots_adjust(left=0.25) # make room for x-tick labels

        ax = plt.subplot()

        sns.heatmap(best_group_ml, fmt='', cmap='Blues', ax=ax, cbar=False, annot_kws={"size": 14})
        plt.show()


if __name__ == "__main__":
    main()
