import matplotlib.pyplot as plt
import pandas as pd
import re
import seaborn as sns
from file_utils import get_named_files
from collections import OrderedDict

dirname_regex = re.compile("^([0-9]+)_(G[0-3])$")

def get_dmo_type(values, dmo_name_index):
    value = values.iloc[dmo_name_index]
    if value in ['n_days_w', 'walkdur_all_sum_w', 'wbsteps_all_sum_w']:
        return 'amount'
    if value in ['wb_all_sum_w', 'wb_10_sum_w', 'wb_30_sum_w', 'wb_60_sum_w', 'wbdur_all_p90_w', 'wbdur_all_avg_w']:
        return 'pattern'
    if value in ['ws_30_p90_w', 'ws_1030_avg_w', 'ws_10_p90_w',  'ws_30_avg_w', 'strlen_1030_avg_w', 'strlen_30_avg_w']:
        return 'pace'
    if value in ['cadence_all_avg_w', 'cadence_30_avg_w', 'cadence_30_p90_w',  'strdur_all_avg_w', 'strdur_30_avg_w']:
        return 'rhythm'
    if value in ['wbdur_all_var_w', 'cadence_all_var_w', 'strdur_all_var_w','ws_30_var_w', 'strlen_30_var_w']:
        return 'variability'
    # if value in ['age', 'gender', 'time_since_diag', 'time_since_onset']:
    return 'other'


def output_selected_features(seed_bins, best_ml):
    best_ml_fs = {}

    sf_group_ml_sum = {}
    sf_group_ml = {}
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
                if group in sf_group_ml_sum:
                    if ml_type in sf_group_ml_sum[group]:
                        sf_group_ml_sum[group][ml_type] = sf_group_ml_sum[group][ml_type].add(sf_ml, fill_value=0).astype(int)
                        sf_group_ml[group][ml_type] = pd.concat([sf_group_ml[group][ml_type], sf_ml])
                    else:
                        sf_group_ml_sum[group][ml_type] = sf_ml
                        sf_group_ml[group][ml_type] = sf_ml
                else:
                    sf_group_ml_sum[group] = {}
                    sf_group_ml_sum[group][ml_type] = sf_ml
                    sf_group_ml[group] = {}
                    sf_group_ml[group][ml_type] = sf_ml

    with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
        for group, ml_types in sf_group_ml_sum.items():
            print(group)
            for ml_type, sf in ml_types.items():
                print('\n' + ml_type)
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

        best_group_ml = None
        for group, best_fs in best_ml_fs.items():
            for fs in best_fs:
                fs.rename(index={fs.index[0]: group + " " + fs.index[0]}, inplace=True)
                if best_group_ml is None:
                    best_group_ml = fs
                else:
                    best_group_ml = pd.concat([best_group_ml, fs])
        best_group_ml = best_group_ml.fillna(0).astype(int)
        best_group_ml = best_group_ml.transpose()
        # move index to first column
        best_group_ml = best_group_ml.reset_index()
        dmo_types = best_group_ml.apply(get_dmo_type, args=tuple([0,]), axis=1)
        best_group_ml.insert(loc=0, column='dmo_type', value=dmo_types)
        best_group_ml.set_index(['dmo_type', 'index'], inplace=True)
        best_group_ml = best_group_ml.sort_index()

        print('\n')
        print(best_group_ml)

        plt.figure(figsize=(8, 8))
        plt.subplots_adjust(left=0.35) # make room for x-tick labels
        plt.rcParams["font.family"] = "Courier"

        ax = plt.subplot()

        # sns.heatmap(best_group_ml, fmt='', cmap='Blues', ax=ax, cbar=False, annot_kws={"size": 14})
        sns.heatmap(best_group_ml, ax=ax, annot=True, cmap="YlGnBu")

        ylabel_mapping = OrderedDict()
        dmo_type_width = 0
        dmo_width = 0
        for dmo_type, dmo in best_group_ml.index:
            ylabel_mapping.setdefault(dmo_type, [])
            ylabel_mapping[dmo_type].append(dmo)
            if (dmo_type_width < len(dmo_type)):
                dmo_type_width = len(dmo_type)
            if (dmo_width < len(dmo)):
                dmo_width = len(dmo)

        hline = []
        new_ylabels = []
        for dmo_type, dmo_list in ylabel_mapping.items():
            dmo_list[0] = f"{dmo_type:<{dmo_type_width}} - {dmo_list[0]:>{dmo_width}}"
            new_ylabels.extend(dmo_list)

            if hline:
                hline.append(len(dmo_list) + hline[-1])
            else:
                hline.append(len(dmo_list))

        ax.hlines(hline, xmin=-1, xmax=len(best_group_ml), color="black", linewidth=2)
        ax.set_yticklabels(new_ylabels)

        plt.show()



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

    output_selected_features(seed_bins, best_ml)


if __name__ == "__main__":
    main()
