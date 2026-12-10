import base64
import json
import os
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from dotenv import load_dotenv
from hash_utils import get_hash

load_dotenv()

# data class for config files. These are read from json files but have default parameters so we only need to specify what we want to overwrite and can change defaults here.
# the dataclass decorator basically just means we don't need boilerplate stuff like __init__ so we can print this object and actually see the config which is nice.
# the goal is to pass this to other files so we can read configs from json files easily and pass them around as one object.
# put your json files in the "experiments" folder.
# other files have been edited to accept this object and everything seems to work - all I did was swap "params" with "cfg" everywhere and wrap top-level code in functions

@dataclass
class ExperimentConfig:
    # Random number state - first so easy to change
    random_state: int = 42

    experiment_name: str = ''

    # Data version
    data_version: str = os.getenv('DATA_VERSION', 'V1.0.0')

    # Progression and EDSS groups
    progression_select: str = 'first'
    scoring: str = 'recall_macro'
    edss_group_scores: dict = field(default_factory=lambda: {
        'G0': [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0],
        'G1': [3.0, 3.5, 4.0],
        'G2': [4.5, 5.0, 5.5],
        'G3': [6.0, 6.5, 7.0]
    })
    edss_group_type: str = 'G0'
    min_progression_points: int = 2
    data_row_type: str = 'participant'

    # Features and model selection
    drop_DMO_features: bool = False
    drop_non_DMO_features: bool = False
    drop_features_as_predictors: list = field(default_factory=lambda: ['edfscr1l'])
    model_names_ordered: list = field(default_factory=lambda: ['SVM', 'MLP', 'KNN', 'LR', 'DT', 'RF', 'XGB'])
    model_types: list = field(default_factory=lambda: ['SVM', 'KNN', 'LR', 'DT', 'RF', 'XGB', 'MLP'])

    # Cross-validation and feature selection
    n_splits: int = 5 # prod=5, test=2
    n_repeats: int = 20 # prod=20, test=2
    feature_selection_type: str = 'sfs2'
    fs_n_jobs: int = -2
    mi_threshold: float = 0.0
    sfs_verbose: int = 1
    sfs_forward: bool = True
    sfs_floating: bool = True
    sfs_min_features: int = 1
    sfs_max_features: int = 15
    sfs_do_hpt: bool = False
    sfs_hpt_n_iter: int = 1
    sfs_hpt_verbose: int = 0
    sfs_hpt_n_jobs: int = 5
    sfs_hpt_n_repeats: int = 1
    sfs2_verbose: int = 0
    sfs2_restarts: int = 20 # prod=20, test=2
    sfs2_repeats: int = 5 # prod=5, test=2
    sfs2_max_k: int = 10

    # Hyperparameter tuning
    do_data_sampling: bool = False
    do_hpt: bool = True # prod=True, test=False
    model_hpt_type: dict = field(default_factory=lambda: {
        'SVM': 'grid', 'MLP': 'bayes', 'KNN': 'grid',
        'LR': 'grid', 'DT': 'grid', 'RF': 'grid', 'XGB': 'bayes'
    })
    hpt_n_jobs: int = -2
    hpt_n_iter: int = 20
    hpt_verbose: int = 0

    # Visualization flags (False because plt.show() blocks code until you close the window)
    show_plots: bool = False
    show_data_distributions: bool = False
    show_feature_analysis: bool = False
    show_mi_feature_selection: bool = False
    show_cluster_feature_selection: bool = False
    show_pca_feature_selection: bool = False
    show_rfe_feature_selection: bool = False
    show_sfs_feature_selection: bool = False
    show_feature_agglomeration: bool = False
    show_redundant_features: bool = False

    def __post_init__(self):
        # Make output directory for each experiment
        self.output_dir = Path(os.getenv('OUTPUT_DIR', '../output/')) / self.get_experiment_name()
        self.output_dir.mkdir(parents=True, exist_ok=False)
        self.fig_save_dir = str(self.output_dir) + "/"

        random.seed(self.random_state)
        self.base_data_dir: str = os.getenv('DATA_DIR', '../Dataset/')
        self.data_dir = f"{self.base_data_dir}/{self.data_version}/"
        self.config_path = Path(f"../config/{self.data_version}")
        self.edss_group_names = list(self.edss_group_scores.keys())

        if self.data_version == 'V7.3':
            self.data_file = 'MS_dataset_v.7.3.csv'
            self.dmo_data_dir_suffix = ' Aggregated DMO Data_V7.3'
            self.dmo_data_file_suffix = '-weekly_agg_all-21-01-2026.csv'
            self.participant_id_var = 'local.participant'
            self.dmo_participant_id_var = 'participant_id'
            self.dmo_visit_var = 'visit_type'
        elif self.data_version == 'V1.0.0':
            self.data_file = 'MS_dataset.csv'
            self.dmo_data_dir_suffix = '_Aggregated_DMO_Data'
            self.dmo_data_file_suffix = '-weekly_agg_all.csv'
            self.participant_id_var = 'participantid'
            self.dmo_participant_id_var = 'participantid'
            self.dmo_visit_var = 'visit_number'
        else:
            raise ValueError(f'Data version not supported: {self.data_version}')


    def get_experiment_name(self):
        return self.experiment_name if bool(self.experiment_name) \
            else base64.urlsafe_b64encode(get_hash(self)).decode('utf-8')

    def min_increase_for_progression(self, edss_score):
        return 1.0 if edss_score <= 5.5 else 0.5

    @classmethod
    def from_json(cls, json_path: Path):
        with open(json_path, 'r') as f:
            overrides = json.load(f)
        # Experiment name defaults to JSON file name, if not specified inside the file
        overrides.setdefault('experiment_name', json_path.stem)
        return cls(**overrides)

    def save_to_output(self):
        # Saves the configuration into the experiment output folder
        serializable_dict = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(self).items()}
        with open(self.output_dir / "experiment_config.json", "w") as f:
            json.dump(serializable_dict, f, indent=4)