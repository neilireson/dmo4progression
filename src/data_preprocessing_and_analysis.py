#####################################################
# imports
#####################################################

import os
import inspect
import warnings
from collections import defaultdict
from timeit import default_timer as timer

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pauc
import seaborn as sns
import statsmodels.api as sm

from imblearn.metrics import sensitivity_score, specificity_score
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline

from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs

from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr, ttest_rel, t

from sklearn import set_config
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel, mutual_info_classif, RFECV
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    precision_score, recall_score, accuracy_score, f1_score,
    classification_report, confusion_matrix, silhouette_score,
    roc_auc_score, roc_curve, auc
)
from sklearn.model_selection import (
    train_test_split, GridSearchCV, ParameterGrid,
    RepeatedStratifiedKFold, StratifiedKFold
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from skopt import BayesSearchCV
from xgboost import XGBClassifier

from parameters import ExperimentConfig
from load_data import load_ms_data
from calc_progression import get_progression_data
from calc_transition import get_transitions

#####################################################
# library settings
#####################################################

set_config(transform_output='pandas')
np.set_printoptions(legacy='1.25')
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'

# weight classes evenly, or use RandomOverSampler if parameter not available. Use 'None' to disable class weighting.
class_weight = 'balanced'


class MLPClassifierWrapper(MLPClassifier):
    def _fit(self, X, y, sample_weight=None, incremental=False):
        if sample_weight is None and class_weight == 'balanced':
            sample_weight = compute_sample_weight(class_weight='balanced', y=y)
        super()._fit(X, y, sample_weight=sample_weight, incremental=incremental)


def get_fixed_features(cfg: ExperimentConfig):
    fixed_feature_sets = {}
    csv_files = list(cfg.config_path.glob("*feature_rankings_G[0-3].csv"))
    for file in csv_files:
        group = str(file).split(".")[-2].split("_")[-1]
        fixed_feature_sets.update({group: {}})
        best_features_csv = pd.read_csv(os.path.join(cfg.config_path, "all_model_feature_rankings_" + group + ".csv"))
        relevant_cols = best_features_csv.columns.drop(["Rank", "Feature"])
        for col in relevant_cols:
            name = col.split("_")[-1]
            features = best_features_csv[best_features_csv[col].isna() == False]["Feature"].to_list()
            fixed_feature_sets[group].update({name: features})

    return fixed_feature_sets


def get_initial_params(cfg: ExperimentConfig):
    initial_params = {}
    hp_dtypes_dict = {
        "classifier__n_neighbors": 'Int64',
        "classifier__p": 'Int64',
        "classifier__leaf_size": 'Int64',
        "classifier__max_depth": 'Int64',
        "classifier__min_samples_split": 'Int64',
        "classifier__min_samples_leaf": 'Int64',
        "classifier__n_estimators": 'Int64',
        "classifier__min_child_weight": 'Int64'
    }
    converters = {
        'classifier__hidden_layer_sizes': lambda x: np.nan if x == '' else [int(float(i)) for i in x.translate(
            {ord(c): None for c in '()'}).split(',') if i]
    }
    csv_files = list(cfg.config_path.glob("*results_log_G[0-3].csv"))
    for file in csv_files:
        group = str(file).split(".")[-2].split("_")[-1]
        initial_params.update({group: {}})
        file_path = os.path.join(cfg.config_path, "hpt_results_log_" + group + ".csv")
        best_params_csv = pd.read_csv(file_path, dtype=hp_dtypes_dict, converters=converters)
        relevant_cols = best_params_csv.drop(columns=["search_type", "best_score"])
        relevant_cols.columns = [col.split("__")[-1] for col in relevant_cols.columns]
        for index, row in relevant_cols.iterrows():
            row = row.dropna()
            name = row["model_type"]
            features = row.drop(["model_type"])
            initial_params[group].update({name: {}})
            for feature, value in features.items():
                initial_params[group][name].update({feature: value})

    return initial_params


def set_params(model, model_params):
    for k, v in model_params.items():
        model.set_params(**{k: v})


def setInitialParams(model, model_type, default_params, group_params):
    if model_type in default_params and default_params[model_type] is not None:
        set_params(model, default_params[model_type])

    if model_type in group_params and group_params[model_type] is not None:
        set_params(model, group_params[model_type])


svm_Cs = [0.1, 0.5, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 2.0]
svm_gammas = ['scale', 'auto', 0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
svm_degrees = [1, 2, 3, 4, 5]


def get_svm(cfg: ExperimentConfig, default_params, group_params):
    svc = SVC(random_state=cfg.random_state, class_weight=class_weight)
    setInitialParams(svc, 'SVM', default_params, group_params)

    return Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', svc)
    ])


def get_svm_search_params(prefix=None):
    if prefix is None:
        prefix = 'classifier__'
    return [
        {prefix + 'C': svm_Cs, prefix + 'kernel': ['linear']},
        {prefix + 'C': svm_Cs, prefix + 'kernel': ['rbf'], prefix + 'gamma': ['scale']},
        {prefix + 'C': svm_Cs, prefix + 'kernel': ['sigmoid'], prefix + 'gamma': svm_gammas},
        {prefix + 'C': svm_Cs, prefix + 'kernel': ['poly'], prefix + 'gamma': svm_gammas,
         prefix + 'degree': svm_degrees}
    ]


def get_knn(cfg: ExperimentConfig, default_params, group_params):
    knn = KNeighborsClassifier()
    setInitialParams(knn, 'KNN', default_params, group_params)

    return Pipeline([
        ('sampler', RandomOverSampler(random_state=cfg.random_state)),
        ('scaler', MinMaxScaler()),
        ('classifier', knn)
    ]) if class_weight == 'balanced' else Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', knn)
    ])


knn_neighbors = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
knn_ps = [1, 2]
knn_leaf_sizes = [5, 10, 20, 30, 40, 50]
knn_metrics = ['euclidean']
knn_kdtree_metrics = ['euclidean']
knn_balltree_metrics = ['euclidean']


def get_knn_search_params(prefix=None):
    if prefix is None:
        prefix = 'classifier__'
    return [
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['uniform'],
         prefix + 'algorithm': ['brute']},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['uniform'],
         prefix + 'algorithm': ['ball_tree', 'kd_tree'], prefix + 'leaf_size': knn_leaf_sizes},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['distance'],
         prefix + 'metric': ['minkowski'], prefix + 'p': knn_ps,
         prefix + 'algorithm': ['brute']},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['distance'],
         prefix + 'metric': ['minkowski'], prefix + 'p': knn_ps,
         prefix + 'algorithm': ['ball_tree', 'kd_tree'], prefix + 'leaf_size': knn_leaf_sizes},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['distance'],
         prefix + 'metric': knn_metrics, prefix + 'algorithm': ['brute']},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['distance'],
         prefix + 'metric': ['minkowski'], prefix + 'p': knn_ps,
         prefix + 'algorithm': ['ball_tree'], prefix + 'leaf_size': knn_leaf_sizes},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['distance'],
         prefix + 'metric': knn_balltree_metrics, prefix + 'algorithm': ['ball_tree'],
         prefix + 'leaf_size': knn_leaf_sizes},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['distance'],
         prefix + 'metric': ['minkowski'], prefix + 'p': knn_ps,
         prefix + 'algorithm': ['kd_tree'], prefix + 'leaf_size': knn_leaf_sizes},
        {prefix + 'n_neighbors': knn_neighbors, prefix + 'weights': ['distance'],
         prefix + 'metric': knn_kdtree_metrics, prefix + 'algorithm': ['kd_tree'],
         prefix + 'leaf_size': knn_leaf_sizes}
    ]


def get_mlp(cfg: ExperimentConfig, default_params, group_params):
    mlp = MLPClassifierWrapper(random_state=cfg.random_state, max_iter=1000)
    setInitialParams(mlp, 'MLP', default_params, group_params)

    return Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', mlp)
    ])


def get_mlp_search_params(prefix=None):
    if prefix is None:
        prefix = 'classifier__'
    return [
        {prefix + 'hidden_layer_sizes': [50, 100],
         prefix + 'activation': ['logistic', 'tanh', 'relu'],
         prefix + 'solver': ['lbfgs', 'sgd', 'adam'],
         prefix + 'alpha': [0.0001, 0.001, 0.01, 0.05],
         prefix + 'learning_rate': ['constant', 'invscaling', 'adaptive'],
         prefix + 'learning_rate_init': [0.0001, 0.001, 0.01, 0.1]
         }
    ]


def get_lr(cfg: ExperimentConfig, default_params, group_params):
    lr = LogisticRegression(random_state=cfg.random_state, solver='saga', max_iter=5000, class_weight=class_weight)
    setInitialParams(lr, 'LR', default_params, group_params)

    return Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', lr)
    ])


def get_lr_search_params(prefix=None):
    if prefix is None:
        prefix = 'classifier__'
    return [
        {prefix + 'solver': ['liblinear'],
         prefix + 'penalty': ['l1', 'l2'],
         prefix + 'C': [0.1, 0.5, 1.0, 1.5, 2.0, 3.0],
         prefix + 'fit_intercept': [True, False]
         },
        {prefix + 'solver': ['sag', 'lbfgs', 'newton-cg'],
         prefix + 'penalty': ['l2'],
         prefix + 'C': [0.1, 0.5, 1.0, 1.5, 2.0, 3.0],
         prefix + 'fit_intercept': [True, False]
         },
        {prefix + 'solver': ['saga'],
         prefix + 'penalty': ['elasticnet'],
         prefix + 'C': [0.1, 0.5, 1.0, 1.5, 2.0, 3.0],
         prefix + 'fit_intercept': [True, False],
         prefix + 'l1_ratio': [0, 0.5, 1]
         }
    ]


def get_dt(cfg: ExperimentConfig, default_params, group_params):
    dt = DecisionTreeClassifier(random_state=cfg.random_state, class_weight=class_weight)
    setInitialParams(dt, 'DT', default_params, group_params)

    return Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', dt)
    ])


def get_dt_search_params(prefix=None):
    if prefix is None:
        prefix = 'classifier__'
    return [
        {prefix + 'criterion': ['gini', 'entropy'],
         prefix + 'max_depth': [5, 10, 15],
         prefix + 'min_samples_split': [2, 4, 6],
         prefix + 'min_samples_leaf': [1, 3, 5],
         prefix + 'max_features': ['sqrt', 'log2', None],
         prefix + 'ccp_alpha': [0.0, 0.1]
         }
    ]


def get_rf(cfg: ExperimentConfig, default_params, group_params):
    rf = RandomForestClassifier(random_state=cfg.random_state, class_weight=class_weight)
    setInitialParams(rf, 'RF', default_params, group_params)

    return Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', rf)
    ])


def get_rf_search_params(prefix=None):
    if prefix is None:
        prefix = 'classifier__'
    return [
        {prefix + 'n_estimators': [50, 100, 200],
         prefix + 'max_depth': [5, 10, 15],
         prefix + 'min_samples_split': [2, 4, 6],
         prefix + 'min_samples_leaf': [1, 3, 5],
         prefix + 'max_features': ['sqrt', 'log2', None],
         prefix + 'bootstrap': [True, False],
         prefix + 'criterion': ['gini', 'entropy']
         }
    ]


def get_xgb(cfg: ExperimentConfig, default_params, group_params):
    xgb = XGBClassifier(random_state=cfg.random_state, use_label_encoder=False,
                        eval_metric='logloss', class_weight=class_weight)
    setInitialParams(xgb, 'XGB', default_params, group_params)

    return Pipeline([
        ('scaler', MinMaxScaler()),
        ('classifier', xgb)
    ])


def get_xgb_search_params(prefix=None):
    if prefix is None:
        prefix = 'classifier__'
    return [
        {prefix + 'n_estimators': [50, 100, 200, 500, 1000],
         prefix + 'learning_rate': [0.6, 0.8, 1.0],
         prefix + 'max_depth': [3, 5, 7, 9],
         prefix + 'min_child_weight': [3, 5, 7, 9],
         prefix + 'gamma': [i / 10.0 for i in range(0, 5)],
         prefix + 'subsample': [i / 10.0 for i in range(6, 10)],
         prefix + 'colsample_bytree': [i / 10.0 for i in range(6, 10)],
         prefix + 'reg_alpha': [1e-5, 1e-2, 0.1],
         prefix + 'reg_lambda': [1e-5, 1e-2, 0.1]
         }
    ]


def get_model(model_type, cfg: ExperimentConfig, default_params, group_params):
    match model_type:
        case 'SVM':
            return get_svm(cfg, default_params, group_params)
        case 'XGB':
            return get_xgb(cfg, default_params, group_params)
        case 'KNN':
            return get_knn(cfg, default_params, group_params)
        case 'MLP':
            return get_mlp(cfg, default_params, group_params)
        case 'DT':
            return get_dt(cfg, default_params, group_params)
        case 'LR':
            return get_lr(cfg, default_params, group_params)
        case 'RF':
            return get_rf(cfg, default_params, group_params)
        case _:
            raise Exception('Unknown model type: ', model_type)


def get_model_search_params(model_type, prefix=None):
    match model_type:
        case 'SVM':
            return get_svm_search_params(prefix=prefix)
        case 'KNN':
            return get_knn_search_params(prefix=prefix)
        case 'MLP':
            return get_mlp_search_params(prefix=prefix)
        case 'DT':
            return get_dt_search_params(prefix=prefix)
        case 'LR':
            return get_lr_search_params(prefix=prefix)
        case 'RF':
            return get_rf_search_params(prefix=prefix)
        case 'XGB':
            return get_xgb_search_params(prefix=prefix)
        case _:
            raise Exception('Unknown model type: ', model_type)


######################################################################
# Hyper Parameter Tuning
######################################################################

def get_sfs_bayes_search(model, search_params, cfg: ExperimentConfig):
    return BayesSearchCV(
        model,
        search_params,
        n_iter=cfg.sfs_hpt_n_iter,
        random_state=cfg.random_state,
        verbose=cfg.sfs_hpt_verbose,
        n_jobs=cfg.sfs_hpt_n_jobs,
        cv=RepeatedStratifiedKFold(n_splits=cfg.n_splits,
                                   n_repeats=cfg.n_repeats,
                                   random_state=cfg.random_state),
        scoring=cfg.scoring
    )


def get_bayes_search(model, search_params, cfg: ExperimentConfig, n_iter=None):
    if n_iter is None:
        n_iter = cfg.hpt_n_iter
    return BayesSearchCV(
        model,
        search_params,
        n_iter=n_iter,
        random_state=cfg.random_state,
        verbose=cfg.hpt_verbose,
        n_jobs=cfg.hpt_n_jobs,
        cv=RepeatedStratifiedKFold(n_splits=cfg.n_splits,
                                   n_repeats=cfg.n_repeats,
                                   random_state=cfg.random_state),
        scoring=cfg.scoring
    )


def get_grid_search(model, search_params, cfg: ExperimentConfig):
    return GridSearchCV(
        model,
        search_params,
        verbose=cfg.hpt_verbose,
        n_jobs=cfg.hpt_n_jobs,
        cv=RepeatedStratifiedKFold(n_splits=cfg.n_splits,
                                   n_repeats=cfg.n_repeats,
                                   random_state=cfg.random_state),
        scoring=cfg.scoring
    )


###################################################################
# Utility functions for cross-validation and results
###################################################################

def has_parameter(obj, param_name):
    sig = inspect.signature(obj)
    for param in sig.parameters.values():
        if param.name is param_name:
            return True
    return False


def replace_index(things, index):
    if isinstance(things, pd.Series):
        things.index = index
    else:
        things = pd.Series(things, index)
    return things


def get_metric_dict() -> dict:
    return {
        'sensitivity': [],
        'specificity': [],
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'precision_macro': [],
        'recall_macro': [],
        'f1_macro': [],
        'auc': []
    }


def get_metrics_from_prediction(actual, predicted, score):
    return {
        'sensitivity': sensitivity_score(actual, predicted),
        'specificity': specificity_score(actual, predicted),
        'accuracy': accuracy_score(actual, predicted),
        'precision': precision_score(actual, predicted),
        'recall': recall_score(actual, predicted),
        'f1': f1_score(actual, predicted),
        'precision_macro': precision_score(actual, predicted, average='macro', zero_division=0),
        'recall_macro': recall_score(actual, predicted, average='macro', zero_division=0),
        'f1_macro': f1_score(actual, predicted, average='macro', zero_division=0),
        'auc': roc_auc_score(actual, score, average='macro') if score is not None else 0
    }


def do_cv(model, X_data, y_data, cfg: ExperimentConfig, n_splits=None, n_repeats=None,
          random_state=None, quiet=False, probability=False):
    n_splits = n_splits or cfg.n_splits
    n_repeats = n_repeats or cfg.n_repeats
    random_state = cfg.random_state if random_state is None else random_state

    iteration_metrics = get_metric_dict()
    fold_metrics = get_metric_dict()
    combined_cm = None
    combined_y_test = None
    combined_y_pred = None
    combined_y_pred_prob = None
    all_folds_y_test = None
    all_folds_y_pred = None
    all_folds_y_pred_prob = None
    kf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    for i, (train_split_indices, test_split_indices) in enumerate(kf.split(X_data, y_data)):
        fold = i % n_splits
        iteration = int(i / n_splits)

        X_train_split = X_data.iloc[train_split_indices]
        X_test_split = X_data.iloc[test_split_indices]
        y_train_split = y_data.iloc[train_split_indices]
        y_test_split = y_data.iloc[test_split_indices]

        model.fit(X_train_split, y_train_split)

        y_pred = model.predict(X_test_split)
        y_pred_prob = model.predict_proba(X_test_split)[:, 1] if probability else None

        if isinstance(y_test_split.index, pd.MultiIndex):
            y_test_index = y_test_split.index
        else:
            tuples = [(idx, fold, iteration) for idx in y_test_split.index]
            y_test_index = pd.MultiIndex.from_tuples(tuples, names=["id", "fold", "iteration"])
            y_test_split.index = y_test_index

        y_pred = replace_index(y_pred, y_test_index)
        if y_pred_prob is not None:
            y_pred_prob = replace_index(y_pred_prob, y_test_index)

        metrics = get_metrics_from_prediction(y_test_split, y_pred, y_pred_prob)
        for k in metrics.keys():
            fold_metrics[k].append(metrics[k])

        if not quiet:
            print(f'Fold {i}')
            print(f'accuracy: {metrics["accuracy"]:.2f}')
            print(f'precision_macro: {metrics["precision_macro"]:.2f}')
            print(f'recall_macro: {metrics["recall_macro"]:.2f}')
            print(f'f1_macro: {metrics["f1_macro"]:.2f}')

        cm = confusion_matrix(y_test_split, y_pred)
        combined_cm = cm if combined_cm is None else combined_cm + cm
        combined_y_test = y_test_split if combined_y_test is None else pd.concat([combined_y_test, y_test_split])
        combined_y_pred = y_pred if combined_y_pred is None else pd.concat([combined_y_pred, y_pred])
        if y_pred_prob is not None:
            combined_y_pred_prob = y_pred_prob if combined_y_pred_prob is None \
                else pd.concat([combined_y_pred_prob, y_pred_prob])

        all_folds_y_test = y_test_split if all_folds_y_test is None else pd.concat([all_folds_y_test, y_test_split])
        all_folds_y_pred = y_pred if all_folds_y_pred is None else pd.concat([all_folds_y_pred, y_pred])
        if y_pred_prob is not None:
            all_folds_y_pred_prob = y_pred_prob if all_folds_y_pred_prob is None \
                else pd.concat([all_folds_y_pred_prob, y_pred_prob])

        if i != 0 and (i + 1) % n_splits == 0:
            metrics = get_metrics_from_prediction(all_folds_y_test, all_folds_y_pred, all_folds_y_pred_prob)
            for k in metrics.keys():
                iteration_metrics[k].append(metrics[k])
            all_folds_y_test = None
            all_folds_y_pred = None
            all_folds_y_pred_prob = None

    if not quiet:
        print('-' * 50)
        print(
            f'mean accuracy = {np.mean(fold_metrics["accuracy"]):.2f}\u00B1{np.std(fold_metrics["accuracy"]):.2f}')
        print(
            f'mean macro precision = {np.mean(fold_metrics["precision_macro"]):.2f}\u00B1{np.std(fold_metrics["precision_macro"]):.2f}')
        print(
            f'mean macro recall = {np.mean(fold_metrics["recall_macro"]):.2f}\u00B1{np.std(fold_metrics["recall_macro"]):.2f}')
        print(
            f'mean macro f1 = {np.mean(fold_metrics["f1_macro"]):.2f}\u00B1{np.std(fold_metrics["f1_macro"]):.2f}')
        print('-' * 50)
    return combined_cm, combined_y_test, combined_y_pred, combined_y_pred_prob, fold_metrics, iteration_metrics


def display_cm(cm, cfg: ExperimentConfig, fig_name=None, class_names=None):
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_perc = np.divide(cm.astype('float'), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    labels = np.array([
        f"{count}\n({perc:.1%})" for count, perc in zip(cm.flatten(), cm_perc.flatten())
    ]).reshape(cm.shape)

    df_cm = pd.DataFrame(cm_perc, index=class_names, columns=class_names)

    plt.figure(figsize=(7, 7))
    ax = plt.subplot()

    sns.heatmap(df_cm, annot=labels, fmt='', cmap='Blues', ax=ax, cbar=False, annot_kws={"size": 14})

    ax.set_xlabel('Predicted labels', fontsize=14)
    ax.set_ylabel('True labels', fontsize=14)

    ax.xaxis.set_ticklabels(class_names)
    ax.yaxis.set_ticklabels(class_names)
    ax.tick_params(axis='both', which='major', labelsize=12)

    if fig_name:
        plt.title(fig_name, fontsize=16)
        plt.savefig(f"{cfg.fig_save_dir}{fig_name}_{cfg.edss_group_type}.png", bbox_inches='tight')

    if cfg.show_plots:
        plt.show()
    plt.close('all')


###################################################################
# Functions for feature selection and analysis
###################################################################

def plot_permutation_importance(clf, X, y, ax, cfg: ExperimentConfig, indexes=None):
    result = permutation_importance(clf, X, y, n_repeats=10, random_state=cfg.random_state, n_jobs=cfg.fs_n_jobs)
    if indexes is not None:
        perm_sorted_idx = indexes
    else:
        perm_sorted_idx = result.importances_mean.argsort()

    tick_labels_dict = {'tick_labels': X.columns[perm_sorted_idx]}
    ax.boxplot(result.importances[perm_sorted_idx].T, vert=False, **tick_labels_dict)
    ax.axvline(x=0, color='k', linestyle='--')
    return ax


def rf_combine_feature_analysis(X, y, cfg: ExperimentConfig):
    clf = RandomForestClassifier(n_estimators=100, random_state=cfg.random_state)
    clf.fit(X, y)

    mdi_importances = pd.Series(clf.feature_importances_, index=X.columns)
    tree_importance_sorted_idx = np.argsort(clf.feature_importances_)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
    mdi_importances.sort_values().plot.barh(ax=ax1)
    ax1.set_xlabel('Gini importance')
    plot_permutation_importance(clf, X, y, ax2, cfg, tree_importance_sorted_idx)
    ax2.set_xlabel('Decrease in accuracy score')
    fig.suptitle('Impurity-based vs. permutation importance on multicollinear features (train set)')
    fig.tight_layout()
    plt.savefig(f"{cfg.fig_save_dir}rm_combined_feature_analysis_{cfg.edss_group_type}.png")
    if cfg.show_plots:
        plt.show()
    plt.close('all')

    return mdi_importances.sort_values(ascending=False).index.tolist()


def mi_feature_selection(X, y, cfg: ExperimentConfig):
    pearson_corr = X.corrwith(y).sort_values(ascending=False)
    print(pearson_corr)

    mi = mutual_info_classif(X, y, random_state=cfg.random_state, n_jobs=cfg.fs_n_jobs)
    mi = pd.Series(data=mi, index=X.columns).sort_values(ascending=False)
    mi.plot(kind='bar')
    plt.title('Feature importance via mutual information')
    plt.savefig(f"{cfg.fig_save_dir}mi_feature_selection_{cfg.edss_group_type}.png")
    if cfg.show_plots:
        plt.show()
    plt.close('all')

    ranking = mi.index.tolist()
    mi = mi[lambda x: x > cfg.mi_threshold]
    X_filtered = X[mi.index]

    return X_filtered, ranking


def fi(X, y, model, cfg: ExperimentConfig, threshold=0.0):
    model.fit(X, y)
    feature_names = np.array(X.columns)
    importance = pd.Series(data=np.abs(model.coef_[0] if model.coef_.ndim > 1 else model.coef_),
                           index=feature_names).sort_values(ascending=False)
    importance.plot(kind='bar')
    plt.title('Feature importance via coefficients: ' + type(model).__name__)
    plt.savefig(f"{cfg.fig_save_dir}feature_importance_coeff_{cfg.edss_group_type}.png")
    if cfg.show_plots:
        plt.show()
    plt.close('all')

    sfm = SelectFromModel(model, threshold=threshold).fit(X, y)
    print(f'Features selected by SelectFromModel above threshold {threshold}: {feature_names[sfm.get_support()]}')

    return importance.index.tolist()


def show_correlation(X, cfg: ExperimentConfig):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 8))
    corr = spearmanr(X).statistic

    corr = (corr + corr.T) / 2
    np.fill_diagonal(corr, 1)

    distance_matrix = 1 - np.abs(corr)
    dist_linkage = hierarchy.ward(squareform(distance_matrix))
    dendro = hierarchy.dendrogram(
        dist_linkage, labels=X.columns.to_list(), ax=ax1, leaf_rotation=90
    )
    dendro_idx = np.arange(0, len(dendro['ivl']))

    ax2.imshow(corr[dendro['leaves'], :][:, dendro['leaves']])
    ax2.set_xticks(dendro_idx)
    ax2.set_yticks(dendro_idx)
    ax2.set_xticklabels(dendro['ivl'], rotation='vertical')
    ax2.set_yticklabels(dendro['ivl'])
    fig.tight_layout()
    plt.savefig(f"{cfg.fig_save_dir}spearman_correlation_{cfg.edss_group_type}.png")
    if cfg.show_plots:
        plt.show()
    plt.close('all')

    return dist_linkage


def cluster_selection(X, y, dist_linkage, cfg: ExperimentConfig, threshold=0.05):
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=cfg.random_state, train_size=0.5)

    clf = RandomForestClassifier(n_estimators=100, random_state=cfg.random_state)
    clf.fit(X_train, y_train)
    print(f'Baseline accuracy on test data: {clf.score(X_test, y_test):.2}')

    cluster_ids = hierarchy.fcluster(dist_linkage, threshold, criterion='distance')
    cluster_id_to_feature_ids = defaultdict(list)
    for idx, cluster_id in enumerate(cluster_ids):
        cluster_id_to_feature_ids[cluster_id].append(idx)
    selected_features = [v[0] for v in cluster_id_to_feature_ids.values()]
    selected_features_names = X.columns[selected_features]

    X_train_sel = X_train[selected_features_names]
    X_test_sel = X_test[selected_features_names]

    clf_sel = RandomForestClassifier(n_estimators=100, random_state=cfg.random_state)
    clf_sel.fit(X_train_sel, y_train)
    print(
        'Baseline accuracy on test data with features removed:'
        f' {clf_sel.score(X_test_sel, y_test):.2}'
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    plot_permutation_importance(clf_sel, X_test_sel, y_test, ax, cfg)
    ax.set_title('Permutation Importance on selected subset of features\n(test set)')
    ax.set_xlabel('Decrease in accuracy score')
    ax.figure.tight_layout()
    plt.savefig(f"{cfg.fig_save_dir}cluster_selection_{cfg.edss_group_type}.png")
    if cfg.show_plots:
        plt.show()
    plt.close('all')

    return X[selected_features_names]


def pca_selection(X, cfg: ExperimentConfig):
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)

    pca = PCA(n_components=0.95, svd_solver='full', random_state=cfg.random_state)
    X_pca = pd.DataFrame(data=pca.fit_transform(X_scaled))
    print('Explained variance:', pca.explained_variance_ratio_)
    print('Cumulative:', np.cumsum(pca.explained_variance_ratio_))
    print('Shape of Original Dataset:', X_scaled.shape)
    print('Shape after PCA:', X_pca.shape)

    loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
    plt.figure(figsize=(10, 8))
    sns.heatmap(loadings, annot=True, cmap='coolwarm', yticklabels=np.array(X.columns))
    plt.title('Feature Importance in Principal Components')
    plt.savefig(f"{cfg.fig_save_dir}pca_{cfg.edss_group_type}.png")
    if cfg.show_plots:
        plt.show()
    plt.close('all')

    loadings_abs_sum = np.abs(pca.components_).sum(axis=0)
    ranking = X.columns[np.argsort(loadings_abs_sum)[::-1]].tolist()

    return X_pca, ranking


def get_rfecv(estimator, cfg: ExperimentConfig, min_features_to_select=3):
    return RFECV(
        estimator=estimator,
        step=1,
        cv=StratifiedKFold(n_splits=cfg.n_splits, shuffle=True, random_state=cfg.random_state),
        scoring=cfg.scoring,
        min_features_to_select=min_features_to_select,
        n_jobs=cfg.fs_n_jobs
    )


def rfe(X, y, model, cfg: ExperimentConfig):
    model.fit(X, y)

    print(f'Optimal number of features: {model.n_features_}')

    feature_names = np.array(X.columns)
    for i in range(X.shape[1]):
        print('%s, Selected %s, Rank: %d' % (feature_names[i], model.support_[i], model.ranking_[i]))

    rfe_data = {
        key: value
        for key, value in model.cv_results_.items()
        if key in ['n_features', 'mean_test_score', 'std_test_score']
    }
    cv_results = pd.DataFrame(rfe_data)
    plt.figure()
    plt.xlabel('Number of features selected')
    plt.ylabel('Mean test ' + cfg.scoring)
    plt.errorbar(
        x=cv_results['n_features'],
        y=cv_results['mean_test_score'],
        yerr=cv_results['std_test_score'],
    )
    plt.title('Recursive Feature Elimination \n' + model.estimator_.__class__.__name__)
    plt.savefig(f"{cfg.fig_save_dir}rfe_{cfg.edss_group_type}.png")
    if cfg.show_plots:
        plt.show()
    plt.close('all')

    ranking = pd.Series(model.ranking_, index=X.columns).sort_values().index.tolist()

    return model.transform(X), ranking


def rfe_test(X, y, model, cfg: ExperimentConfig):
    rfe_models = {
        'dt': get_rfecv(DecisionTreeClassifier(random_state=cfg.random_state), cfg),
        'rf': get_rfecv(RandomForestClassifier(random_state=cfg.random_state), cfg),
        'gbm': get_rfecv(GradientBoostingClassifier(random_state=cfg.random_state), cfg)
    }

    for name, rfe_model in rfe_models.items():
        rfe_X, ranking = rfe(X, y, rfe_model, cfg)
        cm, actual, predicted, score, fold_metrics, iteration_metrics = do_cv(model, rfe_X, y, cfg, quiet=True)
        print('>%s %s' % (name, rfe_X.shape))
        for metric in iteration_metrics.keys():
            print(f'{metric}: {np.mean(iteration_metrics[metric])}')


def get_model_name(model):
    model_name = model.__class__.__name__

    try:
        if model_name == 'Pipeline':
            classifier = model['classifier']
            if classifier:
                model_name = classifier.__class__.__name__
        if hasattr(model, 'estimator'):
            estimator = model.estimator
            if estimator:
                estimator_name = estimator.__class__.__name__
                model_name += ': ' + estimator_name
                if estimator_name == 'Pipeline':
                    classifier = estimator['classifier']
                    if classifier:
                        model_name += ': ' + classifier.__class__.__name__
    except Exception as e:
        warning = RuntimeWarning(*e.args)
        warning.with_traceback(e.__traceback__)
        warnings.warn(warning)

    return model_name


def sfs(X, y, model, cfg: ExperimentConfig, scoring=None, n_splits=None, n_repeats=None,
        n_jobs=None, verbose=None, random_state=None,
        forward=None, floating=None, min_k=None, max_k=None,
        show_plot=True):
    scoring = scoring or cfg.scoring
    n_splits = n_splits or cfg.n_splits
    n_repeats = n_repeats or cfg.n_repeats
    n_jobs = cfg.fs_n_jobs if n_jobs is None else n_jobs
    verbose = cfg.sfs_verbose if verbose is None else verbose
    random_state = cfg.random_state if random_state is None else random_state
    forward = cfg.sfs_forward if forward is None else forward
    floating = cfg.sfs_floating if floating is None else floating
    min_k = cfg.sfs_min_features if min_k is None else min_k
    max_k = cfg.sfs_max_features if max_k is None else max_k

    if min_k < 1:
        min_k = 1
    if max_k < 1 or max_k > len(X.columns):
        max_k = len(X.columns)

    sfs_selector = SFS(
        model,
        k_features=(min_k, max_k),
        forward=forward,
        floating=floating,
        verbose=verbose,
        scoring=scoring,
        n_jobs=n_jobs,
        cv=RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    )

    sfs_selector.fit(X, y)

    best_feature_set = [X.columns[i] for i in sfs_selector.k_feature_idx_]

    if show_plot and cfg.show_plots:
        plot_sfs(sfs_selector.get_metric_dict(), kind='std_err')
        plt.title(
            f'SFS ({"forward" if forward else "backward"}, {"floating" if floating else ""}) for {get_model_name(model)} on {scoring}')
        plt.show()
        plt.close('all')

    feature_rank = {}
    pre_idx = set()
    rank_counter = 1

    for i in sorted(sfs_selector.subsets_.keys()):
        current_idx = set(sfs_selector.subsets_[i]['feature_idx'])
        new_features = current_idx - pre_idx

        for feat_idx in new_features:
            feature_name = X.columns[feat_idx]

            if feature_name in best_feature_set and feature_name not in feature_rank:
                feature_rank[feature_name] = rank_counter if forward else (len(X.columns) + 1) - rank_counter
                rank_counter += 1

        pre_idx = current_idx

    return sfs_selector.k_score_, X[best_feature_set], feature_rank


def sfs2(X, y, model, cfg: ExperimentConfig):
    results = []
    ranks = {}
    for i in range(0, cfg.sfs2_restarts):
        score, X_subset, feature_rank = sfs(
            X, y, model, cfg,
            scoring=cfg.scoring,
            n_splits=cfg.n_splits,
            n_repeats=cfg.sfs2_repeats,
            n_jobs=cfg.fs_n_jobs,
            verbose=cfg.sfs2_verbose,
            random_state=cfg.random_state + i,
            forward=cfg.sfs_forward,
            floating=cfg.sfs_floating,
            min_k=1,
            max_k=cfg.sfs2_max_k,
            show_plot=False
        )
        print('%d/%d: best (%s: %.3f): %s' % (i + 1, cfg.sfs2_restarts, cfg.scoring, score, list(X_subset.columns.values)))

        results.append(X_subset.columns.values)
        ranks[i] = feature_rank

    unique_results = []
    for result in results:
        sorted_result = sorted(result)
        if not any(np.array_equal(sorted_result, unique_result) for unique_result in unique_results):
            unique_results.append(sorted_result)

    best_feature_set = []
    best_score = 0
    for idx, result in enumerate(unique_results):
        score, X_subset, feature_rank = sfs(
            X[result], y, model, cfg,
            scoring=cfg.scoring,
            n_splits=cfg.n_splits,
            n_repeats=cfg.n_repeats,
            n_jobs=cfg.fs_n_jobs,
            verbose=cfg.sfs2_verbose,
            random_state=cfg.random_state,
            forward=False,
            floating=cfg.sfs_floating,
            min_k=1,
            max_k=-1,
            show_plot=False
        )
        print(f'{idx + 1}/{len(unique_results)}: {score}: {list(X_subset.columns.values)}')
        if score > best_score or (score == best_score and len(X_subset.columns.values) < len(best_feature_set)):
            best_score = score
            best_feature_set = X_subset.columns.values

    print(f'Best result = {best_score}: {list(best_feature_set)}')

    df_sfs_ranks = pd.DataFrame(ranks)
    df_sfs_ranks.fillna(len(X.columns), inplace=True)
    df_sfs_ranks['Average_SFS_Rank'] = df_sfs_ranks.mean(axis=1)
    df_sfs_ranks = df_sfs_ranks.sort_values(by='Average_SFS_Rank', ascending=True)
    print(df_sfs_ranks)

    feature_rank = {index: i + 1 for i, (index, _) in enumerate(df_sfs_ranks.iterrows())}

    return best_score, X[best_feature_set], feature_rank


def auto_cluster_features_kmeans(X, cfg: ExperimentConfig, max_clusters=10, feature_names=None):
    if feature_names is None:
        if hasattr(X, 'columns'):
            feature_names = X.columns.tolist()
        else:
            feature_names = [f'Feature {i}' for i in range(np.shape(X)[1])]

    X_fit = X.T.values if isinstance(X, pd.DataFrame) else X.T

    n_features = X_fit.shape[0]
    max_k = min(max_clusters, n_features - 1)

    print()
    if max_k < 2:
        print('Not enough features to cluster.')
        return {'Cluster 0': feature_names}

    best_k = 2
    best_score = -1

    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, n_init='auto', random_state=cfg.random_state)
        labels = kmeans.fit_predict(X_fit)
        score = silhouette_score(X_fit, labels)

        if score > best_score:
            best_score = score
            best_k = k

    print(f'Optimal clusters found: {best_k} (Silhouette Score: {best_score:.3f})')

    final_kmeans = KMeans(n_clusters=best_k, n_init='auto', random_state=cfg.random_state)
    final_kmeans.fit(X_fit)

    feature_clusters = {f'Cluster {i}': [] for i in range(best_k)}
    for feature, label in zip(feature_names, final_kmeans.labels_):
        feature_clusters[f'Cluster {label}'].append(feature)

    return feature_clusters


def get_redundant_features(df, threshold=0.9):
    corr_matrix = df.corr().abs()

    found = False
    print()
    print(f'--- Pairs with correlation > {threshold} ---')

    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            score = corr_matrix.iloc[i, j]
            if score >= threshold:
                feat_a = corr_matrix.columns[i]
                feat_b = corr_matrix.columns[j]
                print(f'{feat_a} <--> {feat_b} : {score:.4f}')
                found = True

    if not found:
        print('No features found above this threshold.')


######################################################################
# Statistical tests functions
######################################################################

def repkfold_ttest(d, n1, n2):
    n = len(d)
    corrected_var = np.var(d, ddof=1, keepdims=True) * ((1 / n) + (n2 / n1))
    corrected_std = np.sqrt(corrected_var)
    statistic = np.mean(d) / corrected_std

    df = n - 1
    p_value = t.sf(np.abs(statistic), df)

    stat_df = pd.DataFrame({"corrected_std": [corrected_std], "statistic": [statistic], "p_value": [p_value]})
    return stat_df


def plot_rocs(rocs, cfg: ExperimentConfig, names="Model", plot_ci=True, ci_type="sensitivity", annotate_best=True, save_to_file=None):
    fig, ax = plt.subplots(figsize=(7, 7))
    pauc.plot_roc(
        rocs,
        ax=ax,
        title=names + " ROC comparison" + (" with 95% confidence intervals" if plot_ci else ""),
        plot_ci=plot_ci,
        ci_type=ci_type,
        annotate_best=annotate_best
    )
    if save_to_file is not None:
        plt.savefig(save_to_file)
    if cfg.show_plots:
        plt.show()
    plt.close('all')


def corrected_ttest(metric_name, model1_name, model2_name, model1_metric, model2_metric, train_size, test_size):
    differences = [y - x for y, x in zip(model1_metric, model2_metric)]

    stat_df = repkfold_ttest(differences, train_size, test_size)
    statistic = stat_df.statistic[0][0]
    p_value = stat_df.p_value[0][0]

    print(f'corrected t-test: {metric_name}\t{model1_name}\t{model2_name}\t{statistic:.6}\t{p_value:.6}')
    return statistic, p_value


def mc_nemar_test(model1_name, model2_name, predicted1, predicted2):
    tab = pd.crosstab(predicted1, predicted2)
    mcnemar = sm.stats.mcnemar(tab, exact=False)
    print(f'mcnemar: \t{model1_name}\t{model2_name}\t{mcnemar.statistic:.6}\t{mcnemar.pvalue:.6}')
    return mcnemar.statistic, mcnemar.pvalue


def median_index(x):
    return np.argpartition(x, len(x) // 2)[len(x) // 2]


def delong_median_test(model1_name, model2_name, rocs1, rocs2):
    if not len(rocs1) == len(rocs2):
        raise ValueError(f"rocs1 (len={len(rocs1)}) and rocs2 (len={len(rocs2)}) must have same length")
    delongs = []
    for i in range(len(rocs1)):
        roc1 = rocs1[i]
        roc2 = rocs2[i]
        delongs.append(pauc.compare(roc1, roc2, method="delong", paired=True))

    p_values = [d.p_value for d in delongs]
    delong = delongs[median_index(p_values)]
    print(f'delong median: \t{model1_name}\t{model2_name}\t{delong.stat:.6}\t{delong.p_value:.6}')
    return delong.stat, delong.p_value


def display_stat_test_heatmap(data, cfg: ExperimentConfig, title=None, save_to_file=None):
    plt.figure(figsize=(16, 8))
    with sns.plotting_context(context="paper", font_scale=3):
        heatmap = sns.heatmap(
            data,
            fmt='',
            cmap='RdBu',
            center=0.05,
            vmin=0.0,
            vmax=0.2,
            cbar_kws={'label': ''},
            linewidths=.5,
            linecolor='whitesmoke'
        )
        heatmap.set_xlabel('')
        heatmap.set_ylabel('')
        heatmap.set_facecolor('white')

        if title is not None:
            plt.title(title)
        if save_to_file is not None:
            plt.savefig(save_to_file)
        if cfg.show_plots:
            plt.show()
        plt.close('all')


def get_iteration_rocs(model_name, actual, score, cfg: ExperimentConfig):
    rocs = []
    for iteration in range(cfg.n_repeats):
        actual_iteration = actual.xs(iteration, level=2, axis=0)
        score_iteration = score.xs(iteration, level=2, axis=0)
        roc = pauc.ROC(actual_iteration, score_iteration, name=model_name)
        rocs.append(roc)
    return rocs


def adjust_lightness(color, amount=0.5):
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color]
    except Exception:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], max(0, min(1, amount * c[1])), c[2])


######################################################################
# Main Experiment Execution Pipeline
######################################################################

def run_experiment(cfg: ExperimentConfig):
    # 1. Load data
    ms_data, all_data = load_ms_data(cfg)
    participant_data, progression_data = get_progression_data(ms_data, all_data, cfg)

    if cfg.data_row_type == 'transition':
        dataset = get_transitions(ms_data, cfg)
    elif cfg.data_row_type == 'participant':
        dataset = participant_data
    elif cfg.data_row_type == 'progression':
        dataset = progression_data
    else:
        raise ValueError('Unknown data_row_type:', cfg.data_row_type)

    # Randomise the rows to ensure there's no data ordering bias
    index_names = dataset.index.names
    if index_names[0] is None:
        index_names = ['index']
    dataset = dataset.sample(frac=1, random_state=cfg.random_state).reset_index()
    dataset.set_index(index_names, inplace=True)

    # Drop irrelevant or 'cheating' columns
    y_data = dataset['progression']

    non_dmo_features = ['edfscr1l', 'age', 'gender', 'time_since_diag', 'time_since_onset']
    if cfg.drop_DMO_features:
        X_data = dataset[non_dmo_features]
    else:
        features_to_drop = [cfg.participant_id_var, 'visit.number', 'next_edss', 'progression']
        if cfg.drop_non_DMO_features:
            features_to_drop += non_dmo_features
        X_data = dataset.drop(features_to_drop, axis=1)

    if cfg.drop_features_as_predictors:
        X_data = X_data.drop(cfg.drop_features_as_predictors, axis=1)

    print(X_data.head(5))

    if cfg.show_data_distributions:
        for column in X_data.columns:
            if X_data[column].dtype == 'float64':
                sns.displot(data=X_data, x=column, kind='kde')
            else:
                sns.displot(X_data, x=column)
            if cfg.show_plots:
                plt.show()
            plt.close('all')

    # 2. Load fixed features and initial hyperparameters
    fixed_feature_sets = get_fixed_features(cfg) if cfg.feature_selection_type == 'fixed' else {}
    print(fixed_feature_sets)
    print()
    initial_params = get_initial_params(cfg) if not cfg.do_hpt else {}
    print(initial_params)

    default_params = initial_params['_'] if '_' in initial_params else {}
    group_params = initial_params[cfg.edss_group_type] if cfg.edss_group_type in initial_params else {}

    # 3. Initialize ML models
    models = {}
    for model_type in cfg.model_types:
        models[model_type] = get_model(model_type, cfg, default_params, group_params)
        if cfg.sfs_do_hpt:
            models[model_type] = get_sfs_bayes_search(models[model_type], get_model_search_params(model_type), cfg)

    # 4. Feature selection
    collected_rankings = {}

    if cfg.show_feature_agglomeration:
        auto_grouped_features = auto_cluster_features_kmeans(X_data, cfg, max_clusters=20)
        for cluster_name, features in auto_grouped_features.items():
            print(f'{cluster_name}: {features}')

    if cfg.show_redundant_features:
        get_redundant_features(X_data)

    if cfg.show_feature_analysis:
        collected_rankings['RF_Combine'] = rf_combine_feature_analysis(X_data, y_data, cfg)
        ridge = RidgeCV(alphas=np.logspace(-6, 6, num=5))
        collected_rankings['Ridge_Coeff'] = fi(X_data, y_data, ridge, cfg, threshold=0.0001)

    if cfg.show_mi_feature_selection or cfg.feature_selection_type == 'mi':
        X_data_mi, collected_rankings['MI'] = mi_feature_selection(X_data, y_data, cfg)

    if cfg.show_cluster_feature_selection or cfg.feature_selection_type == 'cluster':
        dist_linkage = show_correlation(X_data, cfg)
        X_data_cluster = cluster_selection(X_data, y_data, dist_linkage, cfg)

    if cfg.show_pca_feature_selection or cfg.feature_selection_type == 'pca':
        X_data_pca, collected_rankings['PCA'] = pca_selection(X_data, cfg)

    if cfg.show_rfe_feature_selection or cfg.feature_selection_type == 'rfe':
        rfe_test(X_data, y_data, models['SVM'], cfg)

    X_data_sfs = {}
    if cfg.show_sfs_feature_selection or cfg.feature_selection_type in ('sfs', 'sfs2'):
        for model_type in cfg.model_types:
            if cfg.feature_selection_type == 'sfs':
                score, X_data_sfs[model_type], collected_rankings['SFS_' + model_type] = \
                    sfs(X_data, y_data, models[model_type], cfg)
                print(f'Best result = {score}: {list(X_data_sfs[model_type].columns.values)}')

                new_forward = not cfg.sfs_forward
                new_score, new_X_data, new_collected_rankings = \
                    sfs(X_data_sfs[model_type], y_data, models[model_type], cfg, forward=new_forward)

                if new_score > score:
                    print(f'New best result = {new_score}: {list(new_X_data.columns.values)}')
                    X_data_sfs[model_type] = new_X_data
                    collected_rankings['SFS_' + model_type] = new_collected_rankings
            else:
                score, X_data_sfs[model_type], collected_rankings['SFS_' + model_type] = \
                    sfs2(X_data, y_data, models[model_type], cfg)

        sfs_keys = [key for key in collected_rankings.keys() if key.startswith('SFS_')]
        sfs_ranks_dict = {key: collected_rankings[key] for key in sfs_keys}
        df_sfs_ranks = pd.DataFrame(sfs_ranks_dict)
        df_sfs_ranks['Average_SFS_Rank'] = df_sfs_ranks.mean(axis=1)
        df_sfs_ranks = df_sfs_ranks.sort_values(by='Average_SFS_Rank', ascending=True)

    model_fixed_features = {}
    if cfg.feature_selection_type == 'fixed':
        if cfg.edss_group_type in fixed_feature_sets:
            model_fixed_features = fixed_feature_sets[cfg.edss_group_type]
    elif cfg.feature_selection_type == 'cluster':
        X_data = X_data_cluster
    elif cfg.feature_selection_type == 'mi':
        if cfg.mi_threshold >= 0:
            X_data = X_data_mi
        else:
            print(f'Feature selection type "mi", however mi_threshold is {cfg.mi_threshold}, so has no effect.')
    elif cfg.feature_selection_type == 'pca':
        X_data = X_data_pca
    elif cfg.feature_selection_type in ('sfs', 'sfs2'):
        pass
    elif cfg.feature_selection_type is not None:
        print('Feature selection type not recognized')

    def get_x_data(model_type):
        match cfg.feature_selection_type:
            case 'fixed':
                if model_fixed_features.get(model_type) is not None:
                    return X_data[model_fixed_features[model_type]]
            case 'sfs' | 'sfs2':
                return X_data_sfs[model_type]
        return X_data

    model_data_dict = {}
    for model_type in cfg.model_types:
        model_data_dict[model_type] = {
            'model': models[model_type],
            'X_data': get_x_data(model_type),
            'y_data': y_data
        }

    print('Feature selection:', cfg.feature_selection_type)
    print('X_data shape:', X_data.shape)

    if collected_rankings:
        df_rankings = pd.DataFrame(collected_rankings)
        df_rankings = df_rankings.rename_axis('Feature').reset_index()
        df_rankings.index = np.arange(1, len(df_rankings) + 1)
        df_rankings.index.name = 'Rank'
        print('\nCombined Feature Rankings:')
        print(df_rankings)
        df_rankings.to_csv(f"{cfg.fig_save_dir}all_model_feature_rankings_{cfg.edss_group_type}.csv")

    selected_features = pd.DataFrame(columns=X_data.columns.values)
    for model_type in cfg.model_types:
        values = {}
        for value in get_x_data(model_type).columns.values:
            values[value] = 1
        selected_features.loc[model_type] = values
    selected_features.to_csv(f"{cfg.fig_save_dir}all_model_selected_features_{cfg.edss_group_type}.csv")

    # 5. Hyperparameter Tuning
    def do_search(model_type, replace_model=True):
        search_type = cfg.model_hpt_type[model_type]
        model = get_model(model_type, cfg, default_params, group_params)
        search_space = get_model_search_params(model_type)
        X_model = model_data_dict[model_type]['X_data']
        y_model = model_data_dict[model_type]['y_data']

        if search_type == 'grid':
            search = get_grid_search(model, search_space, cfg)
        elif search_type == 'bayes':
            search = get_bayes_search(model, search_space, cfg)
        else:
            raise Exception('Unknown search type: ', search_type)

        combos = list(ParameterGrid(search_space))
        print(f'\nPerform {search_type} search on {len(combos)} parameter combinations for {model_type}')
        if search_type == 'bayes':
            print(f'Using {cfg.hpt_n_iter} iterations')
        start = timer()
        search.fit(X_model, y_model)
        print(f'Finished {search_type} search in {timer() - start:.3f}s')

        current_model = model_data_dict[model_type]['model']
        current_params = {key: current_model.get_params()[key] for key in search.best_params_.keys()}

        cm, y_test, y_pred, y_pred_prob, fold_metrics, iteration_metrics = do_cv(
            current_model, X_model, y_model, cfg, quiet=True
        )
        score = np.mean(iteration_metrics[cfg.scoring])
        print(f'Current score: {score:.3} = {current_params}')
        print(f'HPT Best: {search.best_score_:.3} = {search.best_params_}')

        final_results = {
            'model_type': model_type,
            'search_type': search_type,
        }

        if replace_model and score < search.best_score_:
            final_results['best_score'] = round(search.best_score_, 4)
            model_data_dict[model_type]['model'] = search.best_estimator_
            final_results.update(search.best_params_)
        else:
            final_results['best_score'] = round(score, 4)
            final_results.update(current_params)

        final_results_df = pd.DataFrame([final_results])
        csv_filename = f"{cfg.fig_save_dir}hpt_results_log_{cfg.edss_group_type}.csv"

        if not os.path.exists(csv_filename):
            final_results_df.to_csv(csv_filename, index=False)
            print(f"Created new log file and saved results to {csv_filename}")
        else:
            df_existing = pd.read_csv(csv_filename)
            df_combined = pd.concat([df_existing, final_results_df], ignore_index=True)
            df_combined.to_csv(csv_filename, index=False)
            print(f"Appended results to {csv_filename}")

    if cfg.do_hpt:
        for model_type in cfg.model_types:
            if cfg.model_hpt_type[model_type] is not None:
                do_search(model_type)

    # 6. Final Classification / Prediction
    model_performance = []
    model_metrics = {}
    model_prediction = {}

    for model_name, model_bundle in model_data_dict.items():
        if model_name == 'SVM':
            set_params(model_bundle['model'], {'classifier__probability': True})
            print("model_bundle['model']", model_bundle['model'].get_params())

        model = model_bundle['model']

        conf_mat, actual, predicted, score, fold_metrics, iteration_metrics = do_cv(
            model, model_bundle['X_data'], model_bundle['y_data'], cfg, quiet=True, probability=True
        )

        model_prediction[model_name] = {
            'actual': actual,
            'predicted': predicted,
            'score': score
        }
        model_metrics[model_name] = iteration_metrics

        metrics = {}
        for metric_key in get_metric_dict().keys():
            metrics[metric_key + '_mean'] = np.mean(iteration_metrics[metric_key])
            metrics[metric_key + '_sd'] = np.std(iteration_metrics[metric_key])

        model_performance.append(metrics)
        metrics['Model'] = model_name
        save_name = model_name + ' Confusion Matrix'

        print(metrics)
        display_cm(conf_mat, cfg, fig_name=save_name)

    performance_df = pd.DataFrame(model_performance)
    cols = ['Model'] + [c for c in performance_df.columns if c != 'Model']
    performance_df = performance_df[cols]
    performance_df.set_index('Model', inplace=True)
    performance_df = performance_df.sort_values(by='Model')
    performance_df.to_csv(f"{cfg.fig_save_dir}test_performance_{cfg.edss_group_type}.csv")

    with pd.option_context('display.max_rows', None, 'display.max_columns', None):
        print(performance_df)

    # 7. Statistical tests to compare performance measures
    test_size = int(len(X_data) * 1 / cfg.n_splits)
    train_size = int(len(X_data) - test_size)

    results = {
        'model1': [],
        'model2': [],
        'ttest': [],
        'mcnemar': [],
        'delong': []
    }

    active_ordered_models = [m for m in cfg.model_names_ordered if m in model_metrics]

    for m1 in range(len(active_ordered_models)):
        model1_name = active_ordered_models[m1]
        model1_metrics = model_metrics[model1_name]
        model1_prediction = model_prediction[model1_name]
        actual1 = model1_prediction['actual']
        predicted1 = model1_prediction['predicted']
        score1 = model1_prediction['score']
        actual1_id = actual1.groupby(level=[0]).median().astype(int)
        predicted1_id = predicted1.groupby(level=[0]).median().astype(int)
        score1_id = score1.groupby(level=[0]).mean()

        roc1 = pauc.ROC(actual1_id, score1_id, name=model1_name)
        rocs1 = get_iteration_rocs(model1_name, actual1, score1, cfg)

        for m2 in range(m1 + 1, len(active_ordered_models)):
            model2_name = active_ordered_models[m2]
            model2_metrics = model_metrics[model2_name]
            model2_prediction = model_prediction[model2_name]
            actual2 = model2_prediction['actual']
            predicted2 = model2_prediction['predicted']
            score2 = model2_prediction['score']
            actual2_id = actual2.groupby(level=[0]).median().astype(int)
            predicted2_id = predicted2.groupby(level=[0]).median().astype(int)
            score2_id = score2.groupby(level=[0]).mean()

            assert predicted1.index.identical(predicted2.index)
            assert predicted1_id.index.identical(predicted2_id.index)

            ttest_res = corrected_ttest(
                cfg.scoring, model1_name, model2_name,
                model1_metrics[cfg.scoring], model2_metrics[cfg.scoring],
                train_size, test_size
            )
            mcnemar = mc_nemar_test(model1_name, model2_name, predicted1_id, predicted2_id)

            rocs2 = get_iteration_rocs(model2_name, actual2, score2, cfg)
            delong_median = delong_median_test(model1_name, model2_name, rocs1, rocs2)

            roc2 = pauc.ROC(actual2_id, score2_id, name=model2_name)
            delong_pooled = pauc.compare(roc1, roc2, method="delong", paired=True)

            results['model1'].append(model1_name)
            results['model2'].append(model2_name)
            results['ttest'].append(ttest_res[1])
            results['mcnemar'].append(mcnemar[1])
            results['delong'].append(delong_pooled.p_value)

    if results['model1']:
        results_df = pd.DataFrame(results)
        results_df['model1'] = pd.Categorical(results_df['model1'], active_ordered_models)
        results_df['model2'] = pd.Categorical(results_df['model2'], active_ordered_models)
        results_df.sort_values(by=['model1', 'model2'], ascending=True, inplace=True)
        print(results_df)

        ttest_pivot = results_df.pivot_table(index='model1', columns='model2', values='ttest')
        display_stat_test_heatmap(ttest_pivot, cfg, save_to_file=f"{cfg.fig_save_dir}stat_test_ttest_{cfg.edss_group_type}.png")
        mcnemar_pivot = results_df.pivot_table(index='model1', columns='model2', values='mcnemar')
        display_stat_test_heatmap(mcnemar_pivot, cfg, save_to_file=f"{cfg.fig_save_dir}stat_test_mcnemar_{cfg.edss_group_type}.png")
        delong_pivot = results_df.pivot_table(index='model1', columns='model2', values='delong')
        display_stat_test_heatmap(delong_pivot, cfg, save_to_file=f"{cfg.fig_save_dir}stat_test_delong_{cfg.edss_group_type}.png")

    # 8. Save best model predictions & selected features
    best_model_name = performance_df.sort_values(by=cfg.scoring + '_mean', ascending=False).iloc[0].name
    print(best_model_name)
    best_model = model_data_dict[best_model_name]

    conf_mat, actual, predicted, score, fold_metrics, iteration_metrics = do_cv(
        best_model['model'], best_model['X_data'], best_model['y_data'],
        cfg, quiet=True, probability=True
    )

    predictions = pd.DataFrame({
        'progression': actual,
        'prediction': predicted,
        'score': score
    })
    predictions['misclassified'] = abs(predictions['prediction'] - predictions['progression'])
    predictions['correct'] = 1 - predictions['misclassified']
    predictions.to_csv(f"{cfg.fig_save_dir}predictions_{cfg.edss_group_type}.csv")

    print(best_model['X_data'])
    best_model['X_data'].to_csv(f"{cfg.fig_save_dir}best_model_features_{cfg.edss_group_type}.csv")

    # 9. Cross-group comparison (runs automatically if G0-G3 predictions exist in this experiment folder)
    group_pred_files = [cfg.output_dir / f"predictions_{g}.csv" for g in ['G0', 'G1', 'G2', 'G3']]
    if all(p.exists() for p in group_pred_files):
        group_predictions = {}
        index_cols = ['id', 'fold', 'iteration']
        for group in ['G0', 'G1', 'G2', 'G3']:
            group_predictions[group] = pd.read_csv(f'{cfg.fig_save_dir}predictions_{group}.csv')
            group_predictions[group]["progression"] = group_predictions[group]["progression"].astype(int)
            group_predictions[group]["prediction"] = group_predictions[group]["prediction"].astype(int)

        predictions_combined = pd.concat([group_predictions['G1'], group_predictions['G2'], group_predictions['G3']])
        group_predictions["G0"].set_index(index_cols, inplace=True)
        predictions_combined.set_