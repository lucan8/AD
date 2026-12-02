from pyod.utils.data import generate_data, get_outliers_inliers
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_auc_score, RocCurveDisplay
import numpy as np
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from pathlib import Path
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import time
import os
import torch

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

ROOT_DIR = Path(__file__).parent
PLOT_DIR = ROOT_DIR / Path("plot")

def _conf_mat_and_ba(y_true, y_pred, just_ba=True, show=False, verbose=False):
    conf_mat = confusion_matrix(y_true, y_pred)
    
    if show:
        ConfusionMatrixDisplay(conf_mat).plot()
        plt.show()
        plt.close()
      
        RocCurveDisplay.from_predictions(y_true, y_pred).plot()
        plt.show()
        plt.close()
        
    tn, fp, fn, tp = conf_mat.ravel().tolist()
    tnr, tpr = tn / (tn + fp), tp / (tp + fn)
    tnr1, tpr1 = tn / sum((y_true == 0)), tp / sum(y_true == 1)
    assert(tnr == tnr1)
    assert(tpr == tpr1)
    ba = (tnr + tpr) / 2
    if verbose:
        print(f"tn: {tn}, fp: {fp}, fn: {fn}, tp: {tp}")
        print(f"tnr: {tnr}, tpr: {tpr}, ba: {ba}")
    if just_ba:
        return ba
    return tn, fp, fn, tp, ba

# Assumes the center is [0, 0]
def gen_circle(r, sample_size):
    x = np.random.uniform(-r, r, sample_size)
    y = np.sqrt(r ** 2 - x ** 2)
    pts = np.column_stack([x, y])
    pts[:len(pts) // 2, -1] = -pts[:len(pts) // 2, -1]
    return pts

def gen_in_circle(r, sample_size):
    x = np.random.uniform(-r, r, sample_size)
    upper = np.sqrt(r ** 2 - x ** 2)

    y = np.random.uniform(-upper, upper)
    pts = np.column_stack([x, y])

    # plt.scatter(x, y)
    return pts

# offset should be positive and non-zero
def gen_out_circle(r, sample_size, offset=None):
    if offset is None:
        offset = r

    r_outer = r + offset
    x = np.random.uniform(-r_outer, r_outer, sample_size)

    upper, lower_sq = np.sqrt(r_outer ** 2 - x ** 2), r ** 2 - x ** 2
    lower = [np.sqrt(v) if v > 0 else -upper[i] for i, v in enumerate(lower_sq)]

    y = np.random.uniform(lower, upper)
    
    pts = np.column_stack([x, y])
    # plt.scatter(x, y)
    # plt.show()

    return pts


# ALL OF THESE HAVE DIM TO PRESERVE THE INTERFACE OF generate_data
def gen_circles_ad(train_size, test_size, dim, contamination):
    def _gen_one(size, r_inlier, r_outlier, contamination):
        n_inlier = int(size * (1 - contamination))
        n_outlier = size - n_inlier

        circle_inlier, circle_outlier = gen_circle(r_inlier, n_inlier), gen_circle(r_outlier, n_outlier)
        circles = np.concatenate([circle_inlier, circle_outlier])
        labels = np.concatenate([np.zeros(n_inlier), np.ones(n_outlier)])

        return circles, labels

    train_circles, train_labels = _gen_one(train_size, 10, 5, contamination)
    test_circles, test_labels = _gen_one(test_size, 10, 5, contamination)

    return train_circles, test_circles, train_labels, test_labels

def gen_circles_ad1(train_size, test_size, dim, contamination):
    def _gen_one(size, r_inlier, r_outlier, contamination):
        n_inlier = int(size * (1 - contamination))
        n_outlier = size - n_inlier

        circle_inlier, circle_outlier = gen_in_circle(r_inlier, n_inlier), gen_out_circle(r_outlier, n_outlier)
        circles = np.concatenate([circle_inlier, circle_outlier])
        labels = np.concatenate([np.zeros(n_inlier), np.ones(n_outlier)])

        return circles, labels

    train_circles, train_labels = _gen_one(train_size, 1, 1, contamination)
    test_circles, test_labels = _gen_one(test_size, 1, 1, contamination)

    return train_circles, test_circles, train_labels, test_labels

def gen_sin_ad(train_size, test_size, dim, contamination):
    def _gen_one(size, r_inlier, r_outlier, contamination):
        n_inlier = int(size * (1 - contamination))
        n_outlier = size - n_inlier

        circle_inlier, circle_outlier = gen_in_sin(r_inlier, n_inlier), gen_out_sin(r_outlier, n_outlier)
        circles = np.concatenate([circle_inlier, circle_outlier])
        labels = np.concatenate([np.zeros(n_inlier), np.ones(n_outlier)])

        return circles, labels

    train_circles, train_labels = _gen_one(train_size, 5, 5, contamination)
    test_circles, test_labels = _gen_one(test_size, 5, 5, contamination)

    return train_circles, test_circles, train_labels, test_labels

def gen_in_sin(x_range, sample_size, noise_r=1):
    x = np.random.uniform(-x_range, x_range, sample_size)
    y_hard = np.sin(x)
    y = np.random.uniform(y_hard - noise_r, y_hard + noise_r)

    pts = np.column_stack([x, y])
    # plt.scatter(x, y)

    return pts

def gen_out_sin(x_range, sample_size, noise_offset=None, noise_r=1):
    if noise_offset is None:
        noise_offset = noise_r
    x = np.random.uniform(-x_range, x_range, sample_size)
    y_hard = np.sin(x)
    
    half = sample_size // 2
    
    y1 = np.random.uniform((y_hard - noise_r - noise_offset)[:half], (y_hard - noise_r)[:half])
    y2 = np.random.uniform((y_hard + noise_r)[half:], (y_hard + noise_r + noise_offset)[half:])
    
    y = np.concatenate([y1, y2])
    pts = np.column_stack([x, y])

    # plt.scatter(x, y)
    # plt.show()
    return pts

def _gen_data(train_cnt, test_cnt, dim, contamination, func_2d=None):
    gen_data_func = None

    if dim >= 3:
        X_train, X_test, y_train, y_test = generate_data(train_cnt, test_cnt, dim, contamination)
    else:
        # You can pick gen_circles_ad, gen_circles_ad1 or gen_sin_ad1
        X_train, X_test, y_train, y_test = func_2d(train_cnt, test_cnt, contamination)
        gen_data_func = func_2d.__name__

    return X_train, X_test, y_train, y_test, gen_data_func

def ex1():
    print("ex1: ")
    ex1_dir = PLOT_DIR / "ex1"

    def _run_for_dataset(model, X, y, label, axs):
        dim = X.shape[1]
        scores = model.decision_function(X)
        preds = scores > model.threshold_

        ba, auc = _conf_mat_and_ba(y, preds), roc_auc_score(y, scores)
        out_str = f"{label}_ba={ba}, {label}_auc={auc}"
        print(out_str)

        outliers, inliers = get_outliers_inliers(X, y)
        outliers_pred, inliers_pred = get_outliers_inliers(X, preds)

        if dim == 2:
            axs[0].set_title(f"{label} actual")
            axs[0].scatter(inliers[:, 0], inliers[:, 1], c="blue")
            axs[0].scatter(outliers[:, 0], outliers[:, 1], c="red")

            axs[1].set_title(f"{label} predicted ({out_str})")
            axs[1].scatter(inliers_pred[:, 0], inliers_pred[:, 1], c="blue")
            axs[1].scatter(outliers_pred[:, 0], outliers_pred[:, 1], c="red")
        else:
            axs[0].set_title(f"{label} actual")
            axs[0].scatter(inliers[:, 0], inliers[:, 1], inliers[:, 2], c="blue")
            axs[0].scatter(outliers[:, 0], outliers[:, 1], outliers[:, 2], c="red")

            axs[1].set_title(f"{label} predicted ({out_str})")
            axs[1].scatter(inliers_pred[:, 0], inliers_pred[:, 1], inliers_pred[:, 2], c="blue")
            axs[1].scatter(outliers_pred[:, 0], outliers_pred[:, 1], outliers_pred[:, 2], c="red")


        return ba, auc

    def _run_model(X_train, X_test, y_train, y_test, model, model_name, gen_data_func): 
        print(f"{model_name}: ")
        dim = X_train.shape[1]
        save_path = ex1_dir / f"{dim}D" / gen_data_func.__name__ / f"{model_name}.pdf"

        os.makedirs(save_path.parent, exist_ok=True)

        subplot_kw = None
        if dim == 3:
            subplot_kw = {"projection": "3d"}

        fig, axs = plt.subplots(2, 2, subplot_kw=subplot_kw, figsize=(12, 4 * 2))
        fig.subplots_adjust(hspace=0.5, wspace=0.3)

        model.fit(X_train)

        train_ba, train_auc = _run_for_dataset(model, X_train, y_train, "train", axs[0])
        test_ba, test_auc = _run_for_dataset(model, X_test, y_test, "test", axs[1])

        fig.savefig(save_path)
        # plt.show()
    
    generate_data()
    train_cnt = 1000
    test_cnt = 1000
    contamination = 0.15

    gen_data_func = {2: [gen_circles_ad, gen_circles_ad1, gen_sin_ad],
                     3: [generate_data]}

    for dim, funcs in gen_data_func.items():
        models = [("svm_linear", OCSVM(kernel="linear", contamination=contamination)),
                      ("svm_rbf", OCSVM(kernel="rbf", contamination=contamination)),
                      ("svm_poly2", OCSVM(kernel="poly", degree=2, contamination=contamination)),
                      ("deep_svdd", DeepSVDD(dim, contamination=contamination))]
        for func in funcs:
            X_train, X_test, y_train, y_test = func(train_cnt, test_cnt, dim, contamination)
            for model_name, model in models:
                _run_model(X_train, X_test, y_train, y_test, model, model_name, func)

def ex2():
    from scipy.io import loadmat
    from sklearn.model_selection import train_test_split

    data = loadmat(ROOT_DIR / "cardio.mat")
    X, y = data["X"], data["y"].ravel()
    print(X.shape, y.shape)

    test_split_ratio = 0.4
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_split_ratio, shuffle=True, stratify=y)
    contamination = sum(y_train == 1) / len(y_train)
    
    print(f"contamination={contamination}")
    parameters = {
        "ocsvm__kernel": ["linear", "rbf", "poly"],
        "ocsvm__nu": [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        "ocsvm__degree": [2, 3],
        "ocsvm__gamma": [0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.01, 0.05, 0.1, 1, 10, 100],
        "ocsvm__contamination": [contamination]
    }

    pipe = Pipeline([('scaler', StandardScaler()), ('ocsvm', OCSVM())])
    grid_search = GridSearchCV(pipe, parameters, scoring="balanced_accuracy", n_jobs=-1)

    start = time.time()
    grid_search = grid_search.fit(X_train, y_train)
    print(f"Grid train took: {time.time() - start} sec")

    test_score = grid_search.score(X_test, y_test)

    print(f"best params: {grid_search.best_params_}")
    print(f"best train score: {grid_search.best_score_}")
    print(f"test score: {test_score}")

def ex3():
    from scipy.io import loadmat
    from sklearn.model_selection import train_test_split
    
    data = loadmat(ROOT_DIR / "shuttle.mat")
    X, y = data["X"], data["y"].ravel()
    # subsample_size = 1000
    # X, y = X[:subsample_size], y[:subsample_size]
    print(X.shape, y.shape)
    dim = X.shape[1]
    
    test_split_ratio = 0.5
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_split_ratio, shuffle=True, stratify=y)

    contamination = sum(y_train == 1) / len(y_train)
    print(f"contamination={contamination}")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = [# ("svm_rbf", OCSVM(kernel="rbf", contamination=contamination)),
              ("deep_svdd", DeepSVDD(dim, contamination=contamination, verbose=False)),
              ("deep_svdd1", DeepSVDD(dim, contamination=contamination, verbose=False, hidden_neurons=[dim, dim])),
              ("deep_svdd2", DeepSVDD(dim, contamination=contamination, verbose=False, hidden_neurons=[32, 32, 32, dim])),
              ("deep_svdd3", DeepSVDD(dim, contamination=contamination, verbose=False, hidden_neurons=[64, 64, 32, 32, dim])),
              ("deep_svdd4", DeepSVDD(dim, contamination=contamination, verbose=False, hidden_neurons=[128, 128, 64, 32, dim])),
              ]
    for model_name, model in models:
        print(f"{model_name}:")

        start = time.time()
        model.fit(X_train)
        print(f"  fit duration: {time.time() - start} sec")

        start = time.time()
        test_scores = model.decision_function(X_test)
        print(f"  decision_function duration: {time.time() - start} sec")

        test_preds = test_scores > model.threshold_
        test_preds1 = model.predict(X_test)
        assert(all(test_preds == test_preds1))
        ba, roc_auc = _conf_mat_and_ba(y_test, test_preds), roc_auc_score(y_test, test_scores)
        print(f"ba={ba}, roc_auc={roc_auc}")

ex1()
ex2()
ex3()