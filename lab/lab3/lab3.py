import numpy as np
from pyod.utils.data import generate_data_clusters, get_outliers_inliers
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
from sklearn.datasets import make_blobs
from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from itertools import product

ROOT_DIR = Path(__file__).parent
PLOT_DIR = ROOT_DIR / Path("plot")

def flatten(l):
    result = []
    
    def _flatten(l, result):
        if not isinstance(l, list):
            result.append(l)
            return

        for elem in l:
            _flatten(elem, result)
    
    _flatten(l, result)
    return result

def _conf_mat_and_ba(y_true, y_pred, just_ba=True, verbose=False):
    conf_mat = confusion_matrix(y_true, y_pred)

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

class PredictionResult:
    def __init__(self, train_scores, test_scores, train_labels=None, test_labels=None):
            self.train_scores = train_scores
            self.test_scores = test_scores
            self.train_labels = train_labels
            self.test_labels = test_labels

class Dataset:
    def __init__(self, X_train, X_test, y_train, y_test):
            self.X_train = X_train
            self.X_test = X_test
            self.y_train = y_train
            self.y_test = y_test

class ModelRunResult:
    def __init__(self, data: Dataset, preds: PredictionResult, name, save_dir):
        self.data = data
        self.preds = preds
        self.name = name
        self.save_dir = save_dir

class LODA:
    def __init__(self, bin_count, hist_cnt, w, contamination=None):
        self.bin_count = bin_count
        self.hist_cnt = hist_cnt
        assert (len(w) == hist_cnt)
        self.w = w
        self.contamination = contamination

    @staticmethod
    def _gen_proj(hist_cnt, dim):
        return np.random.multivariate_normal(np.zeros(dim), np.eye(dim, dim), hist_cnt)
    
    def name(self):
        return f"loda_{self.bin_count}_{self.hist_cnt}"

    # anomaly_scores: tuple of numpy arrays of representing different anomaly scoring techniques
    def _display_histograms(self, anomaly_scores=(), save_dir=None):
        hist_cnt = self.hist_cnt + len(anomaly_scores)
        n_c = 2
        n_r = hist_cnt // n_c + (hist_cnt % n_c != 0)
        fig, axs = plt.subplots(n_r, n_c, figsize=(12, 4 * n_r))

        # Each projection's histogram
        for i in range(self.hist_cnt):
            _axs = axs[i // n_c][i % n_c]
            self._display_histogram((self.histograms[0][i], self.histograms[1][i]), _axs, f"projection {i}")

        # The histogram of the anomaly scores
        for j, an_score in enumerate(anomaly_scores):
            hist_idx = i + j + 1
            hist = np.histogram(an_score, self.bin_count, (an_score.min() - 1, an_score.max() + 1))
            self._display_histogram(hist, axs[hist_idx // n_c][hist_idx % n_c], f"anomaly scores {j}")

        fig.subplots_adjust(
                hspace=0.5,  # Vertical spacing
                wspace=0.3   # Horizontal spacing
        )
        if save_dir is not None:
            fig.savefig(save_dir / "histograms.pdf")

        if save_dir is None:
            plt.show()
            plt.close()

    def _display_histogram(self, histogram, axs, title):
        # print(histogram)
        cnts, edges = histogram
        centers = (edges[:-1] + edges[1:]) / 2
        widths = np.diff(edges)
        axs.bar(centers, cnts, width=widths)
        axs.set_title(f"Histogram for {title}, mean_width={np.mean(widths):.2f}")

    def fit(self, X):
        X_proj = np.matmul(X, self.w.T)
        print(f"X_proj_shape={X_proj.shape}")

        # Compute the histograms and probabilities
        self.histograms = [np.histogram(x, self.bin_count, (x.min() - 5, x.max() + 5)) for x in X_proj.T]
        self.histograms = np.array([hist[0] for hist in self.histograms]), np.array([hist[1] for hist in self.histograms])

        print(f"hist[0]_shape={self.histograms[0].shape}")
        print(f"hist[1]_shape={self.histograms[1].shape}")

        self.probas = np.array([hist / np.sum(hist) for hist in self.histograms[0]])
        # This takes into consideration the width of each bin, not just the counts
        self.densities = np.array([ hist / (hist.sum() * np.diff(edges))
        for hist, edges in zip(
            self.histograms[0],
            self.histograms[1]
        )
        ])
            
        # print(self.histograms[0])
        print(f'probas_shape={self.probas.shape}')
        print(f'densities_shape={self.densities.shape}')

        self.decision_scores_ = self.decision_function(X)

        if self.contamination is not None:
            self.threshold_ = np.percentile(
                self.decision_scores_,
                (1.0 - self.contamination) * 100
            )
        # print(self.probas)

        assert np.allclose(np.sum(self.probas, axis=1), 1)
     
    def decision_function(self, X):
        X_proj = np.matmul(X, self.w.T)
        
        bin_idx = np.array([np.searchsorted(hist, X_proj[:, i], "right") - 1 for i, hist in enumerate(self.histograms[1])])
        print(f"bin_idx_shape={bin_idx.shape}")

        # if train:
        #     bin_idx_f = bin_idx.flatten()
        #     assert (not (any(bin_idx_f == -1) or any(bin_idx_f == self.bin_count)))

        # Calculate the associated probabilities and densities.
        # Elements outside the bin range get 0
        probas = np.zeros(bin_idx.shape)
        densities = np.zeros(bin_idx.shape)
        for i, idx in enumerate(bin_idx):
            mask = (idx >= 0) & (idx < self.bin_count)

            # if train:
            #     assert np.all(mask), "Some training points have invalid bin indices"

            probas[i, mask] = self.probas[i][idx[mask]]
            densities[i, mask] = self.densities[i][idx[mask]]

        print(f"probas_shape: {probas.shape}")
        print(f"densities_shape: {probas.shape}")
        assert (all(probas.flatten() >= 0) and all(probas.flatten() <= 1))

        # Calculate the anomaly score
        mean_log_densities = -np.mean(np.log(densities + 1e-9), axis=0)
        mean_log_probas = -np.mean(np.log(probas + 1e-9), axis=0)

        print(mean_log_probas.shape)
        print(mean_log_densities.shape)

        return mean_log_probas

    def predict(self, X):
        if not hasattr(self, "threshold_"):
            raise RuntimeError("Model must be fitted with contamination first")

        scores = self.decision_function(X)

        return (scores > self.threshold_).astype(int)

        
def run_model(model, dataset: Dataset, just_test=False, just_score=True) -> PredictionResult:
    # Train sample
    model.fit(dataset.X_train)

    test_scores = model.decision_function(dataset.X_test)
    test_labels, train_scores, train_labels = None, None, None

    if not just_score:
        test_labels = model.predict(dataset.X_test)
        if not just_test:
            train_scores, train_labels = model.decision_function(dataset.X_train), model.predict(dataset.X_train)
    elif not just_test:
        train_scores = model.decision_function(dataset.X_train)

    return PredictionResult(train_scores, test_scores, train_labels, test_labels)
                         

def display_colormaps(result: ModelRunResult):
    X_train, X_test = result.data.X_train, result.data.X_test, 
    train_anomaly_scores, test_anomaly_scores = result.preds.train_scores, result.preds.test_scores
    save_dir = result.save_dir
    dim = X_train.shape[1]
    if dim == 3:
        fig, axs = plt.subplots(2, 1, subplot_kw={"projection": "3d"})
    else:
        fig, axs = plt.subplots(2, 1)

    os.makedirs(save_dir, exist_ok=True)
    
    def _plot_colormap(axs, X, anomaly_scores, title):
        axs.set_title(title)
        if dim == 2:
            scatter = axs.scatter(X[:, 0], X[:, 1], c=anomaly_scores, cmap="viridis", s=30)
        elif dim == 3:
            scatter = axs.scatter(X[:, 0], X[:, 1], X[:, 2], c=anomaly_scores, cmap="viridis", s=30)
        fig.colorbar(scatter, ax=axs)

    _plot_colormap(axs[0], X_train, train_anomaly_scores, "Train samples")
    _plot_colormap(axs[1], X_test, test_anomaly_scores, "Test samples")

    fig.savefig(save_dir / "colormap.pdf")
    plt.close()

def display_results(results: list[ModelRunResult]):
    for res in results:
        display_colormaps(res)

def ex1():
    ex1_dir = PLOT_DIR / "ex1"
    train_size = 500
    test_size = 500
    dim = 2

    # Generate data
    X_train, _ = make_blobs(train_size, dim)
    X_test = np.random.uniform(-3, 3, (test_size, dim))
    dataset = Dataset(X_train, X_test, None, None)
    
    # LODA set-up
    bin_counts = [3, 5, 8, 10, 12, 15, 20, 30, 40, 50, 60]
    hist_cnt = 5
    w = LODA._gen_proj(hist_cnt, dim)
    for bin_cnt in bin_counts:
        loda = LODA(bin_cnt, hist_cnt, w)
        loda_dir =  ex1_dir / loda.name()
        pred_res = run_model(loda, dataset)
        display_colormaps(ModelRunResult(dataset, pred_res, loda.name(), loda_dir))
        loda._display_histograms((pred_res.train_scores, pred_res.test_scores), loda_dir)


def run_models(dataset: Dataset, contamination_rate, save_dir, comb_cnt=None, just_test=False, just_score=True) -> list[ModelRunResult]:
    dim = dataset.X_train.shape[1]

    # LODA constant params
    hist_cnt = 5
    w = LODA._gen_proj(hist_cnt, dim)

    models = [
                (IForest, {"contamination": contamination_rate}, {}),
                (LODA, {"hist_cnt": hist_cnt, "w": w, "contamination": contamination_rate}, {"bin_count": [3, 5, 8, 10, 12, 15, 20]}),
                (DIF, {"contamination": contamination_rate}, {"hidden_neurons": [[50],
                                                                                    [100], [300], [500],
                                                                                    [700], [900],
                                                                                    [100, 100], [200, 100],
                                                                                    [300, 100], [500, 200],
                                                                                    [100, 100, 100],
                                                                                    [500, 300, 100] ]})
                ]

    results = [] 
    for model_cls, const_params, param_grid in models:
        keys = list(param_grid)
        combinations = (
            [dict(zip(keys, values)) for values in product(*(param_grid[k] for k in keys))]
            if keys else [{}]
        )
        if comb_cnt is not None:
            combinations = combinations[:comb_cnt]
            # print(f"Reduced to {len(combinations)} combs")

        for params in combinations:
            all_params = const_params | params
            model = model_cls(**(all_params))

            params_str = "_".join([str(val) for val in flatten(list(params.values()))])
            model_name = model.__class__.__name__ + "_" + params_str
            model_dir = save_dir / f"{dim}D" / model.__class__.__name__ / params_str
            
            predictions = run_model(model, dataset, just_test, just_score)
            results.append(ModelRunResult(dataset, predictions, model_name, model_dir))

    return results

def ex2():
    ex2_dir = PLOT_DIR / "ex2"

    def _run(dim, centers):
        sample_size = 500
        contamination_rate = 0.02

        # Generate data
        X_train, _ = make_blobs([sample_size, sample_size], dim, centers=centers)
        X_test = np.random.uniform(-10, 20, (sample_size * len(centers), dim))
        data = Dataset(X_train, X_test, None, None)

        print(X_train.shape, X_test.shape)

        results = run_models(data, contamination_rate, ex2_dir)
        display_results(results)

    _run(2, [[10, 0], [0, 10]])
    _run(3, [[0, 10, 0], [10, 0, 10]])

def ex3():
    # I HIGHLY RECOMMEND DIF IS COMMENTED OUT IN run_models
    from scipy.io import loadmat
    from sklearn.model_selection import train_test_split
    data = loadmat("shuttle.mat")
    X, y = data["X"], data["y"].ravel()
    contamination = sum(y == 1) / len(y)
    print(X.shape, y.shape)
    print(f"contamination={contamination}")

    it_cnt = 10
    test_split_ratio = 0.4
    ex3_dir = PLOT_DIR / "ex3"

    it_results = {}
    for it in range(it_cnt):
        print(f"Iteration: {it}")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_split_ratio, shuffle=True, stratify=y)
        dataset = Dataset(X_train, X_test, y_train, y_test)
        results = run_models(dataset, contamination, ex3_dir, 1, True, False)
        for res in results:
            if res.name not in it_results: 
                it_results[res.name] = []
            it_results[res.name].append(np.array([_conf_mat_and_ba(res.data.y_test, res.preds.test_labels),
                                                    roc_auc_score(res.data.y_test, res.preds.test_scores)
                                                ]))
            it_res = it_results[res.name][-1]

            print(f"""  name={res.name}:test_mean_ba={it_res[0]:.2f}, test_mean_roc_auc={it_res[1]:.2f}""")

    for name, results in it_results.items():
        mean_results = np.mean(results, axis=0)
        print(f"""name={name}: test_mean_ba={mean_results[0]:.2f}, test_mean_roc_auc={mean_results[1]:.2f}""")

ex3()
# ex2()
# ex1()