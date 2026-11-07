import numpy as np
from pyod.utils.data import generate_data_clusters, get_outliers_inliers
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, roc_auc_score
from sklearn.datasets import make_blobs

ROOT_DIR = Path(__file__).parent
PLOT_DIR = ROOT_DIR / Path("plot")

def _is_unidim(a):
    if isinstance(a, list) or isinstance(a, np.ndarray):
        return len(a) == 1
    
    return True

def ex1():
    class GaussianParams:
        def __init__(self, miu, sigma):
            self.miu = miu
            self.sigma = sigma

    def _reshape_and_linear_model(x, a, b, eps):
        print(f"x_shape: {x.shape}")
        
        # In case it was flattened, now it isn't
        x_pad = np.reshape(x, (len(x), len(a)))
        print(f"x_reshaped: {x_pad.shape}")

        # Add ones as the last column of x
        x_pad = np.concatenate([x_pad, np.ones((len(x), 1))], axis=1)
        print(f"x_ext: {x_pad.shape}")

        # Encode the linear model
        beta = np.concatenate([a, np.array([b])])
        beta = np.reshape(beta, (len(beta), 1))
        print(f"beta_shape: {beta.shape}")

        # Two ways, the general one with the padding trick and the dumb one
        y = (np.matmul(x_pad, beta).flatten() + eps)

         # Sanity check against the dumb formula in the 1-d case
        if _is_unidim(a):
            _y = a[0] * x.flatten() + b + eps
            assert(all(y == _y))

        return x_pad, y
    
    def gen_data(a, b, eps_params, x_params, size):
        eps = np.random.normal(eps_params.miu, eps_params.sigma, size)
        x = np.random.normal(x_params.miu, x_params.sigma, (size, len(a)))

        x_pad, y = _reshape_and_linear_model(x, a, b, eps)

        if _is_unidim(a):
            leverage = (x ** 2) / ((np.linalg.norm(x, 2)) ** 2)
        else:
            leverage = np.matmul(np.matmul(x_pad, np.linalg.inv(np.matmul(x_pad.T, x_pad))), x_pad.T)
            print(f"leverage_shape: {leverage.shape}")
            leverage = np.diagonal(leverage)
            assert(len(a) + 1 - sum(leverage) < 1e-5)

        return x, y, leverage.flatten(), eps

    
    ex1_dir = PLOT_DIR / "ex1"
    os.makedirs(ex1_dir, exist_ok=True)
    def ex1a():
        a, b = np.array([1]), 2
        size = 100
        fig, axs = plt.subplots(2, 2)
        for i, (x_std, eps_std) in enumerate([(1, 1), (20, 1), (1, 20), (20, 20)]):
            print(x_std, eps_std)
            eps_params = GaussianParams(0, eps_std)
            x_params = GaussianParams(0, x_std)
        
            x, y, leverage, eps = gen_data(a, b, eps_params, x_params, size)
            high_leverage_idx = np.argsort(leverage)[-10:]
            x_min, x_max = np.min(x), np.max(x)
            y_without_eps = y - eps
            _, y_min = _reshape_and_linear_model(np.array([x_min]), a, b, 0)
            _, y_max = _reshape_and_linear_model(np.array([x_max]), a, b, 0)

            # print(x, y, eps)
            # print(leverage)
            x = x.flatten()
            _axs = axs[i // 2][i % 2]
            _axs.scatter(x, y, color="blue")
            _axs.scatter(x[high_leverage_idx], y[high_leverage_idx], color="red")
            for idx in high_leverage_idx:
                _axs.text(x[idx], y[idx], f"{leverage[idx]:.2f}")

            _axs.plot([x_min, x_max], [y_min, y_max], color="green", label="xmin to xmax with no epsilon")
            _axs.plot(x, y_without_eps, color="orange", label="y without eps")
        
        fig.savefig(ex1_dir / "a.pdf")
        plt.show()

    def ex1b():
        a, b = np.array([1, 2]), 3
        size = 100
        fig, axs = plt.subplots(2, 2, subplot_kw={"projection":'3d'})
        for i, (x_std, eps_std) in enumerate([(1, 1), (20, 1), (1, 20), (20, 20)]):
            print(x_std, eps_std)
            eps_params = GaussianParams(0, eps_std)
            x_params = GaussianParams(0, x_std)
        
            x, y, leverage, eps = gen_data(a, b, eps_params, x_params, size)
            assert (x.shape == (size, len(a)))
            assert len(y) == len(x)
            assert leverage.shape == y.shape

            print(f"y_shape: {y.shape}")
            high_leverage_idx = np.argsort(leverage)[-10:]
            
            _axs = axs[i // 2][i % 2]
            _axs.scatter(x[:, 0], x[:, 1], y, color="blue")
            _axs.scatter(x[high_leverage_idx, 1], x[high_leverage_idx, 1], y[high_leverage_idx], color="red")
            for idx in high_leverage_idx:
                _axs.text(x[idx, 0], x[idx, 1], y[idx], f"{leverage[idx]:.2f}")

        fig.savefig(ex1_dir / "b.pdf")
        plt.show()

    ex1a()
    ex1b()


def _display_outliers_inliers(X_train, y_train, subplot=plt):
    size, dim = X_train.shape
    if dim == 1:
        print("[Warn]: Padded X_train")
        X_train_padded = np.zeros((size, 2))
        X_train_padded[:, 0] = X_train.flatten()
    else:
        X_train_padded = X_train

    outliers, inliers = get_outliers_inliers(X_train_padded, y_train)
    # print(outliers.shape)
    # print(inliers.shape)
    # print(outliers.shape)
    subplot.scatter(outliers[:, 0], outliers[:, 1], c="red")
    subplot.scatter(inliers[:, 0], inliers[:, 1], c="green")
    if subplot == plt:
        subplot.show()
        subplot.close()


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

def ex2():
    n_train = 500
    n_test = 200
    dim = 2
    cont_rate = 0.1
    n_clusters = 2

    # TODO: Report bad docs, it should be X_train, y_train, X_test, y_test
    X_train, X_test, y_train, y_test = generate_data_clusters(n_train, n_test, n_clusters, dim, cont_rate)
    assert(X_train.shape[0] == y_train.shape[0])
    assert(X_test.shape[0] == y_test.shape[0])

    def _train_predict_display(neigh_cnt, X, y, axs, title_prefix):
        from pyod.models.knn import KNN
        knn = KNN(cont_rate, neigh_cnt)
        knn = knn.fit(X)
        y_pred, conf = knn.predict(X, True)
        anomaly_score = knn.decision_function(X)
        if neigh_cnt == 1:
            assert(all(anomaly_score == 0))

        axs[0].set_title(f"{title_prefix} ground truth")
        axs[1].set_title(f"{title_prefix} predictions")

        _display_outliers_inliers(X, y, axs[0])
        _display_outliers_inliers(X, y_pred, axs[1])

        return _conf_mat_and_ba(y, y_pred, verbose=True, just_ba=True)

    ex2_dir = PLOT_DIR / "ex2"
    os.makedirs(ex2_dir, exist_ok=True)

    neigh_cnts = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17, 20, 25, 30, 40, 50, 60, 100, 199]
    # neigh_cnts = [1]
    bas_train = []
    bas_test = []

    for neigh_cnt in neigh_cnts:
        print(f"neight_cnt={neigh_cnt}")
        fig, axs = plt.subplots(2, 2)
        
        ba_train = _train_predict_display(neigh_cnt, X_train, y_train, axs[0], "Train")
        ba_test = _train_predict_display(neigh_cnt, X_test, y_test, axs[1], "Test")

        bas_train.append(ba_train)
        bas_test.append(ba_test)

        fig.savefig(ex2_dir / f"{neigh_cnt}.pdf")
        plt.close()

    plt.plot(neigh_cnts, bas_train, label="train")
    plt.plot(neigh_cnts, bas_test, label="test")
    
    plt.xlabel("Neighbour count")
    plt.ylabel("Balanced Accuracy")
    
    plt.legend()
    plt.savefig(ex2_dir / "BA_vs_neighbour_count.pdf")
    plt.show()

def ex3():
    n_samples = (200, 200)
    centers = [[-10, -10], [10, 10]]
    stds = (2, 6)
    dim = 2
    X, y = make_blobs(n_samples, dim, centers=centers, cluster_std=stds)
    
    # Plot
    # for i in range(len(n_samples)):
    #     x = X[y == i]
    #     plt.scatter(x[:, 0], x[:, 1])
    
    plt.show()
    plt.close()

    def _train_predict_display(model, X, title_prefix, axs):
        model = model.fit(X)
        y_pred, conf = model.predict(X, True)
        anomaly_score = model.decision_function(X)

        axs.set_title(f"{title_prefix} predictions")
        _display_outliers_inliers(X, y_pred, axs)

    from pyod.models.knn import KNN
    from pyod.models.lof import LOF

    contamination = 0.07
    for neigh_cnt in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 17, 20, 25, 30, 40, 50, 60, 100, 199]:
        knn = KNN(contamination=contamination, n_neighbors=neigh_cnt)
        lof = LOF(neigh_cnt)

        fig, axs = plt.subplots(2)
        _train_predict_display(knn, X, "KNN", axs[0])
        _train_predict_display(lof, X, "LOF", axs[1])

        ex3_dir = PLOT_DIR / "ex3"
        os.makedirs(ex3_dir, exist_ok=True)
        fig.savefig(ex3_dir / f"{neigh_cnt}.pdf")
        plt.close()

def ex4():
    from scipy.io import loadmat
    from sklearn.model_selection import train_test_split

    # Data load and split
    data = loadmat(ROOT_DIR / "cardio.mat")
    
    X, y = data['X'], data['y'].flatten()
    print(X.shape, y.shape)

    X_train, X_test, y_train, y_test  = train_test_split(X, y)
    print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)

    cont_rate = sum(y == 1) / len(y)
    print(cont_rate)

    def model_predict(neigh_cnt, X_train, y_train, X_test, y_test, cont_rate):
        from pyod.models.knn import KNN
        neigh_cnt = int(neigh_cnt)
        knn = KNN(cont_rate, neigh_cnt)
        knn = knn.fit(X_train)

        def _predict(model, X, y):
            return [model.decision_function(X), _conf_mat_and_ba(y, model.predict(X), True)]
        
        return _predict(knn, X_train, y_train), _predict(knn, X_test, y_test)
    

    # Each individual scores and bas
    neight_cnts = np.linspace(30, 120, 10)
    print(neight_cnts)

    preds = [model_predict(neigh_cnt, X_train, y_train, X_test, y_test, cont_rate) for neigh_cnt in neight_cnts]
    train_scores, train_bas = np.array([p[0][0] for p in preds]).T, np.array([p[0][1] for p in preds])
    test_scores, test_bas = np.array([p[1][0] for p in preds]).T, np.array([p[1][1] for p in preds])

    print(train_scores.shape, test_scores.shape)

    from pyod.utils.utility import standardizer
    train_scores_std, test_scores_std = standardizer(train_scores, test_scores)

    def _ensemble_pred(ens_func, train_scores_std, test_scores_std, y_train, y_test):
        def _threshold(X, cont_rate):
            return np.percentile(X, (1 - cont_rate) * 100)
        
        def _pred(scores, threshold):
            return scores > threshold

        train_scores_ens, test_scores_ens = ens_func(train_scores_std), ens_func(test_scores_std)
        print(train_scores_ens.shape, test_scores_ens.shape)

        thr = _threshold(train_scores_ens, cont_rate)
        
        train_pred_ens, test_pred_ens = _pred(train_scores_ens, thr), _pred(test_scores_ens, thr)
        train_ba_ens, test_ba_ens = _conf_mat_and_ba(y_train, train_pred_ens, True), _conf_mat_and_ba(y_test, test_pred_ens, True)

        return train_scores_ens, train_ba_ens , test_scores_ens, test_ba_ens 

    from pyod.models.combination import average, maximization
    train_scores_avg, train_ba_avg, test_scores_avg, test_ba_avg = _ensemble_pred(average, train_scores_std, test_scores_std, y_train, y_test)
    train_scores_max, train_ba_max, test_scores_max, test_ba_max = _ensemble_pred(maximization, train_scores_std, test_scores_std, y_train, y_test)

    print(f"train_bas(the ba of the estimators):{train_bas}")
    print(f"test_bas(the ba of the estimators):{train_bas}")
    print(f"train_ba_avg:{train_ba_avg}, test_ba_avg:{test_ba_avg}, train_ba_max: {train_ba_max}, test_ba_max: {test_ba_max}")

ex1()
ex2()
ex3()
ex4()
