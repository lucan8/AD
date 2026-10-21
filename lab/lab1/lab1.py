from pyod.utils.data import generate_data, get_outliers_inliers
import matplotlib.pyplot as plt
from matplotlib.pyplot import scatter
from pyod.models import iforest
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, RocCurveDisplay
import numpy as np
from scipy.stats import zscore
from sklearn.datasets import make_spd_matrix
from sklearn.metrics import mean_squared_error

class Constants:
    FEAT_DIM = 2
    TRAIN_CNT = 400
    TEST_CNT = 100
    CONTAMINATION = 0.1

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

def _zscore_train_pred(X_train, y_train, contamination_percentage: float, verbose: bool=False, show=False):
    train_zscore = zscore(X_train)
    # print(train_zscore)
    # print(contamination_percentage)
    # print(train_zscore.shape)
    lo, hi = np.percentile(train_zscore, [contamination_percentage // 2, 100 - contamination_percentage // 2], axis=0)

    if verbose:
        print(f"lo: {lo}, hi: {hi}")

    y_pred = np.array([all(z <= lo) or all(z >= hi) for z in train_zscore])
    ba = _conf_mat_and_ba(y_train, y_pred, verbose=verbose, show=show)

    return ba

class MultivariateGaussianParms:
    def __init__(self, mean_vec, cov_mat):
        self.mean_vec = mean_vec
        self.cov_mat = cov_mat

    @property
    def dim(self):
        return len(self.mean_vec)
    
# Used for inliers
def _gen_multivariate_normal(params: MultivariateGaussianParms, sample_size: int, verbose: bool=False):
    dim = len(params.mean_vec)
    x = np.random.multivariate_normal(np.zeros(dim), np.eye(dim), sample_size)
    
    L = np.linalg.cholesky(params.cov_mat)
    assert(np.allclose(np.matmul(L, L.T), params.cov_mat))
    
    y = np.matmul(L, x.T).T + params.mean_vec

    if verbose:
        print(f"x=\n{x}\n, y=\n{y}")
        print(f"mean_x=0, mean_y={params.mean_vec}")
    return x, y

# Tries to test LOLN: both the standard multivariate gaussian and the new one (based on params)
# Should generate samples whose means converge towards 0 and params.mean_vec respectively
# It happens surprisngly fast. 
# It also serves the purpose of proving that my implementation actually does what is expected
def _test_gen_multivariate_normal(params: MultivariateGaussianParms, verbose=False):
    assert params.dim == 2
    # Note: The mean of x is 0, it comes from a standard gaussian distribution
    # Note: The mean of y is params.mean_vec, randomly generated

    # plt.vlines([0, params.mean_vec[0]], -50, 50, colors=[x_color, y_color])
    # plt.hlines([0, params.mean_vec[1]], -50, 50, colors=[x_color, y_color])

    x_mean_mse_pct, y_mean_mse_pct = [], []
    for sample_size in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 150, 200, 250, 300, 400, 500]:
        x, y = _gen_multivariate_normal(params, sample_size)
        x_mean, y_mean = np.mean(x, 0), np.mean(y, 0)
        x_mean_mse, y_mean_mse = mean_squared_error(x_mean, np.zeros(params.dim)), mean_squared_error(y_mean, params.mean_vec)
        x_mean_mse_pct.append(np.array([sample_size, x_mean_mse])) 
        y_mean_mse_pct.append(np.array([sample_size, y_mean_mse]))
        if verbose:
            print(f"sample_size={sample_size}")
            print(f"x_mean_emp={x_mean}, y_mean_emp={y_mean}")
            print(f"x_mean=0, y_mean={params.mean_vec}")
            print(f"x_mean_mse={x_mean_mse}, y_mean_mse={y_mean_mse}")
  
    x_mean_mse_pct, y_mean_mse_pct = np.array(x_mean_mse_pct), np.array(y_mean_mse_pct)
    plt.plot(x_mean_mse_pct[:, 0], x_mean_mse_pct[:, 1], color="b")
    plt.plot(y_mean_mse_pct[:, 0], y_mean_mse_pct[:, 1], color="r")
    plt.show()
    plt.close()
    
# Tries to follow into the footsteps of pyod.utils.data.generate_data
def _my_generate_data(count: int, contamination_rate: float, offset: float, inliers_params: MultivariateGaussianParms, verbose: bool=False):
    dim = inliers_params.dim
    inliers_cnt = int(count * (1 - contamination_rate))
    outliers_cnt = count - inliers_cnt

    _, inliers = _gen_multivariate_normal(inliers_params, inliers_cnt, verbose)
    inliers += offset
    outliers = np.random.uniform(low=-1 * offset, high=offset,
                                 size=(outliers_cnt, dim))
    X, y = np.concatenate([inliers, outliers]), np.concatenate([np.zeros(inliers_cnt), np.ones(outliers_cnt)])

    # if verbose:
        # print(f"mean_vec=\n{inliers_params.mean_vec}")
        # print(f"cov_mat=\n{inliers_params.cov_mat}")
        # print(f"inliers: \n{inliers}")
        # print(f"outliers: \n{outliers}")
        # print(f"X=\n{X}")
        # print(f"y=\n{y}")
    return X, y

def _display_outliers_inliers(X_train, y_train):
    size, dim = X_train.shape
    if dim == 1:
        print("[Warn]: Padded X_train")
        X_train_padded = np.zeros((size, 2))
        X_train_padded[:, 0] = X_train.flatten()
    else:
        X_train_padded = X_train

    outliers, inliers = get_outliers_inliers(X_train_padded, y_train)

    scatter(outliers[:, 0], outliers[:, 1], c="red")
    scatter(inliers[:, 0], inliers[:, 1], c="blue")
    plt.show()
    plt.close()

def ex1(train_cnt: int=Constants.TRAIN_CNT, test_cnt: int=Constants.TEST_CNT, feat_dim: int=Constants.FEAT_DIM,
        contamination_rate: float=Constants.CONTAMINATION, show: bool=False):
    X_train, X_test, y_train, y_test = generate_data(train_cnt, 
                                                     test_cnt,
                                                     feat_dim,
                                                     contamination_rate)
    # print(X_train.shape, y_train.shape)
    if show:
       _display_outliers_inliers(X_train, y_train)

    return X_train, X_test, y_train, y_test

def ex2(show: bool=False, verbose: bool=False, contamination: float=Constants.CONTAMINATION):
    if verbose:
        print(f"contamination: {contamination}")

    X_train, X_test, y_train, y_test = ex1(contamination_rate=contamination, show=show)
    model = iforest.IForest(contamination=contamination)
    fitted_model = model.fit(X_train)

    y_train_pred, y_test_pred = fitted_model.predict(X_train), fitted_model.predict(X_test)
    _conf_mat_and_ba(y_train, y_train_pred, show=show, verbose=verbose)
    _conf_mat_and_ba(y_test, y_test_pred, show=show, verbose=verbose)
   
def ex3(verbose: bool=False, show: bool=False):
    contamination_rate = 0.1
    contamination_percentage = contamination_rate * 100
    X_train, X_test, y_train, y_test = ex1(1000, 0, 1, contamination_rate, False)
    if show:
            _display_outliers_inliers(X_train, y_train)
    return _zscore_train_pred(X_train, y_train, contamination_percentage, verbose, show)

def ex4(verbose=False, show=False):
    sample_size = 1000
    dim = 2
    contamination_rate = 0.1
    contamination_percentage = contamination_rate * 100
    offset = 100

    params = MultivariateGaussianParms(np.random.rand(dim) * 40, make_spd_matrix(dim))
    # _test_gen_multivariate_normal(params)
    X_train, y_train = _my_generate_data(sample_size, contamination_rate, offset, params, verbose)
    if show:
        _display_outliers_inliers(X_train, y_train)
    _zscore_train_pred(X_train, y_train, contamination_percentage, True, True)

ex1(show=True)
ex2(True, True)
# for contamination in [0.1, 0.2, 0.3, 0.4, 0.5]:
#     ex2(True, True, contamination=contamination)
ex3(True, True)
ex4(True, True)