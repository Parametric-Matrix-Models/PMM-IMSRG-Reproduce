import os

# performance-related environment variables
os.environ["XLA_FLAGS"] = (
    "--xla_gpu_triton_gemm_any=True "
    "--xla_gpu_enable_latency_hiding_scheduler=true "
)

# workaround for memory bug with Hopper GPUs
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax

# maximize JAX runtime performance, at the cost of compilation time
jax.config.update("jax_optimization_level", "O3")
jax.config.update("jax_exec_time_optimization_effort", 1.0)

# enable 64-bit floats (for inference, or training on certain architectures)
jax.config.update("jax_enable_x64", True)
import jax.numpy as np

from unify_data import load_and_unify
from scalers import get_scalers

import parametricmatrixmodels as pmm
from chiralimsrg_pmm import *

MAX_BATCH_SIZE = 2

# flows that diverge before s=DIV_THRESH are excluded
DIV_THRESH = 5
# points with |DE2+DE3|/|E| > CONV_THRESH are excluded
CONV_THRESH = 0.1

# paths
datapath = "../../Data/ChiralData/"
modelpath = "./ModelFiles/"
filename_base = (
    f"MATTER_TYPE_EMN450_SPLIT_DIVTHRESH_{DIV_THRESH}_"
    f"CONVTHRESH_{CONV_THRESH}_20260301.npz"
)

(
    X_train_unsc,
    Y_train_unsc,
    _,
    X_val_unsc,
    Y_val_unsc,
    _,
    X_cal_unsc,
    Y_cal_unsc,
    _,
    X_test_unsc,
    Y_test_unsc,
    _,
) = load_and_unify(
    datapath, filename_base, splits=["TRAIN", "VAL", "CAL", "TEST"]
)

# load scalers, and scale the data
xscaler, yscaler = get_scalers(
    modelpath, filename_base, None, None, require_load=True
)

# load the model
conformal_model = pmm.conformal.ConformalizedModel.from_file(
    modelpath + "conformal_model_UNIFIED.npz"
)

n_alphas = 1000

alpha = np.linspace(1 / n_alphas, 1.0 - 1 / n_alphas, n_alphas).tolist() + [
    1 - 0.682689492137,
    1 - 0.954499736104,
    1 - 0.997300203937,
]


def conformal_model_predict(X_unsc):
    X = xscaler.transform(X_unsc)
    Y_pred, Y_lows_Y_highs = conformal_model(
        X, alpha=alpha, max_batch_size=MAX_BATCH_SIZE, verbose=True
    )
    Y_pred_unsc = yscaler.inverse_transform(Y_pred)
    Y_lows_unsc, Y_highs_unsc = [], []
    for y_low, y_high in Y_lows_Y_highs[:~2]:
        Y_lows_unsc.append(yscaler.inverse_transform(y_low))
        Y_highs_unsc.append(yscaler.inverse_transform(y_high))

    # repeat for the last three (68%/95%/99% interval)
    Y_low_68, Y_high_68 = Y_lows_Y_highs[~2]
    Y_low_68_unsc = yscaler.inverse_transform(Y_low_68)
    Y_high_68_unsc = yscaler.inverse_transform(Y_high_68)
    Y_low_95, Y_high_95 = Y_lows_Y_highs[~1]
    Y_low_95_unsc = yscaler.inverse_transform(Y_low_95)
    Y_high_95_unsc = yscaler.inverse_transform(Y_high_95)
    Y_low_99, Y_high_99 = Y_lows_Y_highs[~0]
    Y_low_99_unsc = yscaler.inverse_transform(Y_low_99)
    Y_high_99_unsc = yscaler.inverse_transform(Y_high_99)

    Y_lows_unsc = np.stack(Y_lows_unsc, axis=0)
    Y_highs_unsc = np.stack(Y_highs_unsc, axis=0)

    return (
        Y_pred_unsc,
        Y_lows_unsc,
        Y_highs_unsc,
        Y_low_68_unsc,
        Y_high_68_unsc,
        Y_low_95_unsc,
        Y_high_95_unsc,
        Y_low_99_unsc,
        Y_high_99_unsc,
    )


(
    Y_pred_train,
    Y_lows_train,
    Y_highs_train,
    Y_low_68_train,
    Y_high_68_train,
    Y_low_95_train,
    Y_high_95_train,
    Y_low_99_train,
    Y_high_99_train,
) = conformal_model_predict(X_train_unsc)
(
    Y_pred_val,
    Y_lows_val,
    Y_highs_val,
    Y_low_68_val,
    Y_high_68_val,
    Y_low_95_val,
    Y_high_95_val,
    Y_low_99_val,
    Y_high_99_val,
) = conformal_model_predict(X_val_unsc)
(
    Y_pred_cal,
    Y_lows_cal,
    Y_highs_cal,
    Y_low_68_cal,
    Y_high_68_cal,
    Y_low_95_cal,
    Y_high_95_cal,
    Y_low_99_cal,
    Y_high_99_cal,
) = conformal_model_predict(X_cal_unsc)
(
    Y_pred_test,
    Y_lows_test,
    Y_highs_test,
    Y_low_68_test,
    Y_high_68_test,
    Y_low_95_test,
    Y_high_95_test,
    Y_low_99_test,
    Y_high_99_test,
) = conformal_model_predict(X_test_unsc)


import numpy as onp

Y_pred_train = onp.array(Y_pred_train)
Y_lows_train = onp.array(Y_lows_train)
Y_highs_train = onp.array(Y_highs_train)
Y_low_68_train = onp.array(Y_low_68_train)
Y_high_68_train = onp.array(Y_high_68_train)
Y_low_95_train = onp.array(Y_low_95_train)
Y_high_95_train = onp.array(Y_high_95_train)
Y_low_99_train = onp.array(Y_low_99_train)
Y_high_99_train = onp.array(Y_high_99_train)
Y_pred_val = onp.array(Y_pred_val)
Y_lows_val = onp.array(Y_lows_val)
Y_highs_val = onp.array(Y_highs_val)
Y_low_68_val = onp.array(Y_low_68_val)
Y_high_68_val = onp.array(Y_high_68_val)
Y_low_95_val = onp.array(Y_low_95_val)
Y_high_95_val = onp.array(Y_high_95_val)
Y_low_99_val = onp.array(Y_low_99_val)
Y_high_99_val = onp.array(Y_high_99_val)
Y_pred_cal = onp.array(Y_pred_cal)
Y_lows_cal = onp.array(Y_lows_cal)
Y_highs_cal = onp.array(Y_highs_cal)
Y_low_68_cal = onp.array(Y_low_68_cal)
Y_high_68_cal = onp.array(Y_high_68_cal)
Y_low_95_cal = onp.array(Y_low_95_cal)
Y_high_95_cal = onp.array(Y_high_95_cal)
Y_low_99_cal = onp.array(Y_low_99_cal)
Y_high_99_cal = onp.array(Y_high_99_cal)
Y_pred_test = onp.array(Y_pred_test)
Y_lows_test = onp.array(Y_lows_test)
Y_highs_test = onp.array(Y_highs_test)
Y_low_68_test = onp.array(Y_low_68_test)
Y_high_68_test = onp.array(Y_high_68_test)
Y_low_95_test = onp.array(Y_low_95_test)
Y_high_95_test = onp.array(Y_high_95_test)
Y_low_99_test = onp.array(Y_low_99_test)
Y_high_99_test = onp.array(Y_high_99_test)

onp.savez(
    modelpath + "calibrated_predictions.npz",
    alpha=alpha,
    X_train=X_train_unsc,
    Y_train=Y_train_unsc,
    Y_pred_train=Y_pred_train,
    Y_lows_train=Y_lows_train,
    Y_highs_train=Y_highs_train,
    Y_low_68_train=Y_low_68_train,
    Y_high_68_train=Y_high_68_train,
    Y_low_95_train=Y_low_95_train,
    Y_high_95_train=Y_high_95_train,
    Y_low_99_train=Y_low_99_train,
    Y_high_99_train=Y_high_99_train,
    X_val=X_val_unsc,
    Y_val=Y_val_unsc,
    Y_pred_val=Y_pred_val,
    Y_lows_val=Y_lows_val,
    Y_highs_val=Y_highs_val,
    Y_low_68_val=Y_low_68_val,
    Y_high_68_val=Y_high_68_val,
    Y_low_95_val=Y_low_95_val,
    Y_high_95_val=Y_high_95_val,
    Y_low_99_val=Y_low_99_val,
    Y_high_99_val=Y_high_99_val,
    X_cal=X_cal_unsc,
    Y_cal=Y_cal_unsc,
    Y_pred_cal=Y_pred_cal,
    Y_lows_cal=Y_lows_cal,
    Y_highs_cal=Y_highs_cal,
    Y_low_68_cal=Y_low_68_cal,
    Y_high_68_cal=Y_high_68_cal,
    Y_low_95_cal=Y_low_95_cal,
    Y_high_95_cal=Y_high_95_cal,
    Y_low_99_cal=Y_low_99_cal,
    Y_high_99_cal=Y_high_99_cal,
    X_test=X_test_unsc,
    Y_test=Y_test_unsc,
    Y_pred_test=Y_pred_test,
    Y_lows_test=Y_lows_test,
    Y_highs_test=Y_highs_test,
    Y_low_68_test=Y_low_68_test,
    Y_high_68_test=Y_high_68_test,
    Y_low_95_test=Y_low_95_test,
    Y_high_95_test=Y_high_95_test,
    Y_low_99_test=Y_low_99_test,
    Y_high_99_test=Y_high_99_test,
)
