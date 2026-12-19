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
    _,
    _,
    X_cal_unsc,
    Y_cal_unsc,
    _,
    _,
    _,
    _,
) = load_and_unify(datapath, filename_base, splits=["TRAIN", "CAL", "TEST"])

# load scalers, and scale the data
xscaler, yscaler = get_scalers(
    modelpath, filename_base, None, None, require_load=True
)

# scale all the data
X_train = xscaler.transform(X_train_unsc)
X_cal = xscaler.transform(X_cal_unsc)
Y_cal = yscaler.transform(Y_cal_unsc)

# load the trained model
model = pmm.NonSequentialModel.from_file(modelpath + "pmm_model_UNIFIED.npz")

# wrap with ConformalizedModel
conformal_model = pmm.conformal.ConformalizedModel(model)

# options for which features to use for each part of the uncertainty heuristic
# and which features to stratify for bias correction
#
# - Do not use the flow parameter or numSPS for distance-based uncertainty,
#   since we may evaluate the model at s=inf and numSPS=inf
# - Mark the chiral order and proton fraction as categorical
# - Use the chiral order and proton fraction for stratified bias correction

# the input shape of the model should be
#
#    in_shape = {
#        "LECs": {"D2": (1,), "F2": (1,), "cD": (1,), "cE": (1,)},
#        "chiral_order": (1,),
#        "rho": (1,),
#        "numSPS": (1,),
#        "s": (1,),
#        "proton_frac": (1,),
#    }

distance_sensitivity = jax.tree.map(lambda _: True, X_train)
continuous_features = jax.tree.map(lambda _: True, X_train)
stratified_bias_corrections = jax.tree.map(lambda _: False, X_train)

distance_sensitivity["s"] = False
distance_sensitivity["numSPS"] = False
continuous_features["chiral_order"] = False
continuous_features["proton_frac"] = False
stratified_bias_corrections["chiral_order"] = True
stratified_bias_corrections["proton_frac"] = True

# calibrate the conformal model
conformal_model.calibrate(
    X_cal,
    Y_cal=Y_cal,
    X_train=X_train,
    parameter_sensitivity=True,  # all model parameters
    input_sensitivity=True,  # all input features (categorical auto excluded)
    distance_sensitivity=distance_sensitivity,
    continuous_features=continuous_features,
    stratified_bias_corrections=stratified_bias_corrections,
    dtype=np.float64,
    max_batch_size=MAX_BATCH_SIZE,
    skip_sanity_checks=True,  # s, rho, and numSPS "appear" to be categorical
    verbose=True,
)

conformal_model.save(modelpath + "conformal_model_UNIFIED.npz")
