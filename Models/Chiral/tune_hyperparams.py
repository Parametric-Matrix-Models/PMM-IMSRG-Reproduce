import os
import gc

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
import numpy as onp

from typing import Any, Dict
from jaxtyping import Array, Inexact, Float, PyTree, Shaped

import parametricmatrixmodels as pmm
from parametricmatrixmodels.preprocessing import (
    MixedScaler,
    MinMaxScaler,
    StandardScaler,
    RobustScaler,
)
from itertools import product
from chiralimsrg_pmm import build_model
from unify_data import load_and_unify
from scalers import get_scalers
from stratified_weighting import get_stratified_weights

# hyperparameter tuning seed so that results are reproducible
COARSE_SEED = 0
MEDIUM_SEED = 1
FINE_SEED = 2

# select data file to load

# flows that diverge before s=DIV_THRESH are excluded
DIV_THRESH = 5
# points with |DE2+DE3|/|E| > CONV_THRESH are excluded
CONV_THRESH = 0.1

# paths
MODELPATH = "./ModelFiles/"
DATAPATH = "../../Data/ChiralData/"
FILENAME_BASE = (
    f"MATTER_TYPE_EMN450_SPLIT_DIVTHRESH_{DIV_THRESH}_"
    f"CONVTHRESH_{CONV_THRESH}_20260301.npz"
)

#######################################
# Hyperparameter tuning parameters ####
#######################################

# number of training runs to average over for each hyperparameter combination,
# to randomly sample over random seeds as well as currently "fixed"
# hyperparameters (i.e. when optimizing one group, the others are fixed and
# randomly sampled over this many times)
SAMPLES_PER_SET_COARSE = 2
SAMPLES_PER_SET_MEDIUM = 3
SAMPLES_PER_SET_FINE = 5

# number of epochs on the first pass, to narrow down the search space
EPOCHS_COARSE = 750
# " " second pass
EPOCHS_MEDIUM = 2000
# " " final pass for only the most promising hyperparameter combinations
EPOCHS_FINE = 20000

# how many combinations to keep IN EACH GROUP after the first pass
# a single training run during the medium pass should take about ~5-10 mins
# so the entire medium pass should take about 10 * <num groups> * MEDIUM_COUNT
# * SAMPLES_PER_SET minutes
MEDIUM_COUNT = 3
# how many combinations to keep after the second pass, for the final pass
# each fine pass should take ~20-40 minutes so the entire fine pass should take
# about 40 * <num groups> * SAMPLES_PER_SET minutes
FINE_COUNT = 2

# quantile to use for validation loss
QUANTILE = 0.95

#######################################
# Training hyperparameters ############
#######################################

### GROUP 0 (training hyperparameters)

LR = [5e-4, 1e-4, 1e-3]  # learning rate
BATCH_SIZE = 256

# loss annealing, starting with MSE for ~100 epochs, and transitioning to
# weighted MSE-variance loss over the next ~500 epochs
WARMUP_EPOCHS = 100
TRANSITION_EPOCHS = 500
MSE_WEIGHT = [0.1, 1.0, 2.0]

#######################################
# Model hyperparameters ###############
#######################################

### GROUP 1 (physical operator sizes)

# dimension of the free-space Hamiltonian
FREE_SPACE_SIZE = [13, 15, 17]
# dimension of the in-medium Hamiltonian
IN_MEDIUM_SIZE = [7, 9, 11, 13]

### GROUP 2 (in-medium basis transformation hyperparameters)

# parameters for the regression model that produces the hidden features
# for the free-space to in-medium projection
BASIS_PMM_MATRIX_SIZE = [7, 11, 13]
BASIS_PMM_NUM_EIG = [2, 3, 5]
BASIS_PMM_NUM_SECONDARIES = [2, 3, 5]
BASIS_PMM_NUM_OUT_FEATURES = [3, 5]
BASIS_PMM_SMOOTHING = [4.0, 5.0, 6.0]
# whether to apply centering (an expensive operation) to the regression PMMs
# in theory, this isn't necessary and only improves early training dynamics
BASIS_CENTERED = [True]

### GROUP 3 (flow hyperparameters)

# parameters for the regression model that produces the hidden features for the
# flow approximation
FLOW_PMM_MATRIX_SIZE = [7, 11, 13]
FLOW_PMM_NUM_EIG = [2, 3, 5]
FLOW_PMM_NUM_SECONDARIES = [2, 3, 5]
FLOW_PMM_SMOOTHING = [1.0, 2.0, 4.0]
S_ORDER = [4, 8]
FLOW_CENTERED = [True]
# forced minimum exponent for flow-parameter decay
MIN_EXP = [4.0, 8.0]

###############################################################################

# convert everything except for SAMPLES_PER_SET, EPOCHS_*, and *_COUNT to 1D
# arrays


def ensure_array(x):
    if isinstance(x, (float, int)):
        return np.array([x])
    elif isinstance(x, list):
        return np.array(x)
    else:
        return x


# Group 0
LR = ensure_array(LR)
BATCH_SIZE = ensure_array(BATCH_SIZE)
WARMUP_EPOCHS = ensure_array(WARMUP_EPOCHS)
TRANSITION_EPOCHS = ensure_array(TRANSITION_EPOCHS)
MSE_WEIGHT = ensure_array(MSE_WEIGHT)

# Group 1
FREE_SPACE_SIZE = ensure_array(FREE_SPACE_SIZE)
IN_MEDIUM_SIZE = ensure_array(IN_MEDIUM_SIZE)

# Group 2
BASIS_PMM_MATRIX_SIZE = ensure_array(BASIS_PMM_MATRIX_SIZE)
BASIS_PMM_NUM_EIG = ensure_array(BASIS_PMM_NUM_EIG)
BASIS_PMM_NUM_SECONDARIES = ensure_array(BASIS_PMM_NUM_SECONDARIES)
BASIS_PMM_NUM_OUT_FEATURES = ensure_array(BASIS_PMM_NUM_OUT_FEATURES)
BASIS_PMM_SMOOTHING = ensure_array(BASIS_PMM_SMOOTHING)
BASIS_CENTERED = ensure_array(BASIS_CENTERED)

# Group 3
FLOW_PMM_MATRIX_SIZE = ensure_array(FLOW_PMM_MATRIX_SIZE)
FLOW_PMM_NUM_EIG = ensure_array(FLOW_PMM_NUM_EIG)
FLOW_PMM_NUM_SECONDARIES = ensure_array(FLOW_PMM_NUM_SECONDARIES)
FLOW_PMM_SMOOTHING = ensure_array(FLOW_PMM_SMOOTHING)
FLOW_CENTERED = ensure_array(FLOW_CENTERED)
S_ORDER = ensure_array(S_ORDER)
MIN_EXP = ensure_array(MIN_EXP)

###############################################################################

# for each group, make each array a 1D array of the same length, where each
# index corresponds to a single combination of hyperparameters in the group,
# also removing any impossible combinations

# Group 0
G0_prod = list(
    product(LR, BATCH_SIZE, WARMUP_EPOCHS, TRANSITION_EPOCHS, MSE_WEIGHT)
)
LR, BATCH_SIZE, WARMUP_EPOCHS, TRANSITION_EPOCHS, MSE_WEIGHT = map(
    lambda x: np.array(x), zip(*G0_prod)
)

# Group 1
G1_prod = list(product(FREE_SPACE_SIZE, IN_MEDIUM_SIZE))
# only keep combinations where free space size is larger than in-medium size
G1_prod = [comb for comb in G1_prod if comb[0] > comb[1]]
FREE_SPACE_SIZE, IN_MEDIUM_SIZE = map(lambda x: np.array(x), zip(*G1_prod))

# Group 2
G2_prod = list(
    product(
        BASIS_PMM_MATRIX_SIZE,
        BASIS_PMM_NUM_EIG,
        BASIS_PMM_NUM_SECONDARIES,
        BASIS_PMM_NUM_OUT_FEATURES,
        BASIS_PMM_SMOOTHING,
        BASIS_CENTERED,
    )
)
# only keep combinations where num_eig < matrix_size
G2_prod = [comb for comb in G2_prod if comb[1] < comb[0]]
(
    BASIS_PMM_MATRIX_SIZE,
    BASIS_PMM_NUM_EIG,
    BASIS_PMM_NUM_SECONDARIES,
    BASIS_PMM_NUM_OUT_FEATURES,
    BASIS_PMM_SMOOTHING,
    BASIS_CENTERED,
) = map(lambda x: np.array(x), zip(*G2_prod))

# Group 3
G3_prod = list(
    product(
        FLOW_PMM_MATRIX_SIZE,
        FLOW_PMM_NUM_EIG,
        FLOW_PMM_NUM_SECONDARIES,
        FLOW_PMM_SMOOTHING,
        FLOW_CENTERED,
        S_ORDER,
        MIN_EXP,
    )
)
# only keep combinations where num_eig < matrix_size
G3_prod = [comb for comb in G3_prod if comb[1] < comb[0]]
(
    FLOW_PMM_MATRIX_SIZE,
    FLOW_PMM_NUM_EIG,
    FLOW_PMM_NUM_SECONDARIES,
    FLOW_PMM_SMOOTHING,
    FLOW_CENTERED,
    S_ORDER,
    MIN_EXP,
) = map(lambda x: np.array(x), zip(*G3_prod))


###############################################################################


# validation function is simply the given quantile of absolute errors,
# scaled back to the original scale of the data for interpretability of results
def validation_loss_fn(
    epoch: int,
    X: pmm.typing.Data,
    Y_true: pmm.typing.Data,
    Y_unc: pmm.typing.Data,
    Y_pred: pmm.typing.Data,
    quantile: float,
    yscale: float,
) -> float:
    ae = np.abs(Y_true - Y_pred)
    q = np.quantile(ae, quantile) * yscale
    return q.astype(np.float32)


# training loss is a weighted sum of weighted MSE and weighted variance
# the weighted MSE has each point weighted by the proportion of points in its
# matching class (proton_frac and chiral_order)
# the weight of the MSE term is mse_weight/(mse_weight + w) where w increases
# linearly from 0 to 1 starting at warmup_epochs and ending at warmup_epochs +
# transition_epochs, and the variance term is weighted by w/(mse_weight + w)
def loss_fn(
    epoch: int,
    X: pmm.typing.Data,
    Y_true: pmm.typing.Data,
    Y_unc: pmm.typing.Data,
    Y_pred: pmm.typing.Data,
    mse_weight,
    mse_epochs,
    transition_epochs,
) -> float:
    # don't have to worry about Y_unc being zero, since it is the sqrt of the
    # class frequency which is always > 0
    w = 1.0 / Y_unc**2
    diff = Y_true - Y_pred
    wMSE = np.mean(w * diff**2)

    wmean = np.sum(w * diff) / np.sum(w)
    wVAR = np.mean(w * (diff - wmean) ** 2)

    var_weight = (epoch - mse_epochs) / transition_epochs
    var_weight = np.clip(var_weight, 0.0, 1.0)

    return (
        (mse_weight * wMSE + var_weight * wVAR) / (mse_weight + var_weight)
    ).astype(np.float32)


# train a single sample of all hyperparameters, returning the validation loss
# no need to save the model as it could be retrained with the same
# hyperparameters
def train_single(
    # training hyperparameters
    lr: float,
    batch_size: int,
    warmup_epochs: int,
    transition_epochs: int,
    mse_weight: float,
    val_quantile: float,
    epochs: int,
    initialization_seed: Any,  # JAX PRNGKey
    batch_seed: Any,  # JAX PRNGKey
    # model hyperparameters
    min_exp: float,
    free_space_size: int,
    in_medium_size: int,
    basis_pmm_matrix_size: int,
    basis_pmm_num_eig: int,
    basis_pmm_num_secondaries: int,
    basis_pmm_num_out_features: int,
    basis_pmm_smoothing: float,
    basis_pmm_centered: bool,
    flow_pmm_matrix_size: int,
    flow_pmm_num_eig: int,
    flow_pmm_num_secondaries: int,
    flow_pmm_smoothing: float,
    flow_pmm_centered: bool,
    s_order: int,
    # data (scaled, with full precision)
    X_train: pmm.typing.Data,
    Y_train: pmm.typing.Data,
    Y_unc_train: pmm.typing.Data,
    X_val: pmm.typing.Data,
    Y_val: pmm.typing.Data,
    Y_unc_val: pmm.typing.Data,
    # the yscale of the data, in order to unscale the validation loss
    yscale: float,
) -> float:

    # build and compile the model
    model = build_model(
        free_space_matrix_size=free_space_size,
        in_medium_matrix_size=in_medium_size,
        basis_pmm_matrix_size=basis_pmm_matrix_size,
        basis_pmm_num_eig=basis_pmm_num_eig,
        basis_pmm_num_secondaries=basis_pmm_num_secondaries,
        basis_pmm_num_out_features=basis_pmm_num_out_features,
        basis_pmm_smoothing=basis_pmm_smoothing,
        basis_pmm_centered=basis_pmm_centered,
        flow_pmm_matrix_size=flow_pmm_matrix_size,
        flow_pmm_num_eig=flow_pmm_num_eig,
        flow_pmm_num_secondaries=flow_pmm_num_secondaries,
        flow_pmm_smoothing=flow_pmm_smoothing,
        flow_pmm_centered=flow_pmm_centered,
        flow_sum_num_terms=s_order,
        flow_min_exp=min_exp,
        min_chiral_order=0.0,
        max_chiral_order=3.0,
        initialization_seed=initialization_seed,
        verbose=False,
    )

    # train the model
    model.train(
        pmm.tree_util.astype(X_train, np.float32),
        Y=Y_train.astype(np.float32),
        Y_unc=Y_unc_train.astype(np.float32),
        X_val=pmm.tree_util.astype(X_val, np.float32),
        Y_val=Y_val.astype(np.float32),
        Y_val_unc=Y_unc_val.astype(np.float32),
        loss_fn=lambda epoch, X, Y_true, Y_unc, Y_pred: loss_fn(
            epoch,
            X,
            Y_true,
            Y_unc,
            Y_pred,
            mse_weight=mse_weight,
            mse_epochs=warmup_epochs,
            transition_epochs=transition_epochs,
        ),
        val_loss_fn=lambda epoch, X, Y_true, Y_unc, Y_pred: validation_loss_fn(
            epoch,
            X,
            Y_true,
            Y_unc,
            Y_pred,
            quantile=val_quantile,
            yscale=yscale,
        ),
        lr=lr,
        batch_size=batch_size,
        val_batch_size=0,  # full batch, since using quantile loss
        epochs=epochs,
        resume=False,
        verbose=False,
        batch_rng=batch_seed,
        initialization_seed=initialization_seed,  # shouldn't be necessary
    )

    # get the validation loss of the trained model, at full precision and
    # unscaled
    Y_pred_val = model(X_val, dtype=np.float64)
    val_loss = validation_loss_fn(
        epoch=0,
        X=X_val,
        Y_true=Y_val,
        Y_unc=Y_unc_val,
        Y_pred=Y_pred_val,
        quantile=val_quantile,
        yscale=yscale,
    )
    return val_loss


def run_group(
    rng_key: Any,
    num_samples: int,
    group_to_optimize: Dict[str, Shaped[Array, "..."]],
    fixed_groups: Dict[str, Dict[str, Shaped[Array, "..."]]],
    X_train: pmm.typing.Data,
    Y_train: pmm.typing.Data,
    Y_unc_train: pmm.typing.Data,
    X_val: pmm.typing.Data,
    Y_val: pmm.typing.Data,
    Y_unc_val: pmm.typing.Data,
    yscale: float,
    epochs: int,
    val_quantile: float,
) -> pmm.typing.Tuple[Float[Array, "..."], Float[Array, "..."]]:
    r"""

    Sample over a group of hyperparameters by randomly sampling over the other
    hyperparameters and random seeds, and averaging the validation loss over
    the samples for each combination of hyperparameters in the group, then
    selecting the best combination of hyperparameters in the group based on the
    average validation loss.

    Garbage collection and cache clearing is explicitly performed after every
    num_samples runs to prevent memory leaks

    Parameters
    ----------
    rng_key
        JAX PRNGKey for random sampling of hyperparameters and seeds.
    num_samples
        The number of samples to average over for each combination of
        hyperparameters in the group, to randomly sample over random seeds
        as well as currently "fixed" hyperparameters (i.e. when optimizing one
        group, the others are fixed and randomly sampled over this many times).
    group_to_optimize
        A dictionary of the hyperparameters to optimize in this group, with
        their possible values as 1D arrays of matching length
        (or single values). Keys must be a subset of the arguments to
        `train_single`.
    fixed_groups
        A dictionary of dicts of the hyperparameters to keep fixed in this
        group, with their values as single values. Keys must be a subset of the
        arguments to `train_single`, must be disjoint from the keys of
        `group_to_optimize`, and must cover all arguments to `train_single`
        that are not in `group_to_optimize`.
    <data parameters>

    Returns
    -------
    val_loss
        The average validation loss achieved by each combination of
        hyperparameters in the group.
    val_loss_std
        The standard deviation of the validation loss across the samples for
        the each combination of hyperparameters in the group.
    """
    # the group to optimize is already set up as a flattened grid of valid
    # combinations, so we just need to loop over them and average over random
    # seeds and the other hyperparameters

    # ensure that the keys of group_to_optimize and fixed_hyperparams are
    # disjoint
    assert set(group_to_optimize.keys()).isdisjoint(
        set([k for h in fixed_groups.values() for k in h.keys()])
    ), ("group_to_optimize and all dicts in fixed_groups must have disjoint "
        "keys")

    # ensure that all the arrays in group_to_optimize have the same length or
    # are single values
    lengths = [v.size for v in group_to_optimize.values() if v.size > 1]
    assert len(set(lengths)) <= 1, (
        "All arrays in group_to_optimize must have the same length or be"
        " single values"
    )

    # get the number of combinations to optimize over
    num_combinations = (
        lengths[0] if len(lengths) > 0 else 1
    )  # if all are single values, then there's just one combination
    val_losses = [[] for _ in range(num_combinations)]

    # "common random numbers" i.e. all combinations are checked with the same
    # random sampling, this mitigates unlucky (or lucky) biases

    for sample in range(num_samples):
        rng_key, sample_key = jax.random.split(rng_key)
        print(f"Sample {sample+1}/{num_samples} for this group")
        for comb_idx in range(num_combinations):
            print(
                f"Combination {comb_idx+1}/{num_combinations} for this sample"
            )

            num_hyp_to_sample = len(fixed_groups)
            fg_keys_and_training_keys = jax.random.split(
                sample_key, num_hyp_to_sample + 2
            )
            fg_keys = fg_keys_and_training_keys[:-2]
            # the last two keys are for initialization and batch sampling
            init_key, batch_key = fg_keys_and_training_keys[-2:]

            # randomly sample the hyperparameters that are not being optimized
            # over
            sampled_hyperparams = {}
            for fg_idx, (fg_name, fg_values) in enumerate(
                fixed_groups.items()
            ):
                for hp_name, hp_values in fg_values.items():
                    if hp_values.size > 1:
                        sampled_hyperparams[hp_name] = jax.random.choice(
                            fg_keys[fg_idx], hp_values
                        ).item()
                    else:
                        sampled_hyperparams[hp_name] = hp_values.item()

            # get the hyperparameters for this combination
            comb_hyperparams = {}
            for hp_name, hp_values in group_to_optimize.items():
                if hp_values.size > 1:
                    comb_hyperparams[hp_name] = hp_values[comb_idx].item()
                else:
                    comb_hyperparams[hp_name] = hp_values.item()

            if comb_idx == 0:
                print("Fixed Hyperparameters for this sample:")
                print(sampled_hyperparams)

            # run a single training run with this combination of
            # hyperparameters and ...
            val_loss = train_single(
                initialization_seed=init_key,
                batch_seed=batch_key,
                X_train=X_train,
                Y_train=Y_train,
                Y_unc_train=Y_unc_train,
                X_val=X_val,
                Y_val=Y_val,
                Y_unc_val=Y_unc_val,
                yscale=yscale,
                epochs=epochs,
                val_quantile=val_quantile,
                **comb_hyperparams,
                **sampled_hyperparams,
            )
            # save the validation loss
            val_losses[comb_idx].append(val_loss)

        # perform garbage collection and clear JAX cache to prevent memory
        # leaks
        jax.clear_caches()
        gc.collect()
    # compute the average and standard deviation of the validation loss for
    # each combination of hyperparameters in the group
    val_losses = np.array(val_losses)
    val_loss_means = np.mean(val_losses, axis=1)
    val_loss_stds = np.std(val_losses, axis=1)

    return val_loss_means, val_loss_stds


def single_optimization_round(
    rng_key: Any,
    num_samples: int,
    all_groups: Dict[str, Dict[str, Shaped[Array, "..."]]],
    X_train: pmm.typing.Data,
    Y_train: pmm.typing.Data,
    Y_unc_train: pmm.typing.Data,
    X_val: pmm.typing.Data,
    Y_val: pmm.typing.Data,
    Y_unc_val: pmm.typing.Data,
    yscale: float,
    epochs: int,
    val_quantile: float,
    keep_best: int,
) -> Dict[str, Dict[str, Shaped[Array, "..."]]]:
    r"""
    Run a single round of optimization over all groups of hyperparameters,
    where each round consists of optimizing over each group in sequence, and
    then keeping the best `keep_best` combinations of hyperparameters in each
    group and returning them.
    """

    # compute number of combinations in each group and print them
    tot_combinations = 0
    for groupname, hypers in all_groups.items():
        lengths = [v.size for v in hypers.values() if v.size > 1]
        num_combinations = lengths[0] if len(lengths) > 0 else 1
        tot_combinations += num_combinations
        print(f"Group {groupname} has {num_combinations} combinations")

    # compute total number of training runs that will be performed in this
    # round and print it
    total_runs = tot_combinations * num_samples
    print(f"Total training runs in this round: {total_runs}")

    best_all_groups = {}
    best_val_all_groups = {}

    for groupname, hypers in all_groups.items():
        rng_key, group_key = jax.random.split(rng_key)
        print("=" * 10 + f"Optimizing group {groupname}" + "=" * 10)
        fixed_groups = {
            g: h
            for g, h in all_groups.items()
            if g != groupname
        }
        val_loss_means, val_loss_stds = run_group(
            rng_key=group_key,
            num_samples=num_samples,
            group_to_optimize=hypers,
            fixed_groups=fixed_groups,
            X_train=X_train,
            Y_train=Y_train,
            Y_unc_train=Y_unc_train,
            X_val=X_val,
            Y_val=Y_val,
            Y_unc_val=Y_unc_val,
            yscale=yscale,
            epochs=epochs,
            val_quantile=val_quantile,
        )
        # get the indices of the best combinations of hyperparameters in this
        # group, based on the average validation loss
        best_indices = np.argsort(val_loss_means)[:keep_best]
        best_val_loss_means = val_loss_means[best_indices]
        best_val_loss_stds = val_loss_stds[best_indices]

        print(f"Best validation losses for group {groupname}:")
        for i in range(keep_best):
            print(
                f"Combination {i+1}: mean={best_val_loss_means[i]:.2E},"
                f" std={best_val_loss_stds[i]:.2E}"
            )

        best_hypers = {
            k: v[best_indices] if v.size > 1 else v for k, v in hypers.items()
        }
        best_all_groups[groupname] = best_hypers
        best_val_all_groups[groupname] = {
            "mean": best_val_loss_means,
            "std": best_val_loss_stds,
        }

    return best_all_groups, best_val_all_groups


if __name__ == "__main__":
    # load the data
    (
        X_train_unsc,
        Y_train_unsc,
        _,
        X_val_unsc,
        Y_val_unsc,
        _,
    ) = load_and_unify(DATAPATH, FILENAME_BASE)

    # make or load scalers, and scale the data

    xscaler, yscaler = get_scalers(
        MODELPATH, FILENAME_BASE, X_train_unsc, Y_train_unsc
    )

    # scale the data
    X_train = xscaler.transform(X_train_unsc)
    Y_train = yscaler.transform(Y_train_unsc)
    X_val = xscaler.transform(X_val_unsc)
    Y_val = yscaler.transform(Y_val_unsc)

    weights, val_weights = get_stratified_weights(X_train, X_val)

    yscale = (
        (yscaler.data_max_ - yscaler.data_min_)
        / (yscaler.max_val - yscaler.min_val)
    ).item()

    # set up the groups of hyperparameters to optimize over
    all_groups = {
        "training": {
            "lr": LR,
            "batch_size": BATCH_SIZE,
            "warmup_epochs": WARMUP_EPOCHS,
            "transition_epochs": TRANSITION_EPOCHS,
            "mse_weight": MSE_WEIGHT,
        },
        "model_sizes": {
            "free_space_size": FREE_SPACE_SIZE,
            "in_medium_size": IN_MEDIUM_SIZE,
        },
        "basis_pmm": {
            "basis_pmm_matrix_size": BASIS_PMM_MATRIX_SIZE,
            "basis_pmm_num_eig": BASIS_PMM_NUM_EIG,
            "basis_pmm_num_secondaries": BASIS_PMM_NUM_SECONDARIES,
            "basis_pmm_num_out_features": BASIS_PMM_NUM_OUT_FEATURES,
            "basis_pmm_smoothing": BASIS_PMM_SMOOTHING,
            "basis_pmm_centered": BASIS_CENTERED,
        },
        "flow_pmm": {
            "flow_pmm_matrix_size": FLOW_PMM_MATRIX_SIZE,
            "flow_pmm_num_eig": FLOW_PMM_NUM_EIG,
            "flow_pmm_num_secondaries": FLOW_PMM_NUM_SECONDARIES,
            "flow_pmm_smoothing": FLOW_PMM_SMOOTHING,
            "flow_pmm_centered": FLOW_CENTERED,
            "s_order": S_ORDER,
            "min_exp": MIN_EXP,
        },
    }

    # coarse optimization round, try to load results first
    try:
        data = np.load(
            MODELPATH + "coarse_optimization_results.npz", allow_pickle=True
        )
        best_groups_coarse = data["best_groups"].item()
        best_val_coarse = data["best_val"].item()

        print("COARSE FOUND")
        print(best_groups_coarse)
        print(best_val_coarse)

    except FileNotFoundError:
        rng_key = jax.random.key(COARSE_SEED)
        best_groups_coarse, best_val_coarse = single_optimization_round(
            rng_key=rng_key,
            num_samples=SAMPLES_PER_SET_COARSE,
            all_groups=all_groups,
            X_train=X_train,
            Y_train=Y_train,
            Y_unc_train=weights[
                :, None
            ],  # use stratified weights as uncertainty estimates
            X_val=X_val,
            Y_val=Y_val,
            Y_unc_val=val_weights[
                :, None
            ],  # use stratified weights as uncertainty estimates
            yscale=yscale,
            epochs=EPOCHS_COARSE,
            val_quantile=QUANTILE,
            keep_best=MEDIUM_COUNT,
        )
        np.savez(
            MODELPATH + "coarse_optimization_results.npz",
            best_groups=best_groups_coarse,
            best_val=best_val_coarse,
        )

    # medium optimization round, try to load results first
    try:
        data = np.load(
            MODELPATH + "medium_optimization_results.npz", allow_pickle=True
        )
        best_groups_medium = data["best_groups"].item()
        best_val_medium = data["best_val"].item()

        print("MEDIUM FOUND")
        print(best_groups_medium)
        print(best_val_medium)
    except FileNotFoundError:
        rng_key = jax.random.key(MEDIUM_SEED)
        best_groups_medium, best_val_medium = single_optimization_round(
            rng_key=rng_key,
            num_samples=SAMPLES_PER_SET_MEDIUM,
            all_groups=best_groups_coarse,
            X_train=X_train,
            Y_train=Y_train,
            Y_unc_train=weights[:, None],
            X_val=X_val,
            Y_val=Y_val,
            Y_unc_val=val_weights[:, None],
            yscale=yscale,
            epochs=EPOCHS_MEDIUM,
            val_quantile=QUANTILE,
            keep_best=FINE_COUNT,
        )
        np.savez(
            MODELPATH + "medium_optimization_results.npz",
            best_groups=best_groups_medium,
            best_val=best_val_medium,
        )

    # fine optimization round, try to load results first
    try:
        data = np.load(
            MODELPATH + "fine_optimization_results.npz", allow_pickle=True
        )
        best_groups_fine = data["best_groups"].item()
        best_val_fine = data["best_val"].item()
        print("FINE FOUND")
        print(best_groups_fine)
        print(best_val_fine)
    except FileNotFoundError:
        rng_key = jax.random.key(FINE_SEED)
        best_groups_fine, best_val_fine = single_optimization_round(
            rng_key=rng_key,
            num_samples=SAMPLES_PER_SET_FINE,
            all_groups=best_groups_medium,
            X_train=X_train,
            Y_train=Y_train,
            Y_unc_train=weights[:, None],
            X_val=X_val,
            Y_val=Y_val,
            Y_unc_val=val_weights[:, None],
            yscale=yscale,
            epochs=EPOCHS_FINE,
            val_quantile=QUANTILE,
            # keep the same number of combinations for the final round,
            # since it's more expensive
            keep_best=FINE_COUNT,
        )
        np.savez(
            MODELPATH + "fine_optimization_results.npz",
            best_groups=best_groups_fine,
            best_val=best_val_fine,
        )
