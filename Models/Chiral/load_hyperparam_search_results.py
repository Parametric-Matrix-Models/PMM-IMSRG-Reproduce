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
#jax.config.update("jax_exec_time_optimization_effort", 1.0)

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


def get_size(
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
):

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
        initialization_seed=0,
        verbose=False,
    )

    return model.get_num_trainable_floats()


def load_from_file(
    filename: str,
):
    data = onp.load(MODELPATH + filename, allow_pickle=True)
    best_groups = data["best_groups"].item()
    best_val = data["best_val"].item()
    num_comb = list(list(best_groups.values())[0].values())[0].shape[0]
    groups = best_groups.keys()
    r"""
        best_groups is a dict of {group_name: {hyperparam_name: array of shape (num_comb,)}}.

        best_val is simillarly {group_name: array of shape (num_comb,)}.

        best_groups[group][...][idx] gives the values of the hyperparameters
        for the idx-th combination of hyperparameters for the group "group"
        when optimizing the hyperparameters of that group

        here we take all combinations of the best hyperparameters between the
        groups and compute the size of the model for each combination
    """

    sizes = []
    hyperparam_list = []
    for group in groups:
        if group == "training":
            continue
        hyperparams = {}
        for in_group_idx in range(num_comb):
            for in_group_hyper_name, in_group_hyper_values in best_groups[
                group
            ].items():
                hyperparams[in_group_hyper_name] = in_group_hyper_values[
                    in_group_idx
                ].item()
            for out_group_idx in range(num_comb):
                for out_group in groups:
                    if out_group == "training":
                        continue
                    if out_group == group:
                        continue
                    for (
                        out_group_hyper_name,
                        out_group_hyper_values,
                    ) in best_groups[out_group].items():
                        hyperparams[out_group_hyper_name] = (
                            out_group_hyper_values[out_group_idx]
                        ).item()

                size = get_size(**hyperparams)
                sizes.append(size)
                hyperparam_list.append({k: v for k, v in hyperparams.items()})

    # establish a canonical ordering of the hyperparameters for printing
    key_order = []
    for group in groups:
        if group == "training":
            continue
        for hyper_name in best_groups[group].keys():
            if hyper_name not in key_order:
                key_order.append(hyper_name)

    for hyperparams, size in zip(hyperparam_list, sizes):
        print("- " * 40)
        print(f"Model size: {size} floats")
        for hyper_name in key_order:
            print(f"{hyper_name}: {hyperparams[hyper_name]}")

    # print training group
    for hyper_name, hyper_values in best_groups["training"].items():
        print("- " * 40)
        print(f"{hyper_name}: {hyper_values}")


if __name__ == "__main__":
    print("\n" + "=" * 80 + "\n")
    load_from_file("coarse_optimization_results.npz")
    print("\n" + "=" * 80 + "\n")
    load_from_file("medium_optimization_results.npz")
    print("\n" + "=" * 80 + "\n")
    load_from_file("fine_optimization_results.npz")
