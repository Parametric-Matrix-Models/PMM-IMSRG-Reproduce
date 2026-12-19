import os

# performance-related environment variables (optional)
os.environ["XLA_FLAGS"] = (
    "--xla_gpu_triton_gemm_any=True "
    "--xla_gpu_enable_latency_hiding_scheduler=true "
)

# workaround for memory bug with Hopper GPUs
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax

# force CPU
jax.config.update("jax_platform_name", "cpu")

# maximize JAX runtime performance, at the cost of compilation time (optional)
jax.config.update("jax_optimization_level", "O3")
jax.config.update("jax_exec_time_optimization_effort", 1.0)

# configure JAX compilation cache (optional)
# jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
# jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
# jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
# jax.config.update(
#    "jax_persistent_cache_enable_xla_caches",
#    "xla_gpu_per_fusion_autotune_cache_dir",
# )

# enable 64-bit floats (required)
jax.config.update("jax_enable_x64", True)

# all other imports
from scalers import get_scalers
import parametricmatrixmodels as pmm
from chiralimsrg_pmm import *
from saturation_point_model import (
    SaturationPointModel,
    sample_from_quantiles,
    get_median_and_confidence_intervals,
)
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

if __name__ == "__main__":

    # empirical values
    nsat_emp = 0.157  # fm^-3
    dnsat_emp = 0.01  # fm^-3
    Esat_emp = -15.97  # MeV
    dEsat_emp = 0.4  # MeV
    S_emp = 32.0  # MeV
    dS_emp = 4.0  # MeV
    L_emp = 50.0  # MeV
    dL_emp = 30.0  # MeV
    K_emp = 240.0  # MeV
    dK_emp = 30.0  # MeV

    modelpath = "./ModelFiles/"
    filename_base = (
        f"MATTER_TYPE_EMN450_SPLIT_DIVTHRESH_5_CONVTHRESH_0.1_20260301.npz"
    )
    # load scalers
    xscaler, yscaler = get_scalers(
        modelpath, filename_base, None, None, require_load=True
    )

    # load the model
    conformal_model = pmm.conformal.ConformalizedModel.from_file(
        modelpath + "conformal_model_UNIFIED.npz"
    )

    # make the saturation point model
    saturation_model = SaturationPointModel(conformal_model, xscaler, yscaler)

    np.random.seed(0)

    # total number of LEC samples
    N_samples = 20000

    # LECs
    cD_range = (-5.0, 5.0)
    cE_range = (-5.0, 5.0)
    D2_range = (-0.0, 0.0)
    F2_range = (-5.0, 5.0)
    cD = np.random.uniform(cD_range[0], cD_range[1], N_samples)
    cE = np.random.uniform(cE_range[0], cE_range[1], N_samples)
    D2 = np.random.uniform(D2_range[0], D2_range[1], N_samples)
    F2 = np.random.uniform(F2_range[0], F2_range[1], N_samples)

    # Hamiltonian params
    numSPS = np.inf
    s = np.inf
    # only search for nsat at N3LO:
    chiral_order_for_saturation_point = 3

    # limits of density, see saturation_model.get_saturation_point.__doc__
    # for more details
    rho_lim = (0.1, 0.22)  # fm^-3

    # number of points in rho grid to initially search for saturation point
    # defined here from the desired grid spacing of 0.01 fm^-3
    num_rho_coarse = int((rho_lim[1] - rho_lim[0]) / 0.01) + 1

    # number of points in rho grid to refine each coarse saturation point
    # estimate. the fine search will be performed in a window of +/-
    # delta_rho_coarse around the coarse saturation point estimate, where
    # delta_rho_coarse is the spacing of the coarse rho grid, in this case 0.01
    # fm^-3. here again we define the number of points from the desired fine
    # grid spacing of 0.0002 fm^-3
    num_rho_fine = int(0.02 / 0.0002) + 1

    # step size in rho for finite differences
    finite_diff_delta_rho = 0.001  # fm^-3

    # miscoverage level(s) for conformal prediction intervals, can be either a
    # scalar or an array of shape (num_alphas,)
    alpha = 1 - 0.682689492137

    # maximum batch size for sampling, for memory management and performance
    # larger values *can* be faster
    # the query will be internally split into batches of this size - so even
    # queries of 10k+ samples will only require the memory for max_batch_size
    # samples during model evaluation (but the memory for the output arrays
    # will of course still scale with the total query size)
    max_batch_size = 100

    # !!! THE MOST IMPORTANT PARAMETER !!!
    # whether or not to compile the constituent functions in such a way to
    # avoid the number of recompilations performed when calling
    # get_saturation_point many times
    # NOTE: ADDITIONAL INFORMATION ON THIS PARAMETER:
    # precisely what `.get_saturation_properties` and `.get_saturation_point`
    # does is first to evaluate the model on the coarse rho grid. assuming
    # `num_rho_coarse` doesn't change between calls, this will only trigger a
    # single compilation only the first time it's called. however, only samples
    # that were found to saturate will be evaluated on the fine rho grid,
    # meaning that the size of the arrays during the fine search will change
    # each call depending on the specific LEC samples. the maximum size of this
    # model evaluation will be `query_size * num_rho_fine`, and the minimum
    # will be 0, with the possible intermediate sizes being all multiples of
    # `num_rho_fine`. each time a new size is encountered during the fine
    # search, a recompilation will be triggered. for example if `query_size` is
    # 10, then the fine search may be recompiled up to 10 times (0 doesn't need
    # to be compiled since it short-circuits and returns NaNs). if
    # verbose=True, each time you see ``Found X good samples...'' for a new X,
    # the model is recompiled for this X. this
    # recompilation is what `avoid_recompilation` is designed to avoid: if
    # `avoid_recompilation` is True, then the fine search is scattered in such
    # a way as to never require recompilation, which is useful if query_size is
    # so large that you are unlikely to encounter all possible sizes during the
    # fine search, therefore avoiding recompiling before every single fine
    # search. `avoid_recompilation=False` will be much faster on average when
    # compilation times are ignored, and so for small values of
    # `query_size` compared to the number of calls to
    # `.get_saturation_properties` or `.get_saturation_point`, it is preferable
    # to set `avoid_recompilation=False` and just pay the cost of recompilation
    # during the first few calls. quick empirical tests suggest that
    # `avoid_recompilation=False` is good for query_size up to at least 20 when
    # calling the saturation point model up to 200 times
    avoid_recompilation = False

    # verbose printing of progress (improved)
    verbose = True

    # compute only saturation point
    nsat, Esat, (dnsat, dEsat) = saturation_model.get_saturation_point(
        cD,
        cE,
        D2,
        F2,
        chiral_order_for_saturation_point,
        numSPS,
        s=s,
        proton_frac=0.5,
        rho_lim=rho_lim,
        num_rho_coarse=num_rho_coarse,
        num_rho_fine=num_rho_fine,
        finite_diff_delta_rho=finite_diff_delta_rho,
        alpha=alpha,
        max_batch_size=max_batch_size,
        avoid_recompilation=avoid_recompilation,
        verbose=verbose,
    )
    np.savez(
        modelpath
        + f"saturation_points_chi{chiral_order_for_saturation_point}_cD{cD_range[0]}to{cD_range[1]}_cE{cE_range[0]}to{cE_range[1]}_D2{D2_range[0]}to{D2_range[1]}_F2{F2_range[0]}to{F2_range[1]}_alpha{alpha:.4f}.npz",
        rho_sat=nsat,
        E_sat=Esat,
        d_rho_sats=dnsat,
        dE_sats=dEsat,
        cD=cD,
        cE=cE,
        D2=D2,
        F2=F2,
    )
