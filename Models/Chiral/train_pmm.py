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
import numpy as onp
import parametricmatrixmodels as pmm
from parametricmatrixmodels.typing import (
    Any,
    Dict,
    Tuple,
    DataShape,
    Data,
    Params,
    State,
    HyperParams,
    ModuleCallable,
    PyTree,
)
from jaxtyping import jaxtyped, Float, Array, Inexact
from beartype import beartype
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
datapath = "../../Data/ChiralData/"
modelpath = "./ModelFiles/"
filename_base = (
    f"MATTER_TYPE_EMN450_SPLIT_DIVTHRESH_{DIV_THRESH}_"
    f"CONVTHRESH_{CONV_THRESH}_20260301.npz"
)

#######################################
# Training hyperparameters ############
#######################################

LR = 1e-3
BATCH_SIZE = 256
MSE_EPOCHS = 100
TRANSITION_EPOCHS = 500
MSE_WEIGHT = 0.1

EPOCHS = 20000

#######################################
# Model hyperparameters ###############
#######################################


FREE_SPACE_SIZE = 17
IN_MEDIUM_SIZE = 7

BASIS_PMM_MATRIX_SIZE = 13
BASIS_PMM_NUM_EIG = 5
BASIS_PMM_NUM_SECONDARIES = 5
BASIS_PMM_NUM_OUT_FEATURES = 5
BASIS_PMM_SMOOTHING = 4.0
BASIS_CENTERED = True

FLOW_PMM_MATRIX_SIZE = 13
FLOW_PMM_NUM_EIG = 2
FLOW_PMM_NUM_SECONDARIES = 5
FLOW_PMM_SMOOTHING = 2.0
FLOW_CENTERED = True
S_ORDER = 8
MIN_EXP = 4.0

INITIALIZATION_SEED = jax.random.key(0)

###############################################################################
###############################################################################
###############################################################################

(
    X_train_unsc,
    Y_train_unsc,
    Y_unc_train_unsc,
    X_val_unsc,
    Y_val_unsc,
    Y_unc_val_unsc,
) = load_and_unify(datapath, filename_base)

# make or load scalers, and scale the data

xscaler, yscaler = get_scalers(
    modelpath, filename_base, X_train_unsc, Y_train_unsc
)

# scale the data
X_train = xscaler.transform(X_train_unsc)
Y_train = yscaler.transform(Y_train_unsc)
Y_unc_train = (
    Y_unc_train_unsc
    / (yscaler.data_max_ - yscaler.data_min_)
    * (yscaler.max_val - yscaler.min_val)
)
X_val = xscaler.transform(X_val_unsc)
Y_val = yscaler.transform(Y_val_unsc)
Y_unc_val = (
    Y_unc_val_unsc
    / (yscaler.data_max_ - yscaler.data_min_)
    * (yscaler.max_val - yscaler.min_val)
)

# print the number of train/val samples in the following groups:
# chiral order 0, 1, 2, 3
# SNM vs PNM
print("Number of samples by chiral order and matter type:")
for co in np.unique(X_train_unsc["chiral_order"][:, 0]):
    for pf in np.unique(X_train_unsc["proton_frac"][:, 0]):
        n_samples = np.sum(
            (X_train_unsc["chiral_order"][:, 0] == co)
            & (X_train_unsc["proton_frac"][:, 0] == pf)
        )
        matter_type = "SNM" if pf > 0.0 else "PNM"
        print(f"Chiral Order {int(co)}, {matter_type}: {n_samples} samples")

print("Number of samples by chiral order and matter type (validation):")
for co in np.unique(X_val_unsc["chiral_order"][:, 0]):
    for pf in np.unique(X_val_unsc["proton_frac"][:, 0]):
        n_samples = np.sum(
            (X_val_unsc["chiral_order"][:, 0] == co)
            & (X_val_unsc["proton_frac"][:, 0] == pf)
        )
        matter_type = "SNM" if pf > 0.0 else "PNM"
        print(f"Chiral Order {int(co)}, {matter_type}: {n_samples} samples")

full_model = build_model(
    free_space_matrix_size=FREE_SPACE_SIZE,
    in_medium_matrix_size=IN_MEDIUM_SIZE,
    basis_pmm_matrix_size=BASIS_PMM_MATRIX_SIZE,
    basis_pmm_num_eig=BASIS_PMM_NUM_EIG,
    basis_pmm_num_secondaries=BASIS_PMM_NUM_SECONDARIES,
    basis_pmm_smoothing=BASIS_PMM_SMOOTHING,
    basis_pmm_num_out_features=BASIS_PMM_NUM_OUT_FEATURES,
    basis_pmm_centered=BASIS_CENTERED,
    flow_pmm_matrix_size=FLOW_PMM_MATRIX_SIZE,
    flow_pmm_num_eig=FLOW_PMM_NUM_EIG,
    flow_pmm_num_secondaries=FLOW_PMM_NUM_SECONDARIES,
    flow_pmm_smoothing=FLOW_PMM_SMOOTHING,
    flow_pmm_centered=FLOW_CENTERED,
    flow_sum_num_terms=S_ORDER,
    flow_min_exp=MIN_EXP,
    min_chiral_order=0.0,
    max_chiral_order=3.0,
    initialization_seed=INITIALIZATION_SEED,
)

print(full_model)
print(f"Total trainable floats: {full_model.get_num_trainable_floats()}")

print("- " * 40)


def stats(
    X_unsc,
    Y_unsc,
    X_val_unsc,
    Y_val_unsc,
    X,
    Y,
    X_val,
    Y_val,
    quantiles=[0.68, 0.95, 0.99],
):
    quantiles = np.array(quantiles)

    matter_type_masks = [
        X_unsc["proton_frac"][:, 0] > 0.0,
        X_unsc["proton_frac"][:, 0] <= 0.0,
    ]

    matter_type_masks_val = [
        X_val_unsc["proton_frac"][:, 0] > 0.0,
        X_val_unsc["proton_frac"][:, 0] <= 0.0,
    ]

    chiral_masks = [
        X_unsc["chiral_order"][:, 0] == 0.0,
        X_unsc["chiral_order"][:, 0] == 1.0,
        X_unsc["chiral_order"][:, 0] == 2.0,
        X_unsc["chiral_order"][:, 0] == 3.0,
    ]

    chiral_masks_val = [
        X_val_unsc["chiral_order"][:, 0] == 0.0,
        X_val_unsc["chiral_order"][:, 0] == 1.0,
        X_val_unsc["chiral_order"][:, 0] == 2.0,
        X_val_unsc["chiral_order"][:, 0] == 3.0,
    ]

    # compute errors (unscaled)
    Y_pred_sc = full_model(X)
    Y_val_pred_sc = full_model(X_val)
    Y_pred = yscaler.inverse_transform(Y_pred_sc)
    Y_val_pred = yscaler.inverse_transform(Y_val_pred_sc)
    residuals = Y_pred - Y_unsc
    val_residuals = Y_val_pred - Y_val_unsc

    # compute train/val MAE and quantiles, then corrcoef of residuals with each
    # feature, to check for patterns in the errors
    ae = np.abs(residuals)
    val_ae = np.abs(val_residuals)

    chiral_names = ["LO", "NLO", "N2LO", "N3LO"]
    matter_type_names = ["SNM", "PNM"]
    for ci in range(len(chiral_masks)):
        for mi in range(len(matter_type_masks)):

            mt_name = matter_type_names[mi]
            co_name = chiral_names[ci]

            mask = chiral_masks[ci] & matter_type_masks[mi]
            val_mask = chiral_masks_val[ci] & matter_type_masks_val[mi]

            ae_co_mt = ae[mask]
            val_ae_co_mt = val_ae[val_mask]
            mae = np.mean(ae_co_mt)
            val_mae = np.mean(val_ae_co_mt)

            try:
                ae_quantiles = np.quantile(ae_co_mt, quantiles)
                ae_val_quantiles = np.quantile(val_ae_co_mt, quantiles)
            except:
                ae_quantiles = np.array([np.nan] * len(quantiles))
                ae_val_quantiles = np.array([np.nan] * len(quantiles))
            print("=" * 20 + f"{mt_name} | {co_name}" + "=" * 20)
            print(f"Train MAE: {mae:.4E} (MeV)")
            print(f"Val MAE: {val_mae:.4E} (MeV)")
            print(f"Train Quantiles:")
            for q, val in zip(quantiles, ae_quantiles):
                print(f"  {q:.0%}: {val:.4E} (MeV)")
            print(f"Val Quantiles:")
            for q, val in zip(quantiles, ae_val_quantiles):
                print(f"  {q:.0%}: {val:.4E} (MeV)")

    print("=" * 20 + "Overall" + "=" * 20)
    mae = np.mean(ae)
    val_mae = np.mean(val_ae)
    ae_quantiles = np.quantile(ae, quantiles)
    ae_val_quantiles = np.quantile(val_ae, quantiles)
    print(f"Train MAE: {mae:.4E} (MeV)")
    print(f"Val MAE: {val_mae:.4E} (MeV)")
    print(f"Train Quantiles:")
    for q, val in zip(quantiles, ae_quantiles):
        print(f"  {q:.0%}: {val:.4E} (MeV)")
    print(f"Val Quantiles:")
    for q, val in zip(quantiles, ae_val_quantiles):
        print(f"  {q:.0%}: {val:.4E} (MeV)")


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
    wMSE = np.mean(w * diff ** 2)

    wmean = np.sum(w * diff)/np.sum(w)
    wVAR = np.mean(w * (diff - wmean)**2)

    var_weight = (epoch - mse_epochs) / transition_epochs
    var_weight = np.clip(var_weight, 0.0, 1.0)

    return ((mse_weight * wMSE + var_weight * wVAR)/(mse_weight + var_weight)).astype(np.float32)


yscale_ = (yscaler.data_max_ - yscaler.data_min_) / (
    yscaler.max_val - yscaler.min_val
)


QUANTILE = 0.95


def val_loss_fn(epoch, X, Y_true, Y_unc, Y_pred, quantile, yscale):
    # quantile of absolute error, val loss doesn't need to be
    # differentiable so we can just compute the quantile directly
    # converted back to unscaled MeV for easy verbose interpretation
    err = np.abs(Y_pred - Y_true)
    q = np.quantile(err, quantile) * yscale
    return q.astype(np.float32)


weights, val_weights = get_stratified_weights(X_train, X_val)

full_model.train(
    pmm.tree_util.astype(X_train, np.float32),
    Y=Y_train.astype(np.float32),
    Y_unc=weights[:, None].astype(np.float32),
    X_val=pmm.tree_util.astype(X_val, np.float32),
    Y_val=Y_val.astype(np.float32),
    Y_val_unc=val_weights[:, None].astype(np.float32),
    loss_fn=lambda e, x, y, yunc, ypred: loss_fn(e, x, y, yunc, ypred, MSE_WEIGHT, MSE_EPOCHS, TRANSITION_EPOCHS),
    val_loss_fn=lambda e, x, y, yunc, ypred: val_loss_fn(
        e, x, y, yunc, ypred, QUANTILE, yscale_.item()
    ),
    lr=LR,
    batch_size=BATCH_SIZE,
    val_batch_size=0,
    epochs=EPOCHS,
    resume=False,
)


stats(
    X_train_unsc,
    Y_train_unsc,
    X_val_unsc,
    Y_val_unsc,
    X_train,
    Y_train,
    X_val,
    Y_val,
)
print("=" * 40)

# save model
full_model.save(modelpath + "pmm_model_UNIFIED.npz")

Y_pred = full_model(X_train)
Y_val_pred = full_model(X_val)
# compute train and val MAE, pre scaling
train_mae_pre = np.mean(np.abs(Y_pred - Y_train))
val_mae_pre = np.mean(np.abs(Y_val_pred - Y_val))

print(f"Train MAE (pre scaling): {train_mae_pre:.4E}")
print(f"Val MAE (pre scaling): {val_mae_pre:.4E}")

Y_pred = yscaler.inverse_transform(Y_pred)
Y_train = yscaler.inverse_transform(Y_train)

Y_val_pred = yscaler.inverse_transform(Y_val_pred)
Y_val = yscaler.inverse_transform(Y_val)

# compute train and val MAE, post scaling
train_mae = np.mean(np.abs(Y_pred - Y_train))
val_mae = np.mean(np.abs(Y_val_pred - Y_val))
print(f"Train MAE (post scaling): {train_mae:.4E}")
print(f"Val MAE (post scaling): {val_mae:.4E}")

mt_names = {1.0: "SNM", -1.0: "PNM"}

# post-scaled train and val MAE, by chiral order and matter type
for co in onp.array(np.unique(X_train["chiral_order"][:, 0])):
    for pf in onp.array(np.unique(X_train["proton_frac"][:, 0])):
        co = int(co)
        train_mask = (X_train["chiral_order"][:, 0] == co) & (
            X_train["proton_frac"][:, 0] == pf
        )
        val_mask = (X_val["chiral_order"][:, 0] == co) & (
            X_val["proton_frac"][:, 0] == pf
        )

        train_mae_co = np.mean(
            np.abs(Y_pred[train_mask] - Y_train[train_mask])
        )
        val_mae_co = np.mean(np.abs(Y_val_pred[val_mask] - Y_val[val_mask]))
        mt = mt_names[pf]
        print(
            f"{mt} | Chiral Order {co}: Train MAE: {train_mae_co:.4E},"
            f" Val MAE: {val_mae_co:.4E}"
        )


# plot Y_pred vs Y_train
import matplotlib.pyplot as plt

# scatter Y_pred vs Y_train, color by chiral order
colors = ["C0", "C1", "C2", "C3"]

# alpha by log(Y_unc), more uncertain = more transparent
ln_unc = np.log(Y_unc_train_unsc[:, 0])
ln_val_unc = np.log(Y_unc_val_unsc[:, 0])
alphas = 0.1 + 0.9 * (ln_unc.max() - ln_unc) / (ln_unc.max() - ln_unc.min())
val_alphas = 0.1 + 0.9 * (ln_val_unc.max() - ln_val_unc) / (
    ln_val_unc.max() - ln_val_unc.min()
)

pnt_colors = [colors[int(co)] for co in X_train["chiral_order"][:, 0]]

# histogram of residuals, each chiral order a different color (not stacked)
errs_by_ch = {
    int(co): Y_pred[:, 0][X_train["chiral_order"][:, 0] == co]
    - Y_train[:, 0][X_train["chiral_order"][:, 0] == co]
    for co in onp.array(np.unique(X_train["chiral_order"][:, 0]))
}

val_errs_by_ch = {
    int(co): Y_val_pred[:, 0][X_val["chiral_order"][:, 0] == co]
    - Y_val[:, 0][X_val["chiral_order"][:, 0] == co]
    for co in onp.array(np.unique(X_val["chiral_order"][:, 0]))
}

# make a multiplot with:
# y_train vs y_pred and y_val vs y_val_pred, colored by chiral order
# train_err and val_err vs each feature
# then err vs unc

pnt_colors_val = [colors[int(co)] for co in X_val["chiral_order"][:, 0]]

train_err = Y_pred[:, 0] - Y_train[:, 0]
val_err = Y_val_pred[:, 0] - Y_val[:, 0]

# features are D2, F2, rho, s, numSPS, chiral_order
fig, axes = plt.subplots(1, 13, figsize=(64, 8))

# Y vs Y_pred

Y_min = min(Y_train.min(), Y_val.min())
Y_max = max(Y_train.max(), Y_val.max())

axes[0].scatter(
    Y_train,
    Y_pred,
    c=pnt_colors,
    alpha=alphas,
    label="Train",
    marker="o",
)
axes[0].scatter(
    Y_val,
    Y_val_pred,
    c=pnt_colors_val,
    alpha=val_alphas,
    label="Validation",
    marker="s",
)
axes[0].plot(
    [Y_min, Y_max],
    [Y_min, Y_max],
    "k--",
)
axes[0].set_xlabel(r"$E_0$ (MeV)")
axes[0].set_ylabel(r"$E_0^{\mathrm{pred}}$ (MeV)")
axes[0].legend()

# plot chiral order histogram first
for co, errs in val_errs_by_ch.items():
    # zorder = max(chiral_order) - co to have the lower chiral orders on top
    _, _, p = axes[~3].hist(
        errs,
        bins=50,
        alpha=0.5,
        label=f"Chiral Order {int(co)}",
        color=colors[int(co)],
        density=True,
        zorder=10 - int(co),
    )
    # normalize the max height to 1.0
    max_height = max([item.get_height() for item in p])
    for item in p:
        item.set_height(item.get_height() / max_height)
axes[~3].legend()
axes[~3].set_xlabel(r"Residuals ($Y_{\mathrm{pred}} - Y_{\mathrm{val}}$)")
axes[~3].set_ylabel("Normalized Counts")
# hide y ticks
axes[~3].set_yticks([])
axes[~3].axvline(0, color="k", linestyle="--")
axes[~3].set_ylim(0, 1.1)
axes[~3].set_xlim(-1, 1)

# plot errors vs each feature

features = (
    [
        "LECs:D2",
        "LECs:F2",
    ]
    + (["LECs:cD", "LECs:cE"])
    + ["rho", "s", "numSPS", "proton_frac"]
)
for i, feature in enumerate(features):
    if ":" in feature:
        feat_name, sub_name = feature.split(":")
        f_train = X_train_unsc[feat_name][sub_name][:, 0]
        f_val = X_val_unsc[feat_name][sub_name][:, 0]
    else:
        feat_name, sub_name = feature, None
        f_train = X_train_unsc[feature][:, 0]
        f_val = X_val_unsc[feature][:, 0]

    axes[i + 1].scatter(
        f_train,
        train_err,
        c=pnt_colors,
        alpha=alphas,
        label="Train",
        marker="o",
    )
    axes[i + 1].scatter(
        f_val,
        val_err,
        c=pnt_colors_val,
        alpha=val_alphas,
        label="Validation",
        marker="s",
    )
    if sub_name is not None:
        axes[i + 1].set_xlabel(f"{sub_name}")
    else:
        axes[i + 1].set_xlabel(f"{feat_name}")
    axes[i + 1].set_ylabel(r"Residuals ($E_0^{\mathrm{pred}} - E_0$) (MeV)")
    axes[i + 1].axhline(0, color="k", linestyle="--")
    axes[i + 1].legend()

# plot errors vs unc
axes[~2].scatter(
    Y_unc_train_unsc[:, 0] / np.abs(Y_train[:, 0]),
    train_err,
    c=pnt_colors,
    alpha=alphas,
    label="Train",
    marker="o",
)
axes[~2].scatter(
    Y_unc_val_unsc[:, 0] / np.abs(Y_val[:, 0]),
    val_err,
    c=pnt_colors_val,
    alpha=val_alphas,
    label="Validation",
    marker="s",
)
axes[~2].set_xlabel(r"$|\Delta E^{(2)} + \Delta E^{(3)}|/|E_0|$ (MeV)")
axes[~2].set_ylabel(r"Residuals ($E_0^{\mathrm{pred}} - E_0$) (MeV)")
axes[~2].axhline(0, color="k", linestyle="--")
vlines = [1e-5, 1e-4, 5e-5, 5e-4]
for v in vlines:
    axes[~2].axvline(v, color="k", linestyle=":", alpha=0.25, lw=1, zorder=0)
axes[~2].legend()
axes[~2].set_xscale("log")

# abs err vs E
# abs rel diff vs E
train_rel_diff = (
    100
    * np.abs(train_err)
    / (0.5 * (np.abs(Y_train[:, 0]) + np.abs(Y_pred[:, 0])))
)
val_rel_diff = (
    100
    * np.abs(val_err)
    / (0.5 * (np.abs(Y_val[:, 0]) + np.abs(Y_val_pred[:, 0])))
)
axes[~1].scatter(
    Y_train[:, 0],
    np.abs(train_err),
    c=pnt_colors,
    alpha=alphas,
    label="Train",
    marker="o",
)
axes[~1].scatter(
    Y_val[:, 0],
    np.abs(val_err),
    c=pnt_colors_val,
    alpha=val_alphas,
    label="Validation",
    marker="s",
)
axes[~1].set_xlabel(r"$E_0$ (MeV)")
axes[~1].set_ylabel(r"Absolute Residuals $|E_0^{\mathrm{pred}} - E_0|$ (MeV)")
axes[~1].axhline(0, color="k", linestyle="--")
axes[~1].legend()

axes[~0].scatter(
    Y_train[:, 0],
    train_rel_diff,
    c=pnt_colors,
    alpha=alphas,
    label="Train",
    marker="o",
)
axes[~0].scatter(
    Y_val[:, 0],
    val_rel_diff,
    c=pnt_colors_val,
    alpha=val_alphas,
    label="Validation",
    marker="s",
)
axes[~0].set_xlabel(r"$E_0$ (MeV)")
axes[~0].set_ylabel(
    r"Relative Residuals $\frac{|E_0^{\mathrm{pred}} - E_0|}{0.5(|E_0| +"
    r" |E_0^{\mathrm{pred}}|)}$"
)
axes[~0].axhline(0, color="k", linestyle="--")
axes[~0].legend()
axes[~0].set_ylim(0, 10)

# plt.tight_layout()
# plt.show()
fig.savefig("pmm_UNIFIED.pdf", bbox_inches="tight")
