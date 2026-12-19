import jax
import jax.numpy as np
import numpy as onp
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import font_manager
import matplotlib as mpl
import datetime
import corner
from parametricmatrixmodels import tree_util

mpl.rcParams["font.family"] = "serif"
cmfont = font_manager.FontProperties(
    fname=mpl.get_data_path() + "/fonts/ttf/cmr10.ttf"
)
mpl.rcParams["font.serif"] = cmfont.get_name()
mpl.rcParams["mathtext.fontset"] = "cm"
mpl.rcParams["axes.unicode_minus"] = False

plt.rcParams["axes.labelsize"] = 36
plt.rcParams["xtick.labelsize"] = 24
plt.rcParams["ytick.labelsize"] = 24

# simulations that diverge before s = DIV_THRESH are discarded
DIV_THRESH = 5
# points that have |DE2+DE3| / |E| above CONV_THRESH are considered so not
# converged that they are not useful and are discarded
CONV_THRESH = 1e-1

# save with filename that includes the date
date_str = "20260301"
savefile_base = (
    "./ChiralData/MATTER_TYPE"
    f"_EMN450_SPLIT_DIVTHRESH_{DIV_THRESH}"
    f"_CONVTHRESH_{CONV_THRESH}_{date_str}.npz"
)


def get_data(matter_type, split):
    data = onp.load(
        savefile_base.replace("MATTER_TYPE", matter_type).replace(
            "SPLIT", split
        ),
        allow_pickle=True,
    )
    X = data[f"X_{split.lower()}"].item()
    Y = data[f"Y_{split.lower()}"]
    Y_unc = data[f"Y_unc_{split.lower()}"]
    return X, Y, Y_unc


## concat all features (nested dict values) into one array for each set
# feature_names = [
#    "chiral_order",
#    "LECs:D2",
#    "LECs:F2",
#    "LECs:cD",
#    "LECs:cE",
#    "numSPS",
#    "rho",
#    "s",
# ]
#
#
# def get_as_array(X):
#    LEC_feature_names = [
#        k.split(":")[1] for k in feature_names if k.startswith("LECs:")
#    ]
#    LEC_feature_names = [k for k in LEC_feature_names if k in X["LECs"].keys()]
#    LEC_features = {k: X["LECs"][k] for k in LEC_feature_names}
#    feature_names_ = []
#    features_ = []
#    for k in feature_names:
#        if k.startswith("LECs:"):
#            if k.split(":")[1] not in LEC_features:
#                continue
#            feature_names_.append(k)
#            features_.append(LEC_features[k.split(":")[1]])
#        else:
#            feature_names_.append(k)
#            features_.append(X[k])
#
#    return feature_names_, onp.column_stack(features_)
#
#
# X_PNM_train_labels, X_PNM_train = get_as_array(X_PNM_train)
# fig = corner.corner(
#    X_PNM_train, labels=X_PNM_train_labels, show_titles=False, color="C0"
# )
# X_PNM_val_labels, X_PNM_val = get_as_array(X_PNM_val)
# corner.corner(
#    X_PNM_val, labels=X_PNM_val_labels, show_titles=False, color="C1", fig=fig
# )
# X_PNM_cal_labels, X_PNM_cal = get_as_array(X_PNM_cal)
# corner.corner(
#    X_PNM_cal, labels=X_PNM_cal_labels, show_titles=False, color="C2", fig=fig
# )
# X_PNM_test_labels, X_PNM_test = get_as_array(X_PNM_test)
# corner.corner(
#    X_PNM_test,
#    labels=X_PNM_test_labels,
#    show_titles=False,
#    color="C3",
#    fig=fig,
# )
# plt.show()
#
# exit()
# plot splits by various features


def numSPS_to_numShells(numSPS, matter_type):
    r"""
    The numSPS values and their corresponding numShells values present in the
    data are:
    numSPS : [ 294  342  358  406  502  514  610  682  730  778  874 1238 1694]
    numShells : [ 5  6  7  8  9 10 11 12 13 14 15 20 25]

    numSPS is twice for SNM
    """
    table = {
        294: 5,
        342: 6,
        358: 7,
        406: 8,
        502: 9,
        514: 10,
        610: 11,
        682: 12,
        730: 13,
        778: 14,
        874: 15,
        1238: 20,
        1694: 25,
    }
    lookup_keys = onp.array(numSPS / (2 if matter_type == "SNM" else 1))
    numShells = onp.array([table[k] for k in lookup_keys])
    return numShells


X_PNM_train, Y_PNM_train, Y_PNM_train_unc = get_data("PNM", "TRAIN")
X_PNM_val, Y_PNM_val, Y_PNM_val_unc = get_data("PNM", "VAL")
X_PNM_cal, Y_PNM_cal, Y_PNM_cal_unc = get_data("PNM", "CAL")
X_PNM_test, Y_PNM_test, Y_PNM_test_unc = get_data("PNM", "TEST")
X_SNM_train, Y_SNM_train, Y_SNM_train_unc = get_data("SNM", "TRAIN")
X_SNM_val, Y_SNM_val, Y_SNM_val_unc = get_data("SNM", "VAL")
X_SNM_cal, Y_SNM_cal, Y_SNM_cal_unc = get_data("SNM", "CAL")
X_SNM_test, Y_SNM_test, Y_SNM_test_unc = get_data("SNM", "TEST")

X_PNM_all = tree_util.concatenate(
    [X_PNM_train, X_PNM_val, X_PNM_cal, X_PNM_test], axis=0
)
X_SNM_all = tree_util.concatenate(
    [X_SNM_train, X_SNM_val, X_SNM_cal, X_SNM_test], axis=0
)

numShells_PNM_all = numSPS_to_numShells(X_PNM_all["numSPS"], "PNM")
numShells_SNM_all = numSPS_to_numShells(X_SNM_all["numSPS"], "SNM")

numShells_unique_all = onp.unique(
    np.concatenate([numShells_PNM_all, numShells_SNM_all])
)

s_PNM_all = X_PNM_all["s"]
s_SNM_all = X_SNM_all["s"]

unc_PNM_train = Y_PNM_train_unc / np.abs(Y_PNM_train)
unc_PNM_val = Y_PNM_val_unc / np.abs(Y_PNM_val)
unc_PNM_cal = Y_PNM_cal_unc / np.abs(Y_PNM_cal)
unc_PNM_test = Y_PNM_test_unc / np.abs(Y_PNM_test)
unc_SNM_train = Y_SNM_train_unc / np.abs(Y_SNM_train)
unc_SNM_val = Y_SNM_val_unc / np.abs(Y_SNM_val)
unc_SNM_cal = Y_SNM_cal_unc / np.abs(Y_SNM_cal)
unc_SNM_test = Y_SNM_test_unc / np.abs(Y_SNM_test)

unc_PNM_all = onp.concatenate(
    (unc_PNM_train, unc_PNM_val, unc_PNM_cal, unc_PNM_test)
)
unc_SNM_all = onp.concatenate(
    (unc_SNM_train, unc_SNM_val, unc_SNM_cal, unc_SNM_test)
)
unc_all = np.concatenate([unc_PNM_all, unc_SNM_all])

fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex="col", sharey="row")

cmap = plt.get_cmap("tab10")
colors_list = [cmap(i) for i in range(4)]
lw = 3

# plot bin-normalized proportions of each set in each bin
bins = (
    np.arange(
        int(np.min(numShells_unique_all)),
        int(np.max(numShells_unique_all)) + 2,
    )
    - 0.5
)

numShells_PNM_hists = [
    onp.histogram(
        numSPS_to_numShells(X["numSPS"], "PNM"),
        bins=bins,
        density=False,
    )[0]
    for X in [X_PNM_train, X_PNM_val, X_PNM_cal, X_PNM_test]
]
numShells_SNM_hists = [
    onp.histogram(
        numSPS_to_numShells(X["numSPS"], "SNM"),
        bins=bins,
        density=False,
    )[0]
    for X in [X_SNM_train, X_SNM_val, X_SNM_cal, X_SNM_test]
]
# normalize each bin to sum to 1, if the bin is non-zero
numShells_PNM_hists = onp.array(numShells_PNM_hists)
numShells_SNM_hists = onp.array(numShells_SNM_hists)
numShells_PNM_hists_sum = onp.sum(numShells_PNM_hists, axis=0)
numShells_SNM_hists_sum = onp.sum(numShells_SNM_hists, axis=0)
numShells_PNM_propcurves = onp.where(
    numShells_PNM_hists_sum > 0,
    numShells_PNM_hists / numShells_PNM_hists_sum,
    onp.nan,
)
numShells_SNM_propcurves = onp.where(
    numShells_SNM_hists_sum > 0,
    numShells_SNM_hists / numShells_SNM_hists_sum,
    onp.nan,
)

# plot as lines
for i in range(4):
    axes[0, 0].plot(
        bins[:-1] + 0.5,
        numShells_SNM_propcurves[i],
        color=colors_list[i],
        ls="",
        marker="_",
        ms=10,
        mew=3,
    )
for i in range(4):
    axes[1, 0].plot(
        bins[:-1] + 0.5,
        numShells_PNM_propcurves[i],
        color=colors_list[i],
        ls="",
        marker="_",
        ms=10,
        mew=3,
    )


# repeat for s
nbins = np.unique(np.concatenate([s_PNM_all, s_SNM_all])).shape[0]
bins = np.linspace(
    np.min(np.concatenate([s_PNM_all, s_SNM_all])),
    np.max(np.concatenate([s_PNM_all, s_SNM_all])),
    nbins + 1,
)
s_PNM_hists = [
    onp.histogram(
        X["s"],
        bins=bins,
        density=False,
    )[0]
    for X in [X_PNM_train, X_PNM_val, X_PNM_cal, X_PNM_test]
]
s_SNM_hists = [
    onp.histogram(
        X["s"],
        bins=bins,
        density=False,
    )[0]
    for X in [X_SNM_train, X_SNM_val, X_SNM_cal, X_SNM_test]
]
# normalize each bin to sum to 1, if the bin is non-zero
s_PNM_hists = onp.array(s_PNM_hists)
s_PNM_hists_sum = onp.sum(s_PNM_hists, axis=0)
s_PNM_propcurves = onp.where(
    s_PNM_hists_sum > 0,
    s_PNM_hists / s_PNM_hists_sum,
    0,
)
s_SNM_hists = onp.array(s_SNM_hists)
s_SNM_hists_sum = onp.sum(s_SNM_hists, axis=0)
s_SNM_propcurves = onp.where(
    s_SNM_hists_sum > 0,
    s_SNM_hists / s_SNM_hists_sum,
    0,
)
# plot as lines
for i in range(4):
    axes[0, 1].plot(
        bins[:-1],
        s_SNM_propcurves[i],
        color=colors_list[i],
        lw=lw,
    )
for i in range(4):
    axes[1, 1].plot(
        bins[:-1],
        s_PNM_propcurves[i],
        color=colors_list[i],
        lw=lw,
    )

# repeat for convergence metric
nbins = 100
bins = np.logspace(
    np.log10(np.min(unc_all)),
    np.log10(np.max(unc_all)),
    nbins + 1,
    base=10,
)
conv_PNM_hists = [
    onp.histogram(
        unc,
        bins=bins,
        density=False,
    )[0]
    for unc in [unc_PNM_train, unc_PNM_val, unc_PNM_cal, unc_PNM_test]
]
conv_SNM_hists = [
    onp.histogram(
        unc,
        bins=bins,
        density=False,
    )[0]
    for unc in [unc_SNM_train, unc_SNM_val, unc_SNM_cal, unc_SNM_test]
]
# normalize each bin to sum to 1, if the bin is non-zero
conv_PNM_hists = onp.array(conv_PNM_hists)
conv_PNM_hists_sum = onp.sum(conv_PNM_hists, axis=0)
conv_PNM_hists_curves = onp.where(
    conv_PNM_hists_sum > 0,
    conv_PNM_hists / conv_PNM_hists_sum,
    0,
)
conv_SNM_hists = onp.array(conv_SNM_hists)
conv_SNM_hists_sum = onp.sum(conv_SNM_hists, axis=0)
conv_SNM_hists_curves = onp.where(
    conv_SNM_hists_sum > 0,
    conv_SNM_hists / conv_SNM_hists_sum,
    0,
)

# plot as lines
for i in range(4):
    axes[0, 2].plot(
        bins[:-1],
        conv_SNM_hists_curves[i],
        color=colors_list[i],
        lw=lw,
    )
for i in range(4):
    axes[1, 2].plot(
        bins[:-1],
        conv_PNM_hists_curves[i],
        color=colors_list[i],
        lw=lw,
    )


axes[0, 2].set_xscale("log")
# reverse x-axis for convergence metric
axes[0, 2].invert_xaxis()

axes[0, 0].set_ylabel("SNM", labelpad=-10)  # \n" + r"Proportion $\%$")
axes[1, 0].set_ylabel("PNM", labelpad=-10)  # \n" + r"Proportion $\%$")
axes[1, 0].set_xlabel("Num. Shells")
axes[1, 1].set_xlabel("$s$")
axes[1, 2].set_xlabel(r"$\left|\frac{\Delta E_{2} + \Delta E_{3}}{E}\right|$")
# only have yticks on left column
for ax in axes[:, 1:].flatten():
    # hide yticks without actually removing them, to keep the grid
    for tick in ax.yaxis.get_major_ticks():
        tick.tick1line.set_visible(False)
        tick.tick2line.set_visible(False)
        tick.label1.set_visible(False)
        tick.label2.set_visible(False)

axes[0, 0].set_xticks([5, 10, 15, 20, 25])
xlim = axes[0, 0].get_xlim()
axes[0, 0].set_xlim([xlim[0], xlim[1] + 1])
axes[0, 1].set_xticks([0, 5, 10, 15, 20, 25])
axes[0, 2].set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
axes[0, 2].set_xticklabels(
    [r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r""],
)
axes[1, 2].tick_params(axis="x", which="major", labelsize=22)

ylim = axes[0, 0].get_ylim()
pad = 0.05
axes[0, 0].set_ylim([ylim[0], ylim[1] + pad])
axes[1, 0].set_ylim([ylim[0], ylim[1] + pad])
axes[0, 0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axes[1, 0].set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axes[0, 0].set_yticklabels(
    [r"$0\%$", r"$25\%$", r"$50\%$", r"$75\%$", r"$100\%$"]
)
axes[1, 0].set_yticklabels(
    [r"$0\%$", r"$25\%$", r"$50\%$", r"$75\%$", r"$100\%$"]
)

# letter (a), (b), (c), etc at upper left of each subplot
subplot_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
for i, ax in enumerate(axes.flatten()):
    ax.text(
        0.025,
        0.95,
        subplot_labels[i],
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=24,
    )

# suptitle
fig.suptitle(
    "Stratified Partitions",
    fontsize=36,
)

# finally, a custom legend in the bottom center plot

# labels = [
#    f"Training (${n_train}$pnts, ${p_train:.1%}$)".replace("%", r"\%"),
#    f"Validation (${n_val}$pnts, ${p_val:.1%}$)".replace("%", r"\%"),
#    f"Calibration (${n_cal}$pnts, ${p_cal:.1%}$)".replace("%", r"\%"),
#    f"Testing (${n_test}$pnts, ${p_test:.1%}$)".replace("%", r"\%"),
# ]
labels = ["Train", "Val.", "Cal.", "Test"]

patches = [
    mpl.patches.Patch(color=colors_list[i], label=label)
    for i, label in enumerate(labels)
]
axes[0, 0].legend(
    handles=patches,
    loc="upper right",
    frameon=False,
    fontsize=24,
    ncol=2,
    columnspacing=0.5,
    handletextpad=0.1,
    handlelength=1.0,
    borderpad=0.0,
    borderaxespad=0.25,
    labelspacing=0.05,
)

# text at upper right of axes[1, 0] for the total number of points in SNM/PNM
n_SNM = X_SNM_all["numSPS"].shape[0]
n_PNM = X_PNM_all["numSPS"].shape[0]
axes[1, 0].text(
    0.95,
    0.95,
    f"SNM: {n_SNM} pts\nPNM: {n_PNM} pts",
    transform=axes[1, 0].transAxes,
    ha="right",
    va="top",
    fontsize=24,
)

# make xticks and yticks longer and thicker
for ax in axes.flatten():
    ax.tick_params(
        axis="both",
        which="major",
        length=10,
        width=2,
    )
    for spines in ax.spines.values():
        spines.set_linewidth(2)

# remove spacing between subplots
fig.subplots_adjust(wspace=0.00, hspace=0.00)
fig.savefig("dataset_splits_by_features.pdf", bbox_inches="tight")
