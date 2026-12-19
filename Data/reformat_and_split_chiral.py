import jax
import jax.numpy as np
import numpy as onp
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import font_manager
import matplotlib as mpl
import datetime

mpl.rcParams["font.family"] = "serif"
cmfont = font_manager.FontProperties(
    fname=mpl.get_data_path() + "/fonts/ttf/cmr10.ttf"
)
mpl.rcParams["font.serif"] = cmfont.get_name()
mpl.rcParams["mathtext.fontset"] = "cm"
mpl.rcParams["axes.unicode_minus"] = False

plt.rcParams["axes.labelsize"] = 36
plt.rcParams["xtick.labelsize"] = 28
plt.rcParams["ytick.labelsize"] = 28

r"""
    FIXED PARTITIONING OF DATASET

    RANDOM KEY WILL ALWAYS BE jax.random.key(12022025)
    TRAINING SET: 70%
    VALIDATION SET: 10%
    CALIBRATION SET: 10%
    TEST SET: 10%
"""

key = jax.random.key(12022025)

MATTER_TYPE = "SNM"
SNM = MATTER_TYPE == "SNM"

# simulations that diverge before s = DIV_THRESH are discarded
DIV_THRESH = 5
# points that have |DE2+DE3| / |E| above CONV_THRESH are considered so not
# converged that they are not useful and are discarded
CONV_THRESH = 1e-1

datafile = (
    f"./ChiralData/IMSRG_{MATTER_TYPE}_EMN450_parsed_results"
    f"_divthresh_{DIV_THRESH}.npz"
)
data = onp.load(datafile, allow_pickle=True)
X_labels = data["X_labels"]
Y_labels = data["Y_labels"]
Y_unc_labels = data["Y_unc_labels"]
X = data["X"]
Y = data["Y"]
Y_unc = data["Y_unc"]


# de-duplicate data where chiral_order < 2
# for these points, the LECs do not matter, so we need to keep only a single
# copy of each unique (rho, numSPS, s) point
def deduplicate_data(X, Y, Y_unc):
    seen = set()
    unique_indices = []
    rho_index = X_labels.tolist().index("density")
    numSPS_index = X_labels.tolist().index("numSPS")
    s_index = X_labels.tolist().index("s")
    chiral_order_index = X_labels.tolist().index("chiralOrderInt")
    for i in range(len(Y)):
        if X[i, chiral_order_index] < 2:
            key = (
                X[i, rho_index],
                X[i, numSPS_index],
                X[i, s_index],
            )
            if key not in seen:
                seen.add(key)
                unique_indices.append(i)
        else:
            unique_indices.append(i)
    unique_indices = onp.array(unique_indices)
    X_dedup = X[unique_indices]
    Y_dedup = Y[unique_indices]
    Y_unc_dedup = Y_unc[unique_indices]
    return X_dedup, Y_dedup, Y_unc_dedup


X, Y, Y_unc = deduplicate_data(X, Y, Y_unc)

N = X.shape[0]

X_shuffled = jax.random.permutation(key, X, axis=0)
Y_shuffled = jax.random.permutation(key, Y, axis=0)
Y_unc_shuffled = jax.random.permutation(key, Y_unc, axis=0)

# we compute the convergence metric as |DE2+DE3| / |E|
# since |DE2+DE3| < epsilon is the absolute convergence criterion during IMSRG
# Y_unc[:, 2] is |DE2+DE3|

conv_metric = Y_unc_shuffled[:, 2] / np.abs(Y_shuffled[:, 0])

# throw away any points where the convergence metric is above the threshold,
# since these are essentially non-converged and not useful for training or
# evaluation
conv_mask = conv_metric < CONV_THRESH
X_shuffled = X_shuffled[conv_mask]
Y_shuffled = Y_shuffled[conv_mask]
Y_unc_shuffled = Y_unc_shuffled[conv_mask]
conv_metric = conv_metric[conv_mask]

N = X_shuffled.shape[0]

r"""
Binned stratified splitting based on numSPS and a convergence metric.

This ensures that all of the largest numSPS values are in the test set,
the calibration set has the same distribution as the test set,
the validation set extends slightly beyond the training set towards the test
set.

Furthermore, more converged (larger flow) data are more likely to be in the
test set, ensuring we demonstrate the model's extrapolation capabilities. We
follow the same pattern for this as for numSPS.

The numSPS values and their corresponding numShells values present in the data
are:
numSPS : [ 294  342  358  406  502  514  610  682  730  778  874 1238 1694]
numShells : [ 5  6  7  8  9 10 11 12 13 14 15 20 25]

The numSPS bins, convergence bins, and their dataset proportions are as follows
(all bounds left inclusive right exclusive):

    [(spslow, spshigh), (clow, chigh)] - (train, val, cal, test)
    [(0, 875), (0.1, inf)] - (0.7, 0.1, 0.1, 0.1)
    [(0, 875), (0.01, 0.1)] - (0.0, 0.33, 0.33, 0.33)
    [(0, 875), (0, 0.01)] - (0.0, 0.0, 0.5, 0.5)
    [(875, 1239), (0.01, inf)] - (0.0, 0.33, 0.33, 0.33)
    [(875, 1239), (0, 0.01)] - (0.0, 0.0, 0.5, 0.5)
    [(1239, 1695), (0, inf)] - (0.0, 0.0, 0.5, 0.5)

The corresponding numSPS to numShells mapping is:
    numSPS <= 874  -> numshells 5 to 15
    875 <= numSPS <= 1238 -> numshells 20
    1239 <= numSPS <= 1694 -> numshells 25

This ensures that:
    - The validation data has a similar distribution to the training data, but
      extends slightly beyond it to help extrapolation.
    - The calibration data is sampled from the same distribution as the test
      data, ensuring reliable uncertainty estimates.

"""

# numSPS boundaries, open on right, order matters
numSPS_bins = [0, 875, 1239, np.inf]

if MATTER_TYPE == "SNM":
    numSPS_bins = [2 * b for b in numSPS_bins]  # SNM has double the numSPS

# convergence metric boundaries, open on right, order matters
conv_bins = [np.inf, 1e-4, 1e-5, 0.0]

if MATTER_TYPE == "SNM":
    conv_bins = [b * 2 for b in conv_bins]

# dataset splits for each bin, before normalization
train_region = (12, 2, 1, 1)
val_region = (0.0, 1, 1, 1)
test_region = (0.0, 0.0, 1, 1)
regions = [train_region, val_region, test_region]

# for each region, go with the "lowest common denominator" for the split
# e.g. if a region is in the train region for one bin and val region for
# another, go with the val region split
splits = {}
for i in range(len(numSPS_bins) - 1):
    for j in range(len(conv_bins) - 1):
        bin_range = (
            tuple(sorted((numSPS_bins[i], numSPS_bins[i + 1]))),
            tuple(sorted((conv_bins[j], conv_bins[j + 1]))),
        )
        # index that dominates
        k = i if i > j else j
        splits[bin_range] = regions[k]

numSPS_index = X_labels.tolist().index("numSPS")

all_indices = np.arange(N)
bin_indices = {
    bin_range: all_indices[
        (X_shuffled[:, numSPS_index] >= bin_range[0][0])
        & (X_shuffled[:, numSPS_index] < bin_range[0][1])
        & (conv_metric >= bin_range[1][0])
        & (conv_metric < bin_range[1][1])
    ]
    for bin_range in splits.keys()
}  # indices for each bin

# ensure all indices appear exactly once
collected_indices = np.concatenate(list(bin_indices.values()))
if not np.array_equal(np.sort(collected_indices), np.arange(N)):
    if len(collected_indices) != N:
        raise ValueError("Some data points are missing in the bins.")
    else:
        raise ValueError("Some data points are duplicated in the bins.")

train_indices = []
val_indices = []
cal_indices = []
test_indices = []
bin_counts = {}

for bin_range, indices in bin_indices.items():
    n_bin = indices.shape[0]
    train_frac, val_frac, cal_frac, test_frac = splits[bin_range]
    total_frac = train_frac + val_frac + cal_frac + test_frac
    train_frac /= total_frac
    val_frac /= total_frac
    cal_frac /= total_frac
    test_frac /= total_frac

    n_train = int(n_bin * train_frac)
    n_val = int(n_bin * val_frac)
    n_cal = int(n_bin * cal_frac)
    n_test = n_bin - n_train - n_val - n_cal  # ensure all used

    bin_counts[bin_range] = {
        "n_bin": n_bin,
        "n_train": n_train,
        "n_val": n_val,
        "n_cal": n_cal,
        "n_test": n_test,
    }

    # don't need to shuffle again, already shuffled
    train_indices.extend(indices[:n_train].tolist())
    val_indices.extend(indices[n_train : n_train + n_val].tolist())
    cal_indices.extend(
        indices[n_train + n_val : n_train + n_val + n_cal].tolist()
    )
    test_indices.extend(indices[n_train + n_val + n_cal :].tolist())

print("Bin counts:")
for bin_range, counts in bin_counts.items():
    print(f"Bin {bin_range}: {counts}")

# plot the bin counts as a nxn image
bin_arrs = [
    onp.zeros((len(numSPS_bins) - 1, len(conv_bins) - 1)) for _ in range(5)
]
for i in range(len(numSPS_bins) - 1):
    for j in range(len(conv_bins) - 1):
        bin_range = (
            tuple(sorted((numSPS_bins[i], numSPS_bins[i + 1]))),
            tuple(sorted((conv_bins[j], conv_bins[j + 1]))),
        )
        if bin_range in bin_counts:
            bin_arrs[0][i, j] = bin_counts[bin_range]["n_bin"]
            bin_arrs[1][i, j] = bin_counts[bin_range]["n_train"]
            bin_arrs[2][i, j] = bin_counts[bin_range]["n_val"]
            bin_arrs[3][i, j] = bin_counts[bin_range]["n_cal"]
            bin_arrs[4][i, j] = bin_counts[bin_range]["n_test"]

fig, axes = plt.subplots(1, 5, figsize=(30, 6))
cmap = plt.get_cmap("viridis")
for i, ax in enumerate(axes):
    im = ax.imshow(
        bin_arrs[i],
        cmap=cmap,
        origin="lower",
        aspect="equal",
        interpolation="none",
    )
    # put percentages in each cell
    for j in range(len(numSPS_bins) - 1):
        for k in range(len(conv_bins) - 1):
            ax.text(
                k,
                j,
                (
                    (
                        f"{bin_arrs[i][j, k]/bin_arrs[0][j, k]*100:.1f}%"
                        if bin_arrs[0][j, k] > 0
                        else "0%"
                    )
                    if i != 0
                    else f"{bin_arrs[i][j, k]/np.sum(bin_arrs[i])*100:.1f}%"
                ),
                ha="center",
                va="center",
                color=(
                    "k" if bin_arrs[i][j, k] > np.max(bin_arrs[i]) / 2 else "w"
                ),
                fontsize=16,
            )
    ax.set_xticks(np.arange(len(conv_bins) - 1))
    ax.set_yticks(np.arange(len(numSPS_bins) - 1))
    ax.set_xticklabels(
        [
            f"[{conv_bins[j]:.1e}, {conv_bins[j+1]:.1e})"
            for j in range(len(conv_bins) - 1)
        ],
        rotation=90,
    )
    ax.set_yticklabels(
        [
            f"[{numSPS_bins[j]}, {numSPS_bins[j+1]})"
            for j in range(len(numSPS_bins) - 1)
        ]
    )
    ax.set_xlabel("Convergence Metric Bins")
    if i == 0:
        ax.set_ylabel("numSPS Bins")
    titles = [
        "Total Counts",
        "Training Set Counts",
        "Validation Set Counts",
        "Calibration Set Counts",
        "Test Set Counts",
    ]
    ax.set_title(titles[i])
    # make the colorbar the same height as the image
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.suptitle("Dataset Split Bin Counts", fontsize=24)
plt.tight_layout()
plt.show()

# similar plot where each cell is a histogram showing the proportion of the
# data in that cell belonging to each set
fig, ax = plt.subplots(
    len(numSPS_bins) - 1, len(conv_bins) - 1, figsize=(15, 15)
)
for i in range(len(numSPS_bins) - 1):
    for j in range(len(conv_bins) - 1):
        bin_range = (
            tuple(sorted((numSPS_bins[i], numSPS_bins[i + 1]))),
            tuple(sorted((conv_bins[j], conv_bins[j + 1]))),
        )
        if bin_range in bin_counts:
            counts = bin_counts[bin_range]
            total = counts["n_bin"]
            proportions = [
                counts["n_train"] / total,
                counts["n_val"] / total,
                counts["n_cal"] / total,
                counts["n_test"] / total,
            ]
            ax[i, j].bar(
                ["Train", "Val", "Cal", "Test"],
                proportions,
                color=["blue", "orange", "green", "red"],
            )
            ax[i, j].set_ylim(0, 1)
            ax[i, j].set_yticks([0.0, 0.5, 1.0])
        else:
            ax[i, j].text(
                0.5,
                0.5,
                "No Data",
                ha="center",
                va="center",
                fontsize=16,
            )
        if i == len(numSPS_bins) - 2:
            ax[i, j].set_xlabel(
                f"[{conv_bins[j]:.1e}, {conv_bins[j+1]:.1e})",
                fontsize=12,
            )
        if j == 0:
            ax[i, j].set_ylabel(
                f"[{numSPS_bins[i]}, {numSPS_bins[i+1]})",
                fontsize=12,
            )
plt.suptitle("Dataset Split Proportions by Bin", fontsize=24)
plt.tight_layout()
plt.show()

# print final dataset sizes, and percentages
n_train = len(train_indices)
n_val = len(val_indices)
n_cal = len(cal_indices)
n_test = len(test_indices)
p_train = n_train / N
p_val = n_val / N
p_cal = n_cal / N
p_test = n_test / N
print(f"Training set size: {n_train} ({p_train:.2%})")
print(f"Validation set size: {n_val} ({p_val:.2%})")
print(f"Calibration set size: {n_cal} ({p_cal:.2%})")
print(f"Test set size: {n_test} ({p_test:.2%})")


train_indices = np.array(train_indices)
val_indices = np.array(val_indices)
cal_indices = np.array(cal_indices)
test_indices = np.array(test_indices)

X_train = X_shuffled[train_indices]
Y_train = Y_shuffled[train_indices]
Y_unc_train = Y_unc_shuffled[train_indices]
X_val = X_shuffled[val_indices]
Y_val = Y_shuffled[val_indices]
Y_unc_val = Y_unc_shuffled[val_indices]
X_cal = X_shuffled[cal_indices]
Y_cal = Y_shuffled[cal_indices]
Y_unc_cal = Y_unc_shuffled[cal_indices]
X_test = X_shuffled[test_indices]
Y_test = Y_shuffled[test_indices]
Y_unc_test = Y_unc_shuffled[test_indices]

"""
save split data, first processing data as needed
the input is expected to be a dictionary of the form
X = {
    "LECs": {
        "cD": float, # only for SNM
        "cE": float, # only for SNM
        "D2": float,
        "F2": float,
        },
    "chiral_order": int,
    "rho": float,
    "numSPS": int,
    "s": float,
}
Y = array(...) containing the energy
Y_unc = array(...) containing the uncertainties, for now just |DE2+DE3|

everything will be scaled/normalized later
"""


def organize_data(X, Y, Y_unc, X_labels, Y_labels, Y_unc_labels, SNM=False):
    cD_index = X_labels.tolist().index("cD") if SNM else None
    cE_index = X_labels.tolist().index("cE") if SNM else None
    D2_index = X_labels.tolist().index("D2")
    F2_index = X_labels.tolist().index("F2")
    rho_index = X_labels.tolist().index("density")
    s_index = X_labels.tolist().index("s")
    chiral_order_index = X_labels.tolist().index("chiralOrderInt")
    numSPS_index = X_labels.tolist().index("numSPS")
    E_index = Y_labels.tolist().index("E_per_A")
    DE2DE3_index = Y_unc_labels.tolist().index("DE2_p_DE3_abs")

    X_new = {
        "LECs": {
            **(
                {
                    "cD": X[:, cD_index],
                    "cE": X[:, cE_index],
                }
                if SNM
                else {}
            ),
            "D2": X[:, D2_index],
            "F2": X[:, F2_index],
        },
        "chiral_order": X[:, chiral_order_index],
        "rho": X[:, rho_index],
        "numSPS": X[:, numSPS_index],
        "s": X[:, s_index],
    }
    Y_new = Y[:, E_index][:, np.newaxis]
    Y_unc_new = Y_unc[:, DE2DE3_index][:, np.newaxis]

    return X_new, Y_new, Y_unc_new


X_train_org, Y_train_org, Y_unc_train_org = organize_data(
    X_train, Y_train, Y_unc_train, X_labels, Y_labels, Y_unc_labels, SNM=SNM
)
X_val_org, Y_val_org, Y_unc_val_org = organize_data(
    X_val, Y_val, Y_unc_val, X_labels, Y_labels, Y_unc_labels, SNM=SNM
)
X_cal_org, Y_cal_org, Y_unc_cal_org = organize_data(
    X_cal, Y_cal, Y_unc_cal, X_labels, Y_labels, Y_unc_labels, SNM=SNM
)
X_test_org, Y_test_org, Y_unc_test_org = organize_data(
    X_test, Y_test, Y_unc_test, X_labels, Y_labels, Y_unc_labels, SNM=SNM
)

# save with filename that includes the date
date_str = datetime.datetime.now().strftime("%Y%m%d")
savefile = (
    f"./ChiralData/{MATTER_TYPE}_EMN450_SPLIT_DIVTHRESH_{DIV_THRESH}"
    f"_CONVTHRESH_{CONV_THRESH}_{date_str}.npz"
)
onp.savez(
    savefile.replace("SPLIT", "TRAIN"),
    X_train=X_train_org,
    Y_train=Y_train_org,
    Y_unc_train=Y_unc_train_org,
)
onp.savez(
    savefile.replace("SPLIT", "VAL"),
    X_val=X_val_org,
    Y_val=Y_val_org,
    Y_unc_val=Y_unc_val_org,
)
onp.savez(
    savefile.replace("SPLIT", "CAL"),
    X_cal=X_cal_org,
    Y_cal=Y_cal_org,
    Y_unc_cal=Y_unc_cal_org,
)
onp.savez(
    savefile.replace("SPLIT", "TEST"),
    X_test=X_test_org,
    Y_test=Y_test_org,
    Y_unc_test=Y_unc_test_org,
)

# plot splits by various features

fig, axes = plt.subplots(2, 3, figsize=(30, 10))

cmap = plt.get_cmap("tab10")
colors_list = [cmap(i) for i in range(4)]
lw = 3

# plot bin-normalized proportions of each set in each bin
numShells_index = X_labels.tolist().index("numShells")
numShells_all = np.unique(X[:, numShells_index]).astype(int)
bins = (
    np.arange(
        int(np.min(X[:, numShells_index])),
        int(np.max(X[:, numShells_index])) + 2,
    )
    - 0.5
)

numShells_hists = [
    onp.histogram(
        X[:, numShells_index],
        bins=bins,
        density=False,
    )[0]
    for X in [X_train, X_val, X_cal, X_test]
]
# normalize each bin to sum to 1, if the bin is non-zero
numShells_hists = onp.array(numShells_hists)
numShells_hists_sum = onp.sum(numShells_hists, axis=0)
numShells_propcurves = onp.where(
    numShells_hists_sum > 0,
    numShells_hists / numShells_hists_sum,
    0,
)
# plot as lines
for i in range(4):
    axes[0, 0].plot(
        bins[:-1] + 0.5,
        numShells_propcurves[i],
        color=colors_list[i],
        lw=lw,
    )


# plot stacked histogram of numShells in each set
axes[1, 0].hist(
    [
        X_train[:, numShells_index],
        X_val[:, numShells_index],
        X_cal[:, numShells_index],
        X_test[:, numShells_index],
    ],
    bins=bins,
    density=False,
    histtype="bar",
    stacked=True,
    color=colors_list,
)
axes[1, 0].set_xticks([i for i in numShells_all if i % 2 or i > 15])

# repeat for s
s_index = X_labels.tolist().index("s")
nbins = np.unique(X[:, s_index]).shape[0]
bins = np.linspace(
    np.min(X[:, s_index]),
    np.max(X[:, s_index]),
    nbins + 1,
)
s_hists = [
    onp.histogram(
        X[:, s_index],
        bins=bins,
        density=False,
    )[0]
    for X in [X_train, X_val, X_cal, X_test]
]
# normalize each bin to sum to 1, if the bin is non-zero
s_hists = onp.array(s_hists)
s_hists_sum = onp.sum(s_hists, axis=0)
s_propcurves = onp.where(
    s_hists_sum > 0,
    s_hists / s_hists_sum,
    0,
)
# plot as lines
for i in range(4):
    axes[0, 1].plot(
        bins[:-1],
        s_propcurves[i],
        color=colors_list[i],
        lw=lw,
    )

axes[1, 1].hist(
    [
        X_train[:, s_index],
        X_val[:, s_index],
        X_cal[:, s_index],
        X_test[:, s_index],
    ],
    bins=bins,
    density=False,
    histtype="bar",
    stacked=True,
    color=colors_list,
)

# repeat for convergence metric
nbins = 100
bins = np.logspace(
    np.log10(np.min(conv_metric)),
    np.log10(np.max(conv_metric)),
    nbins + 1,
    base=10,
)
conv_hists = [
    onp.histogram(
        cm,
        bins=bins,
        density=False,
    )[0]
    for cm in [
        conv_metric[train_indices],
        conv_metric[val_indices],
        conv_metric[cal_indices],
        conv_metric[test_indices],
    ]
]
# normalize each bin to sum to 1, if the bin is non-zero
conv_hists = onp.array(conv_hists)
conv_hists_sum = onp.sum(conv_hists, axis=0)
conv_hists_curves = onp.where(
    conv_hists_sum > 0,
    conv_hists / conv_hists_sum,
    0,
)

# plot as lines
for i in range(4):
    axes[0, 2].plot(
        bins[:-1],
        conv_hists_curves[i],
        color=colors_list[i],
        lw=lw,
    )

axes[1, 2].hist(
    [
        conv_metric[train_indices],
        conv_metric[val_indices],
        conv_metric[cal_indices],
        conv_metric[test_indices],
    ],
    bins=bins,
    density=False,
    histtype="bar",
    stacked=True,
    color=colors_list,
)
axes[0, 2].set_xscale("log")
axes[1, 2].set_xscale("log")
# manually set xlim to exclude outliers
axes[0, 2].set_xlim(1e-6, 1e2)
axes[1, 2].set_xlim(1e-6, 1e2)
axes[0, 2].set_xticks([1e-6, 1e-4, 1e-2, 1e0, 1e2])
axes[1, 2].set_xticks([1e-6, 1e-4, 1e-2, 1e0, 1e2])
# reverse x-axis for convergence metric
axes[0, 2].invert_xaxis()
axes[1, 2].invert_xaxis()

# share y for all in top row
for ax in axes[0, :]:
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([r"$0\%$", r"$25\%$", r"$50\%$", r"$75\%$", r"$100\%$"])
    # grid on y only
    ax.yaxis.grid(True, linestyle="--", which="major", color="grey", alpha=0.7)
# only have yticks on left column
for ax in axes[0, 1:]:
    # hide yticks without actually removing them, to keep the grid
    for tick in ax.yaxis.get_major_ticks():
        tick.tick1line.set_visible(False)
        tick.tick2line.set_visible(False)
        tick.label1.set_visible(False)
        tick.label2.set_visible(False)
# remove xticks for all in top row
for ax in axes[0, :]:
    ax.set_xticks([])

# remove yticks for all in bottom row
for ax in axes[1, :]:
    ax.set_yticks([])

axes[0, 0].set_ylabel("Proportions")
axes[1, 0].set_ylabel("Counts")
axes[1, 0].set_xlabel("numShells")
axes[1, 1].set_xlabel("Flow Parameter $s$")
axes[1, 2].set_xlabel(
    r"$\left|\Delta E_{2} + \Delta E_{3}\right| / \left|E\right|$"
)

# finally, a custom legend in the bottom center plot

labels = [
    f"Training (${n_train}$pnts, ${p_train:.1%}$)".replace("%", r"\%"),
    f"Validation (${n_val}$pnts, ${p_val:.1%}$)".replace("%", r"\%"),
    f"Calibration (${n_cal}$pnts, ${p_cal:.1%}$)".replace("%", r"\%"),
    f"Testing (${n_test}$pnts, ${p_test:.1%}$)".replace("%", r"\%"),
]

patches = [
    mpl.patches.Patch(color=colors_list[i], label=label)
    for i, label in enumerate(labels)
]
axes[1, 1].legend(
    handles=patches,
    loc="upper right",
    frameon=False,
    fontsize=22,
)

# make xticks and yticks longer and thicker
for ax in axes.flatten():
    ax.tick_params(
        axis="both",
        which="major",
        length=10,
        width=2,
    )

# set title
fig.suptitle(f"{MATTER_TYPE} Dataset Splits", fontsize=40, y=0.95)

# remove spacing between subplots
fig.subplots_adjust(wspace=0.00, hspace=0.00)
fig.savefig("dataset_splits_by_features.pdf", bbox_inches="tight")
# plt.show()
