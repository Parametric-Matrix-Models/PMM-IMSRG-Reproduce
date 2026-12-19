import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager
from labellines import labelLines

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

modelpath = "./ModelFiles/"


def coverage(y_true, y_lows, y_highs):
    return np.mean((y_true >= y_lows) & (y_true <= y_highs), axis=-1)


data = np.load(modelpath + "calibrated_predictions.npz", allow_pickle=True)
alpha = data["alpha"]
X_train = data["X_train"].item()
Y_train = data["Y_train"]
Y_pred_train = data["Y_pred_train"]
Y_lows_train = data["Y_lows_train"]
Y_highs_train = data["Y_highs_train"]
Y_low_68_train = data["Y_low_68_train"]
Y_high_68_train = data["Y_high_68_train"]
Y_low_95_train = data["Y_low_95_train"]
Y_high_95_train = data["Y_high_95_train"]
Y_low_99_train = data["Y_low_99_train"]
Y_high_99_train = data["Y_high_99_train"]
X_val = data["X_val"].item()
Y_val = data["Y_val"]
Y_pred_val = data["Y_pred_val"]
Y_lows_val = data["Y_lows_val"]
Y_highs_val = data["Y_highs_val"]
Y_low_68_val = data["Y_low_68_val"]
Y_high_68_val = data["Y_high_68_val"]
Y_low_95_val = data["Y_low_95_val"]
Y_high_95_val = data["Y_high_95_val"]
Y_low_99_val = data["Y_low_99_val"]
Y_high_99_val = data["Y_high_99_val"]
X_cal = data["X_cal"].item()
Y_cal = data["Y_cal"]
Y_pred_cal = data["Y_pred_cal"]
Y_lows_cal = data["Y_lows_cal"]
Y_highs_cal = data["Y_highs_cal"]
Y_low_68_cal = data["Y_low_68_cal"]
Y_high_68_cal = data["Y_high_68_cal"]
Y_low_95_cal = data["Y_low_95_cal"]
Y_high_95_cal = data["Y_high_95_cal"]
Y_low_99_cal = data["Y_low_99_cal"]
Y_high_99_cal = data["Y_high_99_cal"]
X_test = data["X_test"].item()
Y_test = data["Y_test"]
Y_pred_test = data["Y_pred_test"]
Y_lows_test = data["Y_lows_test"]
Y_highs_test = data["Y_highs_test"]
Y_low_68_test = data["Y_low_68_test"]
Y_high_68_test = data["Y_high_68_test"]
Y_low_95_test = data["Y_low_95_test"]
Y_high_95_test = data["Y_high_95_test"]
Y_low_99_test = data["Y_low_99_test"]
Y_high_99_test = data["Y_high_99_test"]

alpha_68 = alpha[~2]
alpha_95 = alpha[~1]
alpha_99 = alpha[~0]
alpha = alpha[:~2]
significance = 1 - alpha

train_coverage = coverage(
    Y_train[:, 0], Y_lows_train[:, :, 0], Y_highs_train[:, :, 0]
)
val_coverage = coverage(Y_val[:, 0], Y_lows_val[:, :, 0], Y_highs_val[:, :, 0])
cal_coverage = coverage(Y_cal[:, 0], Y_lows_cal[:, :, 0], Y_highs_cal[:, :, 0])
test_coverage = coverage(
    Y_test[:, 0], Y_lows_test[:, :, 0], Y_highs_test[:, :, 0]
)

train_coverage_68 = coverage(
    Y_train[:, 0], Y_low_68_train[:, 0], Y_high_68_train[:, 0]
)
val_coverage_68 = coverage(
    Y_val[:, 0], Y_low_68_val[:, 0], Y_high_68_val[:, 0]
)
cal_coverage_68 = coverage(
    Y_cal[:, 0], Y_low_68_cal[:, 0], Y_high_68_cal[:, 0]
)
test_coverage_68 = coverage(
    Y_test[:, 0], Y_low_68_test[:, 0], Y_high_68_test[:, 0]
)

# compute maximum positive and negative deviations between true and requested
# coverage for each dataset
min_sig = 0.1
mask = significance >= min_sig

train_deviation_pos = np.max(train_coverage[mask] - significance[mask])
train_deviation_neg = np.min(train_coverage[mask] - significance[mask])
val_deviation_pos = np.max(val_coverage[mask] - significance[mask])
val_deviation_neg = np.min(val_coverage[mask] - significance[mask])
cal_deviation_pos = np.max(cal_coverage[mask] - significance[mask])
cal_deviation_neg = np.min(cal_coverage[mask] - significance[mask])
test_deviation_pos = np.max(test_coverage[mask] - significance[mask])
test_deviation_neg = np.min(test_coverage[mask] - significance[mask])

print(f"For significance levels >= {min_sig:.2f}:")
print(
    f"Train coverage deviation: +{train_deviation_pos:.4f},"
    f" {train_deviation_neg:.4f}"
)
print(
    f"Val. coverage deviation: +{val_deviation_pos:.4f},"
    f" {val_deviation_neg:.4f}"
)
print(
    f"Cal. coverage deviation: +{cal_deviation_pos:.4f},"
    f" {cal_deviation_neg:.4f}"
)
print(
    f"Test coverage deviation: +{test_deviation_pos:.4f},"
    f" {test_deviation_neg:.4f}"
)

fig, ax = plt.subplots(figsize=(8, 6))

lw = 4
opacity = 0.7

ax.plot(
    significance,
    significance,
    label="",
    linestyle=":",
    color="k",
    lw=lw / 2,
    zorder=10,
    alpha=1,
)
ax.plot(
    significance,
    train_coverage,
    label="Train",
    lw=lw,
    color="C0",
    alpha=opacity,
)
ax.plot(
    significance,
    val_coverage,
    label="Val.",
    lw=lw,
    color="C1",
    alpha=opacity,
)
ax.plot(
    significance,
    cal_coverage,
    label="Cal.",
    lw=lw,
    color="C2",
    alpha=opacity,
)
ax.plot(
    significance,
    test_coverage,
    label="Test",
    lw=lw,
    color="C3",
    alpha=opacity,
)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_xlabel("Requested Coverage", fontsize=28)
ax.set_ylabel("Empirical Coverage", fontsize=28)
# replace with percents
ticks = np.linspace(0, 1, 6)
ax.set_xticks(ticks)
ax.set_xticklabels([f"{int(t*100)}%" for t in ticks], fontsize=24)
ax.set_yticks(ticks)
ax.set_yticklabels([f"{int(t*100)}%" for t in ticks], fontsize=24)
ax.legend(loc="center left", fontsize=20, frameon=False)

# make spines thicker
ax.tick_params(width=2, length=10)
for spine in ax.spines.values():
    spine.set_linewidth(2)

l_lw = 3
l_opacity = 0.5

# horizontal stubs from 0 to 0.5 at the actual coverages for 68.26894921
tr68 = ax.axhline(
    y=train_coverage_68,
    xmin=0,
    xmax=1 - alpha_68,
    color="C0",
    linestyle="-",
    lw=l_lw,
    alpha=l_opacity,
    label=f"${100*train_coverage_68:.2f}\\%$",
)
vl68 = ax.axhline(
    y=val_coverage_68,
    xmin=0,
    xmax=1 - alpha_68,
    color="C1",
    linestyle="-",
    lw=l_lw,
    alpha=l_opacity,
    label=f"${100*val_coverage_68:.2f}\\%$",
)
cl68 = ax.axhline(
    y=cal_coverage_68,
    xmin=0,
    xmax=1 - alpha_68,
    color="C2",
    linestyle="-",
    lw=l_lw,
    alpha=l_opacity,
    label=f"${100*cal_coverage_68:.2f}\\%$",
)
te68 = ax.axhline(
    y=test_coverage_68,
    xmin=0,
    xmax=1 - alpha_68,
    color="C3",
    linestyle="-",
    lw=l_lw,
    alpha=l_opacity,
    label=f"${100*test_coverage_68:.2f}\\%$",
)

labelminmax = [0.1, 0.55]

labelLines(
    [tr68, vl68, cl68, te68],
    align=False,
    xvals=np.linspace(labelminmax[0], labelminmax[1], 4),
    fontsize=20,
    zorder=11,
    outline_width=4,
)

# text above line labels "Coverage at 1\sigma"
ax.text(
    (labelminmax[0] + labelminmax[1]) / 2,
    (1 - alpha_68) + 0.125,
    "Empirical Coverage at \n" r"Requested $68.27\%$ Level",
    fontsize=22,
    ha="center",
    va="bottom",
    zorder=11,
)

# add inset from 60% to 75% significance, inset in bottom right corner
insetlimits = [0.6, 0.75]
bottompad = 0.075
rightpad = 0.01
width = 0.45
height = 0.40
inset_ax = ax.inset_axes([1 - rightpad - width, bottompad, width, height])
inset_ax.plot(
    significance,
    significance,
    label="",
    linestyle=":",
    color="k",
    lw=lw / 2,
    zorder=10,
    alpha=1,
)
inset_ax.plot(
    significance,
    train_coverage,
    label="Train",
    lw=lw,
    color="C0",
    alpha=opacity,
)
inset_ax.plot(
    significance,
    val_coverage,
    label="Val.",
    lw=lw,
    color="C1",
    alpha=opacity,
)
inset_ax.plot(
    significance,
    cal_coverage,
    label="Cal.",
    lw=lw,
    color="C2",
    alpha=opacity,
)
inset_ax.plot(
    significance,
    test_coverage,
    label="Test",
    lw=lw,
    color="C3",
    alpha=opacity,
)
inset_ax.set_xlim(insetlimits)
inset_ax.set_ylim(insetlimits)
inset_ax.tick_params(width=2, length=10)
for spine in inset_ax.spines.values():
    spine.set_linewidth(2)

inset_ax.set_xticks([0.6, 0.675, 0.75])
inset_ax.set_xticklabels(
    [r"$~60\%$", r"", r"$75\%$"],
    fontsize=18,
)
inset_ax.set_yticks([0.6, 0.675, 0.75])
inset_ax.set_yticklabels(
    [r"$~60\%$", r"", r"$75\%~$"],
    fontsize=18,
    rotation=90,
)
# set the alignment of the ticklabels to right/left top/bottom for the limits
# to push them inside
inset_ax.get_xticklabels()[0].set_horizontalalignment("left")
inset_ax.get_xticklabels()[-1].set_horizontalalignment("right")
inset_ax.get_yticklabels()[0].set_verticalalignment("bottom")
inset_ax.get_yticklabels()[-1].set_verticalalignment("top")
# set padding
inset_ax.tick_params(axis="x", pad=-5)
inset_ax.tick_params(axis="y", pad=-7.5)

# indicate inset area on main plot with a rectangle
ax.indicate_inset_zoom(inset_ax, edgecolor="k", lw=1, alpha=0.5, zorder=-1)

# add v/h line at 68.27% significance level
inset_ax.axvline(
    x=1 - alpha_68,
    color="k",
    linestyle="-",
    lw=lw / 2,
    zorder=-1,
    alpha=0.5,
)
inset_ax.axhline(
    y=1 - alpha_68,
    color="k",
    linestyle="-",
    lw=lw / 2,
    zorder=-1,
    alpha=0.5,
)


fig.savefig("model_coverage.pdf", bbox_inches="tight")

# ==== #

# predicted vs true values for N2 and N3LO, with 95% CI
lw = 2

# no space between subplots
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)

n2_mask = X_test["chiral_order"][:, 0] == 2
n3_mask = X_test["chiral_order"][:, 0] == 3

lettering = ["(a)", "(b)"]

for i, (mask, order) in enumerate(
    zip([n2_mask, n3_mask], [r"N$^2$LO", r"N$^3$LO"])
):
    ax = axes[i]
    ax.errorbar(
        Y_test[mask, 0],
        Y_pred_test[mask, 0],
        yerr=[
            Y_pred_test[mask, 0] - Y_low_95_test[mask, 0],
            Y_high_95_test[mask, 0] - Y_pred_test[mask, 0],
        ],
        marker="",
        ls="",
        color=f"C{i}",
        alpha=0.7,
        lw=lw,
    )
    # text in bottom of subplot with order
    ax.text(
        0.5,
        0.05,
        order,
        transform=ax.transAxes,
        fontsize=32,
        color="k",
        va="bottom",
        ha="center",
        # rotation=45,
    )
    # letter in bottom right corner of subplot
    ax.text(
        0.95,
        0.05,
        lettering[i],
        transform=ax.transAxes,
        fontsize=32,
        color="k",
        va="bottom",
        ha="right",
    )
    # find midpoint of the PNM and SNM ranges in the test set
    pnm_mask = X_test["proton_frac"][:, 0] == 0.0
    snm_mask = X_test["proton_frac"][:, 0] == 0.5

    full_pnm_mask = mask & pnm_mask
    full_snm_mask = mask & snm_mask

    E_pnm_min = np.min(Y_test[full_pnm_mask, 0])
    E_pnm_max = np.max(Y_test[full_pnm_mask, 0])
    E_snm_min = np.min(Y_test[full_snm_mask, 0])
    E_snm_max = np.max(Y_test[full_snm_mask, 0])

    E_pnm_mid = (E_pnm_min + E_pnm_max) / 2
    E_snm_mid = (E_snm_min + E_snm_max) / 2

    # text below the data at the midpoint to label PNM/SNM
    ax.text(
        E_pnm_mid,
        E_pnm_mid,
        "PNM",
        fontsize=24,
        ha="center",
        va="top",
        color="k",
        rotation=45,
    )
    ax.text(
        E_snm_mid,
        E_snm_mid,
        "SNM",
        fontsize=24,
        ha="center",
        va="top",
        color="k",
        rotation=45,
    )


# get limits for x and y axes, make them the same between the two subplots, and
# symmetric - then add 45 degree line
x_min = min(axes[0].get_xlim()[0], axes[1].get_xlim()[0])
x_max = max(axes[0].get_xlim()[1], axes[1].get_xlim()[1])
y_min = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
y_max = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
minmin = min(x_min, y_min)
maxmax = max(x_max, y_max)
for ax in axes:
    ax.set_xlim(minmin, maxmax)
    ax.set_ylim(minmin, maxmax)
    ax.plot(
        [minmin, maxmax],
        [minmin, maxmax],
        color="k",
        linestyle="-",
        lw=2,
        zorder=0,
    )
    ax.tick_params(width=2, length=10)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
    # aspect equal
    ax.set_aspect("equal", adjustable="box")
    ax.set_yticks([-50, -25, 0, 25, 50])
    ax.set_xticks([-50, -25, 0, 25, 50])
    ax.set_xticklabels([r"$-50$", r"$-25$", "", r"$25$", r"$50$"], fontsize=24)
    ax.set_yticklabels([r"$-50$", r"$-25$", "", r"$25$", r"$50$"], fontsize=24)
    ax.set_xlabel(r"$E^{\mathrm{IMSRG}}_0$", fontsize=28, labelpad=-15)
axes[0].set_ylabel(r"$E^{\mathrm{PMM}}_0$", fontsize=28, labelpad=-40)

# now add inset to top left corner of each subplot zoomed in around the
# saturation point (-15.97, -15.97) with limits of +/- 5 MeV

leftpad = 0.01
toppad = 0.01
width = 0.425

for i, ax in enumerate(axes):
    inset_ax = ax.inset_axes([leftpad, 1 - toppad - width, width, width])
    inset_ax.errorbar(
        Y_test[mask, 0],
        Y_pred_test[mask, 0],
        yerr=[
            Y_pred_test[mask, 0] - Y_low_95_test[mask, 0],
            Y_high_95_test[mask, 0] - Y_pred_test[mask, 0],
        ],
        marker="",
        ls="",
        color=f"C{i}",
        alpha=0.7,
        lw=lw,
    )
    inset_ax.set_xlim(-20, -10)
    inset_ax.set_ylim(-20, -10)
    inset_ax.plot(
        [-20, -10],
        [-20, -10],
        color="k",
        linestyle="-",
        lw=2,
        zorder=0,
    )
    inset_ax.tick_params(width=2, length=10)
    for spine in inset_ax.spines.values():
        spine.set_linewidth(2)
    inset_ax.set_aspect("equal", adjustable="box")
    inset_ax.set_xticks([-20, -15, -10])
    inset_ax.set_yticks([-20, -15, -10])
    inset_ax.set_xticklabels([r"$-20$", r"", r"$-10~$"], fontsize=18)
    inset_ax.set_yticklabels([r"$-20$", r"", r"$-10$"], fontsize=18)
    inset_ax.tick_params(axis="x", pad=-7.5)
    inset_ax.tick_params(axis="y", pad=-7.5)
    # set the alignment of the ticklabels to right/left top/bottom for the
    # limits to push them inside
    inset_ax.get_xticklabels()[0].set_horizontalalignment("left")
    inset_ax.get_xticklabels()[-1].set_horizontalalignment("right")

    # move inset y ticks to right side
    inset_ax.yaxis.tick_right()
    inset_ax.get_yticklabels()[0].set_verticalalignment("bottom")
    inset_ax.get_yticklabels()[-1].set_verticalalignment("top")

    # rotate ticklabels by 45 degrees
    # for tick in inset_ax.get_xticklabels() + inset_ax.get_yticklabels():
    # tick.set_rotation(45)

    # indicate inset area on main plot with a rectangle
    # connect the top corners of the indicator with the bottom corners of the
    # inset with lines
    _, lines = ax.indicate_inset_zoom(
        inset_ax, edgecolor="k", lw=1, alpha=0.5, zorder=-1
    )
    lines[0].set_visible(True)
    lines[1].set_visible(False)


fig.subplots_adjust(wspace=-0.015)

fig.savefig("predicted_vs_true.pdf", bbox_inches="tight")
