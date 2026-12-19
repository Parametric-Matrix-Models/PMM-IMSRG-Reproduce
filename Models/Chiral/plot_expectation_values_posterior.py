import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.offsetbox import HPacker, VPacker, TextArea

mpl.rcParams["font.family"] = "serif"
cmfont = font_manager.FontProperties(
    fname=mpl.get_data_path() + "/fonts/ttf/cmr10.ttf"
)
mpl.rcParams["font.serif"] = cmfont.get_name()
mpl.rcParams["mathtext.fontset"] = "cm"
mpl.rcParams["axes.unicode_minus"] = False

plt.rcParams["axes.labelsize"] = 28
plt.rcParams["xtick.labelsize"] = 28
plt.rcParams["ytick.labelsize"] = 24
# set tick width to 2 and length to 10
plt.rcParams["xtick.major.width"] = 2
plt.rcParams["ytick.major.width"] = 2
plt.rcParams["xtick.major.size"] = 10
plt.rcParams["ytick.major.size"] = 10
# set frame width to 2
plt.rcParams["axes.linewidth"] = 2


# rhos = [0.165, 0.24]
rhos = [0.08, 0.169, 0.24]
N2LO_rhos = {}
N3LO_rhos = {}
for rho in rhos:
    data = np.load(
        f"./ModelFiles/expectation_values_n_{rho:.3f}_posterior.npz"
    )
    N2LO_rhos[rho] = data["N2LO"]
    N3LO_rhos[rho] = data["N3LO"]

# plot the expectation values at N2 and N3 LO vs the labels ["cD", "cE", "F2"]
LEC_labels = ["const.", "$c_D$", "$c_E$", "$D_2$", "$F_2$"]
ignore_idxs = [3]

# NxLOexp is [nsamples, 5]
# take the median, 68% CI and 95% CI for each exp term
N2LO_exp_med = {}
N3LO_exp_med = {}
N2LO_exp_err_low = {}
N2LO_exp_err_high = {}
N3LO_exp_err_low = {}
N3LO_exp_err_high = {}

cis = np.array([0.68, 0.95])

for rho in rhos:
    N2LO_exp = N2LO_rhos[rho]
    N3LO_exp = N3LO_rhos[rho]
    N2LO_exp_med_ = np.median(N2LO_exp, axis=0)
    N3LO_exp_med_ = np.median(N3LO_exp, axis=0)

    N2LO_exp_low = np.quantile(N2LO_exp, 0.5 - cis / 2, axis=0)
    N2LO_exp_high = np.quantile(N2LO_exp, 0.5 + cis / 2, axis=0)
    N3LO_exp_low = np.quantile(N3LO_exp, 0.5 - cis / 2, axis=0)
    N3LO_exp_high = np.quantile(N3LO_exp, 0.5 + cis / 2, axis=0)

    N2LO_exp_err_low_ = N2LO_exp_med_ - N2LO_exp_low
    N2LO_exp_err_high_ = N2LO_exp_high - N2LO_exp_med_
    N3LO_exp_err_low_ = N3LO_exp_med_ - N3LO_exp_low
    N3LO_exp_err_high_ = N3LO_exp_high - N3LO_exp_med_

    N2LO_exp_med[rho] = N2LO_exp_med_
    N3LO_exp_med[rho] = N3LO_exp_med_
    N2LO_exp_err_low[rho] = N2LO_exp_err_low_
    N2LO_exp_err_high[rho] = N2LO_exp_err_high_
    N3LO_exp_err_low[rho] = N3LO_exp_err_low_
    N3LO_exp_err_high[rho] = N3LO_exp_err_high_

x = np.arange(
    len(LEC_labels) - len(ignore_idxs)
)  # x values for the labels, ignoring the ignored indices
colors = ["C0", "C1", "C2"]  # colors for different rho
markers = ["o", "s", "d"]  # markers for different rho
lw = 0
ms = 5
ls = ["-", "--", ":"]  # ls for different rho
capsize = [10, 5]  # capsize for different ci
capthick = [2, 1.5]  # capthick for different ci
elinewidth = [2, 1.5]  # elinewidth for different ci


fig, axes = plt.subplots(
    2, 1, figsize=(6, 6)
)  # subplots for different chiral order

print(N2LO_exp_med)
print(N2LO_exp_err_low)
print(N2LO_exp_err_high)
print(N3LO_exp_med)
print(N3LO_exp_err_low)
print(N3LO_exp_err_high)

idxs = np.array(
    [i for i in range(len(LEC_labels)) if i not in ignore_idxs], dtype=int
)

rho_offsets = [-0.2, 0.0, 0.2]  # offsets for different rho to avoid overlap

for i, rho in enumerate(rhos):
    for j, ci in enumerate(cis):
        # plot with potentially asymmetric error bars
        axes[0].errorbar(
            x + rho_offsets[i],
            N2LO_exp_med[rho][idxs],
            yerr=[
                N2LO_exp_err_low[rho][j][idxs],
                N2LO_exp_err_high[rho][j][idxs],
            ],
            ls=ls[j] if j == 0 else "",
            marker=markers[i] if j == 0 else "",
            label=f"${rho:.3f}$ fm$^{{-3}}$" if j == 0 else "",
            lw=lw if j == 0 else 0,
            ms=ms if j == 0 else 0,
            capsize=capsize[j],
            color=colors[i],
            elinewidth=elinewidth[j],
            capthick=capthick[j],
            zorder=-10 * i - j,
        )
        axes[1].errorbar(
            x + rho_offsets[i],
            N3LO_exp_med[rho][idxs],
            yerr=[
                N3LO_exp_err_low[rho][j][idxs],
                N3LO_exp_err_high[rho][j][idxs],
            ],
            ls=ls[j] if j == 0 else "",
            marker=markers[i] if j == 0 else "",
            label=f"${rho:.3f}$ fm$^{{-3}}$" if j == 0 else "",
            lw=lw if j == 0 else 0,
            ms=ms if j == 0 else 0,
            capsize=capsize[j],
            color=colors[i],
            elinewidth=elinewidth[j],
            capthick=capthick[j],
            zorder=-10 * i - j,
        )


# ax.plot(x, N2LO_exp.T, marker="o", label="N$^2$LO", lw=4, ms=10)
# ax.plot(x, N3LO_exp.T, marker="^", label="N$^3$LO", lw=4, ms=10)

# text for chiral order in top left
axes[0].text(
    0.02,
    0.95,
    "N$^2$LO",
    transform=axes[0].transAxes,
    fontsize=26,
    verticalalignment="top",
    horizontalalignment="left",
)
axes[1].text(
    0.02,
    0.95,
    "N$^3$LO",
    transform=axes[1].transAxes,
    fontsize=26,
    verticalalignment="top",
    horizontalalignment="left",
)

for ax in axes:
    ax.set_xticks(x)
    ax.set_ylabel(r"$\left\langle c_i V_i \right\rangle$ [MeV]")
    # hline at 0
    ax.axhline(0, color="black", lw=2, ls="--", zorder=-100)

    # vertical lines at each x tick
    for tick in x:
        ax.axvline(tick, color="grey", alpha=0.35, lw=2, ls="-", zorder=-200)

axes[1].set_xticklabels([LEC_labels[i] for i in idxs])

# legend title vertical on the left
leg = axes[1].legend(
    fontsize=18,
    loc="lower right",
    fancybox=False,
    handletextpad=0.5,
    handlelength=1,
    edgecolor="k",
    framealpha=1.0,
    ncol=1,
    title="Density",
    title_fontsize=18,
    borderpad=0.2,
    borderaxespad=0.1,
)

leg.get_title().set_rotation(90)
box = leg._legend_box
new_box = HPacker(
    align="center", pad=box.pad, sep=box.sep, children=box.get_children()
)
leg._legend_box._children = [new_box]

# (a) and (b) in the top right and bottom right
axes[0].text(
    0.98,
    0.95,
    "(a)",
    transform=axes[0].transAxes,
    fontsize=26,
    verticalalignment="top",
    horizontalalignment="right",
)
axes[1].text(
    0.98,
    0.95,
    "(b)",
    transform=axes[1].transAxes,
    fontsize=26,
    verticalalignment="top",
    horizontalalignment="right",
)

axes[0].set_ylim(-15, 15)
axes[1].set_ylim(-30, 30)

plt.tight_layout()
fig.subplots_adjust(hspace=0.0)
fig.savefig("expectation_values.pdf", bbox_inches="tight", dpi=300)
