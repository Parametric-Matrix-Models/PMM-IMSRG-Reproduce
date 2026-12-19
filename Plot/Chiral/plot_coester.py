import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.font_manager as font_manager
from matplotlib.patches import Ellipse
import scipy.stats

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

LIMIT = None

# empirical saturation point given by student t distribution
empirical_nu = 9
empirical_center = np.array([0.157, -15.97])
empirical_cov = np.array([[0.005, 0.017], [0.017, 0.17]]) ** 2
empirical_dist = scipy.stats.multivariate_t(
    loc=empirical_center, shape=empirical_cov, df=empirical_nu
)


def load_data(
    modelpath,
    chiral_order,
    cD_range,
    cE_range,
    D2_range,
    F2_range,
    alpha,
):
    data = np.load(
        modelpath
        + f"saturation_points_chi{chiral_order}_cD{cD_range[0]}to{cD_range[1]}_cE{cE_range[0]}to{cE_range[1]}_D2{D2_range[0]}to{D2_range[1]}_F2{F2_range[0]}to{F2_range[1]}_alpha{alpha:.4f}.npz"
    )

    rho_sat = data["rho_sat"]
    E_sat = data["E_sat"]
    d_rho_sats = data["d_rho_sats"]
    dE_sats = data["dE_sats"]

    cD = data["cD"]
    cE = data["cE"]
    D2 = data["D2"]
    F2 = data["F2"]

    return rho_sat, E_sat, d_rho_sats, dE_sats, cD, cE, D2, F2


def plot_saturation_points(
    ax,
    rho_sat,
    E_sat,
    d_rho_sats,
    dE_sats,
    cD,
    cE,
    D2,
    F2,
    color_anchors,
    include_LECs,
    texttop,
    textbottom,
    alpha=0.5,
    left_ax=True,
):

    if LIMIT is not None and len(rho_sat) > LIMIT:
        rho_sat = rho_sat[:LIMIT]
        E_sat = E_sat[:LIMIT]
        d_rho_sats = d_rho_sats[:LIMIT]
        dE_sats = dE_sats[:LIMIT]
        cD = cD[:LIMIT]
        cE = cE[:LIMIT]
        D2 = D2[:LIMIT]
        F2 = F2[:LIMIT]

    neutral_color = np.array([0.5, 0.5, 0.5])

    # normalize cD, cE, D2, F2 to [-1, 1] for color mapping
    LECs = np.array([cD, cE, D2, F2])  # [4, N]
    scale = 5.0  # np.max(np.abs(LECs), axis=1)
    # LECs_normalized = np.where(
    #    scale[:, None] < 1e-8,
    #    0.0,
    #    LECs / scale[:, None],
    # )
    LECs_normalized = LECs / scale
    LECs = LECs_normalized / len(
        include_LECs
    )  # [4, N], divide by number of LECs to avoid oversaturation

    color_anchors_delta = {
        key: np.array(value) - neutral_color
        for key, value in color_anchors.items()
    }

    # color_anchors is a dictionary of {LEC_name: [3/4]} of the 4 LECs and
    # their corresponding RGB or RGBA values
    color_anchors_delta_arr = np.array(
        [anchor for anchor in color_anchors_delta.values()]
    )  # [N, 3/4]
    colors = LECs.T @ color_anchors_delta_arr + neutral_color[None, :]
    # clip colors just in case
    colors = np.clip(colors, 0, 1)

    ax.plot(
        empirical_center[0],
        empirical_center[1],
        color="k",
        marker="*",
        markersize=10,
        zorder=1,
    )
    # plot contours for 68.27% and 95.45% confidence intervals of the empirical
    # distribution
    ngrid = 100
    ns = np.linspace(0.14, 0.18, ngrid)
    Es = np.linspace(-17, -15, ngrid)
    NS, ES = np.meshgrid(ns, Es)
    pos = np.stack([NS, ES], axis=-1)  # [ngrid, ngrid, 2]
    logZ = empirical_dist.logpdf(pos)

    # find the logpdf values corresponding to the 68.27% and 95.45% confidence intervals
    # via scaled chi2
    q1 = scipy.stats.chi2.ppf(0.682689492137, df=2)
    q2 = scipy.stats.chi2.ppf(0.954499736104, df=2)
    # mahalanobis2 scaled
    mah2_1 = (empirical_nu * q1) / (empirical_nu - 2)
    mah2_2 = (empirical_nu * q2) / (empirical_nu - 2)
    # eval logpdf at center + [sqrt(mahalanobis2 * cov[0,0]), 0]
    x1 = empirical_center + np.array(
        [np.sqrt(mah2_1 * empirical_cov[0, 0]), 0]
    )
    x2 = empirical_center + np.array(
        [np.sqrt(mah2_2 * empirical_cov[0, 0]), 0]
    )
    l1 = empirical_dist.logpdf(x1)
    l2 = empirical_dist.logpdf(x2)

    ax.contour(
        NS,
        ES,
        logZ,
        levels=np.sort([l1, l2]),
        colors=["k", "k"],
        alpha=1,
        zorder=0,
    )

    # only way to color each point differently is to loop over them
    for i in range(len(rho_sat)):
        ax.errorbar(
            rho_sat[i],
            E_sat[i],
            xerr=d_rho_sats[i, 0],
            yerr=dE_sats[i, 0],
            fmt="none",
            ecolor=colors[i],
            alpha=alpha,
        )
    # text in the top left
    ax.text(
        0.05,
        0.95,
        texttop,
        transform=ax.transAxes,
        fontsize=32,
        verticalalignment="top",
    )
    # text in the bottom left corner
    ax.text(
        0.05,
        0.05,
        textbottom,
        transform=ax.transAxes,
        fontsize=24,
        verticalalignment="bottom",
    )

    # in the top right, put colorbars for cD, cE, D2, F2 which go from left to
    # right from [0, 0, 0, alpha] to [color_anchors[i], alpha]
    height = 0.075
    width = 0.35
    vpad = 0.025
    hpad = 0.025
    nlecs = len(include_LECs)
    cbars = []
    for Li, L in enumerate(include_LECs):
        c = color_anchors_delta[L]
        cbar_ax = ax.inset_axes(
            [1 - width - hpad, 1 - vpad - (Li + 1) * height, width, height]
        )
        cbars.append(cbar_ax)
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            f"{L}_cmap",
            [
                (*(neutral_color - c).tolist(), alpha),
                (*color_anchors[L], alpha),
            ],
            N=256,
        )
        norm = mpl.colors.Normalize(vmin=0, vmax=1)
        cb1 = mpl.colorbar.ColorbarBase(
            cbar_ax, cmap=cmap, norm=norm, orientation="horizontal"
        )
        # remove ticks
        cb1.set_ticks([])
        # label on left
        cbar_ax.text(
            -0.05,
            0.5,
            L,
            transform=cbar_ax.transAxes,
            verticalalignment="center",
            horizontalalignment="right",
            fontsize=22,
        )
        for spine in cbar_ax.spines.values():
            spine.set_linewidth(2)

    cbars[~0].set_xticks([0, 0.5, 1.0])
    cbars[~0].set_xticklabels([r"$-5$", r"$0$", r"$5$"], fontsize=22)
    cbars[~0].tick_params(axis="x", which="major", length=10, width=2)

    ax.set_ylim(-20, -5)
    if left_ax:
        ax.set_xlim(0.12, 0.22)
        ax.set_xticks(np.arange(0.12, 0.21, 0.02), minor=False)
        ax.set_xticks(np.arange(0.13, 0.23, 0.02), minor=True)
        ax.set_ylabel(r"$E_{\mathrm{sat}}~[\mathrm{MeV}]$", labelpad=-50)
        ax.set_yticks(np.arange(-20, -4, 2.5))
        ax.set_yticklabels(
            [r"$-20$", r"$-17.5$", r"", r"", r"", r"$-7.5$", r"$-5$"]
        )
    else:
        ax.set_xlim(0.11, 0.21)
        ax.set_xticks(np.arange(0.12, 0.21, 0.02), minor=False)
        ax.set_xticks(np.arange(0.13, 0.22, 0.02), minor=True)
        ax.set_yticks([])
    ax.set_xlabel(r"$n_{\mathrm{sat}}~[\mathrm{fm}^{-3}]$")

    # make ticks larger (length 10 and width 2)
    ax.tick_params(axis="both", which="major", length=10, width=2)
    ax.tick_params(axis="x", which="minor", length=5, width=2)
    # make frame thicker (width 2)
    for spine in ax.spines.values():
        spine.set_linewidth(2)


if __name__ == "__main__":
    modelpath = "../../Models/Chiral/ModelFiles/"
    chiral_order = 3
    cD_range = (-5.0, 5.0)
    cE_range = (-5.0, 5.0)
    D2_range = (-0.0, 0.0)
    F2_range = (-5.0, 5.0)
    alpha = 1 - 0.682689492137

    #rho_sat, E_sat, d_rho_sats, dE_sats, cD, cE, D2, F2 = load_data(
    #    modelpath, chiral_order, cD_range, cE_range, D2_range, F2_range, alpha
    #)

    # remove space between subplots
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6),
        sharex=False,
        sharey=False,
        gridspec_kw={"wspace": 0.00},
    )
    ax1, ax2 = axes

    color_anchors = {
        "$c_D$": [1.0, 0.0, 0.0],
        "$c_E$": [0.0, 0.0, 1.0],
        "$D_2$": [0.0, 0.0, 0.0],  # unused
        "$F_2$": [0.0, 0.0, 0.0],  # unused
    }
    rho_sat, E_sat, d_rho_sats, dE_sats, cD, cE, D2, F2 = load_data(
        modelpath,
        chiral_order,
        cD_range,
        cE_range,
        (-0.0, 0.0),
        (-0.0, 0.0),
        alpha,
    )
    text1 = r""
    plot_saturation_points(
        ax1,
        rho_sat,
        E_sat,
        d_rho_sats,
        dE_sats,
        cD,
        cE,
        D2,
        F2,
        color_anchors,
        ["$c_D$", "$c_E$"],
        text1,
        "",
        left_ax=True,
    )

    rho_sat, E_sat, d_rho_sats, dE_sats, cD, cE, D2, F2 = load_data(
        modelpath,
        chiral_order,
        cD_range,
        cE_range,
        (-0.0, 0.0),
        F2_range,
        alpha,
    )
    color_anchors = {
        "$c_D$": [1.0, 0.0, 0.0],
        "$c_E$": [0.0, 0.0, 1.0],
        "$D_2$": [0.0, 0.0, 0.0],  # unused
        "$F_2$": [0.0, 1.0, 0.0],
    }
    text1 = r""
    plot_saturation_points(
        ax2,
        rho_sat,
        E_sat,
        d_rho_sats,
        dE_sats,
        cD,
        cE,
        D2,
        F2,
        color_anchors,
        ["$c_D$", "$c_E$", "$F_2$"],
        text1,
        "",
        left_ax=False,
    )

    # label each panel in the bottom left with "(a)" and "(b)"
    ax1.text(
        0.05,
        0.05,
        "(a)",
        transform=ax1.transAxes,
        fontsize=30,
        verticalalignment="bottom",
    )
    ax2.text(
        0.05,
        0.05,
        "(b)",
        transform=ax2.transAxes,
        fontsize=30,
        verticalalignment="bottom",
    )

    fig.tight_layout()
    fig.savefig("coester_plot.pdf", dpi=300)
