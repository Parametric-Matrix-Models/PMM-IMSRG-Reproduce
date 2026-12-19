import numpy as np
import corner
from scipy.stats import multivariate_t, norm
import matplotlib.pyplot as plt


def plot_corner(
    samples,
    labels,
    truth_dist=None,
    truth_point=None,
    prior_samples=None,
    title=None,
    sig_figs=2,
    save_path=None,
    dpi=300,
    ranges=None,
    bins=30,
    ticks=None,
    ticklabels=None,
    labelsize=24,
    ticksize=22,
    titlesize=24,
    labelpad=0,
    fileext="",
    lecs=None,
    lec_ranges=None,
):
    import matplotlib as mpl
    import corner
    from matplotlib.ticker import AutoMinorLocator

    mpl.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            # "font.size": 16,
            # "axes.labelsize": 18,
            # "axes.titlesize": 18,
            # "xtick.labelsize": 15,
            # "ytick.labelsize": 15,
            # "legend.fontsize": 13,
            # "axes.linewidth": 1.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            # "xtick.major.size": 7,
            # "ytick.major.size": 7,
            # "xtick.minor.size": 4,
            # "ytick.minor.size": 4,
            # "xtick.major.width": 1.2,
            # "ytick.major.width": 1.2,
            # "xtick.minor.width": 1.0,
        }
    )

    samples = np.asarray(samples, dtype=float)
    ndim = samples.shape[1]
    if np.isscalar(bins):
        bins = [bins] * ndim

    if prior_samples is not None:
        prior_samples = np.asarray(prior_samples, dtype=float)

    if truth_point is not None:
        truth_point = np.asarray(truth_point, dtype=float)

    if ranges is not None:
        for i in range(len(ranges)):
            if ranges[i] is not None:
                lo, hi = ranges[i]
            else:
                lo, hi = None, None
            if lo is None:
                lo = samples[:, i].min()
            if hi is None:
                hi = samples[:, i].max()
            ranges[i] = (lo, hi)

    fig = corner.corner(
        samples,
        labels=labels,
        labelpad=labelpad,
        range=ranges,
        show_titles=False,
        bins=bins,
        smooth=1.0,
        smooth1d=None,
        plot_datapoints=False,
        plot_density=True,
        fill_contours=False,
        plot_contours=True,
        no_fill_contours=True,
        levels=(0.68, 0.95),
        color="black",
        hist_kwargs={"alpha": 0.0, "linewidth": 0.0},
        contour_kwargs={"linewidths": 2},
        label_kwargs={"fontsize": labelsize},
    )

    axes = np.array(fig.axes).reshape((ndim, ndim))

    new_ranges = []

    for i in range(ndim):
        ax = axes[i, i]
        ax.cla()

        if ranges is not None:
            lo, hi = ranges[i]
        else:
            lo, hi = None, None
        if lo is None:
            lo = samples[:, i].min()
        if hi is None:
            hi = samples[:, i].max()

        new_ranges.append((lo, hi))

        bin_edges = np.linspace(lo, hi, bins[i] + 1)
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

        ymax = 0.0

        if prior_samples is not None:
            prior_counts, _ = np.histogram(
                prior_samples[:, i], bins=bin_edges, density=True
            )
            ax.step(
                centers,
                prior_counts,
                where="mid",
                color="0.5",
                linewidth=2,
                linestyle="--",
            )
            ymax = max(ymax, prior_counts.max())

        post_counts, _ = np.histogram(
            samples[:, i], bins=bin_edges, density=True
        )
        ax.step(
            centers,
            post_counts,
            where="mid",
            color="black",
            linewidth=2,
        )
        ymax = max(ymax, post_counts.max())

        if truth_dist is not None:
            xgrid = np.linspace(lo, hi, 400)

            if i in [0, 1]:
                mu = truth_dist["mu_nE"][i]
                psi = truth_dist["Psi_nE"][i, i]
                nu = truth_dist["nu"]
                ygrid = multivariate_t(
                    loc=np.array([mu]),
                    shape=np.array([[psi]]),
                    df=nu,
                ).pdf(xgrid[:, None])
            else:
                key = labels[i].strip("$")
                mu = truth_dist[key]["mu"]
                sigma = truth_dist[key]["sigma"]
                ygrid = norm.pdf(xgrid, loc=mu, scale=sigma)

            ax.plot(
                xgrid,
                ygrid,
                color="tab:blue",
                linewidth=2,
                alpha=0.75,
                zorder=0,
            )
            ymax = max(ymax, ygrid.max())

        ax.set_xlim(lo, hi)
        ax.set_ylim(0, 1.05 * ymax if ymax > 0 else 1)

        if i == ndim - 1:
            pass
        else:
            ax.set_xticklabels([])

        ax.set_yticks([])
        # ax.xaxis.set_minor_locator(AutoMinorLocator(2))

        q16, q50, q84 = np.percentile(samples[:, i], [16, 50, 84])

        x = q50
        xl = q50 - q16
        xu = q84 - q50
        x_rounded, xl_rounded, xu_rounded, fmt = round_to_sig_figs(
            x, xl, xu, sig_figs=sig_figs
        )

        label_clean = labels[i].strip("$")
        title_str = (
            rf"${label_clean} = "
            # rf"{x_rounded:{fmt}}"
            + ("{x_rounded" + fmt + "}").format(x_rounded=x_rounded)
            + (
                "^{{+{xu_rounded" + fmt + "}}}_{{-{xl_rounded" + fmt + "}}}$"
            ).format(xu_rounded=xu_rounded, xl_rounded=xl_rounded)
        )
        ax.set_title(title_str, fontsize=titlesize, pad=12, loc="left")

        # add vertical line at the median
        ax.axvline(
            q50,
            color="black",
            linestyle="-",
            linewidth=2,
            alpha=0.75,
            zorder=1,
        )

    ranges = new_ranges

    if truth_dist is not None:
        for i in range(ndim):
            for j in range(i):
                ax = axes[i, j]

                xlo, xhi = ranges[j]
                ylo, yhi = ranges[i]

                x = np.linspace(xlo, xhi, 200)
                y = np.linspace(ylo, yhi, 200)
                X, Y = np.meshgrid(x, y)
                pos = np.column_stack([X.ravel(), Y.ravel()])

                if i in [0, 1] and j in [0, 1]:
                    idx = [j, i]
                    mu = truth_dist["mu_nE"][idx]
                    Psi = truth_dist["Psi_nE"][np.ix_(idx, idx)]
                    Z = (
                        multivariate_t(
                            loc=mu,
                            shape=Psi,
                            df=truth_dist["nu"],
                        )
                        .pdf(pos)
                        .reshape(X.shape)
                    )
                else:
                    zi = _analytic_1d_pdf(Y, i, labels, truth_dist)
                    zj = _analytic_1d_pdf(X, j, labels, truth_dist)
                    Z = zi * zj

                levels = _density_levels_2d(Z, probs=(0.95, 0.68))

                cs = ax.contour(
                    X,
                    Y,
                    Z,
                    levels=levels,
                    colors="tab:blue",
                    linewidths=2,
                    linestyles="-",
                    alpha=0.75,
                    zorder=0,
                )

                try:
                    for coll in cs.collections:
                        coll.set_zorder(0)
                        coll.set_alpha(0.75)
                        coll.set_linewidth(0.9)
                except AttributeError:
                    cs.set_zorder(0)

    if truth_point is not None:
        for i in range(ndim):
            for j in range(i):
                axes[i, j].plot(
                    truth_point[j],
                    truth_point[i],
                    marker="*",
                    markersize=10,
                    color="tab:blue",
                    zorder=5,
                )

    for i in range(ndim):
        for j in range(ndim):
            if j > i:
                continue
            ax = axes[i, j]
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_linewidth(2)

            # make ticks thicker and longer
            ax.tick_params(
                axis="x",
                which="major",
                direction="in",
                length=10,
                width=2,
            )
            if i != j:
                ax.tick_params(
                    axis="y",
                    which="major",
                    direction="in",
                    length=10,
                    width=2,
                )

            if ticks is not None and type(ticks) is int:
                ax.xaxis.set_major_locator(plt.MaxNLocator(ticks))
                if i != j:
                    ax.yaxis.set_major_locator(plt.MaxNLocator(ticks))

            else:
                if ticks[j] is not None:
                    if type(ticks[j]) is int:
                        ax.xaxis.set_major_locator(plt.MaxNLocator(ticks[j]))
                    else:
                        ax.set_xticks(ticks[j])

                if ticks[i] is not None and i != j:
                    if type(ticks[i]) is int:
                        ax.yaxis.set_major_locator(plt.MaxNLocator(ticks[i]))
                    else:
                        ax.set_yticks(ticks[i])

            if ticklabels is not None:
                if ticklabels[j] is not None and i == ndim - 1:
                    ax.set_xticklabels(
                        ticklabels[j], fontsize=ticksize, rotation=45
                    )
                if ticklabels[i] is not None and i != j and j == 0:
                    ax.set_yticklabels(
                        ticklabels[i], fontsize=ticksize, rotation=45
                    )

            # set ticklabels font size and rotation regardless
            if i == ndim - 1:
                for tick in ax.get_xticklabels():
                    tick.set_fontsize(ticksize)
                    tick.set_rotation(45)
            if i != j and j == 0:
                for tick in ax.get_yticklabels():
                    tick.set_fontsize(ticksize)
                    tick.set_rotation(45)

    # if lecs is not none, then this is GP and we add a plot in the upper right
    # with cE vs cD

    if lecs is not None:
        # manually add ax
        ax = fig.add_axes([0.75, 0.7, 0.25, 0.25])

        if lec_ranges is not None:
            for i in range(len(lec_ranges)):
                if lec_ranges[i] is not None:
                    lo, hi = lec_ranges[i]
                else:
                    lo, hi = None, None
                if lo is None:
                    lo = lecs[:, i].min()
                if hi is None:
                    hi = lecs[:, i].max()
                lec_ranges[i] = (lo, hi)

        # 2d histogram of cD vs cE
        ax.hist2d(
            lecs[:, 0],
            lecs[:, 1],
            bins=25,
            range=[lec_ranges[0], lec_ranges[1]],
            density=True,
            cmap="Greys",
        )
        # add contours for the 68% and 95% levels for cD vs cE
        # making sure that the contours cover the full range of the histogram
        # and that the contours are smooth (higher resolution than the histogram)
        counts, xedges, yedges = np.histogram2d(
            lecs[:, 0],
            lecs[:, 1],
            bins=25,
            range=[
                (lec_ranges[0][0] - 0.5, lec_ranges[0][1] + 0.5),
                (lec_ranges[1][0] - 0.5, lec_ranges[1][1] + 0.5),
            ],
            density=True,
        )
        cs = ax.contour(
            0.5 * (xedges[:-1] + xedges[1:]),
            0.5 * (yedges[:-1] + yedges[1:]),
            counts.T,
            levels=_density_levels_2d(counts, probs=(0.95, 0.68)),
            colors="k",
            linewidths=2,
            linestyles="-",
        )
        ax.set_xlim(lec_ranges[0])
        ax.set_ylim(lec_ranges[1])
        # set tick locator
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_xlabel(r"$c_D$", fontsize=labelsize)
        ax.set_ylabel(r"$c_E$", fontsize=labelsize)
        ax.tick_params(axis="x", labelsize=ticksize)
        ax.tick_params(axis="y", labelsize=ticksize)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
        ax.tick_params(
            axis="both",
            which="major",
            direction="in",
            length=10,
            width=2,
        )
        ax.set_title("Fit to ${}^3$H", fontsize=titlesize, pad=12)
        ax.text(
            0.90,
            0.10,
            "$F_2=0.0$",
            transform=ax.transAxes,
            fontsize=labelsize,
            verticalalignment="bottom",
            horizontalalignment="right",
            )

    fig.subplots_adjust(
        left=0.10,
        right=0.98,
        bottom=0.10,
        top=0.98,
        wspace=0.05,
        hspace=0.05,
    )

    if save_path is not None:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved figure to {save_path}")

    # plt.show()


def _analytic_1d_pdf(x, i, labels, truth_dist):

    if i in [0, 1]:
        mu = truth_dist["mu_nE"][i]
        psi = truth_dist["Psi_nE"][i, i]
        nu = truth_dist["nu"]
        return (
            multivariate_t(
                loc=np.array([mu]),
                shape=np.array([[psi]]),
                df=nu,
            )
            .pdf(np.asarray(x).reshape(-1, 1))
            .reshape(np.shape(x))
        )

    key = labels[i].strip("$")
    mu = truth_dist[key]["mu"]
    sigma = truth_dist[key]["sigma"]
    return norm.pdf(x, loc=mu, scale=sigma)


def _density_levels_2d(Z, probs=(0.95, 0.68)):

    z = np.asarray(Z).ravel()
    z = z[np.isfinite(z)]
    z_sorted = np.sort(z)[::-1]
    cdf = np.cumsum(z_sorted)
    cdf /= cdf[-1]

    levels = []
    for p in probs:
        levels.append(z_sorted[np.searchsorted(cdf, p)])

    return np.sort(levels)


def round_to_sig_figs(x, xl, xu, sig_figs=2):
    r"""
    Round the uncertainties xl and xu to the specified number of
    significant figures, and round the central value x to the same decimal
    place as the larger of the two uncertainties.

    also return the string representations formatted to the correct number of
    sigfigs
    """
    xl = abs(xl)
    xu = abs(xu)
    max_uncertainty = max(xl, xu)
    if max_uncertainty == 0:
        # no uncertainty, just round x to sig_figs significant figures
        order = int(np.floor(np.log10(abs(x)))) if x != 0 else 0
        factor = 10 ** (order - sig_figs + 1)
        x_rounded = round(x / factor) * factor

        fmt = f":.{max(0, -order + sig_figs - 1)}f"
        return x_rounded, xl, xu, fmt

    else:
        # Determine the order of magnitude of the largest uncertainty
        order = int(np.floor(np.log10(max_uncertainty)))
        # Calculate the factor to round to the desired number of significant figures
        factor = 10 ** (order - sig_figs + 1)
        # Round the uncertainties
        xl_rounded = round(xl / factor) * factor
        xu_rounded = round(xu / factor) * factor
        # Round the central value to the same decimal place as the larger uncertainty
        x_rounded = round(x, -order + sig_figs - 1)
        fmt = f":.{max(0, -order + sig_figs - 1)}f"
        return x_rounded, xl_rounded, xu_rounded, fmt


if __name__ == "__main__":
    data = np.load("../../../UQ/satprop_eval_GP_finalmodel.npz")
    remove = 0

    save_suffix = "_GP"

    try:
        theta_post = data["theta_post"]
    except:
        theta_post = data["theta"]
    try:
        prop_post = data["prop_post"]
    except:
        prop_post = data["prop"]

    print(theta_post.shape, prop_post.shape)

    if remove > 0:
        theta_post = theta_post[remove:]
        prop_post = prop_post[remove:]

    prop_truth_point = np.array(
        [
            0.157,  # n
            -15.97,  # E
            32.0,  # S
            50.0,  # L
            240.0,  # K
        ]
    )

    truth_dist = {
        "nu": 9,
        "mu_nE": np.array([0.157, -15.97]),
        "Psi_nE": np.array(
            [
                [0.005**2, 0.017**2],
                [0.017**2, 0.17**2],
            ]
        ),
        "S": {"mu": 32.0, "sigma": 4.0},
        "L": {"mu": 50.0, "sigma": 30.0},
        "K": {"mu": 240.0, "sigma": 30.0},
    }

    lec_ticks = [
        [-4, -2, 0, 2],
        # [-4, -3, -2, -1],
        [-2, -1],
        # [-4, -3, -2, -1, 0, 1],
        [-2, -1, 0, 1],
    ]
    lec_ticklabels = [
        [r"$-4$", r"$-2$", r"$0$", r"$2$"],
        # [r"$-4$", r"$-3$", r"$-2$", r"$-1$"],
        [r"$-2$", r"$-1$"],
        # [r"$-4$", r"$-3$", r"$-2$", r"$-1$", r"$0$", r"$1$"],
        [r"$-2$", r"$-1$", r"$0$", r"$1$"],
    ]
    lecs_ranges = [(None, None), (-2.25, None), (-2.25, None)]

    try:
        plot_corner(
            theta_post,
            # labels=[r"$c_D$", r"$c_E$"],
            labels=[r"$c_D$", r"$c_E$", r"$F_2$"],
            title="",
            save_path=f"lecs{save_suffix}.pdf",
            ticks=lec_ticks,
            ticklabels=lec_ticklabels,
            ranges=lecs_ranges,
            bins=30,
            labelsize=32,
            ticksize=22,
            titlesize=24,
            labelpad=-0.075,
        )
    except Exception as e:
        print(f"Error plotting LECs: {e}")
        exit()

    if save_suffix == "_GP":
        ranges_sat = None
        prop_ticks = [
            [0.14, 0.17, 0.2],
            [-18, -15, -12],
            [28, 34, 40],
            [45, 65, 85],
            [200, 250, 300],
        ]
        #prop_ticks = [3 for _ in prop_ticks]
        prop_ticklabels = None
        bins_n = 50
        lecs_ranges = [(None, None), (None, None), (None, None)]

    else:
        ranges_sat = [
            (0.135, 0.185),
            (-17.25, -14.75),
            (24.0, 40.0),
            (0.0, 100.0),
            (150.0, 330.0),
        ]
        prop_ticks = [
            [0.14, 0.16, 0.18],
            [-17, -16.0, -15],
            [28, 32, 36],
            [25, 50, 75],
            [180, 240, 300],
        ]
        prop_ticklabels = [
            [r"$0.14$", r"$0.16$", r"$0.18$"],
            [r"$-17$", r"$-16$", r"$-15$"],
            [r"$28$", r"$32$", r"$36$"],
            [r"$25$", r"$50$", r"$75$"],
            [r"$180$", r"$240$", r"$300$"],
        ]

        bins_n = int((ranges_sat[0][1] - ranges_sat[0][0]) / 0.001)
    print(f"Using {bins_n} bins for n saturation density")

    plot_corner(
        prop_post,
        labels=[
            r"$n_{\mathrm{sat}}$",
            r"$E_{\mathrm{sat}}$",
            r"$S$",
            r"$L$",
            r"$K$",
        ],
        truth_dist=truth_dist,
        truth_point=prop_truth_point,  # optional
        title="Posterior of saturation properties",
        save_path=f"prop{save_suffix}.pdf",
        bins=[bins_n, 50, 50, 50, 50],
        ranges=ranges_sat,
        ticks=prop_ticks,
        ticklabels=prop_ticklabels,
        labelsize=32,
        ticksize=24,
        titlesize=32,
        labelpad=0.05,
        lecs=theta_post,
        lec_ranges=lecs_ranges,
    )
