import jax
import jax.numpy as np
import numpy as onp
from functools import partial

from typing import Tuple
from jaxtyping import jaxtyped, Real, Array, Integer, PyTree, Key
from beartype import beartype

from scalers import get_scalers

import parametricmatrixmodels as pmm
from chiralimsrg_pmm import *


@partial(jax.jit, static_argnames=["ignore_tails"])
@jaxtyped(typechecker=beartype)
def draw_from_dist(
    u: Real[Array, "num_samples"],
    quantiles: Real[Array, "alpha"],
    values: Real[Array, "alpha"],
    ignore_tails: bool = True,
) -> Real[Array, "num_samples"]:
    """
    Draw samples from a distribution defined by quantiles and values, given
    uniform samples u in (0, 1).
    """
    return np.interp(
        u,
        quantiles,
        values,
        left=None if ignore_tails else "extrapolate",
        right=None if ignore_tails else "extrapolate",
    )


@partial(jax.jit, static_argnames=["num_samples", "ignore_tails"])
@jaxtyped(typechecker=beartype)
def sample_from_quantiles(
    quantiles: Real[Array, "batch alpha"] | Real[Array, "alpha"],
    values: Real[Array, "batch alpha"] | Real[Array, "alpha"],
    num_samples: int,
    rng_key: Key[Array, ""],
    ignore_tails: bool = True,
) -> Real[Array, "batch num_samples"] | Real[Array, "num_samples"]:
    """
    Sample from a distribution defined by quantiles and values.

    Parameters
    ----------
    quantiles
        [batch, alpha] array of quantiles (between 0 and 1)
    values
        [batch, alpha] array of values corresponding to the quantiles
    num_samples
        number of samples to draw for each batch element
    rng_key
        JAX random key
    ignore_tails
        if True, samples will only be drawn between the minimum and
        maximum quantiles. If false, linear extrapolation will be used to draw
        samples outside the range of the quantiles

    Returns
    -------
    samples: [batch, num_samples] array of samples drawn from the distribution
    """
    batch_dim = True
    if values.ndim == 1:
        # add batch dimension of size 1
        values = values[None, :]
        batch_dim = False
    if quantiles.ndim == 1:
        # repeat quantiles to match the batch dimension of values
        quantiles = np.broadcast_to(quantiles, values.shape)

    # quantiles must be sorted ascending along the alpha dimension
    # (from interp's docs)
    idxs = np.argsort(quantiles, axis=1)
    quantiles = np.take_along_axis(quantiles, idxs, axis=1)
    values = np.take_along_axis(values, idxs, axis=1)

    u = jax.random.uniform(rng_key, shape=(quantiles.shape[0], num_samples))

    # for each batch element, we interpolate the values at the quantiles to get
    # the value at u
    # vmap over the batch dimension
    samples = jax.vmap(
        lambda u_, q, v: draw_from_dist(u_, q, v, ignore_tails),
        in_axes=(0, 0, 0),
    )(u, quantiles, values)

    if not batch_dim:
        samples = samples[0]
    return samples


@jax.jit
@jaxtyped(typechecker=beartype)
def get_median_and_confidence_intervals(
    samples: Real[Array, "batch num_samples"] | Real[Array, "num_samples"],
    alphas: Real[Array, "alpha"],
) -> (
    Tuple[Real[Array, "batch"], Real[Array, "batch alpha 2"]]
    | Tuple[Real[Array, ""], Real[Array, "alpha 2"]]
):
    """
    Get the median and confidence intervals for given miscoverage levels alpha
    from a set of samples. The confidence intervals are computed as the
    quantiles of the samples corresponding to alpha / 2 and 1 - alpha / 2.

    Parameters
    ----------
    samples
        [batch, num_samples] array of samples to compute the median and
        confidence intervals from

    alphas
        [alpha] array of miscoverage levels to compute confidence intervals
        for. Each alpha should be between 0 and 1 exclusive.

    Returns
    -------
    median
        [batch] array of medians for each batch element
    confidence_intervals
        [batch, alpha, 2] array of confidence intervals for each batch element
        and each alpha. confidence_intervals[i, j, 0] is the lower bound of
        the confidence interval for batch element i and miscoverage level
        alpha[j], and confidence_intervals[i, j, 1] is the upper bound.
    """
    batch_dim = True
    if samples.ndim == 1:
        # add batch dimension of size 1
        samples = samples[None, :]
        batch_dim = False

    median = np.median(samples, axis=1)  # [batch]

    lower_quantiles = alphas / 2
    upper_quantiles = 1 - alphas / 2

    confidence_intervals = np.stack(
        [
            np.quantile(samples, lower_quantiles, axis=1).T,
            np.quantile(samples, upper_quantiles, axis=1).T,
        ],
        axis=-1,
    )  # [batch, alpha, 2]

    if not batch_dim:
        median = median[0]
        confidence_intervals = confidence_intervals[0]

    return median, confidence_intervals


@jaxtyped(typechecker=beartype)
class SaturationPointModel(object):
    r"""
    Wrapper around a conformalized model of ground state energy for nuclear
    matter that provides a method to compute the saturation point and its
    CIs given the LECs and other parameters. The saturation point is found by
    first searching over a coarse grid of rho values to find the approximate
    location of the minimum (and excluding any samples where the minimum is on
    the boundary of the grid, meaning the true minimum is likely outside the
    grid), and then searching over a finer grid around the minimum found in the
    coarse search to find the final saturation point and its confidence
    intervals. The confidence intervals are computed by using the conformalized
    model to get confidence intervals for the ground state energy at points
    around the saturation point, and then propagating that uncertainty to
    uncertainty in the saturation point itself by using the condition that the
    saturation point is a minimum of the ground state energy with respect to
    rho, and using finite differences to approximate the derivatives needed to
    propagate the uncertainty. The final output is the saturation point
    rho_sat, the ground state energy at the saturation point E_sat, and the
    uncertainties in both rho_sat and E_sat, with np.nan for any samples where
    a valid saturation point could not be found.

    Denote the saturation point by (rho_sat, E_sat), the energy as a
    function of density by E(rho), the half-interval width associated with
    a value x by u(x), and derivatives with respect to rho by primes, then

    ..math::

        rho_sat = \arg\min_\rho E(\rho)

    ..math::

        E_sat = E(rho_sat)

    ..math::

        E'(rho_sat) = 0

    We perturb E(rho) and call the perturbed function g(rho) = E(rho) +
    u(E(rho)). The minimum condition for g is

    ..math::

        g'(rho_sat) = E'(rho_sat) + u'(E(rho_sat)) = 0

    We assume that E(rho) and u(E(rho)) are smooth enough that this condition
    is also satisfied at rho_sat + u(rho_sat):

    ..math::

        g'(rho_sat + u(rho_sat)) = E'(rho_sat + u(rho_sat))
                                    + u'(E(rho_sat + u(rho_sat))) \approx 0

    We Taylor expand E' and u' around rho_sat,

    ..math::

        0 = E'(rho_sat) + E''(rho_sat) u(rho_sat) + u'(E(rho_sat))
                        + u''(E(rho_sat)) E''(rho_sat) u(rho_sat)

    Substituting E'(rho_sat) = 0, keeping only leading order terms, and
    rearranging gives (absolute value)

    ..math::

        u(rho_sat) = \frac{u'(E(rho_sat))}{E''(rho_sat)}

    Where u'(E(rho_sat)) and E''(rho_sat) can be efficiently approximated using
    finite differences.

    """

    def __init__(
        self,
        conformal_model: pmm.conformal.ConformalizedModel,
        xscaler: pmm.preprocessing.MixedScaler,
        yscaler: pmm.preprocessing.MinMaxScaler,
    ) -> None:
        r"""
        Parameters
        ----------
        conformal_model
            A pre-trained and pre-calibrated conformalized model of the ground
            state energy as a function of the LECs and other parameters,
            including rho.

        xscaler, yscaler
            The scalers used to scale the inputs and outputs of the conformal
            model.

        """
        self.conformal_model = conformal_model
        self.xscaler = xscaler
        self.yscaler = yscaler

        if self.conformal_model._name is None:
            self.conformal_model.name = "Conformal-IMSRGPMM"
        if self.conformal_model.model._name is None:
            self.conformal_model.model.name = "IMSRGPMM"

    def _broadcast_and_format_inputs(
        self,
        cD: Real[Array, "batch *one"] | float,
        cE: Real[Array, "batch *one"] | float,
        D2: Real[Array, "batch *one"] | float,
        F2: Real[Array, "batch *one"] | float,
        chiral_order: (
            Integer[Array, "batch *one"]
            | Integer[Array, "chi *one"]
            | int
            | Real[Array, "batch *one"]
            | Real[Array, "chi *one"]
            | float
        ),
        numSPS: (
            Integer[Array, "batch *one"]
            | int
            | Real[Array, "batch *one"]
            | float
        ),
        s: Real[Array, "batch *one"] | float,
        proton_frac: Real[Array, "batch *one"] | float,
        rho: Real[Array, "rho_batch *one"] | float,
        broadcast_rho: bool = True,
        broadcast_chi: bool = False,
    ) -> (
        Tuple[
            PyTree[Inexact[Array, "full_batch 1"]],
            Tuple[Real[Array, "..."], ...],
        ]
        | Tuple[None, Tuple[None, ...]]
    ):
        """
        Internal method
        """

        cD, cE, D2, F2, chiral_order, numSPS, s, proton_frac, rho = (
            (
                np.array(x.squeeze()).reshape(-1, 1)
                if isinstance(x, onp.ndarray) or isinstance(x, np.ndarray)
                else np.array([[x]])
            )
            for x in [
                cD,
                cE,
                D2,
                F2,
                chiral_order,
                numSPS,
                s,
                proton_frac,
                rho,
            ]
        )
        assert all(
            x.ndim == 2 and x.shape[1] == 1 for x in [cD, cE, D2, F2]
        ), (
            "LEC inputs must be either scalars or 1-dim arrays (potentially "
            "with spurious extra dimensions of size 1), but got shapes: "
            + str([x.shape for x in [cD, cE, D2, F2]])
        )
        assert all(
            x.ndim == 2 and x.shape[1] == 1 for x in [chiral_order, numSPS]
        ), (
            "chiral_order and numSPS inputs must be either scalars or 1-dim"
            " arrays (potentially with spurious extra dimensions of size 1),"
            " but got shapes: "
            + str([x.shape for x in [chiral_order, numSPS]])
        )
        assert all(
            x.ndim == 2 and x.shape[1] == 1 for x in [s, proton_frac]
        ), (
            "s and proton_frac inputs must be either scalars or 1-dim arrays"
            " (potentially with spurious extra dimensions of size 1), but got"
            " shapes: "
            + str([x.shape for x in [s, proton_frac]])
        )
        assert rho.ndim == 2 and rho.shape[1] == 1, (
            "rho input must be either a scalar or a 1-dim array (potentially"
            " with spurious extra dimensions of size 1), but got shape: "
            + str(rho.shape)
        )

        chi_batch = chiral_order.shape[0]

        # get batch size
        # typechecking should guarantee that all arrays are either 1-dim or or
        # the same batch size
        batch_size = max([x.shape[0] for x in [cD, cE, D2, F2, numSPS]])

        if not broadcast_chi and chi_batch > 1 and chi_batch != batch_size:
            raise ValueError(
                "If broadcast_chi is False, the number of chi values must be"
                " either 1 or equal to the batch size. Got broadcast_chi="
                + str(broadcast_chi)
                + ", chi_batch="
                + str(chi_batch)
                + ", and batch_size="
                + str(batch_size)
            )

        if batch_size == 0:
            return None, (None,) * 9

        # layout schematic:
        # for broadcast_chi=True and broadcast_rho=True
        # params: [ 0 0 0 0 1 1 1 1 ] # repeat
        # chi:    [ 0 0 1 1 0 0 1 1 ] # tile over repeat
        # rho:    [ 0 1 0 1 0 1 0 1 ] # tile
        #
        # for broadcast_chi=False and broadcast_rho=True
        # params: [ 0 0 1 1 ] # repeat
        # chi:    [ 0 0 1 1 ] # repeat
        # rho:    [ 0 1 0 1 ] # tile
        #
        # for broadcast_chi=True and broadcast_rho=False
        # params: [ 0 0 1 1 ] # repeat
        # chi:    [ 0 1 0 1 ] # tile
        # rho:    [ 0 0 1 1 ] # repeat
        #
        # for broadcast_chi=False and broadcast_rho=False
        # params: [ 0 1 ] # NOP
        # chi:    [ 0 1 ] # NOP
        # rho:    [ 0 1 ] # NOP
        #
        # This is done in two steps: first dealing with chi, then dealing with
        # rho. Since we want to use this for saturation point calculations, we
        # return the intermediate post-chi-broadcast arrays
        #
        # In two steps this looks like:
        # [Step 0]
        # Broadcast params to common batch size
        #
        # [Step 1]
        # for broadcast_chi=True
        # params: [ 0 0 1 1 ] # repeat over chi
        # chi:    [ 0 1 0 1 ] # tile to match
        #
        # for broadcast_chi=False
        # params: [ 0 1 ] # NOP
        # chi:    [ 0 1 ] # NOP
        #
        # [Step 2]
        # for broadcast_rho=True (broadcast_chi=True)
        # params: [ 0 0 0 0 1 1 1 1 ] # repeat over rho
        # chi:    [ 0 0 1 1 0 0 1 1 ] # repeat over rho
        # rho:    [ 0 1 0 1 0 1 0 1 ] # tile to match
        #
        # for broadcast_rho=True (broadcast_chi=False)
        # params: [ 0 0 1 1 ] # repeat over rho
        # chi:    [ 0 0 1 1 ] # repeat over rho
        # rho:    [ 0 1 0 1 ] # tile to match
        #
        # for broadcast_rho=False (broadcast_chi=True)
        # params: [ 0 0 1 1 ] # expand (repeat) to rho
        # chi:    [ 0 1 0 1 ] # expand (repeat) to rho
        # rho:    [ 0 0 1 1 ] # NOP or tile then repeat
        #
        # for broadcast_rho=False (broadcast_chi=False)
        # params: [ 0 1 ] # expand (repeat) to rho
        # chi:    [ 0 1 ] # expand (repeat) to rho
        # rho:    [ 0 1 ] # NOP or expand (repeat)

        # step 0: broadcast to common batch size
        cD = np.broadcast_to(cD, (batch_size, 1))
        cE = np.broadcast_to(cE, (batch_size, 1))
        D2 = np.broadcast_to(D2, (batch_size, 1))
        F2 = np.broadcast_to(F2, (batch_size, 1))
        numSPS = np.broadcast_to(numSPS, (batch_size, 1)).astype(np.float64)
        s = np.broadcast_to(s, (batch_size, 1))
        proton_frac = np.broadcast_to(proton_frac, (batch_size, 1))

        # step 1: handle chi broadcasting
        if not broadcast_chi:
            chiral_order = np.broadcast_to(
                chiral_order, (batch_size, 1)
            ).astype(np.float64)
        else:
            cD = np.repeat(cD, chi_batch, axis=0)
            cE = np.repeat(cE, chi_batch, axis=0)
            D2 = np.repeat(D2, chi_batch, axis=0)
            F2 = np.repeat(F2, chi_batch, axis=0)
            numSPS = np.repeat(numSPS, chi_batch, axis=0)
            s = np.repeat(s, chi_batch, axis=0)
            proton_frac = np.repeat(proton_frac, chi_batch, axis=0)
            # chiral_order tiles over each repeated param block
            chiral_order = (
                np.tile(chiral_order, (batch_size, 1))
                .astype(np.float64)
                .reshape(-1, 1)
            )

        if broadcast_chi:
            # swap the ordering of the batch and chi dimensions so that chi is
            # the outer dimension
            cD = (
                cD.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )
            cE = (
                cE.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )
            D2 = (
                D2.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )
            F2 = (
                F2.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )
            numSPS = (
                numSPS.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )
            s = (
                s.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )
            proton_frac = (
                proton_frac.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )
            chiral_order = (
                chiral_order.reshape(batch_size, chi_batch, -1)
                .swapaxes(0, 1)
                .reshape(-1, 1)
            )

        # step 2: handle rho broadcasting
        if broadcast_rho:
            # evaluate all rho values for each batch element, so the batch size
            # is the number of batch elements times the number of rho values
            rho_batch_size = rho.shape[0]
        else:
            # assume each batch element corresponds to a different rho value,
            # so the batch size is the same as the number of batch elements and
            # the number of rho values is the batch size, so we need to repeat
            # each batch element for each rho value, so the batch size is the
            # number of batch elements divided by the number of rho values
            assert rho.shape[0] % batch_size == 0, (
                "If broadcast_rho is False, the number of rho values must be a"
                " multiple of the batch size. Got batch size "
                + str(batch_size)
                + " and number of rho values "
                + str(rho.shape[0])
            )
            rho_batch_size = rho.shape[0] // batch_size

        cD_full = np.repeat(cD, rho_batch_size, axis=0)
        cE_full = np.repeat(cE, rho_batch_size, axis=0)
        D2_full = np.repeat(D2, rho_batch_size, axis=0)
        F2_full = np.repeat(F2, rho_batch_size, axis=0)
        numSPS_full = np.repeat(numSPS, rho_batch_size, axis=0)
        s_full = np.repeat(s, rho_batch_size, axis=0)
        proton_frac_full = np.repeat(proton_frac, rho_batch_size, axis=0)
        chiral_order_full = np.repeat(chiral_order, rho_batch_size, axis=0)
        # now all of the above are [final_batch, 1]

        if broadcast_rho:
            rho_full = np.tile(
                rho, (cD_full.shape[0] // rho.shape[0], 1)
            ).reshape(-1, 1)
        elif broadcast_chi:
            # if we're not broadcasting rho but we are broadcasting chi, then
            # we need to tile over chi_batch and repeat to match
            rho_full = np.tile(rho, (chi_batch, 1)).reshape(-1, 1)
            # [chi, rho] -> [chi * rho]
            rho_full = np.repeat(
                rho_full, cD_full.shape[0] // rho_full.shape[0], axis=0
            )
        else:
            rho_full = rho.reshape(-1, 1)

        # finally, enforce the following constraints
        # these are enforced internally in the model, but need to be enforced
        # here to ensure that UQ is correct
        # 1. for chi < 2, the model is independent of all LECs, so zero them
        # 2. for PNM, the model is independent of cD and cE, so zero them
        chiral_order_mask = chiral_order_full < 2.0
        pnm_mask = ~(proton_frac_full > 0.0)
        cD_full = np.where(chiral_order_mask | pnm_mask, 0.0, cD_full)
        cE_full = np.where(chiral_order_mask | pnm_mask, 0.0, cE_full)
        D2_full = np.where(chiral_order_mask, 0.0, D2_full)
        F2_full = np.where(chiral_order_mask, 0.0, F2_full)

        # place in tree
        X = {
            "LECs": {
                "cD": cD_full,
                "cE": cE_full,
                "D2": D2_full,
                "F2": F2_full,
            },
            "chiral_order": chiral_order_full,
            "numSPS": numSPS_full,
            "s": s_full,
            "proton_frac": proton_frac_full,
            "rho": rho_full,
        }

        return X, (
            cD,
            cE,
            D2,
            F2,
            chiral_order,
            numSPS,
            s,
            proton_frac,
            rho,
        )

    @jaxtyped(typechecker=beartype)
    def get_saturation_properties(
        self,
        symmetry_energy: bool,
        slope_parameter: bool,
        incompressibility: bool,
        cD: Real[Array, "batch"] | onp.ndarray | float,
        cE: Real[Array, "batch"] | onp.ndarray | float,
        D2: Real[Array, "batch"] | onp.ndarray | float,
        F2: Real[Array, "batch"] | onp.ndarray | float,
        chiral_order: (
            Integer[Array, "batch"]
            | Integer[Array, "chi"]
            | int
            | Real[Array, "batch"]
            | Real[Array, "chi"]
            | onp.ndarray
            | float
        ),
        numSPS: (
            Integer[Array, "batch"]
            | int
            | Real[Array, "batch"]
            | onp.ndarray
            | float
        ),
        s: Real[Array, "batch"] | onp.ndarray | float = np.inf,
        chiral_order_for_search: int | float | None = None,
        multiple_chiral_orders: bool = False,
        # options for saturation point search
        rho_lim: Tuple[float, float] = (0.10, 0.22),
        num_rho_coarse: int = 10,
        num_rho_fine: int = 100,
        # options for MC sampling
        num_qtiles: int = 1000,
        num_mc_samples: int = 100_000,
        ignore_tails: bool = True,
        delta_alpha: float = 1e-6,
        rng: Key[Array, ""] | int | None = None,
        # global finite diff and CI options
        finite_diff_delta_rho: float = 0.001,
        alpha: Real[Array, "alpha"] | onp.ndarray | float = 1 - 0.682689492137,
        # global numerical/performance options
        max_batch_size: int = 16,
        avoid_recompilation: bool = False,
        verbose: bool = False,
    ) -> (
        Tuple[
            Real[Array, "batch"],  # rho_sat
            Real[Array, "batch"],  # E_sat
            Real[Array, "batch"] | None,  # S (symmetry energy)
            Real[Array, "batch"] | None,  # L (slope parameter)
            Real[Array, "batch"] | None,  # K (incompressibility)
            # lower and upper bounds for CI for the above in same order
            Real[Array, "batch alpha 2"] | None,
            Real[Array, "batch alpha 2"] | None,
            Real[Array, "batch alpha 2"] | None,
            Real[Array, "batch alpha 2"] | None,
            Real[Array, "batch alpha 2"] | None,
        ]
        | Tuple[
            Real[Array, "batch"],  # rho_sat
            Real[Array, "chi batch"],  # E_sat
            Real[Array, "chi batch"] | None,  # S (symmetry energy)
            Real[Array, "chi batch"] | None,  # L (slope parameter)
            Real[Array, "chi batch"] | None,  # K (incompressibility)
            # lower and upper bounds for CI for the above in same order
            Real[Array, "batch alpha 2"] | None,
            Real[Array, "chi batch alpha 2"] | None,
            Real[Array, "chi batch alpha 2"] | None,
            Real[Array, "chi batch alpha 2"] | None,
            Real[Array, "chi batch alpha 2"] | None,
        ]
    ):
        r"""
        TODO
        """
        if rng is None:
            rng = jax.random.key(onp.random.randint(0, 2**32 - 1))
        elif isinstance(rng, int):
            rng = jax.random.key(rng)

        num_chiral_orders = (
            chiral_order.size if not np.isscalar(chiral_order) else 1
        )

        # whether or not we need derivatives
        derivs = slope_parameter or incompressibility

        # force num_qtiles to be even since we assume symmetric intervals from
        # the model
        num_qtiles += num_qtiles % 2

        # only need half the quantiles since we assume symmetric intervals
        # from the model (but properties will be completely distribution-free)
        distribution_alphas = np.linspace(
            delta_alpha, 1 - delta_alpha, num_qtiles // 2
        )
        # since alpha is the miscoverage level for a symmetric interval, i.e.
        # the lower bound is the alpha/2 quantile and the upper bound is the
        # 1-alpha/2 quantile, we can divide the alphas by 2 to get the
        # corresponding quantiles and then mirror them around 0.5 to get the
        # full set of quantiles for the symmetric intervals
        distribution_qtiles = np.concatenate(
            [distribution_alphas / 2, 1 - distribution_alphas / 2]
        )

        if not (symmetry_energy or slope_parameter or incompressibility):
            # just forward everything to get_saturation_point and return
            rho_sat, E_sat, (drho_sats, dE_sats) = self.get_saturation_point(
                cD,
                cE,
                D2,
                F2,
                chiral_order,
                numSPS,
                s,
                0.5,
                chiral_order_for_search,
                multiple_chiral_orders,
                rho_lim,
                num_rho_coarse,
                num_rho_fine,
                finite_diff_delta_rho,
                alpha,
                max_batch_size,
                avoid_recompilation,
                verbose,
            )
            # convert from half-interval widths to lower and upper bounds for
            # the confidence intervals
            rho_sat_ci = np.stack(
                [rho_sat[:, None] - drho_sats, rho_sat[:, None] + drho_sats],
                axis=-1,
            )  # [batch, 2]
            if multiple_chiral_orders:
                E_sat_ci = np.stack(
                    [
                        E_sat[:, :, None] - dE_sats,
                        E_sat[:, :, None] + dE_sats,
                    ],
                    axis=-1,
                )  # [chi, batch, 2]

            else:
                E_sat_ci = np.stack(
                    [E_sat[:, None] - dE_sats, E_sat[:, None] + dE_sats],
                    axis=-1,
                )  # [batch, 2]

            return (
                rho_sat,
                E_sat,
                None,
                None,
                None,
                rho_sat_ci,
                E_sat_ci,
                None,
                None,
                None,
            )

        # otherwise, if at least one of the other properties is to be
        # calculated, then we need to change the call to get_saturation_point
        # slightly

        # prepend alpha to distribution_alphas so we can get confidence
        # intervals for the saturation point itself
        # no sorting, so we can slice off each part
        if np.isscalar(alpha):
            alpha = np.array([alpha])

        all_alphas = np.concatenate([alpha, distribution_alphas])

        (
            rho_sat,  # [batch]
            E_sat,  # [chi, batch]
            # [batch, qtiles//2] and [chi, batch, qtiles//2]
            (drho_sats_packed, dE_sats_packed),
            # [chi, batch] and [chi, batch, qtiles//2]
            (E_sat_minus, E_sat_plus, dE_sat_minus_packed, dE_sat_plus_packed),
            (cD, cE, D2, F2, chiral_order, numSPS, s, _),  # [chi, batch]
        ) = self.get_saturation_point(
            cD,
            cE,
            D2,
            F2,
            chiral_order,
            numSPS,
            s,
            0.5,
            chiral_order_for_search,
            multiple_chiral_orders,
            rho_lim,
            num_rho_coarse,
            num_rho_fine,
            finite_diff_delta_rho,
            all_alphas,
            max_batch_size,
            avoid_recompilation,
            verbose,
            return_finite_diff_samples=True,
            return_parameters=True,
        )

        # squeeze chi dimension if it exists
        if multiple_chiral_orders:
            # first add chi dimension to rho and drho
            # rho_sat is [batch]
            # E_sat is [chi, batch]
            # each E_sat[i, :] corresponds to the same chi value and all of
            # rho_sat, so we just want to make rho_sat[i, :] equal to the
            # original rho_sat for all i
            # similarly for drho_sats, which is [batch, qtiles//2] and we want
            # to be [chi, batch, qtiles//2], so we just want to make
            # drho_sats[i, :, :] equal to the original drho_sats for all i
            num_chi = E_sat.shape[0]
            rho_sat = np.tile(rho_sat, (num_chi, 1))
            drho_sats_packed = np.tile(drho_sats_packed, (num_chi, 1, 1))

            rho_sat = rho_sat.reshape(-1)
            E_sat = E_sat.reshape(-1)
            drho_sats_packed = drho_sats_packed.reshape(
                -1, drho_sats_packed.shape[-1]
            )
            dE_sats_packed = dE_sats_packed.reshape(
                -1, dE_sats_packed.shape[-1]
            )
            E_sat_minus = E_sat_minus.reshape(-1)
            E_sat_plus = E_sat_plus.reshape(-1)
            dE_sat_minus_packed = dE_sat_minus_packed.reshape(
                -1, dE_sat_minus_packed.shape[-1]
            )
            dE_sat_plus_packed = dE_sat_plus_packed.reshape(
                -1, dE_sat_plus_packed.shape[-1]
            )
            cD = cD.reshape(-1)
            cE = cE.reshape(-1)
            D2 = D2.reshape(-1)
            F2 = F2.reshape(-1)
            chiral_order = chiral_order.reshape(-1)
            numSPS = numSPS.reshape(-1)
            s = s.reshape(-1)

        # unpack
        num_alpha = alpha.size
        drho_sats_alpha = drho_sats_packed[:, :num_alpha]
        drho_sats = drho_sats_packed[:, num_alpha:]
        dE_sats_alpha = dE_sats_packed[:, :num_alpha]
        dE_sats = dE_sats_packed[:, num_alpha:]
        if derivs:
            dE_sat_minus = dE_sat_minus_packed[:, num_alpha:]
            dE_sat_plus = dE_sat_plus_packed[:, num_alpha:]

        # discard all samples where no saturation point was found, saving the
        # indices so we can return nan later
        valid_indices = ~np.isnan(rho_sat)
        num_valid = np.sum(valid_indices)

        if verbose:
            total_samples = rho_sat.shape[0]
            if multiple_chiral_orders:
                num_valid //= num_chiral_orders
                total_samples //= num_chiral_orders
            print(
                f"Found valid saturation points for {num_valid} out of"
                f" {total_samples} samples."
            )

        if num_valid == 0:
            # if no valid saturation points were found, return nan for
            # everything
            rhonanfull = np.full_like(rho_sat, np.nan)
            Ynanfull = np.full_like(E_sat, np.nan)

            # rho_ci is [batch, alpha, 2]
            # and all properties_ci are [chi, batch, alpha, 2] if
            # multiple_chiral_orders else [batch, alpha, 2]
            rho_ci_nanfull = np.full((*drho_sats_alpha.shape, 2), np.nan)
            Y_ci_nanfull = np.full((*dE_sats_alpha.shape, 2), np.nan)

            return (
                rhonanfull,
                Ynanfull,
                Ynanfull if symmetry_energy else None,
                Ynanfull if slope_parameter else None,
                Ynanfull if incompressibility else None,
                rho_ci_nanfull,
                Y_ci_nanfull,
                Y_ci_nanfull if symmetry_energy else None,
                Y_ci_nanfull if slope_parameter else None,
                Y_ci_nanfull if incompressibility else None,
            )

        rho_sat = rho_sat[valid_indices]
        E_snm_sat = E_sat[valid_indices]
        drho_sats = drho_sats[valid_indices]
        dE_snm_sats = dE_sats[valid_indices]
        if derivs:
            E_snm_sat_minus = E_sat_minus[valid_indices]
            E_snm_sat_plus = E_sat_plus[valid_indices]
            dE_snm_sat_minus = dE_sat_minus[valid_indices]
            dE_snm_sat_plus = dE_sat_plus[valid_indices]
        cD = cD[valid_indices] if not np.isscalar(cD) else cD
        cE = cE[valid_indices] if not np.isscalar(cE) else cE
        D2 = D2[valid_indices] if not np.isscalar(D2) else D2
        F2 = F2[valid_indices] if not np.isscalar(F2) else F2
        chiral_order = (
            chiral_order[valid_indices]
            if not np.isscalar(chiral_order)
            else chiral_order
        )
        numSPS = numSPS[valid_indices] if not np.isscalar(numSPS) else numSPS
        s = s[valid_indices] if not np.isscalar(s) else s

        # convert all dE_<> from half-interval widths to lower and upper bounds
        # for the confidence intervals, then to quantiles

        # we want to make E_snm_sat_qtiles a [batch, num_qtiles] array in
        # the same order as the batch dimension and sat_qtiles
        E_snm_sat_low = E_snm_sat[:, None] - dE_snm_sats  # [batch, qtiles//2]
        E_snm_sat_high = E_snm_sat[:, None] + dE_snm_sats  # [batch, qtiles//2]

        # since the quantiles are symmetric, we can just concatenate the low
        # and high, with high reversed along the quantiles dimension, to get
        # the full set of quantiles in the correct order corresponding to
        # distribution_qtiles
        E_snm_sat_qtiles = np.concatenate(
            [E_snm_sat_low, E_snm_sat_high[:, ::-1]], axis=1
        )  # [batch, num_qtiles] in order of sat_qtiles

        # repeat for the finite difference samples if needed
        if derivs:
            E_snm_sat_minus_low = E_snm_sat_minus[:, None] - dE_snm_sat_minus
            E_snm_sat_minus_high = E_snm_sat_minus[:, None] + dE_snm_sat_minus
            E_snm_sat_minus_qtiles = np.concatenate(
                [E_snm_sat_minus_low, E_snm_sat_minus_high[:, ::-1]], axis=1
            )
            E_snm_sat_plus_low = E_snm_sat_plus[:, None] - dE_snm_sat_plus
            E_snm_sat_plus_high = E_snm_sat_plus[:, None] + dE_snm_sat_plus
            E_snm_sat_plus_qtiles = np.concatenate(
                [E_snm_sat_plus_low, E_snm_sat_plus_high[:, ::-1]], axis=1
            )

        if verbose:
            print("[Start Pure Neutron Matter Evaluations]")

        # get the PNM energy at saturation point and its confidence intervals
        # additionally get at rho_sat +/- finite_diff_delta_rho for the slope
        # parameter and incompressibility calculations if needed
        if derivs:
            rho_sat_pm = np.concatenate(
                [
                    rho_sat[:, None] - finite_diff_delta_rho,
                    rho_sat[:, None],
                    rho_sat[:, None] + finite_diff_delta_rho,
                ],
                axis=1,
            ).reshape(-1, 1)

            X_PNM, _ = self._broadcast_and_format_inputs(
                cD,
                cE,
                D2,
                F2,
                chiral_order,
                numSPS,
                s,
                0.0,
                rho_sat_pm,
                broadcast_rho=False,
            )

        else:
            X_PNM, _ = self._broadcast_and_format_inputs(
                cD,
                cE,
                D2,
                F2,
                chiral_order,
                numSPS,
                s,
                0.0,
                rho_sat,
                broadcast_rho=False,
            )

        X_PNM_scaled = self.xscaler.transform(X_PNM)
        Y_PNM_scaled, Y_PNM_intervals_scaled = self.conformal_model(
            X_PNM_scaled,
            alpha=distribution_alphas,
            max_batch_size=max_batch_size,
            avoid_recompilation=avoid_recompilation,
            verbose=verbose,
        )

        Y_PNM = self.yscaler.inverse_transform(Y_PNM_scaled)[:, 0]
        if derivs:
            Y_PNM = Y_PNM.reshape(-1, 3)

        Y_PNM_lows = []
        Y_PNM_highs = []
        for low_sc, high_sc in Y_PNM_intervals_scaled:
            low = self.yscaler.inverse_transform(low_sc)[:, 0]
            high = self.yscaler.inverse_transform(high_sc)[:, 0]
            if derivs:
                low = low.reshape(-1, 3)
                high = high.reshape(-1, 3)
            Y_PNM_lows.append(low)
            Y_PNM_highs.append(high)
        Y_PNM_lows = np.stack(
            Y_PNM_lows, axis=1
        )  # [batch, qtiles//2] or [batch, qtiles//2, 3]
        Y_PNM_highs = np.stack(
            Y_PNM_highs, axis=1
        )  # [batch, qtiles//2] or [batch, qtiles//2, 3]

        if derivs:
            Y_PNM_qtiles = np.concatenate(
                [Y_PNM_lows, Y_PNM_highs[:, ::-1, :]], axis=1
            )  # [batch, num_qtiles, 3], in order

            E_pnm_sat = Y_PNM[:, 1]  # the middle one is the median
            E_pnm_sat_minus = Y_PNM[:, 0]
            E_pnm_sat_plus = Y_PNM[:, 2]
            E_pnm_sat_qtiles = Y_PNM_qtiles[
                :, :, 1
            ]  # the middle one is the median
            E_pnm_sat_minus_qtiles = Y_PNM_qtiles[:, :, 0]
            E_pnm_sat_plus_qtiles = Y_PNM_qtiles[:, :, 2]

        else:
            E_pnm_sat = Y_PNM
            E_pnm_sat_qtiles = np.concatenate(
                [Y_PNM_lows, Y_PNM_highs[:, ::-1]], axis=1
            )  # [batch, num_qtiles] in order of sat_qtiles

        if verbose:
            print("[End Pure Neutron Matter Evaluations]")

        # now we have everything necessary to compute all requested properties
        if symmetry_energy:
            r"""
            S = E_PNM(rho_sat) - E_SNM(rho_sat)
            """
            if verbose:
                print("[Start Symmetry Energy Evaluations]")

            rng, pnmkey, snmkey = jax.random.split(rng, 3)
            E_pnm_samples = sample_from_quantiles(
                distribution_qtiles,
                E_pnm_sat_qtiles,
                num_mc_samples,
                pnmkey,
                ignore_tails=ignore_tails,
            )
            E_snm_samples = sample_from_quantiles(
                distribution_qtiles,
                E_snm_sat_qtiles,
                num_mc_samples,
                snmkey,
                ignore_tails=ignore_tails,
            )
            S_samples = E_pnm_samples - E_snm_samples
            S_median, S_confidence_intervals = (
                get_median_and_confidence_intervals(S_samples, alpha)
            )

            if verbose:
                print("[End Symmetry Energy Evaluations]")

        rho_sat_low = rho_sat[:, None] - drho_sats  # [batch, qtiles//2]
        rho_sat_high = rho_sat[:, None] + drho_sats  # [batch, qtiles//2]
        rho_sat_qtiles = np.concatenate(
            [rho_sat_low, rho_sat_high[:, ::-1]], axis=1
        )  # [batch, num_qtiles] in order of sat_qtiles

        if slope_parameter:
            r"""
            L = 3 rho_sat [E_PNM'(rho_sat) - E_SNM'(rho_sat)]
            """
            # we compute E_XNM' via finite differences
            # then by a smoothness assumption, the quantiles for E_XNM' can be
            # approximated by finite differencing the quantiles for E_XNM,
            # which we already have
            if verbose:
                print("[Start Slope Parameter Evaluations]")

            E_pnm_prime_qtiles = (
                E_pnm_sat_plus_qtiles - E_pnm_sat_minus_qtiles
            ) / (2 * finite_diff_delta_rho)

            E_snm_prime_qtiles = (
                E_snm_sat_plus_qtiles - E_snm_sat_minus_qtiles
            ) / (2 * finite_diff_delta_rho)

            # sample each
            rng, rkey, pnmkey, snmkey = jax.random.split(rng, 4)

            rho_sat_samples = sample_from_quantiles(
                distribution_qtiles,
                rho_sat_qtiles,
                num_mc_samples,
                rkey,
                ignore_tails=ignore_tails,
            )
            E_pnm_prime_samples = sample_from_quantiles(
                distribution_qtiles,
                E_pnm_prime_qtiles,
                num_mc_samples,
                pnmkey,
                ignore_tails=ignore_tails,
            )
            E_snm_prime_samples = sample_from_quantiles(
                distribution_qtiles,
                E_snm_prime_qtiles,
                num_mc_samples,
                snmkey,
                ignore_tails=ignore_tails,
            )

            L_samples = (
                3
                * rho_sat_samples
                * (E_pnm_prime_samples - E_snm_prime_samples)
            )

            L_median, L_confidence_intervals = (
                get_median_and_confidence_intervals(L_samples, alpha)
            )

            if verbose:
                print("[End Slope Parameter Evaluations]")

        if incompressibility:
            r"""
            K = 9 rho_sat^2 [E_SNM''(rho_sat)]
            """
            # we compute E_XNM'' via finite differences
            # then by a smoothness assumption, the quantiles for E_XNM'' can be
            # approximated by finite differencing the quantiles for E_XNM,
            # which we already have
            if verbose:
                print("[Start Incompressibility Evaluations]")

            E_snm_pp_qtiles = (
                E_snm_sat_plus_qtiles
                - 2 * E_snm_sat_qtiles
                + E_snm_sat_minus_qtiles
            ) / (finite_diff_delta_rho**2)

            # sample each
            rkey, snmkey = jax.random.split(rng, 2)
            rho_sat_samples = sample_from_quantiles(
                distribution_qtiles,
                rho_sat_qtiles,
                num_mc_samples,
                rkey,
                ignore_tails=ignore_tails,
            )
            E_snm_pp_samples = sample_from_quantiles(
                distribution_qtiles,
                E_snm_pp_qtiles,
                num_mc_samples,
                snmkey,
                ignore_tails=ignore_tails,
            )
            K_samples = 9 * rho_sat_samples**2 * E_snm_pp_samples
            K_median, K_confidence_intervals = (
                get_median_and_confidence_intervals(K_samples, alpha)
            )
            if verbose:
                print("[End Incompressibility Evaluations]")

        # insert nans to original batch shape for samples where no saturation
        # point was found, so the returned arrays are all the same shape and in
        # the same order as the original batch

        # only rho and E_sat have symmetric intervals

        rho_sat_final = np.full(valid_indices.shape, np.nan)
        rho_sat_final = rho_sat_final.at[valid_indices].set(rho_sat)
        rho_sat_ci_final = np.stack(
            [
                rho_sat_final[:, None] - drho_sats_alpha,
                rho_sat_final[:, None] + drho_sats_alpha,
            ],
            axis=-1,
        )
        E_sat_final = np.full(valid_indices.shape, np.nan)
        E_sat_final = E_sat_final.at[valid_indices].set(E_snm_sat)
        E_sat_ci_final = np.stack(
            [
                E_sat_final[:, None] - dE_sats_alpha,
                E_sat_final[:, None] + dE_sats_alpha,
            ],
            axis=-1,
        )

        if multiple_chiral_orders:
            # break out the chi dimension in the final outputs by reshaping to
            # [chi batch, ...]
            rho_sat_final = rho_sat_final.reshape(num_chiral_orders, -1)
            E_sat_final = E_sat_final.reshape(num_chiral_orders, -1)
            rho_sat_ci_final = rho_sat_ci_final.reshape(
                num_chiral_orders, -1, rho_sat_ci_final.shape[~1], 2
            )
            E_sat_ci_final = E_sat_ci_final.reshape(
                num_chiral_orders, -1, E_sat_ci_final.shape[~1], 2
            )

            # for rho and drho, the chi dimension is just a repeat of the same
            # values since they only depend on the saturation point search
            # which is the same for all chi values, so we can just take the
            # first chi slice and assume it's the same for all chi values,
            # which it should be by construction
            rho_sat_final = rho_sat_final[0]
            rho_sat_ci_final = rho_sat_ci_final[0]

        if symmetry_energy:
            S_final = np.full(valid_indices.shape, np.nan)
            S_final = S_final.at[valid_indices].set(S_median)
            S_ci_final = np.full(
                (valid_indices.shape[0], alpha.size, 2), np.nan
            )
            S_ci_final = S_ci_final.at[valid_indices, :, :].set(
                S_confidence_intervals
            )

            if multiple_chiral_orders:
                S_final = S_final.reshape(num_chiral_orders, -1)
                S_ci_final = S_ci_final.reshape(
                    num_chiral_orders, -1, S_ci_final.shape[~1], 2
                )

        else:
            S_final = None
            S_ci_final = None

        if slope_parameter:
            L_final = np.full(valid_indices.shape, np.nan)
            L_final = L_final.at[valid_indices].set(L_median)
            L_ci_final = np.full(
                (valid_indices.shape[0], alpha.size, 2), np.nan
            )
            L_ci_final = L_ci_final.at[valid_indices, :, :].set(
                L_confidence_intervals
            )
            if multiple_chiral_orders:
                L_final = L_final.reshape(num_chiral_orders, -1)
                L_ci_final = L_ci_final.reshape(
                    num_chiral_orders, -1, L_ci_final.shape[~1], 2
                )
        else:
            L_final = None
            L_ci_final = None

        if incompressibility:
            K_final = np.full(valid_indices.shape, np.nan)
            K_final = K_final.at[valid_indices].set(K_median)
            K_ci_final = np.full(
                (valid_indices.shape[0], alpha.size, 2), np.nan
            )
            K_ci_final = K_ci_final.at[valid_indices, :, :].set(
                K_confidence_intervals
            )
            if multiple_chiral_orders:
                K_final = K_final.reshape(num_chiral_orders, -1)
                K_ci_final = K_ci_final.reshape(
                    num_chiral_orders, -1, K_ci_final.shape[~1], 2
                )
        else:
            K_final = None
            K_ci_final = None

        return (
            rho_sat_final,
            E_sat_final,
            S_final,
            L_final,
            K_final,
            rho_sat_ci_final,
            E_sat_ci_final,
            S_ci_final,
            L_ci_final,
            K_ci_final,
        )

    @jaxtyped(typechecker=beartype)
    def get_saturation_point(
        self,
        cD: Real[Array, "batch"] | onp.ndarray | float,
        cE: Real[Array, "batch"] | onp.ndarray | float,
        D2: Real[Array, "batch"] | onp.ndarray | float,
        F2: Real[Array, "batch"] | onp.ndarray | float,
        chiral_order: (
            Integer[Array, "chi"]
            | int
            | Real[Array, "chi"]
            | onp.ndarray
            | float
        ),
        numSPS: (
            Integer[Array, "batch"]
            | int
            | Real[Array, "batch"]
            | onp.ndarray
            | float
        ),
        s: Real[Array, "batch"] | onp.ndarray | float = np.inf,
        proton_frac: Real[Array, "batch"] | onp.ndarray | float = 0.5,
        chiral_order_for_search: int | float | None = None,
        multiple_chiral_orders: bool = False,
        rho_lim: Tuple[float, float] = (0.10, 0.22),
        num_rho_coarse: int = 10,
        num_rho_fine: int = 100,
        finite_diff_delta_rho: float = 0.001,
        alpha: Real[Array, "alpha"] | onp.ndarray | float = 1 - 0.682689492137,
        max_batch_size: int = 16,
        avoid_recompilation: bool = False,
        verbose: bool = False,
        return_finite_diff_samples: bool = False,
        return_parameters: bool = False,
    ) -> (
        Tuple[
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Tuple[
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
            ],
        ]
        | Tuple[
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Tuple[
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
            ],
            # optional return parameters
            Tuple[
                Real[Array, "batch"],  # cD
                Real[Array, "batch"],  # cE
                Real[Array, "batch"],  # D2
                Real[Array, "batch"],  # F2
                Real[Array, "batch"],  # chiral_order
                Real[Array, "batch"],  # numSPS
                Real[Array, "batch"],  # s
                Real[Array, "batch"],  # proton_frac
            ],
        ]
        | Tuple[
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Tuple[
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
            ],
            # optional return finite diff samples
            Tuple[
                Real[Array, "batch"] | Real[Array, "chi batch"],
                Real[Array, "batch"] | Real[Array, "chi batch"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
            ],
        ]
        | Tuple[
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Real[Array, "batch"] | Real[Array, "chi batch"],
            Tuple[
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
            ],
            # optional return finite diff samples
            Tuple[
                Real[Array, "batch"] | Real[Array, "chi batch"],
                Real[Array, "batch"] | Real[Array, "chi batch"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
                Real[Array, "batch alpha"] | Real[Array, "chi batch alpha"],
            ],
            # optional return parameters
            Tuple[
                Real[Array, "batch"] | Real[Array, "chi batch"],  # cD
                Real[Array, "batch"] | Real[Array, "chi batch"],  # cE
                Real[Array, "batch"] | Real[Array, "chi batch"],  # D2
                Real[Array, "batch"] | Real[Array, "chi batch"],  # F2
                Real[Array, "batch"]
                | Real[Array, "chi batch"],  # chiral_order
                Real[Array, "batch"] | Real[Array, "chi batch"],  # numSPS
                Real[Array, "batch"] | Real[Array, "chi batch"],  # s
                Real[Array, "batch"] | Real[Array, "chi batch"],  # proton_frac
            ],
        ]
    ):
        r"""
        Compute the saturation point and its confidence intervals over a batch
        of parameter sets, using the method described in the class docstring.
        Can specify multiple alpha values for the confidence intervals, which
        will return all confidence intervals in a single call.

        Parameters
        ----------
        cD, cE, D2, F2, chiral_order, numSPS, s, proton_frac
            The parameters to compute the saturation point for. Can be either
            scalars or 1-dim arrays of shape (batch,). If a scalar is provided,
            it will be broadcast to all batch elements.
        rho_lim
            The inclusive limits of the coarse search over rho. Since any
            minima found on the boundaries are discarded, the actual minimum
            and maximum returned saturation points will be rho_lim[0] +
            drho_coarse and rho_lim[1] - drho_coarse, where drho_coarse is
            (rho_lim[1] - rho_lim[0]) / (num_rho_coarse - 1)
        num_rho_coarse
            The number of rho points to search over in the coarse search. All
            parameter sets will be evaluated at the same rho points in the
            coarse search. The values of the search will be
            np.linspace(rho_lim[0], rho_lim[1], num_rho_coarse)
        num_rho_fine
            The number of rho points to search over in the fine search. Only
            parameter sets with a "valid" minima found in the coarse search
            (i.e. minima that are not on the boundaries of the coarse search)
            will be evaluated in the fine search. Each parameter set will only
            be evaluated around its own coarse minimum, at rho values linearly
            spaced between rho_sat_coarse - drho_coarse and rho_sat_coarse +
            drho_coarse, where rho_sat_coarse is the minimum found for that
            parameter set in the coarse search, and drho_coarse is the spacing
            between rho values in the coarse search.
        finite_diff_delta_rho
            Step size in rho to use for finite differences.
        alpha
            The miscoverage level(s) to use for the confidence intervals. Can
            be either a scalar or an array of shape (alpha,).
        max_batch_size
            The maximum batch size to use when evaluating the model. Naively,
            each parameter set and rho value is evaluated either all at once or
            independently. This parameter allows for a middle ground where up
            to max_batch_size evaluations are done at once. Larger values use
            more memory but can be faster (to a point).
        avoid_recompilation
            If True, the method will attempt to avoid recompiling the model
            when this method is called multiple times with the same shapes of
            inputs. This is necessary since the fine search evaluates a
            different number of parameter sets depending on how many valid
            minima are found in the coarse search.
        verbose
            If True, print evaluation progress and statistics about the
            searches.
        return_finite_diff_samples
            If True, will also return the saturation point samples used to
            compute the finite differences, which can be useful for computing
            other properties at the saturation point without re-evaluating the
            model.

        Returns
        -------
        rho_sat
            [batch] array of saturation point densities. Will be np.nan for any
            parameter sets where a valid saturation point could not be found.
        E_sat
            [batch] array of ground state energies at the saturation point.
            Will be np.nan for any parameter sets where a valid saturation
            point could not be found.
        (d_rho_sats, dE_sats)
            Tuple of two [batch, alpha] arrays of half-interval widths for the
            confidence intervals of rho_sat and E_sat, respectively. Will be
            np.nan for any parameter sets where a valid saturation point could
            not be found. array[:, i] corresponds to the confidence intervals
            computed with alpha[i].
        (E_sat_minus, E_sat_plus, dE_sat_minus, dE_sat_plus)
            Tuple of four [batch, alpha] arrays of the rho_sat -/+
            finite_diff_delta_rho samples of E_sat and the half interval
            widths. Only returned if return_finite_diff_samples is True. Will
            be np.nan for any parameter sets where a valid saturation point
            could not be found.
        """

        if chiral_order_for_search is None:
            print(
                "No chiral_order_for_search provided, defaulting to N3LO (3.0)"
            )
            chiral_order_for_search = 3.0

        # make sure chiral_order contains chiral_order_for_search
        chiral_order_for_search_included = True
        if np.isscalar(chiral_order):
            if chiral_order != chiral_order_for_search:
                raise ValueError(
                    "chiral_order_for_search must be equal to chiral_order if"
                    " chiral_order is a scalar"
                )
            chiral_order = np.array([chiral_order])
        elif chiral_order_for_search not in chiral_order:
            chiral_order = np.concatenate(
                [chiral_order, np.array([chiral_order_for_search])]
            )
            chiral_order_for_search_included = False

        chiral_order_for_search_mask = chiral_order == chiral_order_for_search

        if np.sum(chiral_order_for_search_mask) != 1:
            raise ValueError(
                "chiral_order must contain exactly one instance of"
                " chiral_order_for_search"
            )

        num_chi = chiral_order.shape[0] if not np.isscalar(chiral_order) else 1
        if not multiple_chiral_orders and num_chi > 1:
            raise ValueError(
                "If multiple_chiral_orders is False, then"
                " chiral_order must be a scalar or have only one element"
            )

        if verbose:
            # compute the drho for coarse and fine
            drho_coarse = (rho_lim[1] - rho_lim[0]) / (num_rho_coarse - 1)
            drho_fine = (2 * drho_coarse) / (num_rho_fine - 1)
            print("[Start Saturation Point Search]")
            print(
                f"Coarse search: {num_rho_coarse} points from {rho_lim[0]} to"
                f" {rho_lim[1]}, drho = {drho_coarse:.4E}"
            )
            print(
                f"Fine search: {num_rho_fine} points from rho_sat -"
                f" {drho_coarse:.6E} to rho_sat + {drho_coarse:.6E}, drho ="
                f" {drho_fine:.6E}"
            )

        # search over all rho, coarsely
        rho_coarse = np.linspace(rho_lim[0], rho_lim[1], num_rho_coarse)
        drho_coarse = rho_coarse[1] - rho_coarse[0]

        X_coarse, (
            cD,
            cE,
            D2,
            F2,
            chiral_order_for_search,
            numSPS,
            s,
            proton_frac,
            _,
        ) = self._broadcast_and_format_inputs(
            cD,
            cE,
            D2,
            F2,
            chiral_order_for_search,
            numSPS,
            s,
            proton_frac,
            rho_coarse,
            broadcast_rho=True,
            broadcast_chi=False,
        )
        rho_coarse = X_coarse["rho"]

        batch_size = cD.shape[0]

        # scale and evaluate
        X_coarse_scaled = self.xscaler.transform(X_coarse)
        Y_coarse_scaled = self.conformal_model.model(
            X_coarse_scaled,
            max_batch_size=max_batch_size,
            avoid_recompilation=avoid_recompilation,
            verbose=verbose,
        )
        Y_coarse = self.yscaler.inverse_transform(Y_coarse_scaled)[
            :, 0
        ].reshape(-1, num_rho_coarse)
        # Y_coarse is [batch_size, num_rho_coarse]
        # we want to exclude all the samples where the minimum Y is on the
        # boundaries of rho
        min_indices = np.argmin(Y_coarse, axis=1)
        bad_mask = (
            np.isin(min_indices, np.array([0, num_rho_coarse - 1]))
        ) | np.isnan(Y_coarse).any(axis=1)
        # we save these indices to return NaN at later
        num_good_coarse = np.sum(~bad_mask)

        # now we can get the saturation points for the good indices
        cD_good = cD[~bad_mask]
        cE_good = cE[~bad_mask]
        D2_good = D2[~bad_mask]
        F2_good = F2[~bad_mask]
        chiral_order_for_search_good = chiral_order_for_search[~bad_mask]
        numSPS_good = numSPS[~bad_mask]
        s_good = s[~bad_mask]
        proton_frac_good = proton_frac[~bad_mask]

        if verbose:
            print(
                f"Found {num_good_coarse} good samples out of {batch_size}"
                f" total samples ({num_good_coarse / batch_size:.2%})"
            )

        # now we can search over all rho, finely, for the good indices only
        # each sample will search num_rho_fine points between rho_sat -
        # drho_coarse and rho_sat + drho_coarse, where
        # rho_sat is the minimum point found in the coarse search
        # before flattening rho_fine[i, j] is the jth rho value for the ith
        # good sample
        # it is then flattened to be (num_good_coarse * num_rho_fine, 1) to be
        # fed into the model so that rho_fine[i * num_rho_fine + j] is the jth
        # rho value for the ith good sample, to match the corresponding
        # cD_good[i], cE_good[i], etc.
        rho_sat_coarse = rho_coarse[min_indices[~bad_mask]].reshape(-1, 1)
        rho_fine = np.linspace(
            rho_sat_coarse - drho_coarse,
            rho_sat_coarse + drho_coarse,
            num_rho_fine,
        ).T.reshape(-1, 1)

        X_fine, (
            cD_good,
            cE_good,
            D2_good,
            F2_good,
            chiral_order_for_search_good,
            numSPS_good,
            s_good,
            proton_frac_good,
            _,
        ) = self._broadcast_and_format_inputs(
            cD_good,
            cE_good,
            D2_good,
            F2_good,
            chiral_order_for_search_good,
            numSPS_good,
            s_good,
            proton_frac_good,
            rho_fine,
            broadcast_rho=False,
            broadcast_chi=False,
        )

        def allnan():
            final_prop_size = batch_size * (
                num_chi if multiple_chiral_orders else 1
            )
            rho_sat_final = np.full((batch_size,), np.nan)
            E_sat_final = np.full((final_prop_size,), np.nan)
            num_alphas = (
                1
                if np.isscalar(alpha) or alpha.shape == () or alpha.size == 1
                else alpha.shape[0]
            )
            d_rho_sats_final = np.full((batch_size, num_alphas), np.nan)
            dE_sats_final = np.full((final_prop_size, num_alphas), np.nan)

            if multiple_chiral_orders:
                E_sat_final = E_sat_final.reshape(num_chi, -1)
                dE_sats_final = dE_sats_final.reshape(num_chi, -1, num_alphas)

            return_tuple = (
                rho_sat_final,
                E_sat_final,
                (d_rho_sats_final, dE_sats_final),
            )

            if return_finite_diff_samples:
                E_sat_minus_final = np.full((final_prop_size,), np.nan)
                E_sat_plus_final = np.full((final_prop_size,), np.nan)
                dE_sat_minus_final = np.full(
                    (final_prop_size, num_alphas), np.nan
                )
                dE_sat_plus_final = np.full(
                    (final_prop_size, num_alphas), np.nan
                )

                if multiple_chiral_orders:
                    E_sat_minus_final = E_sat_minus_final.reshape(num_chi, -1)
                    E_sat_plus_final = E_sat_plus_final.reshape(num_chi, -1)
                    dE_sat_minus_final = dE_sat_minus_final.reshape(
                        num_chi, -1, num_alphas
                    )
                    dE_sat_plus_final = dE_sat_plus_final.reshape(
                        num_chi, -1, num_alphas
                    )

                return_tuple = (
                    *return_tuple,
                    (
                        E_sat_minus_final,
                        E_sat_plus_final,
                        dE_sat_minus_final,
                        dE_sat_plus_final,
                    ),
                )

            if return_parameters:
                cD_final = np.full((final_prop_size,), np.nan)
                cE_final = np.full((final_prop_size,), np.nan)
                D2_final = np.full((final_prop_size,), np.nan)
                F2_final = np.full((final_prop_size,), np.nan)
                chiral_order_final = np.full((final_prop_size,), np.nan)
                numSPS_final = np.full((final_prop_size,), np.nan)
                s_final = np.full((final_prop_size,), np.nan)
                proton_frac_final = np.full((final_prop_size,), np.nan)

                if multiple_chiral_orders:
                    cD_final = cD_final.reshape(num_chi, -1)
                    cE_final = cE_final.reshape(num_chi, -1)
                    D2_final = D2_final.reshape(num_chi, -1)
                    F2_final = F2_final.reshape(num_chi, -1)
                    chiral_order_final = chiral_order_final.reshape(
                        num_chi, -1
                    )
                    numSPS_final = numSPS_final.reshape(num_chi, -1)
                    s_final = s_final.reshape(num_chi, -1)
                    proton_frac_final = proton_frac_final.reshape(num_chi, -1)

                return_tuple = (
                    *return_tuple,
                    (
                        cD_final,
                        cE_final,
                        D2_final,
                        F2_final,
                        chiral_order_final,
                        numSPS_final,
                        s_final,
                        proton_frac_final,
                    ),
                )
            return return_tuple

        if X_fine is None:
            # if there are no good samples from the coarse search, just return
            # arrays of NaN
            return allnan()

        # scale and evaluate
        X_fine_scaled = self.xscaler.transform(X_fine)
        Y_fine_scaled = self.conformal_model.model(
            X_fine_scaled,
            max_batch_size=max_batch_size,
            avoid_recompilation=avoid_recompilation,
            verbose=verbose,
        )
        Y_fine = self.yscaler.inverse_transform(Y_fine_scaled)[:, 0].reshape(
            -1, num_rho_fine
        )
        # Y_fine is [good_batch_size, num_rho_fine]
        min_indices_fine = np.argmin(Y_fine, axis=1)
        # again we want to exclude any samples where the minimum is on the
        # boundary of rho, or where Y is nan anywhere
        bad_fine_mask = np.isin(
            min_indices_fine, np.array([0, num_rho_fine - 1])
        ) | np.isnan(Y_fine).any(axis=1)
        # save to return NaN at later
        num_good_fine = np.sum(~bad_fine_mask)

        if verbose:
            print(
                f"Found {num_good_fine} good samples out of"
                f" {num_good_coarse} good samples from coarse search"
                f" ({num_good_fine / num_good_coarse:.2%})"
            )

        # now we can get the saturation points for the good indices only
        rho_sat = rho_fine.reshape(num_good_coarse, num_rho_fine)[
            np.arange(num_good_coarse), min_indices_fine
        ].reshape(-1, 1)
        # we need to insert NaN for any of the bad indices
        rho_sat_good = rho_sat[~bad_fine_mask].reshape(-1, 1)

        # now we get the confidence intervals for E_sats, only for the good
        # indices, and on either side of the saturation point
        cD_good_fine = cD_good[~bad_fine_mask]
        cE_good_fine = cE_good[~bad_fine_mask]
        D2_good_fine = D2_good[~bad_fine_mask]
        F2_good_fine = F2_good[~bad_fine_mask]
        chiral_order_for_search_good_fine = chiral_order_for_search_good[
            ~bad_fine_mask
        ]
        numSPS_good_fine = numSPS_good[~bad_fine_mask]
        s_good_fine = s_good[~bad_fine_mask]
        proton_frac_good_fine = proton_frac_good[~bad_fine_mask]

        rho_final = np.concatenate(
            [
                rho_sat_good - finite_diff_delta_rho,
                rho_sat_good,
                rho_sat_good + finite_diff_delta_rho,
            ],
            axis=1,
        ).reshape(-1, 1)

        X_final, (_, _, _, _, chiral_order_good_fine, _, _, _, _) = (
            self._broadcast_and_format_inputs(
                cD_good_fine,
                cE_good_fine,
                D2_good_fine,
                F2_good_fine,
                (
                    chiral_order_for_search_good_fine
                    if not multiple_chiral_orders
                    else chiral_order
                ),
                numSPS_good_fine,
                s_good_fine,
                proton_frac_good_fine,
                rho_final,
                broadcast_rho=False,
                broadcast_chi=multiple_chiral_orders,
            )
        )
        if multiple_chiral_orders:
            # all params need to be repeated to match the size of
            # chiral_order_good_fine
            cD_good_fine = np.repeat(cD_good_fine, num_chi, axis=0)
            cE_good_fine = np.repeat(cE_good_fine, num_chi, axis=0)
            D2_good_fine = np.repeat(D2_good_fine, num_chi, axis=0)
            F2_good_fine = np.repeat(F2_good_fine, num_chi, axis=0)
            numSPS_good_fine = np.repeat(numSPS_good_fine, num_chi, axis=0)
            s_good_fine = np.repeat(s_good_fine, num_chi, axis=0)
            proton_frac_good_fine = np.repeat(
                proton_frac_good_fine, num_chi, axis=0
            )

        else:
            chiral_order_good_fine = chiral_order_for_search_good_fine

        if X_final is None:
            return allnan()

        X_final_scaled = self.xscaler.transform(X_final)
        Y_final_scaled, Y_final_interval_scaled = self.conformal_model(
            X_final_scaled,
            alpha=alpha,
            max_batch_size=max_batch_size,
            avoid_recompilation=avoid_recompilation,
            verbose=verbose,
        )
        if np.isscalar(alpha) or alpha.shape == () or alpha.size == 1:
            Y_final_interval_scaled = [Y_final_interval_scaled]

        Y = self.yscaler.inverse_transform(Y_final_scaled)[:, 0].reshape(-1, 3)

        Y_lows = []
        for low_sc, _ in Y_final_interval_scaled:
            Y_lows.append(
                self.yscaler.inverse_transform(low_sc)[:, 0].reshape(-1, 3)
            )

        # half interval for each alpha
        dYs = []
        for low in Y_lows:
            dYs.append(Y - low)

        # propagate uncertainty in E_sat to uncertainty in rho_sat by using the
        # minimum condition equation
        #
        # Y'(rho_sat) = 0 -> Delta(Y(rho_sat))'/Y''(rho_sat) = Delta(rho_sat)
        #
        # and we approximate the derivatives with finite differences, using the
        # points at rho_sat - finite_diff_delta_rho, rho_sat, and rho_sat +
        # finite_diff_delta_rho
        Y_minus = Y[:, 0]
        Y_sat = Y[:, 1]
        Y_plus = Y[:, 2]
        dYs_minus = [dY[:, 0] for dY in dYs]
        dYs_sat = [dY[:, 1] for dY in dYs]
        dYs_plus = [dY[:, 2] for dY in dYs]

        # for the calculation of d_rho_sat, we only want information from
        # chiral_order_for_search
        Y_plus_search = Y_plus.reshape(num_chi, -1)[
            chiral_order_for_search_mask
        ].ravel()
        Y_minus_search = Y_minus.reshape(num_chi, -1)[
            chiral_order_for_search_mask
        ].ravel()
        Y_sat_search = Y_sat.reshape(num_chi, -1)[
            chiral_order_for_search_mask
        ].ravel()
        dYs_plus_search = [
            dY_plus.reshape(num_chi, -1)[chiral_order_for_search_mask].ravel()
            for dY_plus in dYs_plus
        ]
        dYs_minus_search = [
            dY_minus.reshape(num_chi, -1)[chiral_order_for_search_mask].ravel()
            for dY_minus in dYs_minus
        ]

        # 2nd derivative of Y at rho_sat, using central finite difference
        Y_pp = np.abs(Y_plus_search - 2 * Y_sat_search + Y_minus_search) / (
            finite_diff_delta_rho**2
        )
        # 1st derivative of dY at rho_sat, using central finite difference
        dYs_p = [
            np.abs(dY_plus_search - dY_minus_search)
            / (2 * finite_diff_delta_rho)
            for dY_plus_search, dY_minus_search in zip(
                dYs_plus_search, dYs_minus_search
            )
        ]
        # now we can get the uncertainty in rho_sat
        d_rho_sats = [dY_p / Y_pp for dY_p in dYs_p]

        # if chiral_order_for_search wasn't included originally, discard its
        # results now
        if not chiral_order_for_search_included:
            Y_plus = Y_plus.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            Y_minus = Y_minus.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            Y_sat = Y_sat.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            dYs_plus = [
                dY_plus.reshape(num_chi, -1)[
                    ~chiral_order_for_search_mask
                ].ravel()
                for dY_plus in dYs_plus
            ]
            dYs_minus = [
                dY_minus.reshape(num_chi, -1)[
                    ~chiral_order_for_search_mask
                ].ravel()
                for dY_minus in dYs_minus
            ]
            dYs_sat = [
                dY_sat.reshape(num_chi, -1)[
                    ~chiral_order_for_search_mask
                ].ravel()
                for dY_sat in dYs_sat
            ]
            cD_good_fine = cD_good_fine.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            cE_good_fine = cE_good_fine.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            D2_good_fine = D2_good_fine.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            F2_good_fine = F2_good_fine.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            numSPS_good_fine = numSPS_good_fine.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            s_good_fine = s_good_fine.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            proton_frac_good_fine = proton_frac_good_fine.reshape(num_chi, -1)[
                ~chiral_order_for_search_mask
            ].ravel()
            chiral_order_good_fine = chiral_order_good_fine.reshape(
                num_chi, -1
            )[~chiral_order_for_search_mask].ravel()
            num_chi -= 1

        # now the results are
        # rho_sat, d_rho_sats, E_sat, dE_sats, with np.nan where no saturation
        # point was found
        # we assemble these backward
        rho_sat_fine = np.where(
            bad_fine_mask.ravel(), np.nan, rho_sat_good.ravel()
        )
        d_rho_sats_fine = [
            np.where(~bad_fine_mask.ravel(), d_rho_sat.ravel(), np.nan)
            for d_rho_sat in d_rho_sats
        ]

        fine_prop_mask = ~bad_fine_mask.ravel()
        if multiple_chiral_orders:
            fine_prop_mask = np.tile(fine_prop_mask, num_chi)

        E_sat_fine = np.where(fine_prop_mask, Y_sat.ravel(), np.nan)
        dE_sats_fine = [
            np.where(fine_prop_mask, dY_sat.ravel(), np.nan)
            for dY_sat in dYs_sat
        ]

        if return_finite_diff_samples:
            E_sat_minus = np.where(fine_prop_mask, Y_minus.ravel(), np.nan)
            E_sat_plus = np.where(fine_prop_mask, Y_plus.ravel(), np.nan)
            dE_sat_minus = []
            dE_sat_plus = []
            for dY_minus, dY_plus in zip(dYs_minus, dYs_plus):
                dE_sat_minus.append(
                    np.where(fine_prop_mask, dY_minus.ravel(), np.nan)
                )
                dE_sat_plus.append(
                    np.where(fine_prop_mask, dY_plus.ravel(), np.nan)
                )

        rho_sat_final = np.full((batch_size,), np.nan)
        d_rho_sats_final = [np.full((batch_size,), np.nan) for _ in d_rho_sats]

        final_prop_size = batch_size * (
            num_chi if multiple_chiral_orders else 1
        )

        E_sat_final = np.full((final_prop_size,), np.nan)
        dE_sats_final = [
            np.full((final_prop_size,), np.nan) for _ in dE_sats_fine
        ]
        rho_sat_final = rho_sat_final.at[~bad_mask].set(rho_sat_fine)
        for i in range(len(d_rho_sats_final)):
            d_rho_sats_final[i] = (
                d_rho_sats_final[i].at[~bad_mask].set(d_rho_sats_fine[i])
            )

        final_prop_mask = ~bad_mask.ravel()
        if multiple_chiral_orders:
            final_prop_mask = np.tile(final_prop_mask, num_chi)

        E_sat_final = E_sat_final.at[final_prop_mask].set(E_sat_fine)
        for i in range(len(dE_sats_final)):
            dE_sats_final[i] = (
                dE_sats_final[i].at[final_prop_mask].set(dE_sats_fine[i])
            )

        if return_finite_diff_samples:
            E_sat_minus_final = np.full((final_prop_size,), np.nan)
            E_sat_plus_final = np.full((final_prop_size,), np.nan)
            dE_sat_minus_final = [
                np.full((final_prop_size,), np.nan) for _ in dYs_minus
            ]
            dE_sat_plus_final = [
                np.full((final_prop_size,), np.nan) for _ in dYs_plus
            ]
            E_sat_minus_final = E_sat_minus_final.at[final_prop_mask].set(
                E_sat_minus
            )
            E_sat_plus_final = E_sat_plus_final.at[final_prop_mask].set(
                E_sat_plus
            )
            for i in range(len(dE_sat_minus_final)):
                dE_sat_minus_final[i] = (
                    dE_sat_minus_final[i].at[final_prop_mask].set(dYs_minus[i])
                )
                dE_sat_plus_final[i] = (
                    dE_sat_plus_final[i].at[final_prop_mask].set(dYs_plus[i])
                )

        # convert to arrays
        d_rho_sats_final = np.stack(d_rho_sats_final, axis=1)  # [batch, alpha]
        dE_sats_final = np.stack(dE_sats_final, axis=1)  # [batch, alpha]

        num_alphas = (
            1
            if np.isscalar(alpha) or alpha.shape == () or alpha.size == 1
            else alpha.shape[0]
        )

        if multiple_chiral_orders:
            E_sat_final = E_sat_final.reshape(num_chi, -1)
            dE_sats_final = dE_sats_final.reshape(num_chi, -1, num_alphas)

        return_tuple = (
            rho_sat_final,
            E_sat_final,
            (d_rho_sats_final, dE_sats_final),
        )

        if return_finite_diff_samples:
            dE_sat_minus_final = np.stack(
                dE_sat_minus_final, axis=1
            )  # [batch, alpha]
            dE_sat_plus_final = np.stack(
                dE_sat_plus_final, axis=1
            )  # [batch, alpha]

            if multiple_chiral_orders:
                E_sat_minus_final = E_sat_minus_final.reshape(num_chi, -1)
                E_sat_plus_final = E_sat_plus_final.reshape(num_chi, -1)
                dE_sat_minus_final = dE_sat_minus_final.reshape(
                    num_chi, -1, num_alphas
                )
                dE_sat_plus_final = dE_sat_plus_final.reshape(
                    num_chi, -1, num_alphas
                )

            return_tuple = (
                *return_tuple,
                (
                    E_sat_minus_final,
                    E_sat_plus_final,
                    dE_sat_minus_final,
                    dE_sat_plus_final,
                ),
            )

        if return_parameters:
            cD_final = np.full((final_prop_size,), np.nan)
            cE_final = np.full((final_prop_size,), np.nan)
            D2_final = np.full((final_prop_size,), np.nan)
            F2_final = np.full((final_prop_size,), np.nan)
            chiral_order_final = np.full((final_prop_size,), np.nan)
            numSPS_final = np.full((final_prop_size,), np.nan)
            s_final = np.full((final_prop_size,), np.nan)
            proton_frac_final = np.full((final_prop_size,), np.nan)

            # squeeze the good fine parameters to be 1d arrays
            cD_good_fine = cD_good_fine.reshape(-1)
            cE_good_fine = cE_good_fine.reshape(-1)
            D2_good_fine = D2_good_fine.reshape(-1)
            F2_good_fine = F2_good_fine.reshape(-1)
            chiral_order_good_fine = chiral_order_good_fine.reshape(-1)
            numSPS_good_fine = numSPS_good_fine.reshape(-1)
            s_good_fine = s_good_fine.reshape(-1)
            proton_frac_good_fine = proton_frac_good_fine.reshape(-1)

            cD_final = cD_final.at[final_prop_mask].set(
                cD_good_fine[fine_prop_mask]
            )
            cE_final = cE_final.at[final_prop_mask].set(
                cE_good_fine[fine_prop_mask]
            )
            D2_final = D2_final.at[final_prop_mask].set(
                D2_good_fine[fine_prop_mask]
            )
            F2_final = F2_final.at[final_prop_mask].set(
                F2_good_fine[fine_prop_mask]
            )
            chiral_order_final = chiral_order_final.at[final_prop_mask].set(
                chiral_order_good_fine[fine_prop_mask]
            )
            numSPS_final = numSPS_final.at[final_prop_mask].set(
                numSPS_good_fine[fine_prop_mask]
            )
            s_final = s_final.at[final_prop_mask].set(
                s_good_fine[fine_prop_mask]
            )
            proton_frac_final = proton_frac_final.at[final_prop_mask].set(
                proton_frac_good_fine[fine_prop_mask]
            )

            if multiple_chiral_orders:
                cD_final = cD_final.reshape(num_chi, -1)
                cE_final = cE_final.reshape(num_chi, -1)
                D2_final = D2_final.reshape(num_chi, -1)
                F2_final = F2_final.reshape(num_chi, -1)
                chiral_order_final = chiral_order_final.reshape(num_chi, -1)
                numSPS_final = numSPS_final.reshape(num_chi, -1)
                s_final = s_final.reshape(num_chi, -1)
                proton_frac_final = proton_frac_final.reshape(num_chi, -1)

            return_tuple = (
                *return_tuple,
                (
                    cD_final,
                    cE_final,
                    D2_final,
                    F2_final,
                    chiral_order_final,
                    numSPS_final,
                    s_final,
                    proton_frac_final,
                ),
            )

        if verbose:
            print("[End Saturation Point Search]")

        return return_tuple

    def get_pressure(
        self,
        cD: Real[Array, "batch"] | onp.ndarray | float,
        cE: Real[Array, "batch"] | onp.ndarray | float,
        D2: Real[Array, "batch"] | onp.ndarray | float,
        F2: Real[Array, "batch"] | onp.ndarray | float,
        chiral_order: (
            Integer[Array, "chi"]
            | int
            | Real[Array, "chi"]
            | onp.ndarray
            | float
        ),
        numSPS: (
            Integer[Array, "batch"]
            | int
            | Real[Array, "batch"]
            | onp.ndarray
            | float
        ),
        s: Real[Array, "batch"] | onp.ndarray | float = np.inf,
        proton_frac: Real[Array, "batch"] | onp.ndarray | float = 0.5,
        rho: Real[Array, "rhobatch"] | onp.ndarray | float = 0.16,
        # if True, all rhos will be used with all parameters, otherwise the
        # batch dimension of rho must match the batch dimension of the other
        # parameters
        broadcast_rho: bool = True,
        # if True, all chiral orders will be used with all parameters,
        # otherwise the batch dimension of chiral_order must match the batch
        # dimension of the other parameters, or be a scalar
        broadcast_chi: bool = False,
        # stepsize for finite differences
        finite_diff_delta_rho: float = 1e-3,
        # CI option
        alpha: Real[Array, "batch"] | onp.ndarray | float = 1 - 0.682689492137,
        # performance options
        max_batch_size: int = 16,
        avoid_recompilation: bool = False,
        verbose: bool = False,
    ) -> (
        Tuple[  # broadcast_rho = False and broadcast_chi = False
            Real[Array, "batch"],  # P
            # lower and upper bounds for CI
            Real[Array, "batch alpha 2"],
        ]
        | Tuple[  # broadcast_rho = True and broadcast_chi = False
            Real[
                Array, "batch rhobatch"
            ],  # P[i, j] is the ith params and jth rho
            # lower and upper bounds for CI
            Real[Array, "batch rhobatch alpha 2"],
        ]
        | Tuple[  # broadcast_rho = False and broadcast_chi = True
            Real[
                Array, "chi batch"
            ],  # P[i, j] is the ith chi and jth params+rho
            # lower and upper bounds for CI
            Real[Array, "chi batch alpha 2"],
        ]
        | Tuple[  # broadcast_rho = True and broadcast_chi = True
            Real[
                Array, "chi batch rhobatch"
            ],  # P[i, j, k] is the ith chi and jth params and kth rho
            # lower and upper bounds for CI
            Real[Array, "chi batch rhobatch alpha 2"],
        ]
    ):
        r"""
        P = rho^2 * d(E/A)/d(rho)

        UQ is propagated through the assumption that u(E) is smooth and
        slowly varying, so

        u(dE/drho) \approx |(d/drho) u(E)|

        that is, we can exchange the uncertainty and derivative operators,

        so we take finite differences in u(E) to get u(dE/drho)
        """
        num_chi = (
            1
            if np.isscalar(chiral_order)
            or chiral_order.shape == ()
            or chiral_order.size == 1
            else chiral_order.shape[0]
        )
        num_rho = (
            1
            if np.isscalar(rho) or rho.shape == () or rho.size == 1
            else rho.shape[0]
        )

        X, (cD, cE, D2, F2, chiral_order, numSPS, s, proton_frac, rho) = (
            self._broadcast_and_format_inputs(
                cD,
                cE,
                D2,
                F2,
                chiral_order,
                numSPS,
                s,
                proton_frac=proton_frac,
                rho=rho,
                broadcast_rho=broadcast_rho,
                broadcast_chi=broadcast_chi,
            )
        )

        # central finite difference points
        rho_minus = rho - finite_diff_delta_rho
        rho_plus = rho + finite_diff_delta_rho

        X_minus, _ = self._broadcast_and_format_inputs(
            cD,
            cE,
            D2,
            F2,
            chiral_order,
            numSPS,
            s,
            proton_frac=proton_frac,
            rho=rho_minus,
            broadcast_rho=False,
            broadcast_chi=False,
        )
        X_plus, _ = self._broadcast_and_format_inputs(
            cD,
            cE,
            D2,
            F2,
            chiral_order,
            numSPS,
            s,
            proton_frac=proton_frac,
            rho=rho_plus,
            broadcast_rho=False,
            broadcast_chi=False,
        )

        X_mp = pmm.tree_util.concatenate([X_minus, X_plus], axis=0)

        X_mp_scaled = self.xscaler.transform(X_mp)

        Y_mp_scaled, Y_mp_interval_scaled = self.conformal_model(
            X_mp_scaled,
            alpha=alpha,
            max_batch_size=max_batch_size,
            avoid_recompilation=avoid_recompilation,
            verbose=verbose,
        )
        if np.isscalar(alpha) or alpha.shape == () or alpha.size == 1:
            Y_mp_interval_scaled = [Y_mp_interval_scaled]

        Y_mp = (
            self.yscaler.inverse_transform(Y_mp_scaled)[:, 0].reshape(2, -1).T
        )
        # get dY_mp by converting intervals to half-widths
        Y_mp_lows = []
        for low_sc, _ in Y_mp_interval_scaled:
            Y_mp_lows.append(
                self.yscaler.inverse_transform(low_sc)[:, 0].reshape(2, -1).T
            )

        # half interval for each alpha
        dY_mp = []
        for low in Y_mp_lows:
            dY_mp.append(Y_mp - low)

        Y_minus = Y_mp[:, 0]
        Y_plus = Y_mp[:, 1]
        dY_minus = [dY[:, 0] for dY in dY_mp]
        dY_plus = [dY[:, 1] for dY in dY_mp]

        # dE/drho
        Y_p = (Y_plus - Y_minus) / (2 * finite_diff_delta_rho)
        dY_p = [
            (dY_plus - dY_minus) / (2 * finite_diff_delta_rho)
            for dY_plus, dY_minus in zip(dY_plus, dY_minus)
        ]

        P = rho[:, 0] ** 2 * Y_p  # (allbatch)
        dP = [rho[:, 0] ** 2 * np.abs(dY_p_i) for dY_p_i in dY_p]
        # convert to intervals
        P_CI_low = np.array([P - dP_i for dP_i in dP]).T  # (allbatch, alpha)
        P_CI_high = np.array([P + dP_i for dP_i in dP]).T
        P_CI = np.stack([P_CI_low, P_CI_high], axis=-1)  # (allbatch, alpha, 2)

        # split out the leading axes according to the broadcast options
        if broadcast_rho and broadcast_chi:
            batch = P.shape[0] // (num_chi * num_rho)
            # P is [chi, batch, rhobatch]
            P = P.reshape(num_chi, batch, num_rho)
            # P_CI is [chi, batch, rhobatch, alpha, 2]
            P_CI = P_CI.reshape(num_chi, batch, num_rho, -1, 2)
        elif broadcast_rho and not broadcast_chi:
            batch = P.shape[0] // num_rho
            # P is [batch, rhobatch]
            P = P.reshape(batch, num_rho)
            # P_CI is [batch, rhobatch, alpha, 2]
            P_CI = P_CI.reshape(batch, num_rho, -1, 2)
        elif not broadcast_rho and broadcast_chi:
            batch = P.shape[0] // num_chi
            # P is [chi, batch]
            P = P.reshape(num_chi, batch)
            # P_CI is [chi, batch, alpha, 2]
            P_CI = P_CI.reshape(num_chi, batch, -1, 2)
        else:
            # P is [batch]
            # P_CI is [batch, alpha, 2]
            pass

        return P, P_CI

    def get_energy_per_particle(
        self,
        cD: Real[Array, "batch"] | onp.ndarray | float,
        cE: Real[Array, "batch"] | onp.ndarray | float,
        D2: Real[Array, "batch"] | onp.ndarray | float,
        F2: Real[Array, "batch"] | onp.ndarray | float,
        chiral_order: (
            Integer[Array, "chi"]
            | int
            | Real[Array, "chi"]
            | onp.ndarray
            | float
        ),
        numSPS: (
            Integer[Array, "batch"]
            | int
            | Real[Array, "batch"]
            | onp.ndarray
            | float
        ),
        s: Real[Array, "batch"] | onp.ndarray | float = np.inf,
        proton_frac: Real[Array, "batch"] | onp.ndarray | float = 0.5,
        rho: Real[Array, "rhobatch"] | onp.ndarray | float = 0.16,
        # if True, all rhos will be used with all parameters, otherwise the
        # batch dimension of rho must match the batch dimension of the other
        # parameters
        broadcast_rho: bool = True,
        # if True, all chiral orders will be used with all parameters,
        # otherwise the batch dimension of chiral_order must match the batch
        # dimension of the other parameters, or be a scalar
        broadcast_chi: bool = False,
        # CI option
        alpha: Real[Array, "batch"] | onp.ndarray | float = 1 - 0.682689492137,
        # performance options
        max_batch_size: int = 16,
        avoid_recompilation: bool = False,
        verbose: bool = False,
    ) -> (
        Tuple[  # broadcast_rho = False and broadcast_chi = False
            Real[Array, "batch"],  # P
            # lower and upper bounds for CI
            Real[Array, "batch alpha 2"],
        ]
        | Tuple[  # broadcast_rho = True and broadcast_chi = False
            Real[
                Array, "batch rhobatch"
            ],  # P[i, j] is the ith params and jth rho
            # lower and upper bounds for CI
            Real[Array, "batch rhobatch alpha 2"],
        ]
        | Tuple[  # broadcast_rho = False and broadcast_chi = True
            Real[
                Array, "chi batch"
            ],  # P[i, j] is the ith chi and jth params+rho
            # lower and upper bounds for CI
            Real[Array, "chi batch alpha 2"],
        ]
        | Tuple[  # broadcast_rho = True and broadcast_chi = True
            Real[
                Array, "chi batch rhobatch"
            ],  # P[i, j, k] is the ith chi and jth params and kth rho
            # lower and upper bounds for CI
            Real[Array, "chi batch rhobatch alpha 2"],
        ]
    ):
        r"""
        P = rho^2 * d(E/A)/d(rho)

        UQ is propagated through the assumption that u(E) is smooth and
        slowly varying, so

        u(dE/drho) \approx |(d/drho) u(E)|

        that is, we can exchange the uncertainty and derivative operators,

        so we take finite differences in u(E) to get u(dE/drho)
        """
        num_chi = (
            1
            if np.isscalar(chiral_order)
            or chiral_order.shape == ()
            or chiral_order.size == 1
            else chiral_order.shape[0]
        )
        num_rho = (
            1
            if np.isscalar(rho) or rho.shape == () or rho.size == 1
            else rho.shape[0]
        )

        X, (cD, cE, D2, F2, chiral_order, numSPS, s, proton_frac, rho) = (
            self._broadcast_and_format_inputs(
                cD,
                cE,
                D2,
                F2,
                chiral_order,
                numSPS,
                s,
                proton_frac=proton_frac,
                rho=rho,
                broadcast_rho=broadcast_rho,
                broadcast_chi=broadcast_chi,
            )
        )

        X_scaled = self.xscaler.transform(X)

        Y_scaled, Y_interval_scaled = self.conformal_model(
            X_scaled,
            alpha=alpha,
            max_batch_size=max_batch_size,
            avoid_recompilation=avoid_recompilation,
            verbose=verbose,
        )
        if np.isscalar(alpha) or alpha.shape == () or alpha.size == 1:
            Y_interval_scaled = [Y_interval_scaled]

        Y = self.yscaler.inverse_transform(Y_scaled)[:, 0]
        Y_lows = []
        Y_highs = []
        for low_sc, high_sc in Y_interval_scaled:
            Y_lows.append(self.yscaler.inverse_transform(low_sc)[:, 0])
            Y_highs.append(self.yscaler.inverse_transform(high_sc)[:, 0])
        Y_lows = np.stack(Y_lows, axis=-1)  # (allbatch, alpha)
        Y_highs = np.stack(Y_highs, axis=-1)  # (allbatch, alpha)

        E = Y
        E_CI = np.stack([Y_lows, Y_highs], axis=-1)  # (allbatch, alpha, 2)

        # split out the leading axes according to the broadcast options
        if broadcast_rho and broadcast_chi:
            batch = E.shape[0] // (num_chi * num_rho)
            # E is [chi, batch, rhobatch]
            E = E.reshape(num_chi, batch, num_rho)
            # E_CI is [chi, batch, rhobatch, alpha, 2]
            E_CI = E_CI.reshape(num_chi, batch, num_rho, -1, 2)
        elif broadcast_rho and not broadcast_chi:
            batch = E.shape[0] // num_rho
            # E is [batch, rhobatch]
            E = E.reshape(batch, num_rho)
            # E_CI is [batch, rhobatch, alpha, 2]
            E_CI = E_CI.reshape(batch, num_rho, -1, 2)
        elif not broadcast_rho and broadcast_chi:
            batch = E.shape[0] // num_chi
            # E is [chi, batch]
            E = E.reshape(num_chi, batch)
            # E_CI is [chi, batch, alpha, 2]
            E_CI = E_CI.reshape(num_chi, batch, -1, 2)
        else:
            # E is [batch]
            # E_CI is [batch, alpha, 2]
            pass
        return E, E_CI
