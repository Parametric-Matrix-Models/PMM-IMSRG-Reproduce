import jax
import jax.numpy as np
import parametricmatrixmodels as pmm
from parametricmatrixmodels.typing import (
    Any,
    List,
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


class ChiralTrigger(pmm.modules.FuncBase):
    r"""
    Takes in {"chiral_order": {0, 1, 2, or 3}} and outputs a binary
    activation for each chiral order up to N3LO, i.e. [LO, NLO, N2LO,
    N3LO]. For example, if chiral_order=2, output would be [1, 1, 1, 0],
    meaning LO, NLO, and N2LO are active, but N3LO is not. This allows the
    model to learn separate representations for each chiral order and to
    combine them in a way consistent with the underlying physics.
    """

    def get_hyperparameters(self) -> HyperParams:
        return {}

    def f(
        self, chiral_order: Float[Array, "batch 1"]
    ) -> Float[Array, "batch 3"]:
        return np.where(chiral_order >= np.array([1.0, 2.0, 3.0]), 1.0, 0.0)


class ExpM(pmm.modules.FuncBase):
    r"""
    Takes as input a batch of Hermitian matrices M and outputs exp(-iM) for
    each matrix.
    """

    def get_hyperparameters(self) -> HyperParams:
        return {}

    def f(
        self, M: Inexact[Array, "batch dim dim"]
    ) -> Inexact[Array, "batch dim dim"]:
        return jax.vmap(jax.scipy.linalg.expm)(-1j * M)


class BasisProjection(pmm.modules.FuncBase):
    r"""
    Takes as input a batch of Hermitian matrices H and a batch of unitary
    matrices U as a dictionary {"H": H, "U": U}, and outputs the projection of
    H onto the subspace spanned by the first out_size columns of U, i.e. V =
    U[:, :out_size] and then H_proj = V^dagger H V.
    """

    @property
    def name(self) -> str:
        return "BasisProjection(out_size={})".format(self.out_size)

    def __init__(self, out_size: int = 5):
        super().__init__()
        self.out_size = out_size

    def get_hyperparameters(self) -> HyperParams:
        return {"out_size": self.out_size}

    def f(
        self,
        U_and_H: Dict[str, Inexact[Array, "batch dim dim"]],
    ) -> Inexact[Array, "batch out_size out_size"]:
        U = U_and_H["U"]
        H = U_and_H["H"]  # shape (batch, dim, dim)
        V = U[:, :, : self.out_size]
        H_proj = np.einsum(
            "bij,bjk,bkl->bil", np.conj(V.transpose(0, 2, 1)), H, V
        )
        return H_proj


class ScaleNumSPS(pmm.modules.BaseModule):
    r"""
    Takes in a batch of number of single-particle states (numSPS) and
    proton fractions (pf) and returns exp(-|k|^2 * numSPS + b) where
    k and b are learnable parameters that are separate for pure neutron matter
    and symmetric nuclear matter

    """

    __version__ = "0.0.0"

    def __init__(self, init_b: float = 0.0, init_k: float = 1.0):
        self.init_k = np.float32(init_k)
        self.ks = np.float32(init_k)
        self.kp = np.float32(init_k)
        self.init_b = np.float32(init_b)
        self.bs = np.float32(init_b)
        self.bp = np.float32(init_b)

    def is_ready(self) -> bool:
        return (
            self.ks is not None
            and self.kp is not None
            and self.bs is not None
            and self.bp is not None
        )

    def get_output_shape(self, input_shape: DataShape) -> DataShape:
        return (1,)

    def get_hyperparameters(self) -> HyperParams:
        return {"init_k": self.init_k, "init_b": self.init_b}

    def get_params(self) -> Params:
        return (self.ks, self.kp, self.bs, self.bp)

    def set_params(self, params: Params) -> None:
        (ks, kp, bs, bp) = params
        self.ks = ks
        self.kp = kp
        self.bs = bs
        self.bp = bp

    def compile(self, rng: Any, input_shape: DataShape) -> None:
        if not self.is_ready():
            self.ks = np.float32(self.init_k)
            self.kp = np.float32(self.init_k)
            self.bs = np.float32(self.init_b)
            self.bp = np.float32(self.init_b)

    def _get_callable(self) -> ModuleCallable:
        @jaxtyped(typechecker=beartype)
        def _callable(
            params: Params,
            data: Dict[str, Float[Array, "batch *"]],
            training: bool,
            state: State,
            rng: Any,
        ) -> Tuple[
            Float[Array, "batch 1"],
            State,
        ]:
            ks, kp, bs, bp = params
            numSPS = data["numSPS"][:, 0]

            # due to data scaling, the proton_frac is rescaled to be between
            # -1 and 1 where -1 corresponds to pure neutron matter and 1
            # corresponds to symmetric nuclear matter
            pf = data["proton_frac"][:, 0]

            k = np.where(pf > 0.0, ks, kp)
            b = np.where(pf > 0.0, bs, bp)

            return np.exp(-(np.abs(k) ** 2) * numSPS + b)[:, None], state

        return _callable


class HFreeSpace(pmm.modules.BaseModule):
    r"""
    Takes in a batch of chiral order triggers (the output of ChiralTrigger) and
    LECs as a dictionary {"chiraltrigger": chiral_trigger, "LECs": LECs} and
    outputs the free-space Hamiltonian

        H = H_LO + chiral_trigger[0] * V_NLO + chiral_trigger[1] * V_N2LO(c) +
                chiral_trigger[2] * V_N3LO(c)

    where H_LO, V_NLO, V_N2LOs, and V_N3LOs are learnable parameters of the
    model, and V_N2LO(c) and V_N3LO(c) are affine combinations of V_N2LOs and
    V_N3LOs with coefficients given by the LECs.
    """

    __version__ = "0.0.0"

    def __init__(
        self,
        matrix_size: int = None,
        init_magnitude: float = 0.01,
    ):
        self.matrix_size = matrix_size
        self.init_magnitude = init_magnitude
        self.H_LO = None
        self.V_NLO = None
        self.V_N2LOs = None
        self.V_N3LOs = None

    def is_ready(self) -> bool:
        return (
            self.H_LO is not None
            and self.V_NLO is not None
            and self.V_N2LOs is not None
            and self.V_N3LOs is not None
        )

    def get_output_shape(self, input_shape: DataShape) -> DataShape:
        return (self.matrix_size, self.matrix_size)

    def get_hyperparameters(self) -> HyperParams:
        return {
            "matrix_size": self.matrix_size,
            "init_magnitude": self.init_magnitude,
        }

    def get_params(self) -> Params:
        return (self.H_LO, self.V_NLO, self.V_N2LOs, self.V_N3LOs)

    def set_params(self, params: Params) -> None:
        H_LO, V_NLO, V_N2LOs, V_N3LOs = params
        # ensure H_LO and V_NLO are Hermitian
        assert np.allclose(H_LO, H_LO.conj().T), "H_LO must be Hermitian"
        assert np.allclose(V_NLO, V_NLO.conj().T), "V_NLO must be Hermitian"
        # ensure each of the V_N2LOs and V_N3LOs are Hermitian
        assert np.allclose(
            V_N2LOs, V_N2LOs.conj().transpose(0, 2, 1)
        ), "V_N2LOs must be Hermitian"
        assert np.allclose(
            V_N3LOs, V_N3LOs.conj().transpose(0, 2, 1)
        ), "V_N3LOs must be Hermitian"
        self.H_LO = H_LO
        self.V_NLO = V_NLO
        self.V_N2LOs = V_N2LOs
        self.V_N3LOs = V_N3LOs

    def compile(self, rng: Any, input_shape: DataShape) -> None:
        assert (
            "chiraltrigger" in input_shape
        ), "Input must include 'chiraltrigger'"
        assert "LECs" in input_shape, "Input must include 'LECs'"
        assert (
            isinstance(input_shape["LECs"], tuple)
            and len(input_shape["LECs"]) == 1
        ), "LECs input shape must be a tuple of length 1"
        if not self.is_ready():

            num_LECs = input_shape["LECs"][0]

            (
                rlo_key,
                ilo_key,
                rnlo_key,
                inlo_key,
                rn2lo_key,
                in2lo_key,
                rn3lo_key,
                in3lo_key,
            ) = jax.random.split(rng, 8)
            self.H_LO = self.init_magnitude * (
                jax.random.normal(
                    rlo_key,
                    shape=(self.matrix_size, self.matrix_size),
                )
                + 1j
                * jax.random.normal(
                    ilo_key,
                    shape=(self.matrix_size, self.matrix_size),
                )
            )
            # make Hermitian
            self.H_LO = (self.H_LO + self.H_LO.conj().T) / 2
            self.V_NLO = self.init_magnitude * (
                jax.random.normal(
                    rnlo_key,
                    shape=(self.matrix_size, self.matrix_size),
                )
                + 1j
                * jax.random.normal(
                    inlo_key,
                    shape=(self.matrix_size, self.matrix_size),
                )
            )
            # make Hermitian
            self.V_NLO = (self.V_NLO + self.V_NLO.conj().T) / 2

            self.V_N2LOs = self.init_magnitude * (
                jax.random.normal(
                    rn2lo_key,
                    shape=(num_LECs + 1, self.matrix_size, self.matrix_size),
                )
                + 1j
                * jax.random.normal(
                    in2lo_key,
                    shape=(num_LECs + 1, self.matrix_size, self.matrix_size),
                )
            )
            # make Hermitian
            self.V_N2LOs = (
                self.V_N2LOs + self.V_N2LOs.conj().transpose(0, 2, 1)
            ) / 2

            self.V_N3LOs = self.init_magnitude * (
                jax.random.normal(
                    rn3lo_key,
                    shape=(num_LECs + 1, self.matrix_size, self.matrix_size),
                )
                + 1j
                * jax.random.normal(
                    in3lo_key,
                    shape=(num_LECs + 1, self.matrix_size, self.matrix_size),
                )
            )
            # make Hermitian
            self.V_N3LOs = (
                self.V_N3LOs + self.V_N3LOs.conj().transpose(0, 2, 1)
            ) / 2

    def _get_callable(self) -> ModuleCallable:
        if not self.is_ready():
            raise RuntimeError("Module not compiled yet.")

        @jaxtyped(typechecker=beartype)
        def _callable(
            params: Tuple[
                Inexact[Array, "dim dim"],
                Inexact[Array, "dim dim"],
                Inexact[Array, "numLECs dim dim"],
                Inexact[Array, "numLECs dim dim"],
            ],
            data: Dict[
                str,
                Inexact[Array, "batch 4"] | Inexact[Array, "batch numLECs"],
            ],
            training: bool,
            state: State,
            rng: Any,
        ) -> Tuple[
            Inexact[Array, "batch dim dim"],
            State,
        ]:
            H_LO, V_NLO, V_N2LO, V_N3LO = params
            # force Hermiticity (necessary for ADAM to preserve it)
            H_LO = (H_LO + H_LO.conj().T) / 2
            V_NLO = (V_NLO + V_NLO.conj().T) / 2
            V_N2LO = (V_N2LO + V_N2LO.conj().transpose(0, 2, 1)) / 2
            V_N3LO = (V_N3LO + V_N3LO.conj().transpose(0, 2, 1)) / 2

            chiral_order = data["chiraltrigger"]
            cs = data["LECs"]  # shape (batch, num_LECs)

            # V_N2LO(c) = V_N2LO[0] + sum_i c_i * V_N2LO[i]
            V_N2LO_c = V_N2LO[0][None, :, :] + np.einsum(
                "bi,ijk->bjk", cs, V_N2LO[1:]
            )
            V_N3LO_c = V_N3LO[0][None, :, :] + np.einsum(
                "bi,ijk->bjk", cs, V_N3LO[1:]
            )

            H_freespace = (
                H_LO[None, :, :]
                + chiral_order[:, 0][:, None, None] * V_NLO[None, :, :]
                + chiral_order[:, 1][:, None, None] * V_N2LO_c
                + chiral_order[:, 2][:, None, None] * V_N3LO_c
            )
            return H_freespace, state

        return _callable


class SplitFlow(pmm.modules.FuncBase):
    r"""
    Takes in a batch of coefficients for exponential flow dependences and
    splits them into E0 and exp
    """

    def get_hyperparameters(self) -> HyperParams:
        return {}

    def f(
        self,
        data: Float[Array, "batch d"],
    ) -> PyTree[Float[Array, "batch half"]]:
        n = data.shape[1] // 2

        return {"exp": data[:, :n], "E0": data[:, n:]}


class SumFlowEigs(pmm.modules.FuncBase):
    """
    Take in {"Einf": Einf, "E0": [E0, ...], "exp": [e, ...], "s": s}
    make Si = exp(-(|ei|^2+min_exp)*s) for each e and E0
    and then

    return E_flow = Einf + Si * |E0i|^2 + ...
    """

    def __init__(self, min_exp: float = 0.0):
        super().__init__()
        self.min_exp = min_exp

    def get_hyperparameters(self) -> HyperParams:
        return {"min_exp": self.min_exp}

    def f(
        self,
        Es_exp_s: Dict[
            str,
            PyTree[Float[Array, "batch 1"] | Float[Array, "batch d"]],
        ],
    ) -> Float[Array, "batch 1"]:
        Einf = Es_exp_s["Einf"]  # [batch, 1]
        E0 = Es_exp_s["E0"]  # [batch, d]
        exp = Es_exp_s["exp"]  # [batch, d]
        s = Es_exp_s["s"]  # [batch, 1]
        S = np.exp(-((np.abs(exp) ** 2) + self.min_exp) * s)  # [batch, d]
        E_flow = Einf + np.sum(S * (np.abs(E0) ** 2), axis=1, keepdims=True)
        return E_flow


class RescaleChiralOrder(pmm.modules.FuncBase):
    r"""
    Take in the unnormalized chiral order (0, 1, 2, or 3) and rescale it to be
    between -1 and 1 for use in the data-driven parts of the model.
    """

    def __init__(
        self, min_chiral_order: float = 0.0, max_chiral_order: float = 3.0
    ):
        super().__init__()
        self.min_chiral_order = min_chiral_order
        self.max_chiral_order = max_chiral_order

    def get_hyperparameters(self) -> HyperParams:
        return {
            "min_chiral_order": self.min_chiral_order,
            "max_chiral_order": self.max_chiral_order,
        }

    def f(
        self, chiral_order: Float[Array, "batch 1"]
    ) -> Float[Array, "batch 1"]:
        # rescale to -1 to 1
        scaled = (chiral_order - self.min_chiral_order) / (
            self.max_chiral_order - self.min_chiral_order
        ) * 2.0 - 1.0
        return scaled


class ProcessLECs(pmm.modules.FuncBase):
    r"""
    Take in the LECs as a dictionary
    {"LECs": {"D2": D2, "F2": F2, "cD": cD, "cE": cE}}
    as well as the proton fraction and the chiral order and process them
    such that cD and cE are zero for pure neutron matter
    and all LECs are zero for LO and NLO.
    """

    def get_hyperparameters(self) -> HyperParams:
        return {}

    def f(
        self,
        data: Dict[
            str, Float[Array, "batch 1"] | Dict[str, Float[Array, "batch 1"]]
        ],
    ) -> Dict[str, Float[Array, "batch 1"]]:
        LECs = data["LECs"]
        pf = data["proton_frac"][:, 0]
        chiral_order = data["chiral_order"][:, 0]

        # chiral order is unscaled so {0, 1, 2, 3} for {LO, NLO, N2LO, N3LO}
        chiral_order_mask = (
            chiral_order >= 2.0
        )  # only N2LO and above have nonzero LECs
        # proton fraction is uniformly rescaled to [-1, 1] so
        # -1 is pure neutron matter and 1 is symmetric nuclear matter
        proton_frac_mask = pf > 0.0

        LECs_processed = {
            "cD": np.where(
                proton_frac_mask & chiral_order_mask, LECs["cD"][:, 0], 0.0
            )[:, None],
            "cE": np.where(
                proton_frac_mask & chiral_order_mask, LECs["cE"][:, 0], 0.0
            )[:, None],
            "D2": np.where(chiral_order_mask, LECs["D2"][:, 0], 0.0)[:, None],
            "F2": np.where(chiral_order_mask, LECs["F2"][:, 0], 0.0)[:, None],
        }
        return LECs_processed


def build_model(
    free_space_matrix_size: int,
    in_medium_matrix_size: int,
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
    flow_sum_num_terms: int,
    flow_min_exp: float,
    min_chiral_order: float,
    max_chiral_order: float,
    initialization_seed: int | Any,  # int or JAX PRNGKey
    verbose: bool = True,
) -> pmm.NonSequentialModel:
    # H_freespace gets {"LECs":{...}, "chiral_order": float}
    # and returns an array of shape [batch, inter_size, inter_size]
    H_freespace = pmm.NonSequentialModel(
        {
            "chiraltrigger": ChiralTrigger(),
            # since LECs will be a dict, we need to flatten them
            "flatten_LECs": pmm.modules.ConcatenateLeaves(),
            "H_freespace": HFreeSpace(
                matrix_size=free_space_matrix_size, init_magnitude=0.01
            ),
        },
        {
            "input.LECs": "flatten_LECs",
            "input.chiral_order": "chiraltrigger",
            "chiraltrigger": "H_freespace.chiraltrigger",
            "flatten_LECs": "H_freespace.LECs",
            "H_freespace": "output",
        },
    )

    flow_pmm = pmm.SequentialModel(
        [
            pmm.modules.ConcatenateLeaves(),
            pmm.modules.AffineObservablePMM(
                matrix_size=flow_pmm_matrix_size,
                num_eig=flow_pmm_num_eig,
                num_secondaries=flow_pmm_num_secondaries,
                smoothing=flow_pmm_smoothing,
                output_size=2 * flow_sum_num_terms,
                use_expectation_values=False,
                centered=flow_pmm_centered,
            ),
        ]
    )

    # U_rho_numSPS gets {"rho": rho, "numSPS": numSPS, "proton_frac": pf}
    # and returns an array of shape [batch, inter_size, inter_size]
    U_rho_numSPS = pmm.SequentialModel(
        [
            pmm.modules.ConcatenateLeaves(),
            pmm.modules.AffineObservablePMM(
                matrix_size=basis_pmm_matrix_size,
                num_eig=basis_pmm_num_eig,
                num_secondaries=basis_pmm_num_secondaries,
                smoothing=basis_pmm_smoothing,
                output_size=basis_pmm_num_out_features,
                use_expectation_values=False,
                centered=basis_pmm_centered,
            ),
            # array [f_1, ..., f_k]
            pmm.modules.AffineHermitianMatrix(
                matrix_size=free_space_matrix_size,
                smoothing=None,
                init_magnitude=0.01,
                bias_term=False,  # purely linear
            ),
            # array M
            ExpM(),
        ]
    )

    # build the full model
    # full model gets all inputs
    full_model = pmm.NonSequentialModel(
        {
            "process_LECs": ProcessLECs(),
            "H_FS": H_freespace,
            "evd": pmm.modules.Eigenvalues(),
            "flow": flow_pmm,
            "split_flow": SplitFlow(),
            "flow_energy": SumFlowEigs(min_exp=flow_min_exp),
            "scale_numSPS": ScaleNumSPS(init_b=0.0, init_k=1.0),
            "scale_chiral_order": RescaleChiralOrder(
                min_chiral_order=min_chiral_order,
                max_chiral_order=max_chiral_order,
            ),
            "U": U_rho_numSPS,
            "basis_projection": BasisProjection(
                out_size=in_medium_matrix_size
            ),
        },
        {
            "input.LECs": "process_LECs.LECs",
            # flow gets all inputs except s
            # H_FS gets {"LECs":[...], "chiral_order": float}
            "process_LECs": ["H_FS.LECs", "flow.LECs"],
            "input.chiral_order": [
                "process_LECs.chiral_order",
                "H_FS.chiral_order",
                "scale_chiral_order",
            ],
            "scale_chiral_order": [
                "flow.chiral_order",
            ],
            "input.rho": [
                "U",
                "flow.rho",
            ],
            "input.numSPS": "scale_numSPS.numSPS",
            "scale_numSPS": [
                "U",
                "flow.numSPS",
            ],
            # the basis projection gets U and H_FS
            "U": "basis_projection.U",
            "H_FS": "basis_projection.H",
            "basis_projection": "evd",
            "flow": "split_flow",
            "split_flow.exp": "flow_energy.exp",
            "split_flow.E0": "flow_energy.E0",
            "evd": "flow_energy.Einf",
            "input.s": "flow_energy.s",
            "input.proton_frac": [
                "process_LECs.proton_frac",
                "U",
                "flow.proton_frac",
                "scale_numSPS.proton_frac",
            ],
            "flow_energy": "output",
        },
    )

    # compile the model
    in_shape = {
        "LECs": {
            "cD": (1,),
            "cE": (1,),
            "D2": (1,),
            "F2": (1,),
        },
        "chiral_order": (1,),
        "rho": (1,),
        "numSPS": (1,),
        "s": (1,),
        "proton_frac": (1,),
    }
    full_model.compile(initialization_seed, in_shape, verbose=verbose)
    full_model.astype(np.float32)  # cast parameters to float32 for training
    return full_model
