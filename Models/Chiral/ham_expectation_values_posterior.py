import os

## performance-related environment variables
# os.environ["XLA_FLAGS"] = (
#    "--xla_gpu_triton_gemm_any=True "
#    "--xla_gpu_enable_latency_hiding_scheduler=true "
# )
#
## workaround for memory bug with Hopper GPUs
# os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax

# maximize JAX runtime performance, at the cost of compilation time
# jax.config.update("jax_optimization_level", "O3")
# jax.config.update("jax_exec_time_optimization_effort", 1.0)

# enable 64-bit floats (for inference, or training on certain architectures)
jax.config.update("jax_enable_x64", True)
import jax.numpy as np

from unify_data import load_and_unify
from scalers import get_scalers

import parametricmatrixmodels as pmm
from chiralimsrg_pmm import *

MAX_BATCH_SIZE = 128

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

(
    X_train_unsc,
    Y_train_unsc,
    _,
    X_val_unsc,
    Y_val_unsc,
    _,
    X_cal_unsc,
    Y_cal_unsc,
    _,
    X_test_unsc,
    Y_test_unsc,
    _,
) = load_and_unify(
    datapath, filename_base, splits=["TRAIN", "VAL", "CAL", "TEST"]
)

# load scalers, and scale the data
xscaler, yscaler = get_scalers(
    modelpath, filename_base, None, None, require_load=True
)

# load the model
conformal_model = pmm.conformal.ConformalizedModel.from_file(
    modelpath + "conformal_model_UNIFIED.npz"
)

r"""
    Model structure:

NonSequentialModel(
  {
   H_FS:
   NonSequentialModel(
     {
      H_freespace: HFreeSpace (trainable floats: 6,936),
      chiraltrigger: FuncBase(ChiralTrigger),
      flatten_LECs: ConcatenateLeaves(),
     }
   )
   Connections:
   input.LECs -> flatten_LECs
   input.chiral_order -> chiraltrigger
   chiraltrigger -> H_freespace.chiraltrigger
   flatten_LECs -> H_freespace.LECs
   H_freespace -> output,
   U:
   SequentialModel(
     [
      ConcatenateLeaves(),
      AffineObservablePMM(
        (
         AffineHermitianMatrix(13x13, smooth=4.0) (trainable floats: 676),
         Eigenvectors(num_eig=3, which=SA),
         TransitionAmplitudeSum(output_size=5, num_observables=3, centered=True) (trainable floats: 2,535),
         Bias(real=True) (trainable floats: 5),
        )
      ),
      AffineHermitianMatrix(17x17, no bias) (trainable floats: 1,445),
      FuncBase(ExpM),
     ]
   ),
   basis_projection: FuncBase(BasisProjection),
   evd: Eigenvalues(ground state),
   flow:
   SequentialModel(
     [
      ConcatenateLeaves(),
      AffineObservablePMM(
        (
         AffineHermitianMatrix(13x13, smooth=2.0) (trainable floats: 1,521),
         Eigenvectors(num_eig=3, which=SA),
         TransitionAmplitudeSum(output_size=16, num_observables=5, centered=True) (trainable floats: 13,520),
         Bias(real=True) (trainable floats: 16),
        )
      ),
     ]
   ),
   flow_energy: FuncBase(SumFlowEigs),
   process_LECs: FuncBase(ProcessLECs),
   scale_chiral_order: FuncBase(RescaleChiralOrder),
   scale_numSPS: ScaleNumSPS (trainable floats: 4),
   split_flow: FuncBase(SplitFlow),
  }
  Connections:
    input.LECs -> process_LECs.LECs
    process_LECs -> H_FS.LECs
    process_LECs -> flow.LECs
    input.chiral_order -> process_LECs.chiral_order
    input.chiral_order -> H_FS.chiral_order
    input.chiral_order -> scale_chiral_order
    scale_chiral_order -> flow.chiral_order
    input.rho -> U
    input.rho -> flow.rho
    input.numSPS -> scale_numSPS.numSPS
    scale_numSPS -> U
    scale_numSPS -> flow.numSPS
    U -> basis_projection.U
    H_FS -> basis_projection.H
    basis_projection -> evd
    flow -> split_flow
    split_flow.exp -> flow_energy.exp
    split_flow.E0 -> flow_energy.E0
    evd -> flow_energy.Einf
    input.s -> flow_energy.s
    input.proton_frac -> process_LECs.proton_frac
    input.proton_frac -> U
    input.proton_frac -> flow.proton_frac
    input.proton_frac -> scale_numSPS.proton_frac
    flow_energy -> output
)

We want to make a new model by modifying a copy of this one

    First, we extract the latent-space free-space Hamiltonian terms from the
    original model. Then, we change the EVD to an Eigenvectors module. We
    connect U additionally to a new module that allows U to transform the
    latent-space free-space Hamiltonian terms individually, and we connect
    those and the ground state eigenvector output to a new module which
    computes expectation values of the individual Hamiltonian terms.

"""

# expected input shape for compilations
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

# get the individual latent-space free-space Hamiltonian terms
HFS = conformal_model.model["H_FS"]["H_freespace"]

# get basis projection out_size
basis_proj_out_size = conformal_model.model[
    "basis_projection"
].get_hyperparameters()["out_size"]

# new model (deepcopy)
M1 = conformal_model.model.copy()
# force the model to need to re-compile
M1.reset()


# new freespace Hamiltonian module which returns each term individuall
# (multiplied by LECs) instead of summing them together
class HFreeSpace_(pmm.modules.BaseModule):
    r"""
    Takes in a batch of chiral order triggers (the output of ChiralTrigger) and
    LECs as a dictionary {"chiraltrigger": chiral_trigger, "LECs": LECs} and
    outputs the terms of the free-space Hamiltonian

        H_LO,
        chiral_trigger[0] * V_NLO,
        chiral_trigger[1] * {V_N2LO(c_i)},
        chiral_trigger[2] * {V_N3LO(c_i)}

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
        return {
            "H_LO": (self.matrix_size, self.matrix_size),
            "V_NLO": (self.matrix_size, self.matrix_size),
            "V_N2LO": (
                input_shape["LECs"][0] + 1,
                self.matrix_size,
                self.matrix_size,
            ),
            "V_N3LO": (
                input_shape["LECs"][0] + 1,
                self.matrix_size,
                self.matrix_size,
            ),
        }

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
            Dict[
                str,
                Inexact[Array, "batch dim dim"]
                | Inexact[Array, "batch numLECs dim dim"],
            ],
            State,
        ]:
            H_LO, V_NLO, V_N2LO, V_N3LO = params
            # force Hermiticity (necessary for ADAM to preserve it)
            H_LO = (H_LO + H_LO.conj().T) / 2
            V_NLO = (V_NLO + V_NLO.conj().T) / 2
            V_N2LO = (V_N2LO + V_N2LO.conj().transpose(0, 2, 1)) / 2
            V_N3LO = (V_N3LO + V_N3LO.conj().transpose(0, 2, 1)) / 2

            chiral_order = data["chiraltrigger"]
            # cs = data["LECs"]  # shape (batch, num_LECs)
            # cs = np.concatenate([np.ones((cs.shape[0], 1)), cs], axis=1)

            H_FS_terms = {
                # repeat H_LO over batch dimension
                "H_LO": H_LO[None, :, :].repeat(chiral_order.shape[0], axis=0),
                "V_NLO": chiral_order[:, 0][:, None, None] * V_NLO[None, :, :],
                "V_N2LO": chiral_order[:, 1][:, None, None, None]
                * V_N2LO[None, :, :, :],
                "V_N3LO": chiral_order[:, 2][:, None, None, None]
                * V_N3LO[None, :, :, :],
            }

            return H_FS_terms, state

        return _callable


class IndivBasisProjection(pmm.modules.FuncBase):

    def __init__(self, out_size=None):
        self.out_size = out_size

    def get_hyperparameters(self):
        return {
            "out_size": self.out_size,
        }

    def f(self, data) -> dict:
        U = data["U"]
        H_LO = data["H"]["H_LO"]
        V_NLO = data["H"]["V_NLO"]
        V_N2LOs = data["H"]["V_N2LO"]
        V_N3LOs = data["H"]["V_N3LO"]
        # U has shape [batch, dim, dim]
        # output should have shape [batch, out_size, out_size]
        V = U[:, :, : self.out_size]
        H_LO_proj = np.einsum(
            "bij,bjk,bkl->bil", np.conj(V.transpose(0, 2, 1)), H_LO, V
        )
        V_NLO_proj = np.einsum(
            "bij,bjk,bkl->bil", np.conj(V.transpose(0, 2, 1)), V_NLO, V
        )
        V_N2LOs_proj = np.einsum(
            "bij,bcjk,bkl->bcil",
            np.conj(V.transpose(0, 2, 1)),
            V_N2LOs,
            V,
        )
        V_N3LOs_proj = np.einsum(
            "bij,bcjk,bkl->bcil",
            np.conj(V.transpose(0, 2, 1)),
            V_N3LOs,
            V,
        )
        return {
            "H_LO": H_LO_proj,
            "V_NLO": V_NLO_proj,
            "V_N2LOs": V_N2LOs_proj,
            "V_N3LOs": V_N3LOs_proj,
        }


# explicit sum of LECs and terms
class FormH(pmm.modules.FuncBase):
    def get_hyperparameters(self):
        return {}

    def f(self, data) -> np.ndarray:
        H_LO = data["H"]["H_LO"]
        V_NLO = data["H"]["V_NLO"]
        V_N2LOs = data["H"]["V_N2LOs"]
        V_N3LOs = data["H"]["V_N3LOs"]
        LECs = data["LECs"]
        # NOTE: the order of the LECs in the Vs is by ASCII alphabetical:
        # D2, F2, cD, cE
        # stack into [batch, num_LECs+1]
        LECs = np.concatenate(
            [
                np.ones_like(LECs["cD"]),
                LECs["D2"],
                LECs["F2"],
                LECs["cD"],
                LECs["cE"],
            ],
            axis=-1,
        )

        V_N2LO_combined = np.einsum("bc,bcij->bij", LECs, V_N2LOs)
        V_N3LO_combined = np.einsum("bc,bcij->bij", LECs, V_N3LOs)
        H = H_LO + V_NLO + V_N2LO_combined + V_N3LO_combined
        return H


class Expectations(pmm.modules.FuncBase):

    def get_hyperparameters(self):
        return {}

    def f(
        self,
        data,
    ) -> dict:
        r"""
        IN:
            {
                "H":{"H_LO": [batch, n, n],
                "V_NLO": [batch, n, n],
                "V_N2LOs": [batch, c, n,n], ...,}
                "H_full": [batch, n, n],
                "evs": [batch, ndim, 1],
                "LECs": {
                    "cD": [batch, 1],
                    "cE": [batch, 1],
                    "D2": [batch, 1],
                    "F2": [batch, 1],
                    },
            }

        # OUT:
            {
                "HLO": [batch, 1],
                "VNLO": [batch, 1],
                "V_N2LOs": [batch, num_N2LO_terms],
                "V_N3LOs": [batch, num_N3LO_terms],
            }
        """
        # index out the ground state
        gs_evs = data["evs"][:, :, 0]
        # get the individual Hamiltonian terms
        H_full = data["H_full"]
        H_LO = data["H"]["H_LO"]
        V_NLO = data["H"]["V_NLO"]
        V_N2LOs = data["H"]["V_N2LOs"]
        V_N3LOs = data["H"]["V_N3LOs"]
        cD = data["LECs"]["cD"]
        cE = data["LECs"]["cE"]
        D2 = data["LECs"]["D2"]
        F2 = data["LECs"]["F2"]
        # stack LECs into [batch, num_LECs+1]
        # NOTE: the order of the LECs in the Vs is by ASCII alphabetical:
        # D2, F2, cD, cE
        LECs = np.concatenate([np.ones_like(cD), D2, F2, cD, cE], axis=-1)
        # compute expectation values <0|O|0>
        H_LO_exp = np.einsum("bi,bij,bj->b", gs_evs.conj(), H_LO, gs_evs)[
            :, None
        ].real
        V_NLO_exp = np.einsum("bi,bij,bj->b", gs_evs.conj(), V_NLO, gs_evs)[
            :, None
        ].real
        V_N2LOs_exp = np.einsum(
            "bc,bi,bcij,bj->bc",
            LECs,
            gs_evs.conj(),
            V_N2LOs,
            gs_evs,
        ).real
        V_N3LOs_exp = np.einsum(
            "bc,bi,bcij,bj->bc",
            LECs,
            gs_evs.conj(),
            V_N3LOs,
            gs_evs,
        ).real

        E = np.einsum("bi,bij,bj->b", gs_evs.conj(), H_full, gs_evs).real

        return {
            "E": E[:, None],
            "H_LO": H_LO_exp,
            "V_NLO": V_NLO_exp,
            "V_N2LOs": V_N2LOs_exp,
            "V_N3LOs": V_N3LOs_exp,
        }


# replace H_freespace within H_FS with the new module
hfs_new = HFreeSpace_()
hfs_new.set_hyperparameters(HFS.get_hyperparameters())
hfs_new.set_params(HFS.get_params())
M1["H_FS"]["H_freespace"] = hfs_new

# replace basis projection with new one that projects individual terms
bp_new = IndivBasisProjection(out_size=basis_proj_out_size)
M1["basis_projection"] = bp_new

# remove the connection between the old "basis_projection" and "evd"
M1.connections.pop("basis_projection")

# replace EVD with EigenSystem
M1["evd"] = pmm.modules.Eigensystem(num_eig=1, which="SA")

# connect the new basis projection and LECs to FormH
# connect basis_projection output to Expectations
M1["FormH"] = FormH()
M1["Expectations"] = Expectations()
M1.connections["basis_projection"] = ["FormH.H", "Expectations.H"]
M1.connections["process_LECs"] = [
    "H_FS.LECs",
    "flow.LECs",
    "FormH.LECs",
    "Expectations.LECs",
]
# connect FormH output to evd
M1.connections["FormH"] = ["evd", "Expectations.H_full"]
# connect the eigenvectors from evd to Expectations
M1.connections["evd.eigenvectors"] = ["Expectations.evs"]
# connect the evd enery to flow_energy.Einf
M1.connections["evd.eigenvalues"] = ["flow_energy.Einf"]
# remove old evd connection
M1.connections.pop("evd")
# change the connection from flow_energy to output to be output.energy
M1.connections["flow_energy"] = ["output.energy"]
# connect the expectation values to the output as well
M1.connections["Expectations"] = ["output.expectations"]

M1.compile(None, in_shape, verbose=True)

print(M1)

limit = None

post_data = np.load(
    "../../UQ/posterior_full_and_eval_SLK_finer_4000_20000_finalmodel.npz",
    allow_pickle=True,
)
LECs_post = post_data["theta_post"]
if limit is not None:
    print("==================================")
    print("==================================")
    print("WARNING: DEBUG LIMIT ON")
    print("==================================")
    print("==================================")
    LECs_post = LECs_post[:limit]
cD = LECs_post[:, 0]
cE = LECs_post[:, 1]
D2 = np.zeros_like(cD)
F2 = LECs_post[:, 2]

nsamples = len(cD)

# evaluate at saturation point for posterior values of LECs
rho = 0.169
#rho = np.max(X_train_unsc["rho"])
#rho = np.min(X_train_unsc["rho"])
print("Evaluating at rho =", rho)
numSPS = np.inf
s = np.inf
proton_frac = 0.5

# === #

# expand dims, doubling the LEC arrays for N2LO and N3LO evaluation
chiral_order = np.concatenate(
    [np.ones_like(cD) * 2, np.ones_like(cD) * 3], axis=0
)
cD = np.concatenate([cD, cD], axis=0)
cE = np.concatenate([cE, cE], axis=0)
D2 = np.concatenate([D2, D2], axis=0)
F2 = np.concatenate([F2, F2], axis=0)
rho = rho * np.ones_like(cD)
numSPS = numSPS * np.ones_like(cD)
s = s * np.ones_like(cD)
proton_frac = proton_frac * np.ones_like(cD)

# then give batch/feature dimension

X = {
    "LECs": {
        "cD": cD[:, None],
        "cE": cE[:, None],
        "D2": D2[:, None],
        "F2": F2[:, None],
    },
    "chiral_order": chiral_order[:, None],
    "rho": rho[:, None],
    "numSPS": numSPS[:, None],
    "s": s[:, None],
    "proton_frac": proton_frac[:, None],
}

X_sc = xscaler.transform(X)
res = M1(X_sc, max_batch_size=MAX_BATCH_SIZE, verbose=True)
exp, Es_M1_sc = res["expectations"], res["energy"]

# make gs energy prediction for the full model
Es_sc = conformal_model.model(X_sc, max_batch_size=MAX_BATCH_SIZE, verbose=True)
Es = yscaler.inverse_transform(Es_sc)
Es_M1 = yscaler.inverse_transform(Es_M1_sc)
#print("Full model:", Es)
#print("New Model:", Es_M1)

E = yscaler.inverse_transform(exp["E"].reshape(-1, 1)).reshape(-1)

const_exp_sc = (
    exp["H_LO"]
    + exp["V_NLO"]
    + exp["V_N2LOs"][:, 0:1]
    + exp["V_N3LOs"][:, 0:1]
)

#print("const_sc")
#print(const_exp_sc)

# NOTE: the order of the LECs is by ASCII alphabetical:
# D2, F2, cD, cE

# LEC terms
D2_exp_sc = exp["V_N2LOs"][:, 1] + exp["V_N3LOs"][:, 1]
F2_exp_sc = exp["V_N2LOs"][:, 2] + exp["V_N3LOs"][:, 2]
cD_exp_sc = exp["V_N2LOs"][:, 3] + exp["V_N3LOs"][:, 3]
cE_exp_sc = exp["V_N2LOs"][:, 4] + exp["V_N3LOs"][:, 4]

# custom inverse transform, since the bias should only be applied to the const
# term
min_val = yscaler.min_val
max_val = yscaler.max_val
data_min = yscaler.data_min_
data_max = yscaler.data_max_
scale = (max_val - min_val) / (data_max - data_min)
bias = -scale * data_min + min_val
# fully inverse transform the const term
const_exp = ((const_exp_sc - bias) / scale).flatten()

# the inverse transform is usually
# x = (x_scaled - min_val) / (max_val - min_val) * (data_max - data_min) + data_min
# but we ignore and +/- so it's just
# x = x_scaled / (max_val - min_val) * (data_max - data_min)
D2_exp = D2_exp_sc / scale
F2_exp = F2_exp_sc / scale
cD_exp = cD_exp_sc / scale
cE_exp = cE_exp_sc / scale

# now we carefully extract the bias from the LECs from the expectation values
# because each expectation is <c_sc V>,
# we divide by c_sc to get <V>, and then we can subtract off
# +b_i<V> from each exp and add it to the const term
#
# a quick check to know we've done this correctly is that
# D2_exp should be 0.0 since D2 is 0.0
#
# first extract the scale and bias from the LEC scalers
lec_scalers = xscaler.feature_scalers["LECs"]
cmin_vals = {key: lec_scalers[key].min_val for key in lec_scalers}
cmax_vals = {key: lec_scalers[key].max_val for key in lec_scalers}
cdata_mins = {key: lec_scalers[key].data_min_[0] for key in lec_scalers}
cdata_maxs = {key: lec_scalers[key].data_max_[0] for key in lec_scalers}
cscale = {
    key: (cmax_vals[key] - cmin_vals[key])
    / (cdata_maxs[key] - cdata_mins[key])
    for key in lec_scalers
}
cbias = {
    key: -cscale[key] * cdata_mins[key] + cmin_vals[key] for key in lec_scalers
}
# and the scaled LECs
cD_sc = X_sc["LECs"]["cD"][:, 0]
cE_sc = X_sc["LECs"]["cE"][:, 0]
D2_sc = X_sc["LECs"]["D2"][:, 0]
F2_sc = X_sc["LECs"]["F2"][:, 0]

# now we get each <V> by dividing by the scaled LEC
D2_V = D2_exp / D2_sc
F2_V = F2_exp / F2_sc
cD_V = cD_exp / cD_sc
cE_V = cE_exp / cE_sc

# and we can get the bias contribution to each expectation value by multiplying
# the bias by <V>
D2_bias_contrib = cbias["D2"] * D2_V
F2_bias_contrib = cbias["F2"] * F2_V
cD_bias_contrib = cbias["cD"] * cD_V
cE_bias_contrib = cbias["cE"] * cE_V

# then subtract them off and add them to the constant term
D2_exp -= D2_bias_contrib
F2_exp -= F2_bias_contrib
cD_exp -= cD_bias_contrib
cE_exp -= cE_bias_contrib
const_exp += (
    D2_bias_contrib + F2_bias_contrib + cD_bias_contrib + cE_bias_contrib
)
# const_exp = const_exp.reshape(-1)
# D2_exp = D2_exp.reshape(-1)
# F2_exp = F2_exp.reshape(-1)
# cD_exp = cD_exp.reshape(-1)
# cE_exp = cE_exp.reshape(-1)

# separate N2LO and N3LO results
N2LO_exp = np.array(
    [
        const_exp.flatten()[:nsamples],
        cD_exp[:nsamples],
        cE_exp[:nsamples],
        D2_exp[:nsamples],
        F2_exp[:nsamples],
    ]
).T
N3LO_exp = np.array(
    [
        const_exp.flatten()[nsamples:],
        cD_exp[nsamples:],
        cE_exp[nsamples:],
        D2_exp[nsamples:],
        F2_exp[nsamples:],
    ]
).T

E_N2LO = E[:nsamples]
E_N3LO = E[nsamples:]

np.savez(
    f"./ModelFiles/expectation_values_n_{rho[0]:.3f}_posterior.npz",
    N2LO=N2LO_exp,
    N3LO=N3LO_exp,
    E_N2LO=E_N2LO,
    E_N3LO=E_N3LO,
)

exit()
print(N2LO_exp)
print(N3LO_exp)

# print the sum of each
print("N2LO sum:", np.sum(N2LO_exp, axis=1))
print("N3LO sum:", np.sum(N3LO_exp, axis=1))
print("Energy:", E)

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager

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
# set tick width to 2 and length to 10
plt.rcParams["xtick.major.width"] = 2
plt.rcParams["ytick.major.width"] = 2
plt.rcParams["xtick.major.size"] = 10
plt.rcParams["ytick.major.size"] = 10
# set frame width to 2
plt.rcParams["axes.linewidth"] = 2

fig, ax = plt.subplots(figsize=(8, 6))

# plot the expectation values at N2 and N3 LO vs the labels ["cD", "cE", "F2"]
LEC_labels = ["$V_0$", "$c_D$", "$c_E$", "$D_2$", "$F_2$"]

# NxLOexp is [nsamples, 5]
# take the median, 68% CI and 95% CI for each exp term
cis = np.array([0.68, 0.95])
N2LO_exp_med = np.median(N2LO_exp, axis=0)
N3LO_exp_med = np.median(N3LO_exp, axis=0)

N2LO_exp_low = np.quantile(N2LO_exp, 0.5 - cis / 2, axis=0)
N2LO_exp_high = np.quantile(N2LO_exp, 0.5 + cis / 2, axis=0)
N3LO_exp_low = np.quantile(N3LO_exp, 0.5 - cis / 2, axis=0)
N3LO_exp_high = np.quantile(N3LO_exp, 0.5 + cis / 2, axis=0)

N2LO_exp_err_low = N2LO_exp_med - N2LO_exp_low
N2LO_exp_err_high = N2LO_exp_high - N2LO_exp_med
N3LO_exp_err_low = N3LO_exp_med - N3LO_exp_low
N3LO_exp_err_high = N3LO_exp_high - N3LO_exp_med

x = np.arange(len(LEC_labels))
colors = ["C0", "C1"]
markers = ["^", "o"]
lw = 4
ms = 10

for i, ci in enumerate(cis):
    # plot with potentially asymmetric error bars
    ax.errorbar(
        x,
        N2LO_exp_med,
        yerr=[N2LO_exp_err_low[i], N2LO_exp_err_high[i]],
        fmt="^" if i == 0 else "",
        label="N$^2$LO" if i == 0 else None,
        lw=4 if i == 0 else 0,
        ms=10 if i == 0 else 0,
        capsize=5,
        color=colors[0],
        # no eline
        elinewidth=0,
        # set cap width to 4
        capthick=4,
    )
    ax.errorbar(
        x,
        N3LO_exp_med,
        yerr=[N3LO_exp_err_low[i], N3LO_exp_err_high[i]],
        fmt="o" if i == 0 else "",
        label="N$^3$LO" if i == 0 else None,
        lw=4 if i == 0 else 0,
        ms=10 if i == 0 else 0,
        capsize=5,
        color=colors[1],
        # no eline
        elinewidth=0,
        # set cap width to 4
        capthick=4,
    )


# ax.plot(x, N2LO_exp.T, marker="o", label="N$^2$LO", lw=4, ms=10)
# ax.plot(x, N3LO_exp.T, marker="^", label="N$^3$LO", lw=4, ms=10)


ax.set_xticks(x)
ax.set_xticklabels(LEC_labels)
ax.set_ylabel(
    r"$\left\langle \Psi_0^{\mathrm{sat}} \middle| c_i V_i \middle|"
    r" \Psi_0^{\mathrm{sat}} \right\rangle$ [MeV]"
)
ax.legend(fontsize=24)
# hline at 0
ax.axhline(0, color="black", lw=2, ls="--", zorder=0)
plt.tight_layout()
# fig.savefig("expectation_values.png", bbox_inches="tight", dpi=300)
plt.show()
