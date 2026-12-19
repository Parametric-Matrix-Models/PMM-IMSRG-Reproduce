import jax
import jax.numpy as np
import parametricmatrixmodels as pmm
from parametricmatrixmodels.typing import Data
from parametricmatrixmodels.preprocessing import Scaler
from jaxtyping import PyTree
from typing import Dict, Any
import sys


class CustomScaler(pmm.preprocessing.Scaler):
    r"""
    Custom one-way scaler (no inverse transform) for the input parameters to
    the nuclear matter PMM which ensures that certain LECs are zeroed out when
    certain criteria are met:
    - For chiral order < 2, all 3N LECs are zeroed out.
    - For PNM, cD and cE are zeroed out.
    The model does this internally, but applying this as a preprocessing step
    is required for UQ since the distance term will overestimate the
    uncertainty otherwise.
    """

    def __init__(
        self,
        feature_scalers: PyTree[Scaler | None, " Data"] | None = None,
    ):
        """
        Initializes the CustomScaler with the specified feature scalers.

        Parameters
        ----------
            feature_scalers
                A PyTree of scalers, where each scaler corresponds to a
                specific feature in the input data. If None, no scaling will
                be applied to any feature. The structure of the PyTree should
                match the structure of the input data. Features with a scaler
                set to None will not be scaled.
        """
        self.feature_scalers = feature_scalers

    def fit(self, X: Data, y: Data | None = None) -> "CustomScaler":
        """
        Computes the minimum and maximum values for each feature in the data.

        Parameters
        ----------
            X
                Input data to compute the min and max values from.
            y
                Ignored. Present for API consistency by convention.

        Returns
        -------
            self
                The fitted scaler instance.
        """
        if self.feature_scalers is None:
            return self

        def fit_individual(
            scaler: Scaler | None, feature_data: Data
        ) -> Scaler | None:
            if scaler is not None:
                return scaler.fit(feature_data)
            else:
                return None

        self.feature_scalers = jax.tree.map(
            fit_individual,
            self.feature_scalers,
            X,
            is_leaf=lambda x: x is None,
        )
        return self

    def transform(self, X: Data, y: Data | None = None) -> Data:
        """
        Scales the input data to the specified feature range using the
        previously computed min and max values.
        Parameters
        ----------
            X
                Input data to be scaled.
            y
                Ignored. Present for API consistency by convention.
        Returns
        -------
            X_scaled
                The scaled input data.
        """

        # before scaling, get the masks for chiral order < 2 and PNM
        chiral_order_mask = X["chiral_order"] < 2.0
        PNM_mask = X["proton_frac"] == 0.0

        def zero_out_LECs(data: Data) -> Data:
            data["LECs"]["cD"] = np.where(
                chiral_order_mask | PNM_mask, 0.0, data["LECs"]["cD"]
            )
            data["LECs"]["cE"] = np.where(
                chiral_order_mask | PNM_mask, 0.0, data["LECs"]["cE"]
            )
            data["LECs"]["D2"] = np.where(
                chiral_order_mask, 0.0, data["LECs"]["D2"]
            )
            data["LECs"]["F2"] = np.where(
                chiral_order_mask, 0.0, data["LECs"]["F2"]
            )
            return data

        if self.feature_scalers is None:
            return zero_out_LECs(X)

        def transform_individual(
            scaler: Scaler | None, feature_data: Data
        ) -> Data:
            if scaler is not None:
                return scaler.transform(feature_data)
            else:
                return feature_data

        X_scaled = jax.tree.map(
            transform_individual,
            self.feature_scalers,
            X,
            is_leaf=lambda x: x is None,
        )

        # zeroing out the appropriate LECs after scaling, if done before the
        # offset in the LEC scaler would unzero them

        return zero_out_LECs(X_scaled)

    def inverse_transform(
        self, X_scaled: Data, y_scaled: Data | None = None
    ) -> Data:
        raise NotImplementedError(
            "Custom scaler for nuclear matter PMM does not support inverse"
            " transformation."
        )

    def serialize(
        self,
    ) -> Dict[str, Any]:
        """
        Serializes the scaler's state to a dictionary.

        Returns
        -------
            state
                A dictionary containing the scaler's parameters and state.
        """
        if self.feature_scalers is None:
            return {
                "feature_scalers": None,
                "scaler_fulltypenames": None,
                "scaler_typenames": None,
                "scaler_modules": None,
            }
        else:
            serialized_scalers = jax.tree.map(
                lambda scaler: (
                    scaler.serialize() if scaler is not None else None
                ),
                self.feature_scalers,
                is_leaf=lambda x: x is None,
            )
            scaler_fulltypenames = jax.tree.map(
                lambda s: str(type(s)) if s is not None else None,
                self.feature_scalers,
                is_leaf=lambda x: x is None,
            )
            scaler_typenames = jax.tree.map(
                lambda s: s.__class__.__name__ if s is not None else None,
                self.feature_scalers,
                is_leaf=lambda x: x is None,
            )
            scaler_modules = jax.tree.map(
                lambda s: s.__module__ if s is not None else None,
                self.feature_scalers,
                is_leaf=lambda x: x is None,
            )

            return {
                "feature_scalers": serialized_scalers,
                "scaler_fulltypenames": scaler_fulltypenames,
                "scaler_typenames": scaler_typenames,
                "scaler_modules": scaler_modules,
            }

    @classmethod
    def deserialize(
        cls,
        state: Dict[str, Any],
    ) -> "CustomScaler":
        """
        Deserializes the scaler's state from a dictionary.

        Parameters
        ----------
            state
                A dictionary containing the scaler's parameters and state.

        Returns
        -------
            scaler
                An instance of CustomScaler:with the restored state.
        """
        feature_scalers_serial = state.get("feature_scalers", None)
        scaler_typenames = state.get("scaler_typenames", None)
        scaler_modules = state.get("scaler_modules", None)

        if feature_scalers_serial is None:
            return cls(feature_scalers=None)
        else:
            feature_scalers = jax.tree.map(
                lambda scaler_name, scaler_module, scaler_serial: (
                    getattr(
                        sys.modules[scaler_module], scaler_name
                    ).deserialize(scaler_serial)
                    if scaler_serial is not None
                    else None
                ),
                scaler_typenames,
                scaler_modules,
                feature_scalers_serial,
                is_leaf=lambda x: x is None,
            )
            return cls(feature_scalers=feature_scalers)


def get_scalers(
    path,
    filename_base,
    X_train_unsc,
    Y_train_unsc,
    allow_load=False,
    require_load=False,
):
    if require_load:
        allow_load = True
    try:
        if not allow_load:
            raise FileNotFoundError("Loading scalers is not allowed.")
        xscaler = CustomScaler.from_file(
            path + filename_base.replace("SPLIT", "XSCALER")
        )
        yscaler = pmm.preprocessing.MinMaxScaler.from_file(
            path + filename_base.replace("SPLIT", "YSCALER")
        )
    except:
        if require_load:
            raise FileNotFoundError(
                "Scalers not found and loading is required."
            )
        if allow_load:
            print("Scalers not found, creating new ones...")
        else:
            print("Creating scalers...")
        r"""
            LECs are scaled MinMax-ly to [-1, 1]
            rho is scaled MinMax-ly to [-1, 1]
            numSPS is scaled MinMax-ly to [0, 1]
            s is scaled Robustly so that the 0% and 90% quantiles are [0, 1]
            chiral_order is unscaled
            proton_frac is scaled MinMax-ly to [-1, 1]
            Y is scaled MinMax-ly to [-1, 1]
        """
        LEC_scalers = {
            key: pmm.preprocessing.MinMaxScaler(feature_range=(-1, 1))
            for key in X_train_unsc["LECs"].keys()
        }
        rho_scaler = pmm.preprocessing.MinMaxScaler(feature_range=(-1, 1))
        numSPS_scaler = pmm.preprocessing.MinMaxScaler(feature_range=(0, 1))
        s_scaler = pmm.preprocessing.RobustScaler(
            quantile_range=(0.0, 0.9), with_centering=False, with_scaling=True
        )
        chiral_order_scaler = None
        proton_frac_scaler = pmm.preprocessing.MinMaxScaler(
            feature_range=(-1, 1)
        )

        xscaler = CustomScaler(
            feature_scalers={
                "LECs": LEC_scalers,
                "rho": rho_scaler,
                "numSPS": numSPS_scaler,
                "s": s_scaler,
                "chiral_order": chiral_order_scaler,
                "proton_frac": proton_frac_scaler,
            }
        )
        yscaler = pmm.preprocessing.MinMaxScaler(feature_range=(-1, 1))

        xscaler.fit(X_train_unsc)
        yscaler.fit(Y_train_unsc)
        xscaler.save(path + filename_base.replace("SPLIT", "XSCALER"))
        yscaler.save(path + filename_base.replace("SPLIT", "YSCALER"))

    return xscaler, yscaler
