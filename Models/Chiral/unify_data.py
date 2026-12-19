import jax
import jax.numpy as np
import numpy as onp


def load_and_unify(datapath, filename_base, splits=["TRAIN", "VAL"]):

    # load both matter types and combine them

    Xs = [{} for _ in splits]
    Ys = [{} for _ in splits]
    Y_uncs = [{} for _ in splits]

    Xs_unsc = []
    Ys_unsc = []
    Y_uncs_unsc = []

    for matter_type in ["SNM", "PNM"]:
        filename_base_mt = datapath + filename_base.replace(
            "MATTER_TYPE", matter_type
        )

        for i, split in enumerate(splits):

            usplit = split.upper()
            lsplit = split.lower()

            data = onp.load(
                filename_base_mt.replace("SPLIT", usplit), allow_pickle=True
            )
            X_, Y_, Y_unc_ = (
                data[f"X_{lsplit}"].item(),
                data[f"Y_{lsplit}"],
                data[f"Y_unc_{lsplit}"],
            )

            # convert to jax arrays
            X_ = jax.tree.map(lambda x: np.array(x)[:, None], X_)
            Y_ = np.array(Y_)
            Y_unc_ = np.array(Y_unc_)

            N = Y_.shape[0]

            # proton fraction is 0.0 for pure neutron matter, and 0.5 for
            # symmetric nuclear matter
            if matter_type == "SNM":
                X_["proton_frac"] = 0.5 * np.ones((N, 1), dtype=np.float32)
            else:
                X_["proton_frac"] = np.zeros((N, 1), dtype=np.float32)

                # for PNM, set cD and cE to 0.0 since they are not used
                X_["LECs"]["cD"] = np.zeros((N, 1), dtype=np.float32)
                X_["LECs"]["cE"] = np.zeros((N, 1), dtype=np.float32)

            Xs[i][matter_type] = X_
            Ys[i][matter_type] = Y_
            Y_uncs[i][matter_type] = Y_unc_

    # merge the two matter types
    def concat_leaves(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            return jax.tree.map(concat_leaves, x, y)
        elif isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            return np.concatenate([x, y], axis=0)
        else:
            raise ValueError("Leaves must be both dicts or both arrays")

    for i in range(len(splits)):

        X_unsc = jax.tree.map(concat_leaves, Xs[i]["SNM"], Xs[i]["PNM"])
        Y_unsc = np.concatenate([Ys[i]["SNM"], Ys[i]["PNM"]], axis=0)
        Y_unc_unsc = np.concatenate(
            [Y_uncs[i]["SNM"], Y_uncs[i]["PNM"]], axis=0
        )

        # since the LECs do not have an effect at LO or NLO, zero them out when
        # chiral_order < 2.0
        LO_NLO_mask = X_unsc["chiral_order"] < 2.0
        LEC_keys = X_unsc["LECs"].keys()
        for key in LEC_keys:
            X_unsc["LECs"][key] = np.where(
                LO_NLO_mask, 0.0, X_unsc["LECs"][key]
            )

        Xs_unsc.append(X_unsc)
        Ys_unsc.append(Y_unsc)
        Y_uncs_unsc.append(Y_unc_unsc)

    # return as (X_split0_unsc, Y_split0_unsc, Y_unc_split0_unsc,
    # X_split1_unsc, Y_split1_unsc, Y_unc_split1_unsc, ...)
    packed = tuple(
        [Xs_unsc[i], Ys_unsc[i], Y_uncs_unsc[i]] for i in range(len(splits))
    )
    # flatten the tuple of lists into a single tuple
    packed = tuple([item for sublist in packed for item in sublist])
    return packed
