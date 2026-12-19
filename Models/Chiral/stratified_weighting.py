import jax.numpy as np
import jax


def get_stratified_weights(X_train, X_val):
    # weight each point in both the training and validation sets according to
    # the fraction of points in the same chiral order and proton fraction bin
    # in the training set

    chiral_orders = np.sort(np.unique(X_train["chiral_order"][:, 0])).tolist()

    masks = {
        "PNM": {
            co: (X_train["proton_frac"][:, 0] <= 0.0)
            & (X_train["chiral_order"][:, 0] == co)
            for co in chiral_orders
        },
        "SNM": {
            co: (X_train["proton_frac"][:, 0] > 0.0)
            & (X_train["chiral_order"][:, 0] == co)
            for co in chiral_orders
        },
    }

    val_masks = {
        "PNM": {
            co: (X_val["proton_frac"][:, 0] <= 0.0)
            & (X_val["chiral_order"][:, 0] == co)
            for co in chiral_orders
        },
        "SNM": {
            co: (X_val["proton_frac"][:, 0] > 0.0)
            & (X_val["chiral_order"][:, 0] == co)
            for co in chiral_orders
        },
    }

    N_PNM_by_co = {co: np.sum(masks["PNM"][co]) for co in chiral_orders}
    N_SNM_by_co = {co: np.sum(masks["SNM"][co]) for co in chiral_orders}

    N_TOT = X_train["chiral_order"].shape[0]

    check_sum = np.sum(sum(N_PNM_by_co.values()) + sum(N_SNM_by_co.values()))
    assert (
        check_sum == N_TOT
    ), f"Check sum {check_sum} does not match total number of samples {N_TOT}"

    w_PNM_by_co = {co: N_PNM / N_TOT for co, N_PNM in N_PNM_by_co.items()}
    w_SNM_by_co = {co: N_SNM / N_TOT for co, N_SNM in N_SNM_by_co.items()}

    # internally the weights are used by 1/w^2, so we sqrt that here
    w_PNM_by_co = {co: np.sqrt(w_PNM) for co, w_PNM in w_PNM_by_co.items()}
    w_SNM_by_co = {co: np.sqrt(w_SNM) for co, w_SNM in w_SNM_by_co.items()}

    weights = np.zeros(X_train["chiral_order"].shape[0], dtype=np.float32)
    val_weights = np.zeros(X_val["chiral_order"].shape[0], dtype=np.float32)
    for co in chiral_orders:
        weights += np.where(masks["PNM"][co], w_PNM_by_co[co], 0.0)
        weights += np.where(masks["SNM"][co], w_SNM_by_co[co], 0.0)
        val_weights += np.where(val_masks["PNM"][co], w_PNM_by_co[co], 0.0)
        val_weights += np.where(val_masks["SNM"][co], w_SNM_by_co[co], 0.0)

    return weights, val_weights
