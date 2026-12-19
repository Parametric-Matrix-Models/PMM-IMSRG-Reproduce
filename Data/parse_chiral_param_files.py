import numpy as np
import os

"""
Parses the IMSRG parameter files for PNM/SNM for different values of
NumShells/NumSingleParticleStates and chiral order.

For each chiral order, the dataset contains 50 parameter sets defined by
density, cD, cE, D2, and F2 for each of the numshells values. The 50 parameter
sets are consistent across different chiral orders.

To map numshells to numsingleparticlestates:

    For SNM:
        NumShells 5-15, 20, 25 -> NumSPS 588, 684, 716, 812, 1004, 1028, 1220,
                                            1364, 1460, 1556, 1748, 2476, 3388

    For PNM the corresponding NumSPS values are half of those for SNM.

Since this script only parses the parameter files, it does not need to consider
the chiral order (since the parameter sets are consistent across orders).

The files are named as `par_<interaction>_d2_f2_NumShells<numshells>.txt`.
"""

# path to the directory containing parameter files
param_dir = "RawData/WithChiral/ProductionRun_EMN450/parameters_EMN450_d2_f2"

# get all parameter files in the directory
param_files = [
    f
    for f in os.listdir(param_dir)
    if f.startswith("par_EMN450_d2_f2_NumShells")
]

# get the list of numshells values from the filenames
numshells_values = sorted(
    list(
        set(int(f.split("NumShells")[1].split(".txt")[0]) for f in param_files)
    )
)

# mapping from numshells to numSPS
numshells_to_numSPS_SNM = {
    5: 588,
    6: 684,
    7: 716,
    8: 812,
    9: 1004,
    10: 1028,
    11: 1220,
    12: 1364,
    13: 1460,
    14: 1556,
    15: 1748,
    20: 2476,
    25: 3388,
}
numshells_to_numSPS_PNM = {
    k: v // 2 for k, v in numshells_to_numSPS_SNM.items()
}

# for each file/numshells, parse the parameters and store them in an array
# formatted as (numshells, lineno [0-indexed],
#                   numSPS_SNM, numSPS_PNM, density, cD, cE, D2, F2)
all_params = []

for numshells in numshells_values:
    filename = f"par_EMN450_d2_f2_NumShells{numshells}.txt"
    filepath = os.path.join(param_dir, filename)

    # read the parameter file
    data = np.loadtxt(filepath)

    # extract parameters
    densities = data[:, 0]
    cD_values = data[:, 1]
    cE_values = data[:, 2]
    D2_values = data[:, 3]
    F2_values = data[:, 4]
    lineno = np.arange(len(densities))

    numSPS_SNM = numshells_to_numSPS_SNM[numshells]
    numSPS_PNM = numshells_to_numSPS_PNM[numshells]

    for i in range(len(densities)):
        all_params.append(
            [
                numshells,
                lineno[i],
                numSPS_SNM,
                numSPS_PNM,
                densities[i],
                cD_values[i],
                cE_values[i],
                D2_values[i],
                F2_values[i],
            ]
        )

# conver to numpy
all_params = np.array(all_params)

# make header (list of str) for the columns
header = [
    "NumShells",
    "Lineno",
    "NumSPS_SNM",
    "NumSPS_PNM",
    "Density",
    "cD",
    "cE",
    "D2",
    "F2",
]

# save as npz
np.savez(
    "ChiralData/parsed_IMSRG_parameters_EMN450_d2_f2.npz",
    params=all_params,
    header=header,
)
