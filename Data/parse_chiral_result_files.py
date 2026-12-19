import numpy as np
import os
import warnings

r"""

Result files for IMSRG with different numshells/num_SPS as well as different
chiral orders. Each file is named according to the following convention:

    ImsrgOutput_N<num_neutrons:d>_Z<num_protons:d>_Rho<density:.2f>_
            NumShells<num_shells:d>_ForceEMN450_d2_f2_NumShells<num_shells:d>\
                    .par:<par_idx>_<... extra superfluous info ...>.txt

par_idx in 1-50 is LO chiral order
        in 51-100 is NLO chiral order
        in 101-150 is NNLO chiral order
        in 151-200 is N3LO chiral order

We will represent the different chiral orders as the integers
    0 for LO
    1 for NLO
    2 for NNLO
    3 for N3LO
    ...

par_idx should then be taken (minus 1) mod 50 to get the actual zero-indexed
parameter set index. This lineno should be loaded from the corresponding
parameter file. Or from the pre-parsed parameter numpy npz file.

In each file, we need to extract the following information:

There is a block in the format of:

+++++++++++++++++++++++++++++++++++
overall configuration
+++++++++++++++++++++++++++++++++++

N....................................................<N:d>
Z.....................................................<Z:d>
numShells............................................<num_shells:d>
rho.............................................<density:f>
temperature.....................................0.00000

From which we need to extract N, Z, numShells, density and make sure numShells
and density match the values in the parameter file. Whether or not N==Z and
Z!=0 tells us if we're in SNM or PNM.

There is a block in the format of:

N2LO 3N related LECs:
---------------------
c1_3N...................-0.146 fm (= -0.740 GeV^{-1})
c3_3N...................-0.712 fm (= -3.610 GeV^{-1})
c4_3N....................0.481 fm (= 2.440 GeV^{-1})

cD.......................<cD:.3f>
cE.......................<cE:.3f>
cD2......................<D2:.3f> fm^4
cF2......................<F2:.3f> fm^4

From which we need to extract cD, cE, D2, F2 and make sure they match the
values loaded from the parameter file.

Finally, there is a block in the format of:

    Flow (s)           E/A          (E+DE2)/A     (E+DE2+DE3)/A     Shanks(1)         Pade         ||Eta[2]||     ||Gammaod||
-------------------------------------------------------------------------------------------------------------------------
<s:f>      <E/A:f>      <(E+DE2)/A:f>     <(E+DE2+DE3)/A:f>   <Shanks(1):f> <Pade:f>    <||Eta[2]||:f>   <||Gammaod||:f>
.
.
.

with an arbitrary number of lines following the header line. From this block,
we need to extract s, E/A, and ||Gammaod|| from each line. These are the
results of the flow.

We will split the results between PNM and SNM.

We then need to combine both the parameters and results into X (features), Y
(targets), and Y_unc (relative uncertainties in targets) arrays. This is only
the raw data, which will be pre-processed later. These arrays are separated by
SNM and PNM.

X should contain:
    [numShells, numSPS, chiralOrderInt, density, cD, cE, D2, F2, s]
Y should contain:
    [E/A]
Y_unc should contain:
    [||Gammaod||]

"""


def read_result_file(
    filepath, param_array, remove_diverged=True, diverge_steps_threshold=1
):
    r"""
        param_array is an array where each row is
    [NumShells, Lineno, NumSPS_SNM, NumSPS_PNM, Density, cD, cE, D2, F2]

    where lineno is zero-indexed and in 0-49

    """
    # first we parse the filename to figure out which parameter set this is as
    # well as what chiral order we're dealing with

    # extract filename
    filename = os.path.basename(filepath)
    # split by underscores
    parts = filename.split("_")
    # extract N, Z, Rho, NumShells
    fn_N = int(parts[1][1:])
    fn_Z = int(parts[2][1:])
    fn_rho = float(parts[3][3:])
    fn_numShells = int(parts[4][9:])
    SNM = fn_N == fn_Z and fn_Z != 0
    if not SNM and fn_Z != 0:
        raise ValueError(
            f"File {filename} has N={fn_N} and Z={fn_Z}, which is not SNM"
            " or PNM"
        )

    # parts[8] is NumShells<numShells>.par:<par_idx>
    par_idx = int(parts[8].split(":")[1])

    # get chiral order and zero-indexed parameter set index
    chiral_order_int = (par_idx - 1) // 50
    param_set_idx = (par_idx - 1) % 50

    # find the corresponding parameters in param_array
    parr_idx = np.where(
        (param_array[:, 0] == fn_numShells)
        & (param_array[:, 1] == param_set_idx)
        & (param_array[:, 4] == fn_rho)
    )[0]

    rho_mismatch = False

    if len(parr_idx) == 0:
        # find the matched set by ignoring density
        parr_idx = np.where(
            (param_array[:, 0] == fn_numShells)
            & (param_array[:, 1] == param_set_idx)
        )[0]
        p_numShells = int(param_array[parr_idx[0]][0])
        p_rho = float(param_array[parr_idx[0]][4])
        # raise ValueError(
        #    f"No matching parameter set found for file {filename}: "
        #    f"Filename has numShells={fn_numShells}, "
        #    f"par_idx={param_set_idx}, density={fn_rho}. "
        #    f"But corresponding parameter set has density={p_rho}."
        # )
        # for now, just warn and continue
        warnings.warn(
            f"No matching parameter set found for file {filename}: "
            f"Filename has numShells={fn_numShells}, "
            f"par_idx={param_set_idx}, density={fn_rho}. "
            f"But corresponding parameter set has density={p_rho}. "
            "Continuing with this parameter set."
        )
        # force fn_rho to match p_rho
        fn_rho = p_rho
        rho_mismatch = True
    elif len(parr_idx) > 1:
        raise ValueError(
            f"Multiple matching parameter sets found for file {filename}"
        )

    params = param_array[parr_idx[0]]

    p_numShells = int(params[0])
    p_numSPS_SNM = int(params[2])
    p_numSPS_PNM = int(params[3])
    p_numSPS = p_numSPS_SNM if SNM else p_numSPS_PNM
    p_rho = float(params[4])
    p_cD = float(params[5])
    p_cE = float(params[6])
    p_D2 = float(params[7])
    p_F2 = float(params[8])
    # verify parameters match
    if p_numShells != fn_numShells:
        raise ValueError(
            f"NumShells mismatch for file {filename}: filename has"
            f" {fn_numShells}, parameter file has {p_numShells}"
        )
    if not np.isclose(p_rho, fn_rho):
        raise ValueError(
            f"Density mismatch for file {filename}: filename has"
            f" {fn_rho}, parameter file has {p_rho}"
        )

    # now we parse the file itself, looking for the relevant blocks
    with open(filepath, "r") as f:
        lines = f.readlines()
    # overall configuration block
    config_start = None
    config_end = None
    # 3N LECs block
    lecs_lines = {}
    # flow results block
    flow_start = None
    flow_end = None

    # find the blocks
    for i, line in enumerate(lines[:-20]):

        # there are two instances of overall configuration block, we want the
        # one with N, Z, numShells, rho
        if config_start is None and line.startswith("overall configuration"):
            # look ahead for N, Z, numShells, rho
            for j in range(i + 1, i + 10):
                if lines[j].strip().startswith("N..."):
                    config_start = j
                if lines[j].strip().startswith("temperature..."):
                    config_end = j
            continue

        if not lecs_lines and line.startswith("N2LO 3N related LECs:"):
            # look ahead up to 15 lines for the lines starting with cD, cE,
            # cD2, cF2
            for j in range(i + 1, i + 16):
                l = lines[j].strip()
                if l.startswith("cD..."):
                    lecs_lines["cD"] = j
                elif l.startswith("cE..."):
                    lecs_lines["cE"] = j
                elif l.startswith("cD2..."):
                    lecs_lines["D2"] = j
                elif l.startswith("cF2..."):
                    lecs_lines["F2"] = j

        if flow_start is None and line.startswith("Flow (s)"):
            flow_start = i + 2
            # the next empty line indicates the end of the flow block
            for j in range(flow_start, len(lines)):
                if lines[j].strip() == "":
                    flow_end = j
                    break

    if (
        config_start is None
        or config_end is None
        or not lecs_lines
        or flow_start is None
        or flow_end is None
    ):
        raise ValueError(
            f"Could not find all necessary blocks in file {filename}"
            f": config_start={config_start}, config_end={config_end},"
            f" lecs_lines={lecs_lines},"
            f" flow_start={flow_start}, flow_end={flow_end}"
        )
        return None, None, None, None

    # parse overall configuration block
    f_N = int(lines[config_start].split(".")[~0].strip())
    f_Z = int(lines[config_start + 1].split(".")[~0].strip())
    f_numShells = int(lines[config_start + 2].split(".")[~0].strip())
    f_rho = float(".".join(lines[config_start + 3].split(".")[-2:]).strip())

    # verify overall configuration matches
    if f_numShells != fn_numShells:
        raise ValueError(
            f"NumShells mismatch in config block for file {filename}:"
            f" filename has {fn_numShells}, config block has {f_numShells}"
        )
    if not np.isclose(f_rho, fn_rho):
        if not rho_mismatch:
            raise ValueError(
                f"Density mismatch in config block for file {filename}:"
                f" filename has {fn_rho}, config block has {f_rho}"
            )
        else:
            # always prefer the rho from the result file
            fn_rho = f_rho
            p_rho = f_rho
    if f_N != fn_N or f_Z != fn_Z:
        raise ValueError(
            f"N or Z mismatch in config block for file {filename}:"
            f" filename has N={fn_N}, Z={fn_Z}, config block has"
            f" N={f_N}, Z={f_Z}"
        )

    # parse 3N LECs block
    f_cD = float(".".join(lines[lecs_lines["cD"]].split(".")[-2:]).strip())
    f_cE = float(".".join(lines[lecs_lines["cE"]].split(".")[-2:]).strip())
    f_D2 = float(
        ".".join(lines[lecs_lines["D2"]].split(".")[-2:]).strip().split(" ")[0]
    )
    f_F2 = float(
        ".".join(lines[lecs_lines["F2"]].split(".")[-2:]).strip().split(" ")[0]
    )

    # verify 3N LECs match to the three decimals present in the file
    if not np.isclose(f_cD, p_cD, atol=1e-3):
        raise ValueError(
            f"cD mismatch in LECs block for file {filename}: parameter file"
            f" has {p_cD}, LECs block has {f_cD}"
        )
    if not np.isclose(f_cE, p_cE, atol=1e-3):
        raise ValueError(
            f"cE mismatch in LECs block for file {filename}: parameter file"
            f" has {p_cE}, LECs block has {f_cE}"
        )
    if not np.isclose(f_D2, p_D2, atol=1e-3):
        raise ValueError(
            f"D2 mismatch in LECs block for file {filename}: parameter file"
            f" has {p_D2}, LECs block has {f_D2}"
        )
    if not np.isclose(f_F2, p_F2, atol=1e-3):
        raise ValueError(
            f"F2 mismatch in LECs block for file {filename}: parameter file"
            f" has {p_F2}, LECs block has {f_F2}"
        )

    # parse flow results block
    s_list = []
    E_list = []
    E_p_DE_p_DE2_p_DE3_list = []
    Gammaod_list = []

    for i in range(flow_start, flow_end):
        line = lines[i]
        parts = line.split()
        s = float(parts[0])
        E_per_A = float(parts[1])
        E_p_DE_p_DE2_p_DE3 = float(parts[3])
        Gammaod_norm = float(parts[7])

        # if remove_diverged is True, we stop parsing when we see Gammaod_norm
        # increase
        if remove_diverged and len(Gammaod_list) > 0:
            if Gammaod_norm > Gammaod_list[-1]:
                if i <= flow_start + diverge_steps_threshold:
                    # diverged on first step, skip this file
                    raise ValueError(
                        f"Flow diverged in file {filename}, skipping file."
                    )
                # print(
                #    f"Detected divergence in file {filename} at s={s:.3f},"
                #    " stopping parse."
                # )
                break

        s_list.append(s)
        E_list.append(E_per_A)
        E_p_DE_p_DE2_p_DE3_list.append(E_p_DE_p_DE2_p_DE3)
        Gammaod_list.append(Gammaod_norm)

    s = np.array(s_list)
    E = np.array(E_list)
    E_p_DE_p_DE2_p_DE3 = np.array(E_p_DE_p_DE2_p_DE3_list)
    Gammaod = np.array(Gammaod_list)

    # make normalized Gammaod as Gammaod(s) / Gammaod(s=0)
    NormedGammaod = Gammaod / Gammaod[0]

    # now take the highest precision values for values that were in the
    # filename, results file, and parameter file (should be the parameter file)
    numShells = p_numShells
    numSPS = p_numSPS
    density = p_rho
    cD = p_cD
    cE = p_cE
    D2 = p_D2
    F2 = p_F2

    # construct X, Y, Y_unc arrays
    X = np.column_stack(
        (
            np.full_like(s, numShells),
            np.full_like(s, numSPS),
            np.full_like(s, chiral_order_int),
            np.full_like(s, density),
            np.full_like(s, cD),
            np.full_like(s, cE),
            np.full_like(s, D2),
            np.full_like(s, F2),
            s,
        )
    )
    Y = E.reshape(-1, 1)

    # Y_unc is [Gammaod, NormedGammaod,abs(E_p_DE_p_DE2_p_DE3 - E)]
    DE2_p_DE3 = np.abs(E_p_DE_p_DE2_p_DE3 - E)
    Y_unc = np.column_stack((Gammaod, NormedGammaod, DE2_p_DE3))

    return SNM, X, Y, Y_unc


def parse_all(
    path, param_array, remove_diverged=True, diverge_steps_threshold=1
):
    # parse all result files in the given path, separating SNM and PNM
    SNM_X_list = []
    SNM_Y_list = []
    SNM_Y_unc_list = []
    PNM_X_list = []
    PNM_Y_list = []
    PNM_Y_unc_list = []

    tot_files = 0
    skipped_files = 0
    parsed_files = 0

    for filename in os.listdir(path):
        if not filename.startswith("ImsrgOutput_"):
            # print(f"Skipping non-result file {filename}")
            continue
        tot_files += 1
        filepath = os.path.join(path, filename)
        try:
            SNM, X, Y, Y_unc = read_result_file(
                filepath, param_array, remove_diverged, diverge_steps_threshold
            )
        except Exception as e:
            # print(f"\n{'-'*40}\nERROR PARSING {filename}:\n\n{e}")
            skipped_files += 1
            continue
        if X is None or Y is None or Y_unc is None:
            # print(f"Skipping file {filename} due to parsing error")
            skipped_files += 1
            continue
        parsed_files += 1
        if SNM:
            SNM_X_list.append(X)
            SNM_Y_list.append(Y)
            SNM_Y_unc_list.append(Y_unc)
        else:
            PNM_X_list.append(X)
            PNM_Y_list.append(Y)
            PNM_Y_unc_list.append(Y_unc)

    SNM_X = np.vstack(SNM_X_list)
    SNM_Y = np.vstack(SNM_Y_list)
    SNM_Y_unc = np.vstack(SNM_Y_unc_list)
    PNM_X = np.vstack(PNM_X_list)
    PNM_Y = np.vstack(PNM_Y_list)
    PNM_Y_unc = np.vstack(PNM_Y_unc_list)

    print("- " * 40)
    print(f"Total files: {tot_files}")
    print(f"Parsed files: {parsed_files} ({parsed_files/tot_files*100:.1f}%)")
    print(
        f"Skipped files: {skipped_files} ({skipped_files/tot_files*100:.1f}%)"
    )

    return SNM_X, SNM_Y, SNM_Y_unc, PNM_X, PNM_Y, PNM_Y_unc


if __name__ == "__main__":
    filepath = "./RawData/WithChiral/ProductionRun_EMN450/"

    # flows that diverge before s=diverge_steps_threshold are discarded
    diverge_steps_threshold = 5

    param_file = "./ChiralData/parsed_IMSRG_parameters_EMN450_d2_f2.npz"
    param_data = np.load(param_file)
    param_array = param_data["params"]

    SNM_X, SNM_Y, SNM_Y_unc, PNM_X, PNM_Y, PNM_Y_unc = parse_all(
        filepath,
        param_array,
        remove_diverged=True,
        diverge_steps_threshold=diverge_steps_threshold,
    )

    # labels for each column in X, Y, Y_unc
    X_labels = [
        "numShells",
        "numSPS",
        "chiralOrderInt",
        "density",
        "cD",
        "cE",
        "D2",
        "F2",
        "s",
    ]
    Y_labels = ["E_per_A"]
    Y_unc_labels = ["Gammaod_norm", "Normed_Gammaod_norm", "DE2_p_DE3_abs"]

    # save to npz files
    np.savez_compressed(
        f"./ChiralData/IMSRG_SNM_EMN450_parsed_results_divthresh_{diverge_steps_threshold}.npz",
        X=SNM_X,
        Y=SNM_Y,
        Y_unc=SNM_Y_unc,
        X_labels=X_labels,
        Y_labels=Y_labels,
        Y_unc_labels=Y_unc_labels,
    )
    np.savez_compressed(
        f"./ChiralData/IMSRG_PNM_EMN450_parsed_results_divthresh_{diverge_steps_threshold}.npz",
        X=PNM_X,
        Y=PNM_Y,
        Y_unc=PNM_Y_unc,
        X_labels=X_labels,
        Y_labels=Y_labels,
        Y_unc_labels=Y_unc_labels,
    )
