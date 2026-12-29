# IMSRG-PMM

This repository contains all the code, data, and trained models used in the associated paper. Some scripts aren't meant to be run directly and are instead imported by other scripts. The remainder of this document describes, in order, the scripts needed to reproduce the results in the paper.

All scripts are intended to be run from their respective directories. For example, to run a script `path/to/script.py`, first `cd path/to/` and then run `python script.py`.

The technical/physics details for each of the scripts are described in the paper. This README focuses only on the practical aspects of running the scripts.

## Note on large files

`Models/Chiral/ModelFiles/calibrated_predictions.npz` is too large to be committed to GitHub (>100MB). If you are accessing this repository via GitHub, you will need to download this file manually from the Releases page of this repository and place it in `Models/Chiral/ModelFiles/` before running `Models/Chiral/plot_calibrated_predictions.py`. If you have downloaded this repository from Zenodo, this file is already included.

## Installing

These installation instructions have been verified on Ubuntu 24.04 LTS and Ubuntu 26.04 LTS on x86 CPUs both with and without NVIDIA GPUs with Python versions 3.12 through 3.14. Code in this repository has run successfully on Apple Silicon on ARM. Other platforms (such as AMD GPUs) should work, owing to the cross-platform nature of JAX.

### Virtual Environment

Create a fresh virtual environment and activate it:

```bash
python3 -m venv pmm-imsrg-env
source pmm-imsrg-env/bin/activate
pip install --upgrade pip
```

#### CPU-Only Installation

```bash
pip install -r requirements-cpu.txt
```

#### NVIDIA GPU Installation

```bash
pip install -r requirements-cuda.txt
```

#### AMD GPU Installation

```bash
pip install -r requirements-rocm.txt
```

### A Note on Virtual Environments in Jupyter Notebooks

To use the virtual environment in Jupyter notebooks, before launching Jupyter, run the following command to add the virtual environment to the list of available kernels:

```bash
python -m ipykernel install --user --name=pmm-imsrg-env --display-name="Python (pmm-imsrg-env)"
```

Then, in the Jupyter notebook, select the kernel named `Python (pmm-imsrg-env)`.


## Data Loading and Preprocessing

The raw data files (from IMSRG runs) are in `Data/RawData/WithChiral/ProductionRun_EMN450/`. Each text file is a log of the raw `stdout` from the IMSRG run. All parameters for each run are contained somewhere within each log file. The parsing scripts described below extract all relevant parameters as well as the IMSRG flow.

The already-processed and split data is saved in `Data/ChiralData/` and each file is suffixed by the date they were created `20260301`, to ensure no accidental overwriting or contamination. The processed data is split into training, validation, calibration, and test sets.

To re-process the raw data, run the following Python scripts from the `Data/` directory (`cd Data/` first) in order:

1. `Data/parse_chiral_param_files.py`
2. `Data/parse_chiral_result_files.py`
3. `Data/reformat_and_split_chiral.py` - Must be run twice, with line 34 set to `MATTER_TYPE = "SNM"` for one run and then `MATTER_TYPE = "PNM"` for the other run. Do not modify any other lines.

Note! There are many IMSRG result files that contain no data, diverge too early, or have other issues. The parsing scripts will warn about these files and skip them.

The final script will create the same `.npz` files in `Data/ChiralData/` (for each matter type) that are already present, but with the current date as the suffix. One can verify these files match the pre-existing `20260301` files byte-for-byte with tools like `diff` or `cmp`. It is possible that future JAX versions will change the pseudo-random number generator, which would cause the re-processed files to differ from the pre-existing files. In that case, the pre-existing files should be used for training and evaluation for reproducibility.

Two additional scripts are provided to analyze and visualize properties of the data:

1. `Data/estimate_resources.py` - Estimates the computing resources used for the IMSRG runs, based on `slurm` logs in each run file and statistics and estimates of the computing hardware.
2. `Data/plot_splits.py` - Generates `dataset_splits_by_features.pdf`, which is Figure 3 in the paper.

## Hyperparameter Tuning, Training, Calibration, and Evaluation

All scripts for hyperparameter tuning, training, and evaluation are in the `Models/Chiral/` directory. Training the model, and especially hyperparameter tuning, is (relatively) computationally expensive. It requires about 1 day on an Nvidia A2000 12GB GPU. For this reason, the results of the hyperparameter tuning and training are already provided in the `Models/Chiral/ModelFiles/` directory, and can be used to reproduce the results in the paper without having to re-run either the hyperparameter tuning or training. Skip past the hyperparameter tuning section and go directly to the evaluation section if you want to use the pre-trained model.

Data re-scaling is performed "just-in-time" and handled by the `Models/Chiral/scalers.py` script. If the saved scalers requested are not found, they will be automatically created and saved to the `Models/Chiral/ModelFiles/` directory. For certain scripts, like evaluation and final use, the scalers are required to be present first to ensure no data leakage occurs.

### Hyperparameter Tuning

`Models/Chiral/tune_hyperparams.py` is the script that performs a partial grid-search over the hyperparameter space. This is done in three stages (coarse, medium, and fine). At the end of each stage, the results are saved in `Models/Chiral/ModelFiles/`. If the script sees that the results for a given stage already exists, it will load the results and skip re-running that stage. With all three stage's results already present in `Models/Chiral/ModelFiles/`, the script will simply print out the raw dictionaries of results for each stage.

### Training

`Models/Chiral/train_pmm.py` is the script that performs a final production training of a PMM model with hyperparameters specified at the top of the script. The parameters in the script as provided are the best hyperparameters found from the hyperparameter tuning stage. This script will save the trained model to `Models/Chiral/ModelFiles/pmm_model_UNIFIED.npz` and also save some plots of training and validation statistics to the current directory.

### Calibration

`Models/Chiral/calibrate_pmm.py` is the script that "conformalizes" the PMM model. It loads the trained PMM model, training features, and calibration data, and performs the conformalization procedure described in the paper. The conformalized model is saved to `Models/Chiral/ModelFiles/conformal_model_UNIFIED.npz`.

### Evaluation

`Models/Chiral/test_calibrated_model.py` uses the conformalized PMM to make predictions for all points in the training, validation, calibration, and test sets. It saves the predictions to `Models/Chiral/ModelFiles/calibrated_predictions.npz`.

`Models/Chiral/plot_calibrated_predictions.py` loads these predictions and generates `predicted_vs_true.pdf` and `model_coverage.pdf`, which are Figures 4 and 5 in the paper.

## Use as an Emulator

### Saturation Properties of 3N Forces

`Models/Chiral/sample_saturation_points.py` uses the trained, conformalized PMM to emulate `s = inf` IMSRG results for 20,000 random samples of the 3N LECs considered in the paper. The distribution of these samples is uniform over the ranges specified around line 84 in the script. Running once with `cD_range=(-5.0, 5.0)`, `cE_range=(-5.0, 5.0)`, `D2_range=(-0.0, 0.0)`, and `F2_range=(-5.0, 5.0)` and once with `cD_range=(-5.0, 5.0)`, `cE_range=(-5.0, 5.0)`, `D2_range=(-0.0, 0.0)`, and `F2_range=(-0.0, 5.0)` (no other parameters changed) will save the necessary results to `Models/Chiral/ModelFiles/` to reproduce Figure 6 in the paper.

The script `Plot/Chiral/plot_coester.py` itself reads these results and generates `coester_plot.pdf`, which is Figure 6 in the paper.

### Variations of cD and cE about the triton binding energy

`UQ/uq_snm_gp.ipynb` generates 10,000 $(c_D, c_E)$ pairs by sampling 100 curves from the Gaussian process (GP) described in Eq. (42) of the paper, whose mean function is given by the $c_D$–$c_E$ correlation curve associated with the triton binding energy. Each curve is evaluated at 100 equally spaced $c_D$ values over the interval $[-5,5]$. The original GP samples used in the paper are provided in `UQ/lec_gp.npz` to ensure reproducibility.

The notebook uses the trained, conformalized PMM to predict the symmetric nuclear matter (SNM) equation of state (EOS) at all four chiral orders for each of the 10,000 LEC pairs. The predicted EOSs and associated conformal intervals are saved to `UQ/energy_orders_and_cis_gp_finalmodel.npz`. Due to its large size, this file is not included in the GitHub repository and must be generated by running the notebook. These results are then used to construct the uncertainty bands accounting for LEC, emulator, and EFT truncation uncertainties and reproduce Figure 7 in the paper.

The notebook also evaluates the corresponding saturation properties for the GP-generated LEC samples and saves the results to `UQ/satprop_eval_GP_finalmodel.npz`. This file is already provided in the repository. The script `Plots/CornerPlots/cornerplots-GP.py` reads these results and generates `lecs_GP.pdf` and `prop_GP.pdf`, the second of which is Figure 8 in the paper.

### Calibrating 3N forces to empirical saturation properties with emulator uncertainties and propagating LEC uncertainties to the EOS

`UQ/inference.ipynb` performs Bayesian inference of the 3N LECs $(c_D, c_E, F_2)$ using empirical constraints on the five saturation properties $(n_{\mathrm{sat}}, E_{\mathrm{sat}}, S, L, K)$ while accounting for emulator uncertainties. The posterior distribution of the LECs is sampled using `emcee` with 32 walkers, 4,000 burn-in steps, and 20,000 production steps per walker, yielding a total of 640,000 posterior samples.

The notebook subsequently evaluates the corresponding saturation properties and saves the full set of posterior LEC samples and the evaluated saturation properties to `UQ/posterior_full_and_eval_SLK_finer_4000_20000_finalmodel.npz`. As generating these results is computationally expensive, this file is already provided in the repository, allowing users to reproduce the subsequent figures without running `UQ/inference.ipynb`. The script `Plots/CornerPlots/cornerplots.py` reads these results and generates `lecs.pdf` and `prop.pdf`, which are Figures 9 and 10 in the paper.

`UQ/uq_snm_posterior.ipynb` selects 10,000 posterior LEC samples to propagate the LEC uncertainties to the SNM EOS. The original subset of posterior samples used in the paper is provided in `UQ/lec_posterior_finalmodel.npz` to ensure reproducibility. The notebook uses the trained, conformalized PMM to predict the SNM EOS at all four chiral orders for each of these samples and saves the predicted EOSs and associated conformal intervals to `UQ/energy_orders_and_cis_posterior_snm_finalmodel.npz`. Due to its large size, this file is not included in the GitHub repository and must be generated by running the notebook. These results are then used to construct the uncertainty bands and reproduce Figure 11 in the paper.

`UQ/uq_pnm_posterior.ipynb` follows the same procedure for pure neutron matter (PNM), using the same 10,000 posterior LEC samples provided in `UQ/lec_posterior_finalmodel.npz`. The predicted PNM EOSs and associated conformal intervals at all four chiral orders are saved to `UQ/energy_orders_and_cis_posterior_pnm_finalmodel.npz`. This file is also not included in the GitHub repository due to its large size. The notebook constructs the corresponding uncertainty bands and reproduces Figure 12 in the paper.

Finally, the script `Models/Chiral/ham_expectation_values_posterior.py` reads the posterior samples from `UQ/posterior_full_and_eval_SLK_finer_4000_20000_finalmodel.npz` and computes the expectation values of various parts of the emulated Hamiltonian for the density specified in the `rho = ` line around line 636 of the script. The three density values used in Figure 13 in the paper are the minimum and maximum densities sampled (0.08 and 0.24 [fm^-3]) and the median saturation density from the posterior samples (0.169 [fm^-3]) and lines for all three of these values are provided. Simply comment or uncomment the appropriate lines. The results are saved to `Models/Chiral/ModelFiles/expectation_values_n_<rho>_posterior.npz`.

The script `Models/Chiral/plot_expectation_values_posterior.py` reads **all three** of these result files and generates `expectation_values.pdf`, which is Figure 13 in the paper.
