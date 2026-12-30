# PairBeamFEL
Simulation and analysis tools for pair-beam free-electron laser (FEL): 3D particle-in-cell (PIC) approach in the Lorentz-boosted frame with integrated near- and far-field radiation diagnostics.

## Repository structure

This repository provides the simulation inputs, customized PIC source components, and post-processing scripts used for the numerical study in [arXiv:2603.15407](https://doi.org/10.48550/arXiv.2603.15407). It is organized into four main folders:

### 1. `Smilei/`

#### 1.1. `src/`
This directory contains the **modified SMILEI source code** used for the FEL simulations. It corresponds to a customized implementation of the [public PIC code](https://github.com/SmileiPIC/Smilei) in which the standard source has been extended to support the simulation workflow required for pair-beam FEL studies. In particular, the modified version is intended to handle:

- **Lorentz-boosted undulator-field treatment** for efficient boosted-frame FEL modeling,
- **custom bunch initialization** for electron-only and electron-positron beam configurations in bunch rest frame,
- integration of the **[RaDiO](https://www.sciencedirect.com/science/article/pii/S0010465522003538)-based radiation diagnostic workflow**,
- coupling to the near-field / far-field diagnostic strategy used throughout the paper

Only the relevant source subtree is included here, so this folder should be understood as the code-level component of the reproducibility package rather than as a standalone re-distribution of the full upstream [SMILEI]((https://github.com/SmileiPIC/Smilei)) project.

#### 1.2. `MODIFICATIONS.md`
This file briefly lists the summary of changes, so the differences between the customized and baseline (v5.1) Smilei source code.

#### 1.3. `SLURM_run.sh`
Example batch script for running a job with SLURM manager at high-performance cluster (HPC) in Max Planck Institute for Nuclear Physics. This file should not be considered as reference; it is just a demonstration to show how we use SLURM workload manager while running the Smilei executable with multiple tasks & cores efficiently.

### 2. `Analysis_Scripts/`
This directory contains the **Python post-processing and figure-generation scripts**:

- `draft_figures_UV.py`
- `draft_figures_Xray.py`
- `draft_figures_gamma.py`
- `draft_figures_hardXray.py`


These scripts are intended for analysis of the simulation outputs corresponding to the [paper figures](https://doi.org/10.48550/arXiv.2603.15407) and include FEL-relevant diagnostics such as beam distributions, power evolution, field structure, and radiation observables. The scripts directly use the **SMILEI Python diagnostics interface (`happi`)** and are written for post-processing previously generated simulation data rather than for fully self-contained execution out of the box. In their current form, they also contain user-side path definitions to simulation result directories, which should be adapted manually before reuse.

At the repository level, these analysis scripts correspond to the paper figure generation workflow for **Fig. 1 to Fig. 4** of [arXiv:2603.15407](https://doi.org/10.48550/arXiv.2603.15407), respectively.

In addition, the script called `FEL_1D_LSC_metric.py` located under this directory corresponds to the linearized one-dimensional FEL eigenvalue analysis of each simulation setup. Output numerical values match with the quoted ones in the main manuscript, such as the estimated resonant wavelength, pierce parameter, gain length, cooperation length, saturation power, and LSC metric. All setup parameters are preserved within the comment section at the bottom of the script. 

### 3. `Namelist_Files/`
This directory contains the **input SMILEI namelist files** used to run the different simulation scenarios discussed in the main text of the manuscript:

#### UV regime
- `namelist_UV_ellipsoidal_e.py`
- `namelist_UV_ellipsoidal_ep.py`
- `namelist_UV_pancake_e.py`
- `namelist_UV_pancake_ep.py`

These files correspond to the **UV regular and pancake bunch-shape configurations**, including both **electron-only** (`e`) and **pair-beam** (`ep`) realizations.

#### X-ray regime
- `namelist_Xray_e.py`
- `namelist_Xray_ep.py`
- `namelist_Xray_longerbunch_e.py`
- `namelist_Xray_longerbunch_ep.py`

These files correspond to the **X-ray scenarios**, including **two different current configurations**, again for both electron-only and pair-beam cases.

#### Gamma-ray regime
- `namelist_gamma_e.py`
- `namelist_gamma_ep.py`

These files correspond to the **gamma-regime proof-of-principle simulations** for the electron-only and pair-beam configurations.

#### Hard X-ray regime
There is also `hard_Xray` subfolder here, which includes all namelist files that have been used to simulate `20 kA` & `1 MA` spike current scenarios in hard X-ray regime together with robustness tests such as positron quality degradation, overlap shift and charge imbalance. 

The namelists are not generic placeholder inputs: they explicitly document a **Lorentz-boosted SASE FEL setup**, including boosted-frame transformation logic, bunch initialization from lab-frame parameters, prescribed-field handling for the undulator, and external far-field radiation detector support.

### 4. `Demo/`
This directory contains a reduced infrared-regime demonstration case, including a Smilei namelist, a corresponding lightweight post-processing script, precomputed Smilei output data, and reference diagnostic results. The demo is intended as a numerical functionality test of the customized workflow — including the Lorentz-boosted-frame setup, internal undulator-field treatment, and complementary diagnostics — rather than as a physically meaningful FEL simulation.


## Scenario-to-figure mapping

The repository content is organized to match the simulation campaign reported in the [paper](https://doi.org/10.48550/arXiv.2603.15407):

- **UV regime (regular- and pancake-shape bunches)** → corresponding to the UV comparison figure (`Fig. 1`),
- **X-ray regime (high-current bunches)** → corresponding to the X-ray demonstration figure (`Fig. 2`),
- **gamma regime** → corresponding to the multi-slice gamma-ray figure (`Fig. 3`),
- **hard X-ray regime** → corresponding to the regime assessment with robustness control in the hard X-ray figure (`Fig. 4` in the End Matter),

## Notes on use

### Simulation code & SMILEI run
The `Smilei/src/` directory contains the **modified version of the SMILEI source code** used in this work. Users intending to reproduce or extend the simulations presented in [arXiv:2603.15407](https://doi.org/10.48550/arXiv.2603.15407) should treat it as a customized FEL-oriented SMILEI source tree as a code replacement. Build, runtime environment, and external dependencies should therefore be configured following the corresponding SMILEI repo used by the authors (see the public [SMILEI installation page](https://smileipic.github.io/Smilei/Use/installation.html)). Input namelist files under `Namelist_Files/` can be used to run simulations, and corresponding [SMILEI run page](https://smileipic.github.io/Smilei/Use/run.html) should be followed how to forward those input files to the executable binary for each above-mentioned scenario.

### Post-processing
The analysis scripts are designed for **diagnostics analysis and figure generation** from existing simulation outputs. In particular:

- they rely on the **[SMILEI diagnostics Python interface (Happi)](https://smileipic.github.io/Smilei/Use/post-processing.html)**,
- they may require local adjustment of file paths to simulation result directories,
- they are intended to be used with simple commandline: `python [script_name]`.

## System requirements

### Baseline code

The customized PIC source tree in `Smilei/src/` is based on the public Smilei `v5.1` source code.

- Upstream baseline: [Smilei v5.1](https://github.com/SmileiPIC/Smilei/releases/tag/v5.1)
- Upstream tag commit: [`438d43d8ab727d02dd8f4402c50393343e871b99`](https://github.com/SmileiPIC/Smilei/commit/438d43d8ab727d02dd8f4402c50393343e871b99)
- Local modifications: FEL-oriented extensions for the Lorentz-boosted undulator setup, bunch initialization, and far-field radiation-diagnostic workflow used in this work.

The full upstream Smilei package is not redistributed here. Users should first obtain and build the public Smilei v5.1 release following the official Smilei installation instructions, then replace the upstream `src/` directory by the customized `Smilei/src/` directory provided in this repository.

### Software dependencies

The code follows the Smilei v5.1 build system and therefore requires the standard Smilei dependencies, including a C++11 compiler, MPI, parallel HDF5, and Python 3. For post-processing, the analysis scripts require Python packages used by the Smilei `happi` interface and by the figure scripts, including `numpy`, `h5py`, `scipy`, and `matplotlib`.

For the full and platform-specific dependency list, see the official [Smilei installation documentation]((https://smileipic.github.io/Smilei/Use/installation.html)).

### Hardware requirements

The analysis scripts can be executed on a standard desktop or laptop once the corresponding simulation output files are available.

The full 3D PIC simulations reported in the manuscript are high-performance-computing simulations and are not intended to be reproduced on a normal desktop computer. The exact runtime depends on the machine, MPI/OpenMP configuration, and selected namelist.

## Installation guide

### 1. Build the upstream Smilei v5.1 code

First, install and test the public Smilei v5.1 release using the official Smilei documentation. A typical CPU build on a recent Linux desktop or workstation takes approximately 5–20 minutes after dependencies are installed. Installation of MPI/HDF5 dependencies may take longer and is system-dependent.

Example:

```bash
git clone https://github.com/SmileiPIC/Smilei.git Smilei_v5.1
cd Smilei_v5.1
git checkout v5.1
make -j 4
make happi
```
The command `make happi` installs the Smilei Python post-processing interface so that `import happi` works from Python. Check the corresponding page for [post-process](https://smileipic.github.io/Smilei/Use/post-processing.html), and also related [Happi installation section](https://smileipic.github.io/Smilei/Use/installation.html#installmodule). Additionally, Smilei’s documentation says compilation is done with `make`, and parallel compilation can be applied by providing the number of cores to the `make` command via `-j` parameter. 

### 2. Replace the source tree by the customized PairBeamFEL source

After confirming that the upstream Smilei v5.1 build works, replace the upstream `src/` directory with the customized source tree provided here:

```bash
cp -r /path/to/PairBeamFEL/Smilei/src /path/to/Smilei_v5.1/
cd /path/to/Smilei_v5.1
make clean
make -j 4
make happi
```
The resulting `smilei` executable is the customized executable used with the namelists in this repository.

## Instructions for use

The complete workflow has three stages.

- **Stage 1**: Produce a customized `smilei` executable
  - build and test Smilei v5.1 by [installing its public release](https://smileipic.github.io/Smilei/Use/installation.html) and confirm that the default executable builds correctly (see `Installation Guide` section)
  - replace the upstream Smilei src/ directory by the customized source tree supplied in this repository (see `Installation Guide` section)
- **Stage 2**: Run a simulation namelist
  - launch the Smilei simulation by passing one of the namelist files in `Namelist_Files/` for a given scenario to the `smilei` executable
  - for production simulations, choose the MPI/OpenMP layout appropriate for the available HPC system --> example sbatch job file in `Smilei/` subfolder (`SLURM_run.sh`) is also provided for demonstration which has been used in HPC of the Max Planck Institute for Nuclear Physics via `SLURM Workload Manager`. For your specific system requirements, also check the corresponding [Smilei run page](https://smileipic.github.io/Smilei/Use/run.html).
    Example:
```
      mkdir run_UV_pancake_ep
      cd run_UV_pancake_ep
      cp /path/to/PairBeamFEL/Namelist_Files/namelist_UV_pancake_ep.py .
      mpirun -n 64 /path/to/Smilei_v5.1/smilei namelist_UV_pancake_ep.py
```
- **Stage 3**: Analyze the output and generate figures
  - running the post-processing scripts on existing Smilei output directories to reproduce the manuscript-style figures from previously generated simulation data requires to load `happi` module. If `import happi` does not work in your case, then you should try to execute the `Diagnostics.py` script as explained [here](https://smileipic.github.io/Smilei/Use/installation.html#install-the-happi-module). You can do that by adjusting one of the path variables `diagnostics_script_local`, `diagnostics_script_mount`, or `diagnostics_script_HPC` (if exists) within these analysis scripts by simply setting it to the absolute path of your `Diagnostics.py`.
  - before running the corresponding analysis script, edit the absolute path elements via variable `simulation_results_paths` (if exists) near the beginning of the script so that they point to the correct local Smilei output directory in your workspace.
  - execute the corresponding analysis script simply via `python` command. Expected runtime on a normal desktop or workstation is typically less than a few minutes per script, assuming the required Smilei output files are already available locally. At present, the repository provides the scripts and namelists only but not the full Smilei output datasets due to the file-size constraints. A reference dataset suitable for testing the analysis pipeline will be provided with the archival link. With the purpose of generating such figures (from Fig. 2 to Fig. 5, respectively):
```
       python Analysis_Scripts/draft_figures_UV.py
       python Analysis_Scripts/draft_figures_Xray.py
       python Analysis_Scripts/draft_figures_gamma.py
       python Analysis_Scripts/draft_figures_hardXray.py
```


## Demo

The `Demo/` directory provides a lightweight end-to-end demonstration of the customized `PairBeamFEL` workflow. It is intended to let users test the main code components on a normal desktop or laptop, without running the full production-scale simulations reported in the paper.

The demo is deliberately reduced in size. It should be understood as a **numerical functionality test**, not as a physically meaningful FEL configuration. In particular, the Infrared-regime parameters and reduced resolution are chosen to make the simulation and post-processing fast enough for local testing. The purpose is to demonstrate that the customized Smilei executable can

* run a Lorentz-boosted-frame FEL-type setup,
* use the internally implemented prescribed undulator field,
* produce standard Smilei diagnostics,
* produce the complementary radiation-diagnostic output used by the customized workflow,
* and post-process the resulting data with the provided Python analysis script.

The directory is organized as follows:

* `Demo/namelist_demo.py` --> reduced Smilei namelist for the demonstration run.

* `Demo/analysis_demo.py` --> Python post-processing script for analyzing the demo output.

* `Demo/simulation_data/` --> precomputed Smilei output from the reduced demo simulation. This allows users to test the analysis step directly without rerunning the simulation.

* `Demo/diagnostics/` --> example analysis results generated from the demo data.

### Option 1: run the reduced demo simulation

After building the customized Smilei executable as described in the installation section, the demo simulation can be launched by passing the demo namelist to the executable. For example:

```
cd /path/to/PairBeamFEL/Demo
mkdir demo_run
cd demo_run
cp ../analysis_demo.py .
mkdir simulation_data
cd simulation_data
cp ../../namelist_demo.py .
mpirun -n 8 /path/to/custom_Smilei_v5.1/smilei namelist_demo.py
```

The expected runtime is approximately 10 minutes on a recent desktop or laptop using 8 CPU cores. The exact runtime depends on the compiler, MPI/OpenMP configuration, processor, and HDF5 filesystem performance.

After the run, the Smilei output can be analyzed with the postprocessing script which will directly process the data within the `simulation_data` subfolder (as a hardcoded way) which should be at the same level with that script like the way it is provided in Demo/ folder.

```
cd ..
python analysis_demo.py
```

If needed, edit the path variables `diagnostics_script_local`, `diagnostics_script_mount`, or `diagnostics_script_HPC` within the analysis script by simply setting it to the absolute path of your `Diagnostics.py` in case `import happi` does not work (as explained [here](https://smileipic.github.io/Smilei/Use/installation.html#install-the-happi-module)).

### Option 2: analyze the precomputed demo data

Users who only want to test the Python post-processing workflow can skip the simulation step and directly analyze the precomputed data distributed in
`Demo/simulation_data/`. From the repository root, run
```
cd /path/to/PairBeamFEL/Demo
mkdir demo_run
cp -a simulation_data/ demo_run/
cp analysis_demo.py demo_run/
cd demo_run
python analysis_demo.py
```

The expected runtime of the analysis step is typically less than a minute on a normal desktop or laptop.

The expected output is a set of diagnostic plots for 2-d field images and far-field detector output corresponding to the reduced demo case. These results are provided also as a reference output in `Demo/diagnostics/`.


## Attribution
**PairBeamFEL** is a scientific project. If you present and/or publish scientific results that benefit from it, we ask you to set a reference to show your support. At present, this can be achieved inquiring 

- [CITATION.md](https://raw.githubusercontent.com/QuantumPlasmaMPIK/PairBeamFEL/refs/heads/main/CITATION.md)

or by simply adding

"Erciyes, Ç., Keitel, C. H., & Tamburini, M., arXiv preprint arXiv:2603.15407 (2026)"

to the references' list of your work. Thank you for your understanding and support!

## Software License
**PairBeamFEL** is licensed under the **GPLv3**.

