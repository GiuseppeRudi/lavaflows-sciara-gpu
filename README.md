# Sciara-fv GPU Lava-Flow Simulation

This project implements a GPU parallel version of the Sciara-fv two-dimensional cellular automata model for lava-flow simulations. Starting from a provided serial/OpenMP reference implementation, the goal is to accelerate the model on modern GPUs and assess performance and scalability across multiple devices.

So, “fv” indicates that the model is based on finite volume principles rather than finite difference or finite element ones.

The simulation reproduces the evolution of lava flows over a discretized domain, using the state variables:

- **Sz** – topographic elevation
- **Sh** – lava thickness
- **ST** – lava temperature
- **Mf** – lava outflows from the central cell to its 8 neighbors

The input dataset corresponds to a realistic case study: the 2006 Mt Etna (Italy) lava-flow event, provided as the initial configuration of the cellular space (topography, initial lava distribution, and temperature).

This repository is developed as a course project for “Massively Parallel Programming on GPUs”, Master’s Degree in Computer Science, University of Calabria (Italy).

## Quick Start

### Prerequisites

- CMake ≥ 3.18
- CUDA Toolkit correctly installed (with `nvcc` in the PATH)
- A C++ compiler with C++20 support
- A compatible NVIDIA GPU and recent GPU drivers

This project uses:
- **C++20** for `.cpp` files  
- **CUDA C++17** for `.cu` files  

---

### Input Data

The simulation requires input files for the 2006 Mt Etna lava-flow scenario. These **must be placed in the folder**:

```text
data/2006
```

There are three ways to provide the input data:

1. **Manual download:** download the `.asc`, `.cfg`, and other input files from the GitHub Release page and place them in the folder above.  
2. **Automatic download using the script:** use the script provided in the `scripts` folder:

```bash
cd scripts
./download_data.sh
```

This script will automatically create the `data/2006` folder (if it does not exist) and download all required input files.

### Build & Run on Linux/macOS

From the project root (where `CMakeLists.txt` is located):


# 1. Create and enter the build directory

```bash
mkdir build
cd build
```

# 2. Configure the project
```bash
cmake .. 
```

# 3. Build the executable

```bash
cmake --build .
```

If the build succeeds, the executable will be in the build directory:

```bash
./sciara_cuda ../data/2006/2006_000000000000.cfg ../data/2006/output_2006 1000 1000 1.0
```


## Project Status

This repository contains the final archived version, a university project developed for academic purposes.

The project is not currently maintained, and the repository has been archived to preserve the final submitted version. The code remains publicly available as part of the project documentation and portfolio. Future work may restart from this codebase if the project is extended or redesigned.
