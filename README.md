This project implements a GPU parallel version of the Sciara-fv two-dimensional cellular automata model for lava-flow simulations. Starting from a provided serial/OpenMP reference implementation, the goal is to accelerate the model on modern GPUs and assess performance and scalability across multiple devices.

So, “fv” indicates that the model is based on finite volume principles rather than finite difference or finite element ones.



The simulation reproduces the evolution of lava flows over a discretized domain, using the state variables:

Sz – topographic elevation

Sh – lava thickness

ST – lava temperature

Mf – lava outflows from the central cell to its 8 neighbors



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

### Build & Run on Linux/macOS

From the project root (where `CMakeLists.txt` is located):

```bash
# 1. Create and enter the build directory
mkdir build
cd build

# 2. Configure the project
cmake .. -DCMAKE_BUILD_TYPE=Release

# 3. Build the executable
cmake --build . --config Release -j$(nproc)
```

If the build succeeds, the executable will be in the build directory:

```bash
./Heat_Transfer_CUDA
```

(Add any command-line arguments if your main.cu expects them.)
