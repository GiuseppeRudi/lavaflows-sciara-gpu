<div align="center">

# Sciara-fv2 CUDA

### GPU-parallel lava-flow simulation and performance engineering study

[![Project status: archived](https://img.shields.io/badge/project%20status-completed%20%26%20archived-6c757d)](#project-status)
[![CUDA C++17](https://img.shields.io/badge/CUDA-C%2B%2B17-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![CMake 4.0+](https://img.shields.io/badge/CMake-4.0%2B-064F8C?logo=cmake&logoColor=white)](CMakeLists.txt)
[![Academic project](https://img.shields.io/badge/type-university%20project-b45309)](#academic-context)

<img src="presentation/readme-assets/project-overview.png" alt="Sciara-fv2 CUDA project presentation: GPU parallelisation and performance of the 2006 Mount Etna case study" width="100%">

</div>

## Project status

> [!NOTE]
> **Project status: completed and archived.** This repository preserves the final academic submission completed in December 2025. It is no longer actively maintained and is published as a portfolio and reproducibility artifact.

## Overview

Sciara-fv2 CUDA is a massively parallel implementation of a two-dimensional cellular automaton for lava-flow simulation, developed from a provided serial/OpenMP reference implementation. It maps the finite-volume Sciara-fv2 model to NVIDIA GPUs and evaluates how different CUDA kernel designs affect execution time, memory traffic, occupancy, and numerical output.

The case study reconstructs the **2006 Mount Etna eruption** on a `517 x 378` cellular domain using real topography and eruption configuration data. Each cell tracks the physical state needed to evolve the flow:

| State | Meaning |
| --- | --- |
| `Sz` | Topographic elevation |
| `Sh` | Lava thickness |
| `ST` | Lava temperature |
| `Mf` | Outflow from the current cell toward its eight neighbors |

<p align="center">
  <img src="presentation/readme-assets/simulation-model.png" alt="Sciara-fv2 cellular model showing elevation, lava thickness, temperature, eight-neighbor outflows, and double buffering" width="100%">
</p>

## What this project demonstrates

- **GPU algorithm design:** translation of a scientific cellular automaton into data-parallel CUDA kernels.
- **Memory-aware optimization:** global-memory baseline, shared-memory tiling, halo loading, kernel fusion, constant memory, managed-memory prefetching, and fused copies.
- **Launch-overhead reduction:** a complete simulation step is captured in a CUDA Graph and replayed across roughly 16,000 iterations.
- **Performance analysis:** block-size sweeps, kernel timing, occupancy analysis, hardware-counter profiling, and an FP64 roofline model.
- **Scientific validation:** output grids are exported for QGIS comparison, with numerical differences documented rather than hidden.

## Kernel optimization path

Five implementations were compared:

| Variant | Main idea | Engineering objective |
| --- | --- | --- |
| `GLOBAL` | Direct global-memory access | Establish a clear baseline |
| `TILED` | Shared-memory tiling | Improve spatial locality |
| `TILED_HALO` | Tile plus neighbor halo | Reuse neighboring cells |
| `CFAME` | Fuse outflow and mass-balance kernels | Remove intermediate DRAM writes |
| `CFAMO` | Optimized fused computation | Reduce both flow computation and memory traffic |

`CFAMO` is the default mode in `main.cu`. Kernel mode and block dimensions are intentionally exposed in the source so the experiment can be repeated with different configurations.

## Results

### Runtime comparison

<p align="center">
  <img src="presentation/readme-assets/kernel-benchmark.png" alt="Execution-time comparison of five CUDA kernel strategies across eight block-size configurations" width="100%">
</p>

In the archived GTX 980 experiment, `CFAMO` was the fastest variant across the tested block sizes, with a best recorded time of approximately **5.20 seconds**. The benchmark was run twice per configuration, so it should be read as an academic experiment rather than a statistically exhaustive hardware study.

### Roofline analysis

<p align="center">
  <img src="profiling/profiling_results/roofline_fp64.png" alt="FP64 roofline model for the Global, Tiled, Tiled Halo, CfAMe, and CfAMo kernels" width="92%">
</p>

The roofline study places all five variants in a low-operational-intensity, memory-bound region. This explains why the winning implementation is not the one reporting the highest GFLOP/s: `CFAMO` finishes sooner by performing less work and reducing memory traffic.

### Simulation output and numerical behavior

<p align="center">
  <img src="presentation/readme-assets/qgis-results.png" alt="QGIS comparison of the CfAMo simulation output and the other parallel variants" width="100%">
</p>

The QGIS comparison shows a similar macroscopic lava-flow footprint, but the optimized `CFAMO` path produces a different checksum from the other parallel variants. The project analysis links this difference to the alternative ordering used to accumulate temperature contributions. This is an important numerical-reproducibility limitation of the optimized kernel.

## Repository map

```text
.
├── main.cu                         # CUDA Graph orchestration and simulation loop
├── include/
│   ├── core/                       # Arguments, buffers, constants, and kernel mode
│   ├── cuda/                       # CUDA kernel interfaces and launch configuration
│   └── model/                      # Sciara-fv2 state and parameter structures
├── src/
│   ├── core/                       # Initialization, configuration I/O, and lifecycle
│   ├── cuda/                       # Baseline, tiled, fused, reduction, and thermal kernels
│   ├── model/                      # Model allocation, vents, and constant parameters
│   └── QGIS/                       # GIS metadata support
├── profiling/                      # Legacy nvprof workflow and roofline artifacts
├── timeExecution/                  # Timing analysis and comparison chart
├── scripts/                        # Release-data download helpers
└── presentation/                   # Final project presentation and README visuals
```

## Build and run

### Requirements

- An NVIDIA GPU with a compatible CUDA Toolkit and driver
- CMake `4.0+` as declared by the current project configuration
- A host compiler with C++17 support
- Bash, `curl`, and `jq` for the optional data-download scripts

> [!IMPORTANT]
> `main.cu` currently selects CUDA device index `1`. On a single-GPU machine, change `cudaSetDevice(1)` to `cudaSetDevice(0)` before running.

### 1. Download the 2006 Etna dataset

The input files are distributed through the repository's `v1.0` GitHub release:

```bash
cd scripts
./download_data.sh
cd ..
```

This creates `data/2006` and downloads the configuration, ASCII grids, and related inputs.

### 2. Configure and build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

### 3. Run a simulation

```bash
./build/sciara_cuda \
  data/2006/2006_000000000000.cfg \
  data/2006/output_2006 \
  1000 \
  1000 \
  1.0
```

The executable accepts:

| Position | Argument | Description |
| ---: | --- | --- |
| 1 | Input configuration | Path to the initial Sciara-fv2 configuration |
| 2 | Output prefix | Destination prefix for generated grids |
| 3 | Maximum steps | Requested simulation-step limit |
| 4 | Reduction interval | Parsed by the CLI; the archived main loop currently uses a fixed 1,000-step batch |
| 5 | Thickness threshold | Remaining-lava threshold used by the stopping condition |

On multi-configuration generators, the executable may be placed under a configuration-specific directory such as `build/Release/`.

## Reproducing the performance study

- Select a kernel through `KernelMode` in `main.cu`.
- Change `BLOCK_DIM_X` and `BLOCK_DIM_Y` in `include/cuda/kernel_config.cuh`.
- Use `profiling/profilingMain.cu` for the historical profiling workflow. It disables CUDA Graphs and limits the run to 200 steps so individual kernels can be inspected.
- See the [profiling guide](profiling/README.md), the [timing chart](timeExecution/Performance_Comparison_Scientific.png), and the [full presentation](presentation/Sciara-fv2-CUDA.pdf) for the original experimental record.

## Scope and limitations

- This is an **academic prototype**, not an operational hazard-forecasting system.
- Performance results describe the archived GTX 980 test environment and should not be generalized to newer GPUs without rerunning the experiments.
- The benchmark uses a small number of repetitions and is intended for comparative coursework analysis.
- The domain size, block dimensions, kernel mode, and CUDA device are compile-time or source-level settings.
- The reduction-interval argument is retained by the CLI, but `main.cu` currently uses a fixed 1,000-step batch.
- `CFAMO` uses a different temperature-contribution accumulation path; its checksum difference is documented above.
- No maintenance, compatibility updates, or support are planned for this archived version.

## Academic context

Developed by **Giuseppe Rudi** and **Francesco Cristiano** for the *Massively Parallel Programming on GPUs* course in the Master's Degree in Computer Science at the **University of Calabria**, under Prof. **Donato D'Ambrosio**.

The repository is retained as a technical portfolio piece covering CUDA programming, scientific computing, performance profiling, experimental analysis, and GIS-based result inspection.
