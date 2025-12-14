# Profiling the Lava Simulation with CUDA

## Overview

The main simulation (`main.cu`) uses **CUDA Graphs** for execution.  
- CUDA Graphs **do not allow profiling of internal kernels** with `nvprof` on GTX 980 GPUs.  
- To enable profiling, a **secondary version of the main program** has been created:  

```
profiling/profilingMain.cu
```

This version is specifically used for **profiling purposes**.

---

## Profiling Setup

1. The full simulation runs **16,000 steps**, which is too long for detailed profiling.  
2. Profiling is performed on **only 200 steps** for efficiency.  
3. The provided script `profile.sh` automates the profiling process:  
   - It launches `nvprof` **twice**:  
     1. To record **elapsed times** per kernel → output: `elapsed_times.csv`  
     2. To collect **metrics for roofline analysis** → output: `roofline_metrics.csv`  

---

## How to Run Profiling

1. Replace the main program in the **CMakeLists.txt** with the profiling version:  

```cmake
# Replace
add_executable(simulation main.cu)
# With
add_executable(simulation profiling/profilingMain.cu)
```

2. Rebuild the project:  

```bash
mkdir build
cd build
cmake ..
make
```

3. Run the profiling script:  

```bash
./profile.sh
```

- This will generate the CSV files needed for analysis.

---

## Notes

- **profilingMain.cu** is identical to the main simulation except for disabling CUDA Graphs and limiting steps to 200.  
- Do **not use profilingMain.cu** for the full simulation; it is only for profiling purposes.
