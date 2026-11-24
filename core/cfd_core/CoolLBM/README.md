# CoolLBM

**CoolLBM** is a general-purpose, multi-GPU / MPI CUDA Lattice-Boltzmann Method (LBM) solver supporting D3Q19/D3Q27 momentum lattices, D3Q7/D3Q19 thermal transport, mixed-precision DDF storage (`FP16C` / `FP16S` / `FP32`), Smagorinsky-Lilly SGS LES, log-law equilibrium wall models, direct-forcing & wall-model SurfaceIBM, vertical multi-level grid nesting (2x/1x and 4x/2x/1x with Rohde 2006 population conservation), and simultaneous GPU Lagrangian particle advection.

## Architecture

CoolLBM is strictly separated into three CMake layers:

1. **`coollbm_core` (static library)** — Pure, wind-agnostic CUDA LBM solver core (`src/core`, `src/gpu`, `src/device`, `src/solver`, `src/surface_ibm*`, `src/particle_advection*`, `src/nested_*`, `src/physical_output*`, `src/vk_inlet*`, `src/vtk_output*`, `src/coollbm_mpi*`).
2. **`CoolLBM` (`bin/CoolLBM.exe` / `bin/CoolLBM`)** — Standalone general-purpose LBM executable consuming the TOML-based `.coollbm` deck protocol (`src/generic/`). Zero wind/meteorology/LUW dependencies. Build purely standalone with `-DCOOLLBM_BUILD_LUW_ADAPTER=OFF`.
3. **`CULBM` (`bin/CULBM.exe` / `bin/CULBM`, optional via `-DCOOLLBM_BUILD_LUW_ADAPTER=ON`)** — Backward-compatible LatticeUrbanWind atmospheric/wind-coupling adapter shell (`src/luw_adapter/`), preserving 100% compatibility with existing `.luw`, `.luwpf`, and `.luwdg` decks, WRF/profile/DEM/AGL workflows, and `luw runluw`.

## Build

```powershell
# Windows (MSVC + CUDA 12/13 + optional MS-MPI & HDF5/VTKHDF)
.\build.ps1
```

```bash
# Linux / HPC
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCOOLLBM_ENABLE_MPI=ON -DCOOLLBM_REQUIRE_MPI=ON
cmake --build build --parallel
```

## Deck Protocol & Examples

See [`docs/coollbm_deck_spec.md`](docs/coollbm_deck_spec.md) and [`examples/`](examples/).
