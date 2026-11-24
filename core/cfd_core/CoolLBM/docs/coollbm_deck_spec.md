# CoolLBM Generic Deck Specification (`.coollbm`)

`CoolLBM` uses a zero-dependency TOML-style configuration format (`.coollbm`) designed for general-purpose 3D Lattice-Boltzmann simulations, completely decoupled from atmospheric/wind-field conventions (WRF, DEM, UTM, AGL).

## Quick Start

```bash
# Validate and print resolved grid/units/physics without running the GPU
CoolLBM --validate examples/lid_driven_cavity_3d.coollbm

# Run a general-purpose simulation
CoolLBM examples/cylinder_nested_ibm_particles.coollbm
```

## Sections

| Section | Purpose |
|---|---|
| `[case]` | `name`, `output_dir` |
| `[units]` | `mode = "si" \| "lattice"`, `reference_velocity`, `lbm_reference_velocity`, `density`, `reference_temperature`, `temperature_scale` |
| `[domain]` | `size = [Lx, Ly, Lz]`, `origin = [x0, y0, z0]`, `cell_size` **or** `resolution = [Nx, Ny, Nz]`, `gpu_split = [Dx, Dy, Dz]` |
| `[lattice]` | `velocity_set = "D3Q19" \| "D3Q27"`, `ddf_storage = "FP16C" \| "FP16S" \| "FP32"`, `thermal_enabled`, `thermal_lattice = "D3Q7" \| "D3Q19"` |
| `[time]` | `steps` **or** `duration` (SI seconds) |
| `[physics]` | `kinematic_viscosity`, `thermal_diffusivity`, `body_force`, `rotation`, `gravity`, `buoyancy`, `thermal_expansion` |
| `[physics.sgs]` | Smagorinsky-Lilly LES (`enabled`, `cs` or `cs_squared`, `scalar_coupling`, `turbulent_prandtl`, `diagnostics_interval`) |
| `[physics.wall_model]` | Log-law equilibrium wall model (`enabled`, `kappa`, `smooth_wall_b`, `z0_horizontal`, `z0_vertical`, `sgs_layers`, `apply_to_ibm`) |
| `[physics.surface_ibm]` | Direct-forcing / wall-model SurfaceIBM (`enabled`, `delta_kernel`, `geometry_policy`, `marker_spacing_lu`, `forcing_iterations`, `relaxation`, `residual_tolerance`, `retraction_lu`, `support_thickness_lu`, `max_markers`, `strict_geometry`, `diagnostics_interval`) |
| `[initial]` | `velocity`, `density`, `temperature`, optional 1D `profile_file` |
| `[boundaries.<face>]` | Independent six-face setup for `west`, `east`, `south`, `north`, `bottom`, `top`: `type = "periodic" \| "wall" \| "free_slip" \| "velocity" \| "pressure" \| "open"`, `velocity`, `density`, `profile = "uniform" \| "parabolic" \| "table"`, `profile_file`, `temperature` |
| `[boundaries.buffer_nudging]` | Far-field buffer nudging (`enabled`, `thickness` or `cells`, `tau`, `nudge_vertical`, `downstream_face`) |
| `[boundaries.top_sponge]` | Upper sponge damping layer (`enabled`, `thickness` or `cells`, `tau`) |
| `[boundaries.vk_inlet]` | Von Karman synthetic turbulence inlet (`enabled`, `ti`, `sigma`, `length_scale`, `nmodes`, `seed`, `update_stride`, `uc_mode`, `face_mode`, `inflow_only`, `anisotropy`) |
| `[[geometry]]` | Arbitrary list of analytic watertight primitives (`box`, `sphere`, `cylinder`) and binary `stl` meshes (`translate`, `scale`, `velocity`, `angular_velocity`, `surface_ibm`, `flag`, `temperature`) |
| `[nesting]` | Vertical 2-level (`[h]`, 2x/1x) or 3-level (`[h1, h2]`, 4x/2x/1x) conservative grid refinement (`enabled`, `z_interfaces`) |
| `[particles]` | GPU Lagrangian particle advection, supported in both uniform and vertically nested runs (`enabled`, `mode`, `integrator`, `seed_file`, `release_time`, `release_interval`, `automatic_spacing`, `output_interval`, `lifetime`, `max_particles`) |
| `[[probes]]` | Cartesian point (`position`) or line (`start`, `end`, `count`) velocity probes (`name`, `interval`) |
| `[statistics]` | Device-resident Welford mean and second-moment turbulence statistics (`enabled`, `start_step`, `window_steps`, `stride`, `turbulence_fields = ["tke", "ti", "tls"]`) |
| `[output]` | `directory`, `prefix`, `vtk`, `vtkhdf`, `netcdf`, `raw_vtk`, `unsteady_interval`, `unsteady_start_step` |

## Legacy LUW Compatibility

Existing LatticeUrbanWind atmospheric decks (`.luw`, `.luwpf`, `.luwdg`) continue to work unchanged through the LUW adapter shell (`CULBM.exe`), which links the same `coollbm_core` library without altering any legacy key names or output layouts.
