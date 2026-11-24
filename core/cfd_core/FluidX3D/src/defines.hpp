#pragma once



#define D3Q19 // default velocity set; runtime-selectable D3Q19 / D3Q27 via deck culbm_velocity_set

#define SRT // choose single-relaxation-time LBM collision operator; (default)

//#define FP16S // runtime-selectable FP16C / FP16S / FP32 via deck culbm_ddf_storage
//#define FP16C // runtime-selectable via deck culbm_ddf_storage (default DDF_Storage::FP16C; keep macro undefined in host C++ so enum DDF_Storage::FP16C is not clobbered)

#define UPDATE_FIELDS // update (rho, u, T) according to runtime step_writes_macros toggle
#define VOLUME_FORCE // enables global force per volume, Coriolis, buoyancy, damping layers, and SurfaceIBM forcing
#define FORCE_FIELD // enables per-cell force field F (on-demand host mirror)
#define EQUILIBRIUM_BOUNDARIES // enables fixing velocity/density with TYPE_E (inflow/outflow)
#define TEMPERATURE // enables runtime-gated thermal lattice (D3Q7/D3Q19, skipped for isothermal runs)
#define SUBGRID // enables runtime-configurable Smagorinsky-Lilly SGS LES model



// #############################################################################################################

#define TYPE_S 0b00000001 // (stationary or moving) solid boundary
#define TYPE_E 0b00000010 // equilibrium boundary (inflow/outflow)
#define TYPE_T 0b00000100 // temperature boundary
#define TYPE_F 0b00001000 // fluid
#define TYPE_I 0b00010000 // interface
#define TYPE_G 0b00100000 // gas
#define TYPE_X 0b01000000 // reserved type X (free-slip / voxelization AND)
#define TYPE_Y 0b10000000 // reserved type Y (voxelization AND)

// Cell flag aliases matching CULBM bit assignments (1:1 identical with TYPE_*)
enum CellFlag : unsigned char {
	CELL_SOLID         = 0x01u,
	CELL_EQUILIBRIUM   = 0x02u,
	CELL_THERMAL       = 0x04u,
	CELL_FLUID         = 0x08u,
	CELL_INTERFACE     = 0x10u,
	CELL_GAS           = 0x20u,
	CELL_AUX_X         = 0x40u,
	CELL_AUX_Y         = 0x80u,
	CELL_BOUNDARY_MASK = 0x03u,
	CELL_PHASE_MASK    = 0x38u
};

#if defined(FP16S) || defined(FP16C)
#define fpxx ushort
#else // FP32
#define fpxx float
#endif // FP32

#ifdef TEMPERATURE
#define VOLUME_FORCE
#endif // TEMPERATURE