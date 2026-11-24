#pragma once

#include "../defines.hpp"
#include "../utilities.hpp"
#include "../units.hpp"
#include "surface_ibm_config.hpp"

#include <atomic>
#include <cstdint>

enum class Temperature_Lattice : uint {
	Q7 = 7u,
	Q19 = 19u
};

enum class Temperature_Outlet_Face : int {
	None = 0,
	West = 1,
	East = 2,
	South = 3,
	North = 4
};

enum class Momentum_Lattice : uint {
	Q19 = 19u,
	Q27 = 27u
};

enum class DDF_Storage : uint {
	FP16C = 0u,
	FP16S = 1u,
	FP32 = 2u
};

bool set_temperature_lattice(Temperature_Lattice lattice);
Temperature_Lattice get_temperature_lattice();
bool set_thermal_lattice_enabled(bool enabled);
bool get_thermal_lattice_enabled();

class Thermal_Lattice_Scope {
public:
	explicit Thermal_Lattice_Scope(bool enabled);
	~Thermal_Lattice_Scope();
	Thermal_Lattice_Scope(const Thermal_Lattice_Scope&) = delete;
	Thermal_Lattice_Scope& operator=(const Thermal_Lattice_Scope&) = delete;
private:
	bool previous_enabled = true;
};

uint get_temperature_set();
uint get_temperature_transfers();
float get_temperature_lattice_cs2();
float get_temperature_tau(float alpha);
const char* get_temperature_lattice_name();

bool set_momentum_lattice(Momentum_Lattice lattice);
Momentum_Lattice get_momentum_lattice();
const char* get_momentum_lattice_name();

bool set_ddf_storage(DDF_Storage storage);
DDF_Storage get_ddf_storage();
const char* get_ddf_storage_name();
uint get_ddf_bytes();

struct Subgrid_Configuration {
#ifdef SUBGRID
	bool enabled = true;
#else
	bool enabled = false;
#endif
	float smagorinsky_constant = 0.173265956f;
	bool scalar_coupling = true;
	float turbulent_prandtl = 1.0f;
	float fixed_eddy_viscosity = -1.0f;
};

struct Subgrid_Statistics {
	double mean_nu_t = 0.0;
	float max_nu_t = 0.0f;
	double mean_rho_nu_t = 0.0;
	float max_rho_nu_t = 0.0f;
	std::uint64_t count = 0u;
	bool valid = false;
};

bool set_subgrid_configuration(const Subgrid_Configuration& configuration);
Subgrid_Configuration get_subgrid_configuration();

struct Wall_Model_Configuration {
	bool enabled = false;
	float kappa = 0.41f;
	float smooth_wall_B = 5.2f;
	float z0_ground_m = 0.03f;
	float z0_building_m = 0.01f;
	float molecular_nu_m2_s = 1.48E-5f;
	uint sgs_layers = 3u;
	bool surface_ibm = true;
};

struct Wall_Model_Lattice {
	static constexpr float first_cell_distance_lu = 0.5f;
	bool enabled = false;
	bool ground_only = false;
	bool smooth_h = false, smooth_v = false;
	float cd_h = 0.0f, cd_v = 0.0f;
	float nu_lbm = 0.0f;
	float kappa = 0.41f;
	float log_E = 0.0f;
	float re_laminar = 0.0f;
	float cell_size_m = 1.0f;
	float time_step_s = 1.0f;
	bool sgs = false;
	float sgs_layers = 0.0f;
	bool ibm = false;
	float z0_h_lu = 0.0f, z0_v_lu = 0.0f;
	float ibm_retraction_lu = 0.5f;
};

bool set_wall_model_configuration(const Wall_Model_Configuration& configuration);
Wall_Model_Configuration get_wall_model_configuration();
Wall_Model_Lattice resolve_wall_model_lattice(const Wall_Model_Configuration& configuration,
	float dx_m, float dt_s, bool ground_only);

class Wall_Model_Level_Scope {
public:
	explicit Wall_Model_Level_Scope(float ratio_to_coarse, bool has_ground_wall=true);
	~Wall_Model_Level_Scope();
	Wall_Model_Level_Scope(const Wall_Model_Level_Scope&) = delete;
	Wall_Model_Level_Scope& operator=(const Wall_Model_Level_Scope&) = delete;
private:
	float previous_ratio = 1.0f;
	bool previous_has_ground_wall = true;
};
float get_wall_model_level_ratio();
bool get_wall_model_level_has_ground();

constexpr float collision_eigenvalue_warning_threshold = 0.98f;
constexpr float trt_magic_parameter = 3.0f/16.0f;

struct Relaxation_Branch_Diagnostic {
	float tau;
	float omega;
	float eigenvalue_magnitude;
	bool valid;
	bool near_marginal;
};

struct TRT_Relaxation_Diagnostic {
	float magic_parameter;
	Relaxation_Branch_Diagnostic plus;
	Relaxation_Branch_Diagnostic minus;
};

Relaxation_Branch_Diagnostic get_relaxation_branch_diagnostic(float tau);
TRT_Relaxation_Diagnostic get_trt_relaxation_diagnostic(float tau_plus);

// Damping & Coriolis globals read when constructing an LBM solver (matching CULBM).
extern float coriolis_Omegax_lbmu;
extern float coriolis_Omegay_lbmu;
extern float coriolis_Omegaz_lbmu;
extern float coriolis_f_lbmu;
extern bool buffer_nudging_active;
extern int buffer_n_cells;
extern int buffer_downstream_face_id;
extern float buffer_inv_tau_lbmu;
extern int buffer_nudge_vertical;
extern bool top_sponge_active;
extern int sponge_n_cells;
extern float sponge_inv_tau_lbmu;
extern int sponge_ref_mode;

extern float3 vtk_origin_shift;

string default_filename(const string& path, const string& name, const string& extension, const ulong t);
string default_filename(const string& name, const string& extension, const ulong t);

namespace luw {

struct FeatureSet {
	uint velocity_set = 19u;
	uint face_ddfs = 5u;
	DDF_Storage storage = DDF_Storage::FP16C;
	uint ddf_bytes = 2u;
	bool temperature_enabled = true;
	Temperature_Lattice temperature = Temperature_Lattice::Q7;
	uint temperature_set = 7u;
	uint temperature_face_ddfs = 1u;
	float temperature_cs2 = 0.25f;
	Subgrid_Configuration subgrid;
	surface_ibm::Config surface_ibm;
	Wall_Model_Lattice wall_model;

	static FeatureSet current();
};

struct DomainDeviceConfig {
	uint Nx = 1u, Ny = 1u, Nz = 1u;
	uint Dx = 1u, Dy = 1u, Dz = 1u;
	int Ox = 0, Oy = 0, Oz = 0;
	uint GNx = 1u, GNy = 1u, GNz = 1u;
	float nu = 1.0f / 6.0f;
	float alpha = 0.0f;
	float beta = 0.0f;
	float T_ref = 1.0f;
	bool free_slip_boundaries = false;
	FeatureSet features;
};

string build_device_defines(const DomainDeviceConfig& cfg);

class SelectionLock {
public:
	SelectionLock();
	~SelectionLock();
	SelectionLock(const SelectionLock&) = delete;
	SelectionLock& operator=(const SelectionLock&) = delete;
	static bool held();
};

class ImmersedForcing {
public:
	virtual ~ImmersedForcing() = default;
	virtual void prepare_step() = 0;
};

struct CellCost {
	uint host = 0u;
	uint device = 0u;
	uint bandwidth = 0u;
};

CellCost cell_cost(const FeatureSet& f);
std::uint64_t lattice_vram_mib(uint nx, uint ny, uint nz, uint dx, uint dy, uint dz);
std::uint64_t voxelization_transient_vram_mb_per_device(uint triangles);

} // namespace luw
