#include "lattice_config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

Units units;
float3 vtk_origin_shift = float3(0.0f);

string default_filename(const string& path, const string& name, const string& extension, const ulong t) {
	string time = "00000000" + to_string(t);
	time = substring(time, length(time) - 9u, 9u);
	return (path == "" ? get_exe_path() + "export/" : path) + create_file_extension((name == "" ? "file" : name) + "-" + time, extension);
}

string default_filename(const string& name, const string& extension, const ulong t) {
	return default_filename("", name, extension, t);
}

float coriolis_Omegax_lbmu = 0.0f;
float coriolis_Omegay_lbmu = 0.0f;
float coriolis_Omegaz_lbmu = 0.0f;
float coriolis_f_lbmu = 0.0f;
bool buffer_nudging_active = false;
int buffer_n_cells = 1;
int buffer_downstream_face_id = 0;
float buffer_inv_tau_lbmu = 0.0f;
int buffer_nudge_vertical = 0;
bool top_sponge_active = false;
int sponge_n_cells = 1;
float sponge_inv_tau_lbmu = 0.0f;
int sponge_ref_mode = 0;

namespace {

Temperature_Lattice temperature_lattice = Temperature_Lattice::Q7;
bool thermal_lattice_enabled = true;
Momentum_Lattice momentum_lattice = Momentum_Lattice::Q19;
DDF_Storage ddf_storage = DDF_Storage::FP16C;
Subgrid_Configuration subgrid_configuration;
Wall_Model_Configuration wall_model_configuration;
float wall_model_level_ratio = 1.0f;
bool wall_model_level_has_ground = true;
std::atomic_uint live_solvers{0u};

bool selections_locked() {
	return live_solvers.load(std::memory_order_acquire) > 0u;
}

} // namespace

bool set_subgrid_configuration(const Subgrid_Configuration& configuration) {
	const bool valid_fixed =
		configuration.fixed_eddy_viscosity == -1.0f ||
		(std::isfinite(configuration.fixed_eddy_viscosity) &&
		 configuration.fixed_eddy_viscosity >= 0.0f);
	if(!std::isfinite(configuration.smagorinsky_constant) ||
	   configuration.smagorinsky_constant < 0.0f ||
	   !std::isfinite(configuration.turbulent_prandtl) ||
	   configuration.turbulent_prandtl <= 0.0f || !valid_fixed) return false;
	const float prefactor = 18.0f * std::sqrt(2.0f) *
		configuration.smagorinsky_constant * configuration.smagorinsky_constant;
	const float scalar_tau_factor = 1.0f / (3.0f * configuration.turbulent_prandtl * 0.25f);
	if(!std::isfinite(prefactor) || !std::isfinite(scalar_tau_factor) ||
	   (configuration.fixed_eddy_viscosity >= 0.0f &&
	    !std::isfinite(3.0f * configuration.fixed_eddy_viscosity))) return false;
	const bool changes =
		configuration.enabled != subgrid_configuration.enabled ||
		configuration.smagorinsky_constant != subgrid_configuration.smagorinsky_constant ||
		configuration.scalar_coupling != subgrid_configuration.scalar_coupling ||
		configuration.turbulent_prandtl != subgrid_configuration.turbulent_prandtl ||
		configuration.fixed_eddy_viscosity != subgrid_configuration.fixed_eddy_viscosity;
	if(!changes) return true;
	if(selections_locked()) return false;
	subgrid_configuration = configuration;
	return true;
}

Subgrid_Configuration get_subgrid_configuration() {
	return subgrid_configuration;
}

bool set_wall_model_configuration(const Wall_Model_Configuration& configuration) {
	if(!std::isfinite(configuration.kappa) || configuration.kappa <= 0.0f ||
	   configuration.kappa > 1.0f ||
	   !std::isfinite(configuration.smooth_wall_B) ||
	   !std::isfinite(configuration.z0_ground_m) ||
	   configuration.z0_ground_m < 0.0f ||
	   !std::isfinite(configuration.z0_building_m) ||
	   configuration.z0_building_m < 0.0f ||
	   !std::isfinite(configuration.molecular_nu_m2_s) ||
	   configuration.molecular_nu_m2_s <= 0.0f ||
	   configuration.sgs_layers > 64u) return false;
	const bool changes =
		configuration.enabled != wall_model_configuration.enabled ||
		configuration.kappa != wall_model_configuration.kappa ||
		configuration.smooth_wall_B != wall_model_configuration.smooth_wall_B ||
		configuration.z0_ground_m != wall_model_configuration.z0_ground_m ||
		configuration.z0_building_m != wall_model_configuration.z0_building_m ||
		configuration.molecular_nu_m2_s != wall_model_configuration.molecular_nu_m2_s ||
		configuration.sgs_layers != wall_model_configuration.sgs_layers ||
		configuration.surface_ibm != wall_model_configuration.surface_ibm;
	if(!changes) return true;
	if(selections_locked()) return false;
	wall_model_configuration = configuration;
	return true;
}

Wall_Model_Configuration get_wall_model_configuration() {
	return wall_model_configuration;
}

Wall_Model_Lattice resolve_wall_model_lattice(
	const Wall_Model_Configuration& configuration,
	const float dx_m, const float dt_s, const bool ground_only) {
	Wall_Model_Lattice lattice;
	lattice.enabled = configuration.enabled;
	lattice.ground_only = ground_only;
	lattice.kappa = configuration.kappa;
	lattice.cell_size_m = dx_m;
	lattice.time_step_s = dt_s;
	if(!configuration.enabled) return lattice;
	if(!(std::isfinite(dx_m) && dx_m > 0.0f && std::isfinite(dt_s) && dt_s > 0.0f)) {
		throw std::invalid_argument(
			"wall model requires a positive finite lattice cell size and time step");
	}
	const double d = Wall_Model_Lattice::first_cell_distance_lu * (double)dx_m;
	const double kappa = (double)configuration.kappa;
	const auto drag = [&](const double z0) {
		const double l = std::log1p(d / z0);
		return (float)((kappa / l) * (kappa / l));
	};
	lattice.smooth_h = !(configuration.z0_ground_m > 0.0f);
	lattice.smooth_v = !(configuration.z0_building_m > 0.0f);
	lattice.cd_h = lattice.smooth_h ? 0.0f : drag((double)configuration.z0_ground_m);
	lattice.cd_v = lattice.smooth_v ? 0.0f : drag((double)configuration.z0_building_m);
	lattice.ibm = ground_only && configuration.surface_ibm;
	lattice.z0_h_lu = lattice.smooth_h ? 0.0f : (float)((double)configuration.z0_ground_m / (double)dx_m);
	lattice.z0_v_lu = lattice.smooth_v ? 0.0f : (float)((double)configuration.z0_building_m / (double)dx_m);
	lattice.nu_lbm = (float)((double)configuration.molecular_nu_m2_s *
		(double)dt_s / ((double)dx_m * (double)dx_m));
	lattice.log_E = (float)(kappa * (double)configuration.smooth_wall_B);
	double y = 11.0;
	for(int iteration = 0; iteration < 200; ++iteration)
		y = ((double)lattice.log_E + std::log(y)) / kappa;
	lattice.re_laminar = (float)(y * y);
	const Subgrid_Configuration subgrid = get_subgrid_configuration();
	lattice.sgs = configuration.sgs_layers > 0u && subgrid.enabled &&
		subgrid.fixed_eddy_viscosity < 0.0f;
	lattice.sgs_layers = lattice.sgs ? (float)configuration.sgs_layers : 0.0f;
	if(!(std::isfinite(lattice.cd_h) && std::isfinite(lattice.cd_v) &&
	     std::isfinite(lattice.nu_lbm) && lattice.nu_lbm > 0.0f &&
	     std::isfinite(lattice.re_laminar) && lattice.re_laminar > 1.0f)) {
		throw std::invalid_argument("wall model lattice constants are not finite");
	}
	return lattice;
}

Wall_Model_Level_Scope::Wall_Model_Level_Scope(const float ratio_to_coarse, const bool has_ground_wall) {
	if(!(std::isfinite(ratio_to_coarse) && ratio_to_coarse > 0.0f)) {
		throw std::invalid_argument("wall model level ratio must be positive");
	}
	previous_ratio = wall_model_level_ratio;
	previous_has_ground_wall = wall_model_level_has_ground;
	wall_model_level_ratio = ratio_to_coarse;
	wall_model_level_has_ground = has_ground_wall;
}

Wall_Model_Level_Scope::~Wall_Model_Level_Scope() {
	wall_model_level_ratio = previous_ratio;
	wall_model_level_has_ground = previous_has_ground_wall;
}

float get_wall_model_level_ratio() {
	return wall_model_level_ratio;
}

bool get_wall_model_level_has_ground() {
	return wall_model_level_has_ground;
}

bool set_temperature_lattice(const Temperature_Lattice lattice) {
	if(lattice != Temperature_Lattice::Q7 && lattice != Temperature_Lattice::Q19) return false;
	if(selections_locked() && lattice != temperature_lattice) return false;
	temperature_lattice = lattice;
	return true;
}

Temperature_Lattice get_temperature_lattice() {
	return temperature_lattice;
}

bool set_thermal_lattice_enabled(const bool enabled) {
	if(selections_locked() && enabled != thermal_lattice_enabled) return false;
	thermal_lattice_enabled = enabled;
	return true;
}

bool get_thermal_lattice_enabled() {
	return thermal_lattice_enabled;
}

Thermal_Lattice_Scope::Thermal_Lattice_Scope(const bool enabled) {
	previous_enabled = thermal_lattice_enabled;
	thermal_lattice_enabled = enabled;
}

Thermal_Lattice_Scope::~Thermal_Lattice_Scope() {
	thermal_lattice_enabled = previous_enabled;
}

uint get_temperature_set() {
	return static_cast<uint>(temperature_lattice);
}

uint get_temperature_transfers() {
	return temperature_lattice == Temperature_Lattice::Q19 ? 5u : 1u;
}

float get_temperature_lattice_cs2() {
	return temperature_lattice == Temperature_Lattice::Q19 ? (1.0f / 3.0f) : 0.25f;
}

float get_temperature_tau(const float alpha) {
	return 0.5f + alpha / get_temperature_lattice_cs2();
}

const char* get_temperature_lattice_name() {
	return temperature_lattice == Temperature_Lattice::Q19 ? "D3Q19" : "D3Q7";
}

bool set_momentum_lattice(const Momentum_Lattice lattice) {
	if(lattice != Momentum_Lattice::Q19 && lattice != Momentum_Lattice::Q27) return false;
	if(selections_locked() && lattice != momentum_lattice) return false;
	momentum_lattice = lattice;
	return true;
}

Momentum_Lattice get_momentum_lattice() {
	return momentum_lattice;
}

const char* get_momentum_lattice_name() {
	return momentum_lattice == Momentum_Lattice::Q27 ? "D3Q27" : "D3Q19";
}

bool set_ddf_storage(const DDF_Storage storage) {
	if(storage != DDF_Storage::FP16C && storage != DDF_Storage::FP16S && storage != DDF_Storage::FP32) return false;
	if(selections_locked() && storage != ddf_storage) return false;
	ddf_storage = storage;
	return true;
}

DDF_Storage get_ddf_storage() {
	return ddf_storage;
}

const char* get_ddf_storage_name() {
	return ddf_storage == DDF_Storage::FP16S ? "FP16S" : ddf_storage == DDF_Storage::FP16C ? "FP16C" : "FP32";
}

uint get_ddf_bytes() {
	return ddf_storage == DDF_Storage::FP32 ? 4u : 2u;
}

Relaxation_Branch_Diagnostic get_relaxation_branch_diagnostic(const float tau) {
	Relaxation_Branch_Diagnostic diagnostic{};
	diagnostic.tau = tau;
	diagnostic.valid = std::isfinite(tau) && tau != 0.0f;
	if(!diagnostic.valid) {
		diagnostic.omega = std::numeric_limits<float>::quiet_NaN();
		diagnostic.eigenvalue_magnitude = std::numeric_limits<float>::quiet_NaN();
		return diagnostic;
	}
	diagnostic.omega = 1.0f / tau;
	diagnostic.eigenvalue_magnitude = std::fabs(1.0f - diagnostic.omega);
	diagnostic.valid = std::isfinite(diagnostic.omega) && std::isfinite(diagnostic.eigenvalue_magnitude);
	diagnostic.near_marginal = diagnostic.valid &&
		diagnostic.eigenvalue_magnitude > collision_eigenvalue_warning_threshold;
	return diagnostic;
}

TRT_Relaxation_Diagnostic get_trt_relaxation_diagnostic(const float tau_plus) {
	TRT_Relaxation_Diagnostic diagnostic{};
	diagnostic.magic_parameter = trt_magic_parameter;
	diagnostic.plus = get_relaxation_branch_diagnostic(tau_plus);
	const float denominator = tau_plus - 0.5f;
	const float tau_minus = std::isfinite(denominator) && denominator > 0.0f
		? 0.5f + trt_magic_parameter / denominator
		: std::numeric_limits<float>::quiet_NaN();
	diagnostic.minus = get_relaxation_branch_diagnostic(tau_minus);
	return diagnostic;
}

namespace luw {

FeatureSet FeatureSet::current() {
	FeatureSet f;
	f.velocity_set = static_cast<uint>(momentum_lattice);
	f.face_ddfs = momentum_lattice == Momentum_Lattice::Q27 ? 9u : 5u;
	f.storage = ddf_storage;
	f.ddf_bytes = get_ddf_bytes();
	f.temperature_enabled = get_thermal_lattice_enabled();
	f.temperature = temperature_lattice;
	f.temperature_set = get_temperature_set();
	f.temperature_face_ddfs = get_temperature_transfers();
	f.temperature_cs2 = get_temperature_lattice_cs2();
	f.subgrid = subgrid_configuration;
	f.surface_ibm = surface_ibm::get_config();
	const float level = get_wall_model_level_ratio();
	f.wall_model = resolve_wall_model_lattice(wall_model_configuration,
		units.si_x(1.0f) / level, units.si_t(1ull) / level, f.surface_ibm.enabled);
	if(!get_wall_model_level_has_ground()) {
		f.wall_model.sgs = false;
		f.wall_model.sgs_layers = 0.0f;
	}
	f.wall_model.ibm_retraction_lu = f.surface_ibm.retraction_lu;
	return f;
}

SelectionLock::SelectionLock() {
	live_solvers.fetch_add(1u, std::memory_order_acq_rel);
}

SelectionLock::~SelectionLock() {
	live_solvers.fetch_sub(1u, std::memory_order_acq_rel);
}

bool SelectionLock::held() {
	return selections_locked();
}

CellCost cell_cost(const FeatureSet& f) {
	CellCost c;
	c.host = 17u; // rho (4) + u (12) + flags (1)
	c.device = f.velocity_set * f.ddf_bytes + 17u;
	c.bandwidth = f.velocity_set * 2u * f.ddf_bytes + 1u;
#ifdef UPDATE_FIELDS
	c.bandwidth += 16u;
#endif
#ifdef FORCE_FIELD
	c.device += 12u; // F on device (host mirror on-demand)
	c.bandwidth += 12u;
#endif
	if(f.temperature_enabled) {
		c.host += 4u;
		c.device += f.temperature_set * f.ddf_bytes + 4u;
		c.bandwidth += f.temperature_set * 2u * f.ddf_bytes + (f.velocity_set - 1u);
#ifdef UPDATE_FIELDS
		c.bandwidth += 4u;
#endif
	}
	if(f.surface_ibm.enabled) {
		c.device += 13u; // F_ibm (12) + active mask (1)
		c.bandwidth += 13u;
	}
	return c;
}

std::uint64_t lattice_vram_mib(const uint nx, const uint ny, const uint nz,
	const uint dx, const uint dy, const uint dz) {
	const FeatureSet f = FeatureSet::current();
	const CellCost cost = cell_cost(f);
	const uint hx = dx > 1u ? 1u : 0u;
	const uint hy = dy > 1u ? 1u : 0u;
	const uint hz = dz > 1u ? 1u : 0u;
	const std::uint64_t lnx = (std::uint64_t)(nx / std::max(1u, dx) + 2u * hx);
	const std::uint64_t lny = (std::uint64_t)(ny / std::max(1u, dy) + 2u * hy);
	const std::uint64_t lnz = (std::uint64_t)(nz / std::max(1u, dz) + 2u * hz);
	const std::uint64_t local_cells = lnx * lny * lnz;
	std::uint64_t bytes = local_cells * (std::uint64_t)cost.device;
	if(dx > 1u || dy > 1u || dz > 1u) {
		std::uint64_t amax = 0u;
		if(dx > 1u) amax = std::max(amax, lny * lnz);
		if(dy > 1u) amax = std::max(amax, lnz * lnx);
		if(dz > 1u) amax = std::max(amax, lnx * lny);
		const std::uint64_t halo_bpc = std::max<std::uint64_t>(
			(std::uint64_t)(f.face_ddfs + (f.temperature_enabled ? f.temperature_face_ddfs : 0u)) * (std::uint64_t)f.ddf_bytes,
			17u);
		bytes += 2u * amax * halo_bpc;
	}
	if(f.wall_model.sgs) bytes += lnx * lny * sizeof(ushort);
	return (bytes + 1048575u) / 1048576u;
}

std::uint64_t voxelization_transient_vram_mb_per_device(const uint triangles) {
	const std::uint64_t bytes = (std::uint64_t)triangles * 3u * sizeof(float3) + 64u;
	return (bytes + 1048575u) / 1048576u;
}

string build_device_defines(const DomainDeviceConfig& cfg) {
	constexpr uint kSgsBuckets = 1024u;
	const ulong N = (ulong)cfg.Nx * (ulong)cfg.Ny * (ulong)cfg.Nz;
	const float tau = 3.0f * cfg.nu + 0.5f;
	const int west = -cfg.Ox;
	const int east = (int)cfg.GNx - 1 - cfg.Ox;
	const int south = -cfg.Oy;
	const int north = (int)cfg.GNy - 1 - cfg.Oy;
	const int top = (int)cfg.GNz - 1 - cfg.Oz;
	const auto inside = [](const int c, const uint ext) { return (c >= 0 && c < (int)ext) ? 1 : 0; };
	const FeatureSet& f = cfg.features;

	string s;
	s.reserve(4096u);
	s += "\n#define def_Nx " + to_string(cfg.Nx) + "u";
	s += "\n#define def_Ny " + to_string(cfg.Ny) + "u";
	s += "\n#define def_Nz " + to_string(cfg.Nz) + "u";
	s += "\n#define def_N " + to_string(N) + "ul";
	s += "\n#define uxx " + string(N <= (ulong)max_uint ? "uint" : "ulong");
	s += "\n#define def_GNx " + to_string(cfg.GNx) + "u";
	s += "\n#define def_GNy " + to_string(cfg.GNy) + "u";
	s += "\n#define def_GNz " + to_string(cfg.GNz) + "u";
	s += "\n#define def_Dx " + to_string(cfg.Dx) + "u";
	s += "\n#define def_Dy " + to_string(cfg.Dy) + "u";
	s += "\n#define def_Dz " + to_string(cfg.Dz) + "u";
	s += "\n#define def_Ox " + to_string(cfg.Ox);
	s += "\n#define def_Oy " + to_string(cfg.Oy);
	s += "\n#define def_Oz " + to_string(cfg.Oz);
	s += "\n#define def_west_x " + to_string(west);
	s += "\n#define def_east_x " + to_string(east);
	s += "\n#define def_south_y " + to_string(south);
	s += "\n#define def_north_y " + to_string(north);
	s += "\n#define def_top_z " + to_string(top);
	s += "\n#define def_has_west " + to_string(inside(west, cfg.Nx));
	s += "\n#define def_has_east " + to_string(inside(east, cfg.Nx));
	s += "\n#define def_has_south " + to_string(inside(south, cfg.Ny));
	s += "\n#define def_has_north " + to_string(inside(north, cfg.Ny));
	s += "\n#define def_has_top " + to_string(inside(top, cfg.Nz));
	s += "\n#define def_Ax " + to_string(cfg.Ny * cfg.Nz) + "u";
	s += "\n#define def_Ay " + to_string(cfg.Nz * cfg.Nx) + "u";
	s += "\n#define def_Az " + to_string(cfg.Nx * cfg.Ny) + "u";
	s += "\n#define def_domain_offset_x " + to_string(0.5f * (float)((int)cfg.Nx + 2 * cfg.Ox + (int)cfg.Dx * (2 * (int)(cfg.Dx > 1u) - (int)cfg.Nx))) + "f";
	s += "\n#define def_domain_offset_y " + to_string(0.5f * (float)((int)cfg.Ny + 2 * cfg.Oy + (int)cfg.Dy * (2 * (int)(cfg.Dy > 1u) - (int)cfg.Ny))) + "f";
	s += "\n#define def_domain_offset_z " + to_string(0.5f * (float)((int)cfg.Nz + 2 * cfg.Oz + (int)cfg.Dz * (2 * (int)(cfg.Dz > 1u) - (int)cfg.Nz))) + "f";

	s += "\n#define D3Q" + to_string(f.velocity_set);
	s += "\n#define def_velocity_set " + to_string(f.velocity_set) + "u";
	s += "\n#define def_dimensions 3u";
	s += "\n#define def_transfers " + to_string(f.face_ddfs) + "u";
	s += "\n#define def_c 0.57735027f";
	s += "\n#define def_tau " + to_string(tau) + "f";
	s += "\n#define def_w " + to_string(1.0f / tau) + "f";
	s += "\n#define def_trt_magic " + to_string(trt_magic_parameter) + "f";

	if(f.velocity_set == 27u) {
		s += "\n#define def_w0 (1.0f/3.375f)";
		s += "\n#define def_ws (1.0f/13.5f)";
		s += "\n#define def_we (1.0f/54.0f)";
		s += "\n#define def_wc (1.0f/216.0f)";
	} else {
		s += "\n#define def_w0 (1.0f/3.0f)";
		s += "\n#define def_ws (1.0f/18.0f)";
		s += "\n#define def_we (1.0f/36.0f)";
	}
#if defined(SRT)
	s += "\n#define SRT";
#elif defined(TRT)
	s += "\n#define TRT";
#endif

	s += "\n#define TYPE_S 0x01";
	s += "\n#define TYPE_E 0x02";
	s += "\n#define TYPE_T 0x04";
	s += "\n#define TYPE_F 0x08";
	s += "\n#define TYPE_I 0x10";
	s += "\n#define TYPE_G 0x20";
	s += "\n#define TYPE_X 0x40";
	s += "\n#define TYPE_Y 0x80";
	s += "\n#define TYPE_BO 0x03";
	s += "\n#define TYPE_SU 0x38";

	if(f.storage == DDF_Storage::FP16S) {
		s += "\n#define FP16S";
		s += "\n#define fpxx half";
		s += "\n#define fpxx_copy ushort";
		s += "\n#define load(p,o) (vload_half(o,p)*3.0517578E-5f)";
		s += "\n#define store(p,o,x) vstore_half_rte((x)*32768.0f,o,p)";
	} else if(f.storage == DDF_Storage::FP16C) {
		s += "\n#define FP16C";
		s += "\n#define fpxx ushort";
		s += "\n#define fpxx_copy ushort";
		s += "\n#define load(p,o) half_to_float_custom((p)[o])";
		s += "\n#define store(p,o,x) (p)[o]=float_to_half_custom(x)";
	} else {
		s += "\n#define FP32";
		s += "\n#define fpxx float";
		s += "\n#define fpxx_copy float";
		s += "\n#define load(p,o) ((p)[o])";
		s += "\n#define store(p,o,x) (p)[o]=(x)";
	}

#ifdef UPDATE_FIELDS
	s += "\n#define UPDATE_FIELDS";
#endif
	s += "\n#define VOLUME_FORCE";
	s += "\n#define EQUILIBRIUM_BOUNDARIES";
	s += "\n#define FORCE_FIELD";
	if(cfg.free_slip_boundaries) s += "\n#define FREE_SLIP_BOUNDARIES";

	if(f.temperature_enabled) {
		s += "\n#define TEMPERATURE";
		s += "\n#define def_q_temp " + to_string(f.temperature_set) + "u";
		s += "\n#define def_q_temp_face " + to_string(f.temperature_face_ddfs) + "u";
		s += f.temperature == Temperature_Lattice::Q19 ? "\n#define TEMPERATURE_D3Q19" : "\n#define TEMPERATURE_D3Q7";
		s += "\n#define def_w_T " + to_string(1.0f / (0.5f + cfg.alpha / f.temperature_cs2)) + "f";
		s += "\n#define def_beta " + to_string(cfg.beta) + "f";
		s += "\n#define def_T_avg " + to_string(cfg.T_ref) + "f";
		s += "\n#define def_T_ref " + to_string(cfg.T_ref) + "f";
	}

	if(f.subgrid.enabled) {
		const float prefactor = 18.0f * std::sqrt(2.0f) * sq(f.subgrid.smagorinsky_constant);
		s += "\n#define SUBGRID";
		s += "\n#define def_sgs_prefactor " + to_string(prefactor) + "f";
		s += "\n#define def_sgs_buckets " + to_string(kSgsBuckets) + "u";
		if(f.subgrid.fixed_eddy_viscosity >= 0.0f) {
			s += "\n#define SUBGRID_FIXED_EDDY_VISCOSITY";
			s += "\n#define def_sgs_fixed_nu_t " + to_string(f.subgrid.fixed_eddy_viscosity) + "f";
		}
		if(f.subgrid.scalar_coupling && f.temperature_enabled) {
			const float stf = 1.0f / (3.0f * f.subgrid.turbulent_prandtl * f.temperature_cs2);
			s += "\n#define SUBGRID_SCALAR";
			s += "\n#define def_sgs_scalar_tau_factor " + to_string(stf) + "f";
		}
	}

	const Wall_Model_Lattice& wm = f.wall_model;
	if(wm.enabled) {
		s += "\n#define WALL_MODEL";
		s += "\n#define def_wm_cd_h " + to_string(wm.cd_h) + "f";
		s += "\n#define def_wm_cd_v " + to_string(wm.cd_v) + "f";
		s += "\n#define def_wm_smooth_h " + to_string(wm.smooth_h ? 1 : 0);
		s += "\n#define def_wm_smooth_v " + to_string(wm.smooth_v ? 1 : 0);
		s += "\n#define def_wm_nu " + to_string(wm.nu_lbm) + "f";
		s += "\n#define def_wm_kappa " + to_string(wm.kappa) + "f";
		s += "\n#define def_wm_log_E " + to_string(wm.log_E) + "f";
		s += "\n#define def_wm_re_laminar " + to_string(wm.re_laminar) + "f";
		if(wm.sgs) {
			s += "\n#define WALL_MODEL_SGS";
			s += "\n#define def_wm_sgs_layers " + to_string(wm.sgs_layers) + "f";
		}
		if(wm.ibm) {
			s += "\n#define WALL_MODEL_IBM";
			s += "\n#define def_wm_z0_h " + to_string(wm.z0_h_lu) + "f";
			s += "\n#define def_wm_z0_v " + to_string(wm.z0_v_lu) + "f";
			s += "\n#define def_wm_ibm_retraction " + to_string(wm.ibm_retraction_lu) + "f";
			s += "\n#define def_wm_ibm_first_cell_dist " + to_string(Wall_Model_Lattice::first_cell_distance_lu) + "f";
			s += "\n#define def_wm_ibm_min_weight 0.01f";
			s += "\n#define def_wm_ibm_cos_h 0.70710678f";
		}
	}

	if(f.surface_ibm.enabled) {
		s += "\n#define SURFACE_IBM";
		if(f.surface_ibm.support_z_min >= 0) {
			s += "\n#define SURFACE_IBM_BOUNDED_Z";
			s += "\n#define def_ibm_z_min " + to_string(f.surface_ibm.support_z_min);
			s += "\n#define def_ibm_z_max " + to_string(f.surface_ibm.support_z_max);
		}
	}

	s += "\n#define def_downstream_face " + to_string(buffer_downstream_face_id);
	if(buffer_nudging_active) {
		s += "\n#define BUFFER_NUDGING";
		s += "\n#define def_buffer_cells " + to_string(max(0, buffer_n_cells)) + "u";
		s += "\n#define def_buffer_inv_tau " + to_string(buffer_inv_tau_lbmu) + "f";
		s += "\n#define def_buffer_nudge_z " + to_string(buffer_nudge_vertical == 1 ? 1 : 0);
	}
	if(top_sponge_active) {
		s += "\n#define TOP_SPONGE";
		s += "\n#define def_sponge_cells " + to_string(max(1, sponge_n_cells)) + "u";
		s += "\n#define def_sponge_inv_tau " + to_string(sponge_inv_tau_lbmu) + "f";
		s += "\n#define def_sponge_ref_mode " + to_string(sponge_ref_mode);
	}
	return s + "\n";
}

} // namespace luw
