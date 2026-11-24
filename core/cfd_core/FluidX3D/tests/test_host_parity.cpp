#include "luw/case_dump.hpp"
#include "luw/config_dump.hpp"
#include "luw/context.hpp"
#include "luw/damping_layers.hpp"
#include "luw/deck.hpp"
#include "luw/domain.hpp"
#include "luw/features.hpp"
#include "luw/geometry.hpp"
#include "luw/inflow_data.hpp"
#include "luw/lattice_config.hpp"
#include "luw/launch.hpp"
#include "luw/memory_fit.hpp"
#include "luw/nested_grid_plan.hpp"
#include "luw/nested_interface.hpp"
#include "luw/opencl_kernels.hpp"
#include "luw/particle_advection_config.hpp"
#include "luw/physical_output.hpp"
#include "luw/physics.hpp"
#include "luw/probes.hpp"
#include "luw/schedule.hpp"
#include "luw/settings.hpp"
#include "luw/status_line.hpp"
#include "luw/surface_ibm_config.hpp"
#include "luw/surface_ibm_geometry.hpp"
#include "luw/thermal_bc.hpp"
#include "luw/vk_inlet_settings.hpp"
#include "luw/vtk_output.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect_true(const bool cond, const std::string& msg) {
	if (!cond) {
		std::cerr << "[FAIL] " << msg << "\n";
		++g_failures;
	}
}

void expect_near(const double actual, const double expected, const double tol, const std::string& msg) {
	if (!std::isfinite(actual) || std::fabs(actual - expected) > tol) {
		std::cerr << "[FAIL] " << msg << ": actual=" << actual << ", expected=" << expected
		          << ", tol=" << tol << "\n";
		++g_failures;
	}
}

struct TempDirGuard {
	std::filesystem::path dir;
	explicit TempDirGuard(const std::string& name) {
		dir = std::filesystem::temp_directory_path() / ("fluidx3d_host_test_" + name);
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
		std::filesystem::create_directories(dir);
	}
	~TempDirGuard() {
		std::error_code ec;
		std::filesystem::remove_all(dir, ec);
	}
};

void write_text(const std::filesystem::path& path, const std::string& content) {
	std::filesystem::create_directories(path.parent_path());
	std::ofstream out(path, std::ios::out | std::ios::trunc | std::ios::binary);
	if (!out.is_open()) throw std::runtime_error("cannot create test file " + path.string());
	out << content;
}

void test_launch_options() {
	using namespace luw::app;
	{
		const LaunchOptions o = parse_launch_options({
			"--progress=json", "--dump-config", "out.txt", "--parse-only", "case/conf.luw"
		});
		expect_true(o.error.empty(), "launch valid args have no error");
		expect_true(o.progress == ProgressOutput::json, "launch --progress=json");
		expect_true(o.dump_config == "out.txt", "launch --dump-config");
		expect_true(o.parse_only, "launch --parse-only");
		expect_true(o.case_arguments.size() == 1u && o.case_arguments[0] == "case/conf.luw",
		            "launch case argument preserved");
	}
	{
		const LaunchOptions o = parse_launch_options({"--validate-deck", "--progress-json", "a.luwpf"});
		expect_true(o.error.empty(), "launch --validate-deck/--progress-json valid");
		expect_true(o.parse_only, "launch --validate-deck alias sets parse_only");
		expect_true(o.progress == ProgressOutput::json, "launch --progress-json alias");
	}
	{
		const LaunchOptions o = parse_launch_options({"--progress=invalid"});
		expect_true(!o.error.empty(), "launch invalid progress rejected");
	}
}

void test_deck_parsing_all_culbm_fields() {
	TempDirGuard tmp("all_fields");
	const std::filesystem::path deck_path = tmp.dir / "conf.luw";
	write_text(deck_path, R"(
# Comprehensive CULBM-parity deck test
cfd_solver = fluidx3d
casename = TestCity
datetime = 20250601090000
validation = pass
base_height = 20.0
si_x_cfd = [0, 400]
si_y_cfd = [0, 300]
si_z_cfd = [0, 200]
mesh_control = cell_size
cell_size = 4.0
n_gpu = [2, 1, 1]
downstream_bc = +x
downstream_open_face = true
high_order = true
flux_correction = true
coriolis_term = true
enable_buffer_nudging = true
buffer_thickness_m = 40.0
buffer_tau_s = 120.0
buffer_nudge_vertical = 1
enable_top_sponge = true
sponge_thickness_m = 48.0
sponge_tau_s = 90.0
sponge_ref_mode = 0
run_nstep = 1500
purge_avg = 500
purge_avg_stride = 5
unsteady_output = 250
culbm_unsteady_start_step = 500
output_tke_ti_tls = [tke, ti]
culbm_output_global_vtk = true
culbm_output_global_netcdf = true
culbm_output_agl_vtk = true
culbm_output_agl_netcdf = true
cut_lon_manual = [113.5, 113.504]
cut_lat_manual = [22.8, 22.803]
utm_crs = EPSG:32649
rotate_deg = 15.0
probes = [center, centerEEN, 113.502:22.8015W10S5]
probes_output = 300
buoyancy = true
culbm_boussinesq_reference_temperature_k = 298.15
culbm_velocity_set = D3Q27
culbm_ddf_storage = FP32
culbm_temperature_lattice = D3Q19
culbm_sgs_enable = true
culbm_sgs_cs = 0.16
culbm_sgs_scalar_coupling = true
culbm_sgs_turbulent_prandtl = 0.85
culbm_base_kinematic_viscosity_m2_s = 1.5e-5
culbm_base_thermal_diffusivity_m2_s = 2.2e-5
culbm_sgs_diagnostics_interval = 100
culbm_wall_model = true
culbm_wall_model_kappa = 0.40
culbm_wall_model_z0_ground_m = 0.05
culbm_wall_model_z0_building_m = 0.02
culbm_wall_model_sgs_layers = 4
culbm_wall_model_ibm = true
ibm_enabler = true
culbm_surface_ibm_geometry_policy = all_triangles
culbm_surface_ibm_marker_spacing_lu = 0.75
culbm_surface_ibm_forcing_iterations = 4
culbm_surface_ibm_residual_tolerance = 1.0e-4
culbm_surface_ibm_relaxation = 0.85
culbm_surface_ibm_diagnostics_interval = 200
cuda_vertical_nesting_agl = [40, 120]
vk_inlet_enable = true
vk_inlet_ti = 0.12
vk_inlet_l = 25.0
vk_inlet_nmodes = 32
vk_inlet_seed = 777
vk_inlet_update_stride = 2
vk_inlet_anisotropy = [1.0, 0.8, 0.5]
culbm_advection_enabled = true
culbm_advection_mode = automatic
culbm_advection_integrator = rk4
culbm_advection_output_interval_s = 10.0
culbm_advection_release_interval_s = 2.5
culbm_advection_lifetime_s = 30.0
culbm_advection_auto_spacing_m = [5, 5, 2]
culbm_advection_auto_min_m = [50, 60, 10]
culbm_advection_auto_max_m = [70, 80, 20]
)");

	luw::cases::CaseSettings s;
	luw::cases::read_case_settings_from_path(deck_path.string(), s);
	luw::cases::apply_lattice_selection(s);
	luw::cases::apply_model_selection(s);

	expect_true(s.caseName == "TestCity", "casename parsed");
	expect_true(s.datetime == "20250601090000", "datetime parsed");
	expect_near(s.cell_m, 4.0, 1e-6, "cell_size parsed");
	expect_true(s.Dx == 2u && s.Dy == 1u && s.Dz == 1u, "gpu_decompose parsed");
	expect_true(s.downstream_bc == "+x" && s.downstream_open_face, "downstream_bc & open face");
	expect_true(s.use_high_order && s.flux_correction && s.enable_coriolis, "high_order/flux/coriolis");
	expect_true(s.run_nstep_override == 1500ull && s.purge_avg_steps == 500u && s.purge_avg_stride == 5u,
	            "run/avg schedule fields");
	expect_true(s.unsteady_output_interval == 250u && s.culbm_unsteady_start_step == 500ull,
	            "unsteady schedule fields");
	expect_true(s.output_tke_in_avg_vtk && s.output_ti_in_avg_vtk && !s.output_tls_in_avg_vtk,
	            "output_tke_ti_tls selective mask");
	expect_true(s.culbm_output_global_vtk && s.culbm_output_global_netcdf &&
	            s.culbm_output_agl_vtk && s.culbm_output_agl_netcdf &&
	            s.culbm_output_physical_requested, "physical outputs enabled");
	expect_true(s.momentum_lattice_setting == Momentum_Lattice::Q27, "D3Q27 selected");
	expect_true(s.ddf_storage_setting == DDF_Storage::FP32, "FP32 DDF storage selected");
	expect_true(s.temperature_lattice_setting == Temperature_Lattice::Q19, "D3Q19 thermal selected");
	expect_true(s.culbm_sgs_enabled && std::fabs(s.culbm_sgs_cs - 0.16) < 1e-6 &&
	            std::fabs(s.culbm_sgs_turbulent_prandtl - 0.85) < 1e-6 &&
	            s.culbm_sgs_diagnostics_interval == 100u, "SGS fields parsed");
	expect_true(s.wall_model_settings.enabled && std::fabs(s.wall_model_settings.kappa - 0.40f) < 1e-5f &&
	            s.wall_model_settings.sgs_layers == 4u && s.wall_model_settings.surface_ibm, "wall model fields");
	expect_true(s.surface_ibm_settings.enabled &&
	            s.surface_ibm_settings.geometry_policy == luw::surface_ibm::GeometryPolicy::AllTriangles &&
	            s.surface_ibm_settings.forcing_iterations == 4u &&
	            s.surface_ibm_settings.diagnostics_interval == 200u, "SurfaceIBM fields parsed");
	expect_true(s.cuda_vertical_nesting_agl_si.size() == 2u &&
	            std::fabs(s.cuda_vertical_nesting_agl_si[0] - 40.0f) < 1e-5f &&
	            std::fabs(s.cuda_vertical_nesting_agl_si[1] - 120.0f) < 1e-5f,
	            "vertical nesting 3-level heights parsed");
	expect_true(s.vk_inlet_settings.enable && s.vk_inlet_settings.nmodes == 32 &&
	            s.vk_inlet_settings.seed == 777ull && s.vk_inlet_settings.update_stride == 2,
	            "VK inlet fields parsed");
	expect_true(s.particle_advection_settings.enabled &&
	            s.particle_advection_settings.mode == luw::particle_advection::Mode::Automatic &&
	            s.particle_advection_settings.integrator == luw::particle_advection::Integrator::Rk4 &&
	            s.particle_advection_settings.automatic_spacing_m.has_value() &&
	            std::fabs((*s.particle_advection_settings.automatic_spacing_m)[0] - 5.0) < 1e-6,
	            "particle advection fields parsed");

	// Verify RunSchedule
	const luw::run::RunSchedule sched = luw::run::make_run_schedule(s, true);
	expect_true(sched.total_steps == 1500ull && sched.avg_window == 500ull &&
	            sched.avg_start_t == 1001ull && sched.probe_window == 300ull &&
	            sched.probe_start_t == 1201ull, "RunSchedule exact boundaries");

	// Verify OpenCL device define generation (pure CPU string check — NO OpenCL calls!)
	luw::surface_ibm::ScopedConfig ibm_scope(s.surface_ibm_settings);
	units.set_m_kg_s_K(100.0f, 0.1f, 1.0f, 1.0f, 400.0f, 10.0f, 1.225f, 293.15f);
	luw::DomainDeviceConfig dcfg;
	dcfg.Nx = 32u; dcfg.Ny = 32u; dcfg.Nz = 32u;
	dcfg.GNx = 64u; dcfg.GNy = 32u; dcfg.GNz = 32u;
	dcfg.Dx = 2u; dcfg.Dy = 1u; dcfg.Dz = 1u;
	dcfg.nu = 0.01f; dcfg.alpha = 0.015f; dcfg.beta = 0.001f;
	dcfg.features = luw::FeatureSet::current();
	const std::string defs = luw::build_device_defines(dcfg);
	expect_true(defs.find("#define D3Q27") != std::string::npos, "device defines has D3Q27");
	expect_true(defs.find("#define fpxx float") != std::string::npos, "device defines has FP32 fpxx float");
	expect_true(defs.find("#define TEMPERATURE_D3Q19") != std::string::npos, "device defines has TEMPERATURE_D3Q19");
	expect_true(defs.find("#define SUBGRID") != std::string::npos, "device defines has SUBGRID");
	expect_true(defs.find("#define WALL_MODEL") != std::string::npos, "device defines has WALL_MODEL");
	expect_true(defs.find("#define SURFACE_IBM") != std::string::npos, "device defines has SURFACE_IBM");
	expect_true(defs.find("#define WALL_MODEL_IBM") != std::string::npos, "device defines has WALL_MODEL_IBM");
	expect_true(!luw::opencl_c_luw_lbm_kernels().empty(), "LBM OpenCL kernel source non-empty");
	expect_true(!luw::opencl_c_luw_runtime_kernels().empty(), "Runtime OpenCL kernel source non-empty");
	expect_true(!luw::opencl_c_luw_surface_ibm_kernels().empty(), "SurfaceIBM OpenCL kernel source non-empty");
	expect_true(!luw::opencl_c_luw_advection_kernels().empty(), "Advection OpenCL kernel source non-empty");
}

void test_validation_rejections() {
	TempDirGuard tmp("rejections");
	{
		const std::filesystem::path p = tmp.dir / "bad_sgs.luw";
		write_text(p, "culbm_sgs_model = smagorinsky\nculbm_sgs_cs = 0.17\nculbm_sgs_cs_squared = 0.03\n");
		bool threw = false;
		try {
			luw::cases::CaseSettings s;
			luw::cases::read_case_settings_from_path(p.string(), s);
		} catch (const luw::CaseAbortError&) {
			threw = true;
		}
		expect_true(threw, "rejects both culbm_sgs_cs and culbm_sgs_cs_squared");
	}
	{
		const std::filesystem::path p = tmp.dir / "bad_vset.luw";
		write_text(p, "culbm_velocity_set = D3Q15\n");
		bool threw = false;
		try {
			luw::cases::CaseSettings s;
			luw::cases::read_case_settings_from_path(p.string(), s);
		} catch (const luw::CaseAbortError&) {
			threw = true;
		}
		expect_true(threw, "rejects unsupported culbm_velocity_set=D3Q15");
	}
}

void test_vertical_nesting_plan() {
	// 2-level 2:1 plan (ground-up: levels[0]=fine 2x, levels[1]=coarse 1x)
	{
		const luw::VerticalNestingPlan plan = luw::make_vertical_nesting_plan(
			{24.0}, 4.0, 80.0, 16u, 16u, 1u, 1u, 1u);
		expect_true(plan.valid && plan.enabled, "2-level nesting plan succeeds: " + plan.error);
		expect_true(plan.levels.size() == 2u, "2-level count");
		expect_true(plan.levels[0].ratio_to_coarse == 2u && plan.levels[1].ratio_to_coarse == 1u,
		            "2-level ratios fine 2x -> coarse 1x");
		expect_true(plan.levels[0].nx == 32u && plan.levels[0].ny == 32u, "2-level fine horizontal 2x");
	}
	// 3-level 4:2:1 plan (ground-up: levels[0]=fine 4x, levels[1]=middle 2x, levels[2]=coarse 1x)
	{
		const luw::VerticalNestingPlan plan = luw::make_vertical_nesting_plan(
			{16.0, 48.0}, 4.0, 128.0, 16u, 16u, 1u, 1u, 1u);
		expect_true(plan.valid && plan.enabled, "3-level nesting plan succeeds: " + plan.error);
		expect_true(plan.has_three_levels(), "3-level flag");
		expect_true(plan.levels[0].ratio_to_coarse == 4u &&
		            plan.levels[1].ratio_to_coarse == 2u &&
		            plan.levels[2].ratio_to_coarse == 1u, "3-level ratios 4x -> 2x -> 1x");
	}
}

void test_surface_ibm_geometry_builder() {
	Mesh cube(12u, float3(0.0f));
	const float3 v[8] = {
		{2,2,2}, {6,2,2}, {6,6,2}, {2,6,2},
		{2,2,6}, {6,2,6}, {6,6,6}, {2,6,6}
	};
	const int tris[12][3] = {
		{0,2,1},{0,3,2}, {4,5,6},{4,6,7},
		{0,1,5},{0,5,4}, {2,3,7},{2,7,6},
		{1,2,6},{1,6,5}, {3,0,4},{3,4,7}
	};
	for (uint i = 0u; i < 12u; ++i) {
		cube.p0[i] = v[tris[i][0]];
		cube.p1[i] = v[tris[i][1]];
		cube.p2[i] = v[tris[i][2]];
	}
	cube.find_bounds();

	luw::surface_ibm::Config cfg;
	cfg.enabled = true;
	cfg.marker_spacing_lu = 0.5f;
	cfg.geometry_policy = luw::surface_ibm::GeometryPolicy::ExteriorUnion;
	std::vector<luw::surface_ibm::Marker> markers;
	luw::surface_ibm::GeometryReport rep;
	std::string err;
	const bool ok = luw::surface_ibm::build_surface_ibm_geometry(cube, cfg, markers, rep, err);
	expect_true(ok && !markers.empty(), "SurfaceIBM builds cube markers: " + err);
	expect_near(rep.retained_area_lu2, 6.0 * 16.0, 1e-3, "SurfaceIBM cube exterior area == 96 lu^2");
	expect_near(rep.marker_area_lu2, 96.0, 1e-3, "SurfaceIBM marker area sum == 96 lu^2");

	// Z-slab clipping (nested level ownership)
	std::vector<luw::surface_ibm::Marker> slab_markers;
	luw::surface_ibm::GeometryReport slab_rep;
	luw::surface_ibm::GeometrySlab slab{2.5, 5.5, true};
	const bool ok_slab = luw::surface_ibm::build_surface_ibm_geometry(cube, cfg, slab_markers, slab_rep, err, &slab);
	expect_true(ok_slab && !slab_markers.empty() && slab_markers.size() < markers.size(),
	            "SurfaceIBM z-slab clips markers to level height range");
}

void test_probes_and_physical_outputs() {
	const auto geo = luw::run::build_probe_geo_mapping(113.500f, 113.504f, 22.800f, 22.803f, "EPSG:32649", false, 0.0);
	expect_true(geo.valid && geo.utm_zone == 49 && geo.utm_north, "UTM geo mapping valid");
	luw::run::ProbeRequest req;
	std::string err;
	expect_true(luw::run::parse_probe_request("centerEEENN", req, err), "parse_probe_request centerEEENN: " + err);
	expect_true(req.uses_center && req.offset.east_cells == 3 && req.offset.north_cells == 2,
	            "probe grid offset values");
	luw::run::ProbeRequest req_m;
	expect_true(luw::run::parse_probe_request("centerW10S5", req_m, err), "parse_probe_request centerW10S5: " + err);
	expect_true(req_m.uses_center && req_m.offset.mode == luw::run::ProbeOffsetMode::METERS &&
	            std::fabs(req_m.offset.east_m + 10.0) < 1e-6 && std::fabs(req_m.offset.north_m + 5.0) < 1e-6,
	            "probe meter offset values");

	TempDirGuard tmp("phys_out");
	constexpr uint nx = 3u, ny = 3u, nz = 3u;
	constexpr size_t n = (size_t)nx * ny * nz;
	std::vector<float> ux(n, 1.0f), uy(n, 0.5f), uz(n, 0.0f), rho(n, 1.0f), temp(n, 1.0f);
	std::vector<std::uint8_t> flags(n, 0u);
	for (uint y = 0u; y < ny; ++y)
		for (uint x = 0u; x < nx; ++x)
			flags[x + y * nx] = TYPE_S;

	luw::PhysicalGridView view;
	view.nx = nx; view.ny = ny; view.nz = nz; view.z_begin = 0u;
	view.origin_x = 0.0; view.origin_y = 0.0; view.origin_z = 0.5;
	view.spacing_x = 1.0; view.spacing_y = 1.0; view.spacing_z = 1.0;
	view.velocity_x = ux.data(); view.velocity_y = uy.data(); view.velocity_z = uz.data();
	view.density = rho.data(); view.temperature = temp.data(); view.flags = flags.data();
	view.velocity_scale = 10.0; view.density_scale = 1.225;
	view.temperature_scale = 1.0; view.temperature_offset = 293.15;

	std::vector<float> ground((size_t)nx * ny, 0.0f);
	luw::PhysicalAglSurfaceView surf{ground.data(), (std::uint64_t)ground.size()};

	const auto vtk_path = tmp.dir / "global.vtk";
	const auto nc_path = tmp.dir / "global.nc";
	const auto agl_vtk_path = tmp.dir / "agl.vtk";
	const auto agl_nc_path = tmp.dir / "agl.nc";
	const auto avg_vtk_path = tmp.dir / "avg.vtk";

	expect_true(luw::write_global_structured_vtk(vtk_path.string(), view, err), "write_global_structured_vtk: " + err);
	expect_true(luw::write_global_structured_netcdf(nc_path.string(), view, err), "write_global_structured_netcdf: " + err);
	expect_true(luw::write_agl_points_vtk(agl_vtk_path.string(), view, surf, err), "write_agl_points_vtk: " + err);
	expect_true(luw::write_agl_points_netcdf(agl_nc_path.string(), view, surf, err), "write_agl_points_netcdf: " + err);

	std::vector<float> u_interleaved(3u * n, 0.1f), m2(n, 0.002f);
	luw::run::AvgTurbulenceOutput turb{true, true, true};
	luw::run::write_avg_vtk(avg_vtk_path.string(), nx, ny, nz, u_interleaved.data(), rho.data(), temp.data(),
	                        flags.data(), m2.data(), m2.data(), m2.data(), 10ull, false, turb, false);
	expect_true(std::filesystem::file_size(vtk_path) > 100u &&
	            std::filesystem::file_size(nc_path) > 100u &&
	            std::filesystem::file_size(agl_vtk_path) > 100u &&
	            std::filesystem::file_size(agl_nc_path) > 100u &&
	            std::filesystem::file_size(avg_vtk_path) > 100u,
	            "all physical & avg VTK/NetCDF files written cleanly");
}

void test_nested_particle_advection_parity() {
	const std::string adv_src = luw::opencl_c_luw_advection_kernels();
	expect_true(adv_src.find("luw_advection_nested_initialize_regular") != std::string::npos &&
	            adv_src.find("luw_advection_nested_activate") != std::string::npos &&
	            adv_src.find("luw_advection_nested_step") != std::string::npos &&
	            adv_src.find("luw_advection_nested_insert_migrants") != std::string::npos,
	            "OpenCL advection kernels include nested particle advection entry points");

	luw::cases::CaseSettings deck;
	deck.si_size = float3(200.0f, 200.0f, 100.0f);
	deck.Dx = deck.Dy = deck.Dz = 1u;
	deck.particle_advection_settings.enabled = false;
	const auto est_off = luw::cases::estimate_project_gpu_memory_from_cell_size(
		deck, 4.0f, {20.0f}, &deck.particle_advection_settings);
	deck.particle_advection_settings.enabled = true;
	deck.particle_advection_settings.max_particles = 5000000u;
	const auto est_on = luw::cases::estimate_project_gpu_memory_from_cell_size(
		deck, 4.0f, {20.0f}, &deck.particle_advection_settings);
	expect_true(est_on.total_per_device_mb > est_off.total_per_device_mb + 200u,
	            "nested VRAM estimate accounts for simultaneous particle advection");
}

} // namespace

int main() {
	test_launch_options();
	test_deck_parsing_all_culbm_fields();
	test_validation_rejections();
	test_vertical_nesting_plan();
	test_surface_ibm_geometry_builder();
	test_probes_and_physical_outputs();
	test_nested_particle_advection_parity();

	if (g_failures == 0) {
		std::cout << "[PASS] All FluidX3D 3.5 host-only CULBM-parity tests passed.\n";
		return 0;
	}
	std::cerr << "[FAIL] " << g_failures << " test assertion(s) failed.\n";
	return 1;
}
