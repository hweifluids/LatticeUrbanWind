#include "settings.hpp"
#include "config_dump.hpp"
#include "deck.hpp"
#include "features.hpp"
#include "geometry.hpp"
#include "launch.hpp"
#include "memory_fit.hpp"
#include "status_line.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace luw::cases {

using namespace luw::bc;

namespace {

std::string read_line_console() {
	std::string out;
	std::cout.flush();
	std::getline(std::cin, out);
	return out;
}

void read_case_settings_impl(std::string luw_path_input, CaseSettings& settings) {
	settings.culbm_sgs_enabled = get_subgrid_configuration().enabled;
	settings.wall_model_settings = get_wall_model_configuration();
	settings.wall_model_settings.enabled = true; // production deck default: culbm_wall_model = true

	auto trim_local = [](std::string s) {
		const char* ws = " \t\r\n";
		const size_t b = s.find_first_not_of(ws);
		const size_t e = s.find_last_not_of(ws);
		return (b == std::string::npos) ? std::string() : s.substr(b, e - b + 1u);
	};

	luw_path_input = trim_local(luw_path_input);
	if(!luw_path_input.empty()) {
		const char q = luw_path_input.front();
		if((q == '"' || q == '\'') && luw_path_input.size() >= 2u && luw_path_input.back() == q) {
			luw_path_input = trim_local(luw_path_input.substr(1u, luw_path_input.size() - 2u));
		}
		luw_path_input = std::filesystem::path(luw_path_input).make_preferred().string();
	}

	if(!luw_path_input.empty()) {
		std::filesystem::path luw_path_fs(luw_path_input);
		std::string ext = to_lower_ascii(luw_path_fs.extension().string());
		if(ext == ".luwdg") {
			settings.dataset_generation = true;
			println("| Dataset generation mode enabled (*.luwdg).                                  |");
		} else if(ext == ".luwpf") {
			settings.profile_generation = true;
			println("| Profile forcing mode enabled (*.luwpf).                                     |");
		} else if(!ext.empty() && ext != ".luw") {
			println("| WARNING: config suffix is not *.luw, *.luwdg, or *.luwpf; treating as *.luw.|");
		} else if(ext.empty()) {
			println("| WARNING: config has no suffix; treating as *.luw.                           |");
		}
	}

	std::ifstream fin;
	if(!luw_path_input.empty()) {
		std::filesystem::path luw_path_fs(luw_path_input);
		fin.open(luw_path_fs);
		if(fin.is_open()) settings.conf_used_path = luw_path_fs.string();
	}

	auto second_val = [](const std::string& rng) {
		const size_t c = rng.find(',');
		const size_t r = rng.find(']', c);
		if(c == std::string::npos || r == std::string::npos) return 0.0f;
		return (float)atof(rng.substr(c + 1u, r - c - 1u).c_str());
	};
	auto parse_pair_float = [&](const std::string& rng, float& a, float& b) {
		const size_t lb = rng.find('['), rb = rng.find(']', lb);
		if(lb == std::string::npos || rb == std::string::npos) { a = 0.0f; b = 0.0f; return; }
		std::stringstream ss(rng.substr(lb + 1u, rb - lb - 1u));
		std::string token;
		std::vector<float> vals;
		while(std::getline(ss, token, ',')) vals.push_back((float)atof(trim_local(token).c_str()));
		if(vals.size() >= 1u) a = vals[0];
		if(vals.size() >= 2u) b = vals[1];
	};
	auto parse_triplet_uint = [&](const std::string& rng, uint& a, uint& b, uint& c) {
		const size_t lb = rng.find('['), rb = rng.find(']', lb);
		if(lb == std::string::npos || rb == std::string::npos) return;
		std::stringstream ss(rng.substr(lb + 1u, rb - lb - 1u));
		std::string token;
		uint vals[3] = { a, b, c };
		int i = 0;
		while(std::getline(ss, token, ',') && i < 3) vals[i++] = static_cast<uint>(atoi(trim_local(token).c_str()));
		if(i == 3) { a = vals[0]; b = vals[1]; c = vals[2]; }
	};
	auto parse_triplet_float = [&](const std::string& rng, float& a, float& b, float& c) -> bool {
		std::string s = trim_local(rng);
		const size_t lb = s.find('['), rb = s.find(']', lb);
		std::string inside = (lb != std::string::npos && rb != std::string::npos && rb > lb) ? s.substr(lb + 1u, rb - lb - 1u) : s;
		std::stringstream ss(inside);
		std::string token;
		float vals[3] = { a, b, c };
		int i = 0;
		while(std::getline(ss, token, ',') && i < 3) {
			const std::string t = trim_local(token);
			if(t.empty()) return false;
			char* endptr = nullptr;
			const float parsed = std::strtof(t.c_str(), &endptr);
			if(endptr == t.c_str()) return false;
			vals[i++] = parsed;
		}
		if(i != 3) return false;
		a = vals[0]; b = vals[1]; c = vals[2];
		return true;
	};
	auto parse_float_list = [&](const std::string& rng, std::vector<float>& out) {
		out.clear();
		std::string s = trim_local(rng);
		const size_t lb = s.find('['), rb = s.find(']', lb);
		std::string inside = (lb != std::string::npos && rb != std::string::npos && rb > lb) ? s.substr(lb + 1u, rb - lb - 1u) : s;
		std::stringstream ss(inside);
		std::string token;
		while(std::getline(ss, token, ',')) {
			const std::string t = trim_local(token);
			if(!t.empty()) out.push_back((float)atof(t.c_str()));
		}
	};

	if(!fin.is_open()) {
		abort_case("ERROR: config not found. Please provide a valid *.luw, *.luwdg, or *.luwpf and rerun.");
	}

	const ParsedDeck entries = read_deck_entries(fin);
	std::string particle_advection_error;
	if(!luw::particle_advection::parse_config(entries.values, settings.particle_advection_settings, particle_advection_error)) {
		abort_case("| ERROR: invalid CULBM particle-advection config: " + particle_advection_error + " |");
	}
	std::string surface_ibm_error;
	if(!luw::surface_ibm::parse_config(entries.values, settings.surface_ibm_settings, surface_ibm_error)) {
		abort_case("| ERROR: invalid CULBM SurfaceIBM config: " + surface_ibm_error + " |");
	}
	luw::surface_ibm::set_config(settings.surface_ibm_settings);

	std::string mesh_control_val, gpu_memory_val, cell_size_val;
	auto fail_setting = [&](const std::string& message) {
		abort_case("| ERROR: " + message + " |");
	};

	for(const auto& entry : entries.values) {
		const std::string& key = entry.first;
		const std::string& val = entry.second;
		auto unquote = [&](std::string s) { return deck_unquote(std::move(s)); };

		if(key == "casename") settings.caseName = unquote(val);
		else if(key == "datetime") { settings.datetime = unquote(val); settings.datetime_from_config = true; }
		else if(key == "downstream_bc") settings.downstream_bc = unquote(val);
		else if(key == "high_order") {
			bool parsed = false;
			const std::string v = unquote(val);
			if(!v.empty() && deck_try_parse_bool(v, parsed)) settings.use_high_order = parsed;
		} else if(key == "flux_correction") {
			bool parsed = false;
			const std::string v = unquote(val);
			if(!v.empty() && deck_try_parse_bool(v, parsed)) settings.flux_correction = parsed;
		} else if(key == "buoyancy") {
			std::string v = unquote(val);
			if(v.empty()) continue;
			v = to_lower_ascii(v);
			settings.buoyancy_explicit = true;
			bool parsed = true;
			if(deck_try_parse_bool(v, parsed)) settings.buoyancy_enabled = parsed;
			else settings.buoyancy_enabled = true;
		} else if(key == "culbm_boussinesq_reference_temperature_k") {
			const std::string v = trim_local(unquote(val));
			const std::string normalized = to_lower_ascii(v);
			if(normalized == "auto") {
				settings.boussinesq_reference_auto = true;
				settings.boussinesq_reference_setting_kelvin = k_temperature_ref_kelvin;
			} else {
				char* endptr = nullptr;
				const float parsed = std::strtof(v.c_str(), &endptr);
				const bool has_trailing = endptr != nullptr && !trim_local(std::string(endptr)).empty();
				if(v.empty() || endptr == v.c_str() || has_trailing || !std::isfinite(parsed) || parsed <= 0.0f) {
					fail_setting("culbm_boussinesq_reference_temperature_k must be auto or a positive finite Kelvin value.");
				}
				settings.boussinesq_reference_auto = false;
				settings.boussinesq_reference_setting_kelvin = parsed;
			}
		} else if(key == "culbm_velocity_set") {
			const std::string v = to_upper_ascii(unquote(val));
			if(v == "D3Q19" || v == "19") settings.momentum_lattice_setting = Momentum_Lattice::Q19;
			else if(v == "D3Q27" || v == "27") settings.momentum_lattice_setting = Momentum_Lattice::Q27;
			else fail_setting("culbm_velocity_set must be D3Q19 or D3Q27.");
		} else if(key == "culbm_ddf_storage") {
			const std::string v = to_upper_ascii(unquote(val));
			if(v == "FP16C") settings.ddf_storage_setting = DDF_Storage::FP16C;
			else if(v == "FP16S") settings.ddf_storage_setting = DDF_Storage::FP16S;
			else if(v == "FP32") settings.ddf_storage_setting = DDF_Storage::FP32;
			else fail_setting("culbm_ddf_storage must be FP16C, FP16S or FP32.");
		} else if(key == "culbm_temperature_lattice" || key == "temperature_lattice") {
			const std::string v = to_upper_ascii(unquote(val));
			if(v == "D3Q7" || v == "7") settings.temperature_lattice_setting = Temperature_Lattice::Q7;
			else if(v == "D3Q19" || v == "19") settings.temperature_lattice_setting = Temperature_Lattice::Q19;
			else fail_setting("culbm_temperature_lattice must be D3Q7 or D3Q19.");
		} else if(key == "culbm_sgs_enable") {
			bool parsed = false;
			if(!deck_try_parse_bool(val, parsed)) fail_setting("culbm_sgs_enable must be a bool-like value.");
			settings.culbm_sgs_enabled = parsed;
		} else if(key == "culbm_sgs_cs") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || parsed < 0.0 || !std::isfinite((float)parsed)) {
				fail_setting("culbm_sgs_cs must be a finite value >= 0.");
			}
			settings.culbm_sgs_cs = parsed;
			settings.culbm_sgs_cs_explicit = true;
		} else if(key == "culbm_sgs_cs_squared") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || parsed < 0.0) {
				fail_setting("culbm_sgs_cs_squared must be a finite value >= 0.");
			}
			const double cs = std::sqrt(parsed);
			if(!std::isfinite((float)cs)) fail_setting("sqrt(culbm_sgs_cs_squared) exceeds FP32 range.");
			settings.culbm_sgs_cs = cs;
			settings.culbm_sgs_cs_squared_explicit = true;
		} else if(key == "culbm_sgs_scalar_coupling") {
			bool parsed = false;
			if(!deck_try_parse_bool(val, parsed)) fail_setting("culbm_sgs_scalar_coupling must be a bool-like value.");
			settings.culbm_sgs_scalar_coupling = parsed;
		} else if(key == "culbm_wall_model") {
			bool parsed = false;
			if(!deck_try_parse_bool(val, parsed)) fail_setting("culbm_wall_model must be a bool-like value.");
			settings.wall_model_settings.enabled = parsed;
		} else if(key == "culbm_wall_model_ibm") {
			bool parsed = false;
			if(!deck_try_parse_bool(val, parsed)) fail_setting("culbm_wall_model_ibm must be a bool-like value.");
			settings.wall_model_settings.surface_ibm = parsed;
		} else if(key == "culbm_wall_model_z0_ground_m" || key == "culbm_wall_model_z0_building_m") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || parsed < 0.0 || !std::isfinite((float)parsed)) {
				fail_setting(key + " must be a finite roughness length >= 0 m (0 = smooth wall).");
			}
			if(key == "culbm_wall_model_z0_ground_m") settings.wall_model_settings.z0_ground_m = (float)parsed;
			else settings.wall_model_settings.z0_building_m = (float)parsed;
		} else if(key == "culbm_wall_model_sgs_layers") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || parsed < 0.0 || parsed > 64.0 || std::floor(parsed) != parsed) {
				fail_setting("culbm_wall_model_sgs_layers must be an integer in [0, 64].");
			}
			settings.wall_model_settings.sgs_layers = (uint)parsed;
		} else if(key == "culbm_wall_model_kappa") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || !(parsed > 0.0) || parsed > 1.0) {
				fail_setting("culbm_wall_model_kappa must lie in (0, 1].");
			}
			settings.wall_model_settings.kappa = (float)parsed;
		} else if(key == "culbm_sgs_turbulent_prandtl") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || parsed <= 0.0 || !std::isfinite((float)parsed) || !((float)parsed > 0.0f)) {
				fail_setting("culbm_sgs_turbulent_prandtl must be finite and > 0.");
			}
			settings.culbm_sgs_turbulent_prandtl = parsed;
		} else if(key == "culbm_base_kinematic_viscosity_m2_s") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || parsed <= 0.0 || !std::isfinite((float)parsed) || !((float)parsed > 0.0f)) {
				fail_setting("culbm_base_kinematic_viscosity_m2_s must be finite and > 0.");
			}
			settings.culbm_base_kinematic_viscosity_m2_s = parsed;
		} else if(key == "culbm_base_thermal_diffusivity_m2_s") {
			double parsed = 0.0;
			if(!deck_try_parse_finite_double(val, parsed) || parsed <= 0.0 || !std::isfinite((float)parsed) || !((float)parsed > 0.0f)) {
				fail_setting("culbm_base_thermal_diffusivity_m2_s must be finite and > 0.");
			}
			settings.culbm_base_thermal_diffusivity_m2_s = parsed;
		} else if(key == "culbm_sgs_diagnostics_interval") {
			uint parsed = 0u;
			if(!deck_try_parse_uint(val, parsed)) fail_setting("culbm_sgs_diagnostics_interval must be an integer >= 0.");
			settings.culbm_sgs_diagnostics_interval = parsed;
		} else if(key == "downstream_bc_yaw") {
			settings.downstream_bc_yaw = unquote(val);
		} else if(key == "downstream_open_face") {
			bool parsed = false;
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				if(!deck_try_parse_bool(raw, parsed)) println("| WARNING: downstream_open_face expects a bool-like value. Keep default false.  |");
				else settings.downstream_open_face = parsed;
			}
		} else if(key == "base_height") {
			if(!unquote(val).empty()) settings.z_si_offset = (float)atof(unquote(val).c_str());
		} else if(key == "z_limit") {
			if(!unquote(val).empty()) settings.z_limit_override = (float)atof(unquote(val).c_str());
		} else if(key == "memory_lbm") {
			if(!unquote(val).empty()) settings.memory = (uint)atoi(unquote(val).c_str());
		} else if(key == "si_x_cfd") {
			if(!unquote(val).empty()) settings.si_size.x = second_val(val);
		} else if(key == "si_y_cfd") {
			if(!unquote(val).empty()) settings.si_size.y = second_val(val);
		} else if(key == "si_z_cfd") {
			if(!unquote(val).empty()) settings.si_size.z = second_val(val);
		} else if(key == "enable_buffer_nudging") {
			bool parsed = false;
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				if(!deck_try_parse_bool(raw, parsed)) println("| WARNING: enable_buffer_nudging expects a bool-like value. Keep current/default.|");
				else settings.enable_buffer_nudging = parsed;
			}
		} else if(key == "buffer_thickness_m") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.buffer_thickness_m = (float)atof(raw.c_str());
		} else if(key == "buffer_tau_s") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.buffer_tau_s = (float)atof(raw.c_str());
		} else if(key == "buffer_nudge_vertical") {
			bool parsed = false;
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				if(!deck_try_parse_bool(raw, parsed)) println("| WARNING: buffer_nudge_vertical expects a bool-like value. Keep current/default.|");
				else settings.buffer_nudge_vertical = parsed ? 1 : 0;
			}
		} else if(key == "enable_top_sponge") {
			bool parsed = false;
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				if(!deck_try_parse_bool(raw, parsed)) println("| WARNING: enable_top_sponge expects a bool-like value. Keep current/default.   |");
				else settings.enable_top_sponge = parsed;
			}
		} else if(key == "sponge_thickness_m") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.sponge_thickness_m = (float)atof(raw.c_str());
		} else if(key == "sponge_tau_s") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.sponge_tau_s = (float)atof(raw.c_str());
		} else if(key == "sponge_ref_mode") {
			const std::string raw = unquote(val);
			const std::string v = to_lower_ascii(raw);
			if(v == "0" || v == "mode0" || v == "mode_0") settings.sponge_ref_mode = 0;
			else if(v == "1" || v == "mode1" || v == "mode_1" || v == "geostrophic") settings.sponge_ref_mode = 1;
			else {
				char* endptr = nullptr;
				const long parsed = std::strtol(raw.c_str(), &endptr, 10);
				if(endptr != raw.c_str() && *endptr == '\0') settings.sponge_ref_mode = (int)parsed;
				else { println("| WARNING: sponge_ref_mode parse failed. Fallback to mode 0.                  |"); settings.sponge_ref_mode = 0; }
			}
		} else if(key == "mesh_control") mesh_control_val = unquote(val);
		else if(key == "gpu_memory") gpu_memory_val = unquote(val);
		else if(key == "cell_size") cell_size_val = unquote(val);
		else if(key == "cuda_vertical_nesting_agl") parse_float_list(val, settings.cuda_vertical_nesting_agl_si);
		else if(key == "n_gpu") { if(!unquote(val).empty()) parse_triplet_uint(val, settings.Dx, settings.Dy, settings.Dz); }
		else if(key == "research_output") { if(!unquote(val).empty()) settings.research_output_steps = (uint)atoi(unquote(val).c_str()); }
		else if(key == "probes_output") {
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				const int v = atoi(raw.c_str());
				settings.probes_output_defined = true;
				if(v > 0) settings.probes_output_steps = (uint)v;
				else {
					settings.probes_output_steps = 0u;
					println("| WARNING: probes_output must be > 0 to take effect. Fallback to legacy window. |");
				}
			}
		} else if(key == "unsteady_output") {
			const std::string raw = unquote(val);
			if(!raw.empty()) { const int v = atoi(raw.c_str()); settings.unsteady_output_interval = v > 0 ? (uint)v : 0u; }
		} else if(key == "culbm_unsteady_start_step") {
			const std::string raw = unquote(val);
			if(!raw.empty()) { const long long v = atoll(raw.c_str()); settings.culbm_unsteady_start_step = v > 0ll ? (ulong)v : 0ull; }
		} else if(key == "run_nstep") {
			const std::string raw = unquote(val);
			if(!raw.empty()) { const long long v = atoll(raw.c_str()); settings.run_nstep_override = v > 0ll ? (ulong)v : 0ull; }
		} else if(key == "purge_avg") {
			const std::string raw = unquote(val);
			if(!raw.empty()) { const int v = atoi(raw.c_str()); settings.purge_avg_steps = v > 0 ? (uint)v : 0u; }
		} else if(key == "purge_avg_stride") {
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				const int v = atoi(raw.c_str());
				if(v > 0) settings.purge_avg_stride = (uint)v;
				else { settings.purge_avg_stride = 1u; println("| WARNING: purge_avg_stride must be > 0. Fallback to 1 (every step).            |"); }
			}
		} else if(key == "output_tke_ti_tls") {
			const std::string list_text = trim_local(unquote(val));
			if(!list_text.empty()) {
				const size_t lb = list_text.find('['), rb = list_text.find(']', lb);
				if(lb == std::string::npos || rb == std::string::npos || rb <= lb) {
					println("| WARNING: output_tke_ti_tls expects [tke,ti,tls]. Keep default output set.    |");
				} else {
					settings.output_tke_in_avg_vtk = false;
					settings.output_ti_in_avg_vtk = false;
					settings.output_tls_in_avg_vtk = false;
					std::stringstream ss(list_text.substr(lb + 1u, rb - lb - 1u));
					std::string token;
					while(std::getline(ss, token, ',')) {
						const std::string item = to_lower_ascii(trim_local(token));
						if(item.empty()) continue;
						if(item == "tke") settings.output_tke_in_avg_vtk = true;
						else if(item == "ti") settings.output_ti_in_avg_vtk = true;
						else if(item == "tls") settings.output_tls_in_avg_vtk = true;
						else println("| WARNING: output_tke_ti_tls token '" + item + "' is unknown and ignored.       |");
					}
				}
			}
		} else if(key == "culbm_output_global_vtk" || key == "physical_output_global_vtk") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.culbm_output_global_vtk = parsed;
			else if(!raw.empty()) println("| WARNING: culbm_output_global_vtk expects a bool-like value. Disabled.       |");
		} else if(key == "culbm_output_global_netcdf" || key == "physical_output_global_netcdf") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.culbm_output_global_netcdf = parsed;
			else if(!raw.empty()) println("| WARNING: culbm_output_global_netcdf expects a bool-like value. Disabled.    |");
		} else if(key == "culbm_output_global_vtkhdf" || key == "physical_output_global_vtkhdf") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.culbm_output_global_vtkhdf = parsed;
			else if(!raw.empty()) println("| WARNING: culbm_output_global_vtkhdf expects a bool-like value. Disabled.    |");
		} else if(key == "culbm_output_agl_vtk" || key == "physical_output_agl_vtk") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.culbm_output_agl_vtk = parsed;
			else if(!raw.empty()) println("| WARNING: culbm_output_agl_vtk expects a bool-like value. Disabled.          |");
		} else if(key == "culbm_output_agl_netcdf" || key == "physical_output_agl_netcdf") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.culbm_output_agl_netcdf = parsed;
			else if(!raw.empty()) println("| WARNING: culbm_output_agl_netcdf expects a bool-like value. Disabled.       |");
		} else if(key == "validation") {
			settings.validation_status = unquote(val);
		} else if(key == "probes") {
			settings.probes_raw_text = trim_local(val);
			settings.probes_defined = !settings.probes_raw_text.empty();
		} else if(key == "coriolis_term") {
			const std::string v = to_lower_ascii(unquote(val));
			bool parsed = false;
			if(!v.empty() && deck_try_parse_bool(v, parsed)) settings.enable_coriolis = parsed;
		} else if(key == "turb_inflow_enable" || key == "vk_inlet_enable") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty()) {
				if(!deck_try_parse_bool(raw, parsed)) println("| WARNING: turb_inflow_enable expects a bool-like value. Keep current/default.  |");
				else settings.vk_inlet_settings.enable = parsed;
			}
		} else if(key == "vk_inlet_ti") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.vk_inlet_settings.ti = (float)atof(raw.c_str());
		} else if(key == "vk_inlet_sigma") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.vk_inlet_settings.sigma_si = (float)atof(raw.c_str());
		} else if(key == "vk_inlet_l") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.vk_inlet_settings.L_si = (float)atof(raw.c_str());
		} else if(key == "vk_inlet_nmodes") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.vk_inlet_settings.nmodes = atoi(raw.c_str());
		} else if(key == "vk_inlet_seed") {
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				char* endptr = nullptr;
				const unsigned long long parsed = std::strtoull(raw.c_str(), &endptr, 10);
				if(endptr == raw.c_str()) println("| WARNING: vk_inlet_seed parse failed. Keep previous/default seed.             |");
				else settings.vk_inlet_settings.seed = (ulong)parsed;
			}
		} else if(key == "vk_inlet_update_stride") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.vk_inlet_settings.update_stride = atoi(raw.c_str());
		} else if(key == "vk_inlet_uc_mode") {
			const std::string v = to_upper_ascii(unquote(val));
			if(v == "NORM_MEAN") settings.vk_inlet_settings.uc_mode = VkInletUcMode::NORM_MEAN;
			else if(v == "NORMAL_COMPONENT") settings.vk_inlet_settings.uc_mode = VkInletUcMode::NORMAL_COMPONENT;
			else if(!v.empty()) println("| WARNING: vk_inlet_uc_mode invalid. Use NORMAL_COMPONENT or NORM_MEAN.        |");
		} else if(key == "vk_inlet_same_realization_all_faces") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.vk_inlet_settings.same_realization_all_faces = parsed;
			else if(!raw.empty()) println("| WARNING: vk_inlet_same_realization_all_faces expects a bool-like value.       |");
		} else if(key == "vk_inlet_stride_interpolation") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.vk_inlet_settings.stride_interpolation = parsed;
			else if(!raw.empty()) println("| WARNING: vk_inlet_stride_interpolation expects a bool-like value.             |");
		} else if(key == "vk_inlet_inflow_only") {
			bool parsed = false; const std::string raw = unquote(val);
			if(!raw.empty() && deck_try_parse_bool(raw, parsed)) settings.vk_inlet_settings.inflow_only = parsed;
			else if(!raw.empty()) println("| WARNING: vk_inlet_inflow_only expects a bool-like value.                      |");
		} else if(key == "vk_inlet_face_mode") {
			std::string v = unquote(val);
			if(v.empty()) continue;
			std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return c == '-' ? '_' : (char)std::toupper(c); });
			if(v == "AUTO" || v == "AUTO_SIDES" || v == "BY_INFLOW_ONLY" || v == "BUSINESS_DEFAULT" || v == "DEFAULT")
				settings.vk_inlet_settings.face_mode = VkInletFaceMode::AUTO_SIDES;
			else if(v == "TARGET_INFLOW" || v == "INFLOW" || v == "TARGET" || v == "UPSTREAM_ONLY")
				settings.vk_inlet_settings.face_mode = VkInletFaceMode::TARGET_INFLOW;
			else if(v == "EXCLUDE_DOWNSTREAM" || v == "EXCEPT_DOWNSTREAM" || v == "ALL_EXCEPT_DOWNSTREAM" || v == "NON_DOWNSTREAM")
				settings.vk_inlet_settings.face_mode = VkInletFaceMode::EXCLUDE_DOWNSTREAM;
			else if(v == "EXCLUDE_DOWNSTREAM_SIDES" || v == "EXCEPT_DOWNSTREAM_SIDES" || v == "SIDE_EXCEPT_DOWNSTREAM" ||
			        v == "SIDES_EXCEPT_DOWNSTREAM" || v == "NON_DOWNSTREAM_SIDES" || v == "SIDE_FACES_EXCEPT_DOWNSTREAM")
				settings.vk_inlet_settings.face_mode = VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES;
			else if(v == "ALL_SIDES" || v == "SIDE_FACES" || v == "ALL_SIDE_FACES" || v == "SIDES_ONLY" || v == "ALL_SIDES_NO_TOP")
				settings.vk_inlet_settings.face_mode = VkInletFaceMode::ALL_SIDES;
			else if(v == "ALL" || v == "ALL_SELECTED" || v == "ALL_FACES")
				settings.vk_inlet_settings.face_mode = VkInletFaceMode::ALL_SELECTED;
			else println("| WARNING: vk_inlet_face_mode invalid. Use AUTO_SIDES/ALL_SIDES/etc.          |");
		} else if(key == "vk_inlet_anisotropy" || key == "vk_inlet_anisotropy_scale" || key == "vk_inlet_aniso_scale") {
			if(unquote(val).empty()) continue;
			float ax = settings.vk_inlet_settings.anisotropy_scale.x;
			float ay = settings.vk_inlet_settings.anisotropy_scale.y;
			float az = settings.vk_inlet_settings.anisotropy_scale.z;
			if(!parse_triplet_float(unquote(val), ax, ay, az)) {
				println("| WARNING: vk_inlet_anisotropy expects [a,b,c]. Keep previous/default.         |");
			} else {
				settings.vk_inlet_settings.anisotropy_scale = float3(ax, ay, az);
			}
		} else if(key == "cut_lon_manual") {
			if(!unquote(val).empty()) { parse_pair_float(val, settings.cut_lon_min_deg, settings.cut_lon_max_deg); settings.has_cut_lon_manual = true; }
		} else if(key == "cut_lat_manual") {
			if(!unquote(val).empty()) { parse_pair_float(val, settings.cut_lat_min_deg, settings.cut_lat_max_deg); settings.has_cut_lat_manual = true; }
		} else if(key == "utm_crs") {
			const std::string raw = unquote(val);
			if(!raw.empty()) settings.utm_crs_from_config = raw;
		} else if(key == "rotate_deg") {
			const std::string raw = unquote(val);
			if(!raw.empty()) {
				char* endptr = nullptr;
				const double parsed = std::strtod(raw.c_str(), &endptr);
				if(endptr != raw.c_str() && std::isfinite(parsed)) { settings.rotate_deg_from_config = parsed; settings.has_rotate_deg = true; }
			}
		} else if(key == "inflow") {
			if(!unquote(val).empty()) parse_float_list(val, settings.inflow_list);
		} else if(key == "angle") {
			if(!unquote(val).empty()) parse_float_list(val, settings.angle_list);
		}
	}

	if(settings.culbm_sgs_cs_explicit && settings.culbm_sgs_cs_squared_explicit) {
		fail_setting("culbm_sgs_cs and culbm_sgs_cs_squared are mutually exclusive.");
	}
	settings.culbm_output_global_requested =
		settings.culbm_output_global_vtk ||
		settings.culbm_output_global_netcdf ||
		settings.culbm_output_global_vtkhdf;
	settings.culbm_output_agl_requested =
		settings.culbm_output_agl_vtk ||
		settings.culbm_output_agl_netcdf;
	settings.culbm_output_physical_requested =
		settings.culbm_output_global_requested ||
		settings.culbm_output_agl_requested;
	if(!settings.memory) settings.memory = 6000u;
	if(settings.Dx == 0u) settings.Dx = 1u;
	if(settings.Dy == 0u) settings.Dy = 1u;
	if(settings.Dz == 0u) settings.Dz = 1u;

	if(settings.vk_inlet_settings.ti < 0.0f) { println("| WARNING: vk_inlet_ti is negative. It is clamped to 0.                       |"); settings.vk_inlet_settings.ti = 0.0f; }
	if(settings.vk_inlet_settings.ti > 1.0f && settings.vk_inlet_settings.ti <= 100.0f) { println("| WARNING: vk_inlet_ti > 1 detected. Interpret as percent and divide by 100.  |"); settings.vk_inlet_settings.ti *= 0.01f; }
	if(settings.vk_inlet_settings.sigma_si < 0.0f) { println("| WARNING: vk_inlet_sigma is negative. It is clamped to 0.                    |"); settings.vk_inlet_settings.sigma_si = 0.0f; }
	if(settings.vk_inlet_settings.L_si < 0.0f) { println("| WARNING: vk_inlet_l is negative. It is clamped to 0.                        |"); settings.vk_inlet_settings.L_si = 0.0f; }
	if(settings.vk_inlet_settings.nmodes <= 0) { settings.vk_inlet_settings.nmodes = k_vk_nmodes_default; }
	if(settings.vk_inlet_settings.nmodes > k_vk_nmodes_max) { settings.vk_inlet_settings.nmodes = k_vk_nmodes_max; }
	if(settings.vk_inlet_settings.update_stride <= 0) { settings.vk_inlet_settings.update_stride = 1; }
	auto sanitize_aniso = [](float& v) { if(!std::isfinite(v) || v < 0.0f) v = 1.0f; };
	sanitize_aniso(settings.vk_inlet_settings.anisotropy_scale.x);
	sanitize_aniso(settings.vk_inlet_settings.anisotropy_scale.y);
	sanitize_aniso(settings.vk_inlet_settings.anisotropy_scale.z);
	if(settings.vk_inlet_settings.enable && !(settings.vk_inlet_settings.L_si > 0.0f)) settings.vk_inlet_settings.enable = false;
	if(settings.vk_inlet_settings.enable && !(settings.vk_inlet_settings.ti > 0.0f || settings.vk_inlet_settings.sigma_si > 0.0f)) settings.vk_inlet_settings.enable = false;

	apply_lattice_selection(settings);

	auto is_nonempty = [&](const std::string& s) { return !trim_local(s).empty(); };
	settings.parent = std::filesystem::path(settings.conf_used_path).parent_path().string();
	bool applied = false;
	if(is_nonempty(mesh_control_val) && mesh_control_val == "gpu_memory") {
		if(is_nonempty(gpu_memory_val)) {
			const uint mm = static_cast<uint>(atoi(trim_local(gpu_memory_val).c_str()));
			if(mm > 0u) {
				settings.preloaded_geometry_path = select_culbm_geometry_candidate(
					std::filesystem::path(settings.parent), settings.caseName, settings.profile_generation);
				if(settings.preloaded_geometry_path.empty()) {
					abort_case("| ERROR: gpu_memory fitting requires the STL geometry to exist.               |");
				}
				settings.preloaded_geometry_mesh.reset(read_stl(settings.preloaded_geometry_path.string()));
				if(!settings.preloaded_geometry_mesh) {
					abort_case("| ERROR: gpu_memory fitting could not read the selected STL geometry.          |");
				}
				const std::uint64_t fit_vox_mb = luw::voxelization_transient_vram_mb_per_device(
					settings.preloaded_geometry_mesh->triangle_number);
				settings.memory = mm;
				settings.cell_m = fit_cell_size_to_gpu_memory_request(
					settings, settings.memory, settings.cuda_vertical_nesting_agl_si,
					&settings.particle_advection_settings, fit_vox_mb);
				settings.gpu_memory_mesh_control_requested = true;
				applied = true;
			}
		}
	} else if(is_nonempty(mesh_control_val) && mesh_control_val == "cell_size") {
		if(is_nonempty(cell_size_val)) {
			const float cs = static_cast<float>(atof(trim_local(cell_size_val).c_str()));
			if(cs > 0.0f && std::isfinite(cs)) { settings.cell_m = cs; applied = true; }
		}
	}
	if(!applied) settings.cell_m = 20.0f;

	if(!settings.temperature_lattice_applied) apply_lattice_selection(settings);
}

} // namespace

void read_case_settings_from_path(const std::string& deck_path, CaseSettings& settings) {
	read_case_settings_impl(deck_path, settings);
}

void read_case_settings(CaseSettings& settings) {
	std::string luw_path_input;
	const std::vector<std::string>& args = luw::app::case_arguments();
	if(!args.empty()) {
		luw_path_input = trim_copy(args[0]);
		if(args.size() > 1u) {
			println("| WARNING: extra CLI args ignored (device ID args are no longer supported).    |");
		}
	}
	if(luw_path_input.empty()) {
		println("| Please input configure file path (*.luw, *.luwdg, *.luwpf):                  |");
		luw_path_input = trim_copy(read_line_console());
	}
	read_case_settings_impl(luw_path_input, settings);
}

void finish_profile_settings(CaseSettings& deck) {
	if(deck.profile_generation && !deck.datetime_from_config) {
		println("| Profile mode    | datetime not set in *.luwpf, use fallback " + deck.datetime + " |");
	}
	if(deck.profile_generation && deck.enable_coriolis && !(deck.has_cut_lon_manual && deck.has_cut_lat_manual)) {
		println("| WARNING: coriolis_term=true but cut_lon_manual/cut_lat_manual is missing in *.luwpf. |");
		println("| WARNING: Coriolis is auto-disabled for Profile mode.                         |");
		deck.enable_coriolis = false;
	}
}

void confirm_validation(const CaseSettings& deck) {
	if(deck.dataset_generation || deck.profile_generation) return;
	const std::string v_check = to_lower_ascii(deck.validation_status);
	if(v_check == "pass" || v_check == "true" || v_check == "1") return;
	if(ConfigDump::enabled() || luw::app::parse_only_mode()) {
		println("| Validation      | '" + deck.validation_status + "' (non-interactive parse/dump mode) |");
		return;
	}
	println("|-----------------------------------------------------------------------------|");
	println("| WARNING: Validation status is '" + deck.validation_status + "'. Pre-processing may be incomplete or invalid. |");
	println("| Do you wish to continue with the simulation? (Press ENTER or type 'y'/'yes'):  |");
	std::string user_choice = to_lower_ascii(trim_copy(read_line_console()));
	if(!user_choice.empty() && user_choice != "y" && user_choice != "yes") {
		println("| Aborting simulation at user's request.                                      |");
		println("|-----------------------------------------------------------------------------|");
		abort_case("", 0);
	}
	println("| User confirmed to proceed despite validation warning.                       |");
}

} // namespace luw::cases
