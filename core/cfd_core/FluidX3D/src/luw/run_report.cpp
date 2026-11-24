#include "run_report.hpp"

#include "nested_runtime.hpp"
#include "../lbm.hpp"

#include <algorithm>
#include <cmath>

namespace luw::app {

namespace {

std::string rule() {
	return "|" + string((size_t)CONSOLE_WIDTH - 2u, '-') + "|";
}

void section(const string& title) {
	println(rule());
	println("|" + alignc((uint)CONSOLE_WIDTH - 2u, title) + "|");
	println(rule());
}

void row(const string& key, const string& value) {
	println("| " + key + " | " + value + " |");
}

string join(const std::vector<string>& items, const string& separator) {
	string text;
	for (const string& item : items) text += (text.empty() ? "" : separator) + item;
	return text;
}

string triple(const float a, const float b, const float c) {
	return to_string(a, 8u) + ", " + to_string(b, 8u) + ", " + to_string(c, 8u);
}

const char* storage_name(const DDF_Storage storage) {
	switch (storage) {
	case DDF_Storage::FP16S: return "FP16S";
	case DDF_Storage::FP32: return "FP32";
	default: return "FP16C";
	}
}

const char* collision_name() {
#if defined(TRT)
	return "TRT";
#else
	return "SRT";
#endif
}

string thermal_outlet_name(const int face) {
	switch ((Temperature_Outlet_Face)face) {
	case Temperature_Outlet_Face::West: return "west (-x), zero-gradient";
	case Temperature_Outlet_Face::East: return "east (+x), zero-gradient";
	case Temperature_Outlet_Face::South: return "south (-y), zero-gradient";
	case Temperature_Outlet_Face::North: return "north (+y), zero-gradient";
	default: return "off";
	}
}

string gpu_list(const LBM& solver) {
	std::vector<string> names;
	for (uint d = 0u; d < solver.get_D(); ++d) {
		names.push_back(solver.lbm_domain[d]->get_device().info.name);
	}
	if (names.empty()) return "none";
	const bool same = std::all_of(names.begin(), names.end(), [&](const string& n) { return n == names.front(); });
	return same ? to_string((uint)names.size()) + " x " + names.front() : join(names, ", ");
}

string device_memory(const LBM& solver, const luw::FeatureSet& f) {
	std::vector<std::uint64_t> booked;
	for (uint d = 0u; d < solver.get_D(); ++d) {
		booked.push_back((std::uint64_t)solver.lbm_domain[d]->get_device().info.memory_used);
	}
	const bool same = !booked.empty() && std::all_of(booked.begin(), booked.end(), [&](const std::uint64_t b) { return b == booked.front(); });
	string text;
	if (same) {
		text = to_string((ulong)booked.front()) + " MiB booked per OpenCL device";
	} else {
		std::vector<string> each;
		for (const std::uint64_t b : booked) each.push_back(to_string((ulong)b));
		text = join(each, " / ") + " MiB booked per OpenCL device";
	}
	const std::uint64_t largest_bytes =
		(std::uint64_t)solver.lbm_domain[0]->get_N() * (std::uint64_t)(f.velocity_set * f.ddf_bytes);
	return text + ", largest buffer " + to_string((ulong)((largest_bytes + 1048575ull) / 1048576ull)) + " MiB";
}

string feature_list(const LBM& solver) {
	const luw::FeatureSet& f = solver.features();
	std::vector<string> on;
	if (f.temperature_enabled) {
		on.push_back("D3Q" + to_string(f.temperature_set) + " temperature");
		if (solver.get_gx() != 0.0f || solver.get_gy() != 0.0f || solver.get_gz() != 0.0f) {
			on.push_back("buoyancy");
		}
	}
	if (solver.get_omega_x() != 0.0f || solver.get_omega_y() != 0.0f || solver.get_omega_z() != 0.0f) {
		on.push_back("Coriolis");
	}
	if (solver.get_fx() != 0.0f || solver.get_fy() != 0.0f || solver.get_fz() != 0.0f) {
		on.push_back("volume force");
	}
	if (f.subgrid.enabled) {
		on.push_back("Smagorinsky SGS (Cs " + to_string(f.subgrid.smagorinsky_constant, 4u) + ")");
	}
	if (f.wall_model.enabled) {
		on.push_back(f.wall_model.ground_only ? "wall model (voxel walls)" : "wall model");
	}
	if (f.surface_ibm.enabled) on.push_back("SurfaceIBM");
	if (solver.statistics_active()) on.push_back("device statistics");
	if (solver.probes_active()) on.push_back("velocity probes");
	return on.empty() ? string("none") : join(on, ", ");
}

} // namespace

void print_run_report(const LBM& solver, const std::uint64_t last_step) {
	const luw::FeatureSet& f = solver.features();
	const luw::CellCost cost = luw::cell_cost(f);
	const ulong cells = solver.get_N();
	const auto box = [](const uint a, const uint b, const uint c) {
		return to_string(a) + " x " + to_string(b) + " x " + to_string(c);
	};

	section("RUN REPORT");
	row("Lattice", box(solver.get_Nx(), solver.get_Ny(), solver.get_Nz()) + " = " + to_string(cells) + " cells");
	row("Subdomains", box(solver.get_Dx(), solver.get_Dy(), solver.get_Dz()) + " = " + to_string(solver.get_D()) + ", " +
		box(solver.get_Nx() / solver.get_Dx(), solver.get_Ny() / solver.get_Dy(), solver.get_Nz() / solver.get_Dz()) + " cells each");
	row("OpenCL devices", gpu_list(solver));
	row("Momentum", "D3Q" + to_string(f.velocity_set) + " " + collision_name() + ", DDFs stored as " + storage_name(f.storage) +
		" (" + to_string(f.ddf_bytes) + " B), FP32 arithmetic");
	row("Device memory", device_memory(solver, f));
	row("Host memory", to_string(cells * (ulong)cost.host / 1048576ull) + " MiB (" + to_string(cost.host) + " B/cell)");
	row("Cell traffic", to_string(cost.bandwidth) + " B per cell and step (basis of GB/s)");
	row("Features", feature_list(solver));
	row("Steps", last_step == open_ended ? string("open-ended") : to_string((ulong)last_step));

	const float nu = solver.get_nu();
	const float tau = solver.get_tau();
	row("Viscosity", "nu = " + to_string(nu, 8u) + ", tau = " + to_string(tau, 8u));
#ifdef TRT
	const TRT_Relaxation_Diagnostic trt = get_trt_relaxation_diagnostic(tau);
	row("TRT", "Lambda = " + to_string(trt.magic_parameter, 8u) + " (3/16), tau +/- = " + to_string(trt.plus.tau, 8u) +
		" / " + to_string(trt.minus.tau, 8u));
	row("TRT omega", "+/- = " + to_string(trt.plus.omega, 8u) + " / " + to_string(trt.minus.omega, 8u) +
		", abs(1-omega) +/- = " + to_string(trt.plus.eigenvalue_magnitude, 8u) + " / " + to_string(trt.minus.eigenvalue_magnitude, 8u));
#endif
	const double diagonal = std::sqrt((double)solver.get_Nx() * solver.get_Nx() +
		(double)solver.get_Ny() * solver.get_Ny() +
		(double)solver.get_Nz() * solver.get_Nz());
	const float reynolds = (float)(0.57735027 * diagonal / (double)nu);
	row("Reynolds bound", "Re < " + (reynolds >= 100.0f ? to_string(to_uint(reynolds)) : to_string(reynolds, 6u)));
	row("Coriolis omega", triple(solver.get_omega_x(), solver.get_omega_y(), solver.get_omega_z()));
	if (f.temperature_enabled) {
		const float thermal_tau = 0.5f + solver.get_alpha() / f.temperature_cs2;
		const Relaxation_Branch_Diagnostic thermal = get_relaxation_branch_diagnostic(thermal_tau);
		row("Thermal", "D3Q" + to_string(f.temperature_set) + ", alpha = " + to_string(solver.get_alpha(), 8u) +
			", beta = " + to_string(solver.get_beta(), 8u));
		row("Thermal relax.", "tau = " + to_string(thermal_tau, 8u) + ", omega = " + to_string(thermal.omega, 8u) +
			", abs(1-omega) = " + to_string(thermal.eigenvalue_magnitude, 8u));
		row("Buoyancy g", triple(solver.get_gx(), solver.get_gy(), solver.get_gz()));
		row("Thermal outlet", thermal_outlet_name(solver.get_temperature_outlet_face()));
		const string threshold = to_string(collision_eigenvalue_warning_threshold, 2u);
		if (thermal.near_marginal) {
			print_warning("The temperature collision damps less than 2% per step (abs(1-omega_T) = " +
				to_string(thermal.eigenvalue_magnitude, 8u) + " > " + threshold + "). Stability depends on the case, "
				"including the cell Peclet number and the boundaries; tau_T is kept.");
		}
	}
#ifdef TRT
	const string threshold = to_string(collision_eigenvalue_warning_threshold, 2u);
	if (trt.plus.near_marginal || trt.minus.near_marginal) {
		print_warning("A TRT collision branch damps less than 2% per step (abs(1-omega) +/- = " +
			to_string(trt.plus.eigenvalue_magnitude, 8u) + " / " + to_string(trt.minus.eigenvalue_magnitude, 8u) +
			", threshold " + threshold + "). Stability depends on the case; Lambda and the relaxation times are kept.");
	}
#endif
}

Workload workload_of(const LBM& solver) {
	Workload work;
	work.cell_updates = solver.get_N();
	work.bytes = work.cell_updates * (std::uint64_t)luw::cell_cost(solver.features()).bandwidth;
	work.levels = 1u;
	return work;
}

void run_steps(LBM& solver, const std::uint64_t steps, const std::uint64_t total_steps,
               const bool synchronize_after) {
	RunProgress& progress = run_progress();
	const ulong t = solver.get_t();
	const ulong first = total_steps != open_ended ? 0ull : t;
	const ulong last = total_steps != open_ended ? total_steps : steps == open_ended ? open_ended : t + steps;
	if (!solver.initialized()) {
		solver.initialize();
		print_run_report(solver, last);
		progress.begin(&solver, workload_of(solver), t, first, last);
	} else if (!progress.retarget(&solver, first, last)) {
		progress.begin(&solver, workload_of(solver), t, first, last);
	}
	for (ulong done = 0ull; done != steps; ++done) {
		solver.step();
	}
	if (synchronize_after && steps > 0ull) {
		solver.synchronize();
	}
	progress.advance(solver.get_t());
	if (total_steps != open_ended && steps > 0ull && solver.get_t() >= total_steps) {
		if (!synchronize_after) solver.synchronize();
		progress.end(&solver);
	}
}

Workload workload_of(const std::vector<luw::NestedLbmLevel>& levels) {
	Workload work;
	std::uint64_t substeps = 1u;
	for (const luw::NestedLbmLevel& level : levels) {
		substeps *= std::max<std::uint64_t>(level.refinement_to_parent, 1u);
		const Workload one = workload_of(*level.solver);
		work.cell_updates += one.cell_updates * substeps;
		work.bytes += one.bytes * substeps;
	}
	work.levels = (unsigned)std::max<size_t>(levels.size(), 1u);
	return work;
}

void begin_nested_progress(const void* owner, const std::vector<luw::NestedLbmLevel>& levels,
                           const std::uint64_t step, const std::uint64_t last_step) {
	const Workload work = workload_of(levels);
	std::vector<string> terms;
	std::uint64_t substeps = 1u;
	for (const luw::NestedLbmLevel& level : levels) {
		substeps *= std::max<std::uint64_t>(level.refinement_to_parent, 1u);
		terms.push_back(to_string((ulong)level.solver->get_N()) + " x " + to_string((ulong)substeps));
	}
	row("Progress basis", "coarse steps; " + join(terms, " + ") + " = " + to_string((ulong)work.cell_updates) +
		" cell updates per coarse step");
	run_progress().begin(owner, work, step, 0u, last_step);
}

} // namespace luw::app
