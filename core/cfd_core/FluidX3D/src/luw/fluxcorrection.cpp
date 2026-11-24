#include "fluxcorrection.hpp"
#include "console_log.hpp"
#include "report.hpp"

#include <cmath>
#include <vector>

namespace luw::bc {

enum class FaceKind { ZTop, XMin, XMax, YMin, YMax, None };

static inline FaceKind pick_face(uint x, uint y, uint z, uint Nx, uint Ny, uint Nz) {
	if (z == Nz - 1u) return FaceKind::ZTop;
	if (x == 0u)      return FaceKind::XMin;
	if (x == Nx - 1u) return FaceKind::XMax;
	if (y == 0u)      return FaceKind::YMin;
	if (y == Ny - 1u) return FaceKind::YMax;
	return FaceKind::None;
}

struct BoundaryCell {
	unsigned long long n = 0ull;
	FaceKind face = FaceKind::None;
};

static inline uint detect_flux_threads() {
	const unsigned hw = std::thread::hardware_concurrency();
	return (hw == 0u) ? 1u : static_cast<uint>(hw);
}

void apply_flux_correction(LBM& solver,
                           const std::string& downstream_bc,
                           const std::function<float3(const float3&)>& inlet_eval,
                           const bool show_report,
                           double* avg_delta_mps,
                           double* net_before,
                           double* net_after) {
	const uint Nx = solver.get_Nx(), Ny = solver.get_Ny(), Nz = solver.get_Nz();
	const unsigned long long Ntot = solver.get_N();

	auto is_downstream = [&](uint x, uint y, uint z) -> bool {
		(void)z;
		if (downstream_bc == "+y") return y == Ny - 1u;
		if (downstream_bc == "-y") return y == 0u;
		if (downstream_bc == "+x") return x == Nx - 1u;
		if (downstream_bc == "-x") return x == 0u;
		return false;
	};

	const bool fill_downstream = static_cast<bool>(inlet_eval);
	const uint threads = (Ntot < 4096ull) ? 1u : detect_flux_threads();

	std::vector<std::vector<BoundaryCell>> boundary_per_thread(threads);
	for (uint t = 0u; t < threads; ++t) boundary_per_thread[t].reserve(1024u);

	parallel_for((ulong)Ntot, threads, [&](ulong n, uint t) {
		uint x, y, z;
		solver.coordinates(n, x, y, z);
		if (z == 0u) return;

		const FaceKind fk = pick_face(x, y, z, Nx, Ny, Nz);
		if (fk == FaceKind::None) return;

		const uchar flagsn = solver.flags[n];
		if ((flagsn & TYPE_S) != 0u) return;
		solver.flags[n] = (uchar)(flagsn | TYPE_E);
		boundary_per_thread[t].push_back(BoundaryCell{ (unsigned long long)n, fk });

		if (fill_downstream && is_downstream(x, y, z)) {
			const float3 pos = solver.position(x, y, z);
			const float3 u = inlet_eval(pos);
			solver.u.x[n] = u.x; solver.u.y[n] = u.y; solver.u.z[n] = u.z;
		}
	});

	size_t boundary_count = 0u;
	for (uint t = 0u; t < threads; ++t) boundary_count += boundary_per_thread[t].size();
	std::vector<BoundaryCell> boundary_cells;
	boundary_cells.reserve(boundary_count);
	for (uint t = 0u; t < threads; ++t) {
		boundary_cells.insert(boundary_cells.end(), boundary_per_thread[t].begin(), boundary_per_thread[t].end());
	}

	double S_in = 0.0, S_out = 0.0, net = 0.0;
	double netZTop = 0.0, netXMin = 0.0, netXMax = 0.0, netYMin = 0.0, netYMax = 0.0;
	unsigned long long B = 0ull;

	for (const BoundaryCell& bc : boundary_cells) {
		const ulong n = (ulong)bc.n;
		++B;
		float vn = 0.0f;
		switch (bc.face) {
		case FaceKind::ZTop: vn =  solver.u.z[n]; break;
		case FaceKind::XMin: vn = -solver.u.x[n]; break;
		case FaceKind::XMax: vn =  solver.u.x[n]; break;
		case FaceKind::YMin: vn = -solver.u.y[n]; break;
		case FaceKind::YMax: vn =  solver.u.y[n]; break;
		default: break;
		}
		net += static_cast<double>(vn);
		switch (bc.face) {
		case FaceKind::ZTop: netZTop += static_cast<double>(vn); break;
		case FaceKind::XMin: netXMin += static_cast<double>(vn); break;
		case FaceKind::XMax: netXMax += static_cast<double>(vn); break;
		case FaceKind::YMin: netYMin += static_cast<double>(vn); break;
		case FaceKind::YMax: netYMax += static_cast<double>(vn); break;
		default: break;
		}
		if (vn < 0.0f) S_in += static_cast<double>(-vn);
		else           S_out += static_cast<double>(vn);
	}

	if (net_before) *net_before = net;
	const unsigned long long B_used = B;
	const double delta = (B_used > 0ull) ? (-net / static_cast<double>(B_used)) : 0.0;

	double sum_delta_abs = 0.0;
	unsigned long long M = 0ull;
	double sumZTop = 0.0, sumXMin = 0.0, sumXMax = 0.0, sumYMin = 0.0, sumYMax = 0.0;
	unsigned long long cntZTop = 0ull, cntXMin = 0ull, cntXMax = 0ull, cntYMin = 0ull, cntYMax = 0ull;

	for (const BoundaryCell& bc : boundary_cells) {
		const ulong n = (ulong)bc.n;
		const float ox = solver.u.x[n], oy = solver.u.y[n], oz = solver.u.z[n];
		float* comp = nullptr;
		float sgn = 1.0f;
		switch (bc.face) {
		case FaceKind::ZTop: comp = &solver.u.z[n]; sgn = +1.0f; break;
		case FaceKind::XMin: comp = &solver.u.x[n]; sgn = -1.0f; break;
		case FaceKind::XMax: comp = &solver.u.x[n]; sgn = +1.0f; break;
		case FaceKind::YMin: comp = &solver.u.y[n]; sgn = -1.0f; break;
		case FaceKind::YMax: comp = &solver.u.y[n]; sgn = +1.0f; break;
		default: break;
		}
		if (!comp) continue;
		*comp += sgn * static_cast<float>(delta);
		const float dx = solver.u.x[n] - ox, dy = solver.u.y[n] - oy, dz = solver.u.z[n] - oz;
		const double dmag = std::sqrt((double)dx * dx + (double)dy * dy + (double)dz * dz);
		sum_delta_abs += dmag;
		switch (bc.face) {
		case FaceKind::ZTop: sumZTop += dmag; ++cntZTop; break;
		case FaceKind::XMin: sumXMin += dmag; ++cntXMin; break;
		case FaceKind::XMax: sumXMax += dmag; ++cntXMax; break;
		case FaceKind::YMin: sumYMin += dmag; ++cntYMin; break;
		case FaceKind::YMax: sumYMax += dmag; ++cntYMax; break;
		default: break;
		}
		++M;
	}

	double net_after_val = 0.0;
	for (const BoundaryCell& bc : boundary_cells) {
		const ulong n = (ulong)bc.n;
		float vn = 0.0f;
		switch (bc.face) {
		case FaceKind::ZTop: vn =  solver.u.z[n]; break;
		case FaceKind::XMin: vn = -solver.u.x[n]; break;
		case FaceKind::XMax: vn =  solver.u.x[n]; break;
		case FaceKind::YMin: vn = -solver.u.y[n]; break;
		case FaceKind::YMax: vn =  solver.u.y[n]; break;
		default: break;
		}
		net_after_val += static_cast<double>(vn);
	}

	if (avg_delta_mps) *avg_delta_mps = (M > 0ull) ? (sum_delta_abs / double(M)) : 0.0;
	if (net_after) *net_after = net_after_val;

	if (show_report) {
		const double avgZTop = cntZTop ? (sumZTop / double(cntZTop)) : 0.0;
		const double avgXMin = cntXMin ? (sumXMin / double(cntXMin)) : 0.0;
		const double avgXMax = cntXMax ? (sumXMax / double(cntXMax)) : 0.0;
		const double avgYMin = cntYMin ? (sumYMin / double(cntYMin)) : 0.0;
		const double avgYMax = cntYMax ? (sumYMax / double(cntYMax)) : 0.0;
		println("| Flux correction | S_in=" + to_string(S_in, 3u) + ", S_out=" + to_string(S_out, 3u) + ", net_before=" + to_string(net, 3u) + " |");
		println("| Flux correction | net by face: Xn=" + to_string(netXMin, 3u) + ", Xp=" + to_string(netXMax, 3u) +
		        ", Yn=" + to_string(netYMin, 3u) + ", Yp=" + to_string(netYMax, 3u) + ", Zp(w)=" + to_string(netZTop, 3u) + " |");
		println("| Flux correction | avg_dU=" + to_string(delta, 3u) + " m/s, corrected=" + to_string((ulong)B_used) + ", net_after=" + to_string(net_after_val, 3u) + " |");
		println("| Flux correction | per-face dU: Xn=" + to_string(avgXMin, 3u) + ", Xp=" + to_string(avgXMax, 3u) +
		        ", Yn=" + to_string(avgYMin, 3u) + ", Yp=" + to_string(avgYMax, 3u) + ", Zp=" + to_string(avgZTop, 3u) + " m/s |");
	}
}

void run_case_flux_correction(LBM& solver, const bool enabled, const std::string& downstream_bc,
                              const std::function<float3(const float3&)>& eval,
                              const std::function<void()>& after) {
	if (!enabled) {
		cases::print_kv_row("Flux correction", "skipped. Set flux_correction=true to enable");
		return;
	}
	cases::print_kv_row("Flux correction", "starting. Time: [" + run::now_str() + "]");
	cases::emit_progress_stage("flux_correction", "Flux correction", "Balancing boundary mass flux", 0ll, 1ll, true);
	double avg_du = 0.0, net_b = 0.0, net_a = 0.0;
	apply_flux_correction(solver, downstream_bc, eval, true, &avg_du, &net_b, &net_a);
	cases::emit_progress_stage("flux_correction", "Flux correction",
	                           "avg dU = " + to_string(avg_du, 3u) + " m/s, net after = " + to_string(net_a, 3u),
	                           1ll, 1ll, false);
	if (after) after();
}

} // namespace luw::bc
