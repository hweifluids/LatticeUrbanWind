#include "boundaries.hpp"
#include "../lbm.hpp"

namespace luw::bc {

void initialize_uniform_velocity(LBM& solver, const float3& u) {
	const ulong Ntot = solver.get_N();
	for (ulong n = 0ull; n < Ntot; ++n) {
		solver.u.x[n] = u.x;
		solver.u.y[n] = u.y;
		solver.u.z[n] = u.z;
	}
}

void apply_velocity_boundaries(LBM& solver, const float3& u, const std::string& downstream_bc_runtime,
                               const bool downstream_open_face) {
	const uint Nx = solver.get_Nx(), Ny = solver.get_Ny(), Nz = solver.get_Nz();
	const bool has_ground = (Nz > 1u);
	const ulong Ntot = solver.get_N();
	for (ulong n = 0ull; n < Ntot; ++n) {
		uint x, y, z;
		solver.coordinates(n, x, y, z);
		if (has_ground && z == 0u) {
			solver.flags[n] = TYPE_S;
			continue;
		}
		const bool is_boundary =
			(x == 0u || x == Nx - 1u || y == 0u || y == Ny - 1u || (has_ground && z == Nz - 1u));
		if (is_boundary) {
			solver.flags[n] = TYPE_E;
			if (downstream_open_face && is_downstream_boundary_cell(x, y, z, Nx, Ny, Nz, downstream_bc_runtime)) {
				continue;
			}
			solver.u.x[n] = u.x;
			solver.u.y[n] = u.y;
			solver.u.z[n] = u.z;
		}
	}
}

} // namespace luw::bc
