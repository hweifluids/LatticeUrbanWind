#include "nested_runtime.hpp"
#include "nested_interface.hpp"
#include "status_line.hpp"
#include "../lbm.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <utility>

namespace luw {
namespace {

void nested_require(const bool condition, const std::string& message) {
	if (!condition) abort_case("Nested OpenCL runtime: " + message);
}

std::uint64_t plane_size(const std::uint32_t nx, const std::uint32_t ny) {
	return static_cast<std::uint64_t>(nx) * static_cast<std::uint64_t>(ny);
}

std::uint64_t plane_index(const std::uint32_t x, const std::uint32_t y, const std::uint32_t nx) {
	return static_cast<std::uint64_t>(x) + static_cast<std::uint64_t>(y) * static_cast<std::uint64_t>(nx);
}

bool is_solid(const unsigned char flag) {
	return (flag & TYPE_S) == TYPE_S;
}

struct OwnedFaceDomain {
	LBM_Domain* domain = nullptr;
	std::uint32_t domain_x = 0u;
	std::uint32_t domain_y = 0u;
	std::uint32_t x0 = 0u;
	std::uint32_t y0 = 0u;
	std::uint32_t nx = 0u;
	std::uint32_t ny = 0u;
	std::uint32_t local_z = 0u;
	std::uint32_t hx = 0u;
	std::uint32_t hy = 0u;
};

std::uint32_t face_z(const NestedLbmLevel& level, const NestedPlaneSide side, const NestedPlaneLocation location) {
	nested_require(level.solver != nullptr, "nested level has no LBM instance");
	const LBM& solver = *level.solver;
	const std::uint32_t nz = solver.get_Nz();
	if (location == NestedPlaneLocation::Boundary) {
		const std::uint32_t z = side == NestedPlaneSide::Bottom ? level.lower_ghost_z : level.upper_ghost_z;
		nested_require(z < nz, "interface ghost row is outside allocated LBM rows");
		return z;
	}
	nested_require(level.physical_first_z < level.physical_end_z && level.physical_end_z <= nz,
	               "physical z range is invalid for allocated LBM rows");
	return side == NestedPlaneSide::Bottom ? level.physical_first_z : level.physical_end_z - 1u;
}

std::vector<OwnedFaceDomain> owned_face_domains(LBM& solver, const std::uint32_t z_global) {
	const std::uint32_t dx_count = solver.get_Dx();
	const std::uint32_t dy_count = solver.get_Dy();
	const std::uint32_t dz_count = solver.get_Dz();
	nested_require(dx_count > 0u && dy_count > 0u && dz_count > 0u, "invalid Cartesian decomposition");
	nested_require(solver.get_Nx() % dx_count == 0u && solver.get_Ny() % dy_count == 0u && solver.get_Nz() % dz_count == 0u,
	               "nested faces require divisible LBM domains");
	const std::uint32_t nx_inner = solver.get_Nx() / dx_count;
	const std::uint32_t ny_inner = solver.get_Ny() / dy_count;
	const std::uint32_t nz_inner = solver.get_Nz() / dz_count;
	std::vector<OwnedFaceDomain> result;
	for (std::uint32_t d = 0u; d < solver.get_D(); ++d) {
		const std::uint32_t dom_x = (d % (dx_count * dy_count)) % dx_count;
		const std::uint32_t dom_y = (d % (dx_count * dy_count)) / dx_count;
		const std::uint32_t dom_z = d / (dx_count * dy_count);
		const std::uint32_t z0 = dom_z * nz_inner;
		if (z_global < z0 || z_global >= z0 + nz_inner) continue;
		OwnedFaceDomain face;
		face.domain = solver.lbm_domain[d];
		face.domain_x = dom_x;
		face.domain_y = dom_y;
		face.x0 = dom_x * nx_inner;
		face.y0 = dom_y * ny_inner;
		face.nx = nx_inner;
		face.ny = ny_inner;
		face.hx = dx_count > 1u ? 1u : 0u;
		face.hy = dy_count > 1u ? 1u : 0u;
		const std::uint32_t hz = dz_count > 1u ? 1u : 0u;
		face.local_z = (z_global - z0) + hz;
		result.push_back(face);
	}
	return result;
}

void enqueue_read_plane_slice(LBM_Domain& domain, const std::uint32_t local_z) {
	const ulong plane_cells = (ulong)domain.get_Nx() * (ulong)domain.get_Ny();
	const ulong base = (ulong)local_z * plane_cells;
	const ulong total_N = domain.get_N();
	domain.rho.enqueue_read_from_device(base, plane_cells);
	domain.u.enqueue_read_from_device(base, plane_cells);
	domain.u.enqueue_read_from_device(total_N + base, plane_cells);
	domain.u.enqueue_read_from_device(2ull * total_N + base, plane_cells);
	if (domain.has_temperature()) domain.T.enqueue_read_from_device(base, plane_cells);
	domain.flags.enqueue_read_from_device(base, plane_cells);
}

void enqueue_write_plane_slice(LBM_Domain& domain, const std::uint32_t local_z,
                               const bool write_macros, const bool write_flags) {
	const ulong plane_cells = (ulong)domain.get_Nx() * (ulong)domain.get_Ny();
	const ulong base = (ulong)local_z * plane_cells;
	const ulong total_N = domain.get_N();
	if (write_macros) {
		domain.rho.enqueue_write_to_device(base, plane_cells);
		domain.u.enqueue_write_to_device(base, plane_cells);
		domain.u.enqueue_write_to_device(total_N + base, plane_cells);
		domain.u.enqueue_write_to_device(2ull * total_N + base, plane_cells);
		if (domain.has_temperature()) domain.T.enqueue_write_to_device(base, plane_cells);
	}
	if (write_flags) domain.flags.enqueue_write_to_device(base, plane_cells);
}

void copy_face_to_plane(const OwnedFaceDomain& face, NestedMacroPlane& plane) {
	const LBM_Domain& dom = *face.domain;
	const ulong lnx = dom.get_Nx(), lny = dom.get_Ny();
	const bool has_temp = dom.has_temperature();
	for (std::uint32_t y = 0u; y < face.ny; ++y) {
		for (std::uint32_t x = 0u; x < face.nx; ++x) {
			const ulong loc = (ulong)(face.hx + x) + ((ulong)(face.hy + y) + (ulong)face.local_z * lny) * lnx;
			const std::uint64_t g = plane_index(face.x0 + x, face.y0 + y, plane.nx);
			plane.rho[g] = dom.rho[loc];
			plane.ux[g] = dom.u.x[loc];
			plane.uy[g] = dom.u.y[loc];
			plane.uz[g] = dom.u.z[loc];
			plane.temperature[g] = has_temp ? dom.T[loc] : 1.0f;
			plane.flags[g] = dom.flags[loc];
		}
	}
}

void copy_plane_to_face(const NestedMacroPlane& plane, const OwnedFaceDomain& face,
                        const bool write_macros, const bool write_flags) {
	LBM_Domain& dom = *face.domain;
	const ulong lnx = dom.get_Nx(), lny = dom.get_Ny();
	const bool has_temp = dom.has_temperature();
	for (std::uint32_t y = 0u; y < face.ny; ++y) {
		for (std::uint32_t x = 0u; x < face.nx; ++x) {
			const ulong loc = (ulong)(face.hx + x) + ((ulong)(face.hy + y) + (ulong)face.local_z * lny) * lnx;
			const std::uint64_t g = plane_index(face.x0 + x, face.y0 + y, plane.nx);
			if (write_macros) {
				dom.rho[loc] = plane.rho[g];
				dom.u.x[loc] = plane.ux[g];
				dom.u.y[loc] = plane.uy[g];
				dom.u.z[loc] = plane.uz[g];
				if (has_temp) dom.T[loc] = plane.temperature[g];
			}
			if (write_flags) dom.flags[loc] = plane.flags[g];
		}
	}
}

void write_plane_internal(NestedLbmLevel& level, const NestedPlaneSide side, const NestedMacroPlane& plane,
                          const NestedPlaneLocation location, const bool write_macros, const bool write_flags) {
	nested_require(level.solver != nullptr, "nested level has no LBM instance");
	LBM& solver = *level.solver;
	nested_require(plane.valid(), "attempted to write an invalid macro plane");
	nested_require(plane.nx == solver.get_Nx() && plane.ny == solver.get_Ny(), "plane dimensions mismatch");
	const std::vector<OwnedFaceDomain> faces = owned_face_domains(solver, face_z(level, side, location));
	for (const OwnedFaceDomain& f : faces) copy_plane_to_face(plane, f, write_macros, write_flags);
	for (const OwnedFaceDomain& f : faces) enqueue_write_plane_slice(*f.domain, f.local_z, write_macros, write_flags);
	for (const OwnedFaceDomain& f : faces) f.domain->finish_queue();
}

unsigned char with_interface_boundary_type(const unsigned char existing, const bool open, const bool has_temp) {
	const unsigned char bm = static_cast<unsigned char>(TYPE_S | TYPE_E);
	unsigned char result = static_cast<unsigned char>((existing & ~bm) | (open ? TYPE_E : TYPE_S));
	if (has_temp) {
		result = open ? static_cast<unsigned char>(result | TYPE_T) : static_cast<unsigned char>(result & ~TYPE_T);
	}
	return result;
}

NestedInterfacePlane to_interface_plane(const NestedMacroPlane& plane) {
	nested_require(plane.valid(), "cannot convert an invalid macro plane");
	NestedInterfacePlane res;
	res.nx = plane.nx; res.ny = plane.ny;
	const std::size_t n = (std::size_t)plane.size();
	res.macros.resize(n); res.flags.resize(n);
	for (std::size_t i = 0u; i < n; ++i) {
		res.macros[i].rho = plane.rho[i];
		res.macros[i].u = { plane.ux[i], plane.uy[i], plane.uz[i] };
		res.macros[i].temperature = plane.temperature[i];
		res.flags[i] = plane.flags[i];
	}
	return res;
}

NestedMacroPlane from_interface_plane(const NestedInterfacePlane& plane) {
	nested_require(plane.has_storage(), "cannot convert an invalid interface plane");
	NestedMacroPlane res;
	res.nx = plane.nx; res.ny = plane.ny;
	const std::size_t n = plane.cell_count();
	res.rho.resize(n); res.ux.resize(n); res.uy.resize(n); res.uz.resize(n);
	res.temperature.resize(n); res.flags.resize(n);
	for (std::size_t i = 0u; i < n; ++i) {
		res.rho[i] = (float)plane.macros[i].rho;
		res.ux[i] = (float)plane.macros[i].u[0];
		res.uy[i] = (float)plane.macros[i].u[1];
		res.uz[i] = (float)plane.macros[i].u[2];
		res.temperature[i] = (float)plane.macros[i].temperature;
		res.flags[i] = plane.flags[i];
	}
	return res;
}

} // namespace

std::uint64_t NestedMacroPlane::size() const { return plane_size(nx, ny); }

bool NestedMacroPlane::valid() const {
	const std::uint64_t count = size();
	return nx > 0u && ny > 0u && rho.size() == count && ux.size() == count &&
	       uy.size() == count && uz.size() == count && temperature.size() == count &&
	       flags.size() == count && (aperture_mask.empty() || aperture_mask.size() == count);
}

NestedMacroPlane NestedMacroPlaneBridge::read(NestedLbmLevel& level, const NestedPlaneSide side, const NestedPlaneLocation location) {
	nested_require(level.solver != nullptr, "nested level has no LBM instance");
	LBM& solver = *level.solver;
	const std::uint32_t nx = solver.get_Nx(), ny = solver.get_Ny();
	nested_require(nx > 0u && ny > 0u && solver.get_Nz() > 0u, "cannot read plane from empty LBM grid");
#ifndef UPDATE_FIELDS
	solver.refresh_macros();
#endif
	NestedMacroPlane res;
	res.nx = nx; res.ny = ny;
	const std::uint64_t count = res.size();
	res.rho.resize(count); res.ux.resize(count); res.uy.resize(count); res.uz.resize(count);
	res.temperature.resize(count, 1.0f);
	res.flags.assign(count, (unsigned char)0u);
	const std::vector<OwnedFaceDomain> faces = owned_face_domains(solver, face_z(level, side, location));
	for (const OwnedFaceDomain& f : faces) enqueue_read_plane_slice(*f.domain, f.local_z);
	for (const OwnedFaceDomain& f : faces) f.domain->finish_queue();
	for (const OwnedFaceDomain& f : faces) copy_face_to_plane(f, res);
	return res;
}

void NestedMacroPlaneBridge::write(NestedLbmLevel& level, const NestedPlaneSide side, const NestedMacroPlane& plane,
                                   const NestedPlaneWriteOptions options, const NestedPlaneLocation location) {
	write_plane_internal(level, side, plane, location, true, options.write_flags);
}

NestedMacroPlane NestedMacroPlaneBridge::restrict_4_to_1(const NestedMacroPlane& fine) {
	nested_require(fine.valid(), "attempted to restrict invalid fine plane");
	nested_require((fine.nx % 2u) == 0u && (fine.ny % 2u) == 0u, "4:1 restriction requires even fine nx and ny");
	NestedMacroPlane coarse;
	coarse.nx = fine.nx / 2u; coarse.ny = fine.ny / 2u;
	const std::uint64_t count = coarse.size();
	coarse.rho.resize(count); coarse.ux.resize(count); coarse.uy.resize(count); coarse.uz.resize(count);
	coarse.temperature.resize(count); coarse.flags.resize(count); coarse.aperture_mask.resize(count, 0u);
	for (std::uint32_t y = 0u; y < coarse.ny; ++y) {
		for (std::uint32_t x = 0u; x < coarse.nx; ++x) {
			const std::uint32_t fx = 2u * x, fy = 2u * y;
			const std::uint64_t q[4] = {
				plane_index(fx, fy, fine.nx), plane_index(fx + 1u, fy, fine.nx),
				plane_index(fx, fy + 1u, fine.nx), plane_index(fx + 1u, fy + 1u, fine.nx)
			};
			const std::uint64_t p = plane_index(x, y, coarse.nx);
			coarse.rho[p] = 0.25f * (fine.rho[q[0]] + fine.rho[q[1]] + fine.rho[q[2]] + fine.rho[q[3]]);
			coarse.ux[p]  = 0.25f * (fine.ux[q[0]]  + fine.ux[q[1]]  + fine.ux[q[2]]  + fine.ux[q[3]]);
			coarse.uy[p]  = 0.25f * (fine.uy[q[0]]  + fine.uy[q[1]]  + fine.uy[q[2]]  + fine.uy[q[3]]);
			coarse.uz[p]  = 0.25f * (fine.uz[q[0]]  + fine.uz[q[1]]  + fine.uz[q[2]]  + fine.uz[q[3]]);
			coarse.temperature[p] = 0.25f * (fine.temperature[q[0]] + fine.temperature[q[1]] + fine.temperature[q[2]] + fine.temperature[q[3]]);
			std::uint8_t open_mask = 0u;
			for (std::uint32_t c = 0u; c < 4u; ++c) if (!is_solid(fine.flags[q[c]])) open_mask |= (std::uint8_t)(1u << c);
			coarse.aperture_mask[p] = open_mask;
			coarse.flags[p] = open_mask == 0u ? (unsigned char)TYPE_S : (unsigned char)0u;
		}
	}
	return coarse;
}

NestedMacroPlane NestedMacroPlaneBridge::prolong_1_to_4(const NestedMacroPlane& coarse) {
	nested_require(coarse.valid(), "attempted to prolong invalid coarse plane");
	NestedMacroPlane fine;
	fine.nx = coarse.nx * 2u; fine.ny = coarse.ny * 2u;
	const std::uint64_t count = fine.size();
	fine.rho.resize(count); fine.ux.resize(count); fine.uy.resize(count); fine.uz.resize(count);
	fine.temperature.resize(count); fine.flags.resize(count);
	for (std::uint32_t y = 0u; y < coarse.ny; ++y) {
		for (std::uint32_t x = 0u; x < coarse.nx; ++x) {
			const std::uint64_t p = plane_index(x, y, coarse.nx);
			const std::uint8_t mask = coarse.aperture_mask.empty() ? (std::uint8_t)0x0Fu : coarse.aperture_mask[p];
			for (std::uint32_t cy = 0u; cy < 2u; ++cy) {
				for (std::uint32_t cx = 0u; cx < 2u; ++cx) {
					const std::uint32_t ch = cx + 2u * cy;
					const std::uint64_t q = plane_index(2u * x + cx, 2u * y + cy, fine.nx);
					fine.rho[q] = coarse.rho[p]; fine.ux[q] = coarse.ux[p]; fine.uy[q] = coarse.uy[p]; fine.uz[q] = coarse.uz[p];
					fine.temperature[q] = coarse.temperature[p];
					fine.flags[q] = (mask & (1u << ch)) != 0u ? coarse.flags[p] : (unsigned char)TYPE_S;
				}
			}
		}
	}
	return fine;
}

struct NestedDeviceFacePair {
	LBM_Domain* upper_domain = nullptr;
	LBM_Domain* lower_domain = nullptr;
	Memory<uint> status;
	Kernel exchange;
	bool status_dirty = false;
};

struct NestedDeviceFace {
	std::deque<NestedDeviceFacePair> pairs;
	bool first_exchange = true;

	static bool match_pairs(NestedLbmLevel& upper, NestedLbmLevel& lower,
	                        std::vector<OwnedFaceDomain>& upper_donor,
	                        std::vector<OwnedFaceDomain>& upper_ghost,
	                        std::vector<OwnedFaceDomain>& lower_donor,
	                        std::vector<OwnedFaceDomain>& lower_ghost) {
		if (!upper.solver || !lower.solver) return false;
		if (lower.solver->get_Nx() != 2u * upper.solver->get_Nx() ||
		    lower.solver->get_Ny() != 2u * upper.solver->get_Ny()) return false;
		if (upper.solver->has_temperature() != lower.solver->has_temperature()) return false;
		upper_donor = owned_face_domains(*upper.solver, upper.physical_first_z);
		upper_ghost = owned_face_domains(*upper.solver, upper.lower_ghost_z);
		lower_donor = owned_face_domains(*lower.solver, lower.physical_end_z - 1u);
		lower_ghost = owned_face_domains(*lower.solver, lower.upper_ghost_z);
		if (upper_donor.empty() || upper_donor.size() != upper_ghost.size() ||
		    upper_donor.size() != lower_donor.size() || upper_donor.size() != lower_ghost.size()) return false;
		for (std::size_t i = 0u; i < upper_donor.size(); ++i) {
			if (upper_donor[i].domain != upper_ghost[i].domain || lower_donor[i].domain != lower_ghost[i].domain) return false;
			if (upper_donor[i].domain->get_device().get_cl_context()() !=
			    lower_donor[i].domain->get_device().get_cl_context()()) return false;
			if (lower_donor[i].x0 != 2u * upper_donor[i].x0 || lower_donor[i].y0 != 2u * upper_donor[i].y0 ||
			    lower_donor[i].nx != 2u * upper_donor[i].nx || lower_donor[i].ny != 2u * upper_donor[i].ny) return false;
		}
		return true;
	}

	bool matches(const std::vector<OwnedFaceDomain>& ud, const std::vector<OwnedFaceDomain>& ld) const {
		if (pairs.size() != ud.size()) return false;
		for (std::size_t i = 0u; i < pairs.size(); ++i) {
			if (pairs[i].upper_domain != ud[i].domain || pairs[i].lower_domain != ld[i].domain) return false;
		}
		return true;
	}

	NestedDeviceFace(const std::vector<OwnedFaceDomain>& ud, const std::vector<OwnedFaceDomain>& ug,
	                 const std::vector<OwnedFaceDomain>& ld, const std::vector<OwnedFaceDomain>& lg) {
		for (std::size_t i = 0u; i < ud.size(); ++i) {
			NestedDeviceFacePair& pair = pairs.emplace_back();
			pair.upper_domain = ud[i].domain;
			pair.lower_domain = ld[i].domain;
			auto& c = *pair.upper_domain;
			auto& f = *pair.lower_domain;
			Device& dev = c.get_device_mutable();
			pair.status = Memory<uint>(dev, 2ull, 1u, true, true, 0u);
			pair.status.write_to_device();
			const ulong inner_count = (ulong)ud[i].nx * (ulong)ud[i].ny;
			const ulong cp = (ulong)c.get_Nx() * (ulong)c.get_Ny();
			const ulong fp = (ulong)f.get_Nx() * (ulong)f.get_Ny();
			if (c.has_temperature()) {
				pair.exchange = Kernel(dev, inner_count, "luw_nested_face_exchange",
					c.rho, c.u, c.flags, c.T,
					f.rho, f.u, f.flags, f.T, (uint)1u,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), cp,
					ld[i].hx, ld[i].hy, f.get_Nx(), fp,
					c.get_N(), f.get_N(),
					(ulong)ud[i].local_z, (ulong)ug[i].local_z,
					(ulong)ld[i].local_z, (ulong)lg[i].local_z,
					pair.status);
			} else {
				pair.exchange = Kernel(dev, inner_count, "luw_nested_face_exchange",
					c.rho, c.u, c.flags,
					f.rho, f.u, f.flags,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), cp,
					ld[i].hx, ld[i].hy, f.get_Nx(), fp,
					c.get_N(), f.get_N(),
					(ulong)ud[i].local_z, (ulong)ug[i].local_z,
					(ulong)ld[i].local_z, (ulong)lg[i].local_z,
					pair.status);
			}
		}
	}
};

void NestedMacroPlaneBridge::exchange(NestedLbmLevel& upper, NestedLbmLevel& lower, const NestedPlaneWriteOptions options) {
#ifdef UPDATE_FIELDS
	std::vector<OwnedFaceDomain> ud, ug, ld, lg;
	if (NestedDeviceFace::match_pairs(upper, lower, ud, ug, ld, lg)) {
		auto& face = upper.lower_face_cache;
		if (!face || !face->matches(ud, ld)) face = std::make_shared<NestedDeviceFace>(ud, ug, ld, lg);
		for (auto& pair : face->pairs) pair.lower_domain->finish_queue();
		for (auto& pair : face->pairs) {
			if (pair.status_dirty) {
				pair.status[1] = 0u;
				pair.status.enqueue_write_to_device();
				pair.status_dirty = false;
			}
			pair.exchange.enqueue_run();
			pair.status.enqueue_read_from_device();
		}
		bool any_flags_changed = face->first_exchange;
		face->first_exchange = false;
		for (auto& pair : face->pairs) {
			pair.upper_domain->finish_queue();
			nested_require(pair.status[0] == 0u, "non-finite macro or non-positive interface density");
			if (pair.status[1] != 0u) { any_flags_changed = true; pair.status_dirty = true; }
		}
		if (any_flags_changed && (upper.solver->get_D() > 1u || lower.solver->get_D() > 1u)) {
			upper.solver->publish_flags();
			lower.solver->publish_flags();
		}
		return;
	}
#endif
	exchange_host(upper, lower, options);
}

void NestedMacroPlaneBridge::exchange_host(NestedLbmLevel& upper, NestedLbmLevel& lower, const NestedPlaneWriteOptions options) {
	const NestedMacroPlane lower_top = read(lower, NestedPlaneSide::Top, NestedPlaneLocation::AdjacentInterior);
	const NestedMacroPlane upper_bottom = read(upper, NestedPlaneSide::Bottom, NestedPlaneLocation::AdjacentInterior);
	const NestedInterfacePlane lower_native = to_interface_plane(lower_top);
	const NestedInterfacePlane upper_native = to_interface_plane(upper_bottom);
	std::vector<NestedInterfaceAperture> apertures;
	nested_require(nested_build_plane_apertures(upper_native, lower_native, apertures), "interface planes are not 2:1");

	NestedInterfacePlane lower_to_upper = upper_native;
	NestedInterfacePlane upper_to_lower = lower_native;
	const NestedInterfaceMacro solid = nested_canonical_solid_macro(1.0);
	nested_require(nested_restrict_plane_mean4(lower_native, apertures, solid, lower_to_upper).valid, "4:1 macro restriction failed");
	nested_require(nested_prolongate_plane_constant(upper_native, apertures, upper_to_lower).valid, "constant macro prolongation failed");

	NestedMacroPlane upper_boundary = read(upper, NestedPlaneSide::Bottom, NestedPlaneLocation::Boundary);
	NestedMacroPlane lower_boundary = read(lower, NestedPlaneSide::Top, NestedPlaneLocation::Boundary);
	const bool has_temp = upper.solver->has_temperature();
	for (std::uint32_t y = 0u; y < upper_boundary.ny; ++y) {
		for (std::uint32_t x = 0u; x < upper_boundary.nx; ++x) {
			const std::size_t parent = (std::size_t)plane_index(x, y, upper_boundary.nx);
			const NestedInterfaceAperture& ap = apertures[parent];
			upper_boundary.flags[parent] = with_interface_boundary_type(upper_boundary.flags[parent], ap.is_open(), has_temp);
			const std::uint32_t fx = 2u * x, fy = 2u * y;
			for (std::uint32_t cy = 0u; cy < 2u; ++cy) {
				for (std::uint32_t cx = 0u; cx < 2u; ++cx) {
					const std::uint32_t slot = cx + 2u * cy;
					const std::size_t child = (std::size_t)plane_index(fx + cx, fy + cy, lower_boundary.nx);
					lower_boundary.flags[child] = with_interface_boundary_type(lower_boundary.flags[child], ap.slot_is_open(slot), has_temp);
				}
			}
		}
	}
	write_plane_internal(upper, NestedPlaneSide::Bottom, upper_boundary, NestedPlaneLocation::Boundary, false, true);
	write_plane_internal(lower, NestedPlaneSide::Top, lower_boundary, NestedPlaneLocation::Boundary, false, true);

	NestedPlaneWriteOptions macro_options = options;
	macro_options.write_flags = false;
	write(upper, NestedPlaneSide::Bottom, from_interface_plane(lower_to_upper), macro_options);
	write(lower, NestedPlaneSide::Top, from_interface_plane(upper_to_lower), macro_options);
	upper.solver->publish_flags();
	lower.solver->publish_flags();
}

struct NestedVolumetricPair {
	LBM_Domain* upper_domain = nullptr;
	LBM_Domain* lower_domain = nullptr;
	std::uint32_t dom_x = 0u;
	std::uint32_t dom_y = 0u;
	Memory<uint> status;
	Memory<float> stage_mom;
	Memory<uchar> stage_closed;
	Memory<float> stage_temp;
	Memory<float> to_upper, to_lower, from_upper, from_lower;
	Kernel prepare;
	Kernel push_down;
	Kernel stage_s0;
	Kernel pack_stage;
	Kernel unpack_stage;
	Kernel apply_s1;
	uint push_timing_slot = 0u;
	uint stage_timing_slot = 0u;
	uint apply_timing_slot = 0u;
	uint c_nx = 0u;
	uint c_ny = 0u;
	uint border_stride_comp = 0u;
	bool status_dirty = false;
};

struct NestedVolumetricFace {
	std::deque<NestedVolumetricPair> pairs;
	std::uint32_t split_x = 1u;
	std::uint32_t split_y = 1u;
	bool first_prepare = true;

	bool matches(const std::vector<OwnedFaceDomain>& ud, const std::vector<OwnedFaceDomain>& ld) const {
		if (pairs.size() != ud.size()) return false;
		for (std::size_t i = 0u; i < pairs.size(); ++i) {
			if (pairs[i].upper_domain != ud[i].domain || pairs[i].lower_domain != ld[i].domain) return false;
		}
		return true;
	}

	NestedVolumetricFace(const std::vector<OwnedFaceDomain>& ud, const std::vector<OwnedFaceDomain>& ug,
	                     const std::vector<OwnedFaceDomain>& ld, const std::vector<OwnedFaceDomain>& lg,
	                     const std::uint32_t dx_split, const std::uint32_t dy_split)
		: split_x(dx_split), split_y(dy_split) {
		const bool any_xy_split = split_x > 1u || split_y > 1u;
		for (std::size_t i = 0u; i < ud.size(); ++i) {
			NestedVolumetricPair& pair = pairs.emplace_back();
			pair.upper_domain = ud[i].domain;
			pair.lower_domain = ld[i].domain;
			pair.dom_x = ud[i].domain_x;
			pair.dom_y = ud[i].domain_y;
			auto& c = *pair.upper_domain;
			auto& f = *pair.lower_domain;
			Device& dev = c.get_device_mutable();
			const ulong c_inner = (ulong)ud[i].nx * (ulong)ud[i].ny;
			const ulong f_inner = 4ull * c_inner;
			const ulong cp = (ulong)c.get_Nx() * (ulong)c.get_Ny();
			const ulong fp = (ulong)f.get_Nx() * (ulong)f.get_Ny();
			const bool has_temp = c.has_temperature();
			const uint q_mom_face = c.get_features().face_ddfs;
			const uint q_temp_face = has_temp ? c.get_features().temperature_face_ddfs : 0u;

			pair.c_nx = c.get_Nx();
			pair.c_ny = c.get_Ny();
			pair.border_stride_comp = q_mom_face + q_temp_face + 1u;
			pair.status = Memory<uint>(dev, 2ull, 1u, true, true, 0u);
			pair.status.write_to_device();
			pair.stage_mom = Memory<float>(dev, cp, q_mom_face, false, true, 0.0f);
			pair.stage_mom.enqueue_zero_device();
			pair.stage_closed = Memory<uchar>(dev, cp, 1u, false, true, (uchar)0u);
			pair.stage_closed.enqueue_zero_device();
			if (has_temp) {
				pair.stage_temp = Memory<float>(dev, cp, q_temp_face, false, true, 0.0f);
				pair.stage_temp.enqueue_zero_device();
			}
			if (any_xy_split) {
				const ulong max_len = (ulong)std::max(pair.c_nx, pair.c_ny);
				const ulong cap = max_len * (ulong)pair.border_stride_comp;
				pair.to_upper = Memory<float>(dev, cap, 1u, true, true, 0.0f);
				pair.to_lower = Memory<float>(dev, cap, 1u, true, true, 0.0f);
				pair.from_upper = Memory<float>(dev, cap, 1u, true, true, 0.0f);
				pair.from_lower = Memory<float>(dev, cap, 1u, true, true, 0.0f);
				const Memory<float>& temp_ref = has_temp ? pair.stage_temp : pair.stage_mom;
				pair.pack_stage = Kernel(dev, max_len, "luw_nested_vol_pack_stage",
					(uint)0u, pair.c_nx, pair.c_ny, q_mom_face, q_temp_face,
					pair.stage_mom, pair.stage_closed, temp_ref,
					pair.to_upper, pair.to_lower);
				pair.unpack_stage = Kernel(dev, max_len, "luw_nested_vol_unpack_stage",
					(uint)0u, pair.c_nx, pair.c_ny, q_mom_face, q_temp_face,
					pair.stage_mom, pair.stage_closed, temp_ref,
					pair.from_upper, pair.from_lower);
			}

			pair.prepare = Kernel(dev, c_inner, "luw_nested_vol_prepare",
				c.flags, f.flags,
				ud[i].nx, ud[i].ny,
				ud[i].hx, ud[i].hy, c.get_Nx(), cp,
				ld[i].hx, ld[i].hy, f.get_Nx(), fp,
				(ulong)ud[i].local_z, (ulong)ug[i].local_z,
				(ulong)ld[i].local_z, (ulong)lg[i].local_z,
				pair.status);

			if (has_temp) {
				pair.push_down = Kernel(dev, f_inner, "luw_nested_vol_push_down",
					c.get_fi(), c.flags, f.get_fi(), f.flags,
					c.get_gi(), f.get_gi(), (uint)1u,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), c.get_Ny(), c.get_Nz(), c.get_N(),
					ld[i].hx, ld[i].hy, f.get_Nx(), f.get_Ny(), f.get_Nz(), f.get_N(),
					ud[i].local_z, ug[i].local_z, ld[i].local_z, lg[i].local_z);
			} else {
				pair.push_down = Kernel(dev, f_inner, "luw_nested_vol_push_down",
					c.get_fi(), c.flags, f.get_fi(), f.flags,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), c.get_Ny(), c.get_Nz(), c.get_N(),
					ld[i].hx, ld[i].hy, f.get_Nx(), f.get_Ny(), f.get_Nz(), f.get_N(),
					ud[i].local_z, ug[i].local_z, ld[i].local_z, lg[i].local_z);
			}
			pair.push_timing_slot = pair.push_down.get_number_of_parameters();
			pair.push_down.add_parameters((uint)0u, (uint)0u, (uint)0u, pair.status);

			if (has_temp) {
				pair.stage_s0 = Kernel(dev, c_inner, "luw_nested_vol_stage_s0",
					f.get_fi(), f.flags, f.get_gi(), (uint)1u, pair.stage_temp,
					pair.stage_mom, pair.stage_closed,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), c.get_Ny(),
					ld[i].hx, ld[i].hy, f.get_Nx(), f.get_Ny(), f.get_Nz(), f.get_N(),
					ld[i].local_z);
			} else {
				pair.stage_s0 = Kernel(dev, c_inner, "luw_nested_vol_stage_s0",
					f.get_fi(), f.flags,
					pair.stage_mom, pair.stage_closed,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), c.get_Ny(),
					ld[i].hx, ld[i].hy, f.get_Nx(), f.get_Ny(), f.get_Nz(), f.get_N(),
					ld[i].local_z);
			}
			pair.stage_timing_slot = pair.stage_s0.get_number_of_parameters();
			pair.stage_s0.add_parameters((uint)0u, pair.status);

			if (has_temp) {
				pair.apply_s1 = Kernel(dev, c_inner, "luw_nested_vol_apply_s1",
					c.get_fi(), c.flags, f.get_fi(), f.flags,
					c.get_gi(), f.get_gi(), (uint)1u, pair.stage_temp,
					pair.stage_mom, pair.stage_closed,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), c.get_Ny(), c.get_Nz(), c.get_N(),
					ld[i].hx, ld[i].hy, f.get_Nx(), f.get_Ny(), f.get_Nz(), f.get_N(),
					ud[i].local_z, ug[i].local_z, ld[i].local_z);
			} else {
				pair.apply_s1 = Kernel(dev, c_inner, "luw_nested_vol_apply_s1",
					c.get_fi(), c.flags, f.get_fi(), f.flags,
					pair.stage_mom, pair.stage_closed,
					ud[i].nx, ud[i].ny,
					ud[i].hx, ud[i].hy, c.get_Nx(), c.get_Ny(), c.get_Nz(), c.get_N(),
					ld[i].hx, ld[i].hy, f.get_Nx(), f.get_Ny(), f.get_Nz(), f.get_N(),
					ud[i].local_z, ug[i].local_z, ld[i].local_z);
			}
			pair.apply_timing_slot = pair.apply_s1.get_number_of_parameters();
			pair.apply_s1.add_parameters((uint)0u, (uint)0u, pair.status);
		}
	}

	void exchange_stage_halo() {
		for (uint axis = 0u; axis < 2u; ++axis) {
			const uint split = axis == 0u ? split_x : split_y;
			if (split <= 1u) continue;
			for (auto& pair : pairs) {
				const uint len = axis == 0u ? pair.c_ny : pair.c_nx;
				const ulong count = (ulong)len * (ulong)pair.border_stride_comp;
				pair.pack_stage.set_ranges(len).set_parameters(0u, axis).enqueue_run();
				pair.to_upper.enqueue_read_from_device(0ull, count);
				pair.to_lower.enqueue_read_from_device(0ull, count);
			}
			for (auto& pair : pairs) pair.upper_domain->finish_queue();
			for (std::size_t i = 0u; i < pairs.size(); ++i) {
				auto& self = pairs[i];
				const uint nx_pos = axis == 0u ? ((self.dom_x + 1u) % split_x) : self.dom_x;
				const uint ny_pos = axis == 1u ? ((self.dom_y + 1u) % split_y) : self.dom_y;
				const std::size_t upper_idx = (std::size_t)(nx_pos + ny_pos * split_x);
				auto& nb = pairs[upper_idx];
				const uint len = axis == 0u ? self.c_ny : self.c_nx;
				const ulong count = (ulong)len * (ulong)self.border_stride_comp;
				std::copy(self.to_upper.data(), self.to_upper.data() + count, nb.from_lower.data());
				std::copy(nb.to_lower.data(), nb.to_lower.data() + count, self.from_upper.data());
			}
			for (auto& pair : pairs) {
				const uint len = axis == 0u ? pair.c_ny : pair.c_nx;
				const ulong count = (ulong)len * (ulong)pair.border_stride_comp;
				pair.from_upper.enqueue_write_to_device(0ull, count);
				pair.from_lower.enqueue_write_to_device(0ull, count);
				pair.unpack_stage.set_ranges(len).set_parameters(0u, axis).enqueue_run();
			}
			for (auto& pair : pairs) pair.upper_domain->finish_queue();
		}
	}
};

bool NestedVolumetricBridge::supported(NestedLbmLevel& upper, NestedLbmLevel& lower) {
	std::vector<OwnedFaceDomain> ud, ug, ld, lg;
	return NestedDeviceFace::match_pairs(upper, lower, ud, ug, ld, lg);
}

void NestedVolumetricBridge::exchange(NestedLbmLevel& upper, NestedLbmLevel& lower, const NestedExchangePhase phase) {
	std::vector<OwnedFaceDomain> ud, ug, ld, lg;
	nested_require(NestedDeviceFace::match_pairs(upper, lower, ud, ug, ld, lg),
	               "volumetric interface requires aligned same-device OpenCL subdomains");
	auto& face = upper.lower_vol_cache;
	if (!face || !face->matches(ud, ld)) {
		face = std::make_shared<NestedVolumetricFace>(ud, ug, ld, lg, upper.solver->get_Dx(), upper.solver->get_Dy());
	}

	const std::uint64_t t_c = upper.solver->get_t();
	const std::uint64_t t_f = lower.solver->get_t();
	const uint c_next_odd = (uint)(t_c & 1ull);
	const uint f_next_odd = (uint)(t_f & 1ull);

	if (phase == NestedExchangePhase::Initial) {
		for (auto& pair : face->pairs) pair.lower_domain->finish_queue();
		for (auto& pair : face->pairs) {
			pair.prepare.enqueue_run();
			pair.status.enqueue_read_from_device();
		}
		bool any_changed = face->first_prepare;
		face->first_prepare = false;
		for (auto& pair : face->pairs) {
			pair.upper_domain->finish_queue();
			nested_require(pair.status[0] == 0u, "non-finite population at volumetric interface");
			if (pair.status[1] != 0u) { any_changed = true; pair.status_dirty = true; }
		}
		if (any_changed && (upper.solver->get_D() > 1u || lower.solver->get_D() > 1u)) {
			upper.solver->publish_flags();
			lower.solver->publish_flags();
		}
		return;
	}

	if (phase == NestedExchangePhase::BeforeFinerStep) {
		const uint substep = (uint)(t_f - 2ull * t_c);
		nested_require(substep <= 1u, "volumetric BeforeFinerStep subcycling phase mismatch");
		for (auto& pair : face->pairs) pair.lower_domain->finish_queue();
		for (auto& pair : face->pairs) {
			pair.push_down.set_parameters(pair.push_timing_slot, c_next_odd, f_next_odd, substep).enqueue_run();
			pair.status.enqueue_read_from_device();
		}
		for (auto& pair : face->pairs) {
			pair.upper_domain->finish_queue();
			nested_require(pair.status[0] == 0u, "non-finite population during volumetric coarse->fine push");
		}
		return;
	}

	if (phase == NestedExchangePhase::AfterFinerStep) {
		if (t_f == 2ull * t_c) return;
		const uint substep = (uint)(t_f - 2ull * t_c - 1ull);
		nested_require(substep <= 1u, "volumetric AfterFinerStep subcycling phase mismatch");
		for (auto& pair : face->pairs) pair.lower_domain->finish_queue();
		if (substep == 0u) {
			for (auto& pair : face->pairs) {
				pair.stage_s0.set_parameters(pair.stage_timing_slot, f_next_odd).enqueue_run();
				pair.status.enqueue_read_from_device();
			}
			face->exchange_stage_halo();
			for (auto& pair : face->pairs) {
				pair.upper_domain->finish_queue();
				nested_require(pair.status[0] == 0u, "non-finite population during volumetric fine->coarse stage");
			}
		} else {
			for (auto& pair : face->pairs) {
				pair.apply_s1.set_parameters(pair.apply_timing_slot, c_next_odd, f_next_odd).enqueue_run();
				pair.status.enqueue_read_from_device();
			}
			for (auto& pair : face->pairs) {
				pair.upper_domain->finish_queue();
				nested_require(pair.status[0] == 0u, "non-finite population during volumetric fine->coarse apply");
			}
		}
		return;
	}
}

NestedLbmScheduler::NestedLbmScheduler(std::vector<NestedLbmLevel> levels) : levels_(std::move(levels)) {
	validate_or_fail();
	level_time_si_.assign(levels_.size(), 0.0);
}

void NestedLbmScheduler::set_level_before_step_hook(NestedLevelStepHook hook) { before_step_hook_ = std::move(hook); }
void NestedLbmScheduler::set_level_after_step_hook(NestedLevelStepHook hook) { after_step_hook_ = std::move(hook); }
void NestedLbmScheduler::set_interface_hook(NestedInterfaceHook hook) { interface_hook_ = std::move(hook); }

void NestedLbmScheduler::validate_or_fail() const {
	nested_require(!levels_.empty(), "at least one LBM level is required");
	for (std::size_t i = 0u; i < levels_.size(); ++i) {
		const NestedLbmLevel& lvl = levels_[i];
		nested_require(lvl.solver != nullptr, "level has no LBM instance");
		nested_require(std::isfinite(lvl.dt_si) && lvl.dt_si > 0.0, "level has invalid SI time step");
		const std::uint32_t expected_ratio = i == 0u ? 1u : 2u;
		nested_require(lvl.refinement_to_parent == expected_ratio, "only 2:1 adjacent vertical refinement is supported");
		if (i > 0u) {
			const double expected_dt = levels_[i - 1u].dt_si / (double)lvl.refinement_to_parent;
			const double tol = 1.0e-10 * std::max(1.0, expected_dt);
			nested_require(std::fabs(lvl.dt_si - expected_dt) <= tol, "adjacent levels must have 2:1 SI time steps");
		}
	}
}

void NestedLbmScheduler::call_interface(const std::size_t upper_index, const NestedExchangePhase phase) {
	if (!interface_hook_ || upper_index + 1u >= levels_.size()) return;
	interface_hook_(levels_[upper_index], levels_[upper_index + 1u], phase);
}

void NestedLbmScheduler::initialize() {
	if (initialized_) return;
	validate_or_fail();
	for (NestedLbmLevel& lvl : levels_) lvl.solver->initialize_once();
	for (std::size_t u = 0u; u + 1u < levels_.size(); ++u) call_interface(u, NestedExchangePhase::Initial);
	initialized_ = true;
}

void NestedLbmScheduler::advance_recursive(const std::size_t level_index) {
	NestedLbmLevel& lvl = levels_[level_index];
	if (level_index + 1u < levels_.size()) {
		const std::uint32_t child_steps = levels_[level_index + 1u].refinement_to_parent;
		for (std::uint32_t cs = 0u; cs < child_steps; ++cs) {
			call_interface(level_index, NestedExchangePhase::BeforeFinerStep);
			advance_recursive(level_index + 1u);
			call_interface(level_index, NestedExchangePhase::AfterFinerStep);
		}
	}
	if (before_step_hook_) before_step_hook_(lvl, level_time_si_[level_index], lvl.solver->get_t());
	lvl.solver->advance();
	level_time_si_[level_index] += lvl.dt_si;
	if (after_step_hook_) after_step_hook_(lvl, level_time_si_[level_index], lvl.solver->get_t());
}

void NestedLbmScheduler::advance_one_coarse_step() {
	if (!initialized_) initialize();
	advance_recursive(0u);
	for (std::size_t u = 0u; u + 1u < levels_.size(); ++u) call_interface(u, NestedExchangePhase::AfterFinerStep);
	++coarse_step_count_;
	physical_time_si_ = level_time_si_.front();
	for (std::size_t i = 1u; i < level_time_si_.size(); ++i) {
		const double tol = 1.0e-9 * std::max(1.0, physical_time_si_);
		nested_require(std::fabs(level_time_si_[i] - physical_time_si_) <= tol, "subcycling time drift");
	}
}

void NestedLbmScheduler::finish() {
	for (NestedLbmLevel& lvl : levels_) lvl.solver->synchronize();
}

void NestedRunDriver::initialize() { scheduler_.initialize(); }
void NestedRunDriver::run_one() { scheduler_.advance_one_coarse_step(); }
void NestedRunDriver::run(const std::uint64_t coarse_steps, const std::function<void(NestedLbmScheduler&)>& after_step) {
	scheduler_.initialize();
	for (std::uint64_t step = 0u; step < coarse_steps; ++step) {
		scheduler_.advance_one_coarse_step();
		if (after_step) after_step(scheduler_);
	}
	scheduler_.finish();
}

} // namespace luw
