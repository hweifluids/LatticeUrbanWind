#include "surface_ibm.hpp"
#include "../lbm.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace luw::surface_ibm {
namespace {

constexpr std::uint64_t reduction_marker_chunk = 1u << 18u;
constexpr float minimum_density = 1.0e-12f;
constexpr float partition_tolerance = 2.0e-4f;
constexpr float wall_model_min_exterior_weight = 0.01f;
constexpr float wall_model_upward_cosine = 0.70710678f;

bool finite3(const float3& value) {
	return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

int nearest_grid_coordinate(const float value) {
	return (int)std::floor((double)value + 0.5);
}

float wall_model_factor(const Wall_Model_Lattice& wm, const float ut,
                        const float mean_distance, const bool upward) {
	const float h = std::max(mean_distance, Wall_Model_Lattice::first_cell_distance_lu);
	const bool smooth = upward ? wm.smooth_h : wm.smooth_v;
	if(!smooth) {
		const float z0 = upward ? wm.z0_h_lu : wm.z0_v_lu;
		const float r = wm.kappa / std::log1p(h / z0);
		return r * r * ut;
	}
	const float nu = wm.nu_lbm;
	if(h * ut <= wm.re_laminar * nu) return nu / h;
	float utau = std::sqrt(nu * ut / h);
	for(int k = 0; k < 6; ++k) {
		const float L = std::log(h * utau / nu) + wm.log_E;
		utau = std::max(utau - (utau * L - wm.kappa * ut) / (L + 1.0f), 0.5f * utau);
	}
	return utau * utau / ut;
}

float roma3_phi_host(const float r) {
	const float a = std::fabs(r);
	if(a >= 1.5f) return 0.0f;
	if(a <= 0.5f) return (1.0f + std::sqrt(std::max(0.0f, 1.0f - 3.0f * a * a))) / 3.0f;
	const float q = 1.0f - a;
	return (5.0f - 3.0f * a - std::sqrt(std::max(0.0f, 1.0f - 3.0f * q * q))) / 6.0f;
}

struct OwnedBox {
	int x0 = 0, x1 = -1;
	int y0 = 0, y1 = -1;
	int z0 = 0, z1 = -1;

	bool intersects_support(const Marker& marker) const {
		const int cx = nearest_grid_coordinate(marker.position_lu.x);
		const int cy = nearest_grid_coordinate(marker.position_lu.y);
		const int cz = nearest_grid_coordinate(marker.position_lu.z);
		return cx + 1 >= x0 && cx - 1 <= x1 &&
		       cy + 1 >= y0 && cy - 1 <= y1 &&
		       cz + 1 >= z0 && cz - 1 <= z1;
	}
};

OwnedBox owned_box(const LBM_Domain& domain, const Config& config) {
	const int hx = domain.get_Dx() > 1u ? 1 : 0;
	const int hy = domain.get_Dy() > 1u ? 1 : 0;
	const int hz = domain.get_Dz() > 1u ? 1 : 0;
	OwnedBox box;
	box.x0 = domain.get_Ox() + hx;
	box.x1 = domain.get_Ox() + (int)domain.get_Nx() - hx - 1;
	box.y0 = domain.get_Oy() + hy;
	box.y1 = domain.get_Oy() + (int)domain.get_Ny() - hy - 1;
	box.z0 = domain.get_Oz() + hz;
	box.z1 = domain.get_Oz() + (int)domain.get_Nz() - hz - 1;
	if(config.support_z_min >= 0) {
		box.z0 = std::max(box.z0, config.support_z_min);
		box.z1 = std::min(box.z1, config.support_z_max);
	}
	return box;
}

std::uint64_t global_cell_index(const int x, const int y, const int z, const uint Nx, const uint Ny) {
	return (std::uint64_t)x + ((std::uint64_t)y + (std::uint64_t)z * (std::uint64_t)Ny) * (std::uint64_t)Nx;
}

std::vector<ulong> build_active_cells(const LBM_Domain& domain,
                                      const std::vector<Marker>& markers,
                                      const std::vector<std::uint64_t>& marker_indices,
                                      const Config& config) {
	const OwnedBox box = owned_box(domain, config);
	const std::size_t local_cell_count = (std::size_t)domain.get_N();
	const std::size_t max_support =
		marker_indices.size() <= std::numeric_limits<std::size_t>::max() / 27u
			? 27u * marker_indices.size() : std::numeric_limits<std::size_t>::max();
	const bool use_bitmap = max_support > local_cell_count / 64u;
	std::vector<ulong> cells;
	std::vector<std::uint64_t> bitmap;
	if(use_bitmap) bitmap.assign((local_cell_count + 63u) / 64u, 0ull);
	else cells.reserve(max_support);

	const auto add_cell = [&](const ulong cell) {
		if(use_bitmap) bitmap[(std::size_t)cell / 64u] |= 1ull << ((std::size_t)cell % 64u);
		else cells.push_back(cell);
	};
	for(const std::uint64_t marker_index : marker_indices) {
		const Marker& marker = markers[(std::size_t)marker_index];
		const int cx = nearest_grid_coordinate(marker.position_lu.x);
		const int cy = nearest_grid_coordinate(marker.position_lu.y);
		const int cz = nearest_grid_coordinate(marker.position_lu.z);
		for(int dz = -1; dz <= 1; ++dz) {
			const int gz = cz + dz;
			const float wz = roma3_phi_host(marker.position_lu.z - (float)gz);
			if(gz < box.z0 || gz > box.z1) continue;
			for(int dy = -1; dy <= 1; ++dy) {
				const int gy = cy + dy;
				const float wy = roma3_phi_host(marker.position_lu.y - (float)gy);
				if(gy < box.y0 || gy > box.y1) continue;
				for(int dx = -1; dx <= 1; ++dx) {
					const int gx = cx + dx;
					const float w = roma3_phi_host(marker.position_lu.x - (float)gx) * wy * wz;
					if(w == 0.0f) continue;
					if(gx < box.x0 || gx > box.x1) continue;
					const ulong lx = (ulong)(gx - domain.get_Ox());
					const ulong ly = (ulong)(gy - domain.get_Oy());
					const ulong lz = (ulong)(gz - domain.get_Oz());
					add_cell(lx + (ly + lz * (ulong)domain.get_Ny()) * (ulong)domain.get_Nx());
				}
			}
		}
	}
	if(use_bitmap) {
		for(std::size_t wi = 0u; wi < bitmap.size(); ++wi) {
			const std::uint64_t word = bitmap[wi];
			if(word == 0ull) continue;
			for(std::size_t bit = 0u; bit < 64u; ++bit) {
				const std::size_t cell = 64u * wi + bit;
				if(cell >= local_cell_count) break;
				if((word & (1ull << bit)) != 0ull) cells.push_back((ulong)cell);
			}
		}
	} else {
		std::sort(cells.begin(), cells.end());
		cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
	}
	return cells;
}

} // namespace

void verify_attach_preflight(const Config& config, const std::vector<Marker>& markers,
                             const bool initialized, const bool already_attached,
                             const bool storage_enabled) {
	if(initialized)
		throw std::logic_error("SurfaceIBM markers must be attached before the first LBM initialization.");
	if(already_attached)
		throw std::logic_error("SurfaceIBM markers may be attached only once per LBM instance.");
	if(!config.enabled)
		throw std::logic_error("SurfaceIBM must be enabled before LBM construction.");
	if(!storage_enabled)
		throw std::logic_error("SurfaceIBM configuration changed after LBM construction; construct a new LBM instance after enabling it.");
	std::string config_error;
	if(!validate_config(config, config_error))
		throw std::runtime_error("Invalid SurfaceIBM configuration: " + config_error);
	if(markers.empty())
		throw std::runtime_error("SurfaceIBM is enabled but attach received no markers.");
	if((std::uint64_t)markers.size() > config.max_markers)
		throw std::runtime_error("SurfaceIBM marker count exceeds culbm_surface_ibm_max_markers.");
}

class Runtime::Impl {
private:
	struct DomainState {
		LBM_Domain* domain = nullptr;
		std::vector<std::uint64_t> marker_indices;
		std::unique_ptr<Memory<ulong>> active_cells;
		std::unique_ptr<Memory<float>> applied_force;
		std::unique_ptr<Memory<float>> positions;
		std::unique_ptr<Memory<float>> partial;
		std::unique_ptr<Memory<float>> fragment_force;
		std::unique_ptr<Memory<float>> wall_velocity;
		std::unique_ptr<Memory<float>> marker_volume;
		std::unique_ptr<Memory<float>> marker_coupling;
		std::unique_ptr<Memory<float>> metrics;
		std::unique_ptr<Memory<float>> reaction;
		std::unique_ptr<Memory<uint>> iteration_control;

		bool wall_model = false;
		ulong wm_interior_count = 0ull;
		std::vector<std::uint64_t> seam_indices;
		std::unique_ptr<Memory<float>> seam_positions;
		std::unique_ptr<Memory<float>> seam_normals;
		std::unique_ptr<Memory<float>> normals;
		std::unique_ptr<Memory<float>> wm_partial;
		std::unique_ptr<Memory<float>> wm_force;

		Kernel wm_partial_kernel;
		Kernel wm_spread_kernel;
		Kernel wm_device;
		Kernel wm_reduce_reaction;
		Kernel reset_force;
		Kernel mark_active;
		Kernel interpolate_partial;
		Kernel interpolate_coupling;
		Kernel spread;
		Kernel apply_force_delta;
		Kernel direct_forcing;
		Kernel begin_device_step;
		Kernel reset_device_measure;
		Kernel reduce_device_measure;
		Kernel finish_device_iteration;

		DomainState(LBM_Domain& linked_domain,
		            const std::vector<Marker>& markers,
		            std::vector<std::uint64_t> indices,
		            const std::vector<ulong>& active_indices,
		            const bool wall_model_enabled)
			: domain(&linked_domain), marker_indices(std::move(indices)), wall_model(wall_model_enabled) {
			Device& device = domain->get_device_mutable();
			const ulong active_count = (ulong)active_indices.size();
			if(active_count != 0ull) {
				active_cells = std::make_unique<Memory<ulong>>(device, active_count, 1u, true, true, 0ull);
				applied_force = std::make_unique<Memory<float>>(device, active_count, 3u, false, true, 0.0f);
				iteration_control = std::make_unique<Memory<uint>>(device, 3ull, 1u, true, true, 0u);
				for(ulong i = 0ull; i < active_count; ++i) (*active_cells)[i] = active_indices[(std::size_t)i];
				active_cells->enqueue_write_to_device();
				iteration_control->enqueue_write_to_device();
				mark_active = Kernel(device, active_count, "surface_ibm_mark_active_cells",
					*active_cells, domain->surface_ibm_active, active_count);
				mark_active.enqueue_run();
				reset_force = Kernel(device, active_count, "surface_ibm_reset_active_force",
					*active_cells, domain->F_ibm, *applied_force, active_count);
				apply_force_delta = Kernel(device, active_count, "surface_ibm_apply_active_force_delta",
					*active_cells, domain->F_ibm, *applied_force, domain->rho, domain->u,
					active_count, *iteration_control, (uint)0u);
			}

			const ulong count = (ulong)marker_indices.size();
			if(count == 0ull) return;
			positions = std::make_unique<Memory<float>>(device, count, 3u, true, true, 0.0f);
			partial = std::make_unique<Memory<float>>(device, count, 6u, true, true, 0.0f);
			fragment_force = std::make_unique<Memory<float>>(device, count, 3u, true, true, 0.0f);
			for(ulong f = 0ull; f < count; ++f) {
				const Marker& m = markers[(std::size_t)marker_indices[(std::size_t)f]];
				(*positions)[f] = m.position_lu.x;
				(*positions)[count + f] = m.position_lu.y;
				(*positions)[2ull * count + f] = m.position_lu.z;
			}
			positions->enqueue_write_to_device();
			interpolate_partial = Kernel(device, count, "surface_ibm_interpolate_partial",
				*positions, domain->u, domain->rho, *partial, count);
			interpolate_coupling = Kernel(device, count, "surface_ibm_interpolate_coupling",
				*positions, domain->F_ibm, *partial, count);
			spread = Kernel(device, count, "surface_ibm_spread",
				*positions, *fragment_force, domain->F_ibm, count);
			if(wall_model) {
				normals = std::make_unique<Memory<float>>(device, count, 3u, true, true, 0.0f);
				wm_partial = std::make_unique<Memory<float>>(device, count, 12u, true, true, 0.0f);
				wm_force = std::make_unique<Memory<float>>(device, count, 4u, true, true, 0.0f);
				for(ulong f = 0ull; f < count; ++f) {
					const Marker& m = markers[(std::size_t)marker_indices[(std::size_t)f]];
					(*normals)[f] = m.normal.x;
					(*normals)[count + f] = m.normal.y;
					(*normals)[2ull * count + f] = m.normal.z;
				}
				normals->enqueue_write_to_device();
				wm_partial_kernel = Kernel(device, count, "surface_ibm_wm_partial",
					*positions, *normals, domain->u, domain->rho, domain->flags, *wm_partial, count);
				wm_spread_kernel = Kernel(device, count, "surface_ibm_wm_spread",
					*positions, *normals, domain->flags, *wm_force, domain->F_ibm, count);
			}
		}

		ulong fragment_count() const { return (ulong)marker_indices.size(); }
		ulong active_cell_count() const { return active_cells ? active_cells->length() : 0ull; }
		void enqueue_reset_force() { if(active_cell_count() != 0ull) reset_force.enqueue_run(); }
		void enqueue_apply_force_delta() { if(active_cell_count() != 0ull) apply_force_delta.enqueue_run(); }
		bool device_direct_enabled() const { return direct_forcing.range() != 0ull; }
		ulong seam_count() const { return (ulong)seam_indices.size(); }

		void enable_device_direct(const std::vector<Marker>& markers,
		                          const std::vector<float>& coupling,
		                          const Config& config) {
			const ulong count = fragment_count();
			if(count == 0ull || count != (ulong)markers.size() || count != (ulong)coupling.size())
				throw std::logic_error("SurfaceIBM device-direct path requires one fragment per marker.");
			Device& device = domain->get_device_mutable();
			wall_velocity = std::make_unique<Memory<float>>(device, count, 3u, true, true, 0.0f);
			marker_volume = std::make_unique<Memory<float>>(device, count, 1u, true, true, 0.0f);
			marker_coupling = std::make_unique<Memory<float>>(device, count, 1u, true, true, 0.0f);
			metrics = std::make_unique<Memory<float>>(device, 4ull, 1u, true, true, 0.0f);
			reaction = std::make_unique<Memory<float>>(device, 6ull, 1u, true, true, 0.0f);
			for(ulong i = 0ull; i < count; ++i) {
				const Marker& m = markers[(std::size_t)i];
				(*wall_velocity)[i] = m.wall_velocity_lu.x;
				(*wall_velocity)[count + i] = m.wall_velocity_lu.y;
				(*wall_velocity)[2ull * count + i] = m.wall_velocity_lu.z;
				(*marker_volume)[i] = m.area_lu2 * config.support_thickness_lu;
				(*marker_coupling)[i] = coupling[(std::size_t)i];
			}
			wall_velocity->enqueue_write_to_device();
			marker_volume->enqueue_write_to_device();
			marker_coupling->enqueue_write_to_device();
			metrics->enqueue_write_to_device();
			reaction->enqueue_write_to_device();

			begin_device_step = Kernel(device, count, "surface_ibm_begin_device_step",
				*metrics, *reaction, *iteration_control, *fragment_force, count);
			reset_device_measure = Kernel(device, 1ull, "surface_ibm_reset_device_measure",
				*metrics, *iteration_control, (uint)0u);
			reduce_device_measure = Kernel(device, count, (uint)WORKGROUP_SIZE, "surface_ibm_reduce_device_measure",
				*positions, *partial, *fragment_force, *metrics, *reaction,
				count, *iteration_control, (uint)0u);
			finish_device_iteration = Kernel(device, 1ull, "surface_ibm_finish_device_iteration",
				*metrics, *iteration_control, config.residual_tolerance);
			direct_forcing = Kernel(device, count, "surface_ibm_direct_forcing_step",
				*positions, *wall_velocity, *marker_volume, *marker_coupling,
				domain->u, domain->rho, domain->F_ibm,
				*partial, *fragment_force, *iteration_control, count,
				config.relaxation, (uint)1u);
			if(wall_model) {
				wm_interior_count = count;
				wm_device = Kernel(device, count, "surface_ibm_wm_device",
					*positions, *normals, *wall_velocity, *marker_volume,
					domain->u, domain->rho, domain->flags, domain->F_ibm, *fragment_force,
					count, 1.0f / config.support_thickness_lu);
				wm_reduce_reaction = Kernel(device, count, (uint)WORKGROUP_SIZE, "surface_ibm_reduce_reaction",
					*positions, *fragment_force, *reaction, count);
			}
			apply_force_delta.set_parameters(7u, (uint)1u);
		}

		void enable_multi_gpu_wall_model(const std::vector<Marker>& markers,
		                                 const std::vector<Marker>& seam_markers,
		                                 const std::vector<std::uint64_t>& interior_indices,
		                                 std::vector<std::uint64_t> seam_marker_indices,
		                                 const Config& config) {
			Device& device = domain->get_device_mutable();
			positions.reset(); partial.reset(); fragment_force.reset();
			normals.reset(); wm_partial.reset(); wm_force.reset();
			std::vector<std::uint64_t>().swap(marker_indices);

			wm_interior_count = (ulong)interior_indices.size();
			if(wm_interior_count != 0ull) {
				positions = std::make_unique<Memory<float>>(device, wm_interior_count, 3u, true, true, 0.0f);
				normals = std::make_unique<Memory<float>>(device, wm_interior_count, 3u, true, true, 0.0f);
				wall_velocity = std::make_unique<Memory<float>>(device, wm_interior_count, 3u, true, true, 0.0f);
				marker_volume = std::make_unique<Memory<float>>(device, wm_interior_count, 1u, true, true, 0.0f);
				fragment_force = std::make_unique<Memory<float>>(device, wm_interior_count, 3u, false, true, 0.0f);
				reaction = std::make_unique<Memory<float>>(device, 6ull, 1u, true, true, 0.0f);
				for(ulong i = 0ull; i < wm_interior_count; ++i) {
					const Marker& m = markers[(std::size_t)interior_indices[(std::size_t)i]];
					(*positions)[i] = m.position_lu.x;
					(*positions)[wm_interior_count + i] = m.position_lu.y;
					(*positions)[2ull * wm_interior_count + i] = m.position_lu.z;
					(*normals)[i] = m.normal.x;
					(*normals)[wm_interior_count + i] = m.normal.y;
					(*normals)[2ull * wm_interior_count + i] = m.normal.z;
					(*wall_velocity)[i] = m.wall_velocity_lu.x;
					(*wall_velocity)[wm_interior_count + i] = m.wall_velocity_lu.y;
					(*wall_velocity)[2ull * wm_interior_count + i] = m.wall_velocity_lu.z;
					(*marker_volume)[i] = m.area_lu2 * config.support_thickness_lu;
				}
				positions->enqueue_write_to_device();
				normals->enqueue_write_to_device();
				wall_velocity->enqueue_write_to_device();
				marker_volume->enqueue_write_to_device();
				reaction->enqueue_write_to_device();
				wm_device = Kernel(device, wm_interior_count, "surface_ibm_wm_device",
					*positions, *normals, *wall_velocity, *marker_volume,
					domain->u, domain->rho, domain->flags, domain->F_ibm, *fragment_force,
					wm_interior_count, 1.0f / config.support_thickness_lu);
				wm_reduce_reaction = Kernel(device, wm_interior_count, (uint)WORKGROUP_SIZE, "surface_ibm_reduce_reaction",
					*positions, *fragment_force, *reaction, wm_interior_count);
			}

			seam_indices = std::move(seam_marker_indices);
			const ulong sc = (ulong)seam_indices.size();
			if(sc != 0ull) {
				seam_positions = std::make_unique<Memory<float>>(device, sc, 3u, true, true, 0.0f);
				seam_normals = std::make_unique<Memory<float>>(device, sc, 3u, true, true, 0.0f);
				wm_partial = std::make_unique<Memory<float>>(device, sc, 12u, true, true, 0.0f);
				wm_force = std::make_unique<Memory<float>>(device, sc, 4u, true, true, 0.0f);
				for(ulong i = 0ull; i < sc; ++i) {
					const Marker& m = seam_markers[(std::size_t)seam_indices[(std::size_t)i]];
					(*seam_positions)[i] = m.position_lu.x;
					(*seam_positions)[sc + i] = m.position_lu.y;
					(*seam_positions)[2ull * sc + i] = m.position_lu.z;
					(*seam_normals)[i] = m.normal.x;
					(*seam_normals)[sc + i] = m.normal.y;
					(*seam_normals)[2ull * sc + i] = m.normal.z;
				}
				seam_positions->enqueue_write_to_device();
				seam_normals->enqueue_write_to_device();
				wm_partial_kernel = Kernel(device, sc, "surface_ibm_wm_partial",
					*seam_positions, *seam_normals, domain->u, domain->rho, domain->flags, *wm_partial, sc);
				wm_spread_kernel = Kernel(device, sc, "surface_ibm_wm_spread",
					*seam_positions, *seam_normals, domain->flags, *wm_force, domain->F_ibm, sc);
			}
		}

		void enqueue_begin_device_direct_step() { begin_device_step.enqueue_run(); }

		void enqueue_device_wall_model_step() {
			if(wm_interior_count == 0ull) return;
			reaction->enqueue_zero_device();
			wm_device.enqueue_run();
			wm_reduce_reaction.enqueue_run();
			reaction->enqueue_read_from_device();
		}

		void enqueue_device_iterations(const unsigned count) {
			for(unsigned it = 0u; it < count; ++it) {
				direct_forcing.set_parameters(12u, (uint)1u).enqueue_run();
				enqueue_apply_force_delta();
				reset_device_measure.set_parameters(2u, (uint)0u).enqueue_run();
				direct_forcing.set_parameters(12u, (uint)2u).enqueue_run();
				reduce_device_measure.set_parameters(7u, (uint)0u).enqueue_run();
				finish_device_iteration.enqueue_run();
			}
			reset_device_measure.set_parameters(2u, (uint)1u).enqueue_run();
			reduce_device_measure.set_parameters(7u, (uint)1u).enqueue_run();
			metrics->enqueue_read_from_device();
			reaction->enqueue_read_from_device();
			iteration_control->enqueue_read_from_device();
		}
	};

	struct Measurement {
		float max_slip = 0.0f;
		double weighted_slip_squared = 0.0;
		double volume = 0.0;
	};

	LBM& solver_;
	Config config_;
	std::vector<Marker> markers_;
	std::vector<float3> marker_force_density_;
	std::vector<float3> marker_force_delta_;
	std::vector<float> marker_coupling_;
	std::vector<float> reduction_values_;
	std::vector<std::unique_ptr<DomainState>> domains_;
	Statistics statistics_;
	bool device_direct_ = false;
	float3 device_reaction_force_{};
	float3 device_reaction_torque_{};
	bool nonconvergence_warned_ = false;
	bool wall_model_ = false;
	bool multi_gpu_wm_device_ = false;
	Wall_Model_Lattice wm_lattice_{};
	std::vector<Marker> seam_markers_;
	std::vector<float3> wm_spread_value_;
	std::vector<float> wm_side_;

	void validate_markers() const {
		if(markers_.empty()) throw std::runtime_error("SurfaceIBM received no markers.");
		if((std::uint64_t)markers_.size() > config_.max_markers)
			throw std::runtime_error("SurfaceIBM marker count exceeds culbm_surface_ibm_max_markers.");
		if(config_.delta_kernel != DeltaKernel::Roma3Point)
			throw std::runtime_error("SurfaceIBM runtime currently supports only the Roma3Point delta kernel.");
		std::uint64_t prev_id = 0u;
		bool first = true;
		for(const Marker& m : markers_) {
			if(!finite3(m.position_lu) || !finite3(m.wall_velocity_lu) || !finite3(m.normal) ||
			   !std::isfinite(m.area_lu2) || m.area_lu2 <= 0.0f) {
				throw std::runtime_error("SurfaceIBM marker payload is non-finite or has non-positive area.");
			}
			if(!first && m.global_id == prev_id)
				throw std::runtime_error("SurfaceIBM marker global_id values must be unique.");
			first = false; prev_id = m.global_id;
			const int cx = nearest_grid_coordinate(m.position_lu.x);
			const int cy = nearest_grid_coordinate(m.position_lu.y);
			const int cz = nearest_grid_coordinate(m.position_lu.z);
			const bool bounded = config_.support_z_min >= 0;
			const bool valid_z = bounded
				? config_.support_z_max <= (int)solver_.get_Nz() - 2 &&
				  m.position_lu.z > (float)config_.support_z_min - 1.5f &&
				  m.position_lu.z < (float)config_.support_z_max + 1.5f
				: cz - 1 >= 1 && cz + 1 <= (int)solver_.get_Nz() - 2;
			if(cx - 1 < 1 || cy - 1 < 1 || !valid_z ||
			   cx + 1 > (int)solver_.get_Nx() - 2 || cy + 1 > (int)solver_.get_Ny() - 2) {
				throw std::runtime_error("SurfaceIBM marker Roma3 support must lie completely inside the non-shell lattice.");
			}
		}
	}

	std::uint64_t clear_marker_support_solids() {
		const auto visit_support = [&](const auto& visitor) {
			for(const Marker& m : markers_) {
				const int cx = nearest_grid_coordinate(m.position_lu.x);
				const int cy = nearest_grid_coordinate(m.position_lu.y);
				const int cz = nearest_grid_coordinate(m.position_lu.z);
				for(int dz = -1; dz <= 1; ++dz) {
					const int z = cz + dz;
					if(config_.support_z_min >= 0 && (z < config_.support_z_min || z > config_.support_z_max)) continue;
					const float wz = roma3_phi_host(m.position_lu.z - (float)z);
					for(int dy = -1; dy <= 1; ++dy) {
						const int y = cy + dy;
						const float wy = roma3_phi_host(m.position_lu.y - (float)y);
						for(int dx = -1; dx <= 1; ++dx) {
							const int x = cx + dx;
							const float w = roma3_phi_host(m.position_lu.x - (float)x) * wy * wz;
							if(w == 0.0f) continue;
							const std::uint64_t n = global_cell_index(x, y, z, solver_.get_Nx(), solver_.get_Ny());
							visitor((ulong)n, solver_.flags[(ulong)n]);
						}
					}
				}
			}
		};
		std::uint64_t thermal_conflicts = 0u, eq_conflicts = 0u;
		visit_support([&](const ulong, const uchar flag) {
			if((flag & (TYPE_S | TYPE_T)) == (TYPE_S | TYPE_T)) ++thermal_conflicts;
			if((flag & TYPE_E) != 0u) ++eq_conflicts;
		});
		if(thermal_conflicts != 0u)
			throw std::runtime_error("SurfaceIBM is hydrodynamic-only and cannot clear TYPE_S on a TYPE_S|TYPE_T solid-temperature wall.");
		if(eq_conflicts != 0u)
			throw std::runtime_error("SurfaceIBM marker support overlaps a TYPE_E equilibrium boundary.");
		std::uint64_t cleared = 0u;
		visit_support([&](const ulong, uchar& flag) {
			if((flag & TYPE_S) != 0u) { flag = (uchar)(flag & ~TYPE_S); ++cleared; }
		});
		return cleared;
	}

	std::uint64_t mark_core_cells() {
		std::uint64_t marked = 0u;
		for(const auto& state : domains_) {
			const ulong active_count = state->active_cell_count();
			if(active_count == 0ull) continue;
			LBM_Domain& domain = *state->domain;
			const ulong nx = (ulong)domain.get_Nx(), ny = (ulong)domain.get_Ny();
			std::vector<ulong> cells;
			for(ulong i = 0ull; i < active_count; ++i) {
				const ulong n = (*(state->active_cells))[i];
				const int gx = (int)(n % nx) + domain.get_Ox();
				const int gy = (int)((n / nx) % ny) + domain.get_Oy();
				const int gz = (int)(n / (nx * ny)) + domain.get_Oz();
				const std::uint64_t g = global_cell_index(gx, gy, gz, solver_.get_Nx(), solver_.get_Ny());
				if((solver_.flags[(ulong)g] & TYPE_S) != 0u) cells.push_back(n);
			}
			if(cells.empty()) continue;
			Device& device = domain.get_device_mutable();
			Memory<ulong> list(device, (ulong)cells.size(), 1u, true, true, 0ull);
			for(std::size_t i = 0u; i < cells.size(); ++i) list[(ulong)i] = cells[i];
			list.enqueue_write_to_device();
			Kernel(device, (ulong)cells.size(), "surface_ibm_mark_core_cells",
				list, domain.surface_ibm_active, (ulong)cells.size()).enqueue_run();
			domain.finish_queue();
			marked += (std::uint64_t)cells.size();
		}
		return marked;
	}

	void mark_wall_model_faces() {
		std::vector<float> weights(2u * markers_.size(), 0.0f);
		for(const auto& state : domains_) {
			const ulong count = state->fragment_count();
			if(count == 0ull) continue;
			LBM_Domain& domain = *state->domain;
			domain.flags.enqueue_write_to_device();
			Kernel(domain.get_device_mutable(), count, "surface_ibm_wm_support_weights",
				*state->positions, *state->normals, domain.flags, *state->wm_force, count).enqueue_run();
			state->wm_force->enqueue_read_from_device(0ull, 2ull * count);
			domain.finish_queue();
			for(ulong f = 0ull; f < count; ++f) {
				const std::size_t m = (std::size_t)state->marker_indices[(std::size_t)f];
				weights[2u * m] += (*state->wm_force)[f];
				weights[2u * m + 1u] += (*state->wm_force)[count + f];
			}
		}
		for(const auto& state : domains_) {
			const ulong count = state->fragment_count();
			if(count == 0ull) continue;
			for(ulong f = 0ull; f < count; ++f) {
				const std::size_t m = (std::size_t)state->marker_indices[(std::size_t)f];
				(*state->wm_force)[f] = weights[2u * m] > wall_model_min_exterior_weight ? 1.0f
					: weights[2u * m + 1u] > wall_model_min_exterior_weight ? -1.0f : 0.0f;
			}
			state->wm_force->enqueue_write_to_device(0ull, count);
			LBM_Domain& domain = *state->domain;
			state->enqueue_reset_force();
			Kernel(domain.get_device_mutable(), count, "surface_ibm_wm_cover_faces",
				*state->positions, *state->normals, domain.flags, domain.surface_ibm_active,
				*state->wm_force, domain.F_ibm, count).enqueue_run();
			const ulong active = state->active_cell_count();
			if(active != 0ull) {
				Kernel(domain.get_device_mutable(), active, "surface_ibm_wm_commit_faces",
					*state->active_cells, domain.F_ibm, domain.surface_ibm_active, active).enqueue_run();
			}
			domain.finish_queue();
		}
	}

	void build_domain_fragments() {
		std::uint64_t total_fragments = 0u, total_active = 0u;
		domains_.reserve(solver_.get_D());
		for(uint d = 0u; d < solver_.get_D(); ++d) {
			LBM_Domain& domain = *solver_.lbm_domain[d];
			const OwnedBox box = owned_box(domain, config_);
			std::vector<std::uint64_t> indices;
			for(std::uint64_t m = 0u; m < (std::uint64_t)markers_.size(); ++m) {
				if(box.intersects_support(markers_[(std::size_t)m])) indices.push_back(m);
			}
			total_fragments += (std::uint64_t)indices.size();
			std::vector<ulong> active_cells = build_active_cells(domain, markers_, indices, config_);
			total_active += (std::uint64_t)active_cells.size();
			domains_.push_back(std::make_unique<DomainState>(
				domain, markers_, std::move(indices), active_cells, wall_model_));
		}
		for(const auto& state : domains_) state->domain->finish_queue();
		statistics_.fragments = total_fragments;
		statistics_.active_cells = total_active;
	}

	void build_marker_coupling() {
		const std::size_t marker_count = markers_.size();
		marker_coupling_.assign(marker_count, 0.0f);
		std::vector<float> partition_weight(marker_count, 0.0f);
		for(const auto& state : domains_) state->enqueue_reset_force();
		for(const auto& state : domains_) {
			const ulong fragments = state->fragment_count();
			if(fragments == 0ull) continue;
			for(ulong f = 0ull; f < fragments; ++f) {
				const std::size_t m = (std::size_t)state->marker_indices[(std::size_t)f];
				(*state->fragment_force)[f] = markers_[m].area_lu2 * config_.support_thickness_lu;
				(*state->fragment_force)[fragments + f] = 0.0f;
				(*state->fragment_force)[2ull * fragments + f] = 0.0f;
			}
			state->fragment_force->enqueue_write_to_device();
			state->spread.enqueue_run();
		}
		for(const auto& state : domains_) state->domain->finish_queue();
		for(const auto& state : domains_) {
			if(state->fragment_count() == 0ull) continue;
			state->interpolate_coupling.enqueue_run();
			state->partial->enqueue_read_from_device();
		}
		for(const auto& state : domains_) state->domain->finish_queue();
		for(const auto& state : domains_) {
			const ulong fragments = state->fragment_count();
			for(ulong f = 0ull; f < fragments; ++f) {
				const std::size_t m = (std::size_t)state->marker_indices[(std::size_t)f];
				marker_coupling_[m] += (*state->partial)[f];
				partition_weight[m] += (*state->partial)[fragments + f];
			}
		}
		float minimum = std::numeric_limits<float>::infinity(), maximum = 0.0f;
		for(std::size_t m = 0u; m < marker_count; ++m) {
			const float c = marker_coupling_[m], w = partition_weight[m];
			if(!std::isfinite(c) || c <= 1.0e-8f || !std::isfinite(w) || std::fabs(w - 1.0f) > partition_tolerance) {
				throw std::runtime_error("SurfaceIBM could not construct finite marker-coupling normalization.");
			}
			minimum = std::min(minimum, c);
			maximum = std::max(maximum, c);
		}
		statistics_.minimum_coupling = minimum;
		statistics_.maximum_coupling = maximum;
		for(const auto& state : domains_) state->enqueue_reset_force();
		for(const auto& state : domains_) state->domain->finish_queue();
	}

	void enable_device_direct_path() {
		if(domains_.size() != 1u) return;
		DomainState& state = *domains_.front();
		if(state.fragment_count() != (ulong)markers_.size()) return;
		state.enable_device_direct(markers_, marker_coupling_, config_);
		state.domain->finish_queue();
		device_direct_ = state.device_direct_enabled();
		statistics_.device_resident = device_direct_;
		if(device_direct_) {
			std::vector<float3>().swap(marker_force_density_);
			std::vector<float3>().swap(marker_force_delta_);
			std::vector<float>().swap(marker_coupling_);
			std::vector<float>().swap(reduction_values_);
		}
	}

	void enable_multi_gpu_wall_model_path() {
		std::vector<uint> owner_count(markers_.size(), 0u);
		for(const auto& state : domains_) for(const std::uint64_t m : state->marker_indices) ++owner_count[(std::size_t)m];
		constexpr std::size_t k_none = std::numeric_limits<std::size_t>::max();
		std::vector<std::size_t> global_to_seam(markers_.size(), k_none);
		seam_markers_.clear();
		for(std::size_t m = 0u; m < markers_.size(); ++m) {
			if(owner_count[m] >= 2u) {
				global_to_seam[m] = seam_markers_.size();
				seam_markers_.push_back(markers_[m]);
			}
		}
		for(const auto& state : domains_) {
			std::vector<std::uint64_t> interior_indices, seam_indices;
			interior_indices.reserve(state->marker_indices.size());
			for(const std::uint64_t m : state->marker_indices) {
				if(owner_count[(std::size_t)m] == 1u) interior_indices.push_back(m);
				else seam_indices.push_back((std::uint64_t)global_to_seam[(std::size_t)m]);
			}
			state->enable_multi_gpu_wall_model(markers_, seam_markers_, interior_indices, std::move(seam_indices), config_);
		}
		for(const auto& state : domains_) state->domain->finish_queue();
		std::vector<Marker>().swap(markers_);
		std::vector<float3>().swap(marker_force_density_);
		std::vector<float3>().swap(marker_force_delta_);
		std::vector<float>().swap(marker_coupling_);
		wm_spread_value_.assign(seam_markers_.size(), float3(0.0f));
		wm_side_.assign(seam_markers_.size(), 1.0f);
		reduction_values_.resize(12u * std::min<std::size_t>(seam_markers_.size(), (std::size_t)reduction_marker_chunk / 2u));
		multi_gpu_wm_device_ = true;
	}

	void apply_wall_model_multi_gpu_device() {
		for(const auto& state : domains_) {
			state->enqueue_device_wall_model_step();
			if(state->seam_count() != 0ull) {
				state->wm_partial_kernel.enqueue_run();
				state->wm_partial->enqueue_read_from_device();
			}
		}
		for(const auto& state : domains_) state->domain->finish_queue();
		double fx = 0.0, fy = 0.0, fz = 0.0, tx = 0.0, ty = 0.0, tz = 0.0;
		for(const auto& state : domains_) {
			if(state->wm_interior_count == 0ull) continue;
			fx += (double)(*state->reaction)[0]; fy += (double)(*state->reaction)[1]; fz += (double)(*state->reaction)[2];
			tx += (double)(*state->reaction)[3]; ty += (double)(*state->reaction)[4]; tz += (double)(*state->reaction)[5];
		}
		const std::uint64_t seam_count = (std::uint64_t)seam_markers_.size();
		if(seam_count != 0u) {
			const std::uint64_t chunk_cap = std::min<std::uint64_t>(reduction_marker_chunk / 2u,
				(std::uint64_t)std::numeric_limits<std::uint32_t>::max() / 12u);
			for(std::uint64_t begin = 0u; begin < seam_count; begin += chunk_cap) {
				const std::uint64_t count = std::min(chunk_cap, seam_count - begin);
				std::fill(reduction_values_.begin(), reduction_values_.begin() + (std::size_t)(12u * count), 0.0f);
				float* const values = reduction_values_.data();
				for(const auto& state : domains_) {
					const auto first = std::lower_bound(state->seam_indices.begin(), state->seam_indices.end(), begin);
					const auto last = std::lower_bound(first, state->seam_indices.end(), begin + count);
					const ulong frags = state->seam_count();
					for(auto it = first; it != last; ++it) {
						const std::size_t frag = (std::size_t)(it - state->seam_indices.begin());
						const std::size_t loc = (std::size_t)(*it - begin);
						for(std::size_t c = 0u; c < 12u; ++c)
							values[c * (std::size_t)count + loc] += (*state->wm_partial)[(ulong)frag + (ulong)c * frags];
					}
				}
				for(std::uint64_t loc = 0u; loc < count; ++loc) {
					const std::size_t m = (std::size_t)(begin + loc);
					const Marker& marker = seam_markers_[m];
					wm_spread_value_[m] = float3(0.0f); wm_side_[m] = 1.0f;
					std::size_t o = 0u;
					float w = values[(std::size_t)(4u * count + loc)];
					if(!(w > wall_model_min_exterior_weight)) {
						o = (std::size_t)(6u * count);
						w = values[o + (std::size_t)(4u * count + loc)];
						wm_side_[m] = -1.0f;
					}
					if(!(w > wall_model_min_exterior_weight)) continue;
					const float inv = 1.0f / w;
					const float rho = values[o + (std::size_t)(3u * count + loc)] * inv;
					const float h = values[o + (std::size_t)(5u * count + loc)] * inv;
					const float rx = values[o + (std::size_t)loc] * inv - marker.wall_velocity_lu.x;
					const float ry = values[o + (std::size_t)(count + loc)] * inv - marker.wall_velocity_lu.y;
					const float rz = values[o + (std::size_t)(2u * count + loc)] * inv - marker.wall_velocity_lu.z;
					const float3& n = marker.normal;
					const float rn = rx * n.x + ry * n.y + rz * n.z;
					const float txv = rx - rn * n.x, tyv = ry - rn * n.y, tzv = rz - rn * n.z;
					const float ut = std::sqrt(txv * txv + tyv * tyv + tzv * tzv);
					float3 force(0.0f);
					if(ut > 0.0f && std::isfinite(ut) && rho > minimum_density) {
						const float k = wall_model_factor(wm_lattice_, ut, h, wm_side_[m] * n.z >= wall_model_upward_cosine);
						const float s = -marker.area_lu2 * rho * k;
						force = float3(s * txv, s * tyv, s * tzv);
					}
					if(!finite3(force)) continue;
					const double rxn = -(double)force.x, ryn = -(double)force.y, rzn = -(double)force.z;
					fx += rxn; fy += ryn; fz += rzn;
					tx += (double)marker.position_lu.y * rzn - (double)marker.position_lu.z * ryn;
					ty += (double)marker.position_lu.z * rxn - (double)marker.position_lu.x * rzn;
					tz += (double)marker.position_lu.x * ryn - (double)marker.position_lu.y * rxn;
					wm_spread_value_[m] = float3(force.x * inv, force.y * inv, force.z * inv);
				}
			}
			for(const auto& state : domains_) {
				const ulong frags = state->seam_count();
				if(frags == 0ull) continue;
				for(ulong f = 0ull; f < frags; ++f) {
					const std::size_t m = (std::size_t)state->seam_indices[(std::size_t)f];
					const float3 v = wm_spread_value_[m];
					(*state->wm_force)[f] = v.x;
					(*state->wm_force)[frags + f] = v.y;
					(*state->wm_force)[2ull * frags + f] = v.z;
					(*state->wm_force)[3ull * frags + f] = wm_side_[m];
				}
				state->wm_force->enqueue_write_to_device();
				state->wm_spread_kernel.enqueue_run();
			}
		}
		device_reaction_force_ = float3((float)fx, (float)fy, (float)fz);
		device_reaction_torque_ = float3((float)tx, (float)ty, (float)tz);
		if(!finite3(device_reaction_force_) || !finite3(device_reaction_torque_))
			throw std::runtime_error("SurfaceIBM wall-model reaction became non-finite.");
	}

	Measurement reduce_partials(const bool update_marker_force) {
		Measurement meas;
		const std::uint64_t marker_count = (std::uint64_t)markers_.size();
		const std::uint64_t chunk_cap = std::min<std::uint64_t>(reduction_marker_chunk,
			(std::uint64_t)std::numeric_limits<std::uint32_t>::max() / 6u);
		if(update_marker_force) std::fill(marker_force_delta_.begin(), marker_force_delta_.end(), float3(0.0f));
		for(std::uint64_t begin = 0u; begin < marker_count; begin += chunk_cap) {
			const std::uint64_t count = std::min(chunk_cap, marker_count - begin);
			std::fill(reduction_values_.begin(), reduction_values_.begin() + (std::size_t)(6u * count), 0.0f);
			float* const values = reduction_values_.data();
			for(const auto& state : domains_) {
				const auto first = std::lower_bound(state->marker_indices.begin(), state->marker_indices.end(), begin);
				const auto last = std::lower_bound(first, state->marker_indices.end(), begin + count);
				const ulong frags = state->fragment_count();
				for(auto it = first; it != last; ++it) {
					const std::size_t frag = (std::size_t)(it - state->marker_indices.begin());
					const std::size_t loc = (std::size_t)(*it - begin);
					for(std::size_t c = 0u; c < 6u; ++c)
						values[c * (std::size_t)count + loc] += (*state->partial)[(ulong)frag + (ulong)c * frags];
				}
			}
			for(std::uint64_t loc = 0u; loc < count; ++loc) {
				const std::size_t m = (std::size_t)(begin + loc);
				const Marker& marker = markers_[m];
				const float w = values[(std::size_t)(4u * count + loc)];
				const float inv_flag = values[(std::size_t)(5u * count + loc)];
				if(inv_flag != 0.0f || !std::isfinite(w) || std::fabs(w - 1.0f) > partition_tolerance)
					throw std::runtime_error("SurfaceIBM interpolation support is incomplete or non-finite.");
				const float inv = 1.0f / w;
				const float ux = values[(std::size_t)loc] * inv;
				const float uy = values[(std::size_t)(count + loc)] * inv;
				const float uz = values[(std::size_t)(2u * count + loc)] * inv;
				const float rho = values[(std::size_t)(3u * count + loc)] * inv;
				if(!(rho > minimum_density) || !std::isfinite(rho))
					throw std::runtime_error("SurfaceIBM interpolated non-positive density.");
				const float rx = marker.wall_velocity_lu.x - ux;
				const float ry = marker.wall_velocity_lu.y - uy;
				const float rz = marker.wall_velocity_lu.z - uz;
				const float slip = std::sqrt(rx * rx + ry * ry + rz * rz);
				if(!std::isfinite(slip)) throw std::runtime_error("SurfaceIBM marker slip became non-finite.");
				meas.max_slip = std::max(meas.max_slip, slip);
				const double vol = (double)marker.area_lu2 * (double)config_.support_thickness_lu;
				meas.weighted_slip_squared += vol * (double)slip * (double)slip;
				meas.volume += vol;
				if(update_marker_force) {
					const float factor = 2.0f * rho * config_.relaxation / marker_coupling_[m];
					const float3 delta(factor * rx, factor * ry, factor * rz);
					marker_force_delta_[m] = delta;
					marker_force_density_[m] += delta;
					if(!finite3(marker_force_density_[m]))
						throw std::runtime_error("SurfaceIBM marker force became non-finite.");
				}
			}
		}
		return meas;
	}

	Measurement measure(const bool update_marker_force) {
		for(const auto& state : domains_) {
			if(state->fragment_count() == 0ull) continue;
			state->interpolate_partial.enqueue_run();
			state->partial->enqueue_read_from_device();
		}
		for(const auto& state : domains_) state->domain->finish_queue();
		return reduce_partials(update_marker_force);
	}

	Measurement run_device_iterations(unsigned& applied_iterations) {
		DomainState& state = *domains_.front();
		state.enqueue_device_iterations(config_.forcing_iterations);
		state.domain->finish_queue();
		const float max_slip = (*state.metrics)[0];
		const float weighted = (*state.metrics)[1];
		const float volume = (*state.metrics)[2];
		const float invalid = (*state.metrics)[3];
		if(invalid != 0.0f || !std::isfinite(max_slip) || !std::isfinite(weighted) ||
		   weighted < 0.0f || !std::isfinite(volume) || !(volume > 0.0f)) {
			throw std::runtime_error("SurfaceIBM device-resident interpolation produced an invalid sample.");
		}
		device_reaction_force_ = float3((*state.reaction)[0], (*state.reaction)[1], (*state.reaction)[2]);
		device_reaction_torque_ = float3((*state.reaction)[3], (*state.reaction)[4], (*state.reaction)[5]);
		applied_iterations = (*state.iteration_control)[1];
		if((*state.iteration_control)[2] != 0u)
			throw std::runtime_error("SurfaceIBM device-resident force update became non-finite.");
		Measurement meas;
		meas.max_slip = max_slip;
		meas.weighted_slip_squared = (double)weighted;
		meas.volume = (double)volume;
		return meas;
	}

	void spread_marker_force_delta() {
		for(const auto& state : domains_) {
			const ulong frags = state->fragment_count();
			if(frags == 0ull) continue;
			for(ulong f = 0ull; f < frags; ++f) {
				const std::size_t m = (std::size_t)state->marker_indices[(std::size_t)f];
				const float vol = markers_[m].area_lu2 * config_.support_thickness_lu;
				const float3 force = marker_force_delta_[m];
				(*state->fragment_force)[f] = vol * force.x;
				(*state->fragment_force)[frags + f] = vol * force.y;
				(*state->fragment_force)[2ull * frags + f] = vol * force.z;
			}
			state->fragment_force->enqueue_write_to_device();
			state->spread.enqueue_run();
		}
		for(const auto& state : domains_) state->enqueue_apply_force_delta();
	}

	void finalize_statistics(const Measurement& meas, const unsigned iterations) {
		double fx = (double)device_reaction_force_.x, fy = (double)device_reaction_force_.y, fz = (double)device_reaction_force_.z;
		double tx = (double)device_reaction_torque_.x, ty = (double)device_reaction_torque_.y, tz = (double)device_reaction_torque_.z;
		if(!device_direct_ && !multi_gpu_wm_device_) {
			fx = fy = fz = tx = ty = tz = 0.0;
			for(std::size_t i = 0u; i < markers_.size(); ++i) {
				const Marker& m = markers_[i];
				const double vol = (double)m.area_lu2 * (double)config_.support_thickness_lu;
				const double rxn = -vol * (double)marker_force_density_[i].x;
				const double ryn = -vol * (double)marker_force_density_[i].y;
				const double rzn = -vol * (double)marker_force_density_[i].z;
				fx += rxn; fy += ryn; fz += rzn;
				tx += (double)m.position_lu.y * rzn - (double)m.position_lu.z * ryn;
				ty += (double)m.position_lu.z * rxn - (double)m.position_lu.x * rzn;
				tz += (double)m.position_lu.x * ryn - (double)m.position_lu.y * rxn;
			}
		}
		statistics_.valid = true;
		statistics_.iterations = iterations;
		statistics_.converged = meas.max_slip <= config_.residual_tolerance;
		if(!statistics_.converged) ++statistics_.nonconverged_steps;
		statistics_.max_slip_lu = meas.max_slip;
		statistics_.peak_max_slip_lu = std::max(statistics_.peak_max_slip_lu, meas.max_slip);
		statistics_.rms_slip_lu = meas.volume > 0.0 ? (float)std::sqrt(meas.weighted_slip_squared / meas.volume) : 0.0f;
		statistics_.reaction_force_lu = float3((float)fx, (float)fy, (float)fz);
		statistics_.reaction_torque_lu = float3((float)tx, (float)ty, (float)tz);
		if(!statistics_.converged && iterations >= config_.forcing_iterations && !nonconvergence_warned_) {
			print_warning("SurfaceIBM reached its forcing-iteration limit without meeting residual tolerance (max slip=" +
				to_string(statistics_.max_slip_lu, 6u) + ", tolerance=" + to_string(config_.residual_tolerance, 6u) + ").");
			nonconvergence_warned_ = true;
		}
	}

public:
	Impl(LBM& solver, const std::vector<Marker>& markers, const Config& config)
		: solver_(solver), config_(config), markers_(markers) {
		std::sort(markers_.begin(), markers_.end(),
			[](const Marker& a, const Marker& b) { return a.global_id < b.global_id; });
		validate_markers();
		if(solver_.get_D() > 0u) {
			wm_lattice_ = solver_.lbm_domain[0]->wall_model();
			wall_model_ = wm_lattice_.enabled && wm_lattice_.ibm;
		}
		statistics_.wall_model = wall_model_;
		marker_force_density_.assign(markers_.size(), float3(0.0f));
		marker_force_delta_.assign(markers_.size(), float3(0.0f));
		reduction_values_.resize(6u * std::min<std::size_t>(markers_.size(), (std::size_t)reduction_marker_chunk));
		statistics_.markers = (std::uint64_t)markers_.size();
		build_domain_fragments();
		build_marker_coupling();
		enable_device_direct_path();
		if(wall_model_) {
			statistics_.wall_model_core_cells = mark_core_cells();
			mark_wall_model_faces();
			if(!device_direct_) enable_multi_gpu_wall_model_path();
		} else {
			statistics_.cleared_solid_cells = clear_marker_support_solids();
		}
		if(device_direct_) std::vector<Marker>().swap(markers_);
	}

	void prepare_step() {
		if(!device_direct_ && !multi_gpu_wm_device_) {
			std::fill(marker_force_density_.begin(), marker_force_density_.end(), float3(0.0f));
			std::fill(marker_force_delta_.begin(), marker_force_delta_.end(), float3(0.0f));
		}
		for(const auto& state : domains_) state->enqueue_reset_force();
		if(device_direct_ && !wall_model_) domains_.front()->enqueue_begin_device_direct_step();
		for(const auto& state : domains_) {
			if(state->active_cell_count() == 0ull) continue;
			state->domain->enqueue_ibm_base_predictor(*state->active_cells, state->active_cell_count());
		}
		if(wall_model_) {
			if(device_direct_) {
				DomainState& state = *domains_.front();
				state.enqueue_device_wall_model_step();
				state.domain->finish_queue();
				device_reaction_force_ = float3((*state.reaction)[0], (*state.reaction)[1], (*state.reaction)[2]);
				device_reaction_torque_ = float3((*state.reaction)[3], (*state.reaction)[4], (*state.reaction)[5]);
				if(!finite3(device_reaction_force_) || !finite3(device_reaction_torque_))
					throw std::runtime_error("SurfaceIBM wall-model reaction became non-finite.");
			} else {
				apply_wall_model_multi_gpu_device();
			}
			finalize_statistics(Measurement{}, 0u);
			return;
		}
		if(device_direct_) {
			unsigned applied = 0u;
			const Measurement final_m = run_device_iterations(applied);
			finalize_statistics(final_m, applied);
			return;
		}
		unsigned applied = 0u;
		Measurement final_m;
		bool have_final = false;
		for(unsigned it = 0u; it < config_.forcing_iterations; ++it) {
			measure(true);
			spread_marker_force_delta();
			++applied;
			final_m = measure(false);
			have_final = true;
			if(final_m.max_slip <= config_.residual_tolerance) break;
		}
		if(!have_final) final_m = measure(false);
		finalize_statistics(final_m, applied);
	}

	Statistics statistics() const { return statistics_; }
};

Runtime::Runtime(LBM& solver, const std::vector<Marker>& markers, const Config& config)
	: impl_(std::make_unique<Impl>(solver, markers, config)) {}

Runtime::~Runtime() = default;
void Runtime::prepare_step() { impl_->prepare_step(); }
Statistics Runtime::statistics() const { return impl_->statistics(); }

void attach(LBM& solver, const std::vector<Marker>& markers) {
	const Config config = get_config();
	verify_attach_preflight(config, markers, solver.initialized() || solver.ever_initialized(),
		solver.has_immersed_forcing(), solver.has_ibm_storage());
	solver.attach_immersed_forcing(std::make_unique<Runtime>(solver, markers, config));
}

Statistics statistics(const LBM& solver) {
	const Runtime* const rt = dynamic_cast<const Runtime*>(solver.immersed_forcing());
	return rt != nullptr ? rt->statistics() : Statistics{};
}

} // namespace luw::surface_ibm
