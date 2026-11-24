#include "lbm.hpp"
#include "luw/opencl_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace {

constexpr uint kSgsBuckets = 1024u;

bool device_statistics_vetoed() {
	const char* const value = std::getenv("CULBM_DEVICE_STATISTICS");
	if(value == nullptr) return false;
	for(const char* off : {"0", "off", "OFF", "false", "FALSE"}) {
		if(std::strcmp(value, off) == 0) return true;
	}
	return false;
}

bool device_has_optional_room(const Device& dev, const ulong needed_bytes, const uint later_mib) {
	const ulong total_mib = (ulong)dev.info.memory;
	const ulong used_mib = (ulong)dev.info.memory_used;
	const ulong needed_mib = (needed_bytes + 1048575ull) / 1048576ull;
	const ulong reserve_mib = max(256ull, total_mib / 16ull);
	return used_mib + needed_mib + (ulong)later_mib + reserve_mib <= total_mib;
}

struct Box3 {
	float lo[3];
	float hi[3];
};

Box3 triangle_box(const float3& a, const float3& b, const float3& c) {
	return Box3{
		{fmin(fmin(a.x, b.x), c.x), fmin(fmin(a.y, b.y), c.y), fmin(fmin(a.z, b.z), c.z)},
		{fmax(fmax(a.x, b.x), c.x), fmax(fmax(a.y, b.y), c.y), fmax(fmax(a.z, b.z), c.z)}
	};
}

bool rays_may_hit(const Box3& tri, const Box3& reg, const uint axis) {
	constexpr float margin = 1.0f, slack = 1.0e-4f;
	const uint across[2] = {axis == 0u ? 1u : 0u, axis == 2u ? 1u : 2u};
	for(const uint a : across) {
		if(!(tri.hi[a] >= reg.lo[a] - margin - slack && tri.lo[a] <= reg.hi[a] + margin + slack)) return false;
	}
	return true;
}

uint choose_voxelization_axis(const Mesh& mesh, const uchar flag, const float3& rotational_velocity) {
	if(flag == TYPE_S) return 2u; // deterministic z-axis ray cast for solids (matches CULBM)
	float score[3];
	bool smallest = true;
	if(length(rotational_velocity) == 0.0f) {
		const float wx = (mesh.pmax.x + 2.0f) - (mesh.pmin.x - 2.0f);
		const float wy = (mesh.pmax.y + 2.0f) - (mesh.pmin.y - 2.0f);
		const float wz = (mesh.pmax.z + 2.0f) - (mesh.pmin.z - 2.0f);
		score[0] = wy * wz;
		score[1] = wz * wx;
		score[2] = wx * wy;
	} else {
		score[0] = fabsf(rotational_velocity.x);
		score[1] = fabsf(rotational_velocity.y);
		score[2] = fabsf(rotational_velocity.z);
		smallest = false;
	}
	uint best = 0u;
	for(uint a = 1u; a < 3u; ++a) {
		if(smallest ? (score[a] < score[best]) : (score[a] > score[best])) best = a;
	}
	return best;
}

void report_wall_model(const Wall_Model_Lattice& wm) {
	if(!wm.enabled) return;
	const string ground = wm.smooth_h ? string("smooth") : to_string(wm.cd_h, 6u);
	const string building = wm.smooth_v ? string("smooth") : to_string(wm.cd_v, 6u);
	const string layer = wm.sgs ? to_string((uint)wm.sgs_layers) + " row(s)" : string("off");
	const string surfaces = !wm.ground_only ? string()
		: wm.ibm ? string(", SurfaceIBM surfaces and voxel walls")
		         : string(", voxel walls only (SurfaceIBM surfaces no-slip)");
	print_info("Wall model: dx=" + to_string(wm.cell_size_m, 4u) + " m, Cd ground=" + ground +
	           ", Cd building=" + building + ", SGS layer=" + layer + surfaces);
}

} // namespace

uint bytes_per_cell_host() {
	return luw::cell_cost(luw::FeatureSet::current()).host;
}

uint bytes_per_cell_device() {
	return luw::cell_cost(luw::FeatureSet::current()).device;
}

uint bandwidth_bytes_per_cell_device() {
	return luw::cell_cost(luw::FeatureSet::current()).bandwidth;
}

uint3 resolution(const float3 box_aspect_ratio, const uint memory) {
	const float memory_required = (box_aspect_ratio.x * box_aspect_ratio.y * box_aspect_ratio.z)
		* (float)bytes_per_cell_device() / 1048576.0f;
	const float scaling = cbrt((float)memory / memory_required);
	return uint3(to_uint(scaling * box_aspect_ratio.x),
	             to_uint(scaling * box_aspect_ratio.y),
	             to_uint(scaling * box_aspect_ratio.z));
}

// =============================================================================
// LBM_Domain
// =============================================================================

LBM_Domain::LBM_Domain(const Device_Info& device_info, const uint Nx, const uint Ny, const uint Nz,
                       const uint Dx, const uint Dy, const uint Dz, const int Ox, const int Oy, const int Oz,
                       const float nu, const float fx, const float fy, const float fz,
                       const float sigma, const float alpha, const float beta,
                       const luw::FeatureSet& features, const bool verbose, const bool free_slip_boundaries)
	: Nx(Nx), Ny(Ny), Nz(Nz), Dx(Dx), Dy(Dy), Dz(Dz), Ox(Ox), Oy(Oy), Oz(Oz),
	  GNx((Nx - 2u * (uint)(Dx > 1u)) * Dx),
	  GNy((Ny - 2u * (uint)(Dy > 1u)) * Dy),
	  GNz((Nz - 2u * (uint)(Dz > 1u)) * Dz),
	  nu(nu), fx(fx), fy(fy), fz(fz), sigma(sigma), alpha(alpha), beta(beta),
	  free_slip_boundaries_(free_slip_boundaries), features_(features) {
	string opencl_code = device_defines()
		+ "\n" + luw::opencl_c_luw_lbm_kernels()
		+ "\n" + luw::opencl_c_luw_runtime_kernels();
	if(features_.surface_ibm.enabled) {
		opencl_code += "\n" + luw::opencl_c_luw_surface_ibm_kernels();
	}
	this->device = Device(device_info, opencl_code, verbose);
	if(verbose) print_info("Allocating memory. This may take a few seconds.");
	allocate(device);
}

string LBM_Domain::device_defines() const {
	luw::DomainDeviceConfig cfg;
	cfg.Nx = Nx; cfg.Ny = Ny; cfg.Nz = Nz;
	cfg.Dx = Dx; cfg.Dy = Dy; cfg.Dz = Dz;
	cfg.Ox = Ox; cfg.Oy = Oy; cfg.Oz = Oz;
	cfg.GNx = GNx; cfg.GNy = GNy; cfg.GNz = GNz;
	cfg.nu = nu; cfg.alpha = alpha; cfg.beta = beta; cfg.T_ref = T_avg;
	cfg.free_slip_boundaries = free_slip_boundaries_;
	cfg.features = features_;
	return luw::build_device_defines(cfg);
}

void LBM_Domain::allocate(Device& dev) {
	const ulong N = get_N();
	fi = Memory<uchar>(dev, N, features_.velocity_set * features_.ddf_bytes, false);
	rho = Memory<float>(dev, N, 1u, true, true, 1.0f);
	u = Memory<float>(dev, N, 3u);
	flags = Memory<uchar>(dev, N);
	F = Memory<float>(dev, N, 3u, false, true, 0.0f);
	F.enqueue_zero_device();

	if(features_.temperature_enabled) {
		gi = Memory<uchar>(dev, N, features_.temperature_set * features_.ddf_bytes, false);
		T = Memory<float>(dev, N, 1u, true, true, 1.0f);
	}
	if(features_.surface_ibm.enabled) {
		F_ibm = Memory<float>(dev, N, 3u, false, true, 0.0f);
		F_ibm.enqueue_zero_device();
		surface_ibm_active = Memory<uchar>(dev, N, 1u, false, true, (uchar)0u);
		surface_ibm_active.enqueue_zero_device();
	}
	if(features_.wall_model.sgs) {
		wall_model_surface = Memory<ushort>(dev, (ulong)Nx * (ulong)Ny, 1u, true, true, (ushort)0xFFFFu);
	}
	if(features_.subgrid.enabled) {
		sgs_bucket_sum_ = Memory<float>(dev, 2u * kSgsBuckets, 1u, true, true, 0.0f);
		sgs_bucket_max_ = Memory<float>(dev, 2u * kSgsBuckets, 1u, true, true, 0.0f);
		sgs_bucket_count_ = Memory<uint>(dev, kSgsBuckets, 1u, true, true, 0u);
	}
	if(buffer_nudging_active) {
		const uint count = (uint)max(0, buffer_n_cells) + 1u;
		buffer_rate_ = Memory<float>(dev, count, 1u, true, true, 0.0f);
		for(uint d = 0u; d < count; ++d) {
			const float xi = buffer_n_cells > 0 ? (1.0f - (float)d / (float)buffer_n_cells) : 1.0f;
			const float w = std::sin(1.5707963267948966f * xi);
			buffer_rate_[d] = w * w * buffer_inv_tau_lbmu;
		}
		buffer_rate_.write_to_device();
	}
	if(top_sponge_active) {
		const uint count = (uint)max(1, sponge_n_cells);
		sponge_rate_ = Memory<float>(dev, count, 1u, true, true, 0.0f);
		for(uint d = 0u; d < count; ++d) {
			const float xi = count > 1u ? (1.0f - (float)d / (float)(count - 1u)) : 1.0f;
			const float s = std::sin(1.5707963267948966f * xi);
			sponge_rate_[d] = sponge_inv_tau_lbmu * s * s;
		}
		sponge_rate_.write_to_device();
	}

	const ulong t0 = get_t();
	kernel_initialize = Kernel(dev, N, "initialize", fi, rho, u, flags, fx, fy, fz, omega_x, omega_y, omega_z);
	if(features_.temperature_enabled) kernel_initialize.add_parameters(gx, gy, gz);
	kernel_initialize.add_parameters(F);
	init_force_flag_slot_ = kernel_initialize.get_number_of_parameters();
	kernel_initialize.add_parameters((uint)0u);
	if(features_.temperature_enabled) kernel_initialize.add_parameters(gi, T);

	kernel_stream_collide = Kernel(dev, N, "stream_collide", fi, rho, u, flags, t0, fx, fy, fz, omega_x, omega_y, omega_z);
	if(features_.temperature_enabled) kernel_stream_collide.add_parameters(gx, gy, gz);
	kernel_stream_collide.add_parameters(F);
	stream_force_flag_slot_ = kernel_stream_collide.get_number_of_parameters();
	kernel_stream_collide.add_parameters((uint)0u);
	stream_write_flag_slot_ = kernel_stream_collide.get_number_of_parameters();
	kernel_stream_collide.add_parameters((uint)1u);
	if(features_.temperature_enabled) kernel_stream_collide.add_parameters(gi, T);
	if(features_.surface_ibm.enabled) kernel_stream_collide.add_parameters(F_ibm, surface_ibm_active);
	if(features_.wall_model.sgs) kernel_stream_collide.add_parameters(wall_model_surface);
	if(buffer_nudging_active) kernel_stream_collide.add_parameters(buffer_rate_);
	if(top_sponge_active) kernel_stream_collide.add_parameters(sponge_rate_);

	kernel_update_fields = Kernel(dev, N, "update_fields", fi, rho, u, flags, t0, fx, fy, fz, omega_x, omega_y, omega_z);
	if(features_.temperature_enabled) kernel_update_fields.add_parameters(gx, gy, gz);
	kernel_update_fields.add_parameters(F);
	update_force_flag_slot_ = kernel_update_fields.get_number_of_parameters();
	kernel_update_fields.add_parameters((uint)0u);
	if(features_.temperature_enabled) kernel_update_fields.add_parameters(gi, T);
	if(features_.subgrid.enabled) {
		update_write_slot_ = kernel_update_fields.get_number_of_parameters();
		kernel_update_fields.add_parameters((uint)1u);
		update_sample_slot_ = kernel_update_fields.get_number_of_parameters();
		kernel_update_fields.add_parameters((uint)0u, sgs_bucket_sum_, sgs_bucket_max_, sgs_bucket_count_);
	}
	if(features_.surface_ibm.enabled) {
		kernel_update_fields.add_parameters(F_ibm);
		update_ibm_support_slot_ = kernel_update_fields.get_number_of_parameters();
		kernel_update_fields.add_parameters(F_ibm, (ulong)0ull, (uint)0u);
	}
	if(features_.wall_model.sgs) kernel_update_fields.add_parameters(wall_model_surface);
	if(features_.wall_model.ibm && features_.surface_ibm.enabled) kernel_update_fields.add_parameters(surface_ibm_active);
	if(buffer_nudging_active) kernel_update_fields.add_parameters(buffer_rate_);
	if(top_sponge_active) kernel_update_fields.add_parameters(sponge_rate_);

	if(features_.temperature_enabled) {
		kernel_temperature_outlet = Kernel(dev, (ulong)Ny * (ulong)Nz, "update_temperature_outlet", gi, T, flags, t0, temperature_outlet_face);
		kernel_free_slip = Kernel(dev, N, "luw_update_free_slip_boundaries", rho, u, T, flags, (uint)0u);
	}

	if(get_D() > 1u) allocate_transfer(dev);
}

void LBM_Domain::ensure_force_host() {
	if(!F.has_host_buffer()) F.add_host_buffer(false);
}

void LBM_Domain::enqueue_initialize() {
	const uint rf = F.has_host_buffer() ? 1u : 0u;
	if(features_.temperature_enabled) {
		kernel_initialize.set_parameters(4u, fx, fy, fz, omega_x, omega_y, omega_z, gx, gy, gz);
	} else {
		kernel_initialize.set_parameters(4u, fx, fy, fz, omega_x, omega_y, omega_z);
	}
	kernel_initialize.set_parameters(init_force_flag_slot_, rf).enqueue_run();
}

void LBM_Domain::enqueue_stream_collide() {
	const uint rf = F.has_host_buffer() ? 1u : 0u;
	const uint wm = step_writes_macros_ ? 1u : 0u;
	const ulong step = get_t();
	if(features_.temperature_enabled) {
		kernel_stream_collide.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z, gx, gy, gz);
	} else {
		kernel_stream_collide.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z);
	}
	kernel_stream_collide.set_parameters(stream_force_flag_slot_, rf, wm).enqueue_run();
	last_step_wrote_macros_ = step_writes_macros_;
}

void LBM_Domain::enqueue_update_fields() {
	const ulong step = get_t();
	if(step == t_last_update_fields) return;
	enqueue_temperature_outlet();
	const uint rf = F.has_host_buffer() ? 1u : 0u;
	if(features_.temperature_enabled) {
		kernel_update_fields.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z, gx, gy, gz);
	} else {
		kernel_update_fields.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z);
	}
	kernel_update_fields.set_parameters(update_force_flag_slot_, rf);
	if(features_.subgrid.enabled) {
		kernel_update_fields.set_parameters(update_write_slot_, (uint)1u, (uint)0u);
	}
	if(features_.surface_ibm.enabled) {
		kernel_update_fields.set_ranges(get_N()).set_parameters(update_ibm_support_slot_ + 1u, (ulong)0ull, (uint)0u);
	}
	kernel_update_fields.enqueue_run();
	t_last_update_fields = step;
}

void LBM_Domain::enqueue_temperature_outlet() {
	if(!features_.temperature_enabled || temperature_outlet_face == 0) return;
	const bool x_normal = temperature_outlet_face <= (int)Temperature_Outlet_Face::East;
	const ulong face_cells = x_normal ? (ulong)Ny * (ulong)Nz : (ulong)Nz * (ulong)Nx;
	kernel_temperature_outlet.set_ranges(face_cells).set_parameters(3u, get_t(), temperature_outlet_face).enqueue_run();
}

void LBM_Domain::enqueue_free_slip(const uint face_mask) {
	if(!features_.temperature_enabled || face_mask == 0u) return;
	kernel_free_slip.set_parameters(4u, face_mask).enqueue_run();
}

void LBM_Domain::enqueue_ibm_base_predictor(const Memory<ulong>& support_cells, const ulong count) {
	if(!features_.surface_ibm.enabled || count == 0ull) return;
	const ulong step = get_t();
	const uint rf = F.has_host_buffer() ? 1u : 0u;
	if(features_.temperature_enabled) {
		kernel_update_fields.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z, gx, gy, gz);
	} else {
		kernel_update_fields.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z);
	}
	kernel_update_fields.set_parameters(update_force_flag_slot_, rf);
	if(features_.subgrid.enabled) {
		kernel_update_fields.set_parameters(update_write_slot_, (uint)1u, (uint)0u);
	}
	kernel_update_fields.set_ranges(count).set_parameters(update_ibm_support_slot_, support_cells, count, (uint)1u).enqueue_run();
}

void LBM_Domain::start_subgrid_sample() {
	if(!features_.subgrid.enabled) return;
	sgs_bucket_sum_.enqueue_zero_device();
	sgs_bucket_max_.enqueue_zero_device();
	sgs_bucket_count_.enqueue_zero_device();
	const ulong step = get_t();
	const uint rf = F.has_host_buffer() ? 1u : 0u;
	if(features_.temperature_enabled) {
		kernel_update_fields.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z, gx, gy, gz);
	} else {
		kernel_update_fields.set_parameters(4u, step, fx, fy, fz, omega_x, omega_y, omega_z);
	}
	kernel_update_fields.set_parameters(update_force_flag_slot_, rf);
	kernel_update_fields.set_parameters(update_write_slot_, (uint)0u, (uint)1u);
	if(features_.surface_ibm.enabled) {
		kernel_update_fields.set_ranges(get_N()).set_parameters(update_ibm_support_slot_ + 1u, (ulong)0ull, (uint)0u);
	}
	kernel_update_fields.enqueue_run();
	sgs_bucket_sum_.enqueue_read_from_device();
	sgs_bucket_max_.enqueue_read_from_device();
	sgs_bucket_count_.enqueue_read_from_device();
}

Subgrid_Statistics LBM_Domain::finish_subgrid_sample() {
	Subgrid_Statistics s;
	if(!features_.subgrid.enabled) return s;
	finish_queue();
	double sum_nu = 0.0, sum_rnu = 0.0;
	float max_nu = 0.0f, max_rnu = 0.0f;
	std::uint64_t total_count = 0u;
	for(uint b = 0u; b < kSgsBuckets; ++b) {
		sum_nu += (double)sgs_bucket_sum_[b];
		sum_rnu += (double)sgs_bucket_sum_[kSgsBuckets + b];
		max_nu = fmax(max_nu, sgs_bucket_max_[b]);
		max_rnu = fmax(max_rnu, sgs_bucket_max_[kSgsBuckets + b]);
		total_count += (std::uint64_t)sgs_bucket_count_[b];
	}
	s.count = total_count;
	s.valid = total_count > 0u;
	if(!s.valid) return s;
	s.mean_nu_t = sum_nu / (double)total_count;
	s.max_nu_t = max_nu;
	s.mean_rho_nu_t = sum_rnu / (double)total_count;
	s.max_rho_nu_t = max_rnu;
	return s;
}

bool LBM_Domain::enable_statistics(const bool include_temperature, const uint later_mib) {
	disable_statistics();
	const bool with_T = include_temperature && features_.temperature_enabled;
	const ulong N = get_N();
	const ulong bytes = N * (ulong)(7u + (with_T ? 1u : 0u)) * sizeof(float);
	if(!device_has_optional_room(device, bytes, later_mib)) return false;
	statistics_.mean_u = Memory<float>(device, N, 3u, false, true, 0.0f);
	statistics_.mean_rho = Memory<float>(device, N, 1u, false, true, 0.0f);
	statistics_.m2_u = Memory<float>(device, N, 3u, false, true, 0.0f);
	statistics_.mean_u.enqueue_zero_device();
	statistics_.mean_rho.enqueue_zero_device();
	statistics_.m2_u.enqueue_zero_device();
	statistics_.temperature = with_T;
	if(features_.temperature_enabled) {
		if(with_T) {
			statistics_.mean_T = Memory<float>(device, N, 1u, false, true, 0.0f);
			statistics_.mean_T.enqueue_zero_device();
		} else {
			statistics_.mean_T = Memory<float>(device, 1ull, 1u, false, true, 0.0f);
		}
		statistics_.accumulate = Kernel(device, N, "luw_accumulate_statistics",
			rho, u, T, statistics_.mean_u, statistics_.mean_rho, statistics_.m2_u,
			statistics_.mean_T, (uint)(with_T ? 1u : 0u), 0.0f);
		statistics_.inv_slot = 8u;
	} else {
		statistics_.accumulate = Kernel(device, N, "luw_accumulate_statistics",
			rho, u, statistics_.mean_u, statistics_.mean_rho, statistics_.m2_u, 0.0f);
		statistics_.inv_slot = 5u;
	}
	statistics_.active = true;
	return true;
}

void LBM_Domain::disable_statistics() {
	statistics_.active = false;
	statistics_.temperature = false;
	statistics_.accumulate = Kernel();
	statistics_.mean_u = Memory<float>();
	statistics_.mean_rho = Memory<float>();
	statistics_.m2_u = Memory<float>();
	statistics_.mean_T = Memory<float>();
}

void LBM_Domain::reset_statistics() {
	if(!statistics_.active) return;
	statistics_.mean_u.enqueue_zero_device();
	statistics_.mean_rho.enqueue_zero_device();
	statistics_.m2_u.enqueue_zero_device();
	if(statistics_.temperature) statistics_.mean_T.enqueue_zero_device();
}

void LBM_Domain::sample_statistics(const float inverse_samples) {
	if(!statistics_.active) return;
	enqueue_update_fields();
	statistics_.accumulate.set_parameters(statistics_.inv_slot, inverse_samples).enqueue_run();
}

bool LBM_Domain::configure_probes(const vector<ulong>& local_cells, const vector<ulong>& slots, const uint later_mib) {
	disable_probes();
	if(local_cells.empty()) return true;
	const ulong count = (ulong)local_cells.size();
	const ulong bytes = count * (sizeof(ulong) + 3u * sizeof(float));
	if(!device_has_optional_room(device, bytes, later_mib)) return false;
	probes_.cells = Memory<ulong>(device, count);
	std::copy(local_cells.begin(), local_cells.end(), probes_.cells.data());
	probes_.cells.write_to_device();
	probes_.velocity = Memory<float>(device, count, 3u, true, true, 0.0f);
	probes_.slots = slots;
	probes_.gather = Kernel(device, count, "luw_gather_probe_velocity", u, probes_.cells, probes_.velocity, count);
	return true;
}

void LBM_Domain::disable_probes() {
	probes_.gather = Kernel();
	probes_.cells = Memory<ulong>();
	probes_.velocity = Memory<float>();
	probes_.slots.clear();
}

void LBM_Domain::sample_probes() {
	if(probes_.slots.empty()) return;
	enqueue_update_fields();
	probes_.gather.enqueue_run();
}

void LBM_Domain::increment_time_step(const uint steps) {
	const ulong now = t.fetch_add((ulong)steps, std::memory_order_acq_rel) + (ulong)steps;
#ifdef UPDATE_FIELDS
	if(last_step_wrote_macros_) t_last_update_fields = now;
#else
	(void)now;
#endif
}

void LBM_Domain::reset_time_step() {
	t.store(0ull, std::memory_order_release);
#ifdef UPDATE_FIELDS
	t_last_update_fields = 0ull;
#endif
}

void LBM_Domain::finish_queue() {
	device.finish_queue();
}

void LBM_Domain::voxelize_mesh_on_device(const Mesh* mesh, const uchar flag,
                                         const float3& rotation_center,
                                         const float3& linear_velocity,
                                         const float3& rotational_velocity,
                                         const int forced_axis,
                                         const vector<uint>* subset) {
	const uint triangles = subset != nullptr ? (uint)subset->size() : mesh->triangle_number;
	if(triangles == 0u) return;
	const uint direction = forced_axis >= 0 && forced_axis <= 2 ? (uint)forced_axis
	                     : choose_voxelization_axis(*mesh, flag, rotational_velocity);

	vector<float3> picked[3];
	const float3* verts[3] = {mesh->p0, mesh->p1, mesh->p2};
	if(subset != nullptr) {
		const float3* src[3] = {mesh->p0, mesh->p1, mesh->p2};
		for(uint k = 0u; k < 3u; ++k) {
			picked[k].reserve(triangles);
			for(const uint tri : *subset) picked[k].push_back(src[k][tri]);
			verts[k] = picked[k].data();
		}
	}
	Memory<float3> p0(device, triangles, 1u, const_cast<float3*>(verts[0]));
	Memory<float3> p1(device, triangles, 1u, const_cast<float3*>(verts[1]));
	Memory<float3> p2(device, triangles, 1u, const_cast<float3*>(verts[2]));
	Memory<float> bbu(device, 16u);
	const float x0 = mesh->pmin.x - 2.0f, y0 = mesh->pmin.y - 2.0f, z0 = mesh->pmin.z - 2.0f;
	const float x1 = mesh->pmax.x + 2.0f, y1 = mesh->pmax.y + 2.0f, z1 = mesh->pmax.z + 2.0f;
	bbu[0] = as_float(triangles);
	bbu[1] = x0; bbu[2] = y0; bbu[3] = z0;
	bbu[4] = x1; bbu[5] = y1; bbu[6] = z1;
	bbu[7] = rotation_center.x; bbu[8] = rotation_center.y; bbu[9] = rotation_center.z;
	bbu[10] = linear_velocity.x; bbu[11] = linear_velocity.y; bbu[12] = linear_velocity.z;
	bbu[13] = rotational_velocity.x; bbu[14] = rotational_velocity.y; bbu[15] = rotational_velocity.z;
	p0.write_to_device(); p1.write_to_device(); p2.write_to_device(); bbu.write_to_device();

	bool launched_binned = false;
	if(triangles >= 2048u) {
		const uint axis_u = direction == 0u ? 1u : 0u;
		const uint axis_v = direction == 2u ? 1u : 2u;
		const uint ext_u = axis_u == 0u ? Nx : (axis_u == 1u ? Ny : Nz);
		const uint ext_v = axis_v == 0u ? Nx : (axis_v == 1u ? Ny : Nz);
		const int orig_u = axis_u == 0u ? Ox : (axis_u == 1u ? Oy : Oz);
		const int orig_v = axis_v == 0u ? Ox : (axis_v == 1u ? Oy : Oz);
		const auto coord = [](const float3& p, const uint a) { return a == 0u ? p.x : (a == 1u ? p.y : p.z); };
		struct TriSpan { int u0, u1, v0, v1; };
		vector<TriSpan> spans(triangles);
		parallel_for(triangles, [&](const uint i) {
			const float3 a = verts[0][i], b = verts[1][i], c = verts[2][i];
			const float lo_u = fmin(fmin(coord(a, axis_u), coord(b, axis_u)), coord(c, axis_u));
			const float hi_u = fmax(fmax(coord(a, axis_u), coord(b, axis_u)), coord(c, axis_u));
			const float lo_v = fmin(fmin(coord(a, axis_v), coord(b, axis_v)), coord(c, axis_v));
			const float hi_v = fmax(fmax(coord(a, axis_v), coord(b, axis_v)), coord(c, axis_v));
			spans[i] = TriSpan{
				max(0, (int)std::floor(lo_u - 1.0e-3f) - orig_u),
				min((int)ext_u - 1, (int)std::ceil(hi_u + 1.0e-3f) - orig_u),
				max(0, (int)std::floor(lo_v - 1.0e-3f) - orig_v),
				min((int)ext_v - 1, (int)std::ceil(hi_v + 1.0e-3f) - orig_v)
			};
		});
		const uint candidate_sizes[3] = {4u, 8u, 16u};
		for(const uint bin_size : candidate_sizes) {
			const uint nbins_u = (ext_u + bin_size - 1u) / bin_size;
			const uint nbins_v = (ext_v + bin_size - 1u) / bin_size;
			const ulong nbins = (ulong)nbins_u * (ulong)nbins_v;
			if(nbins == 0ull || nbins > 2097152ull) continue;
			vector<uint> offsets((size_t)(nbins + 1ull), 0u);
			ulong total_entries = 0ull;
			constexpr ulong max_entries = 67108864ull;
			for(uint i = 0u; i < triangles; ++i) {
				const TriSpan& sp = spans[i];
				if(sp.u0 > sp.u1 || sp.v0 > sp.v1) continue;
				const uint bu0 = (uint)sp.u0 / bin_size, bu1 = (uint)sp.u1 / bin_size;
				const uint bv0 = (uint)sp.v0 / bin_size, bv1 = (uint)sp.v1 / bin_size;
				total_entries += (ulong)(bu1 - bu0 + 1u) * (ulong)(bv1 - bv0 + 1u);
				if(total_entries > max_entries) break;
				for(uint bv = bv0; bv <= bv1; ++bv) {
					const ulong row = (ulong)bv * (ulong)nbins_u;
					for(uint bu = bu0; bu <= bu1; ++bu) ++offsets[(size_t)(row + bu + 1u)];
				}
			}
			if(total_entries > max_entries || total_entries > 0xFFFFFFFFull) continue;
			const ulong csr_bytes = ((nbins + 1ull) + max(total_entries, 1ull)) * sizeof(uint);
			if(!device_has_optional_room(device, csr_bytes, 0u)) continue;
			for(ulong b = 0ull; b < nbins; ++b) offsets[(size_t)(b + 1ull)] += offsets[(size_t)b];
			vector<uint> cursor(offsets.begin(), offsets.begin() + (std::ptrdiff_t)nbins);
			vector<uint> bin_tris((size_t)max(total_entries, 1ull), 0u);
			for(uint i = 0u; i < triangles; ++i) {
				const TriSpan& sp = spans[i];
				if(sp.u0 > sp.u1 || sp.v0 > sp.v1) continue;
				const uint bu0 = (uint)sp.u0 / bin_size, bu1 = (uint)sp.u1 / bin_size;
				const uint bv0 = (uint)sp.v0 / bin_size, bv1 = (uint)sp.v1 / bin_size;
				for(uint bv = bv0; bv <= bv1; ++bv) {
					const ulong row = (ulong)bv * (ulong)nbins_u;
					for(uint bu = bu0; bu <= bu1; ++bu) bin_tris[(size_t)(cursor[(size_t)(row + bu)]++)] = i;
				}
			}
			Memory<uint> d_offsets(device, nbins + 1ull, 1u, offsets.data());
			Memory<uint> d_tris(device, (ulong)bin_tris.size(), 1u, bin_tris.data());
			Kernel kv(device, get_area(direction), "voxelize_mesh_binned",
			          direction, fi, u, flags, get_t() + 1ull, flag, p0, p1, p2, bbu, bin_size, nbins_u, d_offsets, d_tris);
			kv.run();
			launched_binned = true;
			break;
		}
	}
	if(!launched_binned) {
		Kernel kv(device, get_area(direction), "voxelize_mesh",
		          direction, fi, u, flags, get_t() + 1ull, flag, p0, p1, p2, bbu);
		kv.run();
	}
}

void LBM_Domain::enqueue_unvoxelize_mesh_on_device(const Mesh* mesh, const uchar flag) {
	Kernel ku(device, get_N(), "unvoxelize_mesh", flags, flag,
	          mesh->pmin.x, mesh->pmin.y, mesh->pmin.z, mesh->pmax.x, mesh->pmax.y, mesh->pmax.z);
	ku.enqueue_run();
}

void LBM_Domain::enqueue_finalize_voxelize_and(const Mesh* mesh) {
	Kernel kf(device, get_N(), "finalize_voxelize_and", flags,
	          mesh->pmin.x, mesh->pmin.y, mesh->pmin.z, mesh->pmax.x, mesh->pmax.y, mesh->pmax.z);
	kf.enqueue_run();
}

void LBM_Domain::allocate_transfer(Device& dev) {
	ulong Amax = 0ull;
	if(Dx > 1u) Amax = max(Amax, (ulong)Ny * (ulong)Nz);
	if(Dy > 1u) Amax = max(Amax, (ulong)Nz * (ulong)Nx);
	if(Dz > 1u) Amax = max(Amax, (ulong)Nx * (ulong)Ny);
	const uint mom_bytes = features_.face_ddfs * features_.ddf_bytes;
	const uint temp_bytes = features_.temperature_enabled ? (features_.temperature_face_ddfs * features_.ddf_bytes) : 0u;
	const uint max_bpc = max(mom_bytes + temp_bytes, 17u);
	transfer_buffer_p = Memory<char>(dev, Amax, max_bpc, true, true, 0, false);
	transfer_buffer_m = Memory<char>(dev, Amax, max_bpc, true, true, 0, false);

	const ulong t0 = get_t();
	kernel_transfer[enum_transfer_field::fi][0] = Kernel(dev, 1u, "transfer_extract_fi", 0u, t0, transfer_buffer_p, transfer_buffer_m, fi);
	kernel_transfer[enum_transfer_field::fi][1] = Kernel(dev, 1u, "transfer__insert_fi", 0u, t0, transfer_buffer_p, transfer_buffer_m, fi);
	kernel_transfer[enum_transfer_field::rho_u_flags][0] = Kernel(dev, 1u, "transfer_extract_rho_u_flags", 0u, t0, transfer_buffer_p, transfer_buffer_m, rho, u, flags);
	kernel_transfer[enum_transfer_field::rho_u_flags][1] = Kernel(dev, 1u, "transfer__insert_rho_u_flags", 0u, t0, transfer_buffer_p, transfer_buffer_m, rho, u, flags);
	kernel_transfer[enum_transfer_field::flags][0] = Kernel(dev, 1u, "transfer_extract_flags", 0u, t0, transfer_buffer_p, transfer_buffer_m, flags);
	kernel_transfer[enum_transfer_field::flags][1] = Kernel(dev, 1u, "transfer__insert_flags", 0u, t0, transfer_buffer_p, transfer_buffer_m, flags);
	kernel_transfer[enum_transfer_field::F][0] = Kernel(dev, 1u, "transfer_extract_F", 0u, t0, transfer_buffer_p, transfer_buffer_m, F);
	kernel_transfer[enum_transfer_field::F][1] = Kernel(dev, 1u, "transfer__insert_F", 0u, t0, transfer_buffer_p, transfer_buffer_m, F);
	if(features_.temperature_enabled) {
		kernel_transfer[enum_transfer_field::gi][0] = Kernel(dev, 1u, "transfer_extract_gi", 0u, t0, transfer_buffer_p, transfer_buffer_m, gi);
		kernel_transfer[enum_transfer_field::gi][1] = Kernel(dev, 1u, "transfer__insert_gi", 0u, t0, transfer_buffer_p, transfer_buffer_m, gi);
		kernel_transfer[enum_transfer_field::T][0] = Kernel(dev, 1u, "transfer_extract_T", 0u, t0, transfer_buffer_p, transfer_buffer_m, T);
		kernel_transfer[enum_transfer_field::T][1] = Kernel(dev, 1u, "transfer__insert_T", 0u, t0, transfer_buffer_p, transfer_buffer_m, T);
		kernel_transfer[enum_transfer_field::fi_gi][0] = Kernel(dev, 1u, "transfer_extract_fi_gi", 0u, t0, transfer_buffer_p, transfer_buffer_m, fi, gi);
		kernel_transfer[enum_transfer_field::fi_gi][1] = Kernel(dev, 1u, "transfer__insert_fi_gi", 0u, t0, transfer_buffer_p, transfer_buffer_m, fi, gi);
	}
}

ulong LBM_Domain::get_area(const uint direction) const {
	const ulong A[3] = {(ulong)Ny * (ulong)Nz, (ulong)Nz * (ulong)Nx, (ulong)Nx * (ulong)Ny};
	return A[direction];
}

void LBM_Domain::enqueue_transfer_extract_field(Kernel& k, const uint direction, const uint bytes_per_cell) {
	const ulong area = get_area(direction);
	k.set_ranges(area).set_parameters(0u, direction, get_t()).enqueue_run();
	transfer_buffer_p.enqueue_read_from_device(0ull, area * (ulong)bytes_per_cell);
	transfer_buffer_m.enqueue_read_from_device(0ull, area * (ulong)bytes_per_cell);
}

void LBM_Domain::enqueue_transfer_insert_field(Kernel& k, const uint direction, const uint bytes_per_cell) {
	const ulong area = get_area(direction);
	k.set_ranges(area);
	transfer_buffer_p.enqueue_write_to_device(0ull, area * (ulong)bytes_per_cell);
	transfer_buffer_m.enqueue_write_to_device(0ull, area * (ulong)bytes_per_cell);
	k.set_parameters(0u, direction, get_t()).enqueue_run();
}

// =============================================================================
// Device Selection & LBM
// =============================================================================

vector<Device_Info> smart_device_selection(const uint D, const bool use_shared_contexts) {
	const vector<Device_Info>& devices = use_shared_contexts ? get_shared_devices() : get_devices();
	vector<Device_Info> device_infos(D);
	vector<vector<Device_Info>> groups;
	for(uint i = 0u; i < (uint)devices.size(); ++i) {
		bool found = false;
		for(auto& g : groups) {
			if(g[0].name == devices[i].name) {
				g.push_back(devices[i]);
				found = true;
				break;
			}
		}
		if(!found) groups.push_back({devices[i]});
	}
	float best_value = -1.0f;
	int best_j = -1;
	for(uint j = 0u; j < (uint)groups.size(); ++j) {
		if((uint)groups[j].size() >= D && groups[j][0].tflops > best_value) {
			best_value = groups[j][0].tflops;
			best_j = (int)j;
		}
	}
	if(best_j >= 0) {
		for(uint d = 0u; d < D; ++d) device_infos[d] = groups[(size_t)best_j][d];
	} else {
		print_warning("Not enough devices of the same type available. Using single fastest device for all domains.");
		const Device_Info fastest = select_device_with_most_flops(devices);
		for(uint d = 0u; d < D; ++d) device_infos[d] = fastest;
	}
	return device_infos;
}

LBM::LBM(const vector<Device_Info>& device_infos, const uint Nx, const uint Ny, const uint Nz,
         const uint Dx, const uint Dy, const uint Dz, const float nu,
         const float fx, const float fy, const float fz,
         const float sigma, const float alpha, const float beta,
         const bool verbose, const bool free_slip_boundaries) {
	construct(device_infos, Nx, Ny, Nz, Dx, Dy, Dz, nu, fx, fy, fz, sigma, alpha, beta, verbose, free_slip_boundaries);
}

LBM::LBM(const uint Nx, const uint Ny, const uint Nz, const uint Dx, const uint Dy, const uint Dz, const float nu,
         const float fx, const float fy, const float fz, const float sigma, const float alpha, const float beta,
         const uint /*particles_N*/, const float /*particles_rho*/) {
	const vector<Device_Info> device_infos = smart_device_selection(Dx * Dy * Dz, true);
	construct(device_infos, Nx, Ny, Nz, Dx, Dy, Dz, nu, fx, fy, fz, sigma, alpha, beta, true, false);
}

LBM::LBM(const uint Nx, const uint Ny, const uint Nz, const float nu,
         const float fx, const float fy, const float fz, const float sigma, const float alpha, const float beta,
         const uint particles_N, const float particles_rho)
	: LBM(Nx, Ny, Nz, 1u, 1u, 1u, nu, fx, fy, fz, sigma, alpha, beta, particles_N, particles_rho) {}

LBM::LBM(const uint3 N, const uint Dx, const uint Dy, const uint Dz, const float nu,
         const float fx, const float fy, const float fz, const float sigma, const float alpha, const float beta,
         const uint particles_N, const float particles_rho)
	: LBM(N.x, N.y, N.z, Dx, Dy, Dz, nu, fx, fy, fz, sigma, alpha, beta, particles_N, particles_rho) {}

LBM::LBM(const uint3 N, const float nu,
         const float fx, const float fy, const float fz, const float sigma, const float alpha, const float beta,
         const uint particles_N, const float particles_rho)
	: LBM(N.x, N.y, N.z, 1u, 1u, 1u, nu, fx, fy, fz, sigma, alpha, beta, particles_N, particles_rho) {}

void LBM::construct(const vector<Device_Info>& device_infos, const uint req_Nx, const uint req_Ny, const uint req_Nz,
                    const uint Dx, const uint Dy, const uint Dz, const float nu,
                    const float fx, const float fy, const float fz,
                    const float sigma, const float alpha, const float beta,
                    const bool verbose, const bool free_slip_boundaries) {
	const uint NDx = (req_Nx / Dx) * Dx;
	const uint NDy = (req_Ny / Dy) * Dy;
	const uint NDz = (req_Nz / Dz) * Dz;
	if(NDx != req_Nx || NDy != req_Ny || NDz != req_Nz) {
		print_warning("LBM grid (" + to_string(req_Nx) + "x" + to_string(req_Ny) + "x" + to_string(req_Nz) +
		              ") is not equally divisible in domains (" + to_string(Dx) + "x" + to_string(Dy) + "x" + to_string(Dz) +
		              "). Changing resolution to (" + to_string(NDx) + "x" + to_string(NDy) + "x" + to_string(NDz) + ").");
	}
	this->Nx = NDx; this->Ny = NDy; this->Nz = NDz;
	this->Dx = Dx; this->Dy = Dy; this->Dz = Dz;
	this->features_ = luw::FeatureSet::current();
	if(verbose) report_wall_model(features_.wall_model);
	const uint D = Dx * Dy * Dz;
	const uint Hx = Dx > 1u ? 1u : 0u, Hy = Dy > 1u ? 1u : 0u, Hz = Dz > 1u ? 1u : 0u;
	sanity_checks_constructor(device_infos, this->Nx, this->Ny, this->Nz, Dx, Dy, Dz, nu, fx, fy, fz, sigma, alpha, beta);

	lbm_domain = new LBM_Domain*[D];
	for(uint d = 0u; d < D; ++d) {
		const uint gx = (d % (Dx * Dy)) % Dx;
		const uint gy = (d % (Dx * Dy)) / Dx;
		const uint gz = d / (Dx * Dy);
		lbm_domain[d] = new LBM_Domain(
			device_infos[d],
			this->Nx / Dx + 2u * Hx, this->Ny / Dy + 2u * Hy, this->Nz / Dz + 2u * Hz,
			Dx, Dy, Dz,
			(int)(gx * (this->Nx / Dx)) - (int)Hx,
			(int)(gy * (this->Ny / Dy)) - (int)Hy,
			(int)(gz * (this->Nz / Dz)) - (int)Hz,
			nu, fx, fy, fz, sigma, alpha, beta, features_, verbose, free_slip_boundaries);
	}
	{
		Memory<float>** b = new Memory<float>*[D];
		for(uint d = 0u; d < D; ++d) b[d] = &(lbm_domain[d]->rho);
		rho = Memory_Container<float>(this, b, "rho");
	} {
		Memory<float>** b = new Memory<float>*[D];
		for(uint d = 0u; d < D; ++d) b[d] = &(lbm_domain[d]->u);
		u = Memory_Container<float>(this, b, "u");
	} {
		Memory<uchar>** b = new Memory<uchar>*[D];
		for(uint d = 0u; d < D; ++d) b[d] = &(lbm_domain[d]->flags);
		flags = Memory_Container<uchar>(this, b, "flags");
	} {
		Memory<float>** b = new Memory<float>*[D];
		for(uint d = 0u; d < D; ++d) b[d] = &(lbm_domain[d]->F);
		F = Memory_Container<float>(this, b, "F");
	}
	if(features_.temperature_enabled) {
		Memory<float>** b = new Memory<float>*[D];
		for(uint d = 0u; d < D; ++d) b[d] = &(lbm_domain[d]->T);
		T = Memory_Container<float>(this, b, "T");
	}
}

LBM::~LBM() {
	immersed_forcing_.reset();
	if(info.lbm == this) info.print_finalize();
	if(lbm_domain != nullptr) {
		for(uint d = 0u; d < get_D(); ++d) delete lbm_domain[d];
		delete[] lbm_domain;
		lbm_domain = nullptr;
	}
}

void LBM::sanity_checks_constructor(const vector<Device_Info>& device_infos, const uint Nx, const uint Ny, const uint Nz,
                                    const uint Dx, const uint Dy, const uint Dz, const float nu,
                                    const float /*fx*/, const float /*fy*/, const float /*fz*/,
                                    const float /*sigma*/, const float /*alpha*/, const float /*beta*/) {
	if((ulong)Nx * (ulong)Ny * (ulong)Nz == 0ull)
		print_error("Grid point number is 0: " + to_string(Nx) + "x" + to_string(Ny) + "x" + to_string(Nz) + " = 0.");
	if(Dx * Dy * Dz == 0u)
		print_error("You specified 0 LBM grid domains.");
	uint memory_available = max_uint;
	for(const Device_Info& di : device_infos) memory_available = min(memory_available, di.memory);
	const ulong plan_mib = (ulong)luw::lattice_vram_mib(Nx, Ny, Nz, Dx, Dy, Dz);
	if(plan_mib > (ulong)memory_available) {
		print_error("Grid resolution (" + to_string(Nx) + ", " + to_string(Ny) + ", " + to_string(Nz) +
		            ") requires ~" + to_string(plan_mib) + " MiB per GPU, exceeding " + to_string(memory_available) + " MiB available.");
	}
	if(!(nu > 0.0f) || !std::isfinite(nu)) print_error("Viscosity must be positive and finite.");
}

void LBM::sanity_checks_initialization() {
	uchar flags_used = 0u;
	bool eq_used = false;
	const uint threads = max(1u, (uint)thread::hardware_concurrency());
	vector<uchar> tf(threads, 0u);
	vector<char> teq(threads, 0);
	parallel_for(get_N(), threads, [&](const ulong n, const uint tid) {
		const uchar fn = flags[n];
		tf[tid] |= fn;
		if((fn & (TYPE_S | TYPE_E)) == TYPE_E) teq[tid] = 1;
	});
	for(uint tid = 0u; tid < threads; ++tid) {
		flags_used |= tf[tid];
		eq_used = eq_used || (teq[tid] != 0);
	}
	if(!features_.temperature_enabled && (flags_used & TYPE_T)) {
		print_error("Some cells have TYPE_T set, but the thermal lattice is disabled.");
	}
}

void LBM::build_wall_columns() {
	const slong nx = (slong)Nx, ny = (slong)Ny;
	const ulong nz = (ulong)Nz;
	const auto is_wall = [&](const ulong gx, const ulong gy, const ulong gz) {
		return (flags[gx + (gy + gz * (ulong)ny) * (ulong)nx] & (TYPE_S | TYPE_E | TYPE_X)) == TYPE_S;
	};
	for(uint d = 0u; d < get_D(); ++d) {
		LBM_Domain* dom = lbm_domain[d];
		if(!dom->wall_model().sgs) continue;
		Memory<ushort>& cols = dom->wall_model_surface;
		for(uint y = 0u; y < dom->get_Ny(); ++y) {
			for(uint x = 0u; x < dom->get_Nx(); ++x) {
				const ulong gx = (ulong)(((slong)x + (slong)dom->get_Ox() + nx) % nx);
				const ulong gy = (ulong)(((slong)y + (slong)dom->get_Oy() + ny) % ny);
				ushort surf = (ushort)0xFFFFu;
				if(is_wall(gx, gy, 0ull)) {
					ulong z = 1ull;
					while(z < nz && is_wall(gx, gy, z)) ++z;
					if(z < nz && z < 0xFFFFull) surf = (ushort)z;
				}
				cols[(ulong)x + (ulong)y * (ulong)dom->get_Nx()] = surf;
			}
		}
		cols.enqueue_write_to_device();
	}
}

void LBM::initialize() {
	if(has_ibm_storage() && !has_immersed_forcing()) {
		print_error("SurfaceIBM storage is enabled, but no immersed forcing runtime is attached.");
	}
	sanity_checks_initialization();
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->rho.enqueue_write_to_device();
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->u.enqueue_write_to_device();
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->flags.enqueue_write_to_device();
	build_wall_columns();
	for(uint d = 0u; d < get_D(); ++d) {
		if(lbm_domain[d]->F.has_host_buffer()) lbm_domain[d]->F.enqueue_write_to_device();
	}
	if(features_.temperature_enabled) {
		for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->T.enqueue_write_to_device();
	}
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->increment_time_step();
	communicate_rho_u_flags();
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_initialize();
	communicate_rho_u_flags();
	if(features_.temperature_enabled) communicate_T();
	communicate_fi_gi();
	synchronize();
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->reset_time_step();
	initialized_ = true;
	ever_initialized_ = true;
}

void LBM::do_time_step() {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_temperature_outlet();
	if(immersed_forcing_) immersed_forcing_->prepare_step();
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_stream_collide();
	communicate_fi_gi();
	if(get_D() == 1u) lbm_domain[0]->finish_queue();
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->increment_time_step();
}

void LBM::step() {
	do_time_step();
}

void LBM::run(const ulong steps, const ulong total_steps) {
	info.append(steps, total_steps, get_t());
	if(!initialized_) {
		initialize();
		info.print_initialize(this);
	}
	Clock clk;
	for(ulong i = 1ull; i <= steps; ++i) {
		clk.start();
		do_time_step();
		info.update(clk.stop());
	}
	if(get_D() > 1u) synchronize();
}

void LBM::update_fields() {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_update_fields();
	synchronize();
}

void LBM::reset() {
	initialized_ = false;
}

void LBM::synchronize() {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->finish_queue();
}

void LBM::publish_flags() {
	communicate_flags();
	synchronize();
}

void LBM::free_slip(const uint face_mask) {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_free_slip(face_mask);
}

void LBM::prepare_advection() {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_update_fields();
	if(get_D() > 1u) communicate_rho_u_flags();
	synchronize();
}

Subgrid_Statistics LBM::subgrid_statistics() {
	Subgrid_Statistics result;
	if(!initialized_ || !features_.subgrid.enabled) return result;
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->start_subgrid_sample();
	double sum_nu = 0.0, sum_rnu = 0.0;
	float max_nu = 0.0f, max_rnu = 0.0f;
	std::uint64_t total = 0u;
	for(uint d = 0u; d < get_D(); ++d) {
		const Subgrid_Statistics part = lbm_domain[d]->finish_subgrid_sample();
		if(!part.valid) continue;
		sum_nu += part.mean_nu_t * (double)part.count;
		sum_rnu += part.mean_rho_nu_t * (double)part.count;
		max_nu = fmax(max_nu, part.max_nu_t);
		max_rnu = fmax(max_rnu, part.max_rho_nu_t);
		total += part.count;
	}
	result.count = total;
	result.valid = total > 0u;
	if(!result.valid) return result;
	result.mean_nu_t = sum_nu / (double)total;
	result.max_nu_t = max_nu;
	result.mean_rho_nu_t = sum_rnu / (double)total;
	result.max_rho_nu_t = max_rnu;
	return result;
}

void LBM::attach_immersed_forcing(std::unique_ptr<luw::ImmersedForcing> forcing) {
	immersed_forcing_ = std::move(forcing);
}

void LBM::detach_immersed_forcing() {
	immersed_forcing_.reset();
}

bool LBM::set_temperature_outlet_face(const int face) {
	if(face < (int)Temperature_Outlet_Face::None || face > (int)Temperature_Outlet_Face::North) return false;
	if(ever_initialized_) return false;
	if(!features_.temperature_enabled) return true;
	const bool normal_x = face == (int)Temperature_Outlet_Face::West || face == (int)Temperature_Outlet_Face::East;
	const bool normal_y = face == (int)Temperature_Outlet_Face::South || face == (int)Temperature_Outlet_Face::North;
	if(normal_x && (Nx / Dx) < 2u) return false;
	if(normal_y && (Ny / Dy) < 2u) return false;
	temperature_outlet_face_ = face;
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->set_temperature_outlet_face(face);
	return true;
}

bool LBM::enable_statistics(const bool include_temperature, const uint later_mib) {
	disable_statistics();
	if(device_statistics_vetoed()) return false;
	for(uint d = 0u; d < get_D(); ++d) {
		if(lbm_domain[d]->enable_statistics(include_temperature, later_mib)) continue;
		for(uint u = 0u; u <= d; ++u) lbm_domain[u]->disable_statistics();
		return false;
	}
	return get_D() > 0u;
}

void LBM::disable_statistics() {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->disable_statistics();
}

void LBM::reset_statistics() {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->reset_statistics();
}

void LBM::sample_statistics(const ulong samples) {
	if(!statistics_active()) return;
	if(samples == 0ull) print_error("Device statistics need a positive sample count.");
	const float inv = 1.0f / (float)samples;
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->sample_statistics(inv);
}

bool LBM::statistics_active() const {
	return get_D() > 0u && lbm_domain[0]->statistics_active();
}

void LBM::read_statistics(vector<float>& mean_u, vector<float>& mean_rho, vector<float>& mean_T,
                          vector<float>& m2_u, vector<float>& m2_v, vector<float>& m2_w) {
	if(!statistics_active()) print_error("Device statistics were read before they were enabled.");
	const uint D = get_D();
	const ulong n = get_N();
	auto extract_field = [&](auto getter, vector<float>& c0, vector<float>* c1, vector<float>* c2) {
		Memory<float>** parts = new Memory<float>*[D];
		for(uint d = 0u; d < D; ++d) {
			Memory<float>& buf = getter(lbm_domain[d]);
			if(!buf.has_host_buffer()) buf.add_host_buffer(false);
			buf.enqueue_read_from_device();
			parts[d] = &buf;
		}
		synchronize();
		Memory_Container<float> view(this, parts, "stat");
		c0.resize((size_t)n);
		view.copy_contiguous_component(0u, c0.data(), 0u, Nz);
		if(c1) { c1->resize((size_t)n); view.copy_contiguous_component(1u, c1->data(), 0u, Nz); }
		if(c2) { c2->resize((size_t)n); view.copy_contiguous_component(2u, c2->data(), 0u, Nz); }
		for(uint d = 0u; d < D; ++d) getter(lbm_domain[d]).delete_host_buffer();
	};
	vector<float> ux, uy, uz;
	extract_field([](LBM_Domain* d) -> Memory<float>& { return d->statistics_mean_u(); }, ux, &uy, &uz);
	mean_u.resize((size_t)(3ull * n));
	parallel_for(n, [&](const ulong i) {
		mean_u[(size_t)(3ull * i + 0ull)] = ux[(size_t)i];
		mean_u[(size_t)(3ull * i + 1ull)] = uy[(size_t)i];
		mean_u[(size_t)(3ull * i + 2ull)] = uz[(size_t)i];
	});
	extract_field([](LBM_Domain* d) -> Memory<float>& { return d->statistics_mean_rho(); }, mean_rho, nullptr, nullptr);
	extract_field([](LBM_Domain* d) -> Memory<float>& { return d->statistics_m2_u(); }, m2_u, &m2_v, &m2_w);
	mean_T.clear();
	if(lbm_domain[0]->statistics_has_temperature()) {
		extract_field([](LBM_Domain* d) -> Memory<float>& { return d->statistics_mean_T(); }, mean_T, nullptr, nullptr);
	}
}

bool LBM::configure_probes(const vector<ulong>& global_cells, const uint later_mib) {
	disable_probes();
	if(global_cells.empty()) return false;
	const uint D = get_D();
	vector<vector<ulong>> cells(D), slots(D);
	const ulong layer = (ulong)Nx * (ulong)Ny;
	const uint nx_d = Nx / Dx, ny_d = Ny / Dy, nz_d = Nz / Dz;
	const uint hx = Dx > 1u ? 1u : 0u, hy = Dy > 1u ? 1u : 0u, hz = Dz > 1u ? 1u : 0u;
	const ulong lnx = nx_d + 2u * hx, lny = ny_d + 2u * hy;
	for(ulong slot = 0ull; slot < (ulong)global_cells.size(); ++slot) {
		const ulong g = global_cells[(size_t)slot];
		if(g >= get_N()) { disable_probes(); return false; }
		const uint gx = (uint)(g % (ulong)Nx);
		const uint gy = (uint)((g / (ulong)Nx) % (ulong)Ny);
		const uint gz = (uint)(g / layer);
		const uint dom = (gx / nx_d) + ((gy / ny_d) + (gz / nz_d) * Dy) * Dx;
		const ulong loc = (ulong)(gx % nx_d + hx) + ((ulong)(gy % ny_d + hy) + (ulong)(gz % nz_d + hz) * lny) * lnx;
		cells[dom].push_back(loc);
		slots[dom].push_back(slot);
	}
	for(uint d = 0u; d < D; ++d) {
		if(lbm_domain[d]->configure_probes(cells[d], slots[d], later_mib)) continue;
		disable_probes();
		return false;
	}
	return probes_active();
}

void LBM::disable_probes() {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->disable_probes();
}

bool LBM::probes_active() const {
	for(uint d = 0u; d < get_D(); ++d) if(lbm_domain[d]->has_probes()) return true;
	return false;
}

void LBM::sample_probes(vector<float>& samples) {
	if(!probes_active()) print_error("Velocity probes were sampled before they were configured.");
	ulong count = 0ull;
	for(uint d = 0u; d < get_D(); ++d) {
		for(const ulong slot : lbm_domain[d]->probe_slots()) count = max(count, slot + 1ull);
		lbm_domain[d]->sample_probes();
		if(lbm_domain[d]->has_probes()) lbm_domain[d]->probe_velocity().enqueue_read_from_device();
	}
	samples.assign((size_t)(3ull * count), 0.0f);
	for(uint d = 0u; d < get_D(); ++d) {
		if(!lbm_domain[d]->has_probes()) continue;
		lbm_domain[d]->finish_queue();
		Memory<float>& v = lbm_domain[d]->probe_velocity();
		const vector<ulong>& sl = lbm_domain[d]->probe_slots();
		for(ulong i = 0ull; i < v.length(); ++i) {
			const size_t out = (size_t)(3ull * sl[(size_t)i]);
			samples[out + 0u] = v.x[i];
			samples[out + 1u] = v.y[i];
			samples[out + 2u] = v.z[i];
		}
	}
}

void LBM::write_status(const string& path) {
	string status;
	status += "Grid Resolution = " + to_string(Nx) + " x " + to_string(Ny) + " x " + to_string(Nz) + " = " + to_string(get_N()) + "\n";
	status += "Grid Domains = " + to_string(Dx) + " x " + to_string(Dy) + " x " + to_string(Dz) + " = " + to_string(get_D()) + "\n";
	status += "LBM Type = D3Q" + to_string(get_velocity_set()) + " " + info.collision + "\n";
	status += "Kinematic Viscosity = " + to_string(get_nu()) + "\n";
	status += "Relaxation Time = " + to_string(get_tau()) + "\n";
	status += "Volume Force = (" + to_string(get_fx()) + ", " + to_string(get_fy()) + ", " + to_string(get_fz()) + ")\n";
	if(has_temperature()) {
		status += "Thermal Lattice = " + string(get_temperature_lattice_name()) + "\n";
		status += "Thermal Diffusion Coefficient = " + to_string(get_alpha()) + "\n";
		status += "Thermal Expansion Coefficient = " + to_string(get_beta()) + "\n";
	}
	write_file(default_filename(path, "status", ".txt", get_t()), status);
}

void LBM::voxelize_mesh_on_device(const Mesh* mesh, const uchar flag,
                                  const float3& rotation_center,
                                  const float3& linear_velocity,
                                  const float3& rotational_velocity) {
	const uint D = get_D();
	const uint axis = choose_voxelization_axis(*mesh, flag, rotational_velocity);
	if(D == 1u) {
		lbm_domain[0]->voxelize_mesh_on_device(mesh, flag, rotation_center, linear_velocity, rotational_velocity, (int)axis, nullptr);
	} else {
		const uint tris = mesh->triangle_number;
		vector<Box3> boxes(tris);
		parallel_for(tris, [&](const uint i) { boxes[i] = triangle_box(mesh->p0[i], mesh->p1[i], mesh->p2[i]); });
		vector<vector<uint>> subsets(D);
		for(uint d = 0u; d < D; ++d) {
			const LBM_Domain* dom = lbm_domain[d];
			const Box3 reg{
				{(float)dom->get_Ox(), (float)dom->get_Oy(), (float)dom->get_Oz()},
				{(float)(dom->get_Ox() + (int)dom->get_Nx() - 1), (float)(dom->get_Oy() + (int)dom->get_Ny() - 1), (float)(dom->get_Oz() + (int)dom->get_Nz() - 1)}
			};
			for(uint i = 0u; i < tris; ++i) {
				if(rays_may_hit(boxes[i], reg, axis)) subsets[d].push_back(i);
			}
		}
		for(uint d = 0u; d < D; ++d) {
			const vector<uint>* sub = subsets[d].size() != tris ? &subsets[d] : nullptr;
			lbm_domain[d]->voxelize_mesh_on_device(mesh, flag, rotation_center, linear_velocity, rotational_velocity, (int)axis, sub);
		}
	}
	if(!initialized_) {
		flags.read_from_device();
		u.read_from_device();
	}
}

void LBM::unvoxelize_mesh_on_device(const Mesh* mesh, const uchar flag) {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_unvoxelize_mesh_on_device(mesh, flag);
	synchronize();
}

void LBM::finalize_voxelize_and(const Mesh* mesh) {
	for(uint d = 0u; d < get_D(); ++d) lbm_domain[d]->enqueue_finalize_voxelize_and(mesh);
	synchronize();
}

void LBM::write_mesh_to_vtk(const Mesh* mesh, const string& path, const bool convert_to_si_units) const {
	const string filename = default_filename(path, "mesh", ".vtk", get_t());
	const string header_1 = "# vtk DataFile Version 3.0\nFluidX3D " + filename.substr(filename.rfind('/') + 1) + "\nBINARY\nDATASET POLYDATA\nPOINTS " + to_string(3u * mesh->triangle_number) + " float\n";
	const string header_2 = "POLYGONS " + to_string(mesh->triangle_number) + " " + to_string(4u * mesh->triangle_number) + "\n";
	float* points = new float[9u * mesh->triangle_number];
	int* triangles = new int[4u * mesh->triangle_number];
	const float spacing = convert_to_si_units ? units.si_x(1.0f) : 1.0f;
	const float3 offset = center();
	parallel_for(mesh->triangle_number, [&](uint i) {
		points[9u * i + 0u] = reverse_bytes(spacing * (mesh->p0[i].x - offset.x));
		points[9u * i + 1u] = reverse_bytes(spacing * (mesh->p0[i].y - offset.y));
		points[9u * i + 2u] = reverse_bytes(spacing * (mesh->p0[i].z - offset.z));
		points[9u * i + 3u] = reverse_bytes(spacing * (mesh->p1[i].x - offset.x));
		points[9u * i + 4u] = reverse_bytes(spacing * (mesh->p1[i].y - offset.y));
		points[9u * i + 5u] = reverse_bytes(spacing * (mesh->p1[i].z - offset.z));
		points[9u * i + 6u] = reverse_bytes(spacing * (mesh->p2[i].x - offset.x));
		points[9u * i + 7u] = reverse_bytes(spacing * (mesh->p2[i].y - offset.y));
		points[9u * i + 8u] = reverse_bytes(spacing * (mesh->p2[i].z - offset.z));
		triangles[4u * i + 0u] = reverse_bytes(3);
		triangles[4u * i + 1u] = reverse_bytes(3 * (int)i);
		triangles[4u * i + 2u] = reverse_bytes(3 * (int)i + 1);
		triangles[4u * i + 3u] = reverse_bytes(3 * (int)i + 2);
	});
	create_folder(filename);
	std::ofstream file(filename, std::ios::out | std::ios::binary);
	file.write(header_1.c_str(), header_1.length());
	file.write((char*)points, 4u * 9u * mesh->triangle_number);
	file.write(header_2.c_str(), header_2.length());
	file.write((char*)triangles, 4u * 4u * mesh->triangle_number);
	file.close();
	delete[] points;
	delete[] triangles;
}

void LBM::voxelize_stl(const string& path, const float3& center, const float3x3& rotation, const float size, const uchar flag) {
	const Mesh* mesh = read_stl(path, this->size(), center, rotation, size);
	flags.write_to_device();
	voxelize_mesh_on_device(mesh, flag);
	delete mesh;
	flags.read_from_device();
}
void LBM::voxelize_stl(const string& path, const float3x3& rotation, const float size, const uchar flag) { voxelize_stl(path, center(), rotation, size, flag); }
void LBM::voxelize_stl(const string& path, const float3& center, const float size, const uchar flag) { voxelize_stl(path, center, float3x3(1.0f), size, flag); }
void LBM::voxelize_stl(const string& path, const float size, const uchar flag) { voxelize_stl(path, center(), float3x3(1.0f), size, flag); }

void LBM::communicate_field(const enum_transfer_field field, const uint bytes_per_cell) {
	const uint D = get_D();
	if(Dx > 1u) {
		for(uint d = 0u; d < D; ++d) lbm_domain[d]->enqueue_transfer_extract_field(lbm_domain[d]->kernel_transfer[field][0], 0u, bytes_per_cell);
		synchronize();
		for(uint d = 0u; d < D; ++d) {
			const uint x = (d % (Dx * Dy)) % Dx, y = (d % (Dx * Dy)) / Dx, z = d / (Dx * Dy);
			const uint dxp = ((x + 1u) % Dx) + (y + z * Dy) * Dx;
			lbm_domain[d]->transfer_buffer_p.exchange_host_buffer(lbm_domain[dxp]->transfer_buffer_m.exchange_host_buffer(lbm_domain[d]->transfer_buffer_p.data()));
		}
		for(uint d = 0u; d < D; ++d) lbm_domain[d]->enqueue_transfer_insert_field(lbm_domain[d]->kernel_transfer[field][1], 0u, bytes_per_cell);
	}
	if(Dy > 1u) {
		for(uint d = 0u; d < D; ++d) lbm_domain[d]->enqueue_transfer_extract_field(lbm_domain[d]->kernel_transfer[field][0], 1u, bytes_per_cell);
		synchronize();
		for(uint d = 0u; d < D; ++d) {
			const uint x = (d % (Dx * Dy)) % Dx, y = (d % (Dx * Dy)) / Dx, z = d / (Dx * Dy);
			const uint dyp = x + (((y + 1u) % Dy) + z * Dy) * Dx;
			lbm_domain[d]->transfer_buffer_p.exchange_host_buffer(lbm_domain[dyp]->transfer_buffer_m.exchange_host_buffer(lbm_domain[d]->transfer_buffer_p.data()));
		}
		for(uint d = 0u; d < D; ++d) lbm_domain[d]->enqueue_transfer_insert_field(lbm_domain[d]->kernel_transfer[field][1], 1u, bytes_per_cell);
	}
	if(Dz > 1u) {
		for(uint d = 0u; d < D; ++d) lbm_domain[d]->enqueue_transfer_extract_field(lbm_domain[d]->kernel_transfer[field][0], 2u, bytes_per_cell);
		synchronize();
		for(uint d = 0u; d < D; ++d) {
			const uint x = (d % (Dx * Dy)) % Dx, y = (d % (Dx * Dy)) / Dx, z = d / (Dx * Dy);
			const uint dzp = x + (y + ((z + 1u) % Dz) * Dy) * Dx;
			lbm_domain[d]->transfer_buffer_p.exchange_host_buffer(lbm_domain[dzp]->transfer_buffer_m.exchange_host_buffer(lbm_domain[d]->transfer_buffer_p.data()));
		}
		for(uint d = 0u; d < D; ++d) lbm_domain[d]->enqueue_transfer_insert_field(lbm_domain[d]->kernel_transfer[field][1], 2u, bytes_per_cell);
	}
}

void LBM::communicate_fi() { communicate_field(enum_transfer_field::fi, features_.face_ddfs * features_.ddf_bytes); }
void LBM::communicate_gi() {
	if(features_.temperature_enabled)
		communicate_field(enum_transfer_field::gi, features_.temperature_face_ddfs * features_.ddf_bytes);
}
void LBM::communicate_fi_gi() {
	if(get_D() <= 1u) return;
	if(features_.temperature_enabled) {
		communicate_field(enum_transfer_field::fi_gi,
			(features_.face_ddfs + features_.temperature_face_ddfs) * features_.ddf_bytes);
	} else {
		communicate_fi();
	}
}
void LBM::communicate_rho_u_flags() { communicate_field(enum_transfer_field::rho_u_flags, 17u); }
void LBM::communicate_flags() { communicate_field(enum_transfer_field::flags, 1u); }
void LBM::communicate_F() { communicate_field(enum_transfer_field::F, 12u); }
void LBM::communicate_T() { if(features_.temperature_enabled) communicate_field(enum_transfer_field::T, 4u); }
