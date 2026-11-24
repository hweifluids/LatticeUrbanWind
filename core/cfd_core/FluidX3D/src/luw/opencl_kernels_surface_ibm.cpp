#include "opencl_kernels.hpp"

namespace luw {

string opencl_c_luw_surface_ibm_kernels() {
	string code;
	code.reserve(32768u);

	code += R"OCL(
#ifdef SURFACE_IBM

inline bool surface_ibm_owned_local(const int x, const int y, const int z) {
	if(x < 0 || y < 0 || z < 0 || x >= (int)def_Nx || y >= (int)def_Ny || z >= (int)def_Nz) return false;
	if(def_Dx > 1u && (x == 0 || x == (int)def_Nx - 1)) return false;
	if(def_Dy > 1u && (y == 0 || y == (int)def_Ny - 1)) return false;
	if(def_Dz > 1u && (z == 0 || z == (int)def_Nz - 1)) return false;
	return true;
}

inline void surface_ibm_axis_weights(const float position, const int center, float* weights) {
	const float r = position - (float)center;
	const float radical = sqrt(fmax(0.0f, 1.0f - 3.0f * r * r));
	weights[0] = (2.0f - 3.0f * r - radical) / 6.0f;
	weights[1] = (1.0f + radical) / 3.0f;
	weights[2] = (2.0f + 3.0f * r - radical) / 6.0f;
}

inline void surface_ibm_z_weights(const float position, const int center, float* weights) {
	surface_ibm_axis_weights(position, center, weights);
#ifdef SURFACE_IBM_BOUNDED_Z
	float sum = 0.0f;
	for(int i = 0; i < 3; ++i) {
		if(center + i - 1 < def_ibm_z_min || center + i - 1 > def_ibm_z_max) weights[i] = 0.0f;
		sum += weights[i];
	}
	const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
	for(int i = 0; i < 3; ++i) weights[i] *= inv;
#endif
}

kernel void surface_ibm_reset_active_force(const global ulong* active_cells, global float* force,
                                           global float* applied_force, const ulong active_count) {
	const ulong i = (ulong)get_global_id(0);
	if(i >= active_count) return;
	const ulong n = active_cells[i];
	force[n] = 0.0f;
	force[def_N + n] = 0.0f;
	force[2ul * def_N + n] = 0.0f;
	applied_force[i] = 0.0f;
	applied_force[active_count + i] = 0.0f;
	applied_force[2ul * active_count + i] = 0.0f;
}

kernel void surface_ibm_mark_active_cells(const global ulong* active_cells, global uchar* active_mask,
                                          const ulong active_count) {
	const ulong i = (ulong)get_global_id(0);
	if(i >= active_count) return;
	active_mask[active_cells[i]] = (uchar)1u;
}

kernel void surface_ibm_begin_device_step(global float* metrics, global float* reaction, global uint* control,
                                          global float* marker_force, const ulong marker_count) {
	const ulong m = (ulong)get_global_id(0);
	if(m < marker_count) {
		marker_force[m] = 0.0f;
		marker_force[marker_count + m] = 0.0f;
		marker_force[2ul * marker_count + m] = 0.0f;
	}
	if(m != 0ul) return;
	for(uint i = 0u; i < 4u; ++i) metrics[i] = 0.0f;
	for(uint i = 0u; i < 6u; ++i) reaction[i] = 0.0f;
	control[0] = 1u;
	control[1] = 0u;
	control[2] = 0u;
}

kernel void surface_ibm_reset_device_measure(global float* metrics, const global uint* control,
                                             const uint unconditional) {
	if(get_global_id(0) != 0u) return;
	if(unconditional == 0u && control[0] == 0u) return;
	for(uint i = 0u; i < 4u; ++i) metrics[i] = 0.0f;
}

kernel void surface_ibm_finish_device_iteration(const global float* metrics, global uint* control,
                                                const float tolerance) {
	if(get_global_id(0) != 0u || control[0] == 0u) return;
	++control[1];
	if(metrics[3] == 0.0f && metrics[0] <= tolerance) control[0] = 0u;
}

kernel void surface_ibm_interpolate_partial(const global float* marker_position, const global float* u,
                                            const global float* rho, global float* partial,
                                            const ulong fragment_count) {
	const ulong f = (ulong)get_global_id(0);
	if(f >= fragment_count) return;
	const float px = marker_position[f];
	const float py = marker_position[fragment_count + f];
	const float pz = marker_position[2ul * fragment_count + f];
	const int cx = (int)floor(px + 0.5f);
	const int cy = (int)floor(py + 0.5f);
	const int cz = (int)floor(pz + 0.5f);
	float wx[3], wy[3], wz[3];
	surface_ibm_axis_weights(px, cx, wx);
	surface_ibm_axis_weights(py, cy, wy);
	surface_ibm_z_weights(pz, cz, wz);

	float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f, sum_w = 0.0f, invalid = 0.0f;
	for(int dz = -1; dz <= 1; ++dz) {
		const int gz = cz + dz;
		const float w_z = wz[dz + 1];
		for(int dy = -1; dy <= 1; ++dy) {
			const int gy = cy + dy;
			const float w_y = wy[dy + 1];
			for(int dx = -1; dx <= 1; ++dx) {
				const int gx = cx + dx;
				const float w = wx[dx + 1] * w_y * w_z;
				if(w == 0.0f) continue;
				const int lx = gx - def_Ox, ly = gy - def_Oy, lz = gz - def_Oz;
				if(!surface_ibm_owned_local(lx, ly, lz)) continue;
				const uxx n = luw_index((uint3)((uint)lx, (uint)ly, (uint)lz));
				const float rhoi = rho[n];
				const float uxi = u[n], uyi = u[def_N + (ulong)n], uzi = u[2ul * def_N + (ulong)n];
				if(!(rhoi > 1.0e-12f) || !isfinite(rhoi) || !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi)) {
					invalid += 1.0f;
					continue;
				}
				ux += w * uxi; uy += w * uyi; uz += w * uzi; rh += w * rhoi; sum_w += w;
			}
		}
	}
	partial[f] = ux;
	partial[fragment_count + f] = uy;
	partial[2ul * fragment_count + f] = uz;
	partial[3ul * fragment_count + f] = rh;
	partial[4ul * fragment_count + f] = sum_w;
	partial[5ul * fragment_count + f] = invalid;
}

kernel void surface_ibm_direct_forcing_step(const global float* marker_position, const global float* wall_velocity,
                                            const global float* marker_volume, const global float* marker_coupling,
                                            const global float* u, const global float* rho, volatile global float* force,
                                            global float* marker_metrics, global float* marker_force,
                                            volatile global uint* control, const ulong marker_count,
                                            const float relaxation, const uint mode) {
	const ulong m = (ulong)get_global_id(0);
	if(m >= marker_count) return;
	if(mode != 0u && control[0] == 0u) return;
	if(mode != 1u) {
		marker_metrics[m] = 0.0f;
		marker_metrics[marker_count + m] = 0.0f;
		marker_metrics[2ul * marker_count + m] = 0.0f;
		marker_metrics[3ul * marker_count + m] = 0.0f;
	}
	const float px = marker_position[m];
	const float py = marker_position[marker_count + m];
	const float pz = marker_position[2ul * marker_count + m];
	const int cx = (int)floor(px + 0.5f);
	const int cy = (int)floor(py + 0.5f);
	const int cz = (int)floor(pz + 0.5f);
	float wx[3], wy[3], wz[3];
	surface_ibm_axis_weights(px, cx, wx);
	surface_ibm_axis_weights(py, cy, wy);
	surface_ibm_z_weights(pz, cz, wz);

	float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f, sum_w = 0.0f;
	uint invalid = 0u;
	for(int dz = -1; dz <= 1; ++dz) {
		const int gz = cz + dz;
		const float w_z = wz[dz + 1];
		for(int dy = -1; dy <= 1; ++dy) {
			const int gy = cy + dy;
			const float w_y = wy[dy + 1];
			for(int dx = -1; dx <= 1; ++dx) {
				const int gx = cx + dx;
				const float w = wx[dx + 1] * w_y * w_z;
				if(w == 0.0f) continue;
				const int lx = gx - def_Ox, ly = gy - def_Oy, lz = gz - def_Oz;
				if(!surface_ibm_owned_local(lx, ly, lz)) continue;
				const uxx n = luw_index((uint3)((uint)lx, (uint)ly, (uint)lz));
				const float rhoi = rho[n];
				const float uxi = u[n], uyi = u[def_N + (ulong)n], uzi = u[2ul * def_N + (ulong)n];
				if(!(rhoi > 1.0e-12f) || !isfinite(rhoi) || !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi)) {
					invalid = 1u;
					continue;
				}
				ux += w * uxi; uy += w * uyi; uz += w * uzi; rh += w * rhoi; sum_w += w;
			}
		}
	}
	if(invalid != 0u || !isfinite(sum_w) || fabs(sum_w - 1.0f) > 2.0e-4f || !(rh > 1.0e-12f) || !isfinite(rh)) {
		if(mode == 1u) atomic_xchg(&control[2], 1u);
		else marker_metrics[3ul * marker_count + m] = 1.0f;
		return;
	}
	const float inv_w = 1.0f / sum_w;
	ux *= inv_w; uy *= inv_w; uz *= inv_w; rh *= inv_w;
	const float rx = wall_velocity[m] - ux;
	const float ry = wall_velocity[marker_count + m] - uy;
	const float rz = wall_velocity[2ul * marker_count + m] - uz;
	const float slip = sqrt(rx * rx + ry * ry + rz * rz);
	const float volume = marker_volume[m];
	const float coupling = marker_coupling[m];
	if(!isfinite(slip) || !isfinite(volume) || !(volume > 0.0f) || !isfinite(coupling) || !(coupling > 1.0e-8f)) {
		if(mode == 1u) atomic_xchg(&control[2], 1u);
		else marker_metrics[3ul * marker_count + m] = 1.0f;
		return;
	}
	if(mode != 1u) {
		marker_metrics[m] = slip;
		marker_metrics[marker_count + m] = volume * slip * slip;
		marker_metrics[2ul * marker_count + m] = volume;
		return;
	}
	const float factor = 2.0f * rh * relaxation / coupling;
	const float dfx = volume * factor * rx;
	const float dfy = volume * factor * ry;
	const float dfz = volume * factor * rz;
	if(!isfinite(dfx) || !isfinite(dfy) || !isfinite(dfz)) {
		atomic_xchg(&control[2], 1u);
		return;
	}
	marker_force[m] += dfx;
	marker_force[marker_count + m] += dfy;
	marker_force[2ul * marker_count + m] += dfz;
	for(int dz = -1; dz <= 1; ++dz) {
		const int gz = cz + dz;
		const float w_z = wz[dz + 1];
		for(int dy = -1; dy <= 1; ++dy) {
			const int gy = cy + dy;
			const float w_y = wy[dy + 1];
			for(int dx = -1; dx <= 1; ++dx) {
				const int gx = cx + dx;
				const float w = wx[dx + 1] * w_y * w_z;
				if(w == 0.0f) continue;
				const int lx = gx - def_Ox, ly = gy - def_Oy, lz = gz - def_Oz;
				if(!surface_ibm_owned_local(lx, ly, lz)) continue;
				const uxx n = luw_index((uint3)((uint)lx, (uint)ly, (uint)lz));
				luw_atomic_add_f(&force[n], w * dfx);
				luw_atomic_add_f(&force[def_N + (ulong)n], w * dfy);
				luw_atomic_add_f(&force[2ul * def_N + (ulong)n], w * dfz);
			}
		}
	}
}

kernel void surface_ibm_reduce_device_measure(const global float* marker_position, const global float* marker_metrics,
                                              const global float* marker_force, volatile global float* metrics,
                                              volatile global float* reaction, const ulong marker_count,
                                              const global uint* control, const uint unconditional) {
)OCL";
	code += R"OCL(
	if(unconditional == 0u && control[0] == 0u) return;
	const uint tid = (uint)get_local_id(0);
	float loc[10] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	const ulong m = (ulong)get_global_id(0);
	if(m < marker_count) {
		loc[0] = fmax(loc[0], marker_metrics[m]);
		loc[1] += marker_metrics[marker_count + m];
		loc[2] += marker_metrics[2ul * marker_count + m];
		loc[3] += marker_metrics[3ul * marker_count + m];
		if(unconditional != 0u) {
			const float rx = -marker_force[m];
			const float ry = -marker_force[marker_count + m];
			const float rz = -marker_force[2ul * marker_count + m];
			const float px = marker_position[m];
			const float py = marker_position[marker_count + m];
			const float pz = marker_position[2ul * marker_count + m];
			loc[4] += rx; loc[5] += ry; loc[6] += rz;
			loc[7] += py * rz - pz * ry;
			loc[8] += pz * rx - px * rz;
			loc[9] += px * ry - py * rx;
		}
	}
	local float cache[10][cl_workgroup_size];
	for(uint c = 0u; c < 10u; ++c) cache[c][tid] = loc[c];
	barrier(CLK_LOCAL_MEM_FENCE);
	for(uint stride = cl_workgroup_size / 2u; stride > 0u; stride >>= 1u) {
		if(tid < stride) {
			cache[0][tid] = fmax(cache[0][tid], cache[0][tid + stride]);
			for(uint c = 1u; c < 4u; ++c) cache[c][tid] += cache[c][tid + stride];
			if(unconditional != 0u) {
				for(uint c = 4u; c < 10u; ++c) cache[c][tid] += cache[c][tid + stride];
			}
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	if(tid != 0u) return;
	luw_atomic_max_f(&metrics[0], cache[0][0]);
	for(uint c = 1u; c < 4u; ++c) luw_atomic_add_f(&metrics[c], cache[c][0]);
	if(unconditional != 0u) {
		for(uint c = 0u; c < 6u; ++c) luw_atomic_add_f(&reaction[c], cache[c + 4u][0]);
	}
}
)OCL";

	code += R"OCL(
kernel void surface_ibm_interpolate_coupling(const global float* marker_position, const global float* field,
                                             global float* partial, const ulong fragment_count) {
	const ulong f = (ulong)get_global_id(0);
	if(f >= fragment_count) return;
	const float px = marker_position[f];
	const float py = marker_position[fragment_count + f];
	const float pz = marker_position[2ul * fragment_count + f];
	const int cx = (int)floor(px + 0.5f);
	const int cy = (int)floor(py + 0.5f);
	const int cz = (int)floor(pz + 0.5f);
	float wx[3], wy[3], wz[3];
	surface_ibm_axis_weights(px, cx, wx);
	surface_ibm_axis_weights(py, cy, wy);
	surface_ibm_z_weights(pz, cz, wz);
	float val = 0.0f, sum_w = 0.0f;
	for(int dz = -1; dz <= 1; ++dz) {
		const int gz = cz + dz;
		const float w_z = wz[dz + 1];
		for(int dy = -1; dy <= 1; ++dy) {
			const int gy = cy + dy;
			const float w_y = wy[dy + 1];
			for(int dx = -1; dx <= 1; ++dx) {
				const int gx = cx + dx;
				const float w = wx[dx + 1] * w_y * w_z;
				if(w == 0.0f) continue;
				const int lx = gx - def_Ox, ly = gy - def_Oy, lz = gz - def_Oz;
				if(!surface_ibm_owned_local(lx, ly, lz)) continue;
				const uxx n = luw_index((uint3)((uint)lx, (uint)ly, (uint)lz));
				const float sample = field[n];
				if(isfinite(sample)) val += w * sample;
				sum_w += w;
			}
		}
	}
	partial[f] = val;
	partial[fragment_count + f] = sum_w;
}

kernel void surface_ibm_spread(const global float* marker_position, const global float* fragment_force,
                               volatile global float* force, const ulong fragment_count) {
	const ulong f = (ulong)get_global_id(0);
	if(f >= fragment_count) return;
	const float px = marker_position[f];
	const float py = marker_position[fragment_count + f];
	const float pz = marker_position[2ul * fragment_count + f];
	const float fx = fragment_force[f];
	const float fy = fragment_force[fragment_count + f];
	const float fz = fragment_force[2ul * fragment_count + f];
	if(!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) return;
	if(fx == 0.0f && fy == 0.0f && fz == 0.0f) return;
	const int cx = (int)floor(px + 0.5f);
	const int cy = (int)floor(py + 0.5f);
	const int cz = (int)floor(pz + 0.5f);
	float wx[3], wy[3], wz[3];
	surface_ibm_axis_weights(px, cx, wx);
	surface_ibm_axis_weights(py, cy, wy);
	surface_ibm_z_weights(pz, cz, wz);
	for(int dz = -1; dz <= 1; ++dz) {
		const int gz = cz + dz;
		const float w_z = wz[dz + 1];
		for(int dy = -1; dy <= 1; ++dy) {
			const int gy = cy + dy;
			const float w_y = wy[dy + 1];
			for(int dx = -1; dx <= 1; ++dx) {
				const int gx = cx + dx;
				const float w = wx[dx + 1] * w_y * w_z;
				if(w == 0.0f) continue;
				const int lx = gx - def_Ox, ly = gy - def_Oy, lz = gz - def_Oz;
				if(!surface_ibm_owned_local(lx, ly, lz)) continue;
				const uxx n = luw_index((uint3)((uint)lx, (uint)ly, (uint)lz));
				luw_atomic_add_f(&force[n], w * fx);
				luw_atomic_add_f(&force[def_N + (ulong)n], w * fy);
				luw_atomic_add_f(&force[2ul * def_N + (ulong)n], w * fz);
			}
		}
	}
}

kernel void surface_ibm_apply_active_force_delta(const global ulong* active_cells, const global float* force,
                                                 global float* applied_force, const global float* rho,
                                                 global float* u, const ulong active_count,
                                                 const global uint* control, const uint controlled) {
	const ulong i = (ulong)get_global_id(0);
	if(i >= active_count) return;
	if(controlled != 0u && control[0] == 0u) return;
	const ulong n = active_cells[i];
	const float rhoi = rho[n];
	if(!(rhoi > 1.0e-12f) || !isfinite(rhoi)) return;
	const float fx = force[n], fy = force[def_N + n], fz = force[2ul * def_N + n];
	const float ox = applied_force[i], oy = applied_force[active_count + i], oz = applied_force[2ul * active_count + i];
	if(!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || !isfinite(ox) || !isfinite(oy) || !isfinite(oz)) return;
	applied_force[i] = fx;
	applied_force[active_count + i] = fy;
	applied_force[2ul * active_count + i] = fz;
	const float factor = 0.5f / rhoi;
	u[n] = fma(factor, fx - ox, u[n]);
	u[def_N + n] = fma(factor, fy - oy, u[def_N + n]);
	u[2ul * def_N + n] = fma(factor, fz - oz, u[2ul * def_N + n]);
}

#ifdef WALL_MODEL_IBM
kernel void surface_ibm_mark_core_cells(const global ulong* cells, global uchar* mask, const ulong count) {
	const ulong i = (ulong)get_global_id(0);
	if(i >= count) return;
	const ulong n = cells[i];
	mask[n] = (uchar)(mask[n] | (uchar)2u);
}

inline float surface_ibm_wm_factor(const float ut, const float mean_distance, const bool smooth, const float z0) {
	const float h = fmax(mean_distance, def_wm_ibm_first_cell_dist);
	if(!smooth) {
		const float r = def_wm_kappa / log1p(h / z0);
		return r * r * ut;
	}
	const float nu = def_wm_nu;
	if(h * ut <= def_wm_re_laminar * nu) return nu / h;
	float utau = sqrt(nu * ut / h);
	for(uint k = 0u; k < 6u; ++k) {
		const float L = log(h * utau / nu) + def_wm_log_E;
		utau = fmax(utau - (utau * L - def_wm_kappa * ut) / (L + 1.0f), 0.5f * utau);
	}
	return utau * utau / ut;
}

inline void surface_ibm_wm_stencil(const float px, const float py, const float pz,
                                   const float nx, const float ny, const float nz,
                                   const float side, const global uchar* flags,
                                   float* w, uxx* cell, float* sum_w, float* sum_wh) {
	const int cx = (int)floor(px + 0.5f);
	const int cy = (int)floor(py + 0.5f);
	const int cz = (int)floor(pz + 0.5f);
	float wx[3], wy[3], wz[3];
	surface_ibm_axis_weights(px, cx, wx);
	surface_ibm_axis_weights(py, cy, wy);
	surface_ibm_z_weights(pz, cz, wz);
	*sum_w = 0.0f; *sum_wh = 0.0f;
	uint i = 0u;
	for(int dz = -1; dz <= 1; ++dz) {
		for(int dy = -1; dy <= 1; ++dy) {
			for(int dx = -1; dx <= 1; ++dx, ++i) {
				const int gx = cx + dx, gy = cy + dy, gz = cz + dz;
				w[i] = 0.0f; cell[i] = 0u;
				const float wi = wx[dx + 1] * wy[dy + 1] * wz[dz + 1];
				if(wi == 0.0f) continue;
				const int lx = gx - def_Ox, ly = gy - def_Oy, lz = gz - def_Oz;
				if(!surface_ibm_owned_local(lx, ly, lz)) continue;
				const uxx n = luw_index((uint3)((uint)lx, (uint)ly, (uint)lz));
				const float h = side * (((float)gx - px) * nx + ((float)gy - py) * ny + ((float)gz - pz) * nz - def_wm_ibm_retraction);
				if(!(h > 0.0f) || (flags[n] & TYPE_S) != (uchar)0u) continue;
				w[i] = wi; cell[i] = n;
				*sum_w += wi; *sum_wh += wi * h;
			}
		}
	}
}

kernel void surface_ibm_wm_support_weights(const global float* position, const global float* normal,
                                           const global uchar* flags, global float* weights, const ulong count) {
	const ulong m = (ulong)get_global_id(0);
	if(m >= count) return;
	for(uint s = 0u; s < 2u; ++s) {
		float w[27], sum, dist;
		uxx cell[27];
		surface_ibm_wm_stencil(position[m], position[count + m], position[2ul * count + m],
		                       normal[m], normal[count + m], normal[2ul * count + m],
		                       s == 0u ? 1.0f : -1.0f, flags, w, cell, &sum, &dist);
		weights[(ulong)s * count + m] = sum;
	}
}

inline uint surface_ibm_wm_face_axis(const float outward, const float* weights, const uint i, const uint axis) {
	if(outward > 0.0f && i > 0u && weights[i - 1u] > 0.0f) return 2u << (2u * axis + 1u);
	if(outward < 0.0f && i < 2u && weights[i + 1u] > 0.0f) return 1u << (2u * axis + 1u);
	return 0u;
}

kernel void surface_ibm_wm_cover_faces(const global float* position, const global float* normal,
                                       const global uchar* flags, const global uchar* active,
                                       const global float* sides, volatile global uint* covered,
                                       const ulong count) {
	const ulong m = (ulong)get_global_id(0);
	if(m >= count || sides[m] == 0.0f) return;
	const float side = sides[m], nx = normal[m], ny = normal[count + m], nz = normal[2ul * count + m];
	const float px = position[m], py = position[count + m], pz = position[2ul * count + m];
	float w[27], wx[3], wy[3], wz[3], sum, dist;
	uxx cell[27];
	surface_ibm_wm_stencil(px, py, pz, nx, ny, nz, side, flags, w, cell, &sum, &dist);
	surface_ibm_axis_weights(px, (int)floor(px + 0.5f), wx);
	surface_ibm_axis_weights(py, (int)floor(py + 0.5f), wy);
	surface_ibm_z_weights(pz, (int)floor(pz + 0.5f), wz);
	for(uint i = 0u; i < 27u; ++i) {
		if(!(w[i] > 0.0f) || !(active[cell[i]] & 1u)) continue;
		const uint faces = surface_ibm_wm_face_axis(side * nx, wx, i % 3u, 0u)
		                 | surface_ibm_wm_face_axis(side * ny, wy, (i / 3u) % 3u, 1u)
		                 | surface_ibm_wm_face_axis(side * nz, wz, i / 9u, 2u);
		if(faces) atomic_or(&covered[cell[i]], faces);
	}
}

kernel void surface_ibm_wm_commit_faces(const global ulong* cells, global uint* covered,
                                        global uchar* mask, const ulong count) {
	const ulong i = (ulong)get_global_id(0);
	if(i >= count) return;
	const ulong n = cells[i];
	mask[n] |= (uchar)covered[n];
	covered[n] = 0u;
}

kernel void surface_ibm_wm_partial(const global float* marker_position, const global float* marker_normal,
                                   const global float* u, const global float* rho, const global uchar* flags,
                                   global float* partial, const ulong fragment_count) {
	const ulong f = (ulong)get_global_id(0);
	if(f >= fragment_count) return;
	for(uint s = 0u; s < 2u; ++s) {
		float w[27], sum_w, sum_wh;
		uxx cell[27];
		surface_ibm_wm_stencil(marker_position[f], marker_position[fragment_count + f], marker_position[2ul * fragment_count + f],
		                       marker_normal[f], marker_normal[fragment_count + f], marker_normal[2ul * fragment_count + f],
		                       s == 0u ? 1.0f : -1.0f, flags, w, cell, &sum_w, &sum_wh);
		float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f;
		for(uint i = 0u; i < 27u; ++i) {
)OCL";
	code += R"OCL(
			if(w[i] == 0.0f) continue;
			const uxx n = cell[i];
			ux += w[i] * u[n];
			uy += w[i] * u[def_N + (ulong)n];
			uz += w[i] * u[2ul * def_N + (ulong)n];
			rh += w[i] * rho[n];
		}
		const ulong o = 6ul * (ulong)s * fragment_count;
		partial[o + f] = ux;
		partial[o + fragment_count + f] = uy;
		partial[o + 2ul * fragment_count + f] = uz;
		partial[o + 3ul * fragment_count + f] = rh;
		partial[o + 4ul * fragment_count + f] = sum_w;
		partial[o + 5ul * fragment_count + f] = sum_wh;
	}
}

kernel void surface_ibm_wm_spread(const global float* marker_position, const global float* marker_normal,
                                  const global uchar* flags, const global float* wm_force,
                                  volatile global float* force, const ulong fragment_count) {
	const ulong f = (ulong)get_global_id(0);
	if(f >= fragment_count) return;
	const float fx = wm_force[f], fy = wm_force[fragment_count + f], fz = wm_force[2ul * fragment_count + f];
	const float side = wm_force[3ul * fragment_count + f];
	if(!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || (fx == 0.0f && fy == 0.0f && fz == 0.0f)) return;
	float w[27], sum_w, sum_wh;
	uxx cell[27];
	surface_ibm_wm_stencil(marker_position[f], marker_position[fragment_count + f], marker_position[2ul * fragment_count + f],
	                       marker_normal[f], marker_normal[fragment_count + f], marker_normal[2ul * fragment_count + f],
	                       side, flags, w, cell, &sum_w, &sum_wh);
	for(uint i = 0u; i < 27u; ++i) {
		if(w[i] == 0.0f) continue;
		const uxx n = cell[i];
		luw_atomic_add_f(&force[n], w[i] * fx);
		luw_atomic_add_f(&force[def_N + (ulong)n], w[i] * fy);
		luw_atomic_add_f(&force[2ul * def_N + (ulong)n], w[i] * fz);
	}
}

kernel void surface_ibm_reduce_reaction(const global float* marker_position, const global float* marker_force,
                                        volatile global float* reaction, const ulong marker_count) {
	const uint tid = (uint)get_local_id(0);
	float loc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
	const ulong m = (ulong)get_global_id(0);
	if(m < marker_count) {
		const float rx = -marker_force[m], ry = -marker_force[marker_count + m], rz = -marker_force[2ul * marker_count + m];
		const float px = marker_position[m], py = marker_position[marker_count + m], pz = marker_position[2ul * marker_count + m];
		loc[0] = rx; loc[1] = ry; loc[2] = rz;
		loc[3] = py * rz - pz * ry; loc[4] = pz * rx - px * rz; loc[5] = px * ry - py * rx;
	}
	local float cache[6][cl_workgroup_size];
	for(uint c = 0u; c < 6u; ++c) cache[c][tid] = loc[c];
	barrier(CLK_LOCAL_MEM_FENCE);
	for(uint stride = cl_workgroup_size / 2u; stride > 0u; stride >>= 1u) {
		if(tid < stride) {
			for(uint c = 0u; c < 6u; ++c) cache[c][tid] += cache[c][tid + stride];
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	if(tid != 0u) return;
	for(uint c = 0u; c < 6u; ++c) luw_atomic_add_f(&reaction[c], cache[c][0]);
}

kernel void surface_ibm_wm_device(const global float* marker_position, const global float* marker_normal,
                                  const global float* wall_velocity, const global float* marker_volume,
                                  const global float* u, const global float* rho, const global uchar* flags,
                                  volatile global float* force, global float* marker_force,
                                  const ulong marker_count, const float inverse_thickness) {
	const ulong m = (ulong)get_global_id(0);
	if(m >= marker_count) return;
	const float nx = marker_normal[m], ny = marker_normal[marker_count + m], nz = marker_normal[2ul * marker_count + m];
	float w[27], sum_w, sum_wh;
	uxx cell[27];
	float side = 1.0f;
	surface_ibm_wm_stencil(marker_position[m], marker_position[marker_count + m], marker_position[2ul * marker_count + m],
	                       nx, ny, nz, side, flags, w, cell, &sum_w, &sum_wh);
	if(!(sum_w > def_wm_ibm_min_weight)) {
		side = -1.0f;
		surface_ibm_wm_stencil(marker_position[m], marker_position[marker_count + m], marker_position[2ul * marker_count + m],
		                       nx, ny, nz, side, flags, w, cell, &sum_w, &sum_wh);
	}
	if(!(sum_w > def_wm_ibm_min_weight)) {
		marker_force[m] = 0.0f; marker_force[marker_count + m] = 0.0f; marker_force[2ul * marker_count + m] = 0.0f;
		return;
	}
	float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f;
	for(uint i = 0u; i < 27u; ++i) {
		if(w[i] == 0.0f) continue;
		const uxx n = cell[i];
		ux += w[i] * u[n];
		uy += w[i] * u[def_N + (ulong)n];
		uz += w[i] * u[2ul * def_N + (ulong)n];
		rh += w[i] * rho[n];
	}
	const float inv = 1.0f / sum_w;
	const float rho_o = rh * inv, h = sum_wh * inv;
	const float rx = ux * inv - wall_velocity[m];
	const float ry = uy * inv - wall_velocity[marker_count + m];
	const float rz = uz * inv - wall_velocity[2ul * marker_count + m];
	const float rn = rx * nx + ry * ny + rz * nz;
	const float tx = rx - rn * nx, ty = ry - rn * ny, tz = rz - rn * nz;
	const float ut = sqrt(tx * tx + ty * ty + tz * tz);
	if(!(ut > 0.0f) || !isfinite(ut) || !(rho_o > 1.0e-12f)) {
		marker_force[m] = 0.0f; marker_force[marker_count + m] = 0.0f; marker_force[2ul * marker_count + m] = 0.0f;
		return;
	}
	const bool upward = side * nz >= def_wm_ibm_cos_h;
	const float k = surface_ibm_wm_factor(ut, h, upward ? (def_wm_smooth_h != 0) : (def_wm_smooth_v != 0),
	                                      upward ? def_wm_z0_h : def_wm_z0_v);
	const float scale = -marker_volume[m] * inverse_thickness * rho_o * k;
	const float fx = scale * tx, fy = scale * ty, fz = scale * tz;
	if(!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
		marker_force[m] = 0.0f; marker_force[marker_count + m] = 0.0f; marker_force[2ul * marker_count + m] = 0.0f;
		return;
	}
	marker_force[m] = fx; marker_force[marker_count + m] = fy; marker_force[2ul * marker_count + m] = fz;
	const float sx = fx * inv, sy = fy * inv, sz = fz * inv;
	for(uint i = 0u; i < 27u; ++i) {
		if(w[i] == 0.0f) continue;
		const uxx n = cell[i];
		luw_atomic_add_f(&force[n], w[i] * sx);
		luw_atomic_add_f(&force[def_N + (ulong)n], w[i] * sy);
		luw_atomic_add_f(&force[2ul * def_N + (ulong)n], w[i] * sz);
	}
}
#endif // WALL_MODEL_IBM
#endif // SURFACE_IBM
)OCL";

	return code;
}

} // namespace luw
