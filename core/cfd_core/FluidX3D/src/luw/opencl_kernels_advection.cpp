#include "opencl_kernels.hpp"

namespace luw {

string opencl_c_luw_advection_kernels() {
	string code;
	code.reserve(45056u);

	code += R"OCL(
#define LUW_ADV_UNUSED  0u
#define LUW_ADV_PENDING 1u
#define LUW_ADV_ACTIVE  2u
#define LUW_ADV_EXPIRED 3u
#define LUW_ADV_ESCAPED 4u
#define LUW_ADV_SOLID   5u
#define LUW_ADV_INVALID 6u
#define LUW_ADV_MIGRATE_UP   0xFFFFFFFDu
#define LUW_ADV_MIGRATE_DOWN 0xFFFFFFFEu

inline bool luw_adv_finite3(const float3 p) {
	return isfinite(p.x) && isfinite(p.y) && isfinite(p.z);
}

inline bool luw_adv_inside_global(const float3 p, const uint nx, const uint ny, const uint nz) {
	return luw_adv_finite3(p) &&
	       p.x >= -0.5f && p.x < (float)nx - 0.5f &&
	       p.y >= -0.5f && p.y < (float)ny - 0.5f &&
	       p.z >= -0.5f && p.z < (float)nz - 0.5f;
}

inline uint luw_adv_owner_axis(const float coord, const uint extent, const uint domains) {
	int cell = (int)floor(coord + 0.5f);
	cell = cell < 0 ? 0 : (cell >= (int)extent ? (int)extent - 1 : cell);
	const uint inner = extent / domains;
	const uint owner = (uint)cell / inner;
	return owner < domains ? owner : domains - 1u;
}

inline uint luw_adv_owner(const float3 p, const uint gnx, const uint gny, const uint gnz,
                          const uint dx, const uint dy, const uint dz) {
	if(!luw_adv_inside_global(p, gnx, gny, gnz)) return 0xFFFFFFFFu;
	const uint ox = luw_adv_owner_axis(p.x, gnx, dx);
	const uint oy = luw_adv_owner_axis(p.y, gny, dy);
	const uint oz = luw_adv_owner_axis(p.z, gnz, dz);
	return ox + (oy + oz * dy) * dx;
}

inline ulong luw_adv_local_index(const uint x, const uint y, const uint z, const uint nx, const uint ny) {
	return (ulong)x + ((ulong)y + (ulong)z * (ulong)ny) * (ulong)nx;
}

inline bool luw_adv_point_is_fluid(const float3 gp, const global uchar* flags,
                                   const uint lnx, const uint lny, const uint lnz,
                                   const int ox, const int oy, const int oz) {
	const float lx = gp.x - (float)ox, ly = gp.y - (float)oy, lz = gp.z - (float)oz;
	if(lx < -0.5f || lx >= (float)lnx - 0.5f || ly < -0.5f || ly >= (float)lny - 0.5f || lz < -0.5f || lz >= (float)lnz - 0.5f)
		return false;
	int x = (int)floor(lx + 0.5f), y = (int)floor(ly + 0.5f), z = (int)floor(lz + 0.5f);
	x = clamp(x, 0, (int)lnx - 1);
	y = clamp(y, 0, (int)lny - 1);
	z = clamp(z, 0, (int)lnz - 1);
	return (flags[luw_adv_local_index((uint)x, (uint)y, (uint)z, lnx, lny)] & (uchar)1u) == 0u;
}

inline bool luw_adv_interp_covered(const float3 gp, const uint gnx, const uint gny, const uint gnz,
                                   const uint lnx, const uint lny, const uint lnz,
                                   const int ox, const int oy, const int oz) {
	if(lnx < 2u || lny < 2u || lnz < 2u) return false;
	const float gx = fmin(fmax(gp.x, 0.0f), (float)gnx - 1.0f);
	const float gy = fmin(fmax(gp.y, 0.0f), (float)gny - 1.0f);
	const float gz = fmin(fmax(gp.z, 0.0f), (float)gnz - 1.0f);
	const float lx = gx - (float)ox, ly = gy - (float)oy, lz = gz - (float)oz;
	return lx >= 0.0f && lx <= (float)lnx - 1.0f && ly >= 0.0f && ly <= (float)lny - 1.0f && lz >= 0.0f && lz <= (float)lnz - 1.0f;
}

inline bool luw_adv_velocity(const float3 gp, const float alpha,
                             const global float* prev_u, const global float* cur_u, const global uchar* flags,
                             const uint gnx, const uint gny, const uint gnz,
                             const uint lnx, const uint lny, const uint lnz,
                             const int ox, const int oy, const int oz, float3* vel) {
	const float gx = fmin(fmax(gp.x, 0.0f), (float)gnx - 1.0f);
	const float gy = fmin(fmax(gp.y, 0.0f), (float)gny - 1.0f);
	const float gz = fmin(fmax(gp.z, 0.0f), (float)gnz - 1.0f);
	const float lx = gx - (float)ox, ly = gy - (float)oy, lz = gz - (float)oz;
	if(lx < 0.0f || lx > (float)lnx - 1.0f || ly < 0.0f || ly > (float)lny - 1.0f || lz < 0.0f || lz > (float)lnz - 1.0f) {
		*vel = (float3)(0.0f, 0.0f, 0.0f);
		return false;
	}
	int x0 = (int)floor(lx), y0 = (int)floor(ly), z0 = (int)floor(lz);
	float tx = lx - (float)x0, ty = ly - (float)y0, tz = lz - (float)z0;
	if(x0 >= (int)lnx - 1) { x0 = (int)lnx - 2; tx = 1.0f; }
	if(y0 >= (int)lny - 1) { y0 = (int)lny - 2; ty = 1.0f; }
	if(z0 >= (int)lnz - 1) { z0 = (int)lnz - 2; tz = 1.0f; }
	if(x0 < 0 || y0 < 0 || z0 < 0 || lnx < 2u || lny < 2u || lnz < 2u) {
		*vel = (float3)(0.0f, 0.0f, 0.0f);
		return false;
	}
	const ulong lc = (ulong)lnx * (ulong)lny * (ulong)lnz;
	float3 sum = (float3)(0.0f, 0.0f, 0.0f);
	float fw = 0.0f;
	for(uint c = 0u; c < 8u; ++c) {
		const uint dx = c & 1u, dy = (c >> 1u) & 1u, dz = (c >> 2u) & 1u;
		const float w = (dx ? tx : 1.0f - tx) * (dy ? ty : 1.0f - ty) * (dz ? tz : 1.0f - tz);
		if(w <= 0.0f) continue;
		const ulong idx = luw_adv_local_index((uint)(x0 + (int)dx), (uint)(y0 + (int)dy), (uint)(z0 + (int)dz), lnx, lny);
		if((flags[idx] & (uchar)1u) != 0u) continue;
		const float ux = fma(alpha, cur_u[idx] - prev_u[idx], prev_u[idx]);
		const float uy = fma(alpha, cur_u[lc + idx] - prev_u[lc + idx], prev_u[lc + idx]);
		const float uz = fma(alpha, cur_u[2ul * lc + idx] - prev_u[2ul * lc + idx], prev_u[2ul * lc + idx]);
		sum += w * (float3)(ux, uy, uz);
		fw += w;
	}
	if(!(fw > 1.0e-7f)) { *vel = (float3)(0.0f, 0.0f, 0.0f); return false; }
	*vel = sum / fw;
	return luw_adv_finite3(*vel);
}

inline bool luw_adv_stage_vel(const float3 p, const float alpha,
                              const global float* prev_u, const global float* cur_u, const global uchar* flags,
                              const uint gnx, const uint gny, const uint gnz,
                              const uint lnx, const uint lny, const uint lnz,
                              const int ox, const int oy, const int oz, float3* vel, uint* fail) {
	if(!luw_adv_inside_global(p, gnx, gny, gnz)) { *fail = LUW_ADV_ESCAPED; *vel = (float3)(0.0f, 0.0f, 0.0f); return false; }
	if(!luw_adv_interp_covered(p, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz)) { *fail = LUW_ADV_INVALID; *vel = (float3)(0.0f, 0.0f, 0.0f); return false; }
	if(!luw_adv_velocity(p, alpha, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, vel)) {
		*fail = luw_adv_point_is_fluid(p, flags, lnx, lny, lnz, ox, oy, oz) ? LUW_ADV_INVALID : LUW_ADV_SOLID;
		return false;
	}
	return true;
}

inline bool luw_adv_integrate_scaled(const int method, const float3 p,
                                     const float tau_begin, const float dt_frac, const float dt_scale,
                                     const global float* prev_u, const global float* cur_u, const global uchar* flags,
                                     const uint gnx, const uint gny, const uint gnz,
                                     const uint lnx, const uint lny, const uint lnz,
                                     const int ox, const int oy, const int oz, float3* res, uint* fail) {
	*res = p;
	float3 v1 = (float3)(0.0f, 0.0f, 0.0f);
	if(!luw_adv_stage_vel(p, tau_begin, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v1, fail)) return false;
	const float3 k1 = dt_scale * v1;
	if(method == 1) { *res = p + k1; return true; }
	if(method == 2) {
		float3 v2 = (float3)(0.0f, 0.0f, 0.0f);
		const float3 s2 = p + k1; *res = s2;
		if(!luw_adv_stage_vel(s2, tau_begin + dt_frac, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v2, fail)) return false;
		const float3 k2 = dt_scale * v2;
		*res = p + 0.5f * (k1 + k2);
		return true;
	}
	if(method == 4) {
		float3 v2, v3, v4;
		const float a_mid = fma(0.5f, dt_frac, tau_begin);
		const float3 s2 = p + 0.5f * k1; *res = s2;
		if(!luw_adv_stage_vel(s2, a_mid, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v2, fail)) return false;
		const float3 k2 = dt_scale * v2;
		const float3 s3 = p + 0.5f * k2; *res = s3;
		if(!luw_adv_stage_vel(s3, a_mid, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v3, fail)) return false;
		const float3 k3 = dt_scale * v3;
		const float3 s4 = p + k3; *res = s4;
		if(!luw_adv_stage_vel(s4, tau_begin + dt_frac, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v4, fail)) return false;
		const float3 k4 = dt_scale * v4;
		*res = p + (k1 + 2.0f * k2 + 2.0f * k3 + k4) / 6.0f;
		return true;
	}
	const float sqrt5 = 2.2360679774997896964f;
	const float c2 = (5.0f - sqrt5) / 10.0f, c3 = (5.0f + sqrt5) / 10.0f;
	const float a21 = c2, a31 = -sqrt5 / 10.0f, a32 = (5.0f + 2.0f * sqrt5) / 10.0f;
	const float a41 = (-15.0f + 7.0f * sqrt5) / 20.0f, a42 = (-1.0f + sqrt5) / 4.0f, a43 = (15.0f - 7.0f * sqrt5) / 10.0f;
	const float a51 = (5.0f - sqrt5) / 60.0f, a53 = 1.0f / 6.0f, a54 = (15.0f + 7.0f * sqrt5) / 60.0f;
	const float a61 = (5.0f + sqrt5) / 60.0f, a63 = (9.0f - 5.0f * sqrt5) / 12.0f, a64 = 1.0f / 6.0f, a65 = (-5.0f + 3.0f * sqrt5) / 10.0f;
	const float a71 = 1.0f / 6.0f, a73 = (-55.0f + 25.0f * sqrt5) / 12.0f, a74 = (-25.0f - 7.0f * sqrt5) / 12.0f;
	const float a75 = 5.0f - 2.0f * sqrt5, a76 = (5.0f + sqrt5) / 2.0f;
	const float a_c2 = fma(c2, dt_frac, tau_begin), a_c3 = fma(c3, dt_frac, tau_begin);
	float3 v2, v3, v4, v5, v6, v7;
	const float3 s2 = p + a21 * k1; *res = s2;
	if(!luw_adv_stage_vel(s2, a_c2, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v2, fail)) return false;
	const float3 k2 = dt_scale * v2;
	const float3 s3 = p + a31 * k1 + a32 * k2; *res = s3;
	if(!luw_adv_stage_vel(s3, a_c3, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v3, fail)) return false;
	const float3 k3 = dt_scale * v3;
	const float3 s4 = p + a41 * k1 + a42 * k2 + a43 * k3; *res = s4;
	if(!luw_adv_stage_vel(s4, a_c2, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v4, fail)) return false;
	const float3 k4 = dt_scale * v4;
	const float3 s5 = p + a51 * k1 + a53 * k3 + a54 * k4; *res = s5;
	if(!luw_adv_stage_vel(s5, a_c3, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v5, fail)) return false;
	const float3 k5 = dt_scale * v5;
	const float3 s6 = p + a61 * k1 + a63 * k3 + a64 * k4 + a65 * k5; *res = s6;
	if(!luw_adv_stage_vel(s6, a_c2, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v6, fail)) return false;
	const float3 k6 = dt_scale * v6;
	const float3 s7 = p + a71 * k1 + a73 * k3 + a74 * k4 + a75 * k5 + a76 * k6; *res = s7;
	if(!luw_adv_stage_vel(s7, tau_begin + dt_frac, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &v7, fail)) return false;
	const float3 k7 = dt_scale * v7;
	*res = p + (1.0f / 12.0f) * k1 + (5.0f / 12.0f) * k5 + (5.0f / 12.0f) * k6 + (1.0f / 12.0f) * k7;
	return true;
}

inline bool luw_adv_integrate(const int method, const float3 p,
                              const global float* prev_u, const global float* cur_u, const global uchar* flags,
                              const uint gnx, const uint gny, const uint gnz,
                              const uint lnx, const uint lny, const uint lnz,
                              const int ox, const int oy, const int oz, float3* res, uint* fail) {
	return luw_adv_integrate_scaled(method, p, 0.0f, 1.0f, 1.0f, prev_u, cur_u, flags,
	                                gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, res, fail);
}

kernel void luw_advection_copy_velocity(global float* dst, const global float* src, const ulong count) {
	const ulong i = (ulong)get_global_id(0);
	if(i < count) dst[i] = src[i];
}

kernel void luw_advection_initialize_regular(
	global float* positions, global ulong* birth_steps, global ulong* death_steps,
)OCL";
	code += R"OCL(
	global ulong* termination_steps, global uchar* statuses,
	const global ulong* release_steps, const ulong release_count,
	const uint cx, const uint cy, const uint cz,
	const float min_x, const float min_y, const float min_z,
	const float sx, const float sy, const float sz,
	const ulong lifetime_steps, const ulong particle_count,
	const uint gnx, const uint gny, const uint gnz,
	const uint dx, const uint dy, const uint dz, const uint domain_id) {
	const ulong id = (ulong)get_global_id(0);
	if(id >= particle_count) return;
	const ulong ppr = (ulong)cx * (ulong)cy * (ulong)cz;
	const ulong batch = id / ppr;
	if(batch >= release_count) return;
	const ulong pt = id - batch * ppr;
	const uint ix = (uint)(pt % (ulong)cx);
	const uint iy = (uint)((pt / (ulong)cx) % (ulong)cy);
	const uint iz = (uint)(pt / ((ulong)cx * (ulong)cy));
	const float3 p = (float3)(min_x + (float)ix * sx, min_y + (float)iy * sy, min_z + (float)iz * sz);
	const ulong birth = release_steps[batch];
	birth_steps[id] = birth;
	death_steps[id] = lifetime_steps == 0xFFFFFFFFFFFFFFFFul
	                ? 0xFFFFFFFFFFFFFFFFul
	                : (birth > 0xFFFFFFFFFFFFFFFFul - lifetime_steps ? 0ul : birth + lifetime_steps);
	termination_steps[id] = 0xFFFFFFFFFFFFFFFFul;
	if(luw_adv_owner(p, gnx, gny, gnz, dx, dy, dz) != domain_id) {
		statuses[id] = (uchar)LUW_ADV_UNUSED;
		return;
	}
	positions[id] = p.x;
	positions[particle_count + id] = p.y;
	positions[2ul * particle_count + id] = p.z;
	statuses[id] = (uchar)LUW_ADV_PENDING;
}

kernel void luw_advection_activate(
	const global float* positions, const global ulong* birth_steps, const global ulong* death_steps,
	global ulong* termination_steps, global uchar* statuses, const global uchar* flags,
	const ulong current_step, const ulong particle_count,
	const uint gnx, const uint gny, const uint gnz,
	const uint dx, const uint dy, const uint dz, const uint domain_id,
	const uint lnx, const uint lny, const uint lnz, const int ox, const int oy, const int oz) {
	const ulong id = (ulong)get_global_id(0);
	if(id >= particle_count || statuses[id] != (uchar)LUW_ADV_PENDING || birth_steps[id] > current_step) return;
	const float3 p = (float3)(positions[id], positions[particle_count + id], positions[2ul * particle_count + id]);
	const uint owner = luw_adv_owner(p, gnx, gny, gnz, dx, dy, dz);
	if(owner == 0xFFFFFFFFu) { statuses[id] = (uchar)LUW_ADV_ESCAPED; termination_steps[id] = current_step; return; }
	if(owner != domain_id) { statuses[id] = (uchar)LUW_ADV_INVALID; termination_steps[id] = current_step; return; }
	if(!luw_adv_point_is_fluid(p, flags, lnx, lny, lnz, ox, oy, oz)) { statuses[id] = (uchar)LUW_ADV_SOLID; termination_steps[id] = current_step; return; }
	if(death_steps[id] < birth_steps[id]) { statuses[id] = (uchar)LUW_ADV_INVALID; termination_steps[id] = current_step; return; }
	statuses[id] = (uchar)LUW_ADV_ACTIVE;
}

kernel void luw_advection_step(
	const int method, global float* positions, const global ulong* birth_steps, const global ulong* death_steps,
	global ulong* termination_steps, global uchar* statuses,
	const global float* prev_u, const global float* cur_u, const global uchar* flags,
	const ulong step_begin, volatile global uint* migration_count,
	global ulong* migration_ids, global uint* migration_destinations, global float* migration_positions,
	const ulong particle_count, const uint gnx, const uint gny, const uint gnz,
	const uint dx, const uint dy, const uint dz, const uint domain_id,
	const uint lnx, const uint lny, const uint lnz, const int ox, const int oy, const int oz) {
	const ulong id = (ulong)get_global_id(0);
	if(id >= particle_count || statuses[id] != (uchar)LUW_ADV_ACTIVE) return;
	const ulong death = death_steps[id];
	if(death != 0xFFFFFFFFFFFFFFFFul && step_begin >= death) {
		statuses[id] = (uchar)LUW_ADV_EXPIRED;
		termination_steps[id] = step_begin;
		return;
	}
	const float3 p = (float3)(positions[id], positions[particle_count + id], positions[2ul * particle_count + id]);
	float3 next = p;
	uint fail = LUW_ADV_INVALID;
	if(!luw_adv_integrate(method, p, prev_u, cur_u, flags, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &next, &fail)) {
		positions[id] = next.x; positions[particle_count + id] = next.y; positions[2ul * particle_count + id] = next.z;
		statuses[id] = (uchar)fail; termination_steps[id] = step_begin + 1ul;
		return;
	}
	positions[id] = next.x; positions[particle_count + id] = next.y; positions[2ul * particle_count + id] = next.z;
	const ulong step_end = step_begin + 1ul;
	if(!luw_adv_inside_global(next, gnx, gny, gnz)) { statuses[id] = (uchar)LUW_ADV_ESCAPED; termination_steps[id] = step_end; return; }
	if(!luw_adv_interp_covered(next, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz)) { statuses[id] = (uchar)LUW_ADV_INVALID; termination_steps[id] = step_end; return; }
	if(!luw_adv_point_is_fluid(next, flags, lnx, lny, lnz, ox, oy, oz)) { statuses[id] = (uchar)LUW_ADV_SOLID; termination_steps[id] = step_end; return; }
	if(death != 0xFFFFFFFFFFFFFFFFul && step_end >= death) { statuses[id] = (uchar)LUW_ADV_EXPIRED; termination_steps[id] = step_end; return; }
	const uint dest = luw_adv_owner(next, gnx, gny, gnz, dx, dy, dz);
	if(dest != domain_id) {
		const uint qidx = atomic_add(migration_count, 1u);
		if((ulong)qidx < particle_count) {
			migration_ids[qidx] = id;
			migration_destinations[qidx] = dest;
			migration_positions[qidx] = next.x;
			migration_positions[particle_count + (ulong)qidx] = next.y;
			migration_positions[2ul * particle_count + (ulong)qidx] = next.z;
			statuses[id] = (uchar)LUW_ADV_UNUSED;
		} else {
			statuses[id] = (uchar)LUW_ADV_INVALID;
			termination_steps[id] = step_end;
		}
	}
}

kernel void luw_advection_insert_migrants(const global ulong* incoming_ids, const global float* incoming_positions,
                                          const ulong incoming_count, const ulong particle_count,
                                          global float* positions, global ulong* termination_steps,
                                          global uchar* statuses) {
	const ulong idx = (ulong)get_global_id(0);
	if(idx >= incoming_count) return;
	const ulong id = incoming_ids[idx];
	if(id >= particle_count) return;
	positions[id] = incoming_positions[idx];
	positions[particle_count + id] = incoming_positions[particle_count + idx];
	positions[2ul * particle_count + id] = incoming_positions[2ul * particle_count + idx];
	termination_steps[id] = 0xFFFFFFFFFFFFFFFFul;
	statuses[id] = (uchar)LUW_ADV_ACTIVE;
}
)OCL";
	code += R"OCL(
kernel void luw_advection_nested_initialize_regular(
	global float* positions, global ulong* birth_steps, global ulong* death_steps,
	global ulong* termination_steps, global uchar* statuses,
	const global ulong* release_steps, const ulong release_count,
	const uint cx, const uint cy, const uint cz,
	const float min_x_m, const float min_y_m, const float min_z_m,
	const float sx_m, const float sy_m, const float sz_m,
	const float origin_x_m, const float origin_y_m, const float origin_z_m, const float level_dx_m,
	const float level_z_min_m, const float level_z_max_m,
	const float z_lo, const float z_hi,
	const uint has_lower_level, const uint has_upper_level,
	const ulong lifetime_steps, const ulong particle_count,
	const uint gnx, const uint gny, const uint gnz,
	const uint dx, const uint dy, const uint dz, const uint domain_id) {
	const ulong id = (ulong)get_global_id(0);
	if(id >= particle_count) return;
	const ulong ppr = (ulong)cx * (ulong)cy * (ulong)cz;
	const ulong batch = id / ppr;
	if(batch >= release_count) return;
	const ulong pt = id - batch * ppr;
	const uint ix = (uint)(pt % (ulong)cx);
	const uint iy = (uint)((pt / (ulong)cx) % (ulong)cy);
	const uint iz = (uint)(pt / ((ulong)cx * (ulong)cy));
	const ulong birth = release_steps[batch];
	birth_steps[id] = birth;
	death_steps[id] = lifetime_steps == 0xFFFFFFFFFFFFFFFFul
	                ? 0xFFFFFFFFFFFFFFFFul
	                : (birth > 0xFFFFFFFFFFFFFFFFul - lifetime_steps ? 0ul : birth + lifetime_steps);
	termination_steps[id] = 0xFFFFFFFFFFFFFFFFul;
	const float x_m = min_x_m + (float)ix * sx_m;
	const float y_m = min_y_m + (float)iy * sy_m;
	const float z_m = min_z_m + (float)iz * sz_m;
	if((has_lower_level != 0u && z_m < level_z_min_m) || (has_upper_level != 0u && z_m >= level_z_max_m)) {
		statuses[id] = (uchar)LUW_ADV_UNUSED;
		return;
	}
	float3 p = (float3)((x_m - origin_x_m) / level_dx_m, (y_m - origin_y_m) / level_dx_m, (z_m - origin_z_m) / level_dx_m);
	if(has_lower_level != 0u && p.z < z_lo) p.z = z_lo;
	if(has_upper_level != 0u && p.z >= z_hi) p.z = nextafter(z_hi, z_lo);
	if(luw_adv_owner(p, gnx, gny, gnz, dx, dy, dz) != domain_id) {
		statuses[id] = (uchar)LUW_ADV_UNUSED;
		return;
	}
	positions[id] = p.x;
	positions[particle_count + id] = p.y;
	positions[2ul * particle_count + id] = p.z;
	statuses[id] = (uchar)LUW_ADV_PENDING;
}

kernel void luw_advection_nested_activate(
	const global float* positions, const global ulong* birth_steps, const global ulong* death_steps,
	global ulong* termination_steps, global uchar* statuses, const global uchar* flags,
	const ulong current_step, const ulong particle_count,
	const float z_lo, const float z_hi,
	const uint gnx, const uint gny, const uint gnz,
	const uint dx, const uint dy, const uint dz, const uint domain_id,
	const uint lnx, const uint lny, const uint lnz, const int ox, const int oy, const int oz) {
	const ulong id = (ulong)get_global_id(0);
	if(id >= particle_count || statuses[id] != (uchar)LUW_ADV_PENDING || birth_steps[id] > current_step) return;
	const float3 p = (float3)(positions[id], positions[particle_count + id], positions[2ul * particle_count + id]);
	const uint owner = luw_adv_owner(p, gnx, gny, gnz, dx, dy, dz);
	if(owner == 0xFFFFFFFFu) { statuses[id] = (uchar)LUW_ADV_ESCAPED; termination_steps[id] = current_step; return; }
	if(owner != domain_id || p.z < z_lo || p.z >= z_hi) { statuses[id] = (uchar)LUW_ADV_INVALID; termination_steps[id] = current_step; return; }
	if(!luw_adv_point_is_fluid(p, flags, lnx, lny, lnz, ox, oy, oz)) { statuses[id] = (uchar)LUW_ADV_SOLID; termination_steps[id] = current_step; return; }
	if(death_steps[id] < birth_steps[id]) { statuses[id] = (uchar)LUW_ADV_INVALID; termination_steps[id] = current_step; return; }
	statuses[id] = (uchar)LUW_ADV_ACTIVE;
}

kernel void luw_advection_nested_step(
	const int method, global float* positions, const global ulong* birth_steps, const global ulong* death_steps,
	global ulong* termination_steps, global uchar* statuses,
	const global float* prev_u, const global float* cur_u, const global uchar* flags,
	const ulong substep_begin, const float tau_begin, const float dt_frac, const float dt_scale,
	const float z_lo, const float z_hi, const uint has_lower_level, const uint has_upper_level,
	volatile global uint* migration_count,
	global ulong* migration_ids, global uint* migration_destinations, global float* migration_positions,
	const ulong particle_count, const uint gnx, const uint gny, const uint gnz,
	const uint dx, const uint dy, const uint dz, const uint domain_id,
	const uint lnx, const uint lny, const uint lnz, const int ox, const int oy, const int oz) {
	const ulong id = (ulong)get_global_id(0);
	if(id >= particle_count || statuses[id] != (uchar)LUW_ADV_ACTIVE) return;
	const ulong death = death_steps[id];
	if(death != 0xFFFFFFFFFFFFFFFFul && substep_begin >= death) {
		statuses[id] = (uchar)LUW_ADV_EXPIRED;
		termination_steps[id] = substep_begin;
		return;
	}
	const float3 p = (float3)(positions[id], positions[particle_count + id], positions[2ul * particle_count + id]);
	float3 next = p;
	uint fail = LUW_ADV_INVALID;
	if(!luw_adv_integrate_scaled(method, p, tau_begin, dt_frac, dt_scale, prev_u, cur_u, flags,
	                             gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz, &next, &fail)) {
		positions[id] = next.x; positions[particle_count + id] = next.y; positions[2ul * particle_count + id] = next.z;
		statuses[id] = (uchar)fail; termination_steps[id] = substep_begin + 1ul;
		return;
	}
	positions[id] = next.x; positions[particle_count + id] = next.y; positions[2ul * particle_count + id] = next.z;
	const ulong substep_end = substep_begin + 1ul;
	if(!luw_adv_finite3(next) || next.x < -0.5f || next.x >= (float)gnx - 0.5f ||
	   next.y < -0.5f || next.y >= (float)gny - 0.5f ||
	   (has_lower_level == 0u && next.z < -0.5f) ||
	   (has_upper_level == 0u && next.z >= (float)gnz - 0.5f)) {
		statuses[id] = (uchar)LUW_ADV_ESCAPED; termination_steps[id] = substep_end; return;
	}
	uint dest = domain_id;
	if(has_lower_level != 0u && next.z < z_lo) dest = LUW_ADV_MIGRATE_DOWN;
	else if(has_upper_level != 0u && next.z >= z_hi) dest = LUW_ADV_MIGRATE_UP;
	else dest = luw_adv_owner(next, gnx, gny, gnz, dx, dy, dz);
	if(dest != domain_id) {
		const uint qidx = atomic_add(migration_count, 1u);
		if((ulong)qidx < particle_count) {
			migration_ids[qidx] = id;
			migration_destinations[qidx] = dest;
			migration_positions[qidx] = next.x;
			migration_positions[particle_count + (ulong)qidx] = next.y;
			migration_positions[2ul * particle_count + (ulong)qidx] = next.z;
			statuses[id] = (uchar)LUW_ADV_UNUSED;
		} else {
			statuses[id] = (uchar)LUW_ADV_INVALID;
			termination_steps[id] = substep_end;
		}
		return;
	}
	if(!luw_adv_interp_covered(next, gnx, gny, gnz, lnx, lny, lnz, ox, oy, oz)) { statuses[id] = (uchar)LUW_ADV_INVALID; termination_steps[id] = substep_end; return; }
	if(!luw_adv_point_is_fluid(next, flags, lnx, lny, lnz, ox, oy, oz)) { statuses[id] = (uchar)LUW_ADV_SOLID; termination_steps[id] = substep_end; return; }
	if(death != 0xFFFFFFFFFFFFFFFFul && substep_end >= death) { statuses[id] = (uchar)LUW_ADV_EXPIRED; termination_steps[id] = substep_end; return; }
}

kernel void luw_advection_nested_insert_migrants(
	const global ulong* incoming_ids, const global float* incoming_positions,
	const ulong incoming_count, const ulong particle_count, const ulong substep_end,
	global float* positions, const global ulong* death_steps, global ulong* termination_steps,
	global uchar* statuses, const global uchar* flags,
	const uint lnx, const uint lny, const uint lnz, const int ox, const int oy, const int oz) {
	const ulong idx = (ulong)get_global_id(0);
	if(idx >= incoming_count) return;
	const ulong id = incoming_ids[idx];
	if(id >= particle_count) return;
	const float3 p = (float3)(incoming_positions[idx], incoming_positions[particle_count + idx],
	                          incoming_positions[2ul * particle_count + idx]);
	positions[id] = p.x;
	positions[particle_count + id] = p.y;
	positions[2ul * particle_count + id] = p.z;
	if(!luw_adv_point_is_fluid(p, flags, lnx, lny, lnz, ox, oy, oz)) {
		statuses[id] = (uchar)LUW_ADV_SOLID;
		termination_steps[id] = substep_end;
		return;
	}
	const ulong death = death_steps[id];
	if(death != 0xFFFFFFFFFFFFFFFFul && substep_end >= death) {
		statuses[id] = (uchar)LUW_ADV_EXPIRED;
		termination_steps[id] = substep_end;
		return;
	}
	termination_steps[id] = 0xFFFFFFFFFFFFFFFFul;
	statuses[id] = (uchar)LUW_ADV_ACTIVE;
}
)OCL";

	return code;
}

} // namespace luw
