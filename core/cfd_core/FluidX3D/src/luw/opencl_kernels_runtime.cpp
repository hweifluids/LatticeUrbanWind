#include "opencl_kernels.hpp"

namespace luw {

string opencl_c_luw_runtime_kernels() {
	string code;
	code.reserve(32768u);

	code += R"OCL(
// =============================================================================
// LUW Runtime OpenCL C 1.2+ Kernels:
// - Free-slip diagnostic mirror
// - Device Welford statistics accumulator
// - Sparse velocity probe gather
// - Nested macro-plane exchange
// - Rohde (2006) Volumetric population-conserving 2:1 horizontal interface
// =============================================================================

#ifdef TEMPERATURE
kernel void luw_update_free_slip_boundaries(global float* rho, global float* u, global float* T,
                                            const global uchar* flags, const uint face_mask) {
	const uxx n = (uxx)get_global_id(0);
	if(n >= (uxx)def_N || luw_is_halo(n)) return;
	if((flags[n] & TYPE_BO) != TYPE_S) return;
	const uint3 xyz = luw_coordinates(n);
	const int xg = (int)xyz.x + def_Ox;
	const int yg = (int)xyz.y + def_Oy;
	const int zg = (int)xyz.z + def_Oz;
	const bool west   = (face_mask &  1u) != 0u && xg == 0;
	const bool east   = (face_mask &  2u) != 0u && xg == (int)def_GNx - 1;
	const bool south  = (face_mask &  4u) != 0u && yg == 0;
	const bool north  = (face_mask &  8u) != 0u && yg == (int)def_GNy - 1;
	const bool bottom = (face_mask & 16u) != 0u && zg == 0;
	const bool top    = (face_mask & 32u) != 0u && zg == (int)def_GNz - 1;
	if(!(west || east || south || north || bottom || top)) return;
	uint3 in_xyz = xyz;
	if(west) ++in_xyz.x;
	if(east) --in_xyz.x;
	if(south) ++in_xyz.y;
	if(north) --in_xyz.y;
	if(bottom) ++in_xyz.z;
	if(top) --in_xyz.z;
	if(in_xyz.x >= def_Nx || in_xyz.y >= def_Ny || in_xyz.z >= def_Nz) return;
	const uxx src = luw_index(in_xyz);
	rho[n] = rho[src];
	u[n] = (west || east) ? 0.0f : u[src];
	u[def_N + (ulong)n] = (south || north) ? 0.0f : u[def_N + (ulong)src];
	u[2ul * def_N + (ulong)n] = (bottom || top) ? 0.0f : u[2ul * def_N + (ulong)src];
	T[n] = T[src];
}
#endif

kernel void luw_accumulate_statistics(const global float* rho, const global float* u,
#ifdef TEMPERATURE
	const global float* T,
#endif
	global float* mean_u, global float* mean_rho, global float* M2_u,
#ifdef TEMPERATURE
	global float* mean_T, const uint include_temp,
#endif
	const float inv_n) {
	const ulong n = (ulong)get_global_id(0);
	if(n >= def_N || luw_is_halo((uxx)n)) return;
	const float ux = u[n];
	const float uy = u[def_N + n];
	const float uz = u[2ul * def_N + n];

	float m = mean_u[n];
	float d = ux - m;
	m += d * inv_n;
	M2_u[n] += d * (ux - m);
	mean_u[n] = m;

	m = mean_u[def_N + n];
	d = uy - m;
	m += d * inv_n;
	M2_u[def_N + n] += d * (uy - m);
	mean_u[def_N + n] = m;

	m = mean_u[2ul * def_N + n];
	d = uz - m;
	m += d * inv_n;
	M2_u[2ul * def_N + n] += d * (uz - m);
	mean_u[2ul * def_N + n] = m;

	m = mean_rho[n];
	mean_rho[n] = m + (rho[n] - m) * inv_n;

#ifdef TEMPERATURE
	if(include_temp != 0u) {
		m = mean_T[n];
		mean_T[n] = m + (T[n] - m) * inv_n;
	}
#endif
}

kernel void luw_gather_probe_velocity(const global float* u, const global ulong* indices,
                                      global float* values, const ulong count) {
	const ulong i = (ulong)get_global_id(0);
	if(i >= count) return;
	const ulong n = indices[i];
	if(n >= def_N) {
		values[i] = 0.0f;
		values[count + i] = 0.0f;
		values[2ul * count + i] = 0.0f;
		return;
	}
	values[i] = u[n];
	values[count + i] = u[def_N + n];
	values[2ul * count + i] = u[2ul * def_N + n];
}

inline uint luw_popc4(const uint m) {
	return (m & 1u) + ((m >> 1u) & 1u) + ((m >> 2u) & 1u) + ((m >> 3u) & 1u);
}

kernel void luw_nested_face_exchange(
	global float* cr, global float* cu, global uchar* cf,
#ifdef TEMPERATURE
	global float* ct,
#endif
	global float* fr, global float* fu, global uchar* ff,
#ifdef TEMPERATURE
	global float* ft, const uint has_temp,
#endif
	const uint c_inner_nx, const uint c_inner_ny,
	const uint c_hx, const uint c_hy, const uint c_nx, const ulong cp,
	const uint f_hx, const uint f_hy, const uint f_nx, const ulong fp,
	const ulong cn, const ulong fn,
	const ulong cd, const ulong cg, const ulong fd, const ulong fg,
	volatile global uint* status) {
	const ulong p = (ulong)get_global_id(0);
	const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
	if(p >= total) return;
	const uint cx = (uint)(p % (ulong)c_inner_nx);
	const uint cy = (uint)(p / (ulong)c_inner_nx);
	const ulong c_xy = (ulong)(cx + c_hx) + (ulong)(cy + c_hy) * (ulong)c_nx;
	const ulong coarse = cd * cp + c_xy;
	const ulong ghost = cg * cp + c_xy;
	const ulong f_base = (ulong)(2u * cx + f_hx) + (ulong)(2u * cy + f_hy) * (ulong)f_nx;
	const ulong child[4] = {f_base, f_base + 1ul, f_base + (ulong)f_nx, f_base + (ulong)f_nx + 1ul};

	uint mask = 0u;
	for(uint j = 0u; j < 4u; ++j)
		if((ff[fd * fp + child[j]] & TYPE_S) == 0u) mask |= 1u << j;
	if((cf[coarse] & TYPE_S) != 0u || luw_popc4(mask) < 3u) mask = 0u;

	const uchar flags_mask = (uchar)(TYPE_S | TYPE_E
#ifdef TEMPERATURE
		| (has_temp != 0u ? TYPE_T : 0u)
#endif
	);
	const uchar open = (uchar)(TYPE_E
#ifdef TEMPERATURE
		| (has_temp != 0u ? TYPE_T : 0u)
#endif
	);
	const uchar new_cf = (uchar)((cf[ghost] & ~flags_mask) | (mask ? open : TYPE_S));
	bool flag_changed = (new_cf != cf[ghost]);
	cf[ghost] = new_cf;
	for(uint j = 0u; j < 4u; ++j) {
		const ulong dest = fg * fp + child[j];
		const uchar new_ff = (uchar)((ff[dest] & ~flags_mask) | (((mask >> j) & 1u) ? open : TYPE_S));
		if(new_ff != ff[dest]) flag_changed = true;
		ff[dest] = new_ff;
	}
	if(flag_changed) atomic_or(&status[1], 1u);

	const int nfields =
#ifdef TEMPERATURE
		(has_temp != 0u ? 5 : 4);
#else
		4;
#endif
	for(int field = 0; field < nfields; ++field) {
		global float* cv = (field == 0) ? cr
#ifdef TEMPERATURE
		                 : (field == 4) ? ct
#endif
		                 : (cu + (ulong)(field - 1) * cn);
		global float* fv = (field == 0) ? fr
#ifdef TEMPERATURE
		                 : (field == 4) ? ft
#endif
		                 : (fu + (ulong)(field - 1) * fn);
		const float parent = cv[coarse];
		if(mask && (!isfinite(parent) || (field == 0 && parent <= 0.0f))) atomic_or(&status[0], 1u);
#ifdef cl_khr_fp64
		double sum = 0.0;
#else
		float sum = 0.0f;
#endif
		for(uint j = 0u; j < 4u; ++j) {
			const bool flows = ((mask >> j) & 1u) != 0u;
			const float donor = fv[fd * fp + child[j]];
			if(flows && (!isfinite(donor) || (field == 0 && donor <= 0.0f))) atomic_or(&status[0], 1u);
#ifdef cl_khr_fp64
			sum += flows ? (double)donor : (field == 0 || field == 4 ? 1.0 : 0.0);
#else
			sum += flows ? donor : (field == 0 || field == 4 ? 1.0f : 0.0f);
#endif
			fv[fg * fp + child[j]] = flows ? parent : donor;
		}
		cv[ghost] = mask ? (float)(0.25 * sum) : parent;
	}
}
)OCL";

	code += R"OCL(
inline ulong luw_nested_ddf_offset(const uint x, const uint y, const uint z, const uint slot,
                                   const uint nx, const uint ny, const ulong cells) {
	return (ulong)slot * cells + (ulong)x + ((ulong)y + (ulong)z * (ulong)ny) * (ulong)nx;
}

inline uint luw_nested_wrap(const int c, const uint n) {
	return c < 0 ? (uint)(c + (int)n) : (c >= (int)n ? (uint)(c - (int)n) : (uint)c);
}

inline float luw_nested_load_out(const global fpxx* fi, const uint x, const uint y, const uint z,
                                 const uint dir, const bool next_odd,
                                 const uint nx, const uint ny, const uint nz, const ulong cells) {
	const uint odd = dir & 1u;
	const uint sx = odd ? luw_nested_wrap((int)x + luw_cx(dir), nx) : x;
	const uint sy = odd ? luw_nested_wrap((int)y + luw_cy(dir), ny) : y;
	const uint sz = odd ? luw_nested_wrap((int)z + luw_cz(dir), nz) : z;
	const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
	return load(fi, luw_nested_ddf_offset(sx, sy, sz, slot, nx, ny, cells));
}

inline void luw_nested_store_in(global fpxx* fi, const uint x, const uint y, const uint z,
                                const uint dir, const bool next_odd, const float val,
                                const uint nx, const uint ny, const uint nz, const ulong cells) {
	const uint odd = dir & 1u;
	const uint dx = odd ? x : luw_nested_wrap((int)x - luw_cx(dir), nx);
	const uint dy = odd ? y : luw_nested_wrap((int)y - luw_cy(dir), ny);
	const uint dz = odd ? z : luw_nested_wrap((int)z - luw_cz(dir), nz);
	const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
	store(fi, luw_nested_ddf_offset(dx, dy, dz, slot, nx, ny, cells), val);
}

kernel void luw_nested_vol_prepare(
	global uchar* cf, global uchar* ff,
	const uint c_inner_nx, const uint c_inner_ny,
	const uint c_hx, const uint c_hy, const uint c_nx, const ulong cp,
	const uint f_hx, const uint f_hy, const uint f_nx, const ulong fp,
	const ulong cd, const ulong cg, const ulong fd, const ulong fg,
	volatile global uint* status) {
	const ulong p = (ulong)get_global_id(0);
	const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
	if(p >= total) return;
	const uint cx = (uint)(p % (ulong)c_inner_nx);
	const uint cy = (uint)(p / (ulong)c_inner_nx);
	const ulong c_xy = (ulong)(cx + c_hx) + (ulong)(cy + c_hy) * (ulong)c_nx;
	const ulong coarse = cd * cp + c_xy;
	const ulong ghost = cg * cp + c_xy;
	const ulong f_base = (ulong)(2u * cx + f_hx) + (ulong)(2u * cy + f_hy) * (ulong)f_nx;
	const ulong child[4] = {f_base, f_base + 1ul, f_base + (ulong)f_nx, f_base + (ulong)f_nx + 1ul};

	const uchar c_flag = cf[coarse];
	const bool c_solid = (c_flag & TYPE_S) != 0u;
	const bool c_eq = (c_flag & TYPE_BO) == TYPE_E;
	uint raw_mask = 0u;
	for(uint j = 0u; j < 4u; ++j) {
		if((ff[fd * fp + child[j]] & TYPE_S) == 0u) raw_mask |= 1u << j;
	}
	const uint mask = (!c_solid && (luw_popc4(raw_mask) >= 3u || (c_eq && raw_mask != 0u))) ? raw_mask : 0u;
	const uchar clear_mask = (uchar)(TYPE_BO | TYPE_SU | TYPE_T);
	const uchar new_cf = (uchar)((cf[ghost] & ~clear_mask) | (mask ? TYPE_G : TYPE_S));
	bool changed = (new_cf != cf[ghost]);
	cf[ghost] = new_cf;
	for(uint j = 0u; j < 4u; ++j) {
		const ulong dest = fg * fp + child[j];
		const bool child_open = ((mask >> j) & 1u) != 0u;
		const uchar new_ff = (uchar)((ff[dest] & ~clear_mask) | (child_open ? TYPE_G : TYPE_S));
		if(new_ff != ff[dest]) changed = true;
		ff[dest] = new_ff;
	}
	if(changed) atomic_or(&status[1], 1u);
}

kernel void luw_nested_vol_push_down(
	const global fpxx* c_fi, const global uchar* cf,
	global fpxx* f_fi, const global uchar* ff,
#ifdef TEMPERATURE
	const global fpxx* c_gi, global fpxx* f_gi, const uint has_temp,
#endif
	const uint c_inner_nx, const uint c_inner_ny,
	const uint c_hx, const uint c_hy, const uint c_nx, const uint c_ny, const uint c_nz, const ulong c_cells,
	const uint f_hx, const uint f_hy, const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
	const uint cd, const uint cg, const uint fd, const uint fg,
	const uint c_next_odd, const uint f_next_odd, const uint substep,
	volatile global uint* status) {
	const uint f_inner_nx = 2u * c_inner_nx;
	const uint f_inner_ny = 2u * c_inner_ny;
	const ulong p = (ulong)get_global_id(0);
	const ulong total = (ulong)f_inner_nx * (ulong)f_inner_ny;
	if(p >= total) return;

	const uint fx_in = (uint)(p % (ulong)f_inner_nx);
	const uint fy_in = (uint)(p / (ulong)f_inner_nx);
	const uint fx = fx_in + f_hx;
	const uint fy = fy_in + f_hy;
	const ulong fp = (ulong)f_nx * (ulong)f_ny;
	const ulong cp = (ulong)c_nx * (ulong)c_ny;
	const uchar f_flag = ff[(ulong)fd * fp + (ulong)fx + (ulong)fy * (ulong)f_nx];
	if((f_flag & TYPE_BO) == TYPE_S || (f_flag & TYPE_BO) == TYPE_E) return;

	const bool c_odd = c_next_odd != 0u;
	const bool f_odd = f_next_odd != 0u;

	for(uint b = 0u; b < def_transfers; ++b) {
		const uint dir = luw_mom_face_dir(5u * def_transfers + b);
		const int vx = luw_cx(dir), vy = luw_cy(dir);
		const uint gx = luw_nested_wrap((int)fx - vx, f_nx);
		const uint gy = luw_nested_wrap((int)fy - vy, f_ny);
		if((ff[(ulong)fg * fp + (ulong)gx + (ulong)gy * (ulong)f_nx] & TYPE_SU) != TYPE_G) continue;
		const int px_in = substep == 0u ? (((int)fx_in - vx) >> 1) : ((int)(fx_in >> 1) - vx);
		const int py_in = substep == 0u ? (((int)fy_in - vy) >> 1) : ((int)(fy_in >> 1) - vy);
		uint px = c_hx > 0u ? (uint)(px_in + (int)c_hx) : luw_nested_wrap(px_in, c_nx);
		uint py = c_hy > 0u ? (uint)(py_in + (int)c_hy) : luw_nested_wrap(py_in, c_ny);
		if((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & TYPE_S) != 0u) {
			const int fpx = ((int)fx_in - vx) >> 1;
			const int fpy = ((int)fy_in - vy) >> 1;
			px = c_hx > 0u ? (uint)(fpx + (int)c_hx) : luw_nested_wrap(fpx, c_nx);
			py = c_hy > 0u ? (uint)(fpy + (int)c_hy) : luw_nested_wrap(fpy, c_ny);
			if((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & TYPE_S) != 0u) continue;
		}
		const float val = luw_nested_load_out(c_fi, px, py, cd, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
		if(!isfinite(val)) atomic_or(&status[0], 1u);
		luw_nested_store_in(f_fi, fx, fy, fd, dir, f_odd, val, f_nx, f_ny, f_nz, f_cells);
	}
#ifdef TEMPERATURE
	if(has_temp != 0u) {
		for(uint b = 0u; b < def_q_temp_face; ++b) {
			const uint dir = luw_temp_face_dir(5u * def_q_temp_face + b);
			const int vx = luw_cx(dir), vy = luw_cy(dir);
			const uint gx = luw_nested_wrap((int)fx - vx, f_nx);
			const uint gy = luw_nested_wrap((int)fy - vy, f_ny);
			if((ff[(ulong)fg * fp + (ulong)gx + (ulong)gy * (ulong)f_nx] & TYPE_SU) != TYPE_G) continue;
			const int px_in = substep == 0u ? (((int)fx_in - vx) >> 1) : ((int)(fx_in >> 1) - vx);
			const int py_in = substep == 0u ? (((int)fy_in - vy) >> 1) : ((int)(fy_in >> 1) - vy);
			uint px = c_hx > 0u ? (uint)(px_in + (int)c_hx) : luw_nested_wrap(px_in, c_nx);
			uint py = c_hy > 0u ? (uint)(py_in + (int)c_hy) : luw_nested_wrap(py_in, c_ny);
			if((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & TYPE_S) != 0u) {
				const int fpx = ((int)fx_in - vx) >> 1;
				const int fpy = ((int)fy_in - vy) >> 1;
				px = c_hx > 0u ? (uint)(fpx + (int)c_hx) : luw_nested_wrap(fpx, c_nx);
				py = c_hy > 0u ? (uint)(fpy + (int)c_hy) : luw_nested_wrap(fpy, c_ny);
				if((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & TYPE_S) != 0u) continue;
			}
			const float val = luw_nested_load_out(c_gi, px, py, cd, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
			if(!isfinite(val)) atomic_or(&status[0], 1u);
			luw_nested_store_in(f_gi, fx, fy, fd, dir, f_odd, val, f_nx, f_ny, f_nz, f_cells);
		}
	}
#endif
}

kernel void luw_nested_vol_stage_s0(
	const global fpxx* f_fi, const global uchar* ff,
#ifdef TEMPERATURE
	const global fpxx* f_gi, const uint has_temp, global float* stage_temp,
#endif
	global float* stage_mom, global uchar* stage_closed,
	const uint c_inner_nx, const uint c_inner_ny,
	const uint c_hx, const uint c_hy, const uint c_nx, const uint c_ny,
	const uint f_hx, const uint f_hy, const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
	const uint fd, const uint f_next_odd, volatile global uint* status) {
	const ulong p = (ulong)get_global_id(0);
	const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
	if(p >= total) return;
	const uint cx_in = (uint)(p % (ulong)c_inner_nx);
	const uint cy_in = (uint)(p / (ulong)c_inner_nx);
	const uint cx = cx_in + c_hx;
	const uint cy = cy_in + c_hy;
	const ulong cp = (ulong)c_nx * (ulong)c_ny;
	const ulong c_flat = (ulong)cx + (ulong)cy * (ulong)c_nx;
	const ulong fp = (ulong)f_nx * (ulong)f_ny;
	const uint base_fx = 2u * cx_in + f_hx;
	const uint base_fy = 2u * cy_in + f_hy;
	const bool f_odd = f_next_odd != 0u;

	uint open_mask = 0u, closed_cnt = 0u;
	for(uint ay = 0u; ay < 2u; ++ay) {
		for(uint ax = 0u; ax < 2u; ++ax) {
			const uchar fl = ff[(ulong)fd * fp + (ulong)(base_fx + ax) + (ulong)(base_fy + ay) * (ulong)f_nx];
			if((fl & TYPE_S) == 0u) open_mask |= 1u << (ax + 2u * ay);
			else ++closed_cnt;
		}
	}
	stage_closed[c_flat] = (uchar)closed_cnt;

	for(uint b = 0u; b < def_transfers; ++b) {
		const uint dir = luw_mom_face_dir(4u * def_transfers + b);
		float sum_open = 0.0f;
		for(uint ay = 0u; ay < 2u; ++ay) {
			for(uint ax = 0u; ax < 2u; ++ax) {
				if(((open_mask >> (ax + 2u * ay)) & 1u) == 0u) continue;
				const float fv = luw_nested_load_out(f_fi, base_fx + ax, base_fy + ay, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
				if(!isfinite(fv)) atomic_or(&status[0], 1u);
				sum_open += fv;
			}
		}
		stage_mom[(ulong)b * cp + c_flat] = sum_open;
	}
#ifdef TEMPERATURE
	if(has_temp != 0u) {
		for(uint b = 0u; b < def_q_temp_face; ++b) {
			const uint dir = luw_temp_face_dir(4u * def_q_temp_face + b);
			float sum_open = 0.0f;
			for(uint ay = 0u; ay < 2u; ++ay) {
				for(uint ax = 0u; ax < 2u; ++ax) {
					if(((open_mask >> (ax + 2u * ay)) & 1u) == 0u) continue;
)OCL";
	code += R"OCL(
					const float fv = luw_nested_load_out(f_gi, base_fx + ax, base_fy + ay, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
					if(!isfinite(fv)) atomic_or(&status[0], 1u);
					sum_open += fv;
				}
			}
			stage_temp[(ulong)b * cp + c_flat] = sum_open;
		}
	}
#endif
}

kernel void luw_nested_vol_pack_stage(
	const uint axis, const uint c_nx, const uint c_ny, const uint mom_comp, const uint temp_comp,
	const global float* stage_mom, const global uchar* stage_closed, const global float* stage_temp,
	global float* buf_hi, global float* buf_lo) {
	const uint idx = (uint)get_global_id(0);
	const uint len = axis == 0u ? c_ny : c_nx;
	if(idx >= len) return;
	const ulong cp = (ulong)c_nx * (ulong)c_ny;
	const uint stride_comp = mom_comp + temp_comp + 1u;
	const ulong hi_flat = axis == 0u ? ((ulong)(c_nx - 2u) + (ulong)idx * (ulong)c_nx) : ((ulong)idx + (ulong)(c_ny - 2u) * (ulong)c_nx);
	const ulong lo_flat = axis == 0u ? (1ul + (ulong)idx * (ulong)c_nx) : ((ulong)idx + (ulong)c_nx);
	for(uint k = 0u; k < mom_comp; ++k) {
		buf_hi[(ulong)k * len + idx] = stage_mom[(ulong)k * cp + hi_flat];
		buf_lo[(ulong)k * len + idx] = stage_mom[(ulong)k * cp + lo_flat];
	}
	for(uint k = 0u; k < temp_comp; ++k) {
		buf_hi[(ulong)(mom_comp + k) * len + idx] = stage_temp[(ulong)k * cp + hi_flat];
		buf_lo[(ulong)(mom_comp + k) * len + idx] = stage_temp[(ulong)k * cp + lo_flat];
	}
	buf_hi[(ulong)(stride_comp - 1u) * len + idx] = (float)stage_closed[hi_flat];
	buf_lo[(ulong)(stride_comp - 1u) * len + idx] = (float)stage_closed[lo_flat];
}

kernel void luw_nested_vol_unpack_stage(
	const uint axis, const uint c_nx, const uint c_ny, const uint mom_comp, const uint temp_comp,
	global float* stage_mom, global uchar* stage_closed, global float* stage_temp,
	const global float* buf_hi, const global float* buf_lo) {
	const uint idx = (uint)get_global_id(0);
	const uint len = axis == 0u ? c_ny : c_nx;
	if(idx >= len) return;
	const ulong cp = (ulong)c_nx * (ulong)c_ny;
	const uint stride_comp = mom_comp + temp_comp + 1u;
	const ulong hi_flat = axis == 0u ? ((ulong)(c_nx - 1u) + (ulong)idx * (ulong)c_nx) : ((ulong)idx + (ulong)(c_ny - 1u) * (ulong)c_nx);
	const ulong lo_flat = axis == 0u ? ((ulong)idx * (ulong)c_nx) : (ulong)idx;
	for(uint k = 0u; k < mom_comp; ++k) {
		stage_mom[(ulong)k * cp + hi_flat] = buf_hi[(ulong)k * len + idx];
		stage_mom[(ulong)k * cp + lo_flat] = buf_lo[(ulong)k * len + idx];
	}
	for(uint k = 0u; k < temp_comp; ++k) {
		stage_temp[(ulong)k * cp + hi_flat] = buf_hi[(ulong)(mom_comp + k) * len + idx];
		stage_temp[(ulong)k * cp + lo_flat] = buf_lo[(ulong)(mom_comp + k) * len + idx];
	}
	stage_closed[hi_flat] = (uchar)(buf_hi[(ulong)(stride_comp - 1u) * len + idx] + 0.5f);
	stage_closed[lo_flat] = (uchar)(buf_lo[(ulong)(stride_comp - 1u) * len + idx] + 0.5f);
}

kernel void luw_nested_vol_apply_s1(
	global fpxx* c_fi, const global uchar* cf,
	const global fpxx* f_fi, const global uchar* ff,
#ifdef TEMPERATURE
	global fpxx* c_gi, const global fpxx* f_gi, const uint has_temp, const global float* stage_temp,
#endif
	const global float* stage_mom, const global uchar* stage_closed,
	const uint c_inner_nx, const uint c_inner_ny,
	const uint c_hx, const uint c_hy, const uint c_nx, const uint c_ny, const uint c_nz, const ulong c_cells,
	const uint f_hx, const uint f_hy, const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
	const uint cd, const uint cg, const uint fd,
	const uint c_next_odd, const uint f_next_odd, volatile global uint* status) {
	const ulong p = (ulong)get_global_id(0);
	const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
	if(p >= total) return;
	const uint cx_in = (uint)(p % (ulong)c_inner_nx);
	const uint cy_in = (uint)(p / (ulong)c_inner_nx);
	const uint cx = cx_in + c_hx;
	const uint cy = cy_in + c_hy;
	const ulong cp = (ulong)c_nx * (ulong)c_ny;
	const ulong fp = (ulong)f_nx * (ulong)f_ny;
	const uchar c_flag = cf[(ulong)cd * cp + (ulong)cx + (ulong)cy * (ulong)c_nx];
	if((c_flag & TYPE_BO) == TYPE_S || (c_flag & TYPE_BO) == TYPE_E) return;

	const bool c_odd = c_next_odd != 0u;
	const bool f_odd = f_next_odd != 0u;
	const uint f_inner_nx = 2u * c_inner_nx;
	const uint f_inner_ny = 2u * c_inner_ny;

	for(uint b = 0u; b < def_transfers; ++b) {
		const uint dir = luw_mom_face_dir(4u * def_transfers + b);
		const uint opp = luw_mom_face_dir(5u * def_transfers + b);
		const int vx = luw_cx(dir), vy = luw_cy(dir);
		const uint gx = c_hx > 0u ? (uint)((int)cx - vx) : luw_nested_wrap((int)cx - vx, c_nx);
		const uint gy = c_hy > 0u ? (uint)((int)cy - vy) : luw_nested_wrap((int)cy - vy, c_ny);
		if((cf[(ulong)cg * cp + (ulong)gx + (ulong)gy * (ulong)c_nx] & TYPE_SU) != TYPE_G) continue;

		const ulong s0_flat = (ulong)gx + (ulong)gy * (ulong)c_nx;
		const uint s0_closed = (uint)stage_closed[s0_flat];
		float sum8 = stage_mom[(ulong)b * cp + s0_flat];
		float c_bounce = 0.0f;
		bool have_bounce = false;
		if(s0_closed > 0u) {
			c_bounce = luw_nested_load_out(c_fi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
			have_bounce = true;
			sum8 += (float)s0_closed * c_bounce;
		}
		const int base_fx = 2 * (int)cx_in - vx;
		const int base_fy = 2 * (int)cy_in - vy;
		for(int ay = 0; ay < 2; ++ay) {
			for(int ax = 0; ax < 2; ++ax) {
				const uint sfx = f_hx > 0u ? (uint)(base_fx + ax + (int)f_hx) : luw_nested_wrap(base_fx + ax, f_inner_nx);
				const uint sfy = f_hy > 0u ? (uint)(base_fy + ay + (int)f_hy) : luw_nested_wrap(base_fy + ay, f_inner_ny);
				const uchar ff_cell = ff[(ulong)fd * fp + (ulong)sfx + (ulong)sfy * (ulong)f_nx];
				if((ff_cell & TYPE_S) == 0u) {
					const float fv = luw_nested_load_out(f_fi, sfx, sfy, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
					if(!isfinite(fv)) atomic_or(&status[0], 1u);
					sum8 += fv;
				} else {
					if(!have_bounce) {
						c_bounce = luw_nested_load_out(c_fi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
						have_bounce = true;
					}
					sum8 += c_bounce;
				}
			}
		}
		const float avg8 = 0.125f * sum8;
		if(!isfinite(avg8)) atomic_or(&status[0], 1u);
		luw_nested_store_in(c_fi, cx, cy, cd, dir, c_odd, avg8, c_nx, c_ny, c_nz, c_cells);
	}
#ifdef TEMPERATURE
	if(has_temp != 0u) {
		for(uint b = 0u; b < def_q_temp_face; ++b) {
			const uint dir = luw_temp_face_dir(4u * def_q_temp_face + b);
			const uint opp = luw_temp_face_dir(5u * def_q_temp_face + b);
			const int vx = luw_cx(dir), vy = luw_cy(dir);
			const uint gx = c_hx > 0u ? (uint)((int)cx - vx) : luw_nested_wrap((int)cx - vx, c_nx);
			const uint gy = c_hy > 0u ? (uint)((int)cy - vy) : luw_nested_wrap((int)cy - vy, c_ny);
			if((cf[(ulong)cg * cp + (ulong)gx + (ulong)gy * (ulong)c_nx] & TYPE_SU) != TYPE_G) continue;
			const ulong s0_flat = (ulong)gx + (ulong)gy * (ulong)c_nx;
			const uint s0_closed = (uint)stage_closed[s0_flat];
			float sum8 = stage_temp[(ulong)b * cp + s0_flat];
			float c_bounce = 0.0f;
			bool have_bounce = false;
			if(s0_closed > 0u) {
				c_bounce = luw_nested_load_out(c_gi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
				have_bounce = true;
				sum8 += (float)s0_closed * c_bounce;
			}
			const int base_fx = 2 * (int)cx_in - vx;
			const int base_fy = 2 * (int)cy_in - vy;
			for(int ay = 0; ay < 2; ++ay) {
				for(int ax = 0; ax < 2; ++ax) {
					const uint sfx = f_hx > 0u ? (uint)(base_fx + ax + (int)f_hx) : luw_nested_wrap(base_fx + ax, f_inner_nx);
					const uint sfy = f_hy > 0u ? (uint)(base_fy + ay + (int)f_hy) : luw_nested_wrap(base_fy + ay, f_inner_ny);
					const uchar ff_cell = ff[(ulong)fd * fp + (ulong)sfx + (ulong)sfy * (ulong)f_nx];
					if((ff_cell & TYPE_S) == 0u) {
						const float fv = luw_nested_load_out(f_gi, sfx, sfy, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
						if(!isfinite(fv)) atomic_or(&status[0], 1u);
						sum8 += fv;
					} else {
						if(!have_bounce) {
							c_bounce = luw_nested_load_out(c_gi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
							have_bounce = true;
						}
						sum8 += c_bounce;
					}
				}
			}
			const float avg8 = 0.125f * sum8;
			if(!isfinite(avg8)) atomic_or(&status[0], 1u);
			luw_nested_store_in(c_gi, cx, cy, cd, dir, c_odd, avg8, c_nx, c_ny, c_nz, c_cells);
		}
	}
#endif
}
)OCL";

	return code;
}

} // namespace luw
