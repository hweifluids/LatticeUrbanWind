#include "opencl_kernels.hpp"

namespace luw {

string opencl_c_luw_lbm_kernels() {
	string code;
	code.reserve(65536u);

	code += R"OCL(
// =============================================================================
// FluidX3D 3.5 LUW OpenCL C 1.2+ LBM Kernel Suite
// Runtime-configurable D3Q19/D3Q27, FP16C/FP16S/FP32, D3Q7/D3Q19 thermal,
// Esoteric-Pull, Smagorinsky SGS + near-wall mixing length, Equilibrium Wall
// Model + D3Q27 corner swap + WALL_MODEL_IBM, Buffer Nudging, Top Sponge,
// Free-Slip Outer Boundaries, 2D Tile-Binned Voxelizer, Synthetic VK Inlet.
// =============================================================================

inline float luw_sq(const float x) { return x * x; }

inline uint3 luw_coordinates(const uxx n) {
	const uint t = (uint)(n % (uxx)(def_Nx * def_Ny));
	return (uint3)(t % def_Nx, t / def_Nx, (uint)(n / (uxx)(def_Nx * def_Ny)));
}

inline uxx luw_index(const uint3 xyz) {
	return (uxx)xyz.x + (uxx)(xyz.y + xyz.z * def_Ny) * (uxx)def_Nx;
}

inline float3 luw_position(const uint3 xyz) {
	return (float3)((float)xyz.x + 0.5f - 0.5f * (float)def_Nx,
	                (float)xyz.y + 0.5f - 0.5f * (float)def_Ny,
	                (float)xyz.z + 0.5f - 0.5f * (float)def_Nz);
}

inline bool luw_is_halo_xyz(const uint3 xyz) {
	return ((def_Dx > 1u) && (xyz.x == 0u || xyz.x + 1u >= def_Nx)) ||
	       ((def_Dy > 1u) && (xyz.y == 0u || xyz.y + 1u >= def_Ny)) ||
	       ((def_Dz > 1u) && (xyz.z == 0u || xyz.z + 1u >= def_Nz));
}

inline bool luw_is_halo(const uxx n) {
	return luw_is_halo_xyz(luw_coordinates(n));
}

inline void luw_atomic_add_f(volatile global float* addr, const float val) {
#if defined(cl_nv_compute_capability) && cl_nv_compute_capability>=20
	float ret;
	asm volatile("atom.global.add.f32\t%0,[%1],%2;":"=f"(ret):"l"(addr),"f"(val):"memory");
#elif defined(__opencl_c_ext_fp32_global_atomic_add)
	atomic_fetch_add_explicit((volatile global atomic_float*)addr, val, memory_order_relaxed);
#else
	volatile global uint* uaddr = (volatile global uint*)addr;
	uint old_u = *uaddr;
	for(;;) {
		const float next_f = as_float(old_u) + val;
		const uint next_u = as_uint(next_f);
		const uint prev_u = atomic_cmpxchg(uaddr, old_u, next_u);
		if(prev_u == old_u) break;
		old_u = prev_u;
	}
#endif
}

inline void luw_atomic_max_f(volatile global float* addr, const float val) {
	volatile global uint* uaddr = (volatile global uint*)addr;
	uint old_u = *uaddr;
	while(as_float(old_u) < val) {
		const uint prev_u = atomic_cmpxchg(uaddr, old_u, as_uint(val));
		if(prev_u == old_u) break;
		old_u = prev_u;
	}
}

inline float half_to_float_custom(const ushort x) {
	const uint e = (x & 0x7800u) >> 11;
	const uint m = (x & 0x07FFu) << 12;
	const uint v = as_uint((float)m) >> 23;
	return as_float(((uint)(x & 0x8000u) << 16) |
	                (e != 0u ? ((e + 112u) << 23) | m : 0u) |
	                ((e == 0u && m != 0u) ? (((v - 37u) << 23) | ((m << (150u - v)) & 0x007FF000u)) : 0u));
}

inline ushort float_to_half_custom(const float x) {
	const uint b = as_uint(x) + 0x00000800u;
	const uint e = (b & 0x7F800000u) >> 23;
	const uint m = b & 0x007FFFFFu;
	return (ushort)(((b & 0x80000000u) >> 16) |
	                (e > 112u ? ((((e - 112u) << 11) & 0x7800u) | (m >> 12)) : 0u) |
	                ((e < 113u && e > 100u) ? ((((0x007FF800u + m) >> (124u - e)) + 1u) >> 1) : 0u) |
	                (e > 127u ? 0x7FFFu : 0u));
}

inline ulong luw_index_f(const uxx n, const uint i) {
	return (ulong)i * def_N + (ulong)n;
}

inline int luw_cx(const uint q) {
	const int tbl[27] = {0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 0, 0, 1,-1, 1,-1, 0, 0, 1,-1, 1,-1, 1,-1,-1, 1};
	return tbl[q];
}

inline int luw_cy(const uint q) {
	const int tbl[27] = {0, 0, 0, 1,-1, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 1,-1, 1,-1, 1,-1,-1, 1, 1,-1};
	return tbl[q];
}

inline int luw_cz(const uint q) {
	const int tbl[27] = {0, 0, 0, 0, 0, 1,-1, 0, 0, 1,-1, 1,-1, 0, 0,-1, 1,-1, 1, 1,-1,-1, 1, 1,-1, 1,-1};
	return tbl[q];
}

inline float luw_w(const uint q) {
#if defined(D3Q27)
	return q == 0u ? def_w0 : (q < 7u ? def_ws : (q < 19u ? def_we : def_wc));
#else
	return q == 0u ? def_w0 : (q < 7u ? def_ws : def_we);
#endif
}

typedef struct {
	uxx x0, xp, xm;
	uxx y0, yp, ym;
	uxx z0, zp, zm;
} LuwAxisOffsets;

inline LuwAxisOffsets luw_make_offsets(const uint3 c) {
	const uxx sy = (uxx)def_Nx;
	const uxx sz = (uxx)(def_Nx * def_Ny);
	LuwAxisOffsets o;
	o.x0 = (uxx)c.x;
	o.xp = (c.x + 1u == def_Nx) ? (uxx)0u : (uxx)(c.x + 1u);
	o.xm = (c.x == 0u) ? (uxx)(def_Nx - 1u) : (uxx)(c.x - 1u);
	o.y0 = (uxx)c.y * sy;
	o.yp = ((c.y + 1u == def_Ny) ? (uxx)0u : (uxx)(c.y + 1u)) * sy;
	o.ym = ((c.y == 0u) ? (uxx)(def_Ny - 1u) : (uxx)(c.y - 1u)) * sy;
	o.z0 = (uxx)c.z * sz;
	o.zp = ((c.z + 1u == def_Nz) ? (uxx)0u : (uxx)(c.z + 1u)) * sz;
	o.zm = ((c.z == 0u) ? (uxx)(def_Nz - 1u) : (uxx)(c.z - 1u)) * sz;
	return o;
}

inline uxx luw_neighbor(const LuwAxisOffsets o, const uint q) {
	const int cx = luw_cx(q), cy = luw_cy(q), cz = luw_cz(q);
	const uxx x = cx > 0 ? o.xp : (cx < 0 ? o.xm : o.x0);
	const uxx y = cy > 0 ? o.yp : (cy < 0 ? o.ym : o.y0);
	const uxx z = cz > 0 ? o.zp : (cz < 0 ? o.zm : o.z0);
	return x + y + z;
}

inline bool luw_is_damping_ref_plane(const uint3 c) {
	bool on_plane = false;
#ifdef BUFFER_NUDGING
	if(def_has_west && def_downstream_face != 1) on_plane = on_plane || ((int)c.x == def_west_x);
	if(def_has_east && def_downstream_face != 2) on_plane = on_plane || ((int)c.x == def_east_x);
	if(def_has_south && def_downstream_face != 3) on_plane = on_plane || ((int)c.y == def_south_y);
	if(def_has_north && def_downstream_face != 4) on_plane = on_plane || ((int)c.y == def_north_y);
	if(def_has_top) on_plane = on_plane || ((int)c.z == def_top_z);
#endif
#ifdef TOP_SPONGE
	if(def_has_top) on_plane = on_plane || ((int)c.z == def_top_z);
#endif
	return on_plane;
}

inline bool luw_is_top_sponge_ref_plane(const uint3 c) {
#ifdef TOP_SPONGE
	if(def_has_top) return (int)c.z == def_top_z;
#endif
	return false;
}
)OCL";

	code += R"OCL(
inline float luw_dir_dot(const uint q, const float ax, const float ay, const float az) {
	return (float)luw_cx(q) * ax + (float)luw_cy(q) * ay + (float)luw_cz(q) * az;
}

inline float luw_eq_comp(const float w_rho, const float w_rhom1, const float neg3_u2, const float eu3) {
	return fma(w_rho, fma(0.5f, fma(eu3, eu3, neg3_u2), eu3), w_rhom1);
}

inline float luw_guo_comp(const uint q, const float ux, const float uy, const float uz,
                          const float fx, const float fy, const float fz, const float uF) {
	const float wi = luw_w(q);
	if(q == 0u) return 9.0f * wi * uF;
	const float ef = luw_dir_dot(q, fx, fy, fz);
	const float eu = luw_dir_dot(q, ux, uy, uz);
	return 9.0f * wi * fma(ef, eu + 0.33333334f, uF);
}

inline void luw_reconstruct_moments(const float* f, float* rho_out, float* ux_out, float* uy_out, float* uz_out) {
	float r = f[0];
	for(uint q = 1u; q < def_velocity_set; ++q) r += f[q];
	r += 1.0f;

	float mx = f[1] - f[2] + f[7] - f[8] + f[9] - f[10] + f[13] - f[14] + f[15] - f[16];
	float my = f[3] - f[4] + f[7] - f[8] + f[11] - f[12] + f[14] - f[13] + f[17] - f[18];
	float mz = f[5] - f[6] + f[9] - f[10] + f[11] - f[12] + f[16] - f[15] + f[18] - f[17];
#if defined(D3Q27)
	mx += f[19] - f[20] + f[21] - f[22] + f[23] - f[24] + f[26] - f[25];
	my += f[19] - f[20] + f[21] - f[22] + f[24] - f[23] + f[25] - f[26];
	mz += f[19] - f[20] + f[22] - f[21] + f[23] - f[24] + f[25] - f[26];
#endif
	*rho_out = r;
	*ux_out = mx / r;
	*uy_out = my / r;
	*uz_out = mz / r;
}

inline void luw_eval_feq(const float rho, const float ux, const float uy, const float uz, float* feq) {
	const float rhom1 = rho - 1.0f;
	const float neg3_u2 = -3.0f * (luw_sq(ux) + luw_sq(uy) + luw_sq(uz));
	const float u3x = 3.0f * ux, u3y = 3.0f * uy, u3z = 3.0f * uz;
	feq[0] = def_w0 * fma(rho, 0.5f * neg3_u2, rhom1);
	for(uint q = 1u; q < def_velocity_set; q += 2u) {
		const float wi = luw_w(q);
		const float w_rho = wi * rho, w_rhom1 = wi * rhom1;
		const float eu3 = luw_dir_dot(q, u3x, u3y, u3z);
		feq[q] = luw_eq_comp(w_rho, w_rhom1, neg3_u2, eu3);
		feq[q + 1u] = luw_eq_comp(w_rho, w_rhom1, neg3_u2, -eu3);
	}
}

inline void luw_pull_pop(const uxx cell, const LuwAxisOffsets o, const global fpxx* buf,
                         const uint q_count, const bool odd_step, float* pop) {
	pop[0] = load(buf, luw_index_f(cell, 0u));
	for(uint q = 1u; q < q_count; q += 2u) {
		const uint s_self = odd_step ? q : (q + 1u);
		const uint s_nb   = odd_step ? (q + 1u) : q;
		pop[q]      = load(buf, luw_index_f(cell, s_self));
		pop[q + 1u] = load(buf, luw_index_f(luw_neighbor(o, q), s_nb));
	}
}

inline void luw_push_pop(const uxx cell, const LuwAxisOffsets o, const float* pop,
                         const uint q_count, const bool odd_step, global fpxx* buf) {
	store(buf, luw_index_f(cell, 0u), pop[0]);
	for(uint q = 1u; q < q_count; q += 2u) {
		const uint s_self = odd_step ? q : (q + 1u);
		const uint s_nb   = odd_step ? (q + 1u) : q;
		store(buf, luw_index_f(luw_neighbor(o, q), s_nb), pop[q]);
		store(buf, luw_index_f(cell, s_self), pop[q + 1u]);
	}
}

#ifdef FREE_SLIP_BOUNDARIES
inline void luw_pull_outgoing(const uxx cell, const LuwAxisOffsets o, const global fpxx* buf,
                              const uint q_count, const bool odd_step, float* outgoing) {
	for(uint q = 1u; q < q_count; q += 2u) {
		const uint s_p = odd_step ? q : (q + 1u);
		const uint s_m = odd_step ? (q + 1u) : q;
		outgoing[q]      = load(buf, luw_index_f(luw_neighbor(o, q), s_p));
		outgoing[q + 1u] = load(buf, luw_index_f(cell, s_m));
	}
}

inline void luw_apply_outer_free_slip(const uint3 xyz, const LuwAxisOffsets o, float* pop,
                                      const float* outgoing, const global uchar* flags,
                                      const uint q_count, const bool adiabatic_scalar) {
	const int xg = (int)xyz.x + def_Ox;
	const int yg = (int)xyz.y + def_Oy;
	const int zg = (int)xyz.z + def_Oz;
	const uchar wall_tag = (uchar)(TYPE_S | TYPE_X);
	const uchar wall_mask = (uchar)(TYPE_BO | TYPE_X);
	for(uint q = 1u; q < q_count; ++q) {
		const uchar wf = flags[luw_neighbor(o, q)];
		if((wf & wall_mask) != wall_tag) continue;
		if(adiabatic_scalar && (wf & TYPE_T)) continue;
		const int cx = luw_cx(q), cy = luw_cy(q), cz = luw_cz(q);
		const bool fx = (cx < 0 && xg == 1 && (flags[luw_neighbor(o, 2u)] & wall_mask) == wall_tag) ||
		                (cx > 0 && xg == (int)def_GNx - 2 && (flags[luw_neighbor(o, 1u)] & wall_mask) == wall_tag);
		const bool fy = (cy < 0 && yg == 1 && (flags[luw_neighbor(o, 4u)] & wall_mask) == wall_tag) ||
		                (cy > 0 && yg == (int)def_GNy - 2 && (flags[luw_neighbor(o, 3u)] & wall_mask) == wall_tag);
		const bool fz = (cz < 0 && zg == 1 && (flags[luw_neighbor(o, 6u)] & wall_mask) == wall_tag) ||
		                (cz > 0 && zg == (int)def_GNz - 2 && (flags[luw_neighbor(o, 5u)] & wall_mask) == wall_tag);
		if(!(fx || fy || fz)) continue;
		const int rx = fx ? -cx : cx;
		const int ry = fy ? -cy : cy;
		const int rz = fz ? -cz : cz;
		for(uint k = 1u; k < q_count; ++k) {
			if(luw_cx(k) == rx && luw_cy(k) == ry && luw_cz(k) == rz) {
				pop[k] = outgoing[q];
				break;
			}
		}
	}
}
#endif

#ifdef TEMPERATURE
inline float luw_thermal_w(const uint q) {
#ifdef TEMPERATURE_D3Q19
	return q == 0u ? (1.0f / 3.0f) : (q < 7u ? (1.0f / 18.0f) : (1.0f / 36.0f));
#else
	return q == 0u ? 0.25f : 0.125f;
#endif
}

inline float luw_thermal_eq(const uint q, const float T, const float Tm1, const float ux, const float uy, const float uz) {
#ifdef TEMPERATURE_D3Q19
	const float wi = luw_thermal_w(q);
	const float eu = luw_dir_dot(q, ux, uy, uz);
	return fma(3.0f * wi * T, eu, wi * Tm1);
#else
	if(q == 0u) return fma(0.25f, T, -0.25f);
	const float wsT4 = 0.5f * T;
	const float wsTm1 = 0.125f * Tm1;
	const float u_proj = (q == 1u) ? ux : (q == 2u) ? -ux : (q == 3u) ? uy : (q == 4u) ? -uy : (q == 5u) ? uz : -uz;
	return fma(wsT4, u_proj, wsTm1);
#endif
}

inline void luw_apply_thermal_solid_bc(float* gh, const uxx cell, const LuwAxisOffsets o,
                                       const global uchar* flags, const global float* T,
                                       const global fpxx* gi, const bool odd_step) {
	for(uint q = 1u; q < def_q_temp; q += 2u) {
		const uxx jp = luw_neighbor(o, q);
		const uxx jm = luw_neighbor(o, q + 1u);
		const float wi2 = 2.0f * luw_thermal_w(q);
		const uchar fp = flags[jp];
		const uchar fm = flags[jm];
		const uint sp = odd_step ? q : (q + 1u);
		const uint sm = odd_step ? (q + 1u) : q;
		if(fp & TYPE_S) {
			const float outgoing = load(gi, luw_index_f(jp, sp));
			gh[q + 1u] = (fp & TYPE_T) ? fma(wi2, T[jp] - 1.0f, -outgoing) : outgoing;
		}
		if(fm & TYPE_S) {
			const float outgoing = load(gi, luw_index_f(cell, sm));
			gh[q] = (fm & TYPE_T) ? fma(wi2, T[jm] - 1.0f, -outgoing) : outgoing;
		}
	}
}

kernel void update_temperature_outlet(const global fpxx* gi, global float* T, global uchar* flags,
                                      const ulong t, const int face) {
	const uxx a = (uxx)get_global_id(0);
	uint3 xyz;
	if(face == 1 || face == 2) {
		if(a >= (uxx)def_Ax) return;
		if((face == 1 && !def_has_west) || (face == 2 && !def_has_east)) return;
		xyz = (uint3)((uint)(face == 1 ? def_west_x : def_east_x), (uint)(a % (uxx)def_Ny), (uint)(a / (uxx)def_Ny));
	} else if(face == 3 || face == 4) {
		if(a >= (uxx)def_Ay) return;
		if((face == 3 && !def_has_south) || (face == 4 && !def_has_north)) return;
		xyz = (uint3)((uint)(a % (uxx)def_Nx), (uint)(face == 3 ? def_south_y : def_north_y), (uint)(a / (uxx)def_Nx));
	} else {
		return;
	}
	if(luw_is_halo_xyz(xyz)) return;
	const uxx n = luw_index(xyz);
	const uchar flagsn = flags[n];
	if((flagsn & TYPE_BO) != TYPE_E) return;
	const int xg = (int)xyz.x + def_Ox;
	const int zg = (int)xyz.z + def_Oz;
	if(zg <= 0 || zg >= (int)def_GNz - 1) return;
	if((face == 3 || face == 4) && (xg <= 0 || xg >= (int)def_GNx - 1)) return;
	uint3 inner_xyz = xyz;
	if(face == 1) ++inner_xyz.x;
	else if(face == 2) --inner_xyz.x;
	else if(face == 3) ++inner_xyz.y;
	else --inner_xyz.y;
	if(inner_xyz.x >= def_Nx || inner_xyz.y >= def_Ny) return;
	const uxx inner = luw_index(inner_xyz);
	const uchar fi_in = flags[inner];
	if((fi_in & TYPE_BO) == TYPE_S || (fi_in & TYPE_SU) == TYPE_G) return;
	float Tin;
	if(fi_in & TYPE_T) {
		Tin = T[inner];
	} else {
		const LuwAxisOffsets io = luw_make_offsets(inner_xyz);
		const bool odd_step = (t & 1ul) != 0ul;
		float gh[def_q_temp];
		luw_pull_pop(inner, io, gi, def_q_temp, odd_step, gh);
		luw_apply_thermal_solid_bc(gh, inner, io, flags, T, gi, odd_step);
		Tin = 1.0f;
		for(uint i = 0u; i < def_q_temp; ++i) Tin += gh[i];
	}
	T[n] = Tin;
	flags[n] = (uchar)(flagsn | TYPE_T);
}
#endif
)OCL";

	code += R"OCL(
#ifdef WALL_MODEL
inline bool luw_wm_solid(const uchar flag) {
	return (flag & (TYPE_BO | TYPE_X)) == TYPE_S;
}

inline float luw_wm_stress_factor(const float ut, const bool smooth, const float cd) {
	if(!smooth) return cd * ut;
	const float nu = def_wm_nu;
	if(0.5f * ut <= def_wm_re_laminar * nu) return 2.0f * nu;
	float utau = sqrt(2.0f * nu * ut);
	for(uint k = 0u; k < 6u; ++k) {
		const float L = log(0.5f * utau / nu) + def_wm_log_E;
		utau = fmax(utau - (utau * L - def_wm_kappa * ut) / (L + 1.0f), 0.5f * utau);
	}
	return utau * utau / ut;
}

inline uint luw_wm_reverse(const uint q) {
	return q + 1u - 2u * (1u - (q & 1u));
}

#if defined(D3Q27)
inline void luw_wm_corner_swap(const uint faces, float* fhn, const LuwAxisOffsets o,
                               const global uchar* flags, float* dp) {
	const uint corner_face[12] = {0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 4u, 5u, 5u};
	const uint corner_P[12] = {25u, 24u, 19u, 21u, 23u, 26u, 19u, 21u, 21u, 26u, 19u, 23u};
	const uint corner_M[12] = {20u, 22u, 26u, 23u, 20u, 22u, 24u, 25u, 20u, 24u, 22u, 25u};
	uint candidate = 0u, seen = 0u, shared = 0u;
	for(uint q = 0u; q < 12u; ++q) {
		if(((faces >> corner_face[q]) & 1u) == 0u) continue;
		if(!luw_wm_solid(flags[luw_neighbor(o, luw_wm_reverse(corner_P[q]))]) ||
		   !luw_wm_solid(flags[luw_neighbor(o, luw_wm_reverse(corner_M[q]))])) continue;
		candidate |= 1u << q;
		const uint links = (1u << (corner_P[q] - 19u)) | (1u << (corner_M[q] - 19u));
		shared |= seen & links;
		seen |= links;
	}
	for(uint q = 0u; q < 12u; ++q) {
		const uint P = corner_P[q], M = corner_M[q];
		if(((candidate >> q) & 1u) == 0u || (shared & ((1u << (P - 19u)) | (1u << (M - 19u)))) != 0u) continue;
		const float a = fhn[M], b = fhn[P];
		fhn[P] = a;
		fhn[M] = b;
		dp[0] += (a - b) * (float)(luw_cx(P) - luw_cx(M));
		dp[1] += (a - b) * (float)(luw_cy(P) - luw_cy(M));
		dp[2] += (a - b) * (float)(luw_cz(P) - luw_cz(M));
	}
}
#endif

inline void luw_apply_wall_model(float* fhn, const LuwAxisOffsets o, const global uchar* flags,
                                 const uint ibm_face_mask, const float rhon,
                                 float* uxn, float* uyn, float* uzn) {
	const uint faces = (uint)luw_wm_solid(flags[o.xp + o.y0 + o.z0]) |
	                   ((uint)luw_wm_solid(flags[o.xm + o.y0 + o.z0]) << 1) |
	                   ((uint)luw_wm_solid(flags[o.x0 + o.yp + o.z0]) << 2) |
	                   ((uint)luw_wm_solid(flags[o.x0 + o.ym + o.z0]) << 3) |
	                   ((uint)luw_wm_solid(flags[o.x0 + o.y0 + o.zp]) << 4) |
	                   ((uint)luw_wm_solid(flags[o.x0 + o.y0 + o.zm]) << 5);
	if(faces == 0u) return;
	const uint ibm_faces = faces & ibm_face_mask;
	const uint pair_face[12] = {0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 4u, 5u, 5u};
	const uint pair_P[12] = {14u, 16u, 7u, 9u, 13u, 18u, 7u, 11u, 15u, 17u, 9u, 11u};
	const uint pair_M[12] = {8u, 10u, 13u, 15u, 8u, 12u, 14u, 17u, 10u, 12u, 16u, 18u};
	const uint pair_b[12] = {1u, 2u, 1u, 2u, 0u, 2u, 0u, 2u, 0u, 1u, 0u, 1u};
	const uint pair_conflict[12] = {0x050u, 0x500u, 0x050u, 0x500u, 0x005u, 0xA00u,
	                                0x005u, 0xA00u, 0x00Au, 0x0A0u, 0x00Au, 0x0A0u};
	uint candidate = 0u;
	for(uint q = 0u; q < 12u; ++q) {
		if(((faces >> pair_face[q]) & 1u) == 0u) continue;
		if(luw_wm_solid(flags[luw_neighbor(o, luw_wm_reverse(pair_P[q]))]) &&
		   luw_wm_solid(flags[luw_neighbor(o, luw_wm_reverse(pair_M[q]))]))
			candidate |= 1u << q;
	}
	uint active = 0u;
	for(uint q = 0u; q < 12u; ++q) {
		if(((candidate >> q) & 1u) != 0u && (candidate & pair_conflict[q]) == 0u)
			active |= 1u << q;
	}
	if(active == 0u) return;

	float dp[3] = {0.0f, 0.0f, 0.0f};
	for(uint q = 0u; q < 12u; ++q) {
		if(((active >> q) & 1u) == 0u) continue;
		const uint P = pair_P[q], M = pair_M[q];
		const float a = fhn[M], b = fhn[P];
		fhn[P] = a;
		fhn[M] = b;
		dp[pair_b[q]] += 2.0f * (a - b);
	}
#if defined(D3Q27)
	{
		uint edge_faces = 0u;
		for(uint f = 0u; f < 6u; ++f) edge_faces |= (uint)((active & (3u << (2u * f))) != 0u) << f;
		luw_wm_corner_swap(edge_faces, fhn, o, flags, dp);
	}
#endif
	const float rho_inv = 1.0f / rhon;
	const float usx = fma(dp[0], rho_inv, *uxn);
	const float usy = fma(dp[1], rho_inv, *uyn);
	const float usz = fma(dp[2], rho_inv, *uzn);
	for(uint f = 0u; f < 6u; ++f) {
		if((active & (3u << (2u * f))) == 0u || ((ibm_faces >> f) & 1u) != 0u) continue;
		const uint a = f >> 1;
		const float ut = a == 0u ? sqrt(usy * usy + usz * usz)
		               : a == 1u ? sqrt(usx * usx + usz * usz)
		                         : sqrt(usx * usx + usy * usy);
		const float k = rhon * (f == 5u ? luw_wm_stress_factor(ut, def_wm_smooth_h != 0, def_wm_cd_h)
		                                : luw_wm_stress_factor(ut, def_wm_smooth_v != 0, def_wm_cd_v));
		for(uint q = 2u * f; q < 2u * f + 2u; ++q) {
			if(((active >> q) & 1u) == 0u) continue;
			const uint b = pair_b[q];
			const float T = k * (b == 0u ? usx : b == 1u ? usy : usz);
			fhn[pair_P[q]] -= 0.5f * T;
			fhn[pair_M[q]] += 0.5f * T;
			dp[b] -= T;
		}
	}
	*uxn = fma(dp[0], rho_inv, *uxn);
	*uyn = fma(dp[1], rho_inv, *uyn);
	*uzn = fma(dp[2], rho_inv, *uzn);
}
#endif

#ifdef SUBGRID
#ifdef WALL_MODEL_SGS
inline float luw_sgs_prefactor_at(const uint3 xyz, const global ushort* wall_model_surface) {
	const uint zs = (uint)wall_model_surface[xyz.x + xyz.y * def_Nx];
	const float zw = (float)((int)xyz.z + def_Oz - (int)zs) + 0.5f;
	if(zs == 0xFFFFu || zw <= 0.0f || zw >= def_wm_sgs_layers) return def_sgs_prefactor;
	return fmax(def_sgs_prefactor, 25.4558441f * luw_sq(def_wm_kappa * zw));
}
#endif

inline float luw_compute_sgs_tau_eff(const float* f, const float rho, const float ux, const float uy, const float uz,
                                     const float fx, const float fy, const float fz, const float prefactor) {
#ifdef SUBGRID_FIXED_EDDY_VISCOSITY
	return def_tau + 3.0f * def_sgs_fixed_nu_t;
#else
	const float shifted_p = (rho - 1.0f) * 0.3333333333333333f;
	float Hxx = f[1] + f[2] + f[7] + f[8] + f[9] + f[10] + f[13] + f[14] + f[15] + f[16] - fma(rho, ux * ux, shifted_p);
	float Hyy = f[3] + f[4] + f[7] + f[8] + f[11] + f[12] + f[13] + f[14] + f[17] + f[18] - fma(rho, uy * uy, shifted_p);
	float Hzz = f[5] + f[6] + f[9] + f[10] + f[11] + f[12] + f[15] + f[16] + f[17] + f[18] - fma(rho, uz * uz, shifted_p);
	float Hxy = f[7] + f[8] - f[13] - f[14] - rho * ux * uy;
	float Hxz = f[9] + f[10] - f[15] - f[16] - rho * ux * uz;
	float Hyz = f[11] + f[12] - f[17] - f[18] - rho * uy * uz;
#if defined(D3Q27)
	const float k_ppp = f[19] + f[20], k_ppm = f[21] + f[22], k_pmp = f[23] + f[24], k_mpp = f[25] + f[26];
	const float k_all = (k_ppp + k_ppm) + (k_pmp + k_mpp);
	Hxx += k_all; Hyy += k_all; Hzz += k_all;
	Hxy += (k_ppp + k_ppm) - (k_pmp + k_mpp);
	Hxz += (k_ppp + k_pmp) - (k_ppm + k_mpp);
	Hyz += (k_ppp + k_mpp) - (k_ppm + k_pmp);
#endif
#ifdef VOLUME_FORCE
	Hxx = fma(ux, fx, Hxx);
	Hyy = fma(uy, fy, Hyy);
	Hzz = fma(uz, fz, Hzz);
	Hxy = fma(0.5f, fma(ux, fy, uy * fx), Hxy);
	Hxz = fma(0.5f, fma(ux, fz, uz * fx), Hxz);
	Hyz = fma(0.5f, fma(uy, fz, uz * fy), Hyz);
#endif
	const float Q = luw_sq(Hxx) + luw_sq(Hyy) + luw_sq(Hzz) + 2.0f * (luw_sq(Hxy) + luw_sq(Hxz) + luw_sq(Hyz));
	return 0.5f * (def_tau + sqrt(luw_sq(def_tau) + prefactor * sqrt(Q) / rho));
#endif
}
#endif

#ifdef BUFFER_NUDGING
inline void luw_apply_buffer_nudging(const uxx cell, const uint3 xyz, const LuwAxisOffsets o,
                                     const global float* u, const global float* buffer_rate,
                                     const float rhon, const float uxn, const float uyn, const float uzn,
                                     float* fxn, float* fyn, float* fzn) {
	const int xg = (int)xyz.x + def_Ox;
	const int yg = (int)xyz.y + def_Oy;
	const int zg = (int)xyz.z + def_Oz;
	const int nbuf = (int)def_buffer_cells;
	const int dw = xg;
	const int de = (int)(def_GNx - 1u) - xg;
	const int ds = yg;
	const int dn = (int)(def_GNy - 1u) - yg;
	const int dt = (int)(def_GNz - 1u) - zg;
	const bool in_w = (def_downstream_face != 1) && def_has_west && dw >= 0 && dw <= nbuf;
	const bool in_e = (def_downstream_face != 2) && def_has_east && de >= 0 && de <= nbuf;
	const bool in_s = (def_downstream_face != 3) && def_has_south && ds >= 0 && ds <= nbuf;
	const bool in_n = (def_downstream_face != 4) && def_has_north && dn >= 0 && dn <= nbuf;
	const bool in_t = def_has_top && dt >= 0 && dt <= nbuf;
	if(!(in_w || in_e || in_s || in_n || in_t)) return;
	uint d_min = def_buffer_cells + 1u;
	uxx n_ref = cell;
	if(in_w && (uint)dw < d_min) { d_min = (uint)dw; n_ref = (uxx)def_west_x + o.y0 + o.z0; }
	if(in_e && (uint)de < d_min) { d_min = (uint)de; n_ref = (uxx)def_east_x + o.y0 + o.z0; }
	if(in_s && (uint)ds < d_min) { d_min = (uint)ds; n_ref = o.x0 + (uxx)def_south_y * (uxx)def_Nx + o.z0; }
	if(in_n && (uint)dn < d_min) { d_min = (uint)dn; n_ref = o.x0 + (uxx)def_north_y * (uxx)def_Nx + o.z0; }
	if(in_t && (uint)dt < d_min) { d_min = (uint)dt; n_ref = o.x0 + o.y0 + (uxx)def_top_z * (uxx)(def_Nx * def_Ny); }
	const float rate = buffer_rate[d_min];
	*fxn += rhon * rate * (u[n_ref] - uxn);
	*fyn += rhon * rate * (u[def_N + (ulong)n_ref] - uyn);
	if(def_buffer_nudge_z != 0) *fzn += rhon * rate * (u[2ul * def_N + (ulong)n_ref] - uzn);
}
#endif
)OCL";

	code += R"OCL(
kernel void initialize(global fpxx* fi, const global float* rho, global float* u, global uchar* flags
#ifdef VOLUME_FORCE
	, const float fx, const float fy, const float fz
	, const float omega_x, const float omega_y, const float omega_z
#ifdef TEMPERATURE
	, const float buoyancy_gx, const float buoyancy_gy, const float buoyancy_gz
#endif
#endif
#ifdef FORCE_FIELD
	, const global float* F, const uint read_force_field
#endif
#ifdef TEMPERATURE
	, global fpxx* gi, const global float* T
#endif
) {
	const uxx n = (uxx)get_global_id(0);
	if(n >= (uxx)def_N) return;
	const uint3 xyz = luw_coordinates(n);
	if(luw_is_halo_xyz(xyz)) return;
	const LuwAxisOffsets o = luw_make_offsets(xyz);
	const uchar flagsn = flags[n];
	const uchar flagsn_bo = flagsn & TYPE_BO;
	if(flagsn_bo == TYPE_S) {
		u[n] = 0.0f;
		u[def_N + (ulong)n] = 0.0f;
		u[2ul * def_N + (ulong)n] = 0.0f;
	}
	const float rhon = rho[n];
	const float uxn = u[n];
	const float uyn = u[def_N + (ulong)n];
	const float uzn = u[2ul * def_N + (ulong)n];
	float feq[def_velocity_set];
	luw_eval_feq(rhon, uxn, uyn, uzn, feq);
#if defined(EQUILIBRIUM_BOUNDARIES) && defined(VOLUME_FORCE)
	if(flagsn_bo == TYPE_E) {
		float fxn = fx - 2.0f * rhon * (omega_y * uzn - omega_z * uyn);
		float fyn = fy - 2.0f * rhon * (omega_z * uxn - omega_x * uzn);
		float fzn = fz - 2.0f * rhon * (omega_x * uyn - omega_y * uxn);
#ifdef FORCE_FIELD
		if(read_force_field != 0u) {
			fxn += F[n];
			fyn += F[def_N + (ulong)n];
			fzn += F[2ul * def_N + (ulong)n];
		}
#endif
#ifdef TEMPERATURE
		const float dT = T[n] - def_T_ref;
		fxn -= buoyancy_gx * def_beta * dT;
		fyn -= buoyancy_gy * def_beta * dT;
		fzn -= buoyancy_gz * def_beta * dT;
#endif
		const float uF = -0.33333334f * fma(uxn, fxn, fma(uyn, fyn, uzn * fzn));
		for(uint q = 0u; q < def_velocity_set; ++q) {
			const float Si = luw_guo_comp(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
			feq[q] = fma(-0.5f, Si, feq[q]);
		}
	}
#endif
#ifdef TEMPERATURE
	{
		const float Tn = T[n];
		const float Tm1 = Tn - 1.0f;
		store(gi, luw_index_f(n, 0u), luw_thermal_eq(0u, Tn, Tm1, uxn, uyn, uzn));
		for(uint q = 1u; q < def_q_temp; q += 2u) {
			const float gp = luw_thermal_eq(q, Tn, Tm1, uxn, uyn, uzn);
			const float gm = luw_thermal_eq(q + 1u, Tn, Tm1, uxn, uyn, uzn);
			store(gi, luw_index_f(luw_neighbor(o, q), q + 1u), gp);
			store(gi, luw_index_f(n, q), gm);
		}
	}
#endif
	luw_push_pop(n, o, feq, def_velocity_set, true, fi);
}

kernel void stream_collide(global fpxx* fi, global float* rho, global float* u, global uchar* flags, const ulong t,
	const float fx, const float fy, const float fz,
	const float omega_x, const float omega_y, const float omega_z
#ifdef TEMPERATURE
	, const float buoyancy_gx, const float buoyancy_gy, const float buoyancy_gz
#endif
#ifdef FORCE_FIELD
	, const global float* F, const uint read_force_field
#endif
	, const uint write_macros
#ifdef TEMPERATURE
	, global fpxx* gi, global float* T
#endif
#ifdef SURFACE_IBM
	, const global float* F_ibm, const global uchar* surface_ibm_active
#endif
#ifdef WALL_MODEL_SGS
	, const global ushort* wall_model_surface
#endif
#ifdef BUFFER_NUDGING
	, const global float* buffer_rate
#endif
#ifdef TOP_SPONGE
	, const global float* sponge_rate
#endif
) {
	const uxx n = (uxx)get_global_id(0);
	if(n >= (uxx)def_N) return;
	const uint3 xyz = luw_coordinates(n);
	if(luw_is_halo_xyz(xyz)) return;
	const uchar flagsn = flags[n];
	const uchar flagsn_bo = flagsn & TYPE_BO;
	const uchar flagsn_su = flagsn & TYPE_SU;
	if(flagsn_bo == TYPE_S || flagsn_su == TYPE_G) return;

	const LuwAxisOffsets o = luw_make_offsets(xyz);
	const bool odd_step = (t & 1ul) != 0ul;
	float fhn[def_velocity_set];
	luw_pull_pop(n, o, fi, def_velocity_set, odd_step, fhn);

#ifdef FREE_SLIP_BOUNDARIES
	{
		float outgoing[def_velocity_set];
		outgoing[0] = fhn[0];
		luw_pull_outgoing(n, o, fi, def_velocity_set, odd_step, outgoing);
		luw_apply_outer_free_slip(xyz, o, fhn, outgoing, flags, def_velocity_set, false);
	}
#endif

	float rhon, uxn, uyn, uzn;
#ifdef EQUILIBRIUM_BOUNDARIES
	const bool is_eq = (flagsn_bo == TYPE_E);
	if(is_eq) {
		rhon = rho[n];
		uxn = u[n];
		uyn = u[def_N + (ulong)n];
		uzn = u[2ul * def_N + (ulong)n];
	} else
#else
	const bool is_eq = false;
#endif
	{
		luw_reconstruct_moments(fhn, &rhon, &uxn, &uyn, &uzn);
#ifdef WALL_MODEL
#ifdef WALL_MODEL_IBM
		const uint ibm_face_mask = (uint)surface_ibm_active[n] >> 1u;
#else
		const uint ibm_face_mask = 0u;
#endif
		luw_apply_wall_model(fhn, o, flags, ibm_face_mask, rhon, &uxn, &uyn, &uzn);
#endif
	}

	float fxn = fx - 2.0f * rhon * (omega_y * uzn - omega_z * uyn);
	float fyn = fy - 2.0f * rhon * (omega_z * uxn - omega_x * uzn);
	float fzn = fz - 2.0f * rhon * (omega_x * uyn - omega_y * uxn);

#ifdef BUFFER_NUDGING
	if(!is_eq) luw_apply_buffer_nudging(n, xyz, o, u, buffer_rate, rhon, uxn, uyn, uzn, &fxn, &fyn, &fzn);
#endif

#ifdef TOP_SPONGE
	bool in_top_sponge = false;
	float sponge_sigma = 0.0f;
	uxx sponge_ref = n;
	if(def_has_top && !is_eq) {
		const int d_t = (int)(def_GNz - 2u) - ((int)xyz.z + def_Oz);
		if(d_t >= 0 && d_t < (int)def_sponge_cells) {
			in_top_sponge = true;
			sponge_sigma = sponge_rate[d_t];
			sponge_ref = o.x0 + o.y0 + (uxx)def_top_z * (uxx)(def_Nx * def_Ny);
			fxn += rhon * sponge_sigma * (u[sponge_ref] - uxn);
			fyn += rhon * sponge_sigma * (u[def_N + (ulong)sponge_ref] - uyn);
			fzn += rhon * sponge_sigma * (u[2ul * def_N + (ulong)sponge_ref] - uzn);
		}
	}
#endif

#ifdef FORCE_FIELD
	if(read_force_field != 0u) {
		fxn += F[n];
		fyn += F[def_N + (ulong)n];
		fzn += F[2ul * def_N + (ulong)n];
	}
#endif

#ifdef SURFACE_IBM
	if(surface_ibm_active[n] != (uchar)0u) {
		fxn += F_ibm[n];
		fyn += F_ibm[def_N + (ulong)n];
		fzn += F_ibm[2ul * def_N + (ulong)n];
	}
#endif

#ifdef TEMPERATURE
	float ghn[def_q_temp];
	float Tn;
	{
		luw_pull_pop(n, o, gi, def_q_temp, odd_step, ghn);
		luw_apply_thermal_solid_bc(ghn, n, o, flags, T, gi, odd_step);
#ifdef FREE_SLIP_BOUNDARIES
		{
			float tout[def_q_temp];
			tout[0] = ghn[0];
			luw_pull_outgoing(n, o, gi, def_q_temp, odd_step, tout);
			luw_apply_outer_free_slip(xyz, o, ghn, tout, flags, def_q_temp, true);
		}
#endif
		if(flagsn & TYPE_T) {
			Tn = T[n];
		} else {
			Tn = 0.0f;
			for(uint q = 0u; q < def_q_temp; ++q) Tn += ghn[q];
			Tn += 1.0f;
		}
#ifdef TOP_SPONGE
		if(in_top_sponge && (flagsn & TYPE_T) == 0u) Tn = fma(sponge_sigma, T[sponge_ref] - Tn, Tn);
#endif
		const float dT = Tn - def_T_ref;
		fxn -= buoyancy_gx * def_beta * dT;
		fyn -= buoyancy_gy * def_beta * dT;
		fzn -= buoyancy_gz * def_beta * dT;
	}
#endif

#ifdef VOLUME_FORCE
	if(is_eq) {
		uxn = clamp(uxn, -def_c, def_c);
		uyn = clamp(uyn, -def_c, def_c);
		uzn = clamp(uzn, -def_c, def_c);
	} else {
		const float inv_2rho = 0.5f / rhon;
		uxn = clamp(fma(fxn, inv_2rho, uxn), -def_c, def_c);
		uyn = clamp(fma(fyn, inv_2rho, uyn), -def_c, def_c);
		uzn = clamp(fma(fzn, inv_2rho, uzn), -def_c, def_c);
	}
#else
	uxn = clamp(uxn, -def_c, def_c);
	uyn = clamp(uyn, -def_c, def_c);
	uzn = clamp(uzn, -def_c, def_c);
#endif

#ifdef SUBGRID
#ifdef WALL_MODEL_SGS
	const float sgs_pref = luw_sgs_prefactor_at(xyz, wall_model_surface);
#else
	const float sgs_pref = def_sgs_prefactor;
#endif
	const float tau_eff = luw_compute_sgs_tau_eff(fhn, rhon, uxn, uyn, uzn, fxn, fyn, fzn, sgs_pref);
#endif

#ifdef TEMPERATURE
	{
		const float Tm1 = Tn - 1.0f;
		const bool fixed_T = (flagsn & TYPE_T) != 0u;
#ifdef SUBGRID_SCALAR
		const float w_T = 1.0f / fma(tau_eff - def_tau, def_sgs_scalar_tau_factor, 1.0f / def_w_T);
#else
		const float w_T = def_w_T;
#endif
		const float om_wT = 1.0f - w_T;
#ifdef UPDATE_FIELDS
		if(!fixed_T && (write_macros != 0u || luw_is_top_sponge_ref_plane(xyz))) T[n] = Tn;
#endif
		const float geq0 = luw_thermal_eq(0u, Tn, Tm1, uxn, uyn, uzn);
		store(gi, luw_index_f(n, 0u), fixed_T ? geq0 : fma(om_wT, ghn[0], w_T * geq0));
		for(uint q = 1u; q < def_q_temp; q += 2u) {
			const float geq_p = luw_thermal_eq(q, Tn, Tm1, uxn, uyn, uzn);
			const float geq_m = luw_thermal_eq(q + 1u, Tn, Tm1, uxn, uyn, uzn);
			const float gp = fixed_T ? geq_p : fma(om_wT, ghn[q], w_T * geq_p);
			const float gm = fixed_T ? geq_m : fma(om_wT, ghn[q + 1u], w_T * geq_m);
			const uint s_self = odd_step ? q : (q + 1u);
			const uint s_nb   = odd_step ? (q + 1u) : q;
			store(gi, luw_index_f(luw_neighbor(o, q), s_nb), gp);
			store(gi, luw_index_f(n, s_self), gm);
		}
	}
#endif

#ifdef UPDATE_FIELDS
	if(!is_eq && (write_macros != 0u || luw_is_damping_ref_plane(xyz))) {
		rho[n] = rhon;
		u[n] = uxn;
		u[def_N + (ulong)n] = uyn;
		u[2ul * def_N + (ulong)n] = uzn;
	}
#endif

	const float rhom1 = rhon - 1.0f;
	const float neg3_u2 = -3.0f * (luw_sq(uxn) + luw_sq(uyn) + luw_sq(uzn));
	const float u3x = 3.0f * uxn, u3y = 3.0f * uyn, u3z = 3.0f * uzn;
#ifdef VOLUME_FORCE
	const float uF = -0.33333334f * fma(uxn, fxn, fma(uyn, fyn, uzn * fzn));
#else
	const float uF = 0.0f;
#endif
#ifdef SUBGRID
	const float w = 1.0f / tau_eff;
#else
	const float w = def_w;
#endif

#if defined(SRT)
	const float om_w = 1.0f - w;
	const float c_tau = fma(w, -0.5f, 1.0f);
	{
		const float feq0 = def_w0 * fma(rhon, 0.5f * neg3_u2, rhom1);
#ifdef VOLUME_FORCE
		const float F0 = 9.0f * def_w0 * uF;
		const float out0 = is_eq ? fma(-0.5f, F0, feq0) : fma(om_w, fhn[0], fma(w, feq0, F0 * c_tau));
#else
		const float out0 = is_eq ? feq0 : fma(om_w, fhn[0], w * feq0);
#endif
		store(fi, luw_index_f(n, 0u), out0);
	}
	for(uint q = 1u; q < def_velocity_set; q += 2u) {
		const float wi = luw_w(q);
		const float w_rho = wi * rhon, w_rhom1 = wi * rhom1;
		const float eu3 = luw_dir_dot(q, u3x, u3y, u3z);
		const float feq_p = luw_eq_comp(w_rho, w_rhom1, neg3_u2, eu3);
		const float feq_m = luw_eq_comp(w_rho, w_rhom1, neg3_u2, -eu3);
#ifdef VOLUME_FORCE
		const float F_p = luw_guo_comp(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
		const float F_m = luw_guo_comp(q + 1u, uxn, uyn, uzn, fxn, fyn, fzn, uF);
)OCL";
	code += R"OCL(
		const float out_p = is_eq ? fma(-0.5f, F_p, feq_p) : fma(om_w, fhn[q], fma(w, feq_p, F_p * c_tau));
		const float out_m = is_eq ? fma(-0.5f, F_m, feq_m) : fma(om_w, fhn[q + 1u], fma(w, feq_m, F_m * c_tau));
#else
		const float out_p = is_eq ? feq_p : fma(om_w, fhn[q], w * feq_p);
		const float out_m = is_eq ? feq_m : fma(om_w, fhn[q + 1u], w * feq_m);
#endif
		const uint s_self = odd_step ? q : (q + 1u);
		const uint s_nb   = odd_step ? (q + 1u) : q;
		store(fi, luw_index_f(luw_neighbor(o, q), s_nb), out_p);
		store(fi, luw_index_f(n, s_self), out_m);
	}
#elif defined(TRT)
	const float wp = w;
	const float wm = 1.0f / (def_trt_magic / (1.0f / w - 0.5f) + 0.5f);
	const float hwp = 0.5f * wp, hwm = 0.5f * wm;
	const float c_tp = fma(wp, -0.25f, 0.5f), c_tm = fma(wm, -0.25f, 0.5f);
	{
		const float feq0 = def_w0 * fma(rhon, 0.5f * neg3_u2, rhom1);
#ifdef VOLUME_FORCE
		const float F0 = 9.0f * def_w0 * uF;
		const float F0t = fma(c_tp, F0 + F0, 0.0f);
		const float out0 = is_eq ? fma(-0.5f, F0, feq0) : fma(wp, feq0 - fhn[0], fhn[0] + F0t);
#else
		const float out0 = is_eq ? feq0 : fma(wp, feq0 - fhn[0], fhn[0]);
#endif
		store(fi, luw_index_f(n, 0u), out0);
	}
	for(uint q = 1u; q < def_velocity_set; q += 2u) {
		const float wi = luw_w(q);
		const float w_rho = wi * rhon, w_rhom1 = wi * rhom1;
		const float eu3 = luw_dir_dot(q, u3x, u3y, u3z);
		const float feq_p = luw_eq_comp(w_rho, w_rhom1, neg3_u2, eu3);
		const float feq_m = luw_eq_comp(w_rho, w_rhom1, neg3_u2, -eu3);
		const float fp = fhn[q], fm = fhn[q + 1u];
#ifdef VOLUME_FORCE
		const float F_p = luw_guo_comp(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
		const float F_m = luw_guo_comp(q + 1u, uxn, uyn, uzn, fxn, fyn, fzn, uF);
		const float sp = fma(c_tp, F_p + F_m, c_tm * (F_p - F_m));
		const float sm = fma(c_tp, F_m + F_p, c_tm * (F_m - F_p));
		const float out_p = is_eq ? fma(-0.5f, F_p, feq_p) : fma(hwp, feq_p - fp + feq_m - fm, fma(hwm, feq_p - feq_m - fp + fm, fp + sp));
		const float out_m = is_eq ? fma(-0.5f, F_m, feq_m) : fma(hwp, feq_m - fm + feq_p - fp, fma(hwm, feq_m - feq_p - fm + fp, fm + sm));
#else
		const float out_p = is_eq ? feq_p : fma(hwp, feq_p - fp + feq_m - fm, fma(hwm, feq_p - feq_m - fp + fm, fp));
		const float out_m = is_eq ? feq_m : fma(hwp, feq_m - fm + feq_p - fp, fma(hwm, feq_m - feq_p - fm + fp, fm));
#endif
		const uint s_self = odd_step ? q : (q + 1u);
		const uint s_nb   = odd_step ? (q + 1u) : q;
		store(fi, luw_index_f(luw_neighbor(o, q), s_nb), out_p);
		store(fi, luw_index_f(n, s_self), out_m);
	}
#endif
}
)OCL";

	code += R"OCL(
kernel void update_fields(const global fpxx* fi, global float* rho, global float* u, const global uchar* flags,
	const ulong t, const float fx, const float fy, const float fz,
	const float omega_x, const float omega_y, const float omega_z
#ifdef TEMPERATURE
	, const float buoyancy_gx, const float buoyancy_gy, const float buoyancy_gz
#endif
#ifdef FORCE_FIELD
	, const global float* F, const uint read_force_field
#endif
#ifdef TEMPERATURE
	, const global fpxx* gi, global float* T
#endif
#ifdef SUBGRID
	, const uint write_fields, const uint collect_sgs
	, volatile global float* sgs_bucket_sum, volatile global float* sgs_bucket_max, volatile global uint* sgs_bucket_count
#endif
#ifdef SURFACE_IBM
	, const global float* F_ibm, const global ulong* ibm_active_cells, const ulong ibm_active_count, const uint ibm_indexed_mode
#endif
#ifdef WALL_MODEL_SGS
	, const global ushort* wall_model_surface
#endif
#ifdef WALL_MODEL_IBM
	, const global uchar* wall_model_ibm_mask
#endif
#ifdef BUFFER_NUDGING
	, const global float* buffer_rate
#endif
#ifdef TOP_SPONGE
	, const global float* sponge_rate
#endif
) {
	const uxx work_item = (uxx)get_global_id(0);
#ifdef SURFACE_IBM
	const uxx n = ibm_indexed_mode != 0u
	            ? (work_item < (uxx)ibm_active_count ? (uxx)ibm_active_cells[work_item] : (uxx)def_N)
	            : work_item;
#else
	const uxx n = work_item;
#endif
#ifdef SUBGRID
	float sampled_nu_t = 0.0f, sampled_rho_nu_t = 0.0f;
	uint sampled_count = 0u;
	if(n < (uxx)def_N) {
		const uint3 xyz = luw_coordinates(n);
		if(!luw_is_halo_xyz(xyz)) {
#else
	if(n >= (uxx)def_N) return;
	const uint3 xyz = luw_coordinates(n);
	if(luw_is_halo_xyz(xyz)) return;
#endif
		const uchar flagsn = flags[n];
		const uchar flagsn_bo = flagsn & TYPE_BO;
		const uchar flagsn_su = flagsn & TYPE_SU;
#ifdef SUBGRID
		if(flagsn_bo != TYPE_S && flagsn_su != TYPE_G) {
#else
		if(flagsn_bo == TYPE_S || flagsn_su == TYPE_G) return;
#endif
			const LuwAxisOffsets o = luw_make_offsets(xyz);
			const bool odd_step = (t & 1ul) != 0ul;
			float fhn[def_velocity_set];
			luw_pull_pop(n, o, fi, def_velocity_set, odd_step, fhn);
#ifdef FREE_SLIP_BOUNDARIES
			{
				float outgoing[def_velocity_set];
				outgoing[0] = fhn[0];
				luw_pull_outgoing(n, o, fi, def_velocity_set, odd_step, outgoing);
				luw_apply_outer_free_slip(xyz, o, fhn, outgoing, flags, def_velocity_set, false);
			}
#endif
			float rhon, uxn, uyn, uzn;
#ifdef EQUILIBRIUM_BOUNDARIES
			const bool is_eq = (flagsn_bo == TYPE_E);
			if(is_eq) {
				rhon = rho[n];
				uxn = u[n];
				uyn = u[def_N + (ulong)n];
				uzn = u[2ul * def_N + (ulong)n];
			} else
#else
			const bool is_eq = false;
#endif
			{
				luw_reconstruct_moments(fhn, &rhon, &uxn, &uyn, &uzn);
#ifdef WALL_MODEL
#ifdef WALL_MODEL_IBM
				const uint ibm_face_mask = (uint)wall_model_ibm_mask[n] >> 1u;
#else
				const uint ibm_face_mask = 0u;
#endif
				luw_apply_wall_model(fhn, o, flags, ibm_face_mask, rhon, &uxn, &uyn, &uzn);
#endif
			}
			float fxn = fx - 2.0f * rhon * (omega_y * uzn - omega_z * uyn);
			float fyn = fy - 2.0f * rhon * (omega_z * uxn - omega_x * uzn);
			float fzn = fz - 2.0f * rhon * (omega_x * uyn - omega_y * uxn);
#ifdef BUFFER_NUDGING
			if(!is_eq) luw_apply_buffer_nudging(n, xyz, o, u, buffer_rate, rhon, uxn, uyn, uzn, &fxn, &fyn, &fzn);
#endif
#ifdef TOP_SPONGE
			bool in_top_sponge = false;
			float sponge_sigma = 0.0f;
			uxx sponge_ref = n;
			if(def_has_top && !is_eq) {
				const int d_t = (int)(def_GNz - 2u) - ((int)xyz.z + def_Oz);
				if(d_t >= 0 && d_t < (int)def_sponge_cells) {
					in_top_sponge = true;
					sponge_sigma = sponge_rate[d_t];
					sponge_ref = o.x0 + o.y0 + (uxx)def_top_z * (uxx)(def_Nx * def_Ny);
					fxn += rhon * sponge_sigma * (u[sponge_ref] - uxn);
					fyn += rhon * sponge_sigma * (u[def_N + (ulong)sponge_ref] - uyn);
					fzn += rhon * sponge_sigma * (u[2ul * def_N + (ulong)sponge_ref] - uzn);
				}
			}
#endif
#ifdef FORCE_FIELD
			if(read_force_field != 0u) {
				fxn += F[n];
				fyn += F[def_N + (ulong)n];
				fzn += F[2ul * def_N + (ulong)n];
			}
#endif
#ifdef SURFACE_IBM
			fxn += F_ibm[n];
			fyn += F_ibm[def_N + (ulong)n];
			fzn += F_ibm[2ul * def_N + (ulong)n];
#endif
#ifdef TEMPERATURE
			{
				float ghn[def_q_temp];
				luw_pull_pop(n, o, gi, def_q_temp, odd_step, ghn);
				luw_apply_thermal_solid_bc(ghn, n, o, flags, T, gi, odd_step);
#ifdef FREE_SLIP_BOUNDARIES
				{
					float tout[def_q_temp];
					tout[0] = ghn[0];
					luw_pull_outgoing(n, o, gi, def_q_temp, odd_step, tout);
					luw_apply_outer_free_slip(xyz, o, ghn, tout, flags, def_q_temp, true);
				}
#endif
				float Tn;
				if(flagsn & TYPE_T) {
					Tn = T[n];
				} else {
					Tn = 0.0f;
					for(uint q = 0u; q < def_q_temp; ++q) Tn += ghn[q];
					Tn += 1.0f;
#ifdef SUBGRID
					if(write_fields != 0u)
#endif
						T[n] = Tn;
				}
#ifdef TOP_SPONGE
				if(in_top_sponge && (flagsn & TYPE_T) == 0u) {
					Tn = fma(sponge_sigma, T[sponge_ref] - Tn, Tn);
#ifdef SUBGRID
					if(write_fields != 0u)
#endif
						T[n] = Tn;
				}
#endif
				const float dT = Tn - def_T_ref;
				fxn -= buoyancy_gx * def_beta * dT;
				fyn -= buoyancy_gy * def_beta * dT;
				fzn -= buoyancy_gz * def_beta * dT;
			}
#endif
#ifdef VOLUME_FORCE
			if(is_eq) {
				uxn = clamp(uxn, -def_c, def_c);
				uyn = clamp(uyn, -def_c, def_c);
				uzn = clamp(uzn, -def_c, def_c);
			} else {
				const float inv_2rho = 0.5f / rhon;
				uxn = clamp(fma(fxn, inv_2rho, uxn), -def_c, def_c);
				uyn = clamp(fma(fyn, inv_2rho, uyn), -def_c, def_c);
				uzn = clamp(fma(fzn, inv_2rho, uzn), -def_c, def_c);
			}
#else
			uxn = clamp(uxn, -def_c, def_c);
			uyn = clamp(uyn, -def_c, def_c);
			uzn = clamp(uzn, -def_c, def_c);
#endif
#ifdef SUBGRID
			if(collect_sgs != 0u && !is_eq) {
#ifdef WALL_MODEL_SGS
				const float sgs_pref = luw_sgs_prefactor_at(xyz, wall_model_surface);
#else
				const float sgs_pref = def_sgs_prefactor;
#endif
				const float tau_eff = luw_compute_sgs_tau_eff(fhn, rhon, uxn, uyn, uzn, fxn, fyn, fzn, sgs_pref);
				sampled_nu_t = (tau_eff - def_tau) * 0.3333333333333333f;
				sampled_rho_nu_t = rhon * sampled_nu_t;
				sampled_count = 1u;
			}
			if(write_fields != 0u) {
#endif
				if(!is_eq) {
					rho[n] = rhon;
					u[n] = uxn;
					u[def_N + (ulong)n] = uyn;
					u[2ul * def_N + (ulong)n] = uzn;
				}
#ifdef SUBGRID
			}
		}
		}
	}
	if(collect_sgs != 0u) {
		const uint lid = (uint)get_local_id(0);
		local float s_nu[cl_workgroup_size];
		local float s_rnu[cl_workgroup_size];
		local float m_nu[cl_workgroup_size];
		local float m_rnu[cl_workgroup_size];
		local uint s_cnt[cl_workgroup_size];
		s_nu[lid] = sampled_nu_t;
		s_rnu[lid] = sampled_rho_nu_t;
		m_nu[lid] = sampled_nu_t;
		m_rnu[lid] = sampled_rho_nu_t;
		s_cnt[lid] = sampled_count;
		barrier(CLK_LOCAL_MEM_FENCE);
		for(uint stride = cl_workgroup_size / 2u; stride > 0u; stride >>= 1u) {
			if(lid < stride) {
				s_nu[lid] += s_nu[lid + stride];
				s_rnu[lid] += s_rnu[lid + stride];
				m_nu[lid] = fmax(m_nu[lid], m_nu[lid + stride]);
				m_rnu[lid] = fmax(m_rnu[lid], m_rnu[lid + stride]);
				s_cnt[lid] += s_cnt[lid + stride];
			}
			barrier(CLK_LOCAL_MEM_FENCE);
		}
		if(lid == 0u && s_cnt[0] > 0u) {
			const uint b = ((uint)get_group_id(0)) & (def_sgs_buckets - 1u);
			luw_atomic_add_f(&sgs_bucket_sum[b], s_nu[0]);
			luw_atomic_add_f(&sgs_bucket_sum[def_sgs_buckets + b], s_rnu[0]);
			luw_atomic_max_f(&sgs_bucket_max[b], m_nu[0]);
			luw_atomic_max_f(&sgs_bucket_max[def_sgs_buckets + b], m_rnu[0]);
			atomic_add(&sgs_bucket_count[b], s_cnt[0]);
		}
	}
#endif
}
)OCL";

	code += R"OCL(
// =============================================================================
// Multi-domain halo pack/unpack (momentum, thermal, fused fi_gi, macros, flags)
// =============================================================================

inline uint luw_get_area(const uint dir) {
	return dir == 0u ? def_Ax : (dir == 1u ? def_Ay : def_Az);
}

inline uint3 luw_face_coord(const uint flat, const uint axis, const uint plane_coord) {
	if(axis == 0u) return (uint3)(plane_coord, flat % def_Ny, flat / def_Ny);
	if(axis == 1u) return (uint3)(flat % def_Nx, plane_coord, flat / def_Nx);
	return (uint3)(flat % def_Nx, flat / def_Nx, plane_coord);
}

inline uint luw_mom_face_dir(const uint slot) {
	const uchar tbl[2u * 3u * def_transfers] = {
#if defined(D3Q27)
		1, 7, 13, 9, 15, 19, 26, 21, 23,
		2, 8, 14, 10, 16, 20, 25, 22, 24,
		3, 7, 14, 11, 17, 19, 24, 21, 25,
		4, 8, 13, 12, 18, 20, 23, 22, 26,
		5, 9, 16, 11, 18, 19, 22, 23, 25,
		6, 10, 15, 12, 17, 20, 21, 24, 26
#else
		1, 7, 13, 9, 15,
		2, 8, 14, 10, 16,
		3, 7, 14, 11, 17,
		4, 8, 13, 12, 18,
		5, 9, 16, 11, 18,
		6, 10, 15, 12, 17
#endif
	};
	return (uint)tbl[slot];
}

inline void luw_pack_mom_side(const uint flat, const uint area, const uint3 xyz, const uint side,
                              const bool odd_step, global fpxx_copy* dst, const global fpxx_copy* fi) {
	const uxx cell = luw_index(xyz);
	const LuwAxisOffsets o = luw_make_offsets(xyz);
	for(uint b = 0u; b < def_transfers; ++b) {
		const uint dir = luw_mom_face_dir(side * def_transfers + b);
		const uxx src_cell = (dir & 1u) ? luw_neighbor(o, dir) : cell;
		const uint src_slot = odd_step ? ((dir & 1u) ? (dir + 1u) : (dir - 1u)) : dir;
		dst[(ulong)b * (ulong)area + (ulong)flat] = fi[luw_index_f(src_cell, src_slot)];
	}
}

inline void luw_unpack_mom_side(const uint flat, const uint area, const uint3 xyz, const uint side,
                                const bool odd_step, const global fpxx_copy* src, global fpxx_copy* fi) {
	const uxx cell = luw_index(xyz);
	const LuwAxisOffsets o = luw_make_offsets(xyz);
	for(uint b = 0u; b < def_transfers; ++b) {
		const uint dir = luw_mom_face_dir(side * def_transfers + b);
		const uxx dst_cell = (dir & 1u) ? cell : luw_neighbor(o, dir - 1u);
		const uint dst_slot = odd_step ? dir : ((dir & 1u) ? (dir + 1u) : (dir - 1u));
		fi[luw_index_f(dst_cell, dst_slot)] = src[(ulong)b * (ulong)area + (ulong)flat];
	}
}

kernel void transfer_extract_fi(const uint axis, const ulong t, global fpxx_copy* buf_p, global fpxx_copy* buf_m,
                                const global fpxx_copy* fi) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const bool odd_step = (t & 1ul) != 0ul;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 2u;
	luw_pack_mom_side(flat, area, luw_face_coord(flat, axis, hi), 2u * axis + 0u, odd_step, buf_p, fi);
	luw_pack_mom_side(flat, area, luw_face_coord(flat, axis, 1u), 2u * axis + 1u, odd_step, buf_m, fi);
}

kernel void transfer__insert_fi(const uint axis, const ulong t, const global fpxx_copy* buf_p, const global fpxx_copy* buf_m,
                                global fpxx_copy* fi) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const bool odd_step = (t & 1ul) != 0ul;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 1u;
	luw_unpack_mom_side(flat, area, luw_face_coord(flat, axis, hi), 2u * axis + 0u, odd_step, buf_p, fi);
	luw_unpack_mom_side(flat, area, luw_face_coord(flat, axis, 0u), 2u * axis + 1u, odd_step, buf_m, fi);
}

kernel void transfer_extract_rho_u_flags(const uint axis, const ulong t, global char* buf_p, global char* buf_m,
                                         const global float* rho, const global float* u, const global uchar* flags) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 2u;
	const uxx np = luw_index(luw_face_coord(flat, axis, hi));
	const uxx nm = luw_index(luw_face_coord(flat, axis, 1u));
	((global float*)buf_p)[flat] = rho[np];
	((global float*)buf_p)[area + flat] = u[np];
	((global float*)buf_p)[2u * area + flat] = u[def_N + (ulong)np];
	((global float*)buf_p)[3u * area + flat] = u[2ul * def_N + (ulong)np];
	((global uchar*)buf_p)[16u * area + flat] = flags[np];
	((global float*)buf_m)[flat] = rho[nm];
	((global float*)buf_m)[area + flat] = u[nm];
	((global float*)buf_m)[2u * area + flat] = u[def_N + (ulong)nm];
	((global float*)buf_m)[3u * area + flat] = u[2ul * def_N + (ulong)nm];
	((global uchar*)buf_m)[16u * area + flat] = flags[nm];
}

kernel void transfer__insert_rho_u_flags(const uint axis, const ulong t, const global char* buf_p, const global char* buf_m,
                                         global float* rho, global float* u, global uchar* flags) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 1u;
	const uxx np = luw_index(luw_face_coord(flat, axis, hi));
	const uxx nm = luw_index(luw_face_coord(flat, axis, 0u));
	rho[np] = ((const global float*)buf_p)[flat];
	u[np] = ((const global float*)buf_p)[area + flat];
	u[def_N + (ulong)np] = ((const global float*)buf_p)[2u * area + flat];
	u[2ul * def_N + (ulong)np] = ((const global float*)buf_p)[3u * area + flat];
	flags[np] = ((const global uchar*)buf_p)[16u * area + flat];
	rho[nm] = ((const global float*)buf_m)[flat];
	u[nm] = ((const global float*)buf_m)[area + flat];
	u[def_N + (ulong)nm] = ((const global float*)buf_m)[2u * area + flat];
	u[2ul * def_N + (ulong)nm] = ((const global float*)buf_m)[3u * area + flat];
	flags[nm] = ((const global uchar*)buf_m)[16u * area + flat];
}

kernel void transfer_extract_flags(const uint axis, const ulong t, global uchar* buf_p, global uchar* buf_m,
                                   const global uchar* flags) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 2u;
	buf_p[flat] = flags[luw_index(luw_face_coord(flat, axis, hi))];
	buf_m[flat] = flags[luw_index(luw_face_coord(flat, axis, 1u))];
}

kernel void transfer__insert_flags(const uint axis, const ulong t, const global uchar* buf_p, const global uchar* buf_m,
                                   global uchar* flags) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 1u;
	flags[luw_index(luw_face_coord(flat, axis, hi))] = buf_p[flat];
	flags[luw_index(luw_face_coord(flat, axis, 0u))] = buf_m[flat];
}

#ifdef FORCE_FIELD
kernel void transfer_extract_F(const uint axis, const ulong t, global float* buf_p, global float* buf_m,
                               const global float* F) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 2u;
	const uxx np = luw_index(luw_face_coord(flat, axis, hi));
	const uxx nm = luw_index(luw_face_coord(flat, axis, 1u));
	buf_p[flat] = F[np]; buf_p[area + flat] = F[def_N + (ulong)np]; buf_p[2u * area + flat] = F[2ul * def_N + (ulong)np];
	buf_m[flat] = F[nm]; buf_m[area + flat] = F[def_N + (ulong)nm]; buf_m[2u * area + flat] = F[2ul * def_N + (ulong)nm];
}

kernel void transfer__insert_F(const uint axis, const ulong t, const global float* buf_p, const global float* buf_m,
                               global float* F) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 1u;
	const uxx np = luw_index(luw_face_coord(flat, axis, hi));
	const uxx nm = luw_index(luw_face_coord(flat, axis, 0u));
	F[np] = buf_p[flat]; F[def_N + (ulong)np] = buf_p[area + flat]; F[2ul * def_N + (ulong)np] = buf_p[2u * area + flat];
	F[nm] = buf_m[flat]; F[def_N + (ulong)nm] = buf_m[area + flat]; F[2ul * def_N + (ulong)nm] = buf_m[2u * area + flat];
}
#endif

#ifdef TEMPERATURE
inline uint luw_temp_face_dir(const uint slot) {
#ifdef TEMPERATURE_D3Q19
	const uchar tbl[30] = {1, 7, 13, 9, 15, 2, 8, 14, 10, 16, 3, 7, 14, 11, 17,
	                       4, 8, 13, 12, 18, 5, 9, 16, 11, 18, 6, 10, 15, 12, 17};
	return (uint)tbl[slot];
#else
	return slot + 1u;
#endif
}

inline void luw_pack_temp_side(const uint flat, const uint area, const uint3 xyz, const uint side,
                               const bool odd_step, global fpxx_copy* dst, const global fpxx_copy* gi) {
	const uxx cell = luw_index(xyz);
	const LuwAxisOffsets o = luw_make_offsets(xyz);
	for(uint b = 0u; b < def_q_temp_face; ++b) {
		const uint dir = luw_temp_face_dir(side * def_q_temp_face + b);
		const uxx src_cell = (dir & 1u) ? luw_neighbor(o, dir) : cell;
		const uint src_slot = odd_step ? ((dir & 1u) ? (dir + 1u) : (dir - 1u)) : dir;
		dst[(ulong)b * (ulong)area + (ulong)flat] = gi[luw_index_f(src_cell, src_slot)];
	}
}

inline void luw_unpack_temp_side(const uint flat, const uint area, const uint3 xyz, const uint side,
                                 const bool odd_step, const global fpxx_copy* src, global fpxx_copy* gi) {
	const uxx cell = luw_index(xyz);
	const LuwAxisOffsets o = luw_make_offsets(xyz);
	for(uint b = 0u; b < def_q_temp_face; ++b) {
		const uint dir = luw_temp_face_dir(side * def_q_temp_face + b);
		const uxx dst_cell = (dir & 1u) ? cell : luw_neighbor(o, dir - 1u);
		const uint dst_slot = odd_step ? dir : ((dir & 1u) ? (dir + 1u) : (dir - 1u));
		gi[luw_index_f(dst_cell, dst_slot)] = src[(ulong)b * (ulong)area + (ulong)flat];
	}
}

)OCL";
	code += R"OCL(
kernel void transfer_extract_gi(const uint axis, const ulong t, global fpxx_copy* buf_p, global fpxx_copy* buf_m,
                                const global fpxx_copy* gi) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const bool odd_step = (t & 1ul) != 0ul;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 2u;
	luw_pack_temp_side(flat, area, luw_face_coord(flat, axis, hi), 2u * axis + 0u, odd_step, buf_p, gi);
	luw_pack_temp_side(flat, area, luw_face_coord(flat, axis, 1u), 2u * axis + 1u, odd_step, buf_m, gi);
}

kernel void transfer__insert_gi(const uint axis, const ulong t, const global fpxx_copy* buf_p, const global fpxx_copy* buf_m,
                                global fpxx_copy* gi) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const bool odd_step = (t & 1ul) != 0ul;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 1u;
	luw_unpack_temp_side(flat, area, luw_face_coord(flat, axis, hi), 2u * axis + 0u, odd_step, buf_p, gi);
	luw_unpack_temp_side(flat, area, luw_face_coord(flat, axis, 0u), 2u * axis + 1u, odd_step, buf_m, gi);
}

kernel void transfer_extract_fi_gi(const uint axis, const ulong t, global fpxx_copy* buf_p, global fpxx_copy* buf_m,
                                   const global fpxx_copy* fi, const global fpxx_copy* gi) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const bool odd_step = (t & 1ul) != 0ul;
	const ulong toff = (ulong)def_transfers * (ulong)area;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 2u;
	const uint3 cp = luw_face_coord(flat, axis, hi);
	const uint3 cm = luw_face_coord(flat, axis, 1u);
	luw_pack_mom_side(flat, area, cp, 2u * axis + 0u, odd_step, buf_p, fi);
	luw_pack_temp_side(flat, area, cp, 2u * axis + 0u, odd_step, buf_p + toff, gi);
	luw_pack_mom_side(flat, area, cm, 2u * axis + 1u, odd_step, buf_m, fi);
	luw_pack_temp_side(flat, area, cm, 2u * axis + 1u, odd_step, buf_m + toff, gi);
}

kernel void transfer__insert_fi_gi(const uint axis, const ulong t, const global fpxx_copy* buf_p, const global fpxx_copy* buf_m,
                                   global fpxx_copy* fi, global fpxx_copy* gi) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const bool odd_step = (t & 1ul) != 0ul;
	const ulong toff = (ulong)def_transfers * (ulong)area;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 1u;
	const uint3 cp = luw_face_coord(flat, axis, hi);
	const uint3 cm = luw_face_coord(flat, axis, 0u);
	luw_unpack_mom_side(flat, area, cp, 2u * axis + 0u, odd_step, buf_p, fi);
	luw_unpack_temp_side(flat, area, cp, 2u * axis + 0u, odd_step, buf_p + toff, gi);
	luw_unpack_mom_side(flat, area, cm, 2u * axis + 1u, odd_step, buf_m, fi);
	luw_unpack_temp_side(flat, area, cm, 2u * axis + 1u, odd_step, buf_m + toff, gi);
}

kernel void transfer_extract_T(const uint axis, const ulong t, global float* buf_p, global float* buf_m,
                               const global float* T) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 2u;
	buf_p[flat] = T[luw_index(luw_face_coord(flat, axis, hi))];
	buf_m[flat] = T[luw_index(luw_face_coord(flat, axis, 1u))];
}

kernel void transfer__insert_T(const uint axis, const ulong t, const global float* buf_p, const global float* buf_m,
                               global float* T) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(axis);
	if(flat >= area) return;
	const uint hi = (axis == 0u ? def_Nx : (axis == 1u ? def_Ny : def_Nz)) - 1u;
	T[luw_index(luw_face_coord(flat, axis, hi))] = buf_p[flat];
	T[luw_index(luw_face_coord(flat, axis, 0u))] = buf_m[flat];
}
#endif
)OCL";

	code += R"OCL(
// =============================================================================
// Mesh Voxelizer (unbinned + 2D tile-binned + finalize_voxelize_and) & VK Inlet
// =============================================================================

inline void luw_voxelize_test_tri(const uint i, const global float* p0, const global float* p1, const global float* p2,
                                  const float3 r_origin, const float3 r_dir,
                                  uint* hit_pos, uint* hit_neg, float* distances) {
	const uint tx = 3u * i;
	const float3 a = (float3)(p0[tx], p0[tx + 1u], p0[tx + 2u]);
	const float3 b = (float3)(p1[tx], p1[tx + 1u], p1[tx + 2u]);
	const float3 c = (float3)(p2[tx], p2[tx + 1u], p2[tx + 2u]);
	const float3 e1 = b - a, e2 = c - a, rv = r_origin - a;
	const float3 hv = cross(r_dir, e2);
	const float3 qv = cross(rv, e1);
	const float det = dot(e1, hv);
	const float inv_det = 1.0f / det;
	const float bary_u = inv_det * dot(rv, hv);
	const float bary_v = inv_det * dot(r_dir, qv);
	const float dist = inv_det * dot(e2, qv);
	if(det != 0.0f && bary_u >= 0.0f && bary_u < 1.0f && bary_v >= 0.0f && bary_u + bary_v < 1.0f) {
		if(dist > 0.0f) {
			if(*hit_pos < 64u && dist < 65536.0f) distances[*hit_pos] = dist;
			++(*hit_pos);
		} else {
			++(*hit_neg);
		}
	}
}

inline void luw_voxelize_apply_ray(const uint direction, const uint3 xyz, const float3 domain_offset,
                                   const global float* bbu, const uint hit_pos, const uint hit_neg,
                                   float* distances, global fpxx* fi, global float* u, global uchar* flags,
                                   const ulong t, const uchar flag) {
	const float x1 = bbu[4], y1 = bbu[5], z1 = bbu[6];
	const float cx = bbu[7], cy = bbu[8], cz = bbu[9];
	const float ux = bbu[10], uy = bbu[11], uz = bbu[12];
	const float rx = bbu[13], ry = bbu[14], rz = bbu[15];
	const uint sort_count = min(hit_pos, 64u);
	for(uint i = 1u; i < sort_count; ++i) {
		const float key = distances[i];
		int k = (int)i - 1;
		while(k >= 0 && distances[k] > key) { distances[k + 1] = distances[k]; --k; }
		distances[k + 1] = key;
	}
	bool inside = ((hit_pos & 1u) != 0u) && ((hit_neg & 1u) != 0u);
	const bool set_u = (luw_sq(ux) + luw_sq(uy) + luw_sq(uz) + luw_sq(rx) + luw_sq(ry) + luw_sq(rz)) > 0.0f;
	uint cursor = (uint)((hit_pos & 1u) != (hit_neg & 1u));
	const uint h0 = direction == 0u ? xyz.x : (direction == 1u ? xyz.y : xyz.z);
	const uint hmax = direction == 0u ? (uint)clamp((int)x1 - def_Ox, 0, (int)def_Nx)
	                : direction == 1u ? (uint)clamp((int)y1 - def_Oy, 0, (int)def_Ny)
	                                  : (uint)clamp((int)z1 - def_Oz, 0, (int)def_Nz);
	const float hmesh = hit_pos > 0u ? ((float)h0 + distances[min(hit_pos - 1u, 63u)]) : (float)h0;
	const bool odd_step = (t & 1ul) != 0ul;
	for(uint h = h0; h < hmax; ++h) {
		const float ray_tol = 8.0f * 1.1920928955078125e-7f * fmax(1.0f, fmax(fabs((float)h), fabs(hmesh)));
		while(cursor < hit_pos && (float)h > (float)h0 + distances[min(cursor, 63u)] + ray_tol) {
			inside = !inside;
			++cursor;
		}
		inside = inside && (cursor < hit_pos && (float)h < hmesh - ray_tol);
		const uint3 c_cur = (uint3)(direction == 0u ? h : xyz.x, direction == 1u ? h : xyz.y, direction == 2u ? h : xyz.z);
		const uxx cell = luw_index(c_cur);
		uchar fl = flags[cell];
		const float3 p = luw_position(c_cur) + domain_offset;
		const float3 u_set = (float3)(ux, uy, uz) + cross((float3)(cx, cy, cz) - p, (float3)(rx, ry, rz));
		if(inside) {
			fl = (uchar)((fl & ~TYPE_BO) | flag);
			if(set_u && flag == TYPE_S) {
				u[cell] = u_set.x;
				u[def_N + (ulong)cell] = u_set.y;
				u[2ul * def_N + (ulong)cell] = u_set.z;
			}
		} else if((fl & TYPE_BO) == TYPE_S) {
			const float3 un = (float3)(u[cell], u[def_N + (ulong)cell], u[2ul * def_N + (ulong)cell]);
			if(un.x == u_set.x && un.y == u_set.y && un.z == u_set.z) {
				if(set_u) {
					const LuwAxisOffsets co = luw_make_offsets(c_cur);
					float feq[def_velocity_set];
					luw_eval_feq(1.0f, un.x, un.y, un.z, feq);
					luw_push_pop(cell, co, feq, def_velocity_set, odd_step, fi);
				}
				fl = ((fl & TYPE_BO) == TYPE_BO) ? (uchar)(fl & ~TYPE_BO) : (uchar)(fl & ~flag);
			}
		}
		flags[cell] = fl;
	}
}

kernel void voxelize_mesh(const uint direction, global fpxx* fi, global float* u, global uchar* flags,
                          const ulong t, const uchar flag, const global float* p0, const global float* p1,
                          const global float* p2, const global float* bbu) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(direction);
	if(flat >= area) return;
	const uint tri_count = as_uint(bbu[0]);
	const float x0 = bbu[1], y0 = bbu[2], z0 = bbu[3];
	const float x1 = bbu[4], y1 = bbu[5], z1 = bbu[6];
	const uint3 xyz = direction == 0u ? (uint3)((uint)clamp((int)x0 - def_Ox, 0, (int)def_Nx - 1), flat % def_Ny, flat / def_Ny)
	                : direction == 1u ? (uint3)(flat / def_Nz, (uint)clamp((int)y0 - def_Oy, 0, (int)def_Ny - 1), flat % def_Nz)
	                                  : (uint3)(flat % def_Nx, flat / def_Nx, (uint)clamp((int)z0 - def_Oz, 0, (int)def_Nz - 1));
	const float3 domain_offset = (float3)(0.5f * (float)((int)def_Nx + 2 * def_Ox) - 0.5f,
	                                      0.5f * (float)((int)def_Ny + 2 * def_Oy) - 0.5f,
	                                      0.5f * (float)((int)def_Nz + 2 * def_Oz) - 0.5f);
	const float3 r_origin = luw_position(xyz) + domain_offset;
	const float3 r_dir = (float3)((float)(direction == 0u), (float)(direction == 1u), (float)(direction == 2u));
	const bool outside = direction == 0u ? (r_origin.y < y0 || r_origin.z < z0 || r_origin.y >= y1 || r_origin.z >= z1)
	                   : direction == 1u ? (r_origin.x < x0 || r_origin.z < z0 || r_origin.x >= x1 || r_origin.z >= z1)
	                                     : (r_origin.x < x0 || r_origin.y < y0 || r_origin.x >= x1 || r_origin.y >= y1);
	if(outside) return;
	uint hit_pos = 0u, hit_neg = 0u;
	float distances[64];
	for(uint i = 0u; i < tri_count; ++i) luw_voxelize_test_tri(i, p0, p1, p2, r_origin, r_dir, &hit_pos, &hit_neg, distances);
	luw_voxelize_apply_ray(direction, xyz, domain_offset, bbu, hit_pos, hit_neg, distances, fi, u, flags, t, flag);
}

kernel void voxelize_mesh_binned(const uint direction, global fpxx* fi, global float* u, global uchar* flags,
                                 const ulong t, const uchar flag, const global float* p0, const global float* p1,
                                 const global float* p2, const global float* bbu, const uint bin_size,
                                 const uint nbins_u, const global uint* bin_offsets, const global uint* bin_tris) {
	const uint flat = (uint)get_global_id(0);
	const uint area = luw_get_area(direction);
	if(flat >= area) return;
	const float x0 = bbu[1], y0 = bbu[2], z0 = bbu[3];
	const float x1 = bbu[4], y1 = bbu[5], z1 = bbu[6];
	const uint3 xyz = direction == 0u ? (uint3)((uint)clamp((int)x0 - def_Ox, 0, (int)def_Nx - 1), flat % def_Ny, flat / def_Ny)
	                : direction == 1u ? (uint3)(flat / def_Nz, (uint)clamp((int)y0 - def_Oy, 0, (int)def_Ny - 1), flat % def_Nz)
	                                  : (uint3)(flat % def_Nx, flat / def_Nx, (uint)clamp((int)z0 - def_Oz, 0, (int)def_Nz - 1));
	const float3 domain_offset = (float3)(0.5f * (float)((int)def_Nx + 2 * def_Ox) - 0.5f,
	                                      0.5f * (float)((int)def_Ny + 2 * def_Oy) - 0.5f,
	                                      0.5f * (float)((int)def_Nz + 2 * def_Oz) - 0.5f);
	const float3 r_origin = luw_position(xyz) + domain_offset;
	const float3 r_dir = (float3)((float)(direction == 0u), (float)(direction == 1u), (float)(direction == 2u));
	const bool outside = direction == 0u ? (r_origin.y < y0 || r_origin.z < z0 || r_origin.y >= y1 || r_origin.z >= z1)
	                   : direction == 1u ? (r_origin.x < x0 || r_origin.z < z0 || r_origin.x >= x1 || r_origin.z >= z1)
	                                     : (r_origin.x < x0 || r_origin.y < y0 || r_origin.x >= x1 || r_origin.y >= y1);
	if(outside) return;
	const uint u_local = direction == 0u ? xyz.y : xyz.x;
	const uint v_local = direction == 2u ? xyz.y : xyz.z;
	const uint bin_id = (u_local / bin_size) + (v_local / bin_size) * nbins_u;
	const uint k_begin = bin_offsets[bin_id];
	const uint k_end = bin_offsets[bin_id + 1u];
	uint hit_pos = 0u, hit_neg = 0u;
	float distances[64];
	for(uint k = k_begin; k < k_end; ++k) luw_voxelize_test_tri(bin_tris[k], p0, p1, p2, r_origin, r_dir, &hit_pos, &hit_neg, distances);
	luw_voxelize_apply_ray(direction, xyz, domain_offset, bbu, hit_pos, hit_neg, distances, fi, u, flags, t, flag);
}

kernel void unvoxelize_mesh(global uchar* flags, const uchar flag,
                            const float x0, const float y0, const float z0,
                            const float x1, const float y1, const float z1) {
	const uxx n = (uxx)get_global_id(0);
	if(n >= (uxx)def_N) return;
	const float3 domain_offset = (float3)(0.5f * (float)((int)def_Nx + 2 * def_Ox) - 0.5f,
	                                      0.5f * (float)((int)def_Ny + 2 * def_Oy) - 0.5f,
	                                      0.5f * (float)((int)def_Nz + 2 * def_Oz) - 0.5f);
	const float3 p = luw_position(luw_coordinates(n)) + domain_offset;
	if(p.x >= x0 - 1.0f && p.y >= y0 - 1.0f && p.z >= z0 - 1.0f &&
	   p.x <= x1 + 1.0f && p.y <= y1 + 1.0f && p.z <= z1 + 1.0f) {
		flags[n] &= (uchar)~flag;
	}
}

kernel void finalize_voxelize_and(global uchar* flags,
                                  const float x0, const float y0, const float z0,
                                  const float x1, const float y1, const float z1) {
	const uxx n = (uxx)get_global_id(0);
	if(n >= (uxx)def_N) return;
	const float3 domain_offset = (float3)(0.5f * (float)((int)def_Nx + 2 * def_Ox) - 0.5f,
	                                      0.5f * (float)((int)def_Ny + 2 * def_Oy) - 0.5f,
)OCL";
	code += R"OCL(
	                                      0.5f * (float)((int)def_Nz + 2 * def_Oz) - 0.5f);
	const float3 p = luw_position(luw_coordinates(n)) + domain_offset;
	if(p.x >= x0 - 1.0f && p.y >= y0 - 1.0f && p.z >= z0 - 1.0f &&
	   p.x <= x1 + 1.0f && p.y <= y1 + 1.0f && p.z <= z1 + 1.0f) {
		uchar f = flags[n];
		const bool both = (f & TYPE_X) != 0u && (f & TYPE_Y) != 0u;
		f = both ? (uchar)((f & ~TYPE_BO) | TYPE_S) : (uchar)(f & ~TYPE_S);
		f = (uchar)(f & ~(TYPE_X | TYPE_Y));
		flags[n] = f;
	}
}

kernel void vk_inlet_apply(const uint use_interp, const float t0, const float t1, const float alpha,
                           const ulong point_count, const ulong mode_count, const ulong mode_stride,
                           const global ulong* point_cell, const global uchar* point_face,
                           const global float* point_data, const global float* mode_data, global float* u) {
	const ulong i = (ulong)get_global_id(0);
	if(i >= point_count) return;
	const ulong n = point_cell[i];
	const ulong N = point_count;
	const ulong M = mode_count;
	const ulong V = mode_stride;
	const ulong fid = (ulong)(point_face[i] & (uchar)0x07u);
	const float px = point_data[i];
	const float py = point_data[N + i];
	const float pz = point_data[2ul * N + i];
	const float ubx = point_data[3ul * N + i];
	const float uby = point_data[4ul * N + i];
	const float ubz = point_data[5ul * N + i];
	const float sigma = point_data[6ul * N + i];
	if(fid >= 5ul || !(sigma > 0.0f)) {
		u[n] = ubx;
		u[def_N + n] = uby;
		u[2ul * def_N + n] = ubz;
		return;
	}
	const ulong fbase = fid * M;
	float qx = 0.0f, qy = 0.0f, qz = 0.0f;
	for(ulong m = 0ul; m < M; ++m) {
		const ulong idx = fbase + m;
		const float kx = mode_data[idx];
		const float ky = mode_data[V + idx];
		const float kz = mode_data[2ul * V + idx];
		const float omega = mode_data[3ul * V + idx];
		const float cx = mode_data[4ul * V + idx];
		const float sx = mode_data[5ul * V + idx];
		const float cy = mode_data[6ul * V + idx];
		const float sy = mode_data[7ul * V + idx];
		const float cz = mode_data[8ul * V + idx];
		const float sz = mode_data[9ul * V + idx];
		const float spatial = fma(kx, px, fma(ky, py, kz * pz));
		const float phase0 = fma(omega, t0, spatial);
		float c0;
		const float s0 = sincos(phase0, &c0);
		float vx = fma(cx, c0, sx * s0);
		float vy = fma(cy, c0, sy * s0);
		float vz = fma(cz, c0, sz * s0);
		if(use_interp != 0u) {
			const float phase1 = fma(omega, t1, spatial);
			float c1;
			const float s1 = sincos(phase1, &c1);
			const float vx1 = fma(cx, c1, sx * s1);
			const float vy1 = fma(cy, c1, sy * s1);
			const float vz1 = fma(cz, c1, sz * s1);
			vx = fma(alpha, vx1 - vx, vx);
			vy = fma(alpha, vy1 - vy, vy);
			vz = fma(alpha, vz1 - vz, vz);
		}
		qx += vx; qy += vy; qz += vz;
	}
	u[n] = fma(sigma, qx, ubx);
	u[def_N + n] = fma(sigma, qy, uby);
	u[2ul * def_N + n] = fma(sigma, qz, ubz);
}
)OCL";

	return code;
}

} // namespace luw
