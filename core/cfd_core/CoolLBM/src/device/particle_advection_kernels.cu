

#define COOLLBM_ADVECTION_UNUSED 0u
#define COOLLBM_ADVECTION_PENDING 1u
#define COOLLBM_ADVECTION_ACTIVE 2u
#define COOLLBM_ADVECTION_EXPIRED 3u
#define COOLLBM_ADVECTION_ESCAPED 4u
#define COOLLBM_ADVECTION_SOLID 5u
#define COOLLBM_ADVECTION_INVALID 6u
#define COOLLBM_ADVECTION_MIGRATE_UP 0xFFFFFFFDu
#define COOLLBM_ADVECTION_MIGRATE_DOWN 0xFFFFFFFEu

__device__ __forceinline__ bool culbm_advection_finite3(const float3 p) {
  return isfinite(p.x) && isfinite(p.y) && isfinite(p.z);
}

__device__ __forceinline__ bool culbm_advection_inside_global(const float3 p, const uint nx, const uint ny,
                                                              const uint nz) {
  return culbm_advection_finite3(p) && p.x >= -0.5f && p.x < (float)nx - 0.5f && p.y >= -0.5f &&
         p.y < (float)ny - 0.5f && p.z >= -0.5f && p.z < (float)nz - 0.5f;
}

__device__ __forceinline__ uint culbm_advection_owner_axis(const float coordinate, const uint extent,
                                                           const uint domains) {
  int cell = (int)floorf(coordinate + 0.5f);
  cell = cell < 0 ? 0 : (cell >= (int)extent ? (int)extent - 1 : cell);
  const uint inner = extent / domains;
  const uint owner = (uint)cell / inner;
  return owner < domains ? owner : domains - 1u;
}

__device__ __forceinline__ uint culbm_advection_owner(const float3 p, const uint global_nx, const uint global_ny,
                                                      const uint global_nz, const uint domains_x, const uint domains_y,
                                                      const uint domains_z) {
  if (!culbm_advection_inside_global(p, global_nx, global_ny, global_nz)) {
    return 0xFFFFFFFFu;
  }
  const uint dx = culbm_advection_owner_axis(p.x, global_nx, domains_x);
  const uint dy = culbm_advection_owner_axis(p.y, global_ny, domains_y);
  const uint dz = culbm_advection_owner_axis(p.z, global_nz, domains_z);
  return dx + (dy + dz * domains_y) * domains_x;
}

__device__ __forceinline__ ulong culbm_advection_local_index(const uint x, const uint y, const uint z, const uint nx,
                                                             const uint ny) {
  return (ulong)x + ((ulong)y + (ulong)z * (ulong)ny) * (ulong)nx;
}

__device__ __forceinline__ bool coollbm_advection_point_is_fluid(const float3 global_position, const uchar *flags,
                                                               const uint local_nx, const uint local_ny,
                                                               const uint local_nz, const int offset_x,
                                                               const int offset_y, const int offset_z) {
  const float lx = global_position.x - (float)offset_x;
  const float ly = global_position.y - (float)offset_y;
  const float lz = global_position.z - (float)offset_z;
  if (lx < -0.5f || lx >= (float)local_nx - 0.5f || ly < -0.5f || ly >= (float)local_ny - 0.5f || lz < -0.5f ||
      lz >= (float)local_nz - 0.5f) {
    return false;
  }
  int x = (int)floorf(lx + 0.5f);
  int y = (int)floorf(ly + 0.5f);
  int z = (int)floorf(lz + 0.5f);
  x = x < 0 ? 0 : (x >= (int)local_nx ? (int)local_nx - 1 : x);
  y = y < 0 ? 0 : (y >= (int)local_ny ? (int)local_ny - 1 : y);
  z = z < 0 ? 0 : (z >= (int)local_nz ? (int)local_nz - 1 : z);
  const ulong index = culbm_advection_local_index((uint)x, (uint)y, (uint)z, local_nx, local_ny);
  return (flags[index] & (uchar)1u) == 0u;
}

__device__ __forceinline__ bool culbm_advection_velocity(const float3 global_position, const float alpha,
                                                         const float *previous_u, const float *current_u,
                                                         const uchar *flags, const uint global_nx, const uint global_ny,
                                                         const uint global_nz, const uint local_nx, const uint local_ny,
                                                         const uint local_nz, const int offset_x, const int offset_y,
                                                         const int offset_z, float3 *velocity) {
  // The ownership volume extends half a cell beyond the first/last lattice
  // sample. Clamp only at those physical boundaries so the half-cell shell
  // has a well-defined nearest-boundary velocity. Internal CUDA-domain
  // interfaces remain un-clamped and use the communicated one-cell halo.
  const float gx = fminf(fmaxf(global_position.x, 0.0f), (float)global_nx - 1.0f);
  const float gy = fminf(fmaxf(global_position.y, 0.0f), (float)global_ny - 1.0f);
  const float gz = fminf(fmaxf(global_position.z, 0.0f), (float)global_nz - 1.0f);
  const float lx = gx - (float)offset_x;
  const float ly = gy - (float)offset_y;
  const float lz = gz - (float)offset_z;
  if (lx < 0.0f || lx > (float)local_nx - 1.0f || ly < 0.0f || ly > (float)local_ny - 1.0f || lz < 0.0f ||
      lz > (float)local_nz - 1.0f) {
    *velocity = cuda_float3(0.0f);
    return false;
  }

  int x0 = (int)floorf(lx);
  int y0 = (int)floorf(ly);
  int z0 = (int)floorf(lz);
  float tx = lx - (float)x0;
  float ty = ly - (float)y0;
  float tz = lz - (float)z0;
  if (x0 >= (int)local_nx - 1) {
    x0 = (int)local_nx - 2;
    tx = 1.0f;
  }
  if (y0 >= (int)local_ny - 1) {
    y0 = (int)local_ny - 2;
    ty = 1.0f;
  }
  if (z0 >= (int)local_nz - 1) {
    z0 = (int)local_nz - 2;
    tz = 1.0f;
  }
  if (x0 < 0 || y0 < 0 || z0 < 0 || local_nx < 2u || local_ny < 2u || local_nz < 2u) {
    *velocity = cuda_float3(0.0f);
    return false;
  }

  const ulong local_count = (ulong)local_nx * (ulong)local_ny * (ulong)local_nz;
  float3 sum = cuda_float3(0.0f);
  float fluid_weight = 0.0f;
  for (uint corner = 0u; corner < 8u; ++corner) {
    const uint ox = corner & 1u;
    const uint oy = (corner >> 1u) & 1u;
    const uint oz = (corner >> 2u) & 1u;
    const float wx = ox != 0u ? tx : 1.0f - tx;
    const float wy = oy != 0u ? ty : 1.0f - ty;
    const float wz = oz != 0u ? tz : 1.0f - tz;
    const float weight = wx * wy * wz;
    if (weight <= 0.0f)
      continue;
    const ulong index = culbm_advection_local_index((uint)(x0 + (int)ox), (uint)(y0 + (int)oy), (uint)(z0 + (int)oz),
                                                    local_nx, local_ny);
    if ((flags[index] & (uchar)1u) != 0u)
      continue;
    const float ux = fmaf(alpha, current_u[index] - previous_u[index], previous_u[index]);
    const float uy =
        fmaf(alpha, current_u[local_count + index] - previous_u[local_count + index], previous_u[local_count + index]);
    const float uz = fmaf(alpha, current_u[2ull * local_count + index] - previous_u[2ull * local_count + index],
                          previous_u[2ull * local_count + index]);
    sum += weight * cuda_float3(ux, uy, uz);
    fluid_weight += weight;
  }
  if (!(fluid_weight > 1.0e-7f)) {
    *velocity = cuda_float3(0.0f);
    return false;
  }
  *velocity = sum / fluid_weight;
  return culbm_advection_finite3(*velocity);
}

__device__ __forceinline__ bool
culbm_advection_interpolation_covered(const float3 global_position, const uint global_nx, const uint global_ny,
                                      const uint global_nz, const uint local_nx, const uint local_ny,
                                      const uint local_nz, const int offset_x, const int offset_y, const int offset_z) {
  if (local_nx < 2u || local_ny < 2u || local_nz < 2u)
    return false;
  const float gx = fminf(fmaxf(global_position.x, 0.0f), (float)global_nx - 1.0f);
  const float gy = fminf(fmaxf(global_position.y, 0.0f), (float)global_ny - 1.0f);
  const float gz = fminf(fmaxf(global_position.z, 0.0f), (float)global_nz - 1.0f);
  const float lx = gx - (float)offset_x;
  const float ly = gy - (float)offset_y;
  const float lz = gz - (float)offset_z;
  return lx >= 0.0f && lx <= (float)local_nx - 1.0f && ly >= 0.0f && ly <= (float)local_ny - 1.0f && lz >= 0.0f &&
         lz <= (float)local_nz - 1.0f;
}

__device__ __forceinline__ bool culbm_advection_stage_velocity(
    const float3 position, const float alpha, const float *previous_u, const float *current_u, const uchar *flags,
    const uint global_nx, const uint global_ny, const uint global_nz, const uint local_nx, const uint local_ny,
    const uint local_nz, const int offset_x, const int offset_y, const int offset_z, float3 *velocity, uint *failure) {
  if (!culbm_advection_inside_global(position, global_nx, global_ny, global_nz)) {
    *failure = COOLLBM_ADVECTION_ESCAPED;
    *velocity = cuda_float3(0.0f);
    return false;
  }
  if (!culbm_advection_interpolation_covered(position, global_nx, global_ny, global_nz, local_nx, local_ny, local_nz,
                                             offset_x, offset_y, offset_z)) {
    *failure = COOLLBM_ADVECTION_INVALID;
    *velocity = cuda_float3(0.0f);
    return false;
  }
  if (!culbm_advection_velocity(position, alpha, previous_u, current_u, flags, global_nx, global_ny, global_nz,
                                local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, velocity)) {
    *failure =
        coollbm_advection_point_is_fluid(position, flags, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z)
            ? COOLLBM_ADVECTION_INVALID
            : COOLLBM_ADVECTION_SOLID;
    return false;
  }
  return true;
}

template <int Method>
__device__ __forceinline__ bool
coollbm_advection_integrate_scaled(const float3 p, const float tau_begin, const float dt_frac, const float dt_scale,
                                 const float *previous_u, const float *current_u, const uchar *flags,
                                 const uint global_nx, const uint global_ny, const uint global_nz, const uint local_nx,
                                 const uint local_ny, const uint local_nz, const int offset_x, const int offset_y,
                                 const int offset_z, float3 *result, uint *failure) {
  *result = p;
  float3 v1 = cuda_float3(0.0f);
  if (!culbm_advection_stage_velocity(p, tau_begin, previous_u, current_u, flags, global_nx, global_ny, global_nz,
                                      local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v1, failure)) {
    return false;
  }
  const float3 k1 = dt_scale * v1;

  if constexpr (Method == 1) {
    *result = p + k1;
    return true;
  }

  if constexpr (Method == 2) {
    float3 v2 = cuda_float3(0.0f);
    const float3 stage2 = p + k1;
    *result = stage2;
    if (!culbm_advection_stage_velocity(stage2, tau_begin + dt_frac, previous_u, current_u, flags, global_nx, global_ny,
                                        global_nz, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v2,
                                        failure)) {
      return false;
    }
    const float3 k2 = dt_scale * v2;
    *result = p + 0.5f * (k1 + k2);
    return true;
  }

  if constexpr (Method == 4) {
    float3 v2 = cuda_float3(0.0f);
    float3 v3 = cuda_float3(0.0f);
    float3 v4 = cuda_float3(0.0f);
    const float alpha_mid = fmaf(0.5f, dt_frac, tau_begin);
    const float3 stage2 = p + 0.5f * k1;
    *result = stage2;
    if (!culbm_advection_stage_velocity(stage2, alpha_mid, previous_u, current_u, flags, global_nx, global_ny,
                                        global_nz, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v2,
                                        failure)) {
      return false;
    }
    const float3 k2 = dt_scale * v2;
    const float3 stage3 = p + 0.5f * k2;
    *result = stage3;
    if (!culbm_advection_stage_velocity(stage3, alpha_mid, previous_u, current_u, flags, global_nx, global_ny,
                                        global_nz, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v3,
                                        failure)) {
      return false;
    }
    const float3 k3 = dt_scale * v3;
    const float3 stage4 = p + k3;
    *result = stage4;
    if (!culbm_advection_stage_velocity(stage4, tau_begin + dt_frac, previous_u, current_u, flags, global_nx, global_ny,
                                        global_nz, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v4,
                                        failure)) {
      return false;
    }
    const float3 k4 = dt_scale * v4;
    *result = p + (k1 + 2.0f * k2 + 2.0f * k3 + k4) / 6.0f;
    return true;
  }

  // Canonical upper-sign seven-stage, sixth-order explicit RK tableau.
  constexpr float sqrt5 = 2.2360679774997896964f;
  constexpr float c2 = (5.0f - sqrt5) / 10.0f;
  constexpr float c3 = (5.0f + sqrt5) / 10.0f;
  constexpr float a21 = c2;
  constexpr float a31 = -sqrt5 / 10.0f;
  constexpr float a32 = (5.0f + 2.0f * sqrt5) / 10.0f;
  constexpr float a41 = (-15.0f + 7.0f * sqrt5) / 20.0f;
  constexpr float a42 = (-1.0f + sqrt5) / 4.0f;
  constexpr float a43 = (15.0f - 7.0f * sqrt5) / 10.0f;
  constexpr float a51 = (5.0f - sqrt5) / 60.0f;
  constexpr float a53 = 1.0f / 6.0f;
  constexpr float a54 = (15.0f + 7.0f * sqrt5) / 60.0f;
  constexpr float a61 = (5.0f + sqrt5) / 60.0f;
  constexpr float a63 = (9.0f - 5.0f * sqrt5) / 12.0f;
  constexpr float a64 = 1.0f / 6.0f;
  constexpr float a65 = (-5.0f + 3.0f * sqrt5) / 10.0f;
  constexpr float a71 = 1.0f / 6.0f;
  constexpr float a73 = (-55.0f + 25.0f * sqrt5) / 12.0f;
  constexpr float a74 = (-25.0f - 7.0f * sqrt5) / 12.0f;
  constexpr float a75 = 5.0f - 2.0f * sqrt5;
  constexpr float a76 = (5.0f + sqrt5) / 2.0f;

  const float alpha_c2 = fmaf(c2, dt_frac, tau_begin);
  const float alpha_c3 = fmaf(c3, dt_frac, tau_begin);
  float3 v2 = cuda_float3(0.0f);
  float3 v3 = cuda_float3(0.0f);
  float3 v4 = cuda_float3(0.0f);
  float3 v5 = cuda_float3(0.0f);
  float3 v6 = cuda_float3(0.0f);
  float3 v7 = cuda_float3(0.0f);
  const float3 stage2 = p + a21 * k1;
  *result = stage2;
  if (!culbm_advection_stage_velocity(stage2, alpha_c2, previous_u, current_u, flags, global_nx, global_ny, global_nz,
                                      local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v2, failure)) {
    return false;
  }
  const float3 k2 = dt_scale * v2;
  const float3 stage3 = p + a31 * k1 + a32 * k2;
  *result = stage3;
  if (!culbm_advection_stage_velocity(stage3, alpha_c3, previous_u, current_u, flags, global_nx, global_ny, global_nz,
                                      local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v3, failure)) {
    return false;
  }
  const float3 k3 = dt_scale * v3;
  const float3 stage4 = p + a41 * k1 + a42 * k2 + a43 * k3;
  *result = stage4;
  if (!culbm_advection_stage_velocity(stage4, alpha_c2, previous_u, current_u, flags, global_nx, global_ny, global_nz,
                                      local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v4, failure)) {
    return false;
  }
  const float3 k4 = dt_scale * v4;
  const float3 stage5 = p + a51 * k1 + a53 * k3 + a54 * k4;
  *result = stage5;
  if (!culbm_advection_stage_velocity(stage5, alpha_c3, previous_u, current_u, flags, global_nx, global_ny, global_nz,
                                      local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v5, failure)) {
    return false;
  }
  const float3 k5 = dt_scale * v5;
  const float3 stage6 = p + a61 * k1 + a63 * k3 + a64 * k4 + a65 * k5;
  *result = stage6;
  if (!culbm_advection_stage_velocity(stage6, alpha_c2, previous_u, current_u, flags, global_nx, global_ny, global_nz,
                                      local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v6, failure)) {
    return false;
  }
  const float3 k6 = dt_scale * v6;
  const float3 stage7 = p + a71 * k1 + a73 * k3 + a74 * k4 + a75 * k5 + a76 * k6;
  *result = stage7;
  if (!culbm_advection_stage_velocity(stage7, tau_begin + dt_frac, previous_u, current_u, flags, global_nx, global_ny,
                                      global_nz, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z, &v7,
                                      failure)) {
    return false;
  }
  const float3 k7 = dt_scale * v7;
  *result = p + (1.0f / 12.0f) * k1 + (5.0f / 12.0f) * k5 + (5.0f / 12.0f) * k6 + (1.0f / 12.0f) * k7;
  return true;
}

template <int Method>
__device__ __forceinline__ bool
coollbm_advection_integrate(const float3 p, const float *previous_u, const float *current_u, const uchar *flags,
                          const uint global_nx, const uint global_ny, const uint global_nz, const uint local_nx,
                          const uint local_ny, const uint local_nz, const int offset_x, const int offset_y,
                          const int offset_z, float3 *result, uint *failure) {
  return coollbm_advection_integrate_scaled<Method>(p, 0.0f, 1.0f, 1.0f, previous_u, current_u, flags, global_nx,
                                                  global_ny, global_nz, local_nx, local_ny, local_nz, offset_x,
                                                  offset_y, offset_z, result, failure);
}

extern "C" __global__ void coollbm_advection_copy_velocity(float *destination, const float *source,
                                                         const ulong value_count) {
  const ulong index = cuda_global_thread_id(0);
  if (index < value_count)
    destination[index] = source[index];
}

extern "C" __global__ void coollbm_advection_initialize_regular(
    float *positions, ulong *birth_steps, ulong *death_steps, ulong *termination_steps, uchar *statuses,
    const ulong *release_steps, const ulong release_count, const uint count_x, const uint count_y, const uint count_z,
    const float min_x, const float min_y, const float min_z, const float spacing_x, const float spacing_y,
    const float spacing_z, const ulong lifetime_steps, const ulong particle_count, const uint global_nx,
    const uint global_ny, const uint global_nz, const uint domains_x, const uint domains_y, const uint domains_z,
    const uint domain_id) {
  const ulong id = cuda_global_thread_id(0);
  if (id >= particle_count)
    return;
  const ulong points_per_release = (ulong)count_x * (ulong)count_y * (ulong)count_z;
  const ulong batch = id / points_per_release;
  if (batch >= release_count)
    return;
  const ulong point = id - batch * points_per_release;
  const uint ix = (uint)(point % (ulong)count_x);
  const uint iy = (uint)((point / (ulong)count_x) % (ulong)count_y);
  const uint iz = (uint)(point / ((ulong)count_x * (ulong)count_y));
  const float3 p =
      cuda_float3(min_x + (float)ix * spacing_x, min_y + (float)iy * spacing_y, min_z + (float)iz * spacing_z);
  const ulong birth = release_steps[batch];
  birth_steps[id] = birth;
  death_steps[id] = lifetime_steps == 0xFFFFFFFFFFFFFFFFull
                        ? 0xFFFFFFFFFFFFFFFFull
                        : (birth > 0xFFFFFFFFFFFFFFFFull - lifetime_steps ? 0ull : birth + lifetime_steps);
  termination_steps[id] = 0xFFFFFFFFFFFFFFFFull;
  if (culbm_advection_owner(p, global_nx, global_ny, global_nz, domains_x, domains_y, domains_z) != domain_id) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_UNUSED;
    return;
  }
  positions[id] = p.x;
  positions[particle_count + id] = p.y;
  positions[2ull * particle_count + id] = p.z;
  statuses[id] = (uchar)COOLLBM_ADVECTION_PENDING;
}

extern "C" __global__ void coollbm_advection_activate(const float *positions, const ulong *birth_steps,
                                                    const ulong *death_steps, ulong *termination_steps, uchar *statuses,
                                                    const uchar *flags, const ulong current_step,
                                                    const ulong particle_count, const uint global_nx,
                                                    const uint global_ny, const uint global_nz, const uint domains_x,
                                                    const uint domains_y, const uint domains_z, const uint domain_id,
                                                    const uint local_nx, const uint local_ny, const uint local_nz,
                                                    const int offset_x, const int offset_y, const int offset_z) {
  const ulong id = cuda_global_thread_id(0);
  if (id >= particle_count || statuses[id] != (uchar)COOLLBM_ADVECTION_PENDING || birth_steps[id] > current_step) {
    return;
  }
  const float3 p = cuda_float3(positions[id], positions[particle_count + id], positions[2ull * particle_count + id]);
  const uint owner = culbm_advection_owner(p, global_nx, global_ny, global_nz, domains_x, domains_y, domains_z);
  if (owner == 0xFFFFFFFFu) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_ESCAPED;
    termination_steps[id] = current_step;
    return;
  }
  if (owner != domain_id) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
    termination_steps[id] = current_step;
    return;
  }
  if (!coollbm_advection_point_is_fluid(p, flags, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_SOLID;
    termination_steps[id] = current_step;
    return;
  }
  if (death_steps[id] < birth_steps[id]) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
    termination_steps[id] = current_step;
    return;
  }
  statuses[id] = (uchar)COOLLBM_ADVECTION_ACTIVE;
}

template <int Method>
__device__ __forceinline__ void culbm_advection_step_impl(
    float *positions, const ulong *birth_steps, const ulong *death_steps, ulong *termination_steps, uchar *statuses,
    const float *previous_u, const float *current_u, const uchar *flags, const ulong step_begin, uint *migration_count,
    ulong *migration_ids, uint *migration_destinations, float *migration_positions, const ulong particle_count,
    const uint global_nx, const uint global_ny, const uint global_nz, const uint domains_x, const uint domains_y,
    const uint domains_z, const uint domain_id, const uint local_nx, const uint local_ny, const uint local_nz,
    const int offset_x, const int offset_y, const int offset_z) {
  const ulong id = cuda_global_thread_id(0);
  if (id >= particle_count || statuses[id] != (uchar)COOLLBM_ADVECTION_ACTIVE) {
    return;
  }
  const ulong death = death_steps[id];
  if (death != 0xFFFFFFFFFFFFFFFFull && step_begin >= death) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_EXPIRED;
    termination_steps[id] = step_begin;
    return;
  }

  const float3 p = cuda_float3(positions[id], positions[particle_count + id], positions[2ull * particle_count + id]);
  float3 next = p;
  uint failure = COOLLBM_ADVECTION_INVALID;
  if (!coollbm_advection_integrate<Method>(p, previous_u, current_u, flags, global_nx, global_ny, global_nz, local_nx,
                                         local_ny, local_nz, offset_x, offset_y, offset_z, &next, &failure)) {
    positions[id] = next.x;
    positions[particle_count + id] = next.y;
    positions[2ull * particle_count + id] = next.z;
    statuses[id] = (uchar)failure;
    termination_steps[id] = step_begin + 1ull;
    return;
  }

  positions[id] = next.x;
  positions[particle_count + id] = next.y;
  positions[2ull * particle_count + id] = next.z;
  const ulong step_end = step_begin + 1ull;
  if (!culbm_advection_inside_global(next, global_nx, global_ny, global_nz)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_ESCAPED;
    termination_steps[id] = step_end;
    return;
  }
  if (!culbm_advection_interpolation_covered(next, global_nx, global_ny, global_nz, local_nx, local_ny, local_nz,
                                             offset_x, offset_y, offset_z)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
    termination_steps[id] = step_end;
    return;
  }
  if (!coollbm_advection_point_is_fluid(next, flags, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_SOLID;
    termination_steps[id] = step_end;
    return;
  }
  if (death != 0xFFFFFFFFFFFFFFFFull && step_end >= death) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_EXPIRED;
    termination_steps[id] = step_end;
    return;
  }

  const uint destination =
      culbm_advection_owner(next, global_nx, global_ny, global_nz, domains_x, domains_y, domains_z);
  if (destination != domain_id) {
    const uint queue_index = cuda_atomic_add(migration_count, 1u);
    if ((ulong)queue_index < particle_count) {
      migration_ids[queue_index] = id;
      migration_destinations[queue_index] = destination;
      migration_positions[queue_index] = next.x;
      migration_positions[particle_count + (ulong)queue_index] = next.y;
      migration_positions[2ull * particle_count + (ulong)queue_index] = next.z;
      statuses[id] = (uchar)COOLLBM_ADVECTION_UNUSED;
    } else {
      statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
      termination_steps[id] = step_end;
    }
  }
}

#define COOLLBM_ADVECTION_STEP_KERNEL(name, method)                                                                      \
  extern "C" __global__ void name(                                                                                     \
      float *positions, const ulong *birth_steps, const ulong *death_steps, ulong *termination_steps, uchar *statuses, \
      const float *previous_u, const float *current_u, const uchar *flags, const ulong step_begin,                     \
      uint *migration_count, ulong *migration_ids, uint *migration_destinations, float *migration_positions,           \
      const ulong particle_count, const uint global_nx, const uint global_ny, const uint global_nz,                    \
      const uint domains_x, const uint domains_y, const uint domains_z, const uint domain_id, const uint local_nx,     \
      const uint local_ny, const uint local_nz, const int offset_x, const int offset_y, const int offset_z) {          \
    culbm_advection_step_impl<method>(positions, birth_steps, death_steps, termination_steps, statuses, previous_u,    \
                                      current_u, flags, step_begin, migration_count, migration_ids,                    \
                                      migration_destinations, migration_positions, particle_count, global_nx,          \
                                      global_ny, global_nz, domains_x, domains_y, domains_z, domain_id, local_nx,      \
                                      local_ny, local_nz, offset_x, offset_y, offset_z);                               \
  }

COOLLBM_ADVECTION_STEP_KERNEL(coollbm_advection_step_euler, 1)
COOLLBM_ADVECTION_STEP_KERNEL(coollbm_advection_step_rk2, 2)
COOLLBM_ADVECTION_STEP_KERNEL(coollbm_advection_step_rk4, 4)
COOLLBM_ADVECTION_STEP_KERNEL(coollbm_advection_step_rk6, 6)

#undef COOLLBM_ADVECTION_STEP_KERNEL

extern "C" __global__ void coollbm_advection_insert_migrants(const ulong *incoming_ids, const float *incoming_positions,
                                                           const ulong incoming_count, const ulong particle_count,
                                                           float *positions, ulong *termination_steps,
                                                           uchar *statuses) {
  const ulong index = cuda_global_thread_id(0);
  if (index >= incoming_count)
    return;
  const ulong id = incoming_ids[index];
  if (id >= particle_count)
    return;
  positions[id] = incoming_positions[index];
  positions[particle_count + id] = incoming_positions[particle_count + index];
  positions[2ull * particle_count + id] = incoming_positions[2ull * particle_count + index];
  termination_steps[id] = 0xFFFFFFFFFFFFFFFFull;
  statuses[id] = (uchar)COOLLBM_ADVECTION_ACTIVE;
}

__device__ __forceinline__ float culbm_advection_clamp_half_open(const float value, const float lo, const float hi) {
  if (value < lo)
    return lo;
  if (value >= hi)
    return nextafterf(hi, lo);
  return value;
}

extern "C" __global__ void coollbm_advection_nested_initialize_regular(
    float *positions, ulong *birth_steps, ulong *death_steps, ulong *termination_steps, uchar *statuses,
    const ulong *release_steps, const ulong release_count, const uint count_x, const uint count_y, const uint count_z,
    const double min_x_m, const double min_y_m, const double min_z_m, const double spacing_x_m,
    const double spacing_y_m, const double spacing_z_m, const double origin_x_m, const double origin_y_m,
    const double origin_z_m, const double level_dx_m, const double level_z_min_m, const double level_z_max_m,
    const float z_lo, const float z_hi, const uint has_lower_level, const uint has_upper_level,
    const ulong lifetime_steps, const ulong particle_count, const uint global_nx, const uint global_ny,
    const uint global_nz, const uint domains_x, const uint domains_y, const uint domains_z, const uint domain_id) {
  const ulong id = cuda_global_thread_id(0);
  if (id >= particle_count)
    return;
  const ulong points_per_release = (ulong)count_x * (ulong)count_y * (ulong)count_z;
  const ulong batch = id / points_per_release;
  if (batch >= release_count)
    return;
  const ulong point = id - batch * points_per_release;
  const uint ix = (uint)(point % (ulong)count_x);
  const uint iy = (uint)((point / (ulong)count_x) % (ulong)count_y);
  const uint iz = (uint)(point / ((ulong)count_x * (ulong)count_y));
  const ulong birth = release_steps[batch];
  birth_steps[id] = birth;
  death_steps[id] = lifetime_steps == 0xFFFFFFFFFFFFFFFFull
                        ? 0xFFFFFFFFFFFFFFFFull
                        : (birth > 0xFFFFFFFFFFFFFFFFull - lifetime_steps ? 0ull : birth + lifetime_steps);
  termination_steps[id] = 0xFFFFFFFFFFFFFFFFull;

  const double x_m = min_x_m + (double)ix * spacing_x_m;
  const double y_m = min_y_m + (double)iy * spacing_y_m;
  const double z_m = min_z_m + (double)iz * spacing_z_m;
  if ((has_lower_level != 0u && z_m < level_z_min_m) || (has_upper_level != 0u && z_m >= level_z_max_m)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_UNUSED;
    return;
  }

  float3 p = cuda_float3((float)((x_m - origin_x_m) / level_dx_m), (float)((y_m - origin_y_m) / level_dx_m),
                         (float)((z_m - origin_z_m) / level_dx_m));
  if (has_lower_level != 0u && p.z < z_lo)
    p.z = z_lo;
  if (has_upper_level != 0u && p.z >= z_hi)
    p.z = nextafterf(z_hi, z_lo);
  if (culbm_advection_owner(p, global_nx, global_ny, global_nz, domains_x, domains_y, domains_z) != domain_id) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_UNUSED;
    return;
  }
  positions[id] = p.x;
  positions[particle_count + id] = p.y;
  positions[2ull * particle_count + id] = p.z;
  statuses[id] = (uchar)COOLLBM_ADVECTION_PENDING;
}

extern "C" __global__ void coollbm_advection_nested_activate(
    const float *positions, const ulong *birth_steps, const ulong *death_steps, ulong *termination_steps,
    uchar *statuses, const uchar *flags, const ulong current_step, const ulong particle_count, const float z_lo,
    const float z_hi, const uint global_nx, const uint global_ny, const uint global_nz, const uint domains_x,
    const uint domains_y, const uint domains_z, const uint domain_id, const uint local_nx, const uint local_ny,
    const uint local_nz, const int offset_x, const int offset_y, const int offset_z) {
  const ulong id = cuda_global_thread_id(0);
  if (id >= particle_count || statuses[id] != (uchar)COOLLBM_ADVECTION_PENDING || birth_steps[id] > current_step) {
    return;
  }
  const float3 p = cuda_float3(positions[id], positions[particle_count + id], positions[2ull * particle_count + id]);
  const uint owner = culbm_advection_owner(p, global_nx, global_ny, global_nz, domains_x, domains_y, domains_z);
  if (owner == 0xFFFFFFFFu) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_ESCAPED;
    termination_steps[id] = current_step;
    return;
  }
  if (owner != domain_id || p.z < z_lo || p.z >= z_hi) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
    termination_steps[id] = current_step;
    return;
  }
  if (!coollbm_advection_point_is_fluid(p, flags, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_SOLID;
    termination_steps[id] = current_step;
    return;
  }
  if (death_steps[id] < birth_steps[id]) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
    termination_steps[id] = current_step;
    return;
  }
  statuses[id] = (uchar)COOLLBM_ADVECTION_ACTIVE;
}

template <int Method>
__device__ __forceinline__ void culbm_advection_nested_step_impl(
    float *positions, const ulong *birth_steps, const ulong *death_steps, ulong *termination_steps, uchar *statuses,
    const float *previous_u, const float *current_u, const uchar *flags, const ulong substep_begin,
    const float tau_begin, const float dt_frac, const float dt_scale, const float z_lo, const float z_hi,
    const uint has_lower_level, const uint has_upper_level, uint *migration_count, ulong *migration_ids,
    uint *migration_destinations, float *migration_positions, const ulong particle_count, const uint global_nx,
    const uint global_ny, const uint global_nz, const uint domains_x, const uint domains_y, const uint domains_z,
    const uint domain_id, const uint local_nx, const uint local_ny, const uint local_nz, const int offset_x,
    const int offset_y, const int offset_z) {
  (void)birth_steps;
  const ulong id = cuda_global_thread_id(0);
  if (id >= particle_count || statuses[id] != (uchar)COOLLBM_ADVECTION_ACTIVE) {
    return;
  }
  const ulong death = death_steps[id];
  if (death != 0xFFFFFFFFFFFFFFFFull && substep_begin >= death) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_EXPIRED;
    termination_steps[id] = substep_begin;
    return;
  }

  const float3 p = cuda_float3(positions[id], positions[particle_count + id], positions[2ull * particle_count + id]);
  float3 next = p;
  uint failure = COOLLBM_ADVECTION_INVALID;
  if (!coollbm_advection_integrate_scaled<Method>(p, tau_begin, dt_frac, dt_scale, previous_u, current_u, flags,
                                                global_nx, global_ny, global_nz, local_nx, local_ny, local_nz, offset_x,
                                                offset_y, offset_z, &next, &failure)) {
    positions[id] = next.x;
    positions[particle_count + id] = next.y;
    positions[2ull * particle_count + id] = next.z;
    statuses[id] = (uchar)failure;
    termination_steps[id] = substep_begin + 1ull;
    return;
  }

  positions[id] = next.x;
  positions[particle_count + id] = next.y;
  positions[2ull * particle_count + id] = next.z;
  const ulong substep_end = substep_begin + 1ull;

  if (!culbm_advection_finite3(next) || next.x < -0.5f || next.x >= (float)global_nx - 0.5f || next.y < -0.5f ||
      next.y >= (float)global_ny - 0.5f || (has_lower_level == 0u && next.z < -0.5f) ||
      (has_upper_level == 0u && next.z >= (float)global_nz - 0.5f)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_ESCAPED;
    termination_steps[id] = substep_end;
    return;
  }

  uint destination = domain_id;
  if (has_lower_level != 0u && next.z < z_lo) {
    destination = COOLLBM_ADVECTION_MIGRATE_DOWN;
  } else if (has_upper_level != 0u && next.z >= z_hi) {
    destination = COOLLBM_ADVECTION_MIGRATE_UP;
  } else {
    destination = culbm_advection_owner(next, global_nx, global_ny, global_nz, domains_x, domains_y, domains_z);
  }

  if (destination != domain_id) {
    const uint queue_index = cuda_atomic_add(migration_count, 1u);
    if ((ulong)queue_index < particle_count) {
      migration_ids[queue_index] = id;
      migration_destinations[queue_index] = destination;
      migration_positions[queue_index] = next.x;
      migration_positions[particle_count + (ulong)queue_index] = next.y;
      migration_positions[2ull * particle_count + (ulong)queue_index] = next.z;
      statuses[id] = (uchar)COOLLBM_ADVECTION_UNUSED;
    } else {
      statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
      termination_steps[id] = substep_end;
    }
    return;
  }

  if (!culbm_advection_interpolation_covered(next, global_nx, global_ny, global_nz, local_nx, local_ny, local_nz,
                                             offset_x, offset_y, offset_z)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_INVALID;
    termination_steps[id] = substep_end;
    return;
  }
  if (!coollbm_advection_point_is_fluid(next, flags, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_SOLID;
    termination_steps[id] = substep_end;
    return;
  }
  if (death != 0xFFFFFFFFFFFFFFFFull && substep_end >= death) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_EXPIRED;
    termination_steps[id] = substep_end;
    return;
  }
}

#define COOLLBM_ADVECTION_NESTED_STEP_KERNEL(name, method)                                                               \
  extern "C" __global__ void name(                                                                                     \
      float *positions, const ulong *birth_steps, const ulong *death_steps, ulong *termination_steps, uchar *statuses, \
      const float *previous_u, const float *current_u, const uchar *flags, const ulong substep_begin,                  \
      const float tau_begin, const float dt_frac, const float dt_scale, const float z_lo, const float z_hi,            \
      const uint has_lower_level, const uint has_upper_level, uint *migration_count, ulong *migration_ids,             \
      uint *migration_destinations, float *migration_positions, const ulong particle_count, const uint global_nx,      \
      const uint global_ny, const uint global_nz, const uint domains_x, const uint domains_y, const uint domains_z,    \
      const uint domain_id, const uint local_nx, const uint local_ny, const uint local_nz, const int offset_x,         \
      const int offset_y, const int offset_z) {                                                                        \
    culbm_advection_nested_step_impl<method>(                                                                          \
        positions, birth_steps, death_steps, termination_steps, statuses, previous_u, current_u, flags, substep_begin, \
        tau_begin, dt_frac, dt_scale, z_lo, z_hi, has_lower_level, has_upper_level, migration_count, migration_ids,    \
        migration_destinations, migration_positions, particle_count, global_nx, global_ny, global_nz, domains_x,       \
        domains_y, domains_z, domain_id, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z);                  \
  }

COOLLBM_ADVECTION_NESTED_STEP_KERNEL(coollbm_advection_nested_step_euler, 1)
COOLLBM_ADVECTION_NESTED_STEP_KERNEL(coollbm_advection_nested_step_rk2, 2)
COOLLBM_ADVECTION_NESTED_STEP_KERNEL(coollbm_advection_nested_step_rk4, 4)
COOLLBM_ADVECTION_NESTED_STEP_KERNEL(coollbm_advection_nested_step_rk6, 6)

#undef COOLLBM_ADVECTION_NESTED_STEP_KERNEL

extern "C" __global__ void coollbm_advection_nested_insert_migrants(
    const ulong *incoming_ids, const float *incoming_positions, const ulong incoming_count, const ulong particle_count,
    const ulong substep_end, float *positions, const ulong *death_steps, ulong *termination_steps, uchar *statuses,
    const uchar *flags, const uint local_nx, const uint local_ny, const uint local_nz, const int offset_x,
    const int offset_y, const int offset_z) {
  const ulong index = cuda_global_thread_id(0);
  if (index >= incoming_count)
    return;
  const ulong id = incoming_ids[index];
  if (id >= particle_count)
    return;
  const float3 p = cuda_float3(incoming_positions[index], incoming_positions[particle_count + index],
                               incoming_positions[2ull * particle_count + index]);
  positions[id] = p.x;
  positions[particle_count + id] = p.y;
  positions[2ull * particle_count + id] = p.z;
  if (!coollbm_advection_point_is_fluid(p, flags, local_nx, local_ny, local_nz, offset_x, offset_y, offset_z)) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_SOLID;
    termination_steps[id] = substep_end;
    return;
  }
  const ulong death = death_steps[id];
  if (death != 0xFFFFFFFFFFFFFFFFull && substep_end >= death) {
    statuses[id] = (uchar)COOLLBM_ADVECTION_EXPIRED;
    termination_steps[id] = substep_end;
    return;
  }
  termination_steps[id] = 0xFFFFFFFFFFFFFFFFull;
  statuses[id] = (uchar)COOLLBM_ADVECTION_ACTIVE;
}

// Synchronize macroscopic velocities on open internal interface ghost rows
// (CELL_GAS under Rohde 2006 volumetric bridge) without touching flags, rho,
// or DDFs, so LBM evolution remains bitwise unaffected while particles
// interpolate smoothly across every 2:1 nesting interface.
extern "C" __global__ void coollbm_advection_nested_sync_ghost_velocity(
    float *c_u, const uchar *c_flags, float *f_u, const uchar *f_flags, const uint c_inner_nx, const uint c_inner_ny,
    const uint c_hx, const uint c_hy, const uint c_nx, const ulong c_plane, const ulong c_cells, const uint f_hx,
    const uint f_hy, const uint f_nx, const ulong f_plane, const ulong f_cells, const ulong c_donor_z,
    const ulong c_ghost_z, const ulong f_donor_z, const ulong f_ghost_z) {
  const ulong idx = cuda_global_thread_id(0);
  const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
  if (idx >= total)
    return;
  const uint cx = (uint)(idx % (ulong)c_inner_nx);
  const uint cy = (uint)(idx / (ulong)c_inner_nx);

  const ulong cg = c_ghost_z * c_plane + (ulong)(c_hx + cx) + (ulong)(c_hy + cy) * (ulong)c_nx;
  const uchar cg_flag = c_flags[cg];
  if ((cg_flag & (uchar)3u) == 0u) {
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    uint open = 0u;
    for (uint oy = 0u; oy < 2u; ++oy) {
      for (uint ox = 0u; ox < 2u; ++ox) {
        const ulong fd = f_donor_z * f_plane + (ulong)(f_hx + 2u * cx + ox) +
                         (ulong)(f_hy + 2u * cy + oy) * (ulong)f_nx;
        if ((f_flags[fd] & (uchar)1u) == 0u) {
          sx += f_u[fd];
          sy += f_u[f_cells + fd];
          sz += f_u[2ull * f_cells + fd];
          ++open;
        }
      }
    }
    if (open > 0u) {
      const float inv = 1.0f / (float)open;
      c_u[cg] = sx * inv;
      c_u[c_cells + cg] = sy * inv;
      c_u[2ull * c_cells + cg] = sz * inv;
    } else {
      c_u[cg] = 0.0f;
      c_u[c_cells + cg] = 0.0f;
      c_u[2ull * c_cells + cg] = 0.0f;
    }
  }

  const ulong cd = c_donor_z * c_plane + (ulong)(c_hx + cx) + (ulong)(c_hy + cy) * (ulong)c_nx;
  const bool cd_open = (c_flags[cd] & (uchar)1u) == 0u;
  const float ux = cd_open ? c_u[cd] : 0.0f;
  const float uy = cd_open ? c_u[c_cells + cd] : 0.0f;
  const float uz = cd_open ? c_u[2ull * c_cells + cd] : 0.0f;
  for (uint oy = 0u; oy < 2u; ++oy) {
    for (uint ox = 0u; ox < 2u; ++ox) {
      const ulong fg = f_ghost_z * f_plane + (ulong)(f_hx + 2u * cx + ox) +
                       (ulong)(f_hy + 2u * cy + oy) * (ulong)f_nx;
      const uchar fg_flag = f_flags[fg];
      if ((fg_flag & (uchar)3u) == 0u) {
        f_u[fg] = ux;
        f_u[f_cells + fg] = uy;
        f_u[2ull * f_cells + fg] = uz;
      }
    }
  }
}
