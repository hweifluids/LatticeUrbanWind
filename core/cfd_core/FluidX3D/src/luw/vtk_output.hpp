#pragma once

#include "../utilities.hpp"

namespace luw::run {

struct AvgTurbulenceOutput {
	bool tke = true;
	bool ti = true;
	bool tls = true;
};

void write_avg_vtk(const string& filename, uint Nx, uint Ny, uint Nz,
                   const float* u_avg, const float* rho_avg, const float* T_avg, const uchar* flags,
                   const float* M2_u, const float* M2_v, const float* M2_w,
                   ulong avg_count, bool convert_to_si_units, const AvgTurbulenceOutput& turbulence,
                   bool print_saved_message = true, uint Nz_write = 0u,
                   float spacing_override = 0.0f, const float3* origin_override = nullptr);

void write_nested_raw_vtk(const string& filename, uint Nx, uint Ny, uint Nz,
                          const float* data, uint components,
                          float spacing_si, const float3& origin_si,
                          float factor, float offset = 0.0f);

} // namespace luw::run
