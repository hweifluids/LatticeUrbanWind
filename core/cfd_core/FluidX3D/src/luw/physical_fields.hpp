#pragma once

#include "physical_output.hpp"
#include "../utilities.hpp"

#include <string>

namespace luw::cases {
struct CaseSettings;
}

namespace luw::run {

void write_physical_outputs(const cases::CaseSettings& deck, const luw::PhysicalGridView& view,
                            const luw::PhysicalAglSurfaceView& surface,
                            const std::string& results_vtk_dir, const std::string& results_netcdf_dir,
                            const std::string& name_prefix, ulong step);

} // namespace luw::run
