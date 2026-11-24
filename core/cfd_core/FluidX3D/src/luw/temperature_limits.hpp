#pragma once

#include "../../../thermal_coupling_policy.hpp"

namespace luw::bc {

constexpr float k_temperature_ref_kelvin = 293.15f;
constexpr float k_temperature_min_kelvin = 223.15f;
constexpr float k_temperature_max_kelvin = 343.15f;
constexpr float k_boussinesq_relative_temperature_warning = 0.05f;

} // namespace luw::bc
