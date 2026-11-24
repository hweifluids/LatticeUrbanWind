#pragma once

#include "particle_advection_config.hpp"
#include "solver/lattice_config.hpp"
#include "surface_ibm_config.hpp"
#include "vk_inlet_settings.hpp"
#include "vtk_output.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace coollbm::generic {

enum class UnitMode {
    SI,
    Lattice
};

enum class FaceId : int {
    West = 0,   // -x
    East = 1,   // +x
    South = 2,  // -y
    North = 3,  // +y
    Bottom = 4, // -z
    Top = 5     // +z
};

enum class BoundaryType {
    Periodic,
    Wall,
    FreeSlip,
    Velocity,
    Pressure,
    Open
};

enum class VelocityProfileKind {
    Uniform,
    Parabolic,
    Table
};

struct FaceBoundarySpec {
    BoundaryType type = BoundaryType::Periodic;
    std::array<double, 3> velocity = {0.0, 0.0, 0.0}; // SI m/s or LBM lu/ts
    std::optional<double> density;                    // SI kg/m^3 or LBM rho
    VelocityProfileKind profile = VelocityProfileKind::Uniform;
    std::string profile_file;
    std::optional<double> temperature;                // SI K or LBM T
};

struct BufferNudgingSpec {
    bool enabled = false;
    double thickness = 0.0;        // SI m (si mode) or cells (lattice mode)
    int cells = 0;                 // optional explicit cell override
    double tau = 0.0;              // SI s (si mode) or steps (lattice mode)
    bool nudge_vertical = false;
    std::string downstream_face = "none"; // "none", "west", "east", "south", "north"
};

struct TopSpongeSpec {
    bool enabled = false;
    double thickness = 0.0;
    int cells = 0;
    double tau = 0.0;
};

enum class GeometryKind {
    Box,
    Sphere,
    Cylinder,
    Stl
};

enum class GeometryFlag {
    Solid,
    Equilibrium
};

struct GeometrySpec {
    GeometryKind kind = GeometryKind::Box;
    std::string name;
    // Box: either min/max OR center/size
    bool has_min_max = false;
    std::array<double, 3> min_corner = {0.0, 0.0, 0.0};
    std::array<double, 3> max_corner = {0.0, 0.0, 0.0};
    std::array<double, 3> center = {0.0, 0.0, 0.0};
    std::array<double, 3> size = {0.0, 0.0, 0.0};
    // Sphere / Cylinder
    double radius = 0.0;
    double height = 0.0;
    char axis = 'z'; // 'x', 'y', 'z'
    int tessellation = 48; // cylinder/sphere mesh resolution for SurfaceIBM
    // STL
    std::string file;
    std::array<double, 3> translate = {0.0, 0.0, 0.0};
    double scale = 1.0;
    // Common
    std::array<double, 3> velocity = {0.0, 0.0, 0.0};
    std::array<double, 3> angular_velocity = {0.0, 0.0, 0.0};
    bool surface_ibm = false;
    GeometryFlag flag = GeometryFlag::Solid;
    std::optional<double> temperature;
};

struct ProbeSpec {
    std::string name;
    bool is_line = false;
    std::array<double, 3> position = {0.0, 0.0, 0.0};
    std::array<double, 3> start = {0.0, 0.0, 0.0};
    std::array<double, 3> end = {0.0, 0.0, 0.0};
    std::uint32_t count = 1u;
    std::uint64_t interval = 1u;
};

struct CoolLBMDeck {
    // [case]
    std::string case_name = "coollbm_case";
    std::filesystem::path deck_path;
    std::filesystem::path base_dir;

    // [units]
    UnitMode unit_mode = UnitMode::SI;
    double reference_velocity = 1.0;     // SI m/s (ignored in Lattice mode)
    double lbm_reference_velocity = 0.08;
    double density = 1.225;              // SI kg/m^3 (1.0 in Lattice mode)
    double reference_temperature = 293.15;
    double temperature_scale = 1.0;

    // [domain]
    bool has_size = false;
    std::array<double, 3> size = {0.0, 0.0, 0.0};
    std::array<double, 3> origin = {0.0, 0.0, 0.0};
    double cell_size = 0.0;
    bool has_resolution = false;
    std::array<std::uint32_t, 3> resolution = {0u, 0u, 0u};
    std::array<std::uint32_t, 3> gpu_split = {1u, 1u, 1u};

    // [lattice]
    Momentum_Lattice velocity_set = Momentum_Lattice::Q19;
    DDF_Storage ddf_storage = DDF_Storage::FP16C;
    bool thermal_enabled = false;
    Temperature_Lattice thermal_lattice = Temperature_Lattice::Q7;

    // [time]
    bool has_steps = false;
    std::uint64_t steps = 0u;
    bool has_duration = false;
    double duration = 0.0;

    // [physics]
    double kinematic_viscosity = 1.48e-5; // SI m^2/s or LBM nu
    double thermal_diffusivity = 2.1e-5;  // SI m^2/s or LBM alpha
    std::array<double, 3> body_force = {0.0, 0.0, 0.0};
    std::array<double, 3> rotation = {0.0, 0.0, 0.0};
    std::array<double, 3> gravity = {0.0, 0.0, -9.81};
    bool buoyancy = false;
    double thermal_expansion = 3.4e-3;

    // [physics.sgs]
    Subgrid_Configuration sgs;
    std::uint64_t sgs_diagnostics_interval = 0u;

    // [physics.wall_model]
    Wall_Model_Configuration wall_model;

    // [physics.surface_ibm]
    coollbm::surface_ibm::Config surface_ibm;

    // [initial]
    std::array<double, 3> initial_velocity = {0.0, 0.0, 0.0};
    std::optional<double> initial_density;
    std::optional<double> initial_temperature;
    std::string initial_profile_file;

    // [boundaries.*]
    std::array<FaceBoundarySpec, 6> faces;
    BufferNudgingSpec buffer_nudging;
    TopSpongeSpec top_sponge;
    coollbm::bc::VkInletSettings vk_inlet;

    // [[geometry]]
    std::vector<GeometrySpec> geometries;

    // [nesting]
    bool nesting_enabled = false;
    std::vector<double> nesting_z_interfaces;

    // [particles]
    coollbm::particle_advection::Config particles;

    // [[probes]]
    std::vector<ProbeSpec> probes;

    // [statistics]
    bool statistics_enabled = false;
    bool has_statistics_start_step = false;
    std::uint64_t statistics_start_step = 0u;
    std::uint64_t statistics_window_steps = 0u;
    std::uint64_t statistics_stride = 1u;
    coollbm::run::AvgTurbulenceOutput statistics_turbulence;

    // [output]
    std::string output_dir = "results";
    std::string output_prefix;
    bool output_vtk = true;
    bool output_vtkhdf = false;
    bool output_netcdf = false;
    bool output_raw_vtk = false;
    std::uint64_t unsteady_interval = 0u;
    std::uint64_t unsteady_start_step = 0u;

    // Resolved grid & unit conversions (populated by parse_coollbm_deck)
    std::array<std::uint32_t, 3> resolved_grid = {0u, 0u, 0u};
    double resolved_dx = 1.0;
    double resolved_dt = 1.0;
    std::uint64_t resolved_steps = 0u;
    double resolved_nu_lbm = 1.0 / 6.0;
    double resolved_alpha_lbm = 1.0 / 6.0;
    double resolved_u_scale = 1.0; // u_lbm / u_phys

    CoolLBMDeck();
};

const char* unit_mode_name(UnitMode mode) noexcept;
const char* face_name(FaceId face) noexcept;
const char* boundary_type_name(BoundaryType type) noexcept;

bool parse_coollbm_deck_text(const std::string& text,
                             const std::filesystem::path& base_dir,
                             CoolLBMDeck& deck,
                             std::string& error);
bool parse_coollbm_deck(const std::filesystem::path& deck_path,
                        CoolLBMDeck& deck,
                        std::string& error);

std::string format_coollbm_deck_dump(const CoolLBMDeck& deck);
bool write_coollbm_deck_dump(const CoolLBMDeck& deck,
                             const std::filesystem::path& path,
                             std::string& error);

} // namespace coollbm::generic
