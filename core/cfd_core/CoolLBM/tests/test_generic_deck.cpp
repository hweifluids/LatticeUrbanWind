#include "generic/deck.hpp"
#include "generic/toml_parser.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(const bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void test_toml_parser() {
    const std::string src = R"TOML(
# Comment line
[case]
name = "demo_case"
path = 'C:\Users\demo\mesh.stl'

[domain]
size = [100.0, 50.0, 25.0]
resolution = [100, 50, 25]
enabled = true
count = 1_000_000

[boundaries]
west = { type = "velocity", velocity = [5.0, 0.0, 0.0] }

[[geometry]]
type = "box"
min = [10.0, 10.0, 0.0]
max = [20.0, 20.0, 10.0]

[[geometry]]
type = "sphere"
center = [40.0, 25.0, 12.0]
radius = 4.5
)TOML";

    coollbm::generic::TomlValue root;
    std::string err;
    require(coollbm::generic::parse_toml(src, root, err), "parse_toml failed: " + err);
    require(root.find("case")->find("name")->string_val == "demo_case", "case.name mismatch");
    require(root.find("case")->find("path")->string_val == "C:\\Users\\demo\\mesh.stl",
            "literal string backslashes were altered");
    require(root.find("domain")->find("count")->int_val == 1000000, "digit separator parsing failed");
    require(root.find("boundaries")->find("west")->find("type")->string_val == "velocity",
            "inline table parsing failed");
    require(root.find("geometry")->array_val.size() == 2u, "[[geometry]] array-of-tables count mismatch");

    // Duplicate key rejection
    coollbm::generic::TomlValue dup;
    require(!coollbm::generic::parse_toml("[a]\nx = 1\nx = 2\n", dup, err),
            "duplicate key was not rejected");
    require(err.find("duplicate") != std::string::npos, "duplicate key error not descriptive");
}

void test_deck_lattice_and_si() {
    const std::string lattice_toml = R"TOML(
[case]
name = "poiseuille"

[units]
mode = "lattice"

[domain]
resolution = [16, 16, 20]

[time]
steps = 500

[physics]
kinematic_viscosity = 0.05
body_force = [1.0e-5, 0.0, 0.0]

[boundaries.bottom]
type = "wall"

[boundaries.top]
type = "wall"
)TOML";

    coollbm::generic::CoolLBMDeck deck;
    std::string err;
    require(coollbm::generic::parse_coollbm_deck_text(lattice_toml, {}, deck, err),
            "lattice deck failed: " + err);
    require(deck.unit_mode == coollbm::generic::UnitMode::Lattice, "expected lattice unit mode");
    require(deck.resolved_grid[0] == 16u && deck.resolved_grid[2] == 20u, "grid mismatch");
    require(std::fabs(deck.resolved_nu_lbm - 0.05) < 1e-12, "nu_lbm mismatch");
    require(deck.faces[4].type == coollbm::generic::BoundaryType::Wall &&
            deck.faces[5].type == coollbm::generic::BoundaryType::Wall, "bottom/top wall mismatch");
    require(deck.faces[0].type == coollbm::generic::BoundaryType::Periodic, "default face should be periodic");

    // Periodic symmetry check must reject periodic west + wall east
    const std::string bad_periodic = R"TOML(
[units]
mode = "lattice"
[domain]
resolution = [16, 16, 16]
[time]
steps = 10
[physics]
kinematic_viscosity = 0.05
[boundaries.east]
type = "wall"
)TOML";
    require(!coollbm::generic::parse_coollbm_deck_text(bad_periodic, {}, deck, err),
            "asymmetric periodic pair should fail");
    require(err.find("periodic") != std::string::npos, "periodic error message missing");

    // Unknown key rejection
    const std::string bad_key = R"TOML(
[units]
mode = "lattice"
typo_option = 123
[domain]
resolution = [16, 16, 16]
[time]
steps = 10
)TOML";
    require(!coollbm::generic::parse_coollbm_deck_text(bad_key, {}, deck, err),
            "unknown key should fail");
    require(err.find("typo_option") != std::string::npos, "unknown key name missing in error");

    // Full SI + nesting + SurfaceIBM + particles + probes + statistics deck
    const std::string full_si = R"TOML(
[case]
name = "full_si_feature_check"

[units]
mode = "si"
reference_velocity = 8.0
lbm_reference_velocity = 0.08
density = 1.2

[domain]
size = [64.0, 32.0, 25.0]
cell_size = 1.0
gpu_split = [2, 1, 1]

[lattice]
velocity_set = "D3Q27"
ddf_storage = "FP16C"
thermal_enabled = true
thermal_lattice = "D3Q19"

[time]
duration = 2.0

[physics]
kinematic_viscosity = 1.5e-5
thermal_diffusivity = 2.1e-5

[physics.sgs]
enabled = true
cs = 0.17

[physics.wall_model]
enabled = true
z0_horizontal = 0.02
z0_vertical = 0.01

[physics.surface_ibm]
enabled = true
geometry_policy = "exterior_union"
marker_spacing_lu = 0.75

[boundaries.west]
type = "velocity"
velocity = [8.0, 0.0, 0.0]

[boundaries.east]
type = "open"

[boundaries.bottom]
type = "wall"

[boundaries.top]
type = "velocity"
velocity = [8.0, 0.0, 0.0]

[[geometry]]
type = "cylinder"
center = [20.0, 16.0, 8.0]
radius = 3.0
height = 12.0
axis = "z"
surface_ibm = true

[nesting]
enabled = true
z_interfaces = [12.0]

[particles]
enabled = true
mode = "automatic"
integrator = "rk4"
release_time = 0.0
release_interval = 0.5
automatic_spacing = [8.0, 8.0, 4.0]
output_interval = 0.5
lifetime = 5.0
max_particles = 50000

[[probes]]
name = "center"
position = [32.0, 16.0, 8.0]
interval = 5

[statistics]
enabled = true
window_steps = 50
stride = 2
turbulence_fields = ["tke", "ti"]

[output]
vtk = true
netcdf = true
)TOML";

    require(coollbm::generic::parse_coollbm_deck_text(full_si, {}, deck, err),
            "full SI deck failed: " + err);
    require(deck.resolved_grid[0] == 64u && deck.resolved_grid[1] == 32u && deck.resolved_grid[2] == 25u,
            "SI resolved grid mismatch");
    require(std::fabs(deck.resolved_dt - 0.01) < 1e-12, "SI resolved dt mismatch (expected 0.01s)");
    require(deck.resolved_steps == 200u, "SI duration->steps mismatch (expected 200)");
    require(deck.velocity_set == Momentum_Lattice::Q27, "D3Q27 mismatch");
    require(deck.thermal_lattice == Temperature_Lattice::Q19, "D3Q19 thermal mismatch");
    require(deck.nesting_enabled && deck.particles.enabled && deck.surface_ibm.enabled,
            "simultaneous nesting + particles + IBM flags mismatch");
    const std::string dump = coollbm::generic::format_coollbm_deck_dump(deck);
    require(dump.find("nesting_enabled = true") != std::string::npos &&
            dump.find("particles_enabled = true") != std::string::npos,
            "deck dump missing expected fields");
}

} // namespace

int main() {
    try {
        test_toml_parser();
        test_deck_lattice_and_si();
        std::cout << "CoolLBM generic TOML & deck tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "CoolLBM generic deck test FAILED: " << ex.what() << "\n";
        return 1;
    }
}
