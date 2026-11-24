#include "generic/deck.hpp"
#include "generic/runner.hpp"
#include "gpu/driver.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(const bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

// Test 1: 3D Poiseuille channel flow in lattice units (pure periodic X/Y, wall bottom/top, body force)
// Analytical profile for halfway bounce-back walls at z=0 and z=Nz-1 (channel height H = Nz - 2):
//   u_x(z_idx) = (fx / (2*nu)) * y * (H - y), where y = z_idx - 0.5 for z_idx in [1, Nz-2].
void test_poiseuille_channel_gpu(const std::filesystem::path& work_dir) {
    const std::filesystem::path out_dir = work_dir / "poiseuille";
    std::filesystem::remove_all(out_dir);

    const std::string deck_text = R"TOML(
[case]
name = "poiseuille_3d"

[units]
mode = "lattice"

[domain]
resolution = [8, 8, 18]
gpu_split = [1, 1, 1]

[lattice]
velocity_set = "D3Q19"
ddf_storage = "FP32"
thermal_enabled = false

[time]
steps = 2500

[physics]
kinematic_viscosity = 0.1
body_force = [5.0e-5, 0.0, 0.0]

[boundaries.bottom]
type = "wall"

[boundaries.top]
type = "wall"

[[probes]]
name = "profile_z"
start = [4.0, 4.0, 1.5]
end = [4.0, 4.0, 16.5]
count = 16
interval = 2500

[output]
directory = "poiseuille"
prefix = "pois"
vtk = true
)TOML";

    coollbm::generic::CoolLBMDeck deck;
    std::string err;
    require(coollbm::generic::parse_coollbm_deck_text(deck_text, work_dir, deck, err),
            "Poiseuille parse failed: " + err);
    coollbm::generic::RunSummary summary;
    require(coollbm::generic::run_coollbm_case(deck, summary),
            "Poiseuille run failed: " + summary.error);
    require(summary.steps_completed == 2500u, "Poiseuille step count mismatch");

    // Validate probe CSV against exact parabolic Poiseuille solution
    const std::filesystem::path probe_csv = out_dir / "probes" / "pois_profile_z.csv";
    require(std::filesystem::is_regular_file(probe_csv), "Poiseuille probe CSV missing");
    std::ifstream in(probe_csv);
    std::string line;
    std::getline(in, line); // header
    int rows = 0;
    double max_rel_err = 0.0;
    const double H = 16.0;
    const double fx = 5.0e-5;
    const double nu = 0.1;
    const double u_peak = fx * H * H / (8.0 * nu); // = 0.016
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        for (char& c : line) if (c == ',') c = ' ';
        std::istringstream ss(line);
        double time = 0.0, x = 0.0, y = 0.0, z = 0.0, ux = 0.0, uy = 0.0, uz = 0.0;
        int pt = 0;
        require(static_cast<bool>(ss >> time >> pt >> x >> y >> z >> ux >> uy >> uz),
                "malformed probe CSV row");
        // Cell center z is (z_idx + 0.5); channel wall face is at z = 1.0 and z = 17.0
        const double dist = z - 1.0;
        const double u_exact = (fx / (2.0 * nu)) * dist * (H - dist);
        const double rel_err = std::fabs(ux - u_exact) / u_peak;
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        require(std::fabs(uy) < 1e-6 && std::fabs(uz) < 1e-6, "spurious transverse velocity in Poiseuille");
        ++rows;
    }
    require(rows == 16, "expected 16 Poiseuille probe points");
    require(max_rel_err < 0.02, "Poiseuille analytical error too high: " + std::to_string(max_rel_err));
    require(std::filesystem::is_regular_file(out_dir / "vtk" / "pois_000002500.vtk"),
            "Poiseuille VTK output missing");
    std::cout << "  [PASS] 3D Poiseuille channel (max rel err = " << max_rel_err << ")\n";
}

// Test 2: SI-unit flow past a cylinder with Vertical Nesting (2x/1x) + SurfaceIBM +
// Smagorinsky SGS + simultaneous Lagrangian Particle Advection + Welford stats + VTK/NetCDF/(VTKHDF)
void test_nested_cylinder_ibm_particles_gpu(const std::filesystem::path& work_dir) {
    const std::filesystem::path out_dir = work_dir / "cyl_nested";
    std::filesystem::remove_all(out_dir);

    std::string deck_text = R"TOML(
[case]
name = "cyl_nested_ibm_particles"

[units]
mode = "si"
reference_velocity = 5.0
lbm_reference_velocity = 0.08
density = 1.225

[domain]
size = [32.0, 24.0, 17.0]
origin = [0.0, 0.0, 0.0]
cell_size = 1.0
gpu_split = [1, 1, 1]

[lattice]
velocity_set = "D3Q19"
ddf_storage = "FP16C"
thermal_enabled = false

[time]
steps = 24

[physics]
kinematic_viscosity = 1.5e-4

[physics.sgs]
enabled = true
cs = 0.17326595

[physics.surface_ibm]
enabled = true
geometry_policy = "exterior_union"
marker_spacing_lu = 0.75
forcing_iterations = 6
relaxation = 1.0
retraction_lu = 0.5

[initial]
velocity = [5.0, 0.0, 0.0]

[boundaries.west]
type = "velocity"
velocity = [5.0, 0.0, 0.0]

[boundaries.east]
type = "open"

[boundaries.south]
type = "periodic"

[boundaries.north]
type = "periodic"

[boundaries.bottom]
type = "wall"

[boundaries.top]
type = "velocity"
velocity = [5.0, 0.0, 0.0]

[[geometry]]
type = "cylinder"
name = "pillar"
center = [12.0, 12.0, 6.0]
radius = 2.5
height = 8.0
axis = "z"
tessellation = 32
surface_ibm = true

[nesting]
enabled = true
z_interfaces = [8.0]

[particles]
enabled = true
mode = "automatic"
integrator = "rk4"
release_time = 0.0
release_interval = 0.1
automatic_spacing = [6.0, 6.0, 3.0]
output_interval = 0.1
lifetime = 5.0
max_particles = 5000

[[probes]]
name = "wake"
position = [20.0, 12.0, 5.0]
interval = 6

[statistics]
enabled = true
window_steps = 12
stride = 2
turbulence_fields = ["tke", "ti", "tls"]

[output]
directory = "cyl_nested"
prefix = "cyl"
vtk = true
netcdf = true
)TOML";
#if COOLLBM_HAS_VTKHDF
    deck_text += "vtkhdf = true\n";
#endif

    coollbm::generic::CoolLBMDeck deck;
    std::string err;
    require(coollbm::generic::parse_coollbm_deck_text(deck_text, work_dir, deck, err),
            "Nested cylinder parse failed: " + err);
    coollbm::generic::RunSummary summary;
    require(coollbm::generic::run_coollbm_case(deck, summary),
            "Nested cylinder run failed: " + summary.error);
    require(summary.steps_completed == 24u, "Nested cylinder step count mismatch");
    require(summary.avg_samples == 6u, "Nested cylinder avg sample count mismatch");
    require(summary.particles_total > 0u, "Nested cylinder expected particles > 0");
    require(std::filesystem::is_regular_file(out_dir / "vtk" / "cyl_000000024.vtk"), "VTK output missing");
    require(std::filesystem::is_regular_file(out_dir / "vtk" / "cyl_avg_000000024.vtk"), "avg VTK missing");
    require(std::filesystem::is_regular_file(out_dir / "netcdf" / "cyl_000000024.nc"), "NetCDF output missing");
#if COOLLBM_HAS_VTKHDF
    require(std::filesystem::is_regular_file(out_dir / "vtk" / "cyl_000000024.vtkhdf"), "VTKHDF output missing");
#endif
    require(std::filesystem::is_regular_file(out_dir / "probes" / "cyl_wake.csv"), "probe CSV missing");
    require(std::filesystem::is_regular_file(out_dir / "particles" / "cyl_particles_0.csv") &&
            std::filesystem::is_regular_file(out_dir / "particles" / "cyl_particles_24.csv"),
            "particle snapshot CSVs missing");
    std::cout << "  [PASS] SI Nested + SurfaceIBM + SGS + Particles + Probes + VTK/NetCDF/VTKHDF (particles="
              << summary.particles_total << ")\n";
}

} // namespace

int main() {
    try {
        // Skip with code 77 if no CUDA device is available
        if (cuInit(0u) != CUDA_SUCCESS) {
            std::cout << "CUDA driver unavailable; skipping CoolLBM generic GPU test.\n";
            return 77;
        }
        int gpu_count = 0;
        if (cuDeviceGetCount(&gpu_count) != CUDA_SUCCESS || gpu_count <= 0) {
            std::cout << "No CUDA device available; skipping CoolLBM generic GPU test.\n";
            return 77;
        }
        const std::filesystem::path work_dir =
            std::filesystem::temp_directory_path() / "coollbm_generic_gpu_test";
        std::filesystem::remove_all(work_dir);
        std::filesystem::create_directories(work_dir);

        test_poiseuille_channel_gpu(work_dir);
        test_nested_cylinder_ibm_particles_gpu(work_dir);

        std::filesystem::remove_all(work_dir);
        std::cout << "CoolLBM generic GPU solver tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "CoolLBM generic GPU test FAILED: " << ex.what() << "\n";
        return 1;
    }
}
