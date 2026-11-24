#include "runner.hpp"
#include "boundary_builder.hpp"
#include "geometry_builder.hpp"

#include "app/progress.hpp"
#include "app/run_report.hpp"
#include "coollbm_mpi.hpp"
#include "core/core.hpp"
#include "nested_grid_plan.hpp"
#include "nested_runtime.hpp"
#include "nested_solver.hpp"
#include "particle_advection.hpp"
#include "physical_output.hpp"
#include "solver/solver.hpp"
#include "surface_ibm.hpp"
#include "surface_ibm_geometry.hpp"
#include "vk_inlet.hpp"
#include "vtk_output.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <vector>

namespace coollbm::generic {

namespace {

struct ResolvedGenericProbe {
    std::string name;
    std::uint64_t interval = 1u;
    std::vector<std::array<double, 3>> coords;
    std::vector<ulong> uniform_cells;
    // For nested runs: (level_index, local_cell_index)
    std::vector<std::pair<std::size_t, ulong>> nested_bindings;
    std::vector<double> times;
    std::vector<float> velocities; // interleaved (ux, uy, uz) per point per time
};

std::filesystem::path resolve_output_dir(const CoolLBMDeck& deck) {
    std::filesystem::path out(deck.output_dir);
    if (out.is_relative() && !deck.base_dir.empty()) {
        out = deck.base_dir / out;
    }
    return out;
}

std::string format_step_suffix(const std::uint64_t step) {
    std::ostringstream ss;
    ss << std::setw(9) << std::setfill('0') << step;
    return ss.str();
}

void write_probe_csvs(const std::filesystem::path& output_dir,
                      const std::string& prefix,
                      const std::vector<ResolvedGenericProbe>& probes) {
    if (!coollbm::mpi_is_root() || probes.empty()) return;
    const std::filesystem::path probe_dir = output_dir / "probes";
    std::filesystem::create_directories(probe_dir);
    for (const ResolvedGenericProbe& p : probes) {
        const std::filesystem::path file = probe_dir / (prefix + "_" + p.name + ".csv");
        std::ofstream out(file, std::ios::out | std::ios::trunc);
        if (!out.is_open()) continue;
        out << std::setprecision(10);
        out << "time,point_index,x,y,z,ux,uy,uz\n";
        const std::size_t npts = p.coords.size();
        for (std::size_t ti = 0u; ti < p.times.size(); ++ti) {
            for (std::size_t pi = 0u; pi < npts; ++pi) {
                const std::size_t base = (ti * npts + pi) * 3u;
                out << p.times[ti] << ',' << pi << ','
                    << p.coords[pi][0] << ',' << p.coords[pi][1] << ',' << p.coords[pi][2] << ','
                    << p.velocities[base] << ',' << p.velocities[base + 1u] << ',' << p.velocities[base + 2u] << '\n';
            }
        }
    }
}

void write_physical_field_products(const CoolLBMDeck& deck,
                                   const coollbm::PhysicalGridView& view,
                                   const std::filesystem::path& output_dir,
                                   const std::uint64_t step) {
    if (!coollbm::mpi_is_root()) return;
    const std::string suffix = format_step_suffix(step);
    std::string io_err;
    if (deck.output_vtk) {
        const std::filesystem::path dir = output_dir / "vtk";
        std::filesystem::create_directories(dir);
        const std::string path = (dir / (deck.output_prefix + "_" + suffix + ".vtk")).string();
        if (coollbm::write_global_structured_vtk(path, view, io_err)) {
            log_info("Saved VTK field: " + path);
        } else {
            log_warning("Failed to write VTK field: " + io_err);
        }
    }
    if (deck.output_vtkhdf) {
        const std::filesystem::path dir = output_dir / "vtk";
        std::filesystem::create_directories(dir);
        const std::string path = (dir / (deck.output_prefix + "_" + suffix + ".vtkhdf")).string();
        if (coollbm::write_global_structured_vtkhdf(path, view, io_err)) {
            log_info("Saved VTKHDF field: " + path);
        } else {
            log_warning("Failed to write VTKHDF field: " + io_err);
        }
    }
    if (deck.output_netcdf) {
        const std::filesystem::path dir = output_dir / "netcdf";
        std::filesystem::create_directories(dir);
        const std::string path = (dir / (deck.output_prefix + "_" + suffix + ".nc")).string();
        if (coollbm::write_global_structured_netcdf(path, view, io_err)) {
            log_info("Saved NetCDF field: " + path);
        } else {
            log_warning("Failed to write NetCDF field: " + io_err);
        }
    }
}

void compute_statistics_window(const CoolLBMDeck& deck,
                               std::uint64_t& start_step,
                               std::uint64_t& window_steps) {
    start_step = 0u;
    window_steps = 0u;
    if (!deck.statistics_enabled || deck.resolved_steps == 0u) return;
    if (deck.has_statistics_start_step) {
        start_step = std::min(deck.statistics_start_step, deck.resolved_steps);
        window_steps = deck.resolved_steps > start_step ? (deck.resolved_steps - start_step) : 0u;
        if (deck.statistics_window_steps > 0u) {
            window_steps = std::min(window_steps, deck.statistics_window_steps);
        }
    } else if (deck.statistics_window_steps > 0u) {
        window_steps = std::min(deck.statistics_window_steps, deck.resolved_steps);
        start_step = deck.resolved_steps - window_steps + 1u;
    } else {
        // Default: average over second half of run
        start_step = deck.resolved_steps / 2u + 1u;
        window_steps = deck.resolved_steps - start_step + 1u;
    }
}

void apply_global_solver_features(const CoolLBMDeck& deck) {
    vtk_origin_shift = float3(0.0f);
    if (deck.unit_mode == UnitMode::SI) {
        units.set_m_kg_s_K(
            static_cast<float>(deck.resolved_grid[1]),
            static_cast<float>(deck.lbm_reference_velocity),
            1.0f, 1.0f,
            static_cast<float>(deck.resolved_grid[1] * deck.resolved_dx),
            static_cast<float>(deck.reference_velocity),
            static_cast<float>(deck.density),
            static_cast<float>(deck.temperature_scale));
        units.set_temperature_reference(1.0f, static_cast<float>(deck.reference_temperature));
    } else {
        units.set_m_kg_s_K(1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f);
        units.set_temperature_reference(1.0f, 1.0f);
    }

    if (!set_momentum_lattice(deck.velocity_set)) {
        throw std::runtime_error("failed to select momentum velocity set");
    }
    if (!set_ddf_storage(deck.ddf_storage)) {
        throw std::runtime_error("failed to select DDF storage format");
    }
    if (!set_temperature_lattice(deck.thermal_lattice)) {
        throw std::runtime_error("failed to select thermal lattice");
    }
    if (!set_thermal_lattice_enabled(deck.thermal_enabled)) {
        throw std::runtime_error("failed to configure thermal lattice state");
    }
    if (!set_subgrid_configuration(deck.sgs)) {
        throw std::runtime_error("invalid Smagorinsky SGS configuration");
    }
    Wall_Model_Configuration wm = deck.wall_model;
    wm.molecular_nu_m2_s = static_cast<float>(deck.kinematic_viscosity);
    if (!set_wall_model_configuration(wm)) {
        throw std::runtime_error("invalid wall model configuration");
    }
    coollbm::surface_ibm::set_config(deck.surface_ibm);
}

std::vector<ResolvedGenericProbe> resolve_uniform_probes(const CoolLBMDeck& deck,
                                                         const coollbm::solver::Solver& solver) {
    std::vector<ResolvedGenericProbe> result;
    const uint nx = solver.grid().size(0u);
    const uint ny = solver.grid().size(1u);
    const uint nz = solver.grid().size(2u);

    auto snap = [](double coord, double origin, double dx, uint n) -> uint {
        const long long idx = std::llround((coord - origin) / dx - 0.5);
        return static_cast<uint>(std::clamp<long long>(idx, 0ll, static_cast<long long>(n - 1u)));
    };

    for (const ProbeSpec& spec : deck.probes) {
        ResolvedGenericProbe p;
        p.name = spec.name;
        p.interval = spec.interval;
        const std::uint32_t count = spec.is_line ? spec.count : 1u;
        p.coords.reserve(count);
        p.uniform_cells.reserve(count);
        for (std::uint32_t i = 0u; i < count; ++i) {
            const double t = (count > 1u) ? static_cast<double>(i) / static_cast<double>(count - 1u) : 0.0;
            const std::array<double, 3> pos = spec.is_line
                ? std::array<double, 3>{
                    spec.start[0] + t * (spec.end[0] - spec.start[0]),
                    spec.start[1] + t * (spec.end[1] - spec.start[1]),
                    spec.start[2] + t * (spec.end[2] - spec.start[2])}
                : spec.position;
            const uint ix = snap(pos[0], deck.origin[0], deck.resolved_dx, nx);
            const uint iy = snap(pos[1], deck.origin[1], deck.resolved_dx, ny);
            const uint iz = snap(pos[2], deck.origin[2], deck.resolved_dx, nz);
            p.coords.push_back({
                deck.origin[0] + (static_cast<double>(ix) + 0.5) * deck.resolved_dx,
                deck.origin[1] + (static_cast<double>(iy) + 0.5) * deck.resolved_dx,
                deck.origin[2] + (static_cast<double>(iz) + 0.5) * deck.resolved_dx});
            p.uniform_cells.push_back(solver.grid().index(ix, iy, iz));
        }
        result.push_back(std::move(p));
    }
    return result;
}

bool run_uniform_case(const CoolLBMDeck& deck,
                      const BuiltGeometrySet& geometries,
                      const BoundarySetupSummary& bsummary_in,
                      const std::filesystem::path& output_dir,
                      const double preprocess_before_solver,
                      RunSummary& summary) {
    Clock prep_clock;
    BoundarySetupSummary bsummary = bsummary_in;

    const float nu_lbm = static_cast<float>(deck.resolved_nu_lbm);
    const float alpha_lbm = static_cast<float>(deck.resolved_alpha_lbm);
    const bool buoyancy_req = deck.thermal_enabled && deck.buoyancy;
    const float beta_lbm = buoyancy_req
        ? (deck.unit_mode == UnitMode::SI ? units.beta(static_cast<float>(deck.thermal_expansion))
                                          : static_cast<float>(deck.thermal_expansion))
        : 0.0f;
    const float accel_scale = static_cast<float>((deck.resolved_dt * deck.resolved_dt) / deck.resolved_dx);
    const float fx_lbm = static_cast<float>(deck.body_force[0]) * accel_scale;
    const float fy_lbm = static_cast<float>(deck.body_force[1]) * accel_scale;
    const float fz_lbm = static_cast<float>(deck.body_force[2]) * accel_scale;

    coollbm::solver::CaseCoefficients coeffs;
    coeffs.viscosity(nu_lbm).thermal(alpha_lbm, beta_lbm).volume_force(fx_lbm, fy_lbm, fz_lbm);

    coollbm::solver::Solver solver(
        deck.resolved_grid[0], deck.resolved_grid[1], deck.resolved_grid[2],
        deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2],
        coeffs);

    const Coriolis_Configuration cor = get_coriolis_configuration();
    solver.set_rotation(cor.omega_x_lbm, cor.omega_y_lbm, cor.omega_z_lbm);
    if (buoyancy_req) {
        solver.set_gravity(
            static_cast<float>(deck.gravity[0]) * accel_scale,
            static_cast<float>(deck.gravity[1]) * accel_scale,
            static_cast<float>(deck.gravity[2]) * accel_scale);
    } else {
        solver.set_gravity(0.0f, 0.0f, 0.0f);
    }
    if (deck.thermal_enabled && bsummary.temperature_outlet_face > 0) {
        solver.set_temperature_outlet_face(bsummary.temperature_outlet_face);
    }

    voxelize_geometries(solver, deck, geometries);
    std::string bc_err;
    if (!apply_initial_and_boundaries(solver, deck, bsummary, bc_err)) {
        summary.error = bc_err;
        return false;
    }

    // SurfaceIBM attachment
    if (deck.surface_ibm.enabled && geometries.combined_ibm_mesh_lu) {
        std::vector<coollbm::surface_ibm::Marker> markers;
        coollbm::surface_ibm::GeometryReport report;
        std::string ibm_err;
        if (!coollbm::surface_ibm::build_surface_ibm_geometry(
                *geometries.combined_ibm_mesh_lu, deck.surface_ibm, markers, report, ibm_err)) {
            summary.error = "SurfaceIBM geometry failed: " + ibm_err;
            return false;
        }
        coollbm::surface_ibm::attach(solver, markers);
        const auto stats = coollbm::surface_ibm::statistics(solver);
        log_info("SurfaceIBM attached: markers=" + std::to_string(stats.markers) +
                 ", active_cells=" + std::to_string(stats.active_cells));
    }

    // Optional VK synthetic turbulence inlet
    std::unique_ptr<coollbm::bc::VonKarmanInletUpdater> vk_updater;
    if (deck.vk_inlet.enable) {
        coollbm::bc::VkInletRuntimeConfig vk_cfg =
            coollbm::bc::make_vk_runtime_config(deck.vk_inlet, bsummary.downstream_bc_token);
        vk_updater = std::make_unique<coollbm::bc::VonKarmanInletUpdater>(vk_cfg);
        if (!vk_updater->initialize(solver)) {
            vk_updater.reset();
            log_warning("VK turbulence inlet enabled but no eligible inflow faces were found.");
        }
    }

    // Initialize solver fields on devices
    solver.initialize();
    if (bsummary.free_slip_face_mask != 0u) {
        solver.free_slip(bsummary.free_slip_face_mask);
    }

    // Statistics
    std::uint64_t avg_start = 0u, avg_window = 0u;
    compute_statistics_window(deck, avg_start, avg_window);
    const bool use_device_stats = avg_window > 0u && solver.enable_statistics(deck.thermal_enabled, 0u);
    if (use_device_stats) solver.reset_statistics();

    // Probes
    std::vector<ResolvedGenericProbe> probes = resolve_uniform_probes(deck, solver);
    std::vector<ulong> all_probe_cells;
    for (const auto& p : probes) {
        all_probe_cells.insert(all_probe_cells.end(), p.uniform_cells.begin(), p.uniform_cells.end());
    }
    const bool device_probes = !all_probe_cells.empty() && solver.configure_probes(all_probe_cells, 0u);
    std::vector<float> probe_scratch;

    // Lagrangian particle advection
    std::unique_ptr<coollbm::ParticleAdvection> particles;
    if (deck.particles.enabled) {
        coollbm::ParticleAdvectionGeometry pgeom;
        pgeom.lattice_origin_m = {
            deck.origin[0] + 0.5 * deck.resolved_dx,
            deck.origin[1] + 0.5 * deck.resolved_dx,
            deck.origin[2] + 0.5 * deck.resolved_dx};
        pgeom.spacing_m = deck.resolved_dx;
        particles = std::make_unique<coollbm::ParticleAdvection>(
            solver, deck.particles, pgeom, deck.resolved_steps,
            deck.base_dir, output_dir / "particles", deck.output_prefix);
        particles->initialize();
        particles->write_snapshot_if_due(0u, true);
        summary.particles_total = particles->particle_count();
        log_info("Particle advection initialized: count=" + std::to_string(summary.particles_total));
    }

    // Diagnostics CSVs
    std::ofstream sgs_csv;
    if (deck.sgs.enabled && deck.sgs_diagnostics_interval > 0u && coollbm::mpi_is_root()) {
        std::filesystem::create_directories(output_dir);
        sgs_csv.open(output_dir / (deck.output_prefix + "_sgs_diagnostics.csv"));
        sgs_csv << "step,time,mean_nu_t_lbm,max_nu_t_lbm,count\n";
    }
    std::ofstream ibm_csv;
    if (solver.has_immersed_forcing() && deck.surface_ibm.diagnostics_interval > 0u && coollbm::mpi_is_root()) {
        std::filesystem::create_directories(output_dir);
        ibm_csv.open(output_dir / (deck.output_prefix + "_surface_ibm_diagnostics.csv"));
        ibm_csv << "step,time,iterations,converged,max_slip_lu,rms_slip_lu,fx_lu,fy_lu,fz_lu\n";
    }

    summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();

    // Main time loop
    Clock solve_clock;
    coollbm::app::print_run_report(solver, deck.resolved_steps);
    coollbm::app::run_progress().begin(
        &solver, coollbm::app::workload_of(solver), 0u, 0u, deck.resolved_steps);
    const double u_si_factor = 1.0 / deck.resolved_u_scale;
    const double rho_si_factor = deck.density;
    std::uint64_t avg_count = 0u;
    const bool need_macros_every_step =
        (particles != nullptr) || solver.has_immersed_forcing() || (bsummary.free_slip_face_mask != 0u);

    auto write_uniform_snapshot = [&](const std::uint64_t snap_step) {
        solver.velocity().download();
        solver.density().download();
        solver.flags().download();
        if (deck.thermal_enabled) solver.temperature().download();
        const uint nx_s = solver.grid().size(0u);
        const uint ny_s = solver.grid().size(1u);
        const uint nz_s = solver.grid().size(2u);
        const std::size_t cells_s = static_cast<std::size_t>(solver.grid().cells());
        std::vector<float> ux_flat(cells_s), uy_flat(cells_s), uz_flat(cells_s), rho_flat(cells_s), t_flat;
        std::vector<uchar> flags_flat(cells_s);
        solver.velocity().copy_contiguous_component(0u, ux_flat.data(), 0u, nz_s);
        solver.velocity().copy_contiguous_component(1u, uy_flat.data(), 0u, nz_s);
        solver.velocity().copy_contiguous_component(2u, uz_flat.data(), 0u, nz_s);
        solver.density().copy_contiguous_component(0u, rho_flat.data(), 0u, nz_s);
        solver.flags().copy_contiguous_component(0u, flags_flat.data(), 0u, nz_s);
        if (deck.thermal_enabled) {
            t_flat.resize(cells_s);
            solver.temperature().copy_contiguous_component(0u, t_flat.data(), 0u, nz_s);
        }
        coollbm::PhysicalGridView view;
        view.nx = nx_s;
        view.ny = ny_s;
        view.nz = nz_s;
        view.origin_x = deck.origin[0] + 0.5 * deck.resolved_dx;
        view.origin_y = deck.origin[1] + 0.5 * deck.resolved_dx;
        view.origin_z = deck.origin[2] + 0.5 * deck.resolved_dx;
        view.spacing_x = deck.resolved_dx;
        view.spacing_y = deck.resolved_dx;
        view.spacing_z = deck.resolved_dx;
        view.velocity_x = ux_flat.data();
        view.velocity_y = uy_flat.data();
        view.velocity_z = uz_flat.data();
        view.density = rho_flat.data();
        view.flags = flags_flat.data();
        view.velocity_scale = u_si_factor;
        view.density_scale = rho_si_factor;
        if (deck.thermal_enabled) {
            view.temperature = t_flat.data();
            view.temperature_scale = (deck.unit_mode == UnitMode::SI) ? deck.temperature_scale : 1.0;
            view.temperature_offset = (deck.unit_mode == UnitMode::SI)
                ? (deck.reference_temperature - deck.temperature_scale) : 0.0;
        }
        write_physical_field_products(deck, view, output_dir, snap_step);
    };

    for (std::uint64_t step = 0u; step < deck.resolved_steps; ++step) {
        if (vk_updater) {
            vk_updater->update(solver, static_cast<ulong>(step));
            if (particles) particles->refresh_velocity_before_lbm_step();
        }
        const std::uint64_t next_step = step + 1u;
        const bool need_stats = use_device_stats && next_step >= avg_start &&
            next_step < avg_start + avg_window && ((next_step - avg_start) % deck.statistics_stride) == 0u;
        bool need_probe = false;
        for (const auto& p : probes) {
            if (next_step % p.interval == 0u) { need_probe = true; break; }
        }
        const bool need_unsteady = deck.unsteady_interval > 0u &&
            next_step >= deck.unsteady_start_step && (next_step % deck.unsteady_interval) == 0u;
        solver.set_step_writes_macros(
            need_macros_every_step || need_stats || need_probe || need_unsteady || next_step == deck.resolved_steps);

        solver.step();
        if (bsummary.free_slip_face_mask != 0u) {
            solver.free_slip(bsummary.free_slip_face_mask);
        }
        if (particles) {
            particles->advance_after_lbm_step(step);
            particles->write_snapshot_if_due(next_step, false);
        }
        if (need_stats) {
            ++avg_count;
            solver.sample_statistics(static_cast<ulong>(avg_count));
        }
        if (need_probe) {
            const double t_now = static_cast<double>(next_step) * deck.resolved_dt;
            if (device_probes) {
                solver.sample_probes(probe_scratch);
                std::size_t cursor = 0u;
                for (auto& p : probes) {
                    const std::size_t npts = p.coords.size();
                    if (next_step % p.interval == 0u) {
                        p.times.push_back(t_now);
                        for (std::size_t i = 0u; i < npts; ++i) {
                            const std::size_t b = (cursor + i) * 3u;
                            p.velocities.push_back(static_cast<float>(probe_scratch[b] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(probe_scratch[b + 1u] * u_si_factor));
                            p.velocities.push_back(static_cast<float>(probe_scratch[b + 2u] * u_si_factor));
                        }
                    }
                    cursor += npts;
                }
            } else {
                solver.velocity().download();
                for (auto& p : probes) {
                    if (next_step % p.interval != 0u) continue;
                    p.times.push_back(t_now);
                    for (const ulong cell : p.uniform_cells) {
                        p.velocities.push_back(static_cast<float>(solver.velocity().x[cell] * u_si_factor));
                        p.velocities.push_back(static_cast<float>(solver.velocity().y[cell] * u_si_factor));
                        p.velocities.push_back(static_cast<float>(solver.velocity().z[cell] * u_si_factor));
                    }
                }
            }
        }
        if (sgs_csv.is_open() && (next_step % deck.sgs_diagnostics_interval) == 0u) {
            const Subgrid_Statistics st = solver.subgrid_statistics();
            if (st.valid) {
                sgs_csv << next_step << ',' << (static_cast<double>(next_step) * deck.resolved_dt)
                        << ',' << st.mean_nu_t << ',' << st.max_nu_t << ',' << st.count << '\n';
            }
        }
        if (ibm_csv.is_open() && (next_step % deck.surface_ibm.diagnostics_interval) == 0u) {
            const auto st = coollbm::surface_ibm::statistics(solver);
            if (st.valid) {
                ibm_csv << next_step << ',' << (static_cast<double>(next_step) * deck.resolved_dt)
                        << ',' << st.iterations << ',' << (st.converged ? 1 : 0)
                        << ',' << st.max_slip_lu << ',' << st.rms_slip_lu
                        << ',' << st.reaction_force_lu.x << ',' << st.reaction_force_lu.y
                        << ',' << st.reaction_force_lu.z << '\n';
            }
        }
        if (need_unsteady) {
            write_uniform_snapshot(next_step);
        }
        coollbm::app::run_progress().advance(next_step);
    }
    solver.synchronize();
    coollbm::app::run_progress().end(&solver);
    summary.solve_seconds = solve_clock.stop();
    summary.steps_completed = deck.resolved_steps;
    summary.avg_samples = avg_count;

    // Final particle snapshot
    if (particles) {
        particles->write_snapshot_if_due(deck.resolved_steps, true);
        summary.particles_migrated = particles->migrated_particles();
        log_info("Particle migrations: " + std::to_string(summary.particles_migrated));
    }

    // Final field outputs
    solver.refresh_macros();
    write_uniform_snapshot(deck.resolved_steps);

    if (deck.output_raw_vtk && coollbm::mpi_is_root()) {
        const std::string raw_dir = (output_dir / "vtk").string() + "/";
        std::filesystem::create_directories(output_dir / "vtk");
        solver.velocity().write_host_to_vtk(raw_dir + deck.output_prefix + "_raw_", deck.unit_mode == UnitMode::SI);
        solver.density().write_host_to_vtk(raw_dir + deck.output_prefix + "_raw_", deck.unit_mode == UnitMode::SI);
        if (deck.thermal_enabled) {
            solver.temperature().write_host_to_vtk(raw_dir + deck.output_prefix + "_raw_", deck.unit_mode == UnitMode::SI);
        }
    }

    if (avg_count > 0u && use_device_stats && coollbm::mpi_is_root()) {
        std::vector<float> mu, mrho, mT, m2u, m2v, m2w;
        solver.read_statistics(mu, mrho, mT, m2u, m2v, m2w);
        const uint nx_s = solver.grid().size(0u);
        const uint ny_s = solver.grid().size(1u);
        const uint nz_s = solver.grid().size(2u);
        std::vector<uchar> flags_flat(static_cast<std::size_t>(solver.grid().cells()));
        solver.flags().copy_contiguous_component(0u, flags_flat.data(), 0u, nz_s);
        const std::filesystem::path vtk_dir = output_dir / "vtk";
        std::filesystem::create_directories(vtk_dir);
        const std::string avg_path =
            (vtk_dir / (deck.output_prefix + "_avg_" + format_step_suffix(deck.resolved_steps) + ".vtk")).string();
        const float3 origin_f(
            static_cast<float>(deck.origin[0] + 0.5 * deck.resolved_dx),
            static_cast<float>(deck.origin[1] + 0.5 * deck.resolved_dx),
            static_cast<float>(deck.origin[2] + 0.5 * deck.resolved_dx));
        coollbm::run::write_avg_vtk(
            avg_path, nx_s, ny_s, nz_s,
            mu.data(), mrho.data(), mT.empty() ? nullptr : mT.data(), flags_flat.data(),
            m2u.data(), m2v.data(), m2w.data(), static_cast<ulong>(avg_count),
            deck.unit_mode == UnitMode::SI, deck.statistics_turbulence, true, 0u,
            static_cast<float>(deck.resolved_dx), &origin_f);
    }

    write_probe_csvs(output_dir, deck.output_prefix, probes);
    summary.succeeded = true;
    return true;
}

bool run_nested_case(const CoolLBMDeck& deck,
                     const BuiltGeometrySet& geometries,
                     const BoundarySetupSummary& bsummary_in,
                     const std::filesystem::path& output_dir,
                     const double preprocess_before_solver,
                     RunSummary& summary) {
    Clock prep_clock;
    BoundarySetupSummary bsummary = bsummary_in;

    const double coarse_dx = deck.resolved_dx;
    const double physical_air_height = static_cast<double>(deck.resolved_grid[2] - 1u) * coarse_dx;
    const double ground_top_z = deck.origin[2] + coarse_dx;

    const coollbm::VerticalNestingPlan plan = coollbm::make_vertical_nesting_plan(
        deck.nesting_z_interfaces, coarse_dx, physical_air_height,
        deck.resolved_grid[0], deck.resolved_grid[1],
        deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2], ground_top_z);
    if (!plan.valid) {
        summary.error = "invalid vertical nesting plan: " + plan.error;
        return false;
    }

    const float nu_lbm = static_cast<float>(deck.resolved_nu_lbm);
    const float alpha_lbm = static_cast<float>(deck.resolved_alpha_lbm);
    const bool buoyancy_req = deck.thermal_enabled && deck.buoyancy;
    const float beta_lbm = buoyancy_req
        ? (deck.unit_mode == UnitMode::SI ? units.beta(static_cast<float>(deck.thermal_expansion))
                                          : static_cast<float>(deck.thermal_expansion))
        : 0.0f;
    const float accel_scale = static_cast<float>((deck.resolved_dt * deck.resolved_dt) / deck.resolved_dx);

    // 1. Capture coarse seed state (without IBM buffers on the temporary seed solver)
    coollbm::NestedSeedState seed;
    {
        const coollbm::surface_ibm::ScopedConfig no_ibm_seed{coollbm::surface_ibm::Config{}};
        coollbm::solver::CaseCoefficients coeffs;
        coeffs.viscosity(nu_lbm).thermal(alpha_lbm, beta_lbm);
        coollbm::solver::Solver seed_solver(
            deck.resolved_grid[0], deck.resolved_grid[1], deck.resolved_grid[2],
            deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2], coeffs);
        voxelize_geometries(seed_solver, deck, geometries);
        std::string bc_err;
        if (!apply_initial_and_boundaries(seed_solver, deck, bsummary, bc_err)) {
            summary.error = bc_err;
            return false;
        }
        seed = coollbm::capture_nested_seed_state(seed_solver);
    }

    // 2. Build nested hierarchy
    coollbm::NestedLbmPhysics nphys;
    nphys.coarse_nu = nu_lbm;
    nphys.coarse_alpha = alpha_lbm;
    nphys.beta = beta_lbm;
    if (buoyancy_req) {
        nphys.coarse_buoyancy_gx = static_cast<float>(deck.gravity[0]) * accel_scale;
        nphys.coarse_buoyancy_gy = static_cast<float>(deck.gravity[1]) * accel_scale;
        nphys.coarse_buoyancy_gz = static_cast<float>(deck.gravity[2]) * accel_scale;
    }
    const Coriolis_Configuration cor = get_coriolis_configuration();
    nphys.coarse_omega_x = cor.omega_x_lbm;
    nphys.coarse_omega_y = cor.omega_y_lbm;
    nphys.coarse_omega_z = cor.omega_z_lbm;
    nphys.temperature_outlet_face = deck.thermal_enabled ? bsummary.temperature_outlet_face : 0;
    nphys.coarse_dt_si = deck.resolved_dt;

    // Provide a valid mesh to build_nested_vertical_lbm; if no solid geometry
    // was configured, place a single submerged triangle far below z = 0 so
    // common-finest rasterization produces an all-fluid interior mask cleanly.
    Mesh submerged_dummy(1u, float3(-10.0f, -10.0f, -10.0f));
    submerged_dummy.p0[0] = float3(-10.0f, -10.0f, -10.0f);
    submerged_dummy.p1[0] = float3(-9.0f, -10.0f, -10.0f);
    submerged_dummy.p2[0] = float3(-10.0f, -9.0f, -10.0f);
    submerged_dummy.find_bounds();
    const Mesh& nested_mesh = geometries.combined_solid_mesh_lu
        ? *geometries.combined_solid_mesh_lu : submerged_dummy;

    coollbm::NestedVerticalLbm nested;
    std::string nested_err;
    if (!coollbm::build_nested_vertical_lbm(
            plan, seed, nested_mesh,
            deck.gpu_split[0], deck.gpu_split[1], deck.gpu_split[2],
            nphys, nested, nested_err)) {
        summary.error = "nested hierarchy build failed: " + nested_err;
        return false;
    }

    auto scheduler = std::make_unique<coollbm::NestedLbmScheduler>(nested.make_scheduler_levels());
    scheduler->set_interface_hook(
        [](coollbm::NestedLbmLevel& upper,
           coollbm::NestedLbmLevel& lower,
           const coollbm::NestedExchangePhase phase) {
            if (coollbm::NestedVolumetricBridge::supported(upper, lower))
                coollbm::NestedVolumetricBridge::exchange(upper, lower, phase);
            else
                coollbm::NestedMacroPlaneBridge::exchange(upper, lower);
        });

    // Optional nested VK turbulence inlet
    std::vector<std::unique_ptr<coollbm::bc::VonKarmanInletUpdater>> vk_updaters;
    if (deck.vk_inlet.enable) {
        vk_updaters.resize(nested.levels.size());
        uint active_vk = 0u;
        for (std::size_t li = 0u; li < nested.levels.size(); ++li) {
            const auto& owned = nested.levels[li];
            const float ratio = static_cast<float>(owned.plan.ratio_to_coarse);
            coollbm::bc::VkInletRuntimeConfig vk_cfg =
                coollbm::bc::make_vk_runtime_config(deck.vk_inlet, bsummary.downstream_bc_token);
            vk_cfg.coordinate_scale = 1.0f / ratio;
            vk_cfg.coordinate_offset = float3(
                0.5f * vk_cfg.coordinate_scale - 0.5f,
                0.5f * vk_cfg.coordinate_scale - 0.5f,
                static_cast<float>(owned.plan.z_begin_agl_si / coarse_dx + 1.0) -
                    static_cast<float>(owned.plan.physical_first_z()) * vk_cfg.coordinate_scale);
            vk_cfg.allow_top_face = (li == 0u);
            vk_cfg.has_top_coordinate_z = vk_cfg.allow_top_face;
            vk_cfg.top_coordinate_z = static_cast<float>(seed.nz - 1u);
            auto upd = std::make_unique<coollbm::bc::VonKarmanInletUpdater>(vk_cfg);
            if (upd->initialize(*owned.solver)) {
                vk_updaters[li] = std::move(upd);
                ++active_vk;
            }
        }
        if (active_vk > 0u) {
            scheduler->set_level_before_step_hook(
                [&](coollbm::NestedLbmLevel& lvl, const double time_si, const std::uint64_t) {
                    const double coarse_t = time_si / deck.resolved_dt;
                    for (std::size_t i = 0u; i < nested.levels.size(); ++i) {
                        if (nested.levels[i].solver.get() == lvl.solver && vk_updaters[i]) {
                            vk_updaters[i]->update_at_lattice_time(*lvl.solver, coarse_t);
                            break;
                        }
                    }
                });
        }
    }

    scheduler->initialize();

    // Statistics
    std::uint64_t avg_start = 0u, avg_window = 0u;
    compute_statistics_window(deck, avg_start, avg_window);
    bool nested_stats_active = false;
    if (avg_window > 0u) {
        nested_stats_active = true;
        for (auto& owned : nested.levels) {
            if (!owned.solver->enable_statistics(deck.thermal_enabled, 0u)) {
                nested_stats_active = false;
                break;
            }
        }
        if (!nested_stats_active) {
            for (auto& owned : nested.levels) owned.solver->disable_statistics();
        } else {
            for (auto& owned : nested.levels) owned.solver->reset_statistics();
        }
    }

    // Simultaneous nested Lagrangian particle advection
    std::unique_ptr<coollbm::NestedParticleAdvection> particles;
    if (deck.particles.enabled) {
        std::vector<coollbm::NestedParticleAdvectionLevel> plevels;
        plevels.reserve(nested.levels.size());
        for (const auto& owned : nested.levels) {
            coollbm::NestedParticleAdvectionLevel pl;
            pl.solver = owned.solver.get();
            pl.ratio_to_coarse = owned.plan.ratio_to_coarse;
            pl.physical_first_z = owned.plan.physical_first_z();
            pl.physical_end_z = owned.plan.physical_end_z();
            pl.lower_ghost_z = owned.plan.lower_ghost_z();
            pl.upper_ghost_z = owned.plan.upper_ghost_z();
            pl.spacing_m = owned.plan.dx_si;
            pl.z_begin_agl_m = owned.plan.z_begin_agl_si;
            pl.z_end_agl_m = owned.plan.z_end_agl_si;
            pl.lattice_origin_m = {
                deck.origin[0] + 0.5 * owned.plan.dx_si,
                deck.origin[1] + 0.5 * owned.plan.dx_si,
                ground_top_z + owned.plan.z_begin_agl_si +
                    (0.5 - static_cast<double>(owned.plan.physical_first_z())) * owned.plan.dx_si
            };
            pl.label = owned.plan.label;
            plevels.push_back(std::move(pl));
        }
        particles = std::make_unique<coollbm::NestedParticleAdvection>(
            std::move(plevels), deck.particles, deck.resolved_dt, deck.resolved_steps,
            deck.base_dir, output_dir / "particles", deck.output_prefix);
        particles->initialize();
        particles->write_snapshot_if_due(0u, true);
        summary.particles_total = particles->particle_count();
        log_info("Nested particle advection initialized: count=" + std::to_string(summary.particles_total) +
                 ", substeps=" + std::to_string(particles->substeps_per_coarse_step()) + "/coarse");
    }

    // Resolve Cartesian probes onto owning nested levels
    std::vector<ResolvedGenericProbe> probes;
    for (const ProbeSpec& spec : deck.probes) {
        ResolvedGenericProbe p;
        p.name = spec.name;
        p.interval = spec.interval;
        const std::uint32_t count = spec.is_line ? spec.count : 1u;
        for (std::uint32_t i = 0u; i < count; ++i) {
            const double t = (count > 1u) ? static_cast<double>(i) / static_cast<double>(count - 1u) : 0.0;
            const std::array<double, 3> pos = spec.is_line
                ? std::array<double, 3>{
                    spec.start[0] + t * (spec.end[0] - spec.start[0]),
                    spec.start[1] + t * (spec.end[1] - spec.start[1]),
                    spec.start[2] + t * (spec.end[2] - spec.start[2])}
                : spec.position;
            const double z_rel = std::clamp(pos[2] - ground_top_z, 0.0, physical_air_height - 1.0e-9);
            std::size_t owner = nested.levels.size() - 1u;
            for (std::size_t li = 0u; li < nested.levels.size(); ++li) {
                const auto& lp = nested.levels[li].plan;
                if (z_rel >= lp.z_begin_agl_si && z_rel < lp.z_end_agl_si) {
                    owner = li;
                    break;
                }
            }
            const auto& owned = nested.levels[owner];
            const double ldx = owned.plan.dx_si;
            const long long ix = std::clamp<long long>(
                std::llround((pos[0] - deck.origin[0]) / ldx - 0.5), 0ll, static_cast<long long>(owned.plan.nx - 1u));
            const long long iy = std::clamp<long long>(
                std::llround((pos[1] - deck.origin[1]) / ldx - 0.5), 0ll, static_cast<long long>(owned.plan.ny - 1u));
            const long long iz_phys = std::clamp<long long>(
                std::llround((z_rel - owned.plan.z_begin_agl_si) / ldx - 0.5),
                0ll, static_cast<long long>(owned.plan.physical_nz - 1u));
            const uint iz = owned.plan.physical_first_z() + static_cast<uint>(iz_phys);
            p.coords.push_back({
                deck.origin[0] + (static_cast<double>(ix) + 0.5) * ldx,
                deck.origin[1] + (static_cast<double>(iy) + 0.5) * ldx,
                ground_top_z + owned.plan.z_begin_agl_si + (static_cast<double>(iz_phys) + 0.5) * ldx});
            p.nested_bindings.push_back({owner, owned.solver->grid().index(static_cast<uint>(ix), static_cast<uint>(iy), iz)});
        }
        probes.push_back(std::move(p));
    }

    summary.preprocess_seconds = preprocess_before_solver + prep_clock.stop();

    Clock solve_clock;
    coollbm::app::begin_nested_progress(
        scheduler.get(), scheduler->levels(), scheduler->coarse_step_count(), deck.resolved_steps);
    const double u_si_factor = 1.0 / deck.resolved_u_scale;
    const double rho_si_factor = deck.density;
    std::uint64_t avg_count = 0u;

    for (std::uint64_t step = 0u; step < deck.resolved_steps; ++step) {
        const std::uint64_t next_step = step + 1u;
        const bool need_stats = nested_stats_active && next_step >= avg_start &&
            next_step < avg_start + avg_window && ((next_step - avg_start) % deck.statistics_stride) == 0u;
        bool need_probe = false;
        for (const auto& p : probes) {
            if (next_step % p.interval == 0u) { need_probe = true; break; }
        }
        for (auto& owned : nested.levels) {
            const bool need_macros = (particles != nullptr) || owned.solver->has_immersed_forcing() ||
                need_stats || need_probe || next_step == deck.resolved_steps;
            owned.solver->set_step_writes_macros(need_macros);
        }
        scheduler->advance_one_coarse_step();
        if (particles) {
            particles->advance_after_coarse_step(step);
            particles->write_snapshot_if_due(next_step, false);
        }
        if (need_stats) {
            ++avg_count;
            for (auto& owned : nested.levels) owned.solver->sample_statistics(static_cast<ulong>(avg_count));
        }
        if (need_probe) {
            for (auto& owned : nested.levels) owned.solver->velocity().download();
            const double t_now = static_cast<double>(next_step) * deck.resolved_dt;
            for (auto& p : probes) {
                if (next_step % p.interval != 0u) continue;
                p.times.push_back(t_now);
                for (const auto& binding : p.nested_bindings) {
                    const auto& vel = nested.levels[binding.first].solver->velocity();
                    p.velocities.push_back(static_cast<float>(vel.x[binding.second] * u_si_factor));
                    p.velocities.push_back(static_cast<float>(vel.y[binding.second] * u_si_factor));
                    p.velocities.push_back(static_cast<float>(vel.z[binding.second] * u_si_factor));
                }
            }
        }
        coollbm::app::run_progress().advance(next_step);
    }

    coollbm::app::run_progress().end(scheduler.get());
    summary.solve_seconds = solve_clock.stop();
    summary.steps_completed = deck.resolved_steps;
    summary.avg_samples = avg_count;

    if (particles) {
        particles->write_snapshot_if_due(deck.resolved_steps, true);
        summary.particles_migrated = particles->migrated_particles();
        summary.particles_cross_level = particles->level_migrated_particles();
        log_info("Nested particle migrations: " + std::to_string(summary.particles_migrated) +
                 " (" + std::to_string(summary.particles_cross_level) + " cross-level)");
    }

    // Stitch physical fields across nested levels and write requested outputs
    coollbm::NestedStitchedFields stitched;
    std::string stitch_err;
    if (!coollbm::stitch_nested_physical_fields(nested, stitched, stitch_err)) {
        summary.error = "nested field stitching failed: " + stitch_err;
        return false;
    }

    coollbm::PhysicalGridView view;
    view.nx = stitched.nx;
    view.ny = stitched.ny;
    view.nz = stitched.nz;
    view.origin_x = deck.origin[0] + 0.5 * static_cast<double>(stitched.dx_si);
    view.origin_y = deck.origin[1] + 0.5 * static_cast<double>(stitched.dx_si);
    view.origin_z = ground_top_z + 0.5 * static_cast<double>(stitched.dx_si);
    view.spacing_x = static_cast<double>(stitched.dx_si);
    view.spacing_y = static_cast<double>(stitched.dx_si);
    view.spacing_z = static_cast<double>(stitched.dx_si);
    view.velocity_xyz = stitched.u.data();
    view.density = stitched.rho.data();
    view.flags = stitched.flags.data();
    view.velocity_scale = u_si_factor;
    view.density_scale = rho_si_factor;
    if (deck.thermal_enabled && !stitched.temperature.empty()) {
        view.temperature = stitched.temperature.data();
        view.temperature_scale = (deck.unit_mode == UnitMode::SI) ? deck.temperature_scale : 1.0;
        view.temperature_offset = (deck.unit_mode == UnitMode::SI)
            ? (deck.reference_temperature - deck.temperature_scale) : 0.0;
    }
    write_physical_field_products(deck, view, output_dir, deck.resolved_steps);

    // Stitched mean-field VTK if statistics were enabled
    if (avg_count > 0u && nested_stats_active && coollbm::mpi_is_root()) {
        const ulong cells = stitched.cell_count();
        std::vector<float> avg_u(static_cast<std::size_t>(3ull * cells), 0.0f);
        std::vector<float> avg_rho(static_cast<std::size_t>(cells), 1.0f);
        std::vector<float> avg_T;
        if (deck.thermal_enabled) avg_T.assign(static_cast<std::size_t>(cells), 1.0f);
        std::vector<float> m2u(static_cast<std::size_t>(cells), 0.0f);
        std::vector<float> m2v(static_cast<std::size_t>(cells), 0.0f);
        std::vector<float> m2w(static_cast<std::size_t>(cells), 0.0f);

        const std::uint32_t finest_ratio = nested.geometry.common_finest_ratio;
        std::vector<float> lu, lrho, lt, lm2u, lm2v, lm2w;
        for (auto& owned : nested.levels) {
            const auto& lp = owned.plan;
            const std::uint32_t q = finest_ratio / lp.ratio_to_coarse;
            const std::uint64_t begin_fine = static_cast<std::uint64_t>(std::llround(lp.z_begin_agl_si / static_cast<double>(stitched.dx_si)));
            owned.solver->read_statistics(lu, lrho, lt, lm2u, lm2v, lm2w);
            owned.solver->disable_statistics();
            const std::uint32_t snx = owned.solver->grid().size(0u);
            const std::uint32_t sny = owned.solver->grid().size(1u);
            const bool has_t = !avg_T.empty() && !lt.empty();
            for (std::uint32_t z = 0u; z < lp.physical_nz; ++z) {
                const std::uint64_t oz0 = begin_fine + static_cast<std::uint64_t>(z) * q;
                const std::uint32_t sz = lp.physical_first_z() + z;
                for (std::uint32_t y = 0u; y < lp.ny; ++y) {
                    for (std::uint32_t x = 0u; x < lp.nx; ++x) {
                        const std::uint64_t src = x + (y + static_cast<std::uint64_t>(sz) * sny) * snx;
                        for (std::uint32_t qz = 0u; qz < q && oz0 + qz < stitched.nz; ++qz) {
                            for (std::uint32_t qy = 0u; qy < q; ++qy) {
                                for (std::uint32_t qx = 0u; qx < q; ++qx) {
                                    const std::uint64_t dst = (x * q + qx) + ((y * q + qy) + (oz0 + qz) * stitched.ny) * stitched.nx;
                                    avg_u[3ull * dst] = lu[3ull * src];
                                    avg_u[3ull * dst + 1ull] = lu[3ull * src + 1ull];
                                    avg_u[3ull * dst + 2ull] = lu[3ull * src + 2ull];
                                    avg_rho[dst] = lrho[src];
                                    m2u[dst] = lm2u[src];
                                    m2v[dst] = lm2v[src];
                                    m2w[dst] = lm2w[src];
                                    if (has_t) avg_T[dst] = lt[src];
                                }
                            }
                        }
                    }
                }
            }
        }
        const std::filesystem::path vtk_dir = output_dir / "vtk";
        std::filesystem::create_directories(vtk_dir);
        const std::string avg_path =
            (vtk_dir / (deck.output_prefix + "_avg_" + format_step_suffix(deck.resolved_steps) + ".vtk")).string();
        const float3 origin_f(
            static_cast<float>(view.origin_x),
            static_cast<float>(view.origin_y),
            static_cast<float>(view.origin_z));
        coollbm::run::write_avg_vtk(
            avg_path, stitched.nx, stitched.ny, stitched.nz,
            avg_u.data(), avg_rho.data(), avg_T.empty() ? nullptr : avg_T.data(), stitched.flags.data(),
            m2u.data(), m2v.data(), m2w.data(), static_cast<ulong>(avg_count),
            deck.unit_mode == UnitMode::SI, deck.statistics_turbulence, true, 0u,
            stitched.dx_si, &origin_f);
    }

    write_probe_csvs(output_dir, deck.output_prefix, probes);
    scheduler->finish();
    summary.succeeded = true;
    return true;
}

} // namespace

bool run_coollbm_case(const CoolLBMDeck& deck, RunSummary& summary) {
    summary = RunSummary();
    Clock total_clock;
    try {
        reset_runtime_field_controls();
        apply_global_solver_features(deck);

        BoundarySetupSummary bsummary;
        std::string err;
        if (!configure_damping_and_coriolis(deck, bsummary, err)) {
            summary.error = err;
            return false;
        }

        BuiltGeometrySet geometries;
        if (!build_geometries(deck, geometries, err)) {
            summary.error = err;
            return false;
        }

        const std::filesystem::path output_dir = resolve_output_dir(deck);
        if (coollbm::mpi_is_root()) {
            std::filesystem::create_directories(output_dir);
        }

        const double prep_early = total_clock.stop();
        const bool ok = deck.nesting_enabled
            ? run_nested_case(deck, geometries, bsummary, output_dir, prep_early, summary)
            : run_uniform_case(deck, geometries, bsummary, output_dir, prep_early, summary);
        summary.total_seconds = total_clock.stop();
        return ok;
    } catch (const std::exception& ex) {
        summary.error = ex.what();
        summary.total_seconds = total_clock.stop();
        return false;
    }
}

} // namespace coollbm::generic
