// GPU regression test for NestedParticleAdvection across Rohde 2006
// volumetric 2:1 nested hierarchies (2-level 1x/2x and 3-level 1x/2x/4x):
//   1. Upward & downward cross-interface advection accuracy (RK4 / RK6) with
//      CELL_GAS ghost-row velocity synchronization.
//   2. 3-level (1x/2x/4x) multi-interface traversal, Automatic regular
//      seeding, and finite lifetime expiration.
//   3. Partial-solid 2:1 interface (3 open / 1 solid fine child) destination
//      solid classification + compact ground z=0 solid termination.
//   4. Dual-GPU (Dx=2) simultaneous horizontal subdomain + vertical level
//      migration parity against single-GPU (Dx=1).

#include "nested_solver.hpp"
#include "particle_advection.hpp"
#include "solver/solver.hpp"
#include "surface_ibm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>


namespace {

struct CsvParticleRow {
    std::uint64_t id = 0u;
    double x_m = 0.0;
    double y_m = 0.0;
    double z_m = 0.0;
    double release_time_s = 0.0;
    double age_s = 0.0;
    std::string status;
    bool has_termination = false;
    double termination_time_s = 0.0;
};

std::vector<CsvParticleRow> read_particle_csv(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open particle CSV: " + path.string());
    }
    std::string line;
    if (!std::getline(in, line)) {
        throw std::runtime_error("empty particle CSV: " + path.string());
    }
    std::vector<CsvParticleRow> rows;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string token;
        std::vector<std::string> cols;
        while (std::getline(ss, token, ',')) cols.push_back(token);
        if (line.back() == ',') cols.push_back("");
        if (cols.size() != 8u) {
            throw std::runtime_error("unexpected CSV column count in " + path.string() + ": " + line);
        }
        CsvParticleRow row;
        row.id = std::stoull(cols[0]);
        row.x_m = std::stod(cols[1]);
        row.y_m = std::stod(cols[2]);
        row.z_m = std::stod(cols[3]);
        row.release_time_s = std::stod(cols[4]);
        row.age_s = std::stod(cols[5]);
        row.status = cols[6];
        if (!cols[7].empty()) {
            row.has_termination = true;
            row.termination_time_s = std::stod(cols[7]);
        }
        rows.push_back(row);
    }
    return rows;
}

void configure_plain() {
    set_thermal_lattice_enabled(false);
    set_momentum_lattice(Momentum_Lattice::Q19);
    set_ddf_storage(DDF_Storage::FP32);
    Subgrid_Configuration sub;
    sub.enabled = false;
    set_subgrid_configuration(sub);
    coollbm::surface_ibm::Config ibm;
    ibm.enabled = false;
    coollbm::surface_ibm::set_config(ibm);
    Wall_Model_Configuration wm;
    wm.enabled = false;
    set_wall_model_configuration(wm);
}

std::vector<coollbm::NestedParticleAdvectionLevel> build_particle_levels(
    const coollbm::NestedVerticalLbm& hierarchy) {
    std::vector<coollbm::NestedParticleAdvectionLevel> levels;
    levels.reserve(hierarchy.levels.size());
    for (const auto& owned : hierarchy.levels) {
        coollbm::NestedParticleAdvectionLevel lvl;
        lvl.solver = owned.solver.get();
        lvl.ratio_to_coarse = owned.plan.ratio_to_coarse;
        lvl.physical_first_z = owned.plan.physical_first_z();
        lvl.physical_end_z = owned.plan.physical_end_z();
        lvl.lower_ghost_z = owned.plan.lower_ghost_z();
        lvl.upper_ghost_z = owned.plan.upper_ghost_z();
        lvl.spacing_m = owned.plan.dx_si;
        lvl.z_begin_agl_m = owned.plan.z_begin_agl_si;
        lvl.z_end_agl_m = owned.plan.z_end_agl_si;
        lvl.lattice_origin_m = {
            0.5 * owned.plan.dx_si,
            0.5 * owned.plan.dx_si,
            owned.plan.z_begin_agl_si +
                (0.5 - (double)owned.plan.physical_first_z()) * owned.plan.dx_si
        };
        lvl.label = owned.plan.label;
        levels.push_back(std::move(lvl));
    }
    return levels;
}

void build_uniform_flow_hierarchy(const std::vector<double>& interfaces_m,
                                  const double coarse_dx_m,
                                  const double domain_height_m,
                                  const uint coarse_nx,
                                  const uint coarse_ny,
                                  const uint dx_domains,
                                  const std::array<float, 3u>& u_lu,
                                  const bool solid_ground,
                                  coollbm::NestedVerticalLbm& hierarchy) {
    configure_plain();
    auto plan = coollbm::make_vertical_nesting_plan(
        interfaces_m, coarse_dx_m, domain_height_m,
        coarse_nx, coarse_ny, dx_domains, 1u, 1u);
    if (!plan.valid) {
        throw std::runtime_error("invalid test nesting plan: " + plan.error);
    }
    hierarchy = coollbm::NestedVerticalLbm{};
    hierarchy.plan = plan;
    hierarchy.coarse_dt_si = 0.1; // 1 coarse step = 0.1 s (velocity_scale = coarse_dx_m / 0.1)

    for (auto it = plan.levels.rbegin(); it != plan.levels.rend(); ++it) {
        coollbm::NestedOwnedLbmLevel lvl;
        lvl.plan = *it;
        coollbm::solver::CaseCoefficients coeff;
        coeff.nu = 0.05f * static_cast<float>(it->ratio_to_coarse);
        lvl.solver = std::make_unique<coollbm::solver::Solver>(
            it->nx, it->ny, it->allocated_nz, dx_domains, 1u, 1u, coeff);
        const bool is_bottom_level = (it->z_begin_agl_si <= 1.0e-9);
        const bool is_top_level = (it->z_end_agl_si >= domain_height_m - 1.0e-6);
        for (uint k = 0u; k < it->allocated_nz; ++k) {
            const bool is_ground_row = (k == 0u && is_bottom_level);
            const bool is_sky_row = (k == it->physical_end_z() && is_top_level);
            uchar flag = 0u;
            if (is_ground_row) flag = solid_ground ? CELL_SOLID : CELL_EQUILIBRIUM;
            else if (is_sky_row) flag = CELL_EQUILIBRIUM;
            const bool zero_u = (flag == CELL_SOLID);
            for (uint j = 0u; j < it->ny; ++j) {
                for (uint i = 0u; i < it->nx; ++i) {
                    const ulong n = lvl.solver->grid().index(i, j, k);
                    lvl.solver->flags()[n] = flag;
                    lvl.solver->density()[n] = 1.0f;
                    lvl.solver->velocity().x[n] = zero_u ? 0.0f : u_lu[0];
                    lvl.solver->velocity().y[n] = zero_u ? 0.0f : u_lu[1];
                    lvl.solver->velocity().z[n] = zero_u ? 0.0f : u_lu[2];
                }
            }
        }
        hierarchy.levels.push_back(std::move(lvl));
    }
}

void attach_volumetric_bridge(coollbm::NestedLbmScheduler& scheduler) {
    scheduler.set_interface_hook(
        [](coollbm::NestedLbmLevel& u, coollbm::NestedLbmLevel& l, coollbm::NestedExchangePhase ph) {
            if (!coollbm::NestedVolumetricBridge::supported(u, l)) {
                throw std::runtime_error("NestedVolumetricBridge unexpectedly unsupported");
            }
            coollbm::NestedVolumetricBridge::exchange(u, l, ph);
        });
}

void test_two_level_upward_and_downward(const std::filesystem::path& workdir) {
    constexpr double coarse_dx = 2.0; // fine dx = 1.0, interface at 10.0 m, top at 20.0 m
    constexpr uint nx = 12u, ny = 8u;
    constexpr std::uint64_t coarse_steps = 40u;

    auto run_direction = [&](const bool upward,
                             const coollbm::particle_advection::Integrator integrator,
                             const std::string& tag) {
        const std::array<float, 3u> u_lu = { 0.04f, -0.02f, upward ? 0.06f : -0.06f };
        coollbm::NestedVerticalLbm hierarchy;
        build_uniform_flow_hierarchy({ 10.0 }, coarse_dx, 20.0, nx, ny, 1u, u_lu, false, hierarchy);

        coollbm::NestedLbmScheduler scheduler(hierarchy.make_scheduler_levels());
        attach_volumetric_bridge(scheduler);
        scheduler.initialize();

        const std::filesystem::path seed_file = workdir / ("seed_" + tag + ".txt");
        {
            std::ofstream out(seed_file);
            out << "x y z t\n";
            if (upward) {
                out << "4.0 8.0 7.5 0.0\n";
                out << "5.0 9.0 9.25 0.0\n";
            } else {
                out << "4.0 8.0 12.5 0.0\n";
                out << "5.0 9.0 10.75 0.0\n";
            }
        }

        coollbm::particle_advection::Config cfg;
        cfg.enabled = true;
        cfg.mode = coollbm::particle_advection::Mode::Prescribed;
        cfg.integrator = integrator;
        cfg.particle_file = seed_file;
        cfg.max_particles = 64u;

        coollbm::NestedParticleAdvection adv(
            build_particle_levels(hierarchy), cfg, hierarchy.coarse_dt_si,
            coarse_steps, workdir, workdir, tag);
        adv.initialize();
        adv.write_snapshot_if_due(0u, true);

        for (std::uint64_t step = 0u; step < coarse_steps; ++step) {
            scheduler.advance_one_coarse_step();
            adv.advance_after_coarse_step(step);
            adv.write_snapshot_if_due(step + 1u);
        }
        adv.write_snapshot_if_due(coarse_steps, true);
        scheduler.finish();

        if (adv.level_migrated_particles() < 2u) {
            throw std::runtime_error(tag + ": expected both particles to cross the 2:1 interface");
        }
        const auto rows = read_particle_csv(workdir / (tag + "_particles_" + std::to_string(coarse_steps) + ".csv"));
        if (rows.size() != 2u) {
            throw std::runtime_error(tag + ": unexpected row count");
        }
        const double dx_exact = (double)u_lu[0] * (double)coarse_steps * coarse_dx;
        const double dy_exact = (double)u_lu[1] * (double)coarse_steps * coarse_dx;
        const double dz_exact = (double)u_lu[2] * (double)coarse_steps * coarse_dx;
        const std::array<std::array<double, 3u>, 2u> p0 = upward
            ? std::array<std::array<double, 3u>, 2u>{{ {4.0, 8.0, 7.5}, {5.0, 9.0, 9.25} }}
            : std::array<std::array<double, 3u>, 2u>{{ {4.0, 8.0, 12.5}, {5.0, 9.0, 10.75} }};
        for (std::size_t i = 0u; i < 2u; ++i) {
            if (rows[i].status != "active") {
                throw std::runtime_error(tag + ": particle " + std::to_string(i) + " status=" + rows[i].status);
            }
            const double ex = std::fabs(rows[i].x_m - (p0[i][0] + dx_exact));
            const double ey = std::fabs(rows[i].y_m - (p0[i][1] + dy_exact));
            const double ez = std::fabs(rows[i].z_m - (p0[i][2] + dz_exact));
            if (ex > 2.0e-3 || ey > 2.0e-3 || ez > 2.0e-3) {
                throw std::runtime_error(
                    tag + ": displacement mismatch err=(" + std::to_string(ex) + "," +
                    std::to_string(ey) + "," + std::to_string(ez) + ")");
            }
        }
        std::cout << "PASS " << tag << " level_migrations=" << adv.level_migrated_particles() << "\n";
    };

    run_direction(true, coollbm::particle_advection::Integrator::Rk4, "2lvl_up_rk4");
    run_direction(false, coollbm::particle_advection::Integrator::Rk6, "2lvl_down_rk6");
}

void test_three_level_automatic_and_expiry(const std::filesystem::path& workdir) {
    constexpr double coarse_dx = 2.0; // fine=0.5 (0-4m), mid=1.0 (4-8m), coarse=2.0 (8-16m)
    constexpr uint nx = 8u, ny = 8u;
    constexpr std::uint64_t coarse_steps = 50u;
    const std::array<float, 3u> u_lu = { 0.01f, 0.0f, 0.06f };

    coollbm::NestedVerticalLbm hierarchy;
    build_uniform_flow_hierarchy({ 4.0, 8.0 }, coarse_dx, 16.0, nx, ny, 1u, u_lu, false, hierarchy);

    coollbm::NestedLbmScheduler scheduler(hierarchy.make_scheduler_levels());
    attach_volumetric_bridge(scheduler);
    scheduler.initialize();

    coollbm::particle_advection::Config cfg;
    cfg.enabled = true;
    cfg.mode = coollbm::particle_advection::Mode::Automatic;
    cfg.integrator = coollbm::particle_advection::Integrator::Rk4;
    cfg.release_time_s = 0.0;
    cfg.release_interval_s = 2.0; // t=0s and t=2s and t=4s (coarse_steps * 0.1 = 5.0s)
    cfg.lifetime_s = 3.5;         // batch 0 expires at 3.5s, batch 1 & 2 remain active at 5.0s
    cfg.automatic_min_m = std::array<double, 3u>{ 4.0, 4.0, 2.0 };
    cfg.automatic_max_m = std::array<double, 3u>{ 6.0, 6.0, 8.0 }; // spans fine, mid, AND exact interface z=8.0
    cfg.automatic_spacing_m = std::array<double, 3u>{ 2.0, 2.0, 3.0 }; // 2x2x3 = 12 pts/batch * 3 batches = 36
    cfg.max_particles = 256u;

    coollbm::NestedParticleAdvection adv(
        build_particle_levels(hierarchy), cfg, hierarchy.coarse_dt_si,
        coarse_steps, workdir, workdir, "3lvl_auto");
    adv.initialize();
    if (adv.substeps_per_coarse_step() != 4u) {
        throw std::runtime_error("3-level hierarchy must use 4 substeps per coarse step");
    }
    if (adv.particle_count() != 36u) {
        throw std::runtime_error("unexpected automatic particle count: " + std::to_string(adv.particle_count()));
    }
    adv.write_snapshot_if_due(0u, true);

    for (std::uint64_t step = 0u; step < coarse_steps; ++step) {
        scheduler.advance_one_coarse_step();
        adv.advance_after_coarse_step(step);
    }
    adv.write_snapshot_if_due(coarse_steps, true);
    scheduler.finish();

    const auto rows = read_particle_csv(workdir / "3lvl_auto_particles_50.csv");
    if (rows.size() != 36u) {
        throw std::runtime_error("3lvl_auto row count mismatch");
    }
    std::uint64_t expired_count = 0u;
    std::uint64_t active_count = 0u;
    for (const auto& r : rows) {
        if (r.status == "expired") {
            ++expired_count;
            if (!r.has_termination || std::fabs(r.termination_time_s - 3.5) > 1.0e-3) {
                throw std::runtime_error("unexpected expiration time: " + std::to_string(r.termination_time_s));
            }
        } else if (r.status == "active") {
            ++active_count;
        } else {
            throw std::runtime_error("unexpected status in 3lvl_auto: " + r.status);
        }
    }
    // Batch 0 particles start at z=2.0 and travel dz = 0.06 * 35 * 2.0 = 4.2 m -> z=6.2 (fine->mid)
    // Batch 0 particles start at z=5.0 -> z=9.2 (mid->coarse)
    // Batch 1 particles start at z=2.0 (t=2s..5s, 30 coarse steps) -> dz=3.6m -> z=5.6 (fine->mid)
    if (expired_count != 12u || active_count != 24u) {
        throw std::runtime_error("expected 12 expired and 24 active particles");
    }
    if (adv.level_migrated_particles() < 12u) {
        throw std::runtime_error("expected >= 12 cross-level migrations across 3 levels");
    }
    std::cout << "PASS 3lvl_auto level_migrations=" << adv.level_migrated_particles()
              << " expired=" << expired_count << " active=" << active_count << "\n";
}

void test_partial_solid_interface_and_ground(const std::filesystem::path& workdir) {
    constexpr double coarse_dx = 2.0; // fine dx = 1.0, interface at 6.0 m (6 fine rows: k=1..6), coarse 6-14m
    constexpr uint nx = 10u, ny = 10u;
    constexpr std::uint64_t coarse_steps = 15u;
    const std::array<float, 3u> u_lu = { 0.0f, 0.0f, -0.05f };

    coollbm::NestedVerticalLbm hierarchy;
    build_uniform_flow_hierarchy({ 6.0 }, coarse_dx, 14.0, nx, ny, 1u, u_lu, true, hierarchy);

    // Block 1 of the 4 fine children under coarse cell (4,4) at the top fine physical row:
    // Fine children of coarse (4,4) are (8,8), (9,8), (8,9), (9,9).
    // Mark fine column (8,8, k=5..6) as solid so 3 children are open -> coarse ghost (4,4) stays open (CELL_GAS)!
    auto& fine_lvl = hierarchy.levels.back();
    const uint k_top = fine_lvl.plan.physical_end_z() - 1u;
    for (uint k = k_top - 1u; k <= k_top; ++k) {
        const ulong idx = fine_lvl.solver->grid().index(8u, 8u, k);
        fine_lvl.solver->flags()[idx] = CELL_SOLID;
        fine_lvl.solver->velocity().x[idx] = 0.0f;
        fine_lvl.solver->velocity().y[idx] = 0.0f;
        fine_lvl.solver->velocity().z[idx] = 0.0f;
    }

    coollbm::NestedLbmScheduler scheduler(hierarchy.make_scheduler_levels());
    attach_volumetric_bridge(scheduler);
    scheduler.initialize();

    // Verify coarse lower ghost (4,4) stayed open (not CELL_SOLID) under partial aperture.
    auto& coarse_lvl = hierarchy.levels.front();
    coarse_lvl.solver->flags().download();
    const uchar cg_flag = coarse_lvl.solver->flags()[coarse_lvl.solver->grid().index(4u, 4u, coarse_lvl.plan.lower_ghost_z())];
    if ((cg_flag & CELL_SOLID) != 0u) {
        throw std::runtime_error("expected coarse ghost cell above 3-open/1-solid fine children to stay open");
    }

    // Fine cell (8,8) center is at x=8.5, y=8.5. Fine cell (9,9) center is at x=9.5, y=9.5.
    // Both sit under coarse cell (4,4) which covers x in [8,10), y in [8,10).
    // Particle 0: above solid fine child (8.5, 8.5, 6.2) -> crosses downward into solid fine child -> SOLID.
    // Particle 1: above open fine child (9.5, 9.5, 6.2) -> crosses downward into open fine child -> ACTIVE.
    // Particle 2: inside compact ground row (3.5, 3.5, -0.25) -> immediately classified SOLID at activation.
    // Particle 3: right above compact ground face (3.5, 3.5, 0.02) -> downward flow carries across z=0 -> SOLID.
    const std::filesystem::path seed_file = workdir / "seed_solid_iface.txt";
    {
        std::ofstream out(seed_file);
        out << "x y z t\n";
        out << "8.5 8.5 6.2 0.0\n";
        out << "9.5 9.5 6.2 0.0\n";
        out << "3.5 3.5 -0.25 0.0\n";
        out << "3.5 3.5 0.02 0.0\n";
    }

    coollbm::particle_advection::Config cfg;
    cfg.enabled = true;
    cfg.mode = coollbm::particle_advection::Mode::Prescribed;
    cfg.integrator = coollbm::particle_advection::Integrator::Rk4;
    cfg.particle_file = seed_file;
    cfg.max_particles = 64u;

    coollbm::NestedParticleAdvection adv(
        build_particle_levels(hierarchy), cfg, hierarchy.coarse_dt_si,
        coarse_steps, workdir, workdir, "solid_iface");
    adv.initialize();

    for (std::uint64_t step = 0u; step < coarse_steps; ++step) {
        scheduler.advance_one_coarse_step();
        adv.advance_after_coarse_step(step);
    }
    adv.write_snapshot_if_due(coarse_steps, true);
    scheduler.finish();

    const auto rows = read_particle_csv(workdir / "solid_iface_particles_15.csv");
    if (rows.size() != 4u) {
        throw std::runtime_error("solid_iface unexpected row count");
    }
    if (rows[0].status != "solid" || !rows[0].has_termination) {
        throw std::runtime_error("particle over solid fine child expected status=solid, got " + rows[0].status);
    }
    if (rows[1].status != "active") {
        throw std::runtime_error("particle over open fine child expected status=active, got " + rows[1].status);
    }
    if (rows[2].status != "solid" || !rows[2].has_termination || rows[2].termination_time_s != 0.0) {
        throw std::runtime_error("particle inside compact ground expected status=solid at t=0, got " + rows[2].status);
    }
    if (rows[3].status != "solid" || !rows[3].has_termination) {
        throw std::runtime_error("particle entering compact ground expected status=solid, got " + rows[3].status);
    }
    std::cout << "PASS solid_iface level_migrations=" << adv.level_migrated_particles() << "\n";
}

void test_dual_gpu_cross_seam_and_level(const std::filesystem::path& workdir) {
    constexpr double coarse_dx = 2.0; // X extent = 16*2 = 32 m, Dx=2 seam at x = 16.0 m; Z interface at 10.0 m
    constexpr uint nx = 16u, ny = 8u;
    constexpr std::uint64_t coarse_steps = 30u;
    const std::array<float, 3u> u_lu = { 0.06f, 0.01f, 0.06f };

    auto run_with_domains = [&](const uint dx_domains, const std::string& tag,
                                std::uint64_t& total_mig, std::uint64_t& level_mig) {
        coollbm::NestedVerticalLbm hierarchy;
        build_uniform_flow_hierarchy({ 10.0 }, coarse_dx, 20.0, nx, ny, dx_domains, u_lu, false, hierarchy);
        coollbm::NestedLbmScheduler scheduler(hierarchy.make_scheduler_levels());
        attach_volumetric_bridge(scheduler);
        scheduler.initialize();

        const std::filesystem::path seed_file = workdir / ("seed_" + tag + ".txt");
        {
            std::ofstream out(seed_file);
            out << "x y z t\n";
            // Crosses X=16m seam AND Z=10m interface!
            out << "14.5 6.0 8.5 0.0\n";
            // Starts right near BOTH seams simultaneously!
            out << "15.8 7.0 9.8 0.0\n";
            // Stays in fine slab while crossing X=16m seam
            out << "14.0 8.0 3.0 0.0\n";
        }

        coollbm::particle_advection::Config cfg;
        cfg.enabled = true;
        cfg.mode = coollbm::particle_advection::Mode::Prescribed;
        cfg.integrator = coollbm::particle_advection::Integrator::Rk4;
        cfg.particle_file = seed_file;
        cfg.max_particles = 64u;

        coollbm::NestedParticleAdvection adv(
            build_particle_levels(hierarchy), cfg, hierarchy.coarse_dt_si,
            coarse_steps, workdir, workdir, tag);
        adv.initialize();
        for (std::uint64_t step = 0u; step < coarse_steps; ++step) {
            scheduler.advance_one_coarse_step();
            adv.advance_after_coarse_step(step);
        }
        adv.write_snapshot_if_due(coarse_steps, true);
        scheduler.finish();
        total_mig = adv.migrated_particles();
        level_mig = adv.level_migrated_particles();
        return read_particle_csv(workdir / (tag + "_particles_" + std::to_string(coarse_steps) + ".csv"));
    };

    std::uint64_t mig1 = 0u, lmig1 = 0u, mig2 = 0u, lmig2 = 0u;
    const auto r1 = run_with_domains(1u, "dual_ref1", mig1, lmig1);
    const auto r2 = run_with_domains(2u, "dual_gpu2", mig2, lmig2);
    if (r1.size() != r2.size() || r1.size() != 3u) {
        throw std::runtime_error("dual-GPU particle count mismatch");
    }
    if (lmig2 < 2u || mig2 <= lmig2) {
        throw std::runtime_error(
            "expected both cross-level and cross-GPU migrations on Dx=2 (total=" +
            std::to_string(mig2) + ", level=" + std::to_string(lmig2) + ")");
    }
    for (std::size_t i = 0u; i < r1.size(); ++i) {
        if (r1[i].status != "active" || r2[i].status != "active") {
            throw std::runtime_error("dual-GPU particle status mismatch");
        }
        const double diff = std::max({
            std::fabs(r1[i].x_m - r2[i].x_m),
            std::fabs(r1[i].y_m - r2[i].y_m),
            std::fabs(r1[i].z_m - r2[i].z_m)
        });
        if (diff > 5.0e-4) {
            throw std::runtime_error("Dx=1 vs Dx=2 position parity exceeded tolerance: " + std::to_string(diff));
        }
    }
    std::cout << "PASS dual_gpu_parity total_migrations=" << mig2 << " level_migrations=" << lmig2 << "\n";
}

} // namespace

int main() {
    try {
        if (cuInit(0u) != CUDA_SUCCESS) {
            std::cout << "SKIP: CUDA driver unavailable.\n";
            return 77;
        }
        int gpu_count = 0;
        if (cuDeviceGetCount(&gpu_count) != CUDA_SUCCESS || gpu_count <= 0) {
            std::cout << "SKIP: no CUDA device available.\n";
            return 77;
        }

        const std::filesystem::path workdir =
            std::filesystem::temp_directory_path() / "coollbm_nested_particle_advection_test";
        std::filesystem::remove_all(workdir);
        std::filesystem::create_directories(workdir);

        test_two_level_upward_and_downward(workdir);
        test_three_level_automatic_and_expiry(workdir);
        test_partial_solid_interface_and_ground(workdir);
        if (gpu_count >= 2) {
            test_dual_gpu_cross_seam_and_level(workdir);
        } else {
            std::cout << "Single GPU host: skipping Dx=2 dual-GPU nested particle migration check.\n";
        }

        std::filesystem::remove_all(workdir);
        std::cout << "NESTED_PARTICLE_ADVECTION_GPU_PASS\n";
        return 0;
    } catch (const std::exception& err) {
        std::cerr << "NESTED_PARTICLE_ADVECTION_GPU_FAIL: " << err.what() << "\n";
        return 1;
    }
}
