#include "boundary_builder.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>

namespace coollbm::generic {

namespace {

struct ProfileRow {
    double z = 0.0;
    double ux = 0.0;
    double uy = 0.0;
    double uz = 0.0;
    bool has_temp = false;
    double temp = 0.0;
};

std::string to_lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

int face_id_from_name(const std::string& name) {
    const std::string s = to_lower_copy(name);
    if (s == "west" || s == "-x" || s == "xmin") return 1;
    if (s == "east" || s == "+x" || s == "x" || s == "xmax") return 2;
    if (s == "south" || s == "-y" || s == "ymin") return 3;
    if (s == "north" || s == "+y" || s == "y" || s == "ymax") return 4;
    return 0;
}

std::string downstream_token_from_face_id(const int id) {
    switch (id) {
    case 1: return "-x";
    case 2: return "+x";
    case 3: return "-y";
    case 4: return "+y";
    default: return "";
    }
}

bool load_profile_table(const std::filesystem::path& file_path,
                        std::vector<ProfileRow>& rows,
                        std::string& error) {
    rows.clear();
    std::ifstream in(file_path);
    if (!in.is_open()) {
        error = "could not open profile file '" + file_path.string() + "'";
        return false;
    }
    std::string line;
    int line_no = 0;
    while (std::getline(in, line)) {
        ++line_no;
        const std::size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        // Replace commas with spaces so both CSV and whitespace tables work
        for (char& ch : line) {
            if (ch == ',') ch = ' ';
        }
        std::istringstream ss(line);
        std::string first;
        if (!(ss >> first)) continue;
        // Skip optional header row if first token is non-numeric
        char* endp = nullptr;
        const double z = std::strtod(first.c_str(), &endp);
        if (endp != first.c_str() + first.size()) {
            if (rows.empty()) continue;
            error = file_path.string() + ":" + std::to_string(line_no) + ": invalid numeric entry";
            return false;
        }
        ProfileRow r;
        r.z = z;
        if (!(ss >> r.ux >> r.uy >> r.uz)) {
            error = file_path.string() + ":" + std::to_string(line_no) +
                    ": expected at least 4 columns (z, ux, uy, uz[, T])";
            return false;
        }
        if (ss >> r.temp) r.has_temp = true;
        rows.push_back(r);
    }
    if (rows.empty()) {
        error = "profile file '" + file_path.string() + "' contains no data rows";
        return false;
    }
    std::sort(rows.begin(), rows.end(), [](const ProfileRow& a, const ProfileRow& b) {
        return a.z < b.z;
    });
    return true;
}

ProfileRow interpolate_profile(const std::vector<ProfileRow>& rows, const double z) {
    if (rows.size() == 1u || z <= rows.front().z) return rows.front();
    if (z >= rows.back().z) return rows.back();
    const auto upper = std::lower_bound(
        rows.begin(), rows.end(), z,
        [](const ProfileRow& r, const double val) { return r.z < val; });
    const ProfileRow& hi = *upper;
    const ProfileRow& lo = *(upper - 1);
    const double span = hi.z - lo.z;
    const double t = span > 1.0e-12 ? (z - lo.z) / span : 0.0;
    ProfileRow out;
    out.z = z;
    out.ux = lo.ux + t * (hi.ux - lo.ux);
    out.uy = lo.uy + t * (hi.uy - lo.uy);
    out.uz = lo.uz + t * (hi.uz - lo.uz);
    out.has_temp = lo.has_temp && hi.has_temp;
    out.temp = out.has_temp ? (lo.temp + t * (hi.temp - lo.temp)) : 0.0;
    return out;
}

float to_lbm_temp(const CoolLBMDeck& deck, const double t_phys) {
    return (deck.unit_mode == UnitMode::SI)
        ? units.T(static_cast<float>(t_phys))
        : static_cast<float>(t_phys);
}

} // namespace

bool configure_damping_and_coriolis(const CoolLBMDeck& deck,
                                    BoundarySetupSummary& summary,
                                    std::string& error) {
    (void)error;
    summary = BoundarySetupSummary();

    // Detect open/pressure outlet face for downstream damping and scalar outlet
    int inferred_downstream = 0;
    for (int f = 0; f < 4; ++f) {
        if (deck.faces[f].type == BoundaryType::Open ||
            deck.faces[f].type == BoundaryType::Pressure) {
            inferred_downstream = f + 1;
            break;
        }
    }

    Damping_Configuration damping;
    if (deck.buffer_nudging.enabled) {
        int df = face_id_from_name(deck.buffer_nudging.downstream_face);
        if (df == 0) df = inferred_downstream;
        damping.buffer_downstream_face_id = df;
        const uint min_dim = std::min({deck.resolved_grid[0], deck.resolved_grid[1], deck.resolved_grid[2]});
        const uint max_nbuf = std::max(1u, min_dim / 4u);
        int nbuf = deck.buffer_nudging.cells > 0
            ? deck.buffer_nudging.cells
            : static_cast<int>(std::lround(deck.buffer_nudging.thickness / deck.resolved_dx));
        nbuf = std::clamp(nbuf, 1, static_cast<int>(max_nbuf));
        damping.buffer_n_cells = nbuf;
        damping.buffer_inv_tau_lbmu = deck.buffer_nudging.tau > 0.0
            ? static_cast<float>(deck.resolved_dt / deck.buffer_nudging.tau)
            : 0.0f;
        damping.buffer_nudge_vertical = deck.buffer_nudging.nudge_vertical ? 1 : 0;
        damping.buffer_nudging_active = damping.buffer_inv_tau_lbmu > 0.0f;
    }

    if (deck.top_sponge.enabled) {
        int ns = deck.top_sponge.cells > 0
            ? deck.top_sponge.cells
            : static_cast<int>(std::lround(deck.top_sponge.thickness / deck.resolved_dx));
        const int max_ns = deck.resolved_grid[2] > 2u ? static_cast<int>(deck.resolved_grid[2] - 2u) : 1;
        ns = std::clamp(ns, 1, max_ns);
        damping.sponge_n_cells = ns;
        damping.sponge_inv_tau_lbmu = deck.top_sponge.tau > 0.0
            ? static_cast<float>(deck.resolved_dt / deck.top_sponge.tau)
            : 0.0f;
        damping.sponge_ref_mode = 0;
        damping.top_sponge_active = damping.sponge_inv_tau_lbmu > 0.0f && deck.resolved_grid[2] > 2u;
    }
    set_damping_configuration(damping);

    Coriolis_Configuration coriolis;
    coriolis.omega_x_lbm = static_cast<float>(deck.rotation[0] * deck.resolved_dt);
    coriolis.omega_y_lbm = static_cast<float>(deck.rotation[1] * deck.resolved_dt);
    coriolis.omega_z_lbm = static_cast<float>(deck.rotation[2] * deck.resolved_dt);
    coriolis.f_lbm = 2.0f * coriolis.omega_z_lbm;
    set_coriolis_configuration(coriolis);

    summary.temperature_outlet_face = inferred_downstream;
    summary.downstream_bc_token = downstream_token_from_face_id(
        damping.buffer_downstream_face_id != 0 ? damping.buffer_downstream_face_id : inferred_downstream);

    summary.free_slip_face_mask = 0u;
    for (int f = 0; f < 6; ++f) {
        if (deck.faces[f].type == BoundaryType::FreeSlip) {
            summary.free_slip_face_mask |= (1u << f);
        }
    }
    return true;
}

bool apply_initial_and_boundaries(coollbm::solver::Solver& solver,
                                  const CoolLBMDeck& deck,
                                  BoundarySetupSummary& summary,
                                  std::string& error) {
    const uint nx = solver.grid().size(0u);
    const uint ny = solver.grid().size(1u);
    const uint nz = solver.grid().size(2u);
    const bool thermal = solver.features().temperature_enabled;

    // 1. Optional 1D initial profile
    std::vector<ProfileRow> init_profile;
    if (!deck.initial_profile_file.empty()) {
        std::filesystem::path p(deck.initial_profile_file);
        if (p.is_relative() && !deck.base_dir.empty()) p = deck.base_dir / p;
        if (!load_profile_table(p, init_profile, error)) return false;
    }

    const float init_rho_lbm = deck.initial_density.has_value()
        ? static_cast<float>(*deck.initial_density / deck.density)
        : 1.0f;
    const float init_ux_lbm = static_cast<float>(deck.initial_velocity[0] * deck.resolved_u_scale);
    const float init_uy_lbm = static_cast<float>(deck.initial_velocity[1] * deck.resolved_u_scale);
    const float init_uz_lbm = static_cast<float>(deck.initial_velocity[2] * deck.resolved_u_scale);
    const float init_T_lbm = deck.initial_temperature.has_value()
        ? to_lbm_temp(deck, *deck.initial_temperature)
        : 1.0f;

    // Initialize fluid cells (preserving already-voxelized interior geometry flags/velocities)
    parallel_for((ulong)nz, [&](const ulong z_idx) {
        const uint z = static_cast<uint>(z_idx);
        const double z_phys = deck.origin[2] + (static_cast<double>(z) + 0.5) * deck.resolved_dx;
        float row_ux = init_ux_lbm;
        float row_uy = init_uy_lbm;
        float row_uz = init_uz_lbm;
        float row_T = init_T_lbm;
        if (!init_profile.empty()) {
            const ProfileRow pr = interpolate_profile(init_profile, z_phys);
            row_ux = static_cast<float>(pr.ux * deck.resolved_u_scale);
            row_uy = static_cast<float>(pr.uy * deck.resolved_u_scale);
            row_uz = static_cast<float>(pr.uz * deck.resolved_u_scale);
            if (pr.has_temp) row_T = to_lbm_temp(deck, pr.temp);
        }
        for (uint y = 0u; y < ny; ++y) {
            for (uint x = 0u; x < nx; ++x) {
                const ulong idx = solver.grid().index(x, y, z);
                const uchar f = solver.flags()[idx];
                solver.density()[idx] = init_rho_lbm;
                if ((f & CELL_BOUNDARY_MASK) == 0u) {
                    solver.velocity().x[idx] = row_ux;
                    solver.velocity().y[idx] = row_uy;
                    solver.velocity().z[idx] = row_uz;
                }
                if (thermal && (f & CELL_THERMAL) == 0u) {
                    solver.temperature()[idx] = row_T;
                }
            }
        }
    });

    // 2. Load any per-face profile tables upfront
    std::array<std::vector<ProfileRow>, 6> face_profiles;
    for (int f = 0; f < 6; ++f) {
        if (deck.faces[f].type == BoundaryType::Velocity &&
            deck.faces[f].profile == VelocityProfileKind::Table) {
            std::filesystem::path p(deck.faces[f].profile_file);
            if (p.is_relative() && !deck.base_dir.empty()) p = deck.base_dir / p;
            if (!load_profile_table(p, face_profiles[f], error)) return false;
        }
    }

    // 3. Apply the six outer faces.
    // Order: Velocity / Pressure / Open first, then FreeSlip, then Wall last
    // so corners adjacent to solid walls stay solid no-slip (standard cavity/duct rule).
    const auto apply_face = [&](const int f) {
        const FaceBoundarySpec& spec = deck.faces[f];
        if (spec.type == BoundaryType::Periodic || spec.type == BoundaryType::Open) {
            return;
        }
        const uint x0 = (f == 1) ? (nx - 1u) : 0u;
        const uint x1 = (f == 0) ? 1u : nx;
        const uint y0 = (f == 3) ? (ny - 1u) : 0u;
        const uint y1 = (f == 2) ? 1u : ny;
        const uint z0 = (f == 5) ? (nz - 1u) : 0u;
        const uint z1 = (f == 4) ? 1u : nz;

        for (uint z = z0; z < z1; ++z) {
            const double z_phys = deck.origin[2] + (static_cast<double>(z) + 0.5) * deck.resolved_dx;
            for (uint y = y0; y < y1; ++y) {
                for (uint x = x0; x < x1; ++x) {
                    const ulong idx = solver.grid().index(x, y, z);
                    uchar flag = solver.flags()[idx];

                    const bool moving_wall =
                        (spec.type == BoundaryType::Wall) &&
                        (spec.velocity[0] != 0.0 || spec.velocity[1] != 0.0 || spec.velocity[2] != 0.0);

                    if (spec.type == BoundaryType::Wall && !moving_wall) {
                        flag = static_cast<uchar>((flag & ~CELL_BOUNDARY_MASK) | CELL_SOLID);
                        solver.velocity().x[idx] = 0.0f;
                        solver.velocity().y[idx] = 0.0f;
                        solver.velocity().z[idx] = 0.0f;
                    } else if (moving_wall) {
                        if ((flag & CELL_SOLID) != 0u) continue;
                        flag = static_cast<uchar>((flag & ~CELL_BOUNDARY_MASK) | CELL_EQUILIBRIUM);
                        solver.velocity().x[idx] = static_cast<float>(spec.velocity[0] * deck.resolved_u_scale);
                        solver.velocity().y[idx] = static_cast<float>(spec.velocity[1] * deck.resolved_u_scale);
                        solver.velocity().z[idx] = static_cast<float>(spec.velocity[2] * deck.resolved_u_scale);
                    } else if (spec.type == BoundaryType::FreeSlip) {
                        if ((flag & CELL_SOLID) != 0u) continue;
                        flag = static_cast<uchar>((flag & ~CELL_BOUNDARY_MASK) | CELL_SOLID);
                        solver.velocity().x[idx] = (f == 0 || f == 1) ? 0.0f : init_ux_lbm;
                        solver.velocity().y[idx] = (f == 2 || f == 3) ? 0.0f : init_uy_lbm;
                        solver.velocity().z[idx] = (f == 4 || f == 5) ? 0.0f : init_uz_lbm;
                    } else if (spec.type == BoundaryType::Velocity) {
                        if ((flag & CELL_SOLID) != 0u) continue;
                        flag = static_cast<uchar>((flag & ~CELL_BOUNDARY_MASK) | CELL_EQUILIBRIUM);
                        double ux = spec.velocity[0];
                        double uy = spec.velocity[1];
                        double uz = spec.velocity[2];
                        if (spec.profile == VelocityProfileKind::Parabolic) {
                            // Parabolic laminar profile across the two transverse directions
                            auto factor1d = [](uint i, uint n) -> double {
                                if (n <= 2u) return 1.0;
                                const double s = (static_cast<double>(i) - 0.5) / static_cast<double>(n - 2u);
                                return std::max(0.0, 4.0 * s * (1.0 - s));
                            };
                            double scale = 1.0;
                            if (f == 0 || f == 1) {
                                if (deck.faces[2].type == BoundaryType::Wall && deck.faces[3].type == BoundaryType::Wall)
                                    scale *= factor1d(y, ny);
                                if (deck.faces[4].type == BoundaryType::Wall && deck.faces[5].type == BoundaryType::Wall)
                                    scale *= factor1d(z, nz);
                            } else if (f == 2 || f == 3) {
                                if (deck.faces[0].type == BoundaryType::Wall && deck.faces[1].type == BoundaryType::Wall)
                                    scale *= factor1d(x, nx);
                                if (deck.faces[4].type == BoundaryType::Wall && deck.faces[5].type == BoundaryType::Wall)
                                    scale *= factor1d(z, nz);
                            } else {
                                if (deck.faces[0].type == BoundaryType::Wall && deck.faces[1].type == BoundaryType::Wall)
                                    scale *= factor1d(x, nx);
                                if (deck.faces[2].type == BoundaryType::Wall && deck.faces[3].type == BoundaryType::Wall)
                                    scale *= factor1d(y, ny);
                            }
                            ux *= scale;
                            uy *= scale;
                            uz *= scale;
                        } else if (spec.profile == VelocityProfileKind::Table) {
                            const ProfileRow pr = interpolate_profile(face_profiles[f], z_phys);
                            ux = pr.ux;
                            uy = pr.uy;
                            uz = pr.uz;
                            if (thermal && pr.has_temp) {
                                flag = static_cast<uchar>(flag | CELL_THERMAL);
                                solver.temperature()[idx] = to_lbm_temp(deck, pr.temp);
                                summary.has_prescribed_temperature_bc = true;
                            }
                        }
                        solver.velocity().x[idx] = static_cast<float>(ux * deck.resolved_u_scale);
                        solver.velocity().y[idx] = static_cast<float>(uy * deck.resolved_u_scale);
                        solver.velocity().z[idx] = static_cast<float>(uz * deck.resolved_u_scale);
                        if (spec.density.has_value()) {
                            solver.density()[idx] = static_cast<float>(*spec.density / deck.density);
                        }
                    } else if (spec.type == BoundaryType::Pressure) {
                        if ((flag & CELL_SOLID) != 0u) continue;
                        flag = static_cast<uchar>((flag & ~CELL_BOUNDARY_MASK) | CELL_EQUILIBRIUM);
                        solver.density()[idx] = spec.density.has_value()
                            ? static_cast<float>(*spec.density / deck.density)
                            : 1.0f;
                    }

                    if (thermal && spec.temperature.has_value()) {
                        flag = static_cast<uchar>(flag | CELL_THERMAL);
                        solver.temperature()[idx] = to_lbm_temp(deck, *spec.temperature);
                        summary.has_prescribed_temperature_bc = true;
                    }
                    solver.flags()[idx] = flag;
                }
            }
        }
    };

    for (int pass = 0; pass < 3; ++pass) {
        for (int f = 0; f < 6; ++f) {
            const FaceBoundarySpec& spec = deck.faces[f];
            const BoundaryType t = spec.type;
            const bool moving_wall = (t == BoundaryType::Wall) &&
                (spec.velocity[0] != 0.0 || spec.velocity[1] != 0.0 || spec.velocity[2] != 0.0);
            if (pass == 0 && (t == BoundaryType::Velocity || t == BoundaryType::Pressure || moving_wall)) apply_face(f);
            else if (pass == 1 && t == BoundaryType::FreeSlip) apply_face(f);
            else if (pass == 2 && t == BoundaryType::Wall && !moving_wall) apply_face(f);
        }
    }

    // Also check if any voxelized interior geometry set CELL_THERMAL
    if (thermal && !summary.has_prescribed_temperature_bc) {
        const ulong total = solver.grid().cells();
        for (ulong i = 0u; i < total; ++i) {
            if ((solver.flags()[i] & CELL_THERMAL) != 0u) {
                summary.has_prescribed_temperature_bc = true;
                break;
            }
        }
    }
    return true;
}

} // namespace coollbm::generic
