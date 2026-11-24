#include "deck.hpp"
#include "toml_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>

namespace coollbm::generic {

CoolLBMDeck::CoolLBMDeck() {
    // Generic solver defaults: plain no-slip/periodic, SGS off unless requested,
    // wall model off unless requested, VK inlet off unless requested.
    sgs.enabled = false;
    sgs.smagorinsky_constant = 0.173265956f;
    sgs.scalar_coupling = true;
    sgs.turbulent_prandtl = 1.0f;

    wall_model.enabled = false;
    wall_model.z0_ground_m = 0.0f;
    wall_model.z0_building_m = 0.0f;
    wall_model.sgs_layers = 3u;
    wall_model.surface_ibm = true;

    vk_inlet.enable = false;
    vk_inlet.inflow_only = true;

    statistics_turbulence.tke = true;
    statistics_turbulence.ti = true;
    statistics_turbulence.tls = true;
}

const char* unit_mode_name(const UnitMode mode) noexcept {
    return mode == UnitMode::SI ? "si" : "lattice";
}

const char* face_name(const FaceId face) noexcept {
    switch (face) {
    case FaceId::West: return "west";
    case FaceId::East: return "east";
    case FaceId::South: return "south";
    case FaceId::North: return "north";
    case FaceId::Bottom: return "bottom";
    case FaceId::Top: return "top";
    }
    return "unknown";
}

const char* boundary_type_name(const BoundaryType type) noexcept {
    switch (type) {
    case BoundaryType::Periodic: return "periodic";
    case BoundaryType::Wall: return "wall";
    case BoundaryType::FreeSlip: return "free_slip";
    case BoundaryType::Velocity: return "velocity";
    case BoundaryType::Pressure: return "pressure";
    case BoundaryType::Open: return "open";
    }
    return "unknown";
}

namespace {

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool read_bool(const TomlValue& tbl, const std::string& key, bool& out, std::string& error) {
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (v->type != TomlValue::Type::Bool) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a boolean";
        return false;
    }
    out = v->bool_val;
    return true;
}

bool read_string(const TomlValue& tbl, const std::string& key, std::string& out, std::string& error) {
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (v->type != TomlValue::Type::String) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a string";
        return false;
    }
    out = v->string_val;
    return true;
}

bool read_double(const TomlValue& tbl, const std::string& key, double& out, bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_number() || !std::isfinite(v->as_number())) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a finite number";
        return false;
    }
    out = v->as_number();
    present = true;
    return true;
}

bool read_double(const TomlValue& tbl, const std::string& key, double& out, std::string& error) {
    bool present = false;
    return read_double(tbl, key, out, present, error);
}

bool read_u64(const TomlValue& tbl, const std::string& key, std::uint64_t& out, bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (v->type != TomlValue::Type::Int || v->int_val < 0) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a non-negative integer";
        return false;
    }
    out = static_cast<std::uint64_t>(v->int_val);
    present = true;
    return true;
}

bool read_u64(const TomlValue& tbl, const std::string& key, std::uint64_t& out, std::string& error) {
    bool present = false;
    return read_u64(tbl, key, out, present, error);
}

bool read_vec3_double(const TomlValue& tbl, const std::string& key, std::array<double, 3>& out,
                      bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_array() || v->array_val.size() != 3u) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a 3-element numeric array";
        return false;
    }
    for (std::size_t i = 0u; i < 3u; ++i) {
        if (!v->array_val[i].is_number() || !std::isfinite(v->array_val[i].as_number())) {
            error = "line " + std::to_string(v->line) + ": key '" + key + "' elements must be finite numbers";
            return false;
        }
        out[i] = v->array_val[i].as_number();
    }
    present = true;
    return true;
}

bool read_vec3_double(const TomlValue& tbl, const std::string& key, std::array<double, 3>& out, std::string& error) {
    bool present = false;
    return read_vec3_double(tbl, key, out, present, error);
}

bool read_vec3_u32(const TomlValue& tbl, const std::string& key, std::array<std::uint32_t, 3>& out,
                   bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_array() || v->array_val.size() != 3u) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be a 3-element positive integer array";
        return false;
    }
    for (std::size_t i = 0u; i < 3u; ++i) {
        if (v->array_val[i].type != TomlValue::Type::Int || v->array_val[i].int_val <= 0 ||
            v->array_val[i].int_val > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
            error = "line " + std::to_string(v->line) + ": key '" + key + "' elements must be positive 32-bit integers";
            return false;
        }
        out[i] = static_cast<std::uint32_t>(v->array_val[i].int_val);
    }
    present = true;
    return true;
}

bool read_double_list(const TomlValue& tbl, const std::string& key, std::vector<double>& out,
                      bool& present, std::string& error) {
    present = false;
    const TomlValue* v = tbl.find(key);
    if (!v) return true;
    if (!v->is_array()) {
        error = "line " + std::to_string(v->line) + ": key '" + key + "' must be an array";
        return false;
    }
    out.clear();
    out.reserve(v->array_val.size());
    for (const TomlValue& elem : v->array_val) {
        if (!elem.is_number() || !std::isfinite(elem.as_number())) {
            error = "line " + std::to_string(elem.line) + ": key '" + key + "' elements must be finite numbers";
            return false;
        }
        out.push_back(elem.as_number());
    }
    present = true;
    return true;
}

bool parse_boundary_face(const TomlValue& tbl, const std::string& sec_name,
                         FaceBoundarySpec& face, std::string& error) {
    static const std::set<std::string> allowed = {
        "type", "velocity", "density", "profile", "profile_file", "temperature"
    };
    if (!validate_allowed_keys(tbl, sec_name, allowed, error)) return false;

    std::string type_str;
    if (!read_string(tbl, "type", type_str, error)) return false;
    if (!type_str.empty()) {
        const std::string t = to_lower(type_str);
        if (t == "periodic") face.type = BoundaryType::Periodic;
        else if (t == "wall" || t == "no_slip" || t == "noslip") face.type = BoundaryType::Wall;
        else if (t == "free_slip" || t == "freeslip" || t == "slip") face.type = BoundaryType::FreeSlip;
        else if (t == "velocity" || t == "inlet" || t == "dirichlet") face.type = BoundaryType::Velocity;
        else if (t == "pressure" || t == "outlet_pressure") face.type = BoundaryType::Pressure;
        else if (t == "open" || t == "outflow" || t == "outlet") face.type = BoundaryType::Open;
        else {
            error = "[" + sec_name + "]: unknown boundary type '" + type_str + "'";
            return false;
        }
    }

    if (!read_vec3_double(tbl, "velocity", face.velocity, error)) return false;

    double dens = 0.0;
    bool has_dens = false;
    if (!read_double(tbl, "density", dens, has_dens, error)) return false;
    if (has_dens) {
        if (!(dens > 0.0)) {
            error = "[" + sec_name + "]: density must be positive";
            return false;
        }
        face.density = dens;
    }

    std::string prof_str;
    if (!read_string(tbl, "profile", prof_str, error)) return false;
    if (!prof_str.empty()) {
        const std::string p = to_lower(prof_str);
        if (p == "uniform") face.profile = VelocityProfileKind::Uniform;
        else if (p == "parabolic" || p == "poiseuille") face.profile = VelocityProfileKind::Parabolic;
        else if (p == "table" || p == "csv") face.profile = VelocityProfileKind::Table;
        else {
            error = "[" + sec_name + "]: unknown profile '" + prof_str + "'";
            return false;
        }
    }
    if (!read_string(tbl, "profile_file", face.profile_file, error)) return false;
    if (face.profile == VelocityProfileKind::Table && face.profile_file.empty()) {
        error = "[" + sec_name + "]: profile='table' requires profile_file";
        return false;
    }

    double temp = 0.0;
    bool has_temp = false;
    if (!read_double(tbl, "temperature", temp, has_temp, error)) return false;
    if (has_temp) face.temperature = temp;
    return true;
}

bool parse_geometry_entry(const TomlValue& tbl, const std::size_t idx,
                          GeometrySpec& g, std::string& error) {
    const std::string sec = "geometry[" + std::to_string(idx) + "]";
    static const std::set<std::string> allowed = {
        "type", "name", "min", "max", "center", "size", "radius", "height",
        "axis", "tessellation", "file", "translate", "scale",
        "velocity", "angular_velocity", "surface_ibm", "flag", "temperature"
    };
    if (!validate_allowed_keys(tbl, sec, allowed, error)) return false;

    std::string type_str;
    if (!read_string(tbl, "type", type_str, error)) return false;
    const std::string t = to_lower(type_str);
    if (t == "box" || t == "cuboid" || t == "block") g.kind = GeometryKind::Box;
    else if (t == "sphere") g.kind = GeometryKind::Sphere;
    else if (t == "cylinder") g.kind = GeometryKind::Cylinder;
    else if (t == "stl" || t == "mesh") g.kind = GeometryKind::Stl;
    else {
        error = "[" + sec + "]: missing or unknown geometry type '" + type_str +
                "' (expected box, sphere, cylinder, or stl)";
        return false;
    }

    if (!read_string(tbl, "name", g.name, error)) return false;
    bool has_min = false, has_max = false, has_center = false, has_size = false;
    if (!read_vec3_double(tbl, "min", g.min_corner, has_min, error)) return false;
    if (!read_vec3_double(tbl, "max", g.max_corner, has_max, error)) return false;
    if (!read_vec3_double(tbl, "center", g.center, has_center, error)) return false;
    if (!read_vec3_double(tbl, "size", g.size, has_size, error)) return false;
    if (!read_double(tbl, "radius", g.radius, error)) return false;
    if (!read_double(tbl, "height", g.height, error)) return false;

    std::string axis_str;
    if (!read_string(tbl, "axis", axis_str, error)) return false;
    if (!axis_str.empty()) {
        const std::string a = to_lower(axis_str);
        if (a == "x") g.axis = 'x';
        else if (a == "y") g.axis = 'y';
        else if (a == "z") g.axis = 'z';
        else {
            error = "[" + sec + "]: axis must be 'x', 'y', or 'z'";
            return false;
        }
    }

    std::uint64_t tess = 48u;
    bool has_tess = false;
    if (!read_u64(tbl, "tessellation", tess, has_tess, error)) return false;
    if (has_tess) {
        if (tess < 8u || tess > 1024u) {
            error = "[" + sec + "]: tessellation must be in [8, 1024]";
            return false;
        }
        g.tessellation = static_cast<int>(tess);
    }

    if (!read_string(tbl, "file", g.file, error)) return false;
    if (!read_vec3_double(tbl, "translate", g.translate, error)) return false;
    if (!read_double(tbl, "scale", g.scale, error)) return false;
    if (!read_vec3_double(tbl, "velocity", g.velocity, error)) return false;
    if (!read_vec3_double(tbl, "angular_velocity", g.angular_velocity, error)) return false;
    if (!read_bool(tbl, "surface_ibm", g.surface_ibm, error)) return false;

    std::string flag_str;
    if (!read_string(tbl, "flag", flag_str, error)) return false;
    if (!flag_str.empty()) {
        const std::string f = to_lower(flag_str);
        if (f == "solid") g.flag = GeometryFlag::Solid;
        else if (f == "equilibrium") g.flag = GeometryFlag::Equilibrium;
        else {
            error = "[" + sec + "]: flag must be 'solid' or 'equilibrium'";
            return false;
        }
    }

    double temp = 0.0;
    bool has_temp = false;
    if (!read_double(tbl, "temperature", temp, has_temp, error)) return false;
    if (has_temp) g.temperature = temp;

    // Shape-specific validation
    if (g.kind == GeometryKind::Box) {
        if (has_min || has_max) {
            if (!has_min || !has_max) {
                error = "[" + sec + "]: box requires both 'min' and 'max'";
                return false;
            }
            for (int k = 0; k < 3; ++k) {
                if (!(g.max_corner[k] > g.min_corner[k])) {
                    error = "[" + sec + "]: box max must be strictly greater than min";
                    return false;
                }
            }
            g.has_min_max = true;
        } else if (has_center && has_size) {
            for (int k = 0; k < 3; ++k) {
                if (!(g.size[k] > 0.0)) {
                    error = "[" + sec + "]: box size components must be positive";
                    return false;
                }
                g.min_corner[k] = g.center[k] - 0.5 * g.size[k];
                g.max_corner[k] = g.center[k] + 0.5 * g.size[k];
            }
            g.has_min_max = true;
        } else {
            error = "[" + sec + "]: box requires either (min, max) or (center, size)";
            return false;
        }
    } else if (g.kind == GeometryKind::Sphere) {
        if (!has_center || !(g.radius > 0.0)) {
            error = "[" + sec + "]: sphere requires 'center' and positive 'radius'";
            return false;
        }
    } else if (g.kind == GeometryKind::Cylinder) {
        if (!has_center || !(g.radius > 0.0) || !(g.height > 0.0)) {
            error = "[" + sec + "]: cylinder requires 'center', positive 'radius', and positive 'height'";
            return false;
        }
    } else if (g.kind == GeometryKind::Stl) {
        if (g.file.empty() || !(g.scale > 0.0)) {
            error = "[" + sec + "]: stl requires non-empty 'file' and positive 'scale'";
            return false;
        }
    }
    return true;
}

bool parse_probe_entry(const TomlValue& tbl, const std::size_t idx, ProbeSpec& p, std::string& error) {
    const std::string sec = "probes[" + std::to_string(idx) + "]";
    static const std::set<std::string> allowed = {
        "name", "position", "start", "end", "count", "interval"
    };
    if (!validate_allowed_keys(tbl, sec, allowed, error)) return false;

    if (!read_string(tbl, "name", p.name, error)) return false;
    if (p.name.empty()) p.name = "probe_" + std::to_string(idx);

    bool has_pos = false, has_start = false, has_end = false;
    if (!read_vec3_double(tbl, "position", p.position, has_pos, error)) return false;
    if (!read_vec3_double(tbl, "start", p.start, has_start, error)) return false;
    if (!read_vec3_double(tbl, "end", p.end, has_end, error)) return false;
    std::uint64_t cnt = 1u;
    bool has_cnt = false;
    if (!read_u64(tbl, "count", cnt, has_cnt, error)) return false;
    if (!read_u64(tbl, "interval", p.interval, error)) return false;
    if (p.interval == 0u) {
        error = "[" + sec + "]: interval must be >= 1";
        return false;
    }

    if (has_pos && (has_start || has_end)) {
        error = "[" + sec + "]: specify either 'position' (point) or 'start'/'end' (line), not both";
        return false;
    }
    if (has_start || has_end) {
        if (!has_start || !has_end) {
            error = "[" + sec + "]: line probe requires both 'start' and 'end'";
            return false;
        }
        p.is_line = true;
        if (!has_cnt || cnt < 2u || cnt > 65536u) {
            error = "[" + sec + "]: line probe requires 'count' in [2, 65536]";
            return false;
        }
        p.count = static_cast<std::uint32_t>(cnt);
    } else if (has_pos) {
        p.is_line = false;
        p.count = 1u;
    } else {
        error = "[" + sec + "]: probe requires 'position' or ('start', 'end', 'count')";
        return false;
    }
    return true;
}

bool resolve_and_validate(CoolLBMDeck& deck, std::string& error) {
    // 1. Validate opposing periodic faces are symmetric
    const auto check_periodic_pair = [&](FaceId a, FaceId b) -> bool {
        const bool pa = deck.faces[static_cast<int>(a)].type == BoundaryType::Periodic;
        const bool pb = deck.faces[static_cast<int>(b)].type == BoundaryType::Periodic;
        if (pa != pb) {
            error = std::string("periodic boundary mismatch: [boundaries.") + face_name(a) +
                    "] and [boundaries." + face_name(b) + "] must both be periodic or both non-periodic";
            return false;
        }
        return true;
    };
    if (!check_periodic_pair(FaceId::West, FaceId::East) ||
        !check_periodic_pair(FaceId::South, FaceId::North) ||
        !check_periodic_pair(FaceId::Bottom, FaceId::Top)) {
        return false;
    }

    // 2. Resolve grid dimensions & unit scaling
    if (deck.unit_mode == UnitMode::Lattice) {
        if (!deck.has_resolution) {
            error = "[domain]: 'resolution = [Nx, Ny, Nz]' is required when units.mode = \"lattice\"";
            return false;
        }
        deck.resolved_grid = deck.resolution;
        deck.resolved_dx = 1.0;
        deck.resolved_dt = 1.0;
        deck.resolved_u_scale = 1.0;
        deck.resolved_nu_lbm = deck.kinematic_viscosity;
        deck.resolved_alpha_lbm = deck.thermal_diffusivity;
        deck.density = 1.0;
        if (!deck.has_steps) {
            error = "[time]: 'steps' is required when units.mode = \"lattice\"";
            return false;
        }
        deck.resolved_steps = deck.steps;
    } else {
        if (!(deck.reference_velocity > 0.0) || !std::isfinite(deck.reference_velocity)) {
            error = "[units]: 'reference_velocity' must be positive in SI mode";
            return false;
        }
        if (!(deck.lbm_reference_velocity > 0.0 && deck.lbm_reference_velocity < 0.3)) {
            error = "[units]: 'lbm_reference_velocity' must be in (0, 0.3)";
            return false;
        }
        if (!(deck.density > 0.0)) {
            error = "[units]: 'density' must be positive";
            return false;
        }
        if (!deck.has_size) {
            error = "[domain]: 'size = [Lx, Ly, Lz]' is required in SI mode";
            return false;
        }
        for (int k = 0; k < 3; ++k) {
            if (!(deck.size[k] > 0.0)) {
                error = "[domain]: all components of 'size' must be positive";
                return false;
            }
        }
        if (deck.has_resolution && deck.cell_size > 0.0) {
            error = "[domain]: specify either 'cell_size' or 'resolution', not both";
            return false;
        }
        if (deck.has_resolution) {
            deck.resolved_grid = deck.resolution;
            const double dx_x = deck.size[0] / static_cast<double>(deck.resolution[0]);
            const double dx_y = deck.size[1] / static_cast<double>(deck.resolution[1]);
            const double dx_z = deck.size[2] / static_cast<double>(deck.resolution[2]);
            const double dx_max = std::max({dx_x, dx_y, dx_z});
            const double dx_min = std::min({dx_x, dx_y, dx_z});
            if ((dx_max - dx_min) / dx_max > 1.0e-3) {
                error = "[domain]: 'size' and 'resolution' imply non-cubic cells (LBM requires isotropic dx)";
                return false;
            }
            deck.resolved_dx = dx_x;
        } else if (deck.cell_size > 0.0) {
            deck.resolved_dx = deck.cell_size;
            for (int k = 0; k < 3; ++k) {
                const double n_real = deck.size[k] / deck.cell_size;
                const std::uint64_t n_int = static_cast<std::uint64_t>(std::llround(n_real));
                if (n_int < 2u || n_int > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
                    error = "[domain]: computed grid dimension is out of valid range (>= 2)";
                    return false;
                }
                deck.resolved_grid[k] = static_cast<std::uint32_t>(n_int);
            }
        } else {
            error = "[domain]: specify either 'cell_size' or 'resolution'";
            return false;
        }

        // Round grid dimensions down to multiples of gpu_split if needed? Better: require exact divisibility
        // or warn? Validate explicitly so users get exact predictable grids.
        for (int k = 0; k < 3; ++k) {
            if (deck.resolved_grid[k] < 2u * deck.gpu_split[k]) {
                error = "[domain]: grid dimension must be >= 2 * gpu_split along every axis";
                return false;
            }
            // Align to multiple of gpu_split (matching Solver::Decomposition::fitted)
            deck.resolved_grid[k] = (deck.resolved_grid[k] / deck.gpu_split[k]) * deck.gpu_split[k];
        }

        deck.resolved_u_scale = deck.lbm_reference_velocity / deck.reference_velocity;
        deck.resolved_dt = deck.resolved_dx * deck.resolved_u_scale;
        const double nu_scale = deck.resolved_dt / (deck.resolved_dx * deck.resolved_dx);
        deck.resolved_nu_lbm = deck.kinematic_viscosity * nu_scale;
        deck.resolved_alpha_lbm = deck.thermal_diffusivity * nu_scale;

        if (deck.has_steps && deck.has_duration) {
            error = "[time]: specify either 'steps' or 'duration', not both";
            return false;
        }
        if (deck.has_steps) {
            deck.resolved_steps = deck.steps;
        } else if (deck.has_duration) {
            if (!(deck.duration > 0.0)) {
                error = "[time]: 'duration' must be positive";
                return false;
            }
            deck.resolved_steps = std::max<std::uint64_t>(
                1u, static_cast<std::uint64_t>(std::llround(deck.duration / deck.resolved_dt)));
        } else {
            error = "[time]: specify 'steps' or 'duration'";
            return false;
        }
    }

    if (!(deck.resolved_nu_lbm > 0.0) || !std::isfinite(deck.resolved_nu_lbm)) {
        error = "[physics]: resolved lattice kinematic viscosity must be positive and finite";
        return false;
    }
    if (deck.thermal_enabled && (!(deck.resolved_alpha_lbm > 0.0) || !std::isfinite(deck.resolved_alpha_lbm))) {
        error = "[physics]: resolved lattice thermal diffusivity must be positive and finite";
        return false;
    }

    // 3. Validate nesting interfaces
    if (deck.nesting_enabled) {
        if (deck.nesting_z_interfaces.empty() || deck.nesting_z_interfaces.size() > 2u) {
            error = "[nesting]: 'z_interfaces' must contain 1 (2x/1x) or 2 (4x/2x/1x) positive heights";
            return false;
        }
        if (deck.gpu_split[2] != 1u) {
            error = "[nesting]: vertical nesting requires gpu_split[2] == 1";
            return false;
        }
        for (std::size_t i = 0u; i < deck.nesting_z_interfaces.size(); ++i) {
            if (!(deck.nesting_z_interfaces[i] > 0.0)) {
                error = "[nesting]: all 'z_interfaces' heights must be positive";
                return false;
            }
            if (i > 0u && !(deck.nesting_z_interfaces[i] > deck.nesting_z_interfaces[i - 1u])) {
                error = "[nesting]: 'z_interfaces' must be strictly increasing";
                return false;
            }
        }
    }

    // 4. Validate particle advection config
    if (deck.particles.enabled) {
        if (deck.particles.max_particles == 0u) {
            error = "[particles]: max_particles must be a positive integer";
            return false;
        }
        if (deck.particles.release_time_s.has_value() &&
            (!std::isfinite(*deck.particles.release_time_s) || *deck.particles.release_time_s < 0.0)) {
            error = "[particles]: release_time must be finite and >= 0";
            return false;
        }
        if (deck.particles.lifetime_s.has_value() &&
            (!std::isfinite(*deck.particles.lifetime_s) || !(*deck.particles.lifetime_s > 0.0))) {
            error = "[particles]: lifetime must be finite and > 0";
            return false;
        }
        if (deck.particles.output_interval_s.has_value() &&
            (!std::isfinite(*deck.particles.output_interval_s) || !(*deck.particles.output_interval_s > 0.0))) {
            error = "[particles]: output_interval must be finite and > 0";
            return false;
        }
        if (deck.particles.mode == coollbm::particle_advection::Mode::Automatic) {
            if (!deck.particles.automatic_spacing_m.has_value()) {
                error = "[particles]: automatic mode requires 'automatic_spacing = [dx, dy, dz]'";
                return false;
            }
            for (const double s : *deck.particles.automatic_spacing_m) {
                if (!std::isfinite(s) || !(s > 0.0)) {
                    error = "[particles]: automatic_spacing components must be finite and > 0";
                    return false;
                }
            }
            if (!deck.particles.release_interval_s.has_value() ||
                !std::isfinite(*deck.particles.release_interval_s) ||
                !(*deck.particles.release_interval_s > 0.0)) {
                error = "[particles]: automatic mode requires positive finite 'release_interval'";
                return false;
            }
        }
    }

    // 5. Validate SurfaceIBM config using core validator
    if (deck.surface_ibm.enabled) {
        if (!coollbm::surface_ibm::validate_config(deck.surface_ibm, error)) {
            error = "[physics.surface_ibm]: " + error;
            return false;
        }
    }

    // 6. Validate VTKHDF availability if requested
    if (deck.output_vtkhdf && !COOLLBM_HAS_VTKHDF) {
        error = "[output]: vtkhdf = true requested, but this CoolLBM build does not include HDF5/VTKHDF support";
        return false;
    }

    if (deck.output_prefix.empty()) {
        deck.output_prefix = deck.case_name;
    }
    return true;
}

} // namespace

bool parse_coollbm_deck_text(const std::string& text,
                             const std::filesystem::path& base_dir,
                             CoolLBMDeck& deck,
                             std::string& error) {
    deck = CoolLBMDeck();
    deck.base_dir = base_dir;
    TomlValue root;
    if (!parse_toml(text, root, error)) return false;

    static const std::set<std::string> top_allowed = {
        "case", "units", "domain", "lattice", "time", "physics",
        "initial", "boundaries", "geometry", "nesting",
        "particles", "probes", "statistics", "output"
    };
    if (!validate_allowed_keys(root, "root", top_allowed, error)) return false;

    // [case]
    if (const TomlValue* t = root.find("case")) {
        if (!validate_allowed_keys(*t, "case", {"name", "output_dir"}, error)) return false;
        if (!read_string(*t, "name", deck.case_name, error)) return false;
        if (!read_string(*t, "output_dir", deck.output_dir, error)) return false;
    }

    // [units]
    if (const TomlValue* t = root.find("units")) {
        if (!validate_allowed_keys(*t, "units", {
                "mode", "reference_velocity", "lbm_reference_velocity",
                "density", "reference_temperature", "temperature_scale"}, error)) return false;
        std::string mode_str;
        if (!read_string(*t, "mode", mode_str, error)) return false;
        if (!mode_str.empty()) {
            const std::string m = to_lower(mode_str);
            if (m == "si") deck.unit_mode = UnitMode::SI;
            else if (m == "lattice" || m == "lbm") deck.unit_mode = UnitMode::Lattice;
            else {
                error = "[units]: unknown mode '" + mode_str + "' (expected 'si' or 'lattice')";
                return false;
            }
        }
        if (!read_double(*t, "reference_velocity", deck.reference_velocity, error)) return false;
        if (!read_double(*t, "lbm_reference_velocity", deck.lbm_reference_velocity, error)) return false;
        if (!read_double(*t, "density", deck.density, error)) return false;
        if (!read_double(*t, "reference_temperature", deck.reference_temperature, error)) return false;
        if (!read_double(*t, "temperature_scale", deck.temperature_scale, error)) return false;
    }

    // [domain]
    if (const TomlValue* t = root.find("domain")) {
        if (!validate_allowed_keys(*t, "domain", {
                "size", "origin", "cell_size", "resolution", "gpu_split"}, error)) return false;
        if (!read_vec3_double(*t, "size", deck.size, deck.has_size, error)) return false;
        if (!read_vec3_double(*t, "origin", deck.origin, error)) return false;
        if (!read_double(*t, "cell_size", deck.cell_size, error)) return false;
        if (!read_vec3_u32(*t, "resolution", deck.resolution, deck.has_resolution, error)) return false;
        bool has_split = false;
        if (!read_vec3_u32(*t, "gpu_split", deck.gpu_split, has_split, error)) return false;
    }

    // [lattice]
    if (const TomlValue* t = root.find("lattice")) {
        if (!validate_allowed_keys(*t, "lattice", {
                "velocity_set", "ddf_storage", "thermal_enabled", "thermal_lattice"}, error)) return false;
        std::string vset;
        if (!read_string(*t, "velocity_set", vset, error)) return false;
        if (!vset.empty()) {
            const std::string v = to_lower(vset);
            if (v == "d3q19") deck.velocity_set = Momentum_Lattice::Q19;
            else if (v == "d3q27") deck.velocity_set = Momentum_Lattice::Q27;
            else {
                error = "[lattice]: unknown velocity_set '" + vset + "' (expected D3Q19 or D3Q27)";
                return false;
            }
        }
        std::string storage;
        if (!read_string(*t, "ddf_storage", storage, error)) return false;
        if (!storage.empty()) {
            const std::string s = to_lower(storage);
            if (s == "fp16c") deck.ddf_storage = DDF_Storage::FP16C;
            else if (s == "fp16s") deck.ddf_storage = DDF_Storage::FP16S;
            else if (s == "fp32") deck.ddf_storage = DDF_Storage::FP32;
            else {
                error = "[lattice]: unknown ddf_storage '" + storage + "' (expected FP16C, FP16S, or FP32)";
                return false;
            }
        }
        if (!read_bool(*t, "thermal_enabled", deck.thermal_enabled, error)) return false;
        std::string tlat;
        if (!read_string(*t, "thermal_lattice", tlat, error)) return false;
        if (!tlat.empty()) {
            const std::string tl = to_lower(tlat);
            if (tl == "d3q7") deck.thermal_lattice = Temperature_Lattice::Q7;
            else if (tl == "d3q19") deck.thermal_lattice = Temperature_Lattice::Q19;
            else {
                error = "[lattice]: unknown thermal_lattice '" + tlat + "' (expected D3Q7 or D3Q19)";
                return false;
            }
        }
    }

    // [time]
    if (const TomlValue* t = root.find("time")) {
        if (!validate_allowed_keys(*t, "time", {"steps", "duration"}, error)) return false;
        if (!read_u64(*t, "steps", deck.steps, deck.has_steps, error)) return false;
        if (!read_double(*t, "duration", deck.duration, deck.has_duration, error)) return false;
    }

    // [physics]
    if (const TomlValue* t = root.find("physics")) {
        if (!validate_allowed_keys(*t, "physics", {
                "kinematic_viscosity", "thermal_diffusivity", "body_force",
                "rotation", "gravity", "buoyancy", "thermal_expansion",
                "sgs", "wall_model", "surface_ibm"}, error)) return false;
        if (!read_double(*t, "kinematic_viscosity", deck.kinematic_viscosity, error)) return false;
        if (!read_double(*t, "thermal_diffusivity", deck.thermal_diffusivity, error)) return false;
        if (!read_vec3_double(*t, "body_force", deck.body_force, error)) return false;
        if (!read_vec3_double(*t, "rotation", deck.rotation, error)) return false;
        if (!read_vec3_double(*t, "gravity", deck.gravity, error)) return false;
        if (!read_bool(*t, "buoyancy", deck.buoyancy, error)) return false;
        if (!read_double(*t, "thermal_expansion", deck.thermal_expansion, error)) return false;

        if (const TomlValue* s = t->find("sgs")) {
            if (!validate_allowed_keys(*s, "physics.sgs", {
                    "enabled", "cs", "cs_squared", "scalar_coupling",
                    "turbulent_prandtl", "diagnostics_interval"}, error)) return false;
            if (!read_bool(*s, "enabled", deck.sgs.enabled, error)) return false;
            double cs = 0.0, cs2 = 0.0;
            bool has_cs = false, has_cs2 = false;
            if (!read_double(*s, "cs", cs, has_cs, error)) return false;
            if (!read_double(*s, "cs_squared", cs2, has_cs2, error)) return false;
            if (has_cs && has_cs2) {
                error = "[physics.sgs]: 'cs' and 'cs_squared' are mutually exclusive";
                return false;
            }
            if (has_cs) {
                if (cs < 0.0) { error = "[physics.sgs]: cs must be non-negative"; return false; }
                deck.sgs.smagorinsky_constant = static_cast<float>(cs);
            } else if (has_cs2) {
                if (cs2 < 0.0) { error = "[physics.sgs]: cs_squared must be non-negative"; return false; }
                deck.sgs.smagorinsky_constant = static_cast<float>(std::sqrt(cs2));
            }
            if (!read_bool(*s, "scalar_coupling", deck.sgs.scalar_coupling, error)) return false;
            double prt = deck.sgs.turbulent_prandtl;
            if (!read_double(*s, "turbulent_prandtl", prt, error)) return false;
            if (!(prt > 0.0)) { error = "[physics.sgs]: turbulent_prandtl must be positive"; return false; }
            deck.sgs.turbulent_prandtl = static_cast<float>(prt);
            if (!read_u64(*s, "diagnostics_interval", deck.sgs_diagnostics_interval, error)) return false;
        }

        if (const TomlValue* w = t->find("wall_model")) {
            if (!validate_allowed_keys(*w, "physics.wall_model", {
                    "enabled", "kappa", "smooth_wall_b", "z0_horizontal",
                    "z0_vertical", "sgs_layers", "apply_to_ibm"}, error)) return false;
            if (!read_bool(*w, "enabled", deck.wall_model.enabled, error)) return false;
            double kappa = deck.wall_model.kappa, b = deck.wall_model.smooth_wall_B;
            double z0h = deck.wall_model.z0_ground_m, z0v = deck.wall_model.z0_building_m;
            if (!read_double(*w, "kappa", kappa, error)) return false;
            if (!read_double(*w, "smooth_wall_b", b, error)) return false;
            if (!read_double(*w, "z0_horizontal", z0h, error)) return false;
            if (!read_double(*w, "z0_vertical", z0v, error)) return false;
            if (!(kappa > 0.0 && kappa <= 1.0)) { error = "[physics.wall_model]: kappa must be in (0, 1]"; return false; }
            if (z0h < 0.0 || z0v < 0.0) { error = "[physics.wall_model]: roughness lengths must be >= 0"; return false; }
            deck.wall_model.kappa = static_cast<float>(kappa);
            deck.wall_model.smooth_wall_B = static_cast<float>(b);
            deck.wall_model.z0_ground_m = static_cast<float>(z0h);
            deck.wall_model.z0_building_m = static_cast<float>(z0v);
            std::uint64_t layers = deck.wall_model.sgs_layers;
            if (!read_u64(*w, "sgs_layers", layers, error)) return false;
            deck.wall_model.sgs_layers = static_cast<uint>(layers);
            if (!read_bool(*w, "apply_to_ibm", deck.wall_model.surface_ibm, error)) return false;
        }

        if (const TomlValue* ibm = t->find("surface_ibm")) {
            if (!validate_allowed_keys(*ibm, "physics.surface_ibm", {
                    "enabled", "delta_kernel", "geometry_policy", "marker_spacing_lu",
                    "forcing_iterations", "relaxation", "residual_tolerance",
                    "retraction_lu", "support_thickness_lu", "max_markers",
                    "strict_geometry", "diagnostics_interval"}, error)) return false;
            if (!read_bool(*ibm, "enabled", deck.surface_ibm.enabled, error)) return false;
            std::string kernel_str, policy_str;
            if (!read_string(*ibm, "delta_kernel", kernel_str, error)) return false;
            if (!kernel_str.empty()) {
                if (to_lower(kernel_str) == "roma3_point") {
                    deck.surface_ibm.delta_kernel = coollbm::surface_ibm::DeltaKernel::Roma3Point;
                } else {
                    error = "[physics.surface_ibm]: unsupported delta_kernel '" + kernel_str + "'";
                    return false;
                }
            }
            if (!read_string(*ibm, "geometry_policy", policy_str, error)) return false;
            if (!policy_str.empty()) {
                const std::string p = to_lower(policy_str);
                if (p == "exterior_union") {
                    deck.surface_ibm.geometry_policy = coollbm::surface_ibm::GeometryPolicy::ExteriorUnion;
                } else if (p == "all_triangles") {
                    deck.surface_ibm.geometry_policy = coollbm::surface_ibm::GeometryPolicy::AllTriangles;
                } else {
                    error = "[physics.surface_ibm]: unknown geometry_policy '" + policy_str + "'";
                    return false;
                }
            }
            double spacing = deck.surface_ibm.marker_spacing_lu;
            double relax = deck.surface_ibm.relaxation;
            double tol = deck.surface_ibm.residual_tolerance;
            double retr = deck.surface_ibm.retraction_lu;
            double thick = deck.surface_ibm.support_thickness_lu;
            bool has_thick = false;
            if (!read_double(*ibm, "marker_spacing_lu", spacing, error)) return false;
            if (!read_double(*ibm, "relaxation", relax, error)) return false;
            if (!read_double(*ibm, "residual_tolerance", tol, error)) return false;
            if (!read_double(*ibm, "retraction_lu", retr, error)) return false;
            if (!read_double(*ibm, "support_thickness_lu", thick, has_thick, error)) return false;
            deck.surface_ibm.marker_spacing_lu = static_cast<float>(spacing);
            deck.surface_ibm.relaxation = static_cast<float>(relax);
            deck.surface_ibm.residual_tolerance = static_cast<float>(tol);
            deck.surface_ibm.retraction_lu = static_cast<float>(retr);
            deck.surface_ibm.support_thickness_lu = static_cast<float>(has_thick ? thick : spacing);
            std::uint64_t iters = deck.surface_ibm.forcing_iterations;
            std::uint64_t maxm = deck.surface_ibm.max_markers;
            std::uint64_t diag = deck.surface_ibm.diagnostics_interval;
            if (!read_u64(*ibm, "forcing_iterations", iters, error)) return false;
            if (!read_u64(*ibm, "max_markers", maxm, error)) return false;
            if (!read_u64(*ibm, "diagnostics_interval", diag, error)) return false;
            deck.surface_ibm.forcing_iterations = static_cast<std::uint32_t>(iters);
            deck.surface_ibm.max_markers = static_cast<std::uint32_t>(maxm);
            deck.surface_ibm.diagnostics_interval = static_cast<std::uint32_t>(diag);
            if (!read_bool(*ibm, "strict_geometry", deck.surface_ibm.strict_geometry, error)) return false;
        }
    }

    // [initial]
    if (const TomlValue* t = root.find("initial")) {
        if (!validate_allowed_keys(*t, "initial", {
                "velocity", "density", "temperature", "profile_file"}, error)) return false;
        if (!read_vec3_double(*t, "velocity", deck.initial_velocity, error)) return false;
        double dens = 0.0, temp = 0.0;
        bool has_d = false, has_t = false;
        if (!read_double(*t, "density", dens, has_d, error)) return false;
        if (has_d) deck.initial_density = dens;
        if (!read_double(*t, "temperature", temp, has_t, error)) return false;
        if (has_t) deck.initial_temperature = temp;
        if (!read_string(*t, "profile_file", deck.initial_profile_file, error)) return false;
    }

    // [boundaries]
    if (const TomlValue* b = root.find("boundaries")) {
        if (!validate_allowed_keys(*b, "boundaries", {
                "west", "east", "south", "north", "bottom", "top",
                "buffer_nudging", "top_sponge", "vk_inlet"}, error)) return false;
        const std::array<std::pair<const char*, FaceId>, 6> face_entries = {{
            {"west", FaceId::West}, {"east", FaceId::East},
            {"south", FaceId::South}, {"north", FaceId::North},
            {"bottom", FaceId::Bottom}, {"top", FaceId::Top}
        }};
        for (const auto& fe : face_entries) {
            if (const TomlValue* ft = b->find(fe.first)) {
                if (!parse_boundary_face(*ft, std::string("boundaries.") + fe.first,
                                         deck.faces[static_cast<int>(fe.second)], error)) return false;
            }
        }
        if (const TomlValue* bn = b->find("buffer_nudging")) {
            if (!validate_allowed_keys(*bn, "boundaries.buffer_nudging", {
                    "enabled", "thickness", "cells", "tau", "nudge_vertical", "downstream_face"}, error)) return false;
            if (!read_bool(*bn, "enabled", deck.buffer_nudging.enabled, error)) return false;
            if (!read_double(*bn, "thickness", deck.buffer_nudging.thickness, error)) return false;
            std::uint64_t c = 0u;
            bool has_c = false;
            if (!read_u64(*bn, "cells", c, has_c, error)) return false;
            if (has_c) deck.buffer_nudging.cells = static_cast<int>(c);
            if (!read_double(*bn, "tau", deck.buffer_nudging.tau, error)) return false;
            if (!read_bool(*bn, "nudge_vertical", deck.buffer_nudging.nudge_vertical, error)) return false;
            if (!read_string(*bn, "downstream_face", deck.buffer_nudging.downstream_face, error)) return false;
        }
        if (const TomlValue* ts = b->find("top_sponge")) {
            if (!validate_allowed_keys(*ts, "boundaries.top_sponge", {
                    "enabled", "thickness", "cells", "tau"}, error)) return false;
            if (!read_bool(*ts, "enabled", deck.top_sponge.enabled, error)) return false;
            if (!read_double(*ts, "thickness", deck.top_sponge.thickness, error)) return false;
            std::uint64_t c = 0u;
            bool has_c = false;
            if (!read_u64(*ts, "cells", c, has_c, error)) return false;
            if (has_c) deck.top_sponge.cells = static_cast<int>(c);
            if (!read_double(*ts, "tau", deck.top_sponge.tau, error)) return false;
        }
        if (const TomlValue* vk = b->find("vk_inlet")) {
            if (!validate_allowed_keys(*vk, "boundaries.vk_inlet", {
                    "enabled", "ti", "sigma", "length_scale", "nmodes", "seed",
                    "update_stride", "uc_mode", "same_realization_all_faces",
                    "stride_interpolation", "inflow_only", "face_mode", "anisotropy"}, error)) return false;
            if (!read_bool(*vk, "enabled", deck.vk_inlet.enable, error)) return false;
            double ti = deck.vk_inlet.ti, sigma = deck.vk_inlet.sigma_si, L = deck.vk_inlet.L_si;
            if (!read_double(*vk, "ti", ti, error)) return false;
            if (!read_double(*vk, "sigma", sigma, error)) return false;
            if (!read_double(*vk, "length_scale", L, error)) return false;
            deck.vk_inlet.ti = static_cast<float>(ti);
            deck.vk_inlet.sigma_si = static_cast<float>(sigma);
            deck.vk_inlet.L_si = static_cast<float>(L);
            std::uint64_t nm = static_cast<std::uint64_t>(deck.vk_inlet.nmodes);
            std::uint64_t sd = deck.vk_inlet.seed;
            std::uint64_t st = static_cast<std::uint64_t>(deck.vk_inlet.update_stride);
            if (!read_u64(*vk, "nmodes", nm, error)) return false;
            if (!read_u64(*vk, "seed", sd, error)) return false;
            if (!read_u64(*vk, "update_stride", st, error)) return false;
            deck.vk_inlet.nmodes = static_cast<int>(nm);
            deck.vk_inlet.seed = static_cast<ulong>(sd);
            deck.vk_inlet.update_stride = static_cast<int>(std::max<std::uint64_t>(1u, st));
            std::string uc, fm;
            if (!read_string(*vk, "uc_mode", uc, error)) return false;
            if (!uc.empty()) {
                const std::string u = to_lower(uc);
                if (u == "norm_mean") deck.vk_inlet.uc_mode = coollbm::bc::VkInletUcMode::NORM_MEAN;
                else if (u == "normal_component") deck.vk_inlet.uc_mode = coollbm::bc::VkInletUcMode::NORMAL_COMPONENT;
                else { error = "[boundaries.vk_inlet]: unknown uc_mode '" + uc + "'"; return false; }
            }
            if (!read_bool(*vk, "same_realization_all_faces", deck.vk_inlet.same_realization_all_faces, error)) return false;
            if (!read_bool(*vk, "stride_interpolation", deck.vk_inlet.stride_interpolation, error)) return false;
            if (!read_bool(*vk, "inflow_only", deck.vk_inlet.inflow_only, error)) return false;
            if (!read_string(*vk, "face_mode", fm, error)) return false;
            if (!fm.empty()) {
                const std::string f = to_lower(fm);
                if (f == "auto_sides") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::AUTO_SIDES;
                else if (f == "target_inflow") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::TARGET_INFLOW;
                else if (f == "exclude_downstream") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::EXCLUDE_DOWNSTREAM;
                else if (f == "exclude_downstream_sides") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES;
                else if (f == "all_sides") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::ALL_SIDES;
                else if (f == "all_selected") deck.vk_inlet.face_mode = coollbm::bc::VkInletFaceMode::ALL_SELECTED;
                else { error = "[boundaries.vk_inlet]: unknown face_mode '" + fm + "'"; return false; }
            }
            std::array<double, 3> aniso = {1.0, 1.0, 1.0};
            if (!read_vec3_double(*vk, "anisotropy", aniso, error)) return false;
            deck.vk_inlet.anisotropy_scale = float3(
                static_cast<float>(aniso[0]), static_cast<float>(aniso[1]), static_cast<float>(aniso[2]));
        }
    }

    // [[geometry]]
    if (const TomlValue* g = root.find("geometry")) {
        if (!g->is_array()) {
            error = "line " + std::to_string(g->line) + ": geometry must be an array of tables ([[geometry]])";
            return false;
        }
        deck.geometries.reserve(g->array_val.size());
        for (std::size_t i = 0u; i < g->array_val.size(); ++i) {
            GeometrySpec spec;
            if (!parse_geometry_entry(g->array_val[i], i, spec, error)) return false;
            deck.geometries.push_back(std::move(spec));
        }
    }

    // [nesting]
    if (const TomlValue* n = root.find("nesting")) {
        if (!validate_allowed_keys(*n, "nesting", {"enabled", "z_interfaces"}, error)) return false;
        if (!read_bool(*n, "enabled", deck.nesting_enabled, error)) return false;
        bool has_z = false;
        if (!read_double_list(*n, "z_interfaces", deck.nesting_z_interfaces, has_z, error)) return false;
    }

    // [particles]
    if (const TomlValue* p = root.find("particles")) {
        if (!validate_allowed_keys(*p, "particles", {
                "enabled", "mode", "integrator", "seed_file", "release_time",
                "release_interval", "automatic_spacing", "output_interval",
                "lifetime", "max_particles"}, error)) return false;
        if (!read_bool(*p, "enabled", deck.particles.enabled, error)) return false;
        std::string mode_str, integ_str;
        if (!read_string(*p, "mode", mode_str, error)) return false;
        if (!mode_str.empty()) {
            const std::string m = to_lower(mode_str);
            if (m == "prescribed") deck.particles.mode = coollbm::particle_advection::Mode::Prescribed;
            else if (m == "automatic") deck.particles.mode = coollbm::particle_advection::Mode::Automatic;
            else { error = "[particles]: unknown mode '" + mode_str + "'"; return false; }
        }
        if (!read_string(*p, "integrator", integ_str, error)) return false;
        if (!integ_str.empty()) {
            const std::string ig = to_lower(integ_str);
            if (ig == "euler") deck.particles.integrator = coollbm::particle_advection::Integrator::Euler;
            else if (ig == "rk2" || ig == "heun") deck.particles.integrator = coollbm::particle_advection::Integrator::HeunRk2;
            else if (ig == "rk4") deck.particles.integrator = coollbm::particle_advection::Integrator::Rk4;
            else if (ig == "rk6") deck.particles.integrator = coollbm::particle_advection::Integrator::Rk6;
            else { error = "[particles]: unknown integrator '" + integ_str + "'"; return false; }
        }
        std::string seed_file_str;
        if (!read_string(*p, "seed_file", seed_file_str, error)) return false;
        if (!seed_file_str.empty()) deck.particles.particle_file = seed_file_str;
        double val = 0.0;
        bool present = false;
        if (!read_double(*p, "release_time", val, present, error)) return false;
        if (present) deck.particles.release_time_s = val;
        if (!read_double(*p, "release_interval", val, present, error)) return false;
        if (present) deck.particles.release_interval_s = val;
        std::array<double, 3> sp = {0.0, 0.0, 0.0};
        if (!read_vec3_double(*p, "automatic_spacing", sp, present, error)) return false;
        if (present) deck.particles.automatic_spacing_m = sp;
        if (!read_double(*p, "output_interval", val, present, error)) return false;
        if (present) deck.particles.output_interval_s = val;
        if (!read_double(*p, "lifetime", val, present, error)) return false;
        if (present) deck.particles.lifetime_s = val;
        std::uint64_t mp = deck.particles.max_particles;
        if (!read_u64(*p, "max_particles", mp, error)) return false;
        deck.particles.max_particles = mp;
    }

    // [[probes]]
    if (const TomlValue* pr = root.find("probes")) {
        if (!pr->is_array()) {
            error = "line " + std::to_string(pr->line) + ": probes must be an array of tables ([[probes]])";
            return false;
        }
        deck.probes.reserve(pr->array_val.size());
        for (std::size_t i = 0u; i < pr->array_val.size(); ++i) {
            ProbeSpec spec;
            if (!parse_probe_entry(pr->array_val[i], i, spec, error)) return false;
            deck.probes.push_back(std::move(spec));
        }
    }

    // [statistics]
    if (const TomlValue* st = root.find("statistics")) {
        if (!validate_allowed_keys(*st, "statistics", {
                "enabled", "start_step", "window_steps", "stride", "turbulence_fields"}, error)) return false;
        if (!read_bool(*st, "enabled", deck.statistics_enabled, error)) return false;
        if (!read_u64(*st, "start_step", deck.statistics_start_step, deck.has_statistics_start_step, error)) return false;
        if (!read_u64(*st, "window_steps", deck.statistics_window_steps, error)) return false;
        if (!read_u64(*st, "stride", deck.statistics_stride, error)) return false;
        if (deck.statistics_stride == 0u) {
            error = "[statistics]: stride must be >= 1";
            return false;
        }
        if (const TomlValue* tf = st->find("turbulence_fields")) {
            if (!tf->is_array()) {
                error = "[statistics]: turbulence_fields must be a string array";
                return false;
            }
            deck.statistics_turbulence.tke = false;
            deck.statistics_turbulence.ti = false;
            deck.statistics_turbulence.tls = false;
            for (const TomlValue& item : tf->array_val) {
                if (item.type != TomlValue::Type::String) {
                    error = "[statistics]: turbulence_fields elements must be strings";
                    return false;
                }
                const std::string s = to_lower(item.string_val);
                if (s == "tke") deck.statistics_turbulence.tke = true;
                else if (s == "ti") deck.statistics_turbulence.ti = true;
                else if (s == "tls") deck.statistics_turbulence.tls = true;
                else {
                    error = "[statistics]: unknown turbulence field '" + item.string_val + "'";
                    return false;
                }
            }
        }
    }

    // [output]
    if (const TomlValue* o = root.find("output")) {
        if (!validate_allowed_keys(*o, "output", {
                "directory", "prefix", "vtk", "vtkhdf", "netcdf", "raw_vtk",
                "unsteady_interval", "unsteady_start_step"}, error)) return false;
        if (!read_string(*o, "directory", deck.output_dir, error)) return false;
        if (!read_string(*o, "prefix", deck.output_prefix, error)) return false;
        if (!read_bool(*o, "vtk", deck.output_vtk, error)) return false;
        if (!read_bool(*o, "vtkhdf", deck.output_vtkhdf, error)) return false;
        if (!read_bool(*o, "netcdf", deck.output_netcdf, error)) return false;
        if (!read_bool(*o, "raw_vtk", deck.output_raw_vtk, error)) return false;
        if (!read_u64(*o, "unsteady_interval", deck.unsteady_interval, error)) return false;
        if (!read_u64(*o, "unsteady_start_step", deck.unsteady_start_step, error)) return false;
    }

    return resolve_and_validate(deck, error);
}

bool parse_coollbm_deck(const std::filesystem::path& deck_path,
                        CoolLBMDeck& deck,
                        std::string& error) {
    std::ifstream in(deck_path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        error = "could not open deck file '" + deck_path.string() + "'";
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::filesystem::path abs_path = std::filesystem::weakly_canonical(deck_path);
    if (!parse_coollbm_deck_text(ss.str(), abs_path.parent_path(), deck, error)) {
        return false;
    }
    deck.deck_path = abs_path;
    return true;
}

std::string format_coollbm_deck_dump(const CoolLBMDeck& deck) {
    std::ostringstream out;
    out << std::setprecision(12);
    out << "[case]\n";
    out << "name = " << deck.case_name << "\n";
    out << "output_dir = " << deck.output_dir << "\n";
    out << "output_prefix = " << deck.output_prefix << "\n\n";

    out << "[units]\n";
    out << "mode = " << unit_mode_name(deck.unit_mode) << "\n";
    out << "dx = " << deck.resolved_dx << "\n";
    out << "dt = " << deck.resolved_dt << "\n";
    out << "u_scale = " << deck.resolved_u_scale << "\n";
    out << "density = " << deck.density << "\n\n";

    out << "[domain]\n";
    out << "grid = [" << deck.resolved_grid[0] << ", " << deck.resolved_grid[1] << ", " << deck.resolved_grid[2] << "]\n";
    out << "origin = [" << deck.origin[0] << ", " << deck.origin[1] << ", " << deck.origin[2] << "]\n";
    out << "gpu_split = [" << deck.gpu_split[0] << ", " << deck.gpu_split[1] << ", " << deck.gpu_split[2] << "]\n\n";

    out << "[lattice]\n";
    out << "velocity_set = " << (deck.velocity_set == Momentum_Lattice::Q27 ? "D3Q27" : "D3Q19") << "\n";
    out << "ddf_storage = "
        << (deck.ddf_storage == DDF_Storage::FP16S ? "FP16S" : (deck.ddf_storage == DDF_Storage::FP16C ? "FP16C" : "FP32"))
        << "\n";
    out << "thermal_enabled = " << (deck.thermal_enabled ? "true" : "false") << "\n";
    out << "thermal_lattice = " << (deck.thermal_lattice == Temperature_Lattice::Q19 ? "D3Q19" : "D3Q7") << "\n\n";

    out << "[time]\n";
    out << "steps = " << deck.resolved_steps << "\n\n";

    out << "[physics]\n";
    out << "nu_lbm = " << deck.resolved_nu_lbm << "\n";
    out << "alpha_lbm = " << deck.resolved_alpha_lbm << "\n";
    out << "sgs_enabled = " << (deck.sgs.enabled ? "true" : "false") << "\n";
    out << "wall_model_enabled = " << (deck.wall_model.enabled ? "true" : "false") << "\n";
    out << "surface_ibm_enabled = " << (deck.surface_ibm.enabled ? "true" : "false") << "\n\n";

    out << "[boundaries]\n";
    for (int i = 0; i < 6; ++i) {
        out << face_name(static_cast<FaceId>(i)) << " = " << boundary_type_name(deck.faces[i].type) << "\n";
    }
    out << "geometries = " << deck.geometries.size() << "\n";
    out << "nesting_enabled = " << (deck.nesting_enabled ? "true" : "false") << "\n";
    out << "particles_enabled = " << (deck.particles.enabled ? "true" : "false") << "\n";
    out << "probes = " << deck.probes.size() << "\n";
    return out.str();
}

bool write_coollbm_deck_dump(const CoolLBMDeck& deck,
                             const std::filesystem::path& path,
                             std::string& error) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
        error = "could not open dump file '" + path.string() + "'";
        return false;
    }
    out << format_coollbm_deck_dump(deck);
    return out.good();
}

} // namespace coollbm::generic
