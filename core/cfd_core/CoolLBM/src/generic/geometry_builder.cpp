#include "geometry_builder.hpp"
#include "solver/solver.hpp"

#include <cmath>
#include <filesystem>
#include <vector>

namespace coollbm::generic {

namespace {

struct Tri {
    float3 a, b, c;
};

constexpr double kPi = 3.14159265358979323846;

void append_box_triangles(const float3& lo, const float3& hi, std::vector<Tri>& out) {
    const float3 v000(lo.x, lo.y, lo.z);
    const float3 v100(hi.x, lo.y, lo.z);
    const float3 v010(lo.x, hi.y, lo.z);
    const float3 v110(hi.x, hi.y, lo.z);
    const float3 v001(lo.x, lo.y, hi.z);
    const float3 v101(hi.x, lo.y, hi.z);
    const float3 v011(lo.x, hi.y, hi.z);
    const float3 v111(hi.x, hi.y, hi.z);

    // Outward-facing counter-clockwise winding
    // -z
    out.push_back({v000, v010, v110});
    out.push_back({v000, v110, v100});
    // +z
    out.push_back({v001, v101, v111});
    out.push_back({v001, v111, v011});
    // -y
    out.push_back({v000, v100, v101});
    out.push_back({v000, v101, v001});
    // +y
    out.push_back({v010, v011, v111});
    out.push_back({v010, v111, v110});
    // -x
    out.push_back({v000, v001, v011});
    out.push_back({v000, v011, v010});
    // +x
    out.push_back({v100, v110, v111});
    out.push_back({v100, v111, v101});
}

void append_sphere_triangles(const float3& center, const float radius,
                             const int slices, std::vector<Tri>& out) {
    const int n_lon = std::max(12, slices);
    const int n_lat = std::max(8, slices / 2);

    const auto point = [&](const int lat, const int lon) -> float3 {
        const double theta = kPi * static_cast<double>(lat) / static_cast<double>(n_lat);
        const double phi = 2.0 * kPi * static_cast<double>(lon % n_lon) / static_cast<double>(n_lon);
        const double st = std::sin(theta);
        const double ct = std::cos(theta);
        return float3(
            center.x + static_cast<float>(radius * st * std::cos(phi)),
            center.y + static_cast<float>(radius * st * std::sin(phi)),
            center.z + static_cast<float>(radius * ct));
    };

    const float3 north(center.x, center.y, center.z + radius);
    const float3 south(center.x, center.y, center.z - radius);

    // North pole cap
    for (int j = 0; j < n_lon; ++j) {
        out.push_back({north, point(1, j), point(1, j + 1)});
    }
    // Middle latitude bands
    for (int i = 1; i + 1 < n_lat; ++i) {
        for (int j = 0; j < n_lon; ++j) {
            const float3 p00 = point(i, j);
            const float3 p10 = point(i + 1, j);
            const float3 p11 = point(i + 1, j + 1);
            const float3 p01 = point(i, j + 1);
            out.push_back({p00, p10, p11});
            out.push_back({p00, p11, p01});
        }
    }
    // South pole cap
    for (int j = 0; j < n_lon; ++j) {
        out.push_back({south, point(n_lat - 1, j + 1), point(n_lat - 1, j)});
    }
}

void append_cylinder_triangles(const float3& center, const float radius,
                               const float height, const char axis,
                               const int slices, std::vector<Tri>& out) {
    const int n = std::max(12, slices);
    const float half_h = 0.5f * height;

    // Right-handed basis (u, v, w) where w is cylinder axis
    float3 u_vec(1.0f, 0.0f, 0.0f);
    float3 v_vec(0.0f, 1.0f, 0.0f);
    float3 w_vec(0.0f, 0.0f, 1.0f);
    if (axis == 'x') {
        u_vec = float3(0.0f, 1.0f, 0.0f);
        v_vec = float3(0.0f, 0.0f, 1.0f);
        w_vec = float3(1.0f, 0.0f, 0.0f);
    } else if (axis == 'y') {
        u_vec = float3(0.0f, 0.0f, 1.0f);
        v_vec = float3(1.0f, 0.0f, 0.0f);
        w_vec = float3(0.0f, 1.0f, 0.0f);
    }

    const float3 c_bot = center - half_h * w_vec;
    const float3 c_top = center + half_h * w_vec;

    const auto ring_pt = [&](const float3& c_end, const int j) -> float3 {
        const double phi = 2.0 * kPi * static_cast<double>(j % n) / static_cast<double>(n);
        const float ca = static_cast<float>(radius * std::cos(phi));
        const float sa = static_cast<float>(radius * std::sin(phi));
        return c_end + ca * u_vec + sa * v_vec;
    };

    for (int j = 0; j < n; ++j) {
        const float3 b0 = ring_pt(c_bot, j);
        const float3 b1 = ring_pt(c_bot, j + 1);
        const float3 t0 = ring_pt(c_top, j);
        const float3 t1 = ring_pt(c_top, j + 1);
        // Side wall (outward)
        out.push_back({b0, b1, t1});
        out.push_back({b0, t1, t0});
        // Top cap (+w)
        out.push_back({c_top, t0, t1});
        // Bottom cap (-w)
        out.push_back({c_bot, b1, b0});
    }
}

std::unique_ptr<Mesh> make_mesh_from_triangles(const std::vector<Tri>& tris, const float3& center) {
    auto mesh = std::make_unique<Mesh>(static_cast<uint>(tris.size()), center);
    for (std::size_t i = 0u; i < tris.size(); ++i) {
        mesh->p0[i] = tris[i].a;
        mesh->p1[i] = tris[i].b;
        mesh->p2[i] = tris[i].c;
    }
    mesh->find_bounds();
    return mesh;
}

std::unique_ptr<Mesh> merge_meshes(const std::vector<const Mesh*>& meshes) {
    std::uint64_t total = 0u;
    for (const Mesh* m : meshes) {
        if (m) total += m->triangle_number;
    }
    if (total == 0u) return nullptr;
    auto merged = std::make_unique<Mesh>(static_cast<uint>(total), float3(0.0f));
    uint offset = 0u;
    for (const Mesh* m : meshes) {
        if (!m) continue;
        for (uint i = 0u; i < m->triangle_number; ++i) {
            merged->p0[offset] = m->p0[i];
            merged->p1[offset] = m->p1[i];
            merged->p2[offset] = m->p2[i];
            ++offset;
        }
    }
    merged->find_bounds();
    merged->center = 0.5f * (merged->pmin + merged->pmax);
    return merged;
}

} // namespace

bool build_geometries(const CoolLBMDeck& deck,
                      BuiltGeometrySet& out,
                      std::string& error) {
    out = BuiltGeometrySet();
    if (deck.geometries.empty()) return true;

    bool any_explicit_ibm = false;
    for (const GeometrySpec& spec : deck.geometries) {
        if (spec.surface_ibm) {
            any_explicit_ibm = true;
            break;
        }
    }

    std::vector<const Mesh*> solid_meshes;
    std::vector<const Mesh*> ibm_meshes;

    for (std::size_t i = 0u; i < deck.geometries.size(); ++i) {
        const GeometrySpec& spec = deck.geometries[i];
        BuiltGeometryItem item;
        item.spec = &spec;
        item.cell_flag = (spec.flag == GeometryFlag::Equilibrium) ? CELL_EQUILIBRIUM : CELL_SOLID;
        item.use_surface_ibm = deck.surface_ibm.enabled &&
            (spec.surface_ibm || (!any_explicit_ibm && spec.flag == GeometryFlag::Solid));
        item.velocity_lu = float3(
            static_cast<float>(spec.velocity[0] * deck.resolved_u_scale),
            static_cast<float>(spec.velocity[1] * deck.resolved_u_scale),
            static_cast<float>(spec.velocity[2] * deck.resolved_u_scale));
        item.angular_velocity_lu = float3(
            static_cast<float>(spec.angular_velocity[0] * deck.resolved_dt),
            static_cast<float>(spec.angular_velocity[1] * deck.resolved_dt),
            static_cast<float>(spec.angular_velocity[2] * deck.resolved_dt));

        if (spec.kind == GeometryKind::Box) {
            const float3 lo = phys_to_lattice(spec.min_corner, deck.origin, deck.resolved_dx);
            const float3 hi = phys_to_lattice(spec.max_corner, deck.origin, deck.resolved_dx);
            item.center_lu = 0.5f * (lo + hi);
            std::vector<Tri> tris;
            tris.reserve(12u);
            append_box_triangles(lo, hi, tris);
            item.mesh_lu = make_mesh_from_triangles(tris, item.center_lu);
        } else if (spec.kind == GeometryKind::Sphere) {
            item.center_lu = phys_to_lattice(spec.center, deck.origin, deck.resolved_dx);
            const float r_lu = static_cast<float>(spec.radius / deck.resolved_dx);
            std::vector<Tri> tris;
            append_sphere_triangles(item.center_lu, r_lu, spec.tessellation, tris);
            item.mesh_lu = make_mesh_from_triangles(tris, item.center_lu);
        } else if (spec.kind == GeometryKind::Cylinder) {
            item.center_lu = phys_to_lattice(spec.center, deck.origin, deck.resolved_dx);
            const float r_lu = static_cast<float>(spec.radius / deck.resolved_dx);
            const float h_lu = static_cast<float>(spec.height / deck.resolved_dx);
            std::vector<Tri> tris;
            append_cylinder_triangles(item.center_lu, r_lu, h_lu, spec.axis, spec.tessellation, tris);
            item.mesh_lu = make_mesh_from_triangles(tris, item.center_lu);
        } else if (spec.kind == GeometryKind::Stl) {
            std::filesystem::path p(spec.file);
            if (p.is_relative() && !deck.base_dir.empty()) {
                p = deck.base_dir / p;
            }
            if (!std::filesystem::is_regular_file(p)) {
                error = "geometry[" + std::to_string(i) + "]: STL file not found: '" + p.string() + "'";
                return false;
            }
            const float total_scale = static_cast<float>(spec.scale / deck.resolved_dx);
            const float3 shift_lu(
                static_cast<float>((spec.translate[0] - deck.origin[0]) / deck.resolved_dx - 0.5),
                static_cast<float>((spec.translate[1] - deck.origin[1]) / deck.resolved_dx - 0.5),
                static_cast<float>((spec.translate[2] - deck.origin[2]) / deck.resolved_dx - 0.5));
            item.mesh_lu.reset(read_stl(p.string(), total_scale, float3x3(1.0f), shift_lu));
            item.center_lu = 0.5f * (item.mesh_lu->pmin + item.mesh_lu->pmax);
        }

        if (!item.mesh_lu || item.mesh_lu->triangle_number == 0u) {
            error = "geometry[" + std::to_string(i) + "]: produced an empty triangle mesh";
            return false;
        }
        out.items.push_back(std::move(item));
    }

    for (const BuiltGeometryItem& item : out.items) {
        if (item.cell_flag == CELL_SOLID) {
            solid_meshes.push_back(item.mesh_lu.get());
        }
        if (item.use_surface_ibm) {
            ibm_meshes.push_back(item.mesh_lu.get());
        }
    }
    out.combined_solid_mesh_lu = merge_meshes(solid_meshes);
    out.combined_ibm_mesh_lu = merge_meshes(ibm_meshes);
    return true;
}

void voxelize_geometries(coollbm::solver::Solver& solver,
                         const CoolLBMDeck& deck,
                         const BuiltGeometrySet& geometries) {
    for (const BuiltGeometryItem& item : geometries.items) {
        if (!item.mesh_lu) continue;
        // Snapshot flags before voxelizing if this geometry sets a fixed temperature
        std::vector<uchar> prior_flags;
        const bool apply_temp = deck.thermal_enabled && item.spec && item.spec->temperature.has_value();
        if (apply_temp) {
            const ulong n = solver.grid().cells();
            prior_flags.resize(static_cast<std::size_t>(n));
            for (ulong k = 0u; k < n; ++k) prior_flags[static_cast<std::size_t>(k)] = solver.flags()[k];
        }

        solver.voxelize(*item.mesh_lu, item.cell_flag, item.center_lu,
                        item.velocity_lu, item.angular_velocity_lu);

        if (apply_temp) {
            const float t_lbm = (deck.unit_mode == UnitMode::SI)
                ? units.T(static_cast<float>(*item.spec->temperature))
                : static_cast<float>(*item.spec->temperature);
            const ulong n = solver.grid().cells();
            for (ulong k = 0u; k < n; ++k) {
                const uchar f = solver.flags()[k];
                if ((f & item.cell_flag) != 0u && (prior_flags[static_cast<std::size_t>(k)] & item.cell_flag) == 0u) {
                    solver.flags()[k] = static_cast<uchar>(f | CELL_THERMAL);
                    solver.temperature()[k] = t_lbm;
                }
            }
        }
    }
}

} // namespace coollbm::generic
