#include "surface_ibm_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace luw::surface_ibm {
namespace {

struct Vec3d { double x = 0.0, y = 0.0, z = 0.0; };
Vec3d operator+(const Vec3d& a, const Vec3d& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3d operator-(const Vec3d& a, const Vec3d& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3d operator*(const Vec3d& v, double s) { return {v.x * s, v.y * s, v.z * s}; }
Vec3d operator/(const Vec3d& v, double s) { return {v.x / s, v.y / s, v.z / s}; }
double dot_v(const Vec3d& a, const Vec3d& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3d cross_v(const Vec3d& a, const Vec3d& b) {
	return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double norm_sq(const Vec3d& v) { return dot_v(v, v); }
double norm_v(const Vec3d& v) { return std::sqrt(norm_sq(v)); }
Vec3d normalized_v(const Vec3d& v) { const double l = norm_v(v); return l > 0.0 ? v / l : Vec3d{}; }
bool finite_v(const Vec3d& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
Vec3d to_vec3d(const float3& v) { return {(double)v.x, (double)v.y, (double)v.z}; }
float3 to_float3(const Vec3d& v) { return float3((float)v.x, (float)v.y, (float)v.z); }
double component(const Vec3d& v, int axis) { return axis == 0 ? v.x : axis == 1 ? v.y : v.z; }

struct VertexKey {
	std::uint32_t x = 0, y = 0, z = 0;
	bool operator==(const VertexKey& o) const { return x == o.x && y == o.y && z == o.z; }
	bool operator<(const VertexKey& o) const {
		if(x != o.x) return x < o.x;
		if(y != o.y) return y < o.y;
		return z < o.z;
	}
};

std::uint32_t float_bits(float v) {
	if(v == 0.0f) return 0u;
	std::uint32_t b = 0u;
	std::memcpy(&b, &v, sizeof(b));
	return b;
}
VertexKey vertex_key(const float3& v) { return {float_bits(v.x), float_bits(v.y), float_bits(v.z)}; }
std::size_t hash_combine(std::size_t seed, std::uint32_t val) {
	return seed ^ (static_cast<std::size_t>(val) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U));
}
struct VertexKeyHash {
	std::size_t operator()(const VertexKey& k) const {
		std::size_t s = 0;
		s = hash_combine(s, k.x); s = hash_combine(s, k.y); return hash_combine(s, k.z);
	}
};

struct EdgeKey {
	VertexKey a, b;
	bool operator==(const EdgeKey& o) const { return a == o.a && b == o.b; }
};
EdgeKey edge_key(VertexKey a, VertexKey b) { if(b < a) std::swap(a, b); return {a, b}; }
struct EdgeKeyHash {
	std::size_t operator()(const EdgeKey& k) const {
		std::size_t s = VertexKeyHash{}(k.a);
		s = hash_combine(s, k.b.x); s = hash_combine(s, k.b.y); return hash_combine(s, k.b.z);
	}
};

struct TriangleKey {
	std::array<VertexKey, 3> vertices;
	bool operator==(const TriangleKey& o) const { return vertices == o.vertices; }
};
TriangleKey triangle_key(const float3& a, const float3& b, const float3& c) {
	TriangleKey k{{vertex_key(a), vertex_key(b), vertex_key(c)}};
	std::sort(k.vertices.begin(), k.vertices.end());
	return k;
}
struct TriangleKeyHash {
	std::size_t operator()(const TriangleKey& k) const {
		std::size_t s = 0;
		for(const VertexKey& v : k.vertices) {
			s = hash_combine(s, v.x); s = hash_combine(s, v.y); s = hash_combine(s, v.z);
		}
		return s;
	}
};

struct Triangle {
	Vec3d a, b, c, normal;
	double area = 0.0, max_edge = 0.0;
	std::uint32_t source = 0, component = 0;
	std::array<VertexKey, 3> vertex_keys;
};

struct DisjointSet {
	explicit DisjointSet(std::size_t size) : parent(size), rank(size, 0) {
		std::iota(parent.begin(), parent.end(), std::size_t{0});
	}
	std::size_t find(std::size_t v) {
		while(parent[v] != v) { parent[v] = parent[parent[v]]; v = parent[v]; }
		return v;
	}
	void unite(std::size_t a, std::size_t b) {
		a = find(a); b = find(b);
		if(a == b) return;
		if(rank[a] < rank[b]) std::swap(a, b);
		parent[b] = a;
		if(rank[a] == rank[b]) ++rank[a];
	}
	std::vector<std::size_t> parent;
	std::vector<unsigned char> rank;
};

struct EdgeRecord { std::size_t first_triangle = 0, count = 0; };

struct Aabb {
	Vec3d lo{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
	Vec3d hi{-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
};
void grow(Aabb& box, const Vec3d& v) {
	box.lo.x = std::min(box.lo.x, v.x); box.lo.y = std::min(box.lo.y, v.y); box.lo.z = std::min(box.lo.z, v.z);
	box.hi.x = std::max(box.hi.x, v.x); box.hi.y = std::max(box.hi.y, v.y); box.hi.z = std::max(box.hi.z, v.z);
}
void grow(Aabb& box, const Aabb& o) { grow(box, o.lo); grow(box, o.hi); }
Aabb triangle_bounds(const Triangle& t) { Aabb b; grow(b, t.a); grow(b, t.b); grow(b, t.c); return b; }
Vec3d triangle_centroid(const Triangle& t) { return (t.a + t.b + t.c) / 3.0; }

bool ray_intersects_box(const Vec3d& origin, const Vec3d& dir, const Aabb& box) {
	double t_min = 0.0, t_max = std::numeric_limits<double>::infinity();
	for(int axis = 0; axis < 3; ++axis) {
		const double o = component(origin, axis), d = component(dir, axis);
		const double lo = component(box.lo, axis), hi = component(box.hi, axis);
		if(std::abs(d) < 1.0e-18) {
			if(o < lo || o > hi) return false;
			continue;
		}
		double a = (lo - o) / d, b = (hi - o) / d;
		if(a > b) std::swap(a, b);
		t_min = std::max(t_min, a);
		t_max = std::min(t_max, b);
		if(t_max < t_min) return false;
	}
	return t_max > 0.0;
}

bool ray_intersects_triangle(const Vec3d& origin, const Vec3d& dir, const Triangle& tri, double& distance) {
	const Vec3d e1 = tri.b - tri.a, e2 = tri.c - tri.a;
	const Vec3d p = cross_v(dir, e2);
	const double det = dot_v(e1, p);
	const double scale = std::max(1.0, tri.max_edge * tri.max_edge);
	if(std::abs(det) <= 1.0e-14 * scale) return false;
	const double inv = 1.0 / det;
	const Vec3d t = origin - tri.a;
	const double u = dot_v(t, p) * inv;
	constexpr double eps = 2.0e-12;
	if(u < -eps || u > 1.0 + eps) return false;
	const Vec3d q = cross_v(t, e1);
	const double v = dot_v(dir, q) * inv;
	if(v < -eps || u + v > 1.0 + eps) return false;
	const double hit = dot_v(e2, q) * inv;
	if(hit <= 1.0e-12) return false;
	distance = hit;
	return true;
}

struct BvhNode {
	Aabb bounds;
	std::uint32_t left = 0, right = 0;
	std::size_t begin = 0, count = 0;
};

class TriangleBvh {
public:
	TriangleBvh(const std::vector<Triangle>& triangles, const std::vector<bool>& watertight) : triangles_(triangles) {
		order_.reserve(triangles.size());
		for(std::size_t i = 0; i < triangles.size(); ++i) {
			if(watertight[triangles[i].component]) order_.push_back(i);
		}
		if(!order_.empty()) {
			nodes_.reserve(order_.size() * 2);
			build(0, order_.size());
		}
	}
	bool empty() const { return nodes_.empty(); }
	bool inside_union(const Vec3d& pt) const {
		if(empty()) return false;
		static const std::array<Vec3d, 3> dirs = {
			normalized_v(Vec3d{1.0, 0.347134, 0.159731}),
			normalized_v(Vec3d{0.173271, 1.0, 0.419117}),
			normalized_v(Vec3d{0.293113, 0.211731, 1.0}),
		};
		unsigned votes = 0;
		for(const Vec3d& d : dirs) { if(inside_union_single_ray(pt, d)) ++votes; }
		return votes >= 2;
	}
private:
	struct Hit { std::uint32_t component = 0; double distance = 0.0; };
	std::uint32_t build(std::size_t begin, std::size_t end) {
		const std::uint32_t ni = static_cast<std::uint32_t>(nodes_.size());
		nodes_.push_back({});
		BvhNode node;
		Aabb cb;
		for(std::size_t i = begin; i < end; ++i) {
			const Triangle& t = triangles_[order_[i]];
			grow(node.bounds, triangle_bounds(t));
			grow(cb, triangle_centroid(t));
		}
		const std::size_t count = end - begin;
		if(count <= 8) {
			node.begin = begin; node.count = count; nodes_[ni] = node; return ni;
		}
		const Vec3d ext = cb.hi - cb.lo;
		int axis = 0;
		if(ext.y > ext.x) axis = 1;
		if(component(ext, 2) > component(ext, axis)) axis = 2;
		const std::size_t mid = begin + count / 2;
		std::nth_element(order_.begin() + (std::ptrdiff_t)begin,
		                 order_.begin() + (std::ptrdiff_t)mid,
		                 order_.begin() + (std::ptrdiff_t)end,
		                 [&](std::size_t l, std::size_t r) {
			                 const double a = component(triangle_centroid(triangles_[l]), axis);
			                 const double b = component(triangle_centroid(triangles_[r]), axis);
			                 return a == b ? l < r : a < b;
		                 });
		node.left = build(begin, mid);
		node.right = build(mid, end);
		nodes_[ni] = node;
		return ni;
	}
	bool inside_union_single_ray(const Vec3d& pt, const Vec3d& dir) const {
		hits_.clear(); stack_.clear(); stack_.push_back(0);
		while(!stack_.empty()) {
			const std::uint32_t idx = stack_.back(); stack_.pop_back();
			const BvhNode& node = nodes_[idx];
			if(!ray_intersects_box(pt, dir, node.bounds)) continue;
			if(node.count != 0) {
				for(std::size_t i = node.begin; i < node.begin + node.count; ++i) {
					const Triangle& tri = triangles_[order_[i]];
					double dist = 0.0;
					if(ray_intersects_triangle(pt, dir, tri, dist)) hits_.push_back({tri.component, dist});
				}
			} else {
				stack_.push_back(node.left); stack_.push_back(node.right);
			}
		}
		std::sort(hits_.begin(), hits_.end(), [](const Hit& a, const Hit& b) {
			if(a.component != b.component) return a.component < b.component;
			return a.distance < b.distance;
		});
		std::size_t begin = 0;
		while(begin < hits_.size()) {
			const std::uint32_t comp = hits_[begin].component;
			unsigned char parity = 0;
			double prev = -std::numeric_limits<double>::infinity();
			std::size_t end = begin;
			while(end < hits_.size() && hits_[end].component == comp) {
				const double tol = 1.0e-9 * std::max(1.0, std::abs(hits_[end].distance));
				if(std::abs(hits_[end].distance - prev) > tol) {
					parity ^= 1U;
					prev = hits_[end].distance;
				}
				++end;
			}
			if(parity != 0) return true;
			begin = end;
		}
		return false;
	}
	const std::vector<Triangle>& triangles_;
	std::vector<std::size_t> order_;
	std::vector<BvhNode> nodes_;
	mutable std::vector<Hit> hits_;
	mutable std::vector<std::uint32_t> stack_;
};

struct ProjectedVertex { Vec3d position; double u = 0.0, v = 0.0; };
struct PolygonPatch { std::array<ProjectedVertex, 8> vertices{}; std::size_t size = 0; };

double projected_component(const ProjectedVertex& v, std::size_t axis) { return axis == 0 ? v.u : v.v; }
bool same_projected_vertex(const ProjectedVertex& a, const ProjectedVertex& b) {
	return a.u == b.u && a.v == b.v && a.position.x == b.position.x && a.position.y == b.position.y && a.position.z == b.position.z;
}
bool append_polygon_vertex(PolygonPatch& poly, const ProjectedVertex& v, std::string& error) {
	if(poly.size != 0 && same_projected_vertex(poly.vertices[poly.size - 1], v)) return true;
	if(poly.size >= poly.vertices.size()) { error = "surface-IBM adaptive subdivision polygon overflow"; return false; }
	poly.vertices[poly.size++] = v;
	return true;
}
void remove_closing_duplicate(PolygonPatch& poly) {
	if(poly.size > 1 && same_projected_vertex(poly.vertices[0], poly.vertices[poly.size - 1])) --poly.size;
}
void remove_near_duplicate_vertices(PolygonPatch& poly) {
	if(poly.size < 2) return;
	double min_u = poly.vertices[0].u, max_u = min_u, min_v = poly.vertices[0].v, max_v = min_v;
	for(std::size_t i = 1; i < poly.size; ++i) {
		min_u = std::min(min_u, poly.vertices[i].u); max_u = std::max(max_u, poly.vertices[i].u);
		min_v = std::min(min_v, poly.vertices[i].v); max_v = std::max(max_v, poly.vertices[i].v);
	}
	const double tol = 128.0 * std::numeric_limits<double>::epsilon() * std::max(max_u - min_u, max_v - min_v);
	if(!(tol > 0.0)) return;
	bool changed = true;
	while(changed && poly.size >= 2) {
		changed = false;
		for(std::size_t i = 0; i < poly.size; ++i) {
			const std::size_t next = (i + 1) % poly.size;
			if(std::abs(poly.vertices[i].u - poly.vertices[next].u) > tol ||
			   std::abs(poly.vertices[i].v - poly.vertices[next].v) > tol) continue;
			const std::size_t rem = next == 0 ? i : next;
			for(std::size_t j = rem + 1; j < poly.size; ++j) poly.vertices[j - 1] = poly.vertices[j];
			--poly.size; changed = true; break;
		}
	}
}
void remove_redundant_vertices(PolygonPatch& poly) {
	bool changed = true;
	while(changed && poly.size >= 3) {
		changed = false;
		for(std::size_t i = 0; i < poly.size; ++i) {
			const ProjectedVertex& prev = poly.vertices[(i + poly.size - 1) % poly.size];
			const ProjectedVertex& curr = poly.vertices[i];
			const ProjectedVertex& next = poly.vertices[(i + 1) % poly.size];
			const double first = (curr.u - prev.u) * (next.v - curr.v);
			const double second = (curr.v - prev.v) * (next.u - curr.u);
			const double scale = std::abs(first) + std::abs(second);
			if(scale != 0.0 && std::abs(first - second) > 64.0 * std::numeric_limits<double>::epsilon() * scale) continue;
			for(std::size_t j = i + 1; j < poly.size; ++j) poly.vertices[j - 1] = poly.vertices[j];
			--poly.size; changed = true; break;
		}
	}
}
ProjectedVertex interpolate_to_cut(const ProjectedVertex& a, const ProjectedVertex& b, std::size_t axis, double cut) {
	const double ac = projected_component(a, axis), bc = projected_component(b, axis);
	const double f = (cut - ac) / (bc - ac);
	ProjectedVertex r;
	r.position = a.position + (b.position - a.position) * f;
	r.u = a.u + (b.u - a.u) * f;
	r.v = a.v + (b.v - a.v) * f;
	if(axis == 0) r.u = cut; else r.v = cut;
	return r;
}
bool clip_polygon(const PolygonPatch& in, std::size_t axis, double cut, bool keep_lower, PolygonPatch& out, std::string& error) {
	out.size = 0;
	if(in.size == 0) return true;
	ProjectedVertex prev = in.vertices[in.size - 1];
	bool prev_in = keep_lower ? projected_component(prev, axis) <= cut : projected_component(prev, axis) >= cut;
	for(std::size_t i = 0; i < in.size; ++i) {
		const ProjectedVertex curr = in.vertices[i];
		const bool curr_in = keep_lower ? projected_component(curr, axis) <= cut : projected_component(curr, axis) >= cut;
		if(curr_in != prev_in && !append_polygon_vertex(out, interpolate_to_cut(prev, curr, axis, cut), error)) return false;
		if(curr_in && !append_polygon_vertex(out, curr, error)) return false;
		prev = curr; prev_in = curr_in;
	}
	remove_closing_duplicate(out);
	remove_near_duplicate_vertices(out);
	remove_redundant_vertices(out);
	return true;
}
double polygon_diameter_squared(const PolygonPatch& poly) {
	double d2 = 0.0;
	for(std::size_t i = 0; i < poly.size; ++i)
		for(std::size_t j = i + 1; j < poly.size; ++j)
			d2 = std::max(d2, norm_sq(poly.vertices[j].position - poly.vertices[i].position));
	return d2;
}
double classification_offset(const Vec3d& a, const Vec3d& b, const Vec3d& c, double spacing) {
	const double longest = std::max({norm_v(b - a), norm_v(c - b), norm_v(a - c)});
	const double twice_area = norm_v(cross_v(b - a, c - a));
	const double altitude = longest > 0.0 ? twice_area / longest : 0.0;
	return std::max(longest * 1.0e-10, std::min(spacing * 1.0e-3, altitude * 2.5e-2));
}

struct TriangleStatus { bool retained = false, internal = false, ambiguous = false; };

bool append_patch(const Triangle& source, const Vec3d& a, const Vec3d& b, const Vec3d& c,
                  bool component_watertight, const TriangleBvh* bvh, const Config& config,
                  std::vector<Marker>& markers, GeometryReport& report, TriangleStatus& status, std::string& error) {
	const Vec3d cp = cross_v(b - a, c - a);
	const double twice_area = norm_v(cp);
	if(!(twice_area > 0.0) || !std::isfinite(twice_area)) {
		status.ambiguous = true; ++report.ambiguous_patches;
		if(config.strict_geometry) { error = "surface-IBM subdivision produced a degenerate patch"; return false; }
		return true;
	}
	Vec3d outward = cp / twice_area;
	const Vec3d centroid = (a + b + c) / 3.0;
	bool keep = true;
	if(config.geometry_policy == GeometryPolicy::ExteriorUnion) {
		if(!component_watertight || bvh == nullptr || bvh->empty()) {
			status.ambiguous = true; ++report.ambiguous_patches;
			if(config.strict_geometry) { error = "surface-IBM exterior classification requires watertight geometry"; return false; }
		} else {
			const double offset = classification_offset(a, b, c, config.marker_spacing_lu);
			const bool minus_in = bvh->inside_union(centroid - outward * offset);
			const bool plus_in = bvh->inside_union(centroid + outward * offset);
			if(minus_in != plus_in) {
				if(plus_in) outward = outward * -1.0;
			} else if(minus_in) {
				keep = false; status.internal = true; ++report.internal_patches;
			} else {
				status.ambiguous = true; ++report.ambiguous_patches;
				if(config.strict_geometry) {
					std::ostringstream msg;
					msg.precision(17);
					msg << "surface-IBM exterior classification was ambiguous at source triangle " << source.source;
					error = msg.str();
					return false;
				}
			}
		}
	}
	if(!keep) return true;
	if(markers.size() >= config.max_markers) {
		error = "surface-IBM marker count exceeds culbm_surface_ibm_max_markers";
		return false;
	}
	const Vec3d pos = centroid - outward * static_cast<double>(config.retraction_lu);
	if(!finite_v(pos)) { error = "surface-IBM marker position overflow"; return false; }
	Marker m;
	m.position_lu = to_float3(pos);
	m.wall_velocity_lu = float3(0.0f);
	m.normal = to_float3(outward);
	m.area_lu2 = static_cast<float>(0.5 * twice_area);
	m.body_id = 0;
	m.source_triangle = source.source;
	m.global_id = static_cast<std::uint64_t>(markers.size());
	markers.push_back(m);
	status.retained = true;
	report.marker_area_lu2 += 0.5 * twice_area;
	report.retained_area_lu2 += 0.5 * twice_area;
	return true;
}

bool append_subdivided_triangle(const Triangle& source, bool component_watertight, const TriangleBvh* bvh,
                                const Config& config, std::vector<Marker>& markers, GeometryReport& report,
                                TriangleStatus& status, std::uint64_t& candidate_patch_count,
                                std::vector<PolygonPatch>& stack, std::string& error) {
	const double spacing = static_cast<double>(config.marker_spacing_lu);
	const double spacing_sq = spacing * spacing;
	const std::array<Vec3d, 3> ev = {source.b - source.a, source.c - source.b, source.a - source.c};
	const std::array<double, 3> esq = {norm_sq(ev[0]), norm_sq(ev[1]), norm_sq(ev[2])};
	std::size_t ref_edge = 0;
	if(esq[1] > esq[ref_edge]) ref_edge = 1;
	if(esq[2] > esq[ref_edge]) ref_edge = 2;
	const double altitude = 2.0 * source.area / source.max_edge;
	if(!(altitude < 0.25 * source.max_edge)) {
		const double ratio = source.max_edge / spacing;
		if(!std::isfinite(ratio) || ratio > (double)std::numeric_limits<std::uint32_t>::max()) {
			error = "surface-IBM triangle subdivision count overflow";
			return false;
		}
		const std::uint64_t div = std::max<std::uint64_t>(1, (std::uint64_t)std::ceil(ratio));
		if(div > config.max_markers / div) {
			error = "one surface triangle exceeds culbm_surface_ibm_max_markers after subdivision";
			return false;
		}
		const std::uint64_t emitted = div * div;
		if(emitted > config.max_markers - candidate_patch_count) {
			error = "surface-IBM candidate patch count exceeds culbm_surface_ibm_max_markers";
			return false;
		}
		candidate_patch_count += emitted;
		const double inv = 1.0 / (double)div;
		const auto pt = [&](std::uint64_t i, std::uint64_t j) {
			return source.a + (source.b - source.a) * ((double)i * inv) + (source.c - source.a) * ((double)j * inv);
		};
		for(std::uint64_t i = 0; i < div; ++i) {
			const std::uint64_t rc = div - i;
			for(std::uint64_t j = 0; j < rc; ++j) {
				const Vec3d a = pt(i, j), b = pt(i + 1, j), c = pt(i, j + 1);
				if(!append_patch(source, a, b, c, component_watertight, bvh, config, markers, report, status, error)) return false;
				if(j + 1 < rc) {
					const Vec3d d = pt(i + 1, j + 1);
					if(!append_patch(source, b, d, c, component_watertight, bvh, config, markers, report, status, error)) return false;
				}
			}
		}
		return true;
	}

	PolygonPatch root;
	const Vec3d origin = ref_edge == 0 ? source.a : (ref_edge == 1 ? source.b : source.c);
	const Vec3d u_axis = normalized_v(ev[ref_edge]);
	const Vec3d v_axis = cross_v(source.normal, u_axis);
	const std::array<Vec3d, 3> verts = {source.a, source.b, source.c};
	for(std::size_t i = 0; i < 3; ++i) {
		const Vec3d rel = verts[i] - origin;
		root.vertices[i] = {verts[i], dot_v(rel, u_axis), dot_v(rel, v_axis)};
	}
	root.size = 3;
	stack.clear();
	stack.push_back(root);
	while(!stack.empty()) {
		const PolygonPatch poly = stack.back(); stack.pop_back();
		if(poly.size < 3) { error = "surface-IBM adaptive subdivision produced a degenerate polygon"; return false; }
		if(polygon_diameter_squared(poly) <= spacing_sq) {
			const std::uint64_t emitted = static_cast<std::uint64_t>(poly.size - 2);
			if(emitted > config.max_markers - candidate_patch_count) {
				error = "surface-IBM candidate patch count exceeds culbm_surface_ibm_max_markers";
				return false;
			}
			candidate_patch_count += emitted;
			for(std::size_t i = 1; i + 1 < poly.size; ++i) {
				const Vec3d& a = poly.vertices[0].position;
				const Vec3d& b = poly.vertices[i].position;
				const Vec3d& c = poly.vertices[i + 1].position;
				if(std::max({norm_sq(b - a), norm_sq(c - b), norm_sq(a - c)}) > spacing_sq) {
					error = "surface-IBM adaptive subdivision violated marker spacing";
					return false;
				}
				if(!append_patch(source, a, b, c, component_watertight, bvh, config, markers, report, status, error)) return false;
			}
			continue;
		}
		double lo[2] = {projected_component(poly.vertices[0], 0), projected_component(poly.vertices[0], 1)};
		double hi[2] = {lo[0], lo[1]};
		for(std::size_t i = 1; i < poly.size; ++i) {
			for(std::size_t ax = 0; ax < 2; ++ax) {
				const double c = projected_component(poly.vertices[i], ax);
				lo[ax] = std::min(lo[ax], c); hi[ax] = std::max(hi[ax], c);
			}
		}
		const std::size_t split_axis = (hi[1] - lo[1]) > (hi[0] - lo[0]) ? 1 : 0;
		const double cut = lo[split_axis] + (hi[split_axis] - lo[split_axis]) * 0.5;
		if(!std::isfinite(cut) || cut == lo[split_axis] || cut == hi[split_axis]) {
			error = "surface-IBM adaptive subdivision exhausted coordinate precision";
			return false;
		}
		PolygonPatch lower, upper;
		if(!clip_polygon(poly, split_axis, cut, true, lower, error) ||
		   !clip_polygon(poly, split_axis, cut, false, upper, error)) return false;
		if(lower.size < 3 || upper.size < 3) {
			error = "surface-IBM adaptive subdivision produced an empty child polygon";
			return false;
		}
		stack.push_back(upper);
		stack.push_back(lower);
	}
	return true;
}

void add_warning_once(GeometryReport& report, const std::string& w) {
	if(std::find(report.warnings.begin(), report.warnings.end(), w) == report.warnings.end()) report.warnings.push_back(w);
}

bool build_impl(const Mesh& mesh, const Config& config, std::vector<Marker>& markers,
                GeometryReport& report, std::string& error, const GeometrySlab* slab) {
	markers.clear();
	report = GeometryReport{};
	error.clear();
	if(!validate_config(config, error)) return false;
	if(slab && !(std::isfinite(slab->lower_z_lu) && std::isfinite(slab->upper_z_lu) && slab->lower_z_lu < slab->upper_z_lu)) {
		error = "surface-IBM quadrature slab is invalid";
		return false;
	}
	report.input_triangles = static_cast<std::size_t>(mesh.triangle_number);
	if(mesh.triangle_number == 0) { error = "surface-IBM geometry contains no triangles"; return false; }
	if(mesh.p0 == nullptr || mesh.p1 == nullptr || mesh.p2 == nullptr) { error = "surface-IBM geometry has null triangle storage"; return false; }

	std::vector<Triangle> triangles;
	triangles.reserve(mesh.triangle_number);
	std::vector<bool> cancelled;
	cancelled.reserve(mesh.triangle_number);
	std::unordered_map<TriangleKey, std::size_t, TriangleKeyHash> unique_tris;
	unique_tris.reserve((std::size_t)mesh.triangle_number * 2U);

	for(std::uint32_t src = 0; src < mesh.triangle_number; ++src) {
		const float3& af = mesh.p0[src], &bf = mesh.p1[src], &cf = mesh.p2[src];
		const Vec3d a = to_vec3d(af), b = to_vec3d(bf), c = to_vec3d(cf);
		if(!finite_v(a) || !finite_v(b) || !finite_v(c)) {
			++report.degenerate_triangles;
			if(config.strict_geometry) { error = "surface-IBM geometry contains non-finite vertices"; return false; }
			continue;
		}
		const double longest = std::max({norm_v(b - a), norm_v(c - b), norm_v(a - c)});
		const Vec3d cp = cross_v(b - a, c - a);
		const double twice_area = norm_v(cp);
		const double deg_thresh = std::max(1.0e-24, longest * longest * 1.0e-12);
		if(!(longest > 0.0) || !std::isfinite(twice_area) || twice_area <= deg_thresh) {
			++report.degenerate_triangles;
			if(config.strict_geometry) { error = "surface-IBM geometry contains degenerate triangles"; return false; }
			continue;
		}
		report.input_area_lu2 += 0.5 * twice_area;
		const TriangleKey key = triangle_key(af, bf, cf);
		const auto dup = unique_tris.find(key);
		if(dup != unique_tris.end()) {
			++report.duplicate_triangles;
			const Vec3d normal = cp / twice_area;
			if(config.geometry_policy == GeometryPolicy::ExteriorUnion &&
			   dot_v(triangles[dup->second].normal, normal) < -0.999999) {
				cancelled[dup->second] = true;
				unique_tris.erase(dup);
				++report.coincident_union_pairs;
			}
			continue;
		}
		Triangle tri;
		tri.a = a; tri.b = b; tri.c = c;
		tri.normal = cp / twice_area;
		tri.area = 0.5 * twice_area;
		tri.max_edge = longest;
		tri.source = src;
		tri.vertex_keys = {vertex_key(af), vertex_key(bf), vertex_key(cf)};
		unique_tris.emplace(key, triangles.size());
		triangles.push_back(tri);
		cancelled.push_back(false);
	}
	if(std::find(cancelled.begin(), cancelled.end(), true) != cancelled.end()) {
		std::vector<Triangle> keep;
		keep.reserve(triangles.size());
		for(std::size_t i = 0; i < triangles.size(); ++i) if(!cancelled[i]) keep.push_back(std::move(triangles[i]));
		triangles = std::move(keep);
	}
	report.valid_triangles = triangles.size();
	for(const Triangle& t : triangles) report.valid_area_lu2 += t.area;
	if(report.degenerate_triangles != 0) add_warning_once(report, "degenerate or non-finite triangles were skipped");
	if(report.duplicate_triangles != 0) {
		add_warning_once(report, config.geometry_policy == GeometryPolicy::ExteriorUnion
			? "exact duplicates were collapsed and opposite-winding coincident union faces were cancelled"
			: "exact duplicate triangles were collapsed");
		if(config.strict_geometry && report.duplicate_triangles != report.coincident_union_pairs) {
			error = "surface-IBM strict geometry rejects exact duplicate triangles";
			return false;
		}
	}
	if(triangles.empty()) { error = "surface-IBM geometry contains no usable triangles"; return false; }

	DisjointSet sets(triangles.size());
	std::unordered_map<EdgeKey, EdgeRecord, EdgeKeyHash> edges;
	edges.reserve(triangles.size() * 2U);
	for(std::size_t ti = 0; ti < triangles.size(); ++ti) {
		const auto& k = triangles[ti].vertex_keys;
		for(const EdgeKey& ek : {edge_key(k[0], k[1]), edge_key(k[1], k[2]), edge_key(k[2], k[0])}) {
			auto ins = edges.emplace(ek, EdgeRecord{ti, 1});
			if(!ins.second) { sets.unite(ins.first->second.first_triangle, ti); ++ins.first->second.count; }
		}
	}
	std::unordered_map<std::size_t, std::uint32_t> comp_ids;
	comp_ids.reserve(triangles.size());
	for(std::size_t i = 0; i < triangles.size(); ++i) {
		auto ins = comp_ids.emplace(sets.find(i), static_cast<std::uint32_t>(comp_ids.size()));
		triangles[i].component = ins.first->second;
	}
	report.connected_components = comp_ids.size();
	if(comp_ids.size() > std::numeric_limits<std::uint32_t>::max()) { error = "surface-IBM connected-component count overflow"; return false; }

	std::vector<bool> comp_open(comp_ids.size(), false), comp_nonman(comp_ids.size(), false);
	for(const auto& e : edges) {
		const std::uint32_t cid = triangles[e.second.first_triangle].component;
		if(e.second.count == 1) { ++report.open_edges; comp_open[cid] = true; }
		else if(e.second.count > 2) { ++report.nonmanifold_edges; comp_nonman[cid] = true; }
	}
	std::vector<bool> watertight(comp_ids.size(), true);
	for(std::size_t i = 0; i < comp_ids.size(); ++i) {
		watertight[i] = !comp_open[i] && !comp_nonman[i];
		if(watertight[i]) ++report.watertight_components;
	}
	if(report.open_edges != 0) add_warning_once(report, config.geometry_policy == GeometryPolicy::ExteriorUnion
		? "open surface components are incompatible with exterior_union" : "open surface components are retained by all_triangles");
	if(report.nonmanifold_edges != 0) add_warning_once(report, config.geometry_policy == GeometryPolicy::ExteriorUnion
		? "non-manifold components are incompatible with exterior_union" : "non-manifold components are retained by all_triangles");
	if(config.strict_geometry && (report.open_edges != 0 || report.nonmanifold_edges != 0)) {
		std::ostringstream msg;
		msg << "surface-IBM strict geometry rejected " << report.open_edges << " open edges and " << report.nonmanifold_edges << " non-manifold edges";
		error = msg.str();
		return false;
	}
	if(config.geometry_policy == GeometryPolicy::ExteriorUnion && (report.open_edges != 0 || report.nonmanifold_edges != 0)) {
		std::ostringstream msg;
		msg << "surface-IBM exterior_union requires watertight manifold components; found "
		    << report.open_edges << " open edges and " << report.nonmanifold_edges << " non-manifold edges";
		error = msg.str();
		return false;
	}
	if(triangles.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) / 2U) {
		error = "surface-IBM triangle BVH index range overflow";
		return false;
	}

	TriangleBvh bvh(triangles, watertight);
	const TriangleBvh* classifier = config.geometry_policy == GeometryPolicy::ExteriorUnion ? &bvh : nullptr;
	std::vector<TriangleStatus> statuses(triangles.size());
	std::vector<PolygonPatch> stack;
	stack.reserve(64);
	std::uint64_t candidate_patch_count = 0;

	for(std::size_t ti = 0; ti < triangles.size(); ++ti) {
		const Triangle& tri = triangles[ti];
		TriangleStatus& st = statuses[ti];
		if(!slab) {
			if(!append_subdivided_triangle(tri, watertight[tri.component], classifier, config, markers, report, st, candidate_patch_count, stack, error)) {
				markers.clear(); report.markers = 0; return false;
			}
			continue;
		}
		std::vector<Vec3d> polygon{tri.a, tri.b, tri.c};
		const double low = std::min({tri.a.z, tri.b.z, tri.c.z});
		const double high = std::max({tri.a.z, tri.b.z, tri.c.z});
		if(low >= slab->upper_z_lu || high < slab->lower_z_lu || (!slab->include_lower_plane && high <= slab->lower_z_lu)) continue;
		for(int side = 0; side < 2; ++side) {
			if(polygon.empty()) break;
			const double cut = side == 0 ? slab->lower_z_lu : slab->upper_z_lu;
			std::vector<Vec3d> clipped;
			Vec3d prev = polygon.back();
			bool prev_in = side == 0 ? prev.z >= cut : prev.z <= cut;
			for(const Vec3d& curr : polygon) {
				const bool in = side == 0 ? curr.z >= cut : curr.z <= cut;
				if(in != prev_in) {
					Vec3d pt = prev + (curr - prev) * ((cut - prev.z) / (curr.z - prev.z));
					pt.z = cut;
					clipped.push_back(pt);
				}
				if(in) clipped.push_back(curr);
				prev = curr; prev_in = in;
			}
			polygon = std::move(clipped);
		}
		for(std::size_t v = 1; v + 1 < polygon.size(); ++v) {
			Triangle patch = tri;
			patch.a = polygon[0]; patch.b = polygon[v]; patch.c = polygon[v + 1];
			patch.area = 0.5 * norm_v(cross_v(patch.b - patch.a, patch.c - patch.a));
			patch.max_edge = std::max({norm_v(patch.b - patch.a), norm_v(patch.c - patch.b), norm_v(patch.a - patch.c)});
			if(!(patch.area > 1.0e-20)) continue;
			if(!append_subdivided_triangle(patch, watertight[tri.component], classifier, config, markers, report, st, candidate_patch_count, stack, error)) {
				markers.clear(); report.markers = 0; return false;
			}
		}
	}
	for(const TriangleStatus& st : statuses) {
		if(st.retained) ++report.retained_triangles;
		if(st.internal) ++report.internal_triangles;
		if(st.ambiguous) ++report.ambiguous_triangles;
	}
	report.markers = markers.size();
	if(report.ambiguous_patches != 0) add_warning_once(report, "ambiguous patches were retained conservatively");
	if(markers.empty() && !slab) { error = "surface-IBM geometry produced no exterior markers"; return false; }
	return true;
}

} // namespace

bool build_surface_ibm_geometry(const Mesh& mesh, const Config& config, std::vector<Marker>& markers,
                                GeometryReport& report, std::string& error, const GeometrySlab* slab) {
	try {
		return build_impl(mesh, config, markers, report, error, slab);
	} catch(const std::bad_alloc&) {
		markers.clear(); report.markers = 0; error = "surface-IBM geometry construction exhausted host memory"; return false;
	} catch(const std::length_error& e) {
		markers.clear(); report.markers = 0; error = std::string("surface-IBM geometry allocation overflow: ") + e.what(); return false;
	}
}

} // namespace luw::surface_ibm
