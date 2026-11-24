#include "vk_inlet.hpp"
#include "patch_fields.hpp"
#include "../lbm.hpp"

#include <array>
#include <cfloat>
#include <cmath>
#include <limits>
#include <random>
#include <vector>

namespace luw::bc {

class VonKarmanInletUpdater::Impl {
public:
	explicit Impl(const VkInletRuntimeConfig& cfg) : cfg_(cfg) {}

	bool initialize(LBM& solver) {
		active_ = false;
		domains_.clear();
		last_applied_time_ = -std::numeric_limits<double>::infinity();
		for (auto& modes : face_modes_) modes.clear();
		if (!cfg_.enable) return false;
		if (!(cfg_.L_lbm > 0.0f) || cfg_.nmodes <= 0) return false;

		const uint Nx = solver.get_Nx(), Ny = solver.get_Ny(), Nz = solver.get_Nz();
		if (Nx < 2u || Ny < 2u || Nz < 2u) {
			println("| VK inlet        | disabled: grid too small for turbulent inlet faces         |");
			return false;
		}

		setup_face_geometry_();
		const int target_face = opposite_side_face_(cfg_.downstream_face_id);
		if (cfg_.face_mode == VkInletFaceMode::EXCLUDE_DOWNSTREAM) {
			if (cfg_.downstream_face_id >= 0) {
				println("| VK inlet target | all except downstream " + string(face_name_(cfg_.downstream_face_id)) + "                                    |");
			} else {
				println("| VK inlet target | all selected faces; downstream unknown                     |");
			}
		} else if (cfg_.face_mode == VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES) {
			if (cfg_.downstream_face_id >= 0) {
				println("| VK inlet target | side faces except downstream " + string(face_name_(cfg_.downstream_face_id)) + "                               |");
			} else {
				println("| VK inlet target | side faces; downstream unknown; top excluded               |");
			}
		} else if (cfg_.face_mode == VkInletFaceMode::ALL_SIDES) {
			println("| VK inlet target | all side faces; top excluded                             |");
		} else if (cfg_.face_mode == VkInletFaceMode::TARGET_INFLOW && target_face >= 0) {
			println("| VK inlet target | " + string(face_name_(target_face)) +
			        " (opposite downstream " + string(face_name_(cfg_.downstream_face_id)) + ")                         |");
		} else if (cfg_.inflow_only) {
			println("| VK inlet target | velocity-normal side faces; top excluded                  |");
		} else {
			println("| VK inlet warn   | all boundary-face mode also includes outlet/side/top cells |");
		}
		collect_face_points_(solver);

		uint face_enabled_count = 0u;
		float3 mean_u_all = float3(0.0f);
		double sum_u_mag = 0.0;
		ulong count_u = 0ull;
		for (size_t i = 0u; i < faces_.size(); ++i) {
			VkFaceData& face = faces_[i];
			if (!face.enabled || face.points.empty()) continue;
			face_enabled_count++;
			for (const VkPoint& p : face.points) {
				mean_u_all += p.base_u;
				sum_u_mag += (double)length(p.base_u);
				count_u++;
			}
			println("| VK inlet face   | " + string(face_name_(face.id)) +
			        ": points=" + to_string((ulong)face.points.size()) +
			        ", Uc=" + to_string(face.uc, 6u) + "                                  |");
		}

		if (face_enabled_count == 0u || count_u == 0ull) {
			println("| VK inlet        | enabled in config, but no valid inflow faces found         |");
			return false;
		}

		const float u_ref = (float)(sum_u_mag / (double)count_u);
		const float3 mean_u = mean_u_all / (float)count_u;
		float3 conv_dir = mean_u;
		const float conv_len = length(conv_dir);
		if (conv_len > 1.0e-7f) conv_dir /= conv_len;
		else conv_dir = float3(1.0f, 0.0f, 0.0f);

		if (cfg_.same_realization_all_faces) println("| VK inlet        | same realization on all active faces                        |");
		else println("| VK inlet        | independent realization per active face                     |");

		if (!build_face_modes_(u_ref, conv_dir, cfg_.seed)) {
			println("| VK inlet        | failed to build VK spectrum modes                           |");
			return false;
		}
		if (!build_gpu_runtime_(solver)) {
			println("| VK inlet        | no valid OpenCL runtime mapping for inflow faces           |");
			return false;
		}

		active_ = true;
		println("| VK inlet        | active: L_lbm=" + to_string(cfg_.L_lbm, 6u) +
		        ", TI=" + to_string(cfg_.ti, 4u) +
		        ", sigma_lbm(fallback)=" + to_string(cfg_.sigma_lbm, 6u) +
		        ", stride=" + to_string((ulong)cfg_.update_stride) +
		        ", uc_mode=" + string(vk_uc_mode_name(cfg_.uc_mode)) +
		        ", face_mode=" + string(vk_face_mode_name(cfg_.face_mode)) +
		        ", aniso=[" + to_string(cfg_.anisotropy_scale.x, 3u) + "," +
		                     to_string(cfg_.anisotropy_scale.y, 3u) + "," +
		                     to_string(cfg_.anisotropy_scale.z, 3u) + "]" +
		        ", inflow_only=" + string(cfg_.inflow_only ? "true" : "false") +
		        ", interp=" + string(cfg_.stride_interpolation ? "true" : "false") + " |");
		println("| VK inlet modes  | per-face modes=" + to_string((ulong)cfg_.nmodes) + "                                  |");
		return true;
	}

	bool active() const { return active_; }

	bool update(LBM& solver, const ulong t) {
		return update_at_lattice_time(solver, static_cast<double>(t));
	}

	bool update_at_lattice_time(LBM& solver, const double lattice_time) {
		(void)solver;
		if (!active_) return false;
		if (!(std::isfinite(lattice_time) && lattice_time >= 0.0)) return false;
		if (lattice_time == last_applied_time_) return false;
		last_applied_time_ = lattice_time;

		uint use_interp = 0u;
		float t0 = 0.0f, t1 = 0.0f, alpha = 0.0f;
		compute_time_params_(lattice_time, use_interp, t0, t1, alpha);

		bool updated = false;
		for (const auto& rt_ptr : domains_) {
			if (!rt_ptr || !rt_ptr->active) continue;
			rt_ptr->kernel_apply.set_parameters(0u, use_interp, t0, t1, alpha).enqueue_run();
			updated = true;
		}
		return updated;
	}

private:
	enum VkFaceId : int { WEST = 0, EAST = 1, SOUTH = 2, NORTH = 3, TOP = 4 };
	static constexpr int VK_FACE_COUNT = 5;

	struct VkMode {
		float kx = 0.0f, ky = 0.0f, kz = 0.0f, omega = 0.0f;
		float Ax = 0.0f, Ay = 0.0f, Az = 0.0f;
		float phix = 0.0f, phiy = 0.0f, phiz = 0.0f;
	};
	struct VkPoint {
		ulong n = 0ull;
		uint x = 0u, y = 0u, z = 0u;
		float3 base_u = float3(0.0f);
	};
	struct VkFaceData {
		int id = WEST;
		float3 n = float3(0.0f), t1 = float3(0.0f), t2 = float3(0.0f);
		float uc = 0.0f;
		bool enabled = false;
		std::vector<VkPoint> points;
	};
	struct DomainPoint {
		ulong local_n = 0ull;
		uchar face_id = 0u;
		float px = 0.0f, py = 0.0f, pz = 0.0f;
		float3 base_u = float3(0.0f);
		float sigma = 0.0f;
	};
	struct DomainRuntime {
		bool active = false;
		ulong point_count = 0ull;
		ulong mode_count = 0ull;
		ulong mode_stride = 0ull;
		Memory<ulong> point_cell;
		Memory<uchar> point_face;
		Memory<float> point_data;
		Memory<float> mode_data;
		Kernel kernel_apply;
	};

	static const char* face_name_(const int id) {
		if (id == WEST) return "west";
		if (id == EAST) return "east";
		if (id == SOUTH) return "south";
		if (id == NORTH) return "north";
		if (id == TOP) return "top";
		return "unknown";
	}
	static int opposite_side_face_(const int id) {
		if (id == WEST) return EAST;
		if (id == EAST) return WEST;
		if (id == SOUTH) return NORTH;
		if (id == NORTH) return SOUTH;
		return -1;
	}
	void setup_face_geometry_() {
		faces_[0].id = WEST;  faces_[0].n = float3(+1.0f, 0.0f, 0.0f); faces_[0].t1 = float3(0.0f, +1.0f, 0.0f); faces_[0].t2 = float3(0.0f, 0.0f, +1.0f);
		faces_[1].id = EAST;  faces_[1].n = float3(-1.0f, 0.0f, 0.0f); faces_[1].t1 = float3(0.0f, +1.0f, 0.0f); faces_[1].t2 = float3(0.0f, 0.0f, +1.0f);
		faces_[2].id = SOUTH; faces_[2].n = float3(0.0f, +1.0f, 0.0f); faces_[2].t1 = float3(+1.0f, 0.0f, 0.0f); faces_[2].t2 = float3(0.0f, 0.0f, +1.0f);
		faces_[3].id = NORTH; faces_[3].n = float3(0.0f, -1.0f, 0.0f); faces_[3].t1 = float3(+1.0f, 0.0f, 0.0f); faces_[3].t2 = float3(0.0f, 0.0f, +1.0f);
		faces_[4].id = TOP;   faces_[4].n = float3(0.0f, 0.0f, -1.0f); faces_[4].t1 = float3(+1.0f, 0.0f, 0.0f); faces_[4].t2 = float3(0.0f, +1.0f, 0.0f);
	}
	bool cell_is_valid_inlet_(LBM& solver, const ulong n, const VkFaceData& face, const uint /*x*/, const uint /*y*/, const uint z) {
		if (z == 0u) return false;
		if ((solver.flags[n] & TYPE_S) != 0u) return false;
		if ((solver.flags[n] & TYPE_E) == 0u) return false;
		if (face.id == TOP && !cfg_.allow_top_face) return false;
		const int target_face = opposite_side_face_(cfg_.downstream_face_id);
		if (cfg_.face_mode == VkInletFaceMode::TARGET_INFLOW) {
			if (target_face >= 0 && face.id != target_face) return false;
			if (target_face < 0 && face.id == TOP && cfg_.inflow_only) return false;
		} else if (cfg_.face_mode == VkInletFaceMode::EXCLUDE_DOWNSTREAM) {
			if (cfg_.downstream_face_id >= 0 && face.id == cfg_.downstream_face_id) return false;
		} else if (cfg_.face_mode == VkInletFaceMode::EXCLUDE_DOWNSTREAM_SIDES) {
			if (face.id == TOP) return false;
			if (cfg_.downstream_face_id >= 0 && face.id == cfg_.downstream_face_id) return false;
		} else if (cfg_.face_mode == VkInletFaceMode::ALL_SIDES) {
			if (face.id == TOP) return false;
		} else if (face.id == TOP && cfg_.inflow_only) {
			return false;
		}
		return true;
	}
	void add_point_(VkFaceData& face, const ulong n, const uint x, const uint y, const uint z, LBM& solver) {
		VkPoint p;
		p.n = n; p.x = x; p.y = y; p.z = z;
		p.base_u = float3(solver.u.x[n], solver.u.y[n], solver.u.z[n]);
		face.points.push_back(p);
	}
	void collect_face_points_(LBM& solver) {
		for (auto& face : faces_) { face.points.clear(); face.uc = 0.0f; face.enabled = false; }
		const uint Nx = solver.get_Nx(), Ny = solver.get_Ny(), Nz = solver.get_Nz();
		if (Nx < 2u || Ny < 2u || Nz < 2u) return;
		for (uint z = 1u; z + 1u < Nz; ++z) {
			for (uint y = 0u; y < Ny; ++y) {
				const ulong n_w = solver.index(0u, y, z);
				if (cell_is_valid_inlet_(solver, n_w, faces_[WEST], 0u, y, z)) add_point_(faces_[WEST], n_w, 0u, y, z, solver);
				const ulong n_e = solver.index(Nx - 1u, y, z);
				if (cell_is_valid_inlet_(solver, n_e, faces_[EAST], Nx - 1u, y, z)) add_point_(faces_[EAST], n_e, Nx - 1u, y, z, solver);
			}
			if (Nx > 2u) {
				for (uint x = 1u; x + 1u < Nx; ++x) {
					const ulong n_s = solver.index(x, 0u, z);
					if (cell_is_valid_inlet_(solver, n_s, faces_[SOUTH], x, 0u, z)) add_point_(faces_[SOUTH], n_s, x, 0u, z, solver);
					const ulong n_n = solver.index(x, Ny - 1u, z);
					if (cell_is_valid_inlet_(solver, n_n, faces_[NORTH], x, Ny - 1u, z)) add_point_(faces_[NORTH], n_n, x, Ny - 1u, z, solver);
				}
			}
		}
		const uint z_top = Nz - 1u;
		for (uint y = 0u; y < Ny; ++y) {
			for (uint x = 0u; x < Nx; ++x) {
				const ulong n_t = solver.index(x, y, z_top);
				if (cell_is_valid_inlet_(solver, n_t, faces_[TOP], x, y, z_top)) add_point_(faces_[TOP], n_t, x, y, z_top, solver);
			}
		}
		for (auto& face : faces_) {
			if (face.points.empty()) continue;
			float3 mean_u = float3(0.0f);
			for (const VkPoint& p : face.points) mean_u += p.base_u;
			mean_u /= (float)face.points.size();
			face.uc = (cfg_.uc_mode == VkInletUcMode::NORM_MEAN) ? length(mean_u) : fabsf(dot(mean_u, face.n));
			if (!(face.uc > 1.0e-7f)) {
				println("| VK inlet face   | " + string(face_name_(face.id)) + ": disabled (Uc is too small)               |");
				continue;
			}
			face.enabled = true;
		}
	}
	static ulong mix_seed_(const ulong seed, const uint face_id) {
		ulong x = seed ^ (0x9E3779B97F4A7C15ull * (ulong)(face_id + 1u));
		x ^= (x >> 33u); x *= 0xff51afd7ed558ccdull;
		x ^= (x >> 33u); x *= 0xc4ceb9fe1a85ec53ull;
		x ^= (x >> 33u);
		return x;
	}
	bool build_modes_for_seed_(const float u_ref, const float3& conv_dir, const ulong seed, std::vector<VkMode>& out_modes) {
		out_modes.clear();
		const float L = cfg_.L_lbm;
		if (!(L > 0.0f) || cfg_.nmodes <= 0) return false;
		const float k_max = pif;
		float k_min = 2.0f * pif / (10.0f * L);
		if (!(k_min > 0.0f) || !std::isfinite(k_min)) k_min = 1.0e-4f;
		if (k_min >= 0.99f * k_max) k_min = 0.1f * k_max;
		const float log_k_min = logf(k_min), log_k_span = fmaxf(logf(k_max) - log_k_min, 1.0e-6f);

		std::mt19937_64 rng((unsigned long long)seed);
		std::uniform_real_distribution<float> uni01(0.0f, 1.0f);
		std::vector<float> a_raw((size_t)cfg_.nmodes, 0.0f);
		out_modes.resize((size_t)cfg_.nmodes);
		double sum_a2 = 0.0;
		for (int m = 0; m < cfg_.nmodes; ++m) {
			const float xi = ((float)m + uni01(rng)) / (float)cfg_.nmodes;
			const float k = expf(log_k_min + xi * log_k_span);
			const float zeta = 2.0f * uni01(rng) - 1.0f;
			const float az = 2.0f * pif * uni01(rng);
			const float r = sqrtf(fmaxf(0.0f, 1.0f - zeta * zeta));
			const float kx = k * r * cosf(az), ky = k * r * sinf(az), kz = k * zeta;
			const float kL = k * L;
			const float denom = powf(1.0f + kL * kL, 17.0f / 6.0f);
			const float W = (denom > 0.0f) ? (powf(k, 4.0f) / denom) : 0.0f;
			const float a = sqrtf(fmaxf(W, 0.0f));
			a_raw[(size_t)m] = a;
			sum_a2 += (double)a * (double)a;
			VkMode mode;
			mode.kx = kx; mode.ky = ky; mode.kz = kz;
			mode.omega = u_ref * (kx * conv_dir.x + ky * conv_dir.y + kz * conv_dir.z);
			mode.phix = 2.0f * pif * uni01(rng);
			mode.phiy = 2.0f * pif * uni01(rng);
			mode.phiz = 2.0f * pif * uni01(rng);
			out_modes[(size_t)m] = mode;
		}
		const double variance_raw = 0.5 * sum_a2;
		if (!(variance_raw > 0.0)) { out_modes.clear(); return false; }
		const float scale = 1.0f / (float)sqrt(variance_raw);
		for (size_t m = 0u; m < out_modes.size(); ++m) {
			const float A = a_raw[m] * scale;
			out_modes[m].Ax = A * cfg_.anisotropy_scale.x;
			out_modes[m].Ay = A * cfg_.anisotropy_scale.y;
			out_modes[m].Az = A * cfg_.anisotropy_scale.z;
		}
		return true;
	}
	bool build_face_modes_(const float u_ref, const float3& conv_dir, const ulong seed) {
		for (auto& modes : face_modes_) modes.clear();
		bool any_active = false;
		for (const auto& face : faces_) if (face.enabled && !face.points.empty()) { any_active = true; break; }
		if (!any_active) return false;
		if (cfg_.same_realization_all_faces) {
			std::vector<VkMode> shared;
			if (!build_modes_for_seed_(u_ref, conv_dir, seed, shared)) return false;
			for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
				if (faces_[(size_t)fid].enabled && !faces_[(size_t)fid].points.empty()) face_modes_[(size_t)fid] = shared;
			}
			return true;
		}
		bool built_any = false;
		for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
			if (!faces_[(size_t)fid].enabled || faces_[(size_t)fid].points.empty()) continue;
			if (!build_modes_for_seed_(u_ref, conv_dir, mix_seed_(seed, (uint)fid), face_modes_[(size_t)fid])) return false;
			built_any = true;
		}
		return built_any;
	}
	bool build_gpu_runtime_(LBM& solver) {
		const ulong mode_count = (ulong)cfg_.nmodes;
		if (mode_count == 0ull) return false;
		for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
			if (!faces_[(size_t)fid].enabled || faces_[(size_t)fid].points.empty()) continue;
			if (face_modes_[(size_t)fid].size() != (size_t)mode_count) return false;
		}

		const ulong mode_stride = (ulong)VK_FACE_COUNT * mode_count;
		std::vector<float> mode_data((size_t)(10ull * mode_stride), 0.0f);
		for (int fid = 0; fid < VK_FACE_COUNT; ++fid) {
			const auto& modes = face_modes_[(size_t)fid];
			for (ulong m = 0ull; m < (ulong)modes.size(); ++m) {
				const VkMode& mode = modes[(size_t)m];
				const ulong idx = (ulong)fid * mode_count + m;
				mode_data[(size_t)idx] = mode.kx;
				mode_data[(size_t)(mode_stride + idx)] = mode.ky;
				mode_data[(size_t)(2ull * mode_stride + idx)] = mode.kz;
				mode_data[(size_t)(3ull * mode_stride + idx)] = mode.omega;
				mode_data[(size_t)(4ull * mode_stride + idx)] = mode.Ax * cosf(mode.phix);
				mode_data[(size_t)(5ull * mode_stride + idx)] = -mode.Ax * sinf(mode.phix);
				mode_data[(size_t)(6ull * mode_stride + idx)] = mode.Ay * cosf(mode.phiy);
				mode_data[(size_t)(7ull * mode_stride + idx)] = -mode.Ay * sinf(mode.phiy);
				mode_data[(size_t)(8ull * mode_stride + idx)] = mode.Az * cosf(mode.phiz);
				mode_data[(size_t)(9ull * mode_stride + idx)] = -mode.Az * sinf(mode.phiz);
			}
		}

		const uint D = solver.get_D();
		const uint Dx = solver.get_Dx(), Dy = solver.get_Dy(), Dz = solver.get_Dz();
		const uint nx_inner = solver.get_Nx() / Dx, ny_inner = solver.get_Ny() / Dy, nz_inner = solver.get_Nz() / Dz;
		const uint Hx = Dx > 1u ? 1u : 0u, Hy = Dy > 1u ? 1u : 0u, Hz = Dz > 1u ? 1u : 0u;

		std::vector<std::vector<DomainPoint>> domain_points(D);
		for (const VkFaceData& face : faces_) {
			if (!face.enabled || face.points.empty()) continue;
			for (const VkPoint& p : face.points) {
				const uint dx = p.x / nx_inner, dy = p.y / ny_inner, dz = p.z / nz_inner;
				const uint domain = dx + (dy + dz * Dy) * Dx;
				if (domain >= D) continue;
				const ulong lNx = solver.lbm_domain[domain]->get_Nx();
				const ulong lNy = solver.lbm_domain[domain]->get_Ny();
				const ulong lx = (ulong)(p.x % nx_inner) + (ulong)Hx;
				const ulong ly = (ulong)(p.y % ny_inner) + (ulong)Hy;
				const ulong lz = (ulong)(p.z % nz_inner) + (ulong)Hz;
				const float u_char = (cfg_.uc_mode == VkInletUcMode::NORM_MEAN) ? length(p.base_u) : fabsf(dot(p.base_u, face.n));
				const float sigma_local = cfg_.ti > 0.0f ? (cfg_.ti * u_char) : cfg_.sigma_lbm;
				if (!(sigma_local > 0.0f)) continue;

				DomainPoint dp;
				dp.local_n = lx + (ly + lz * lNy) * lNx;
				dp.face_id = (uchar)face.id;
				dp.px = cfg_.coordinate_scale * (float)p.x + cfg_.coordinate_offset.x;
				dp.py = cfg_.coordinate_scale * (float)p.y + cfg_.coordinate_offset.y;
				dp.pz = (face.id == TOP && cfg_.has_top_coordinate_z)
					? cfg_.top_coordinate_z
					: cfg_.coordinate_scale * (float)p.z + cfg_.coordinate_offset.z;
				dp.base_u = p.base_u;
				dp.sigma = sigma_local;
				domain_points[domain].push_back(dp);
			}
		}

		domains_.clear();
		domains_.resize(D);
		uint active_domains = 0u;
		for (uint d = 0u; d < D; ++d) {
			if (domain_points[d].empty()) continue;
			Device& device = solver.lbm_domain[d]->get_device_mutable();
			auto rt = std::make_unique<DomainRuntime>();
			rt->active = true;
			rt->point_count = (ulong)domain_points[d].size();
			rt->mode_count = mode_count;
			rt->mode_stride = mode_stride;

			rt->point_cell = Memory<ulong>(device, rt->point_count, 1u, true, true, 0ull);
			rt->point_face = Memory<uchar>(device, rt->point_count, 1u, true, true, (uchar)0u);
			rt->point_data = Memory<float>(device, rt->point_count, 7u, true, true, 0.0f);
			rt->mode_data = Memory<float>(device, rt->mode_stride, 10u, true, true, 0.0f);

			for (ulong i = 0ull; i < rt->point_count; ++i) {
				const DomainPoint& dp = domain_points[d][(size_t)i];
				rt->point_cell[i] = dp.local_n;
				rt->point_face[i] = dp.face_id;
				rt->point_data[i] = dp.px;
				rt->point_data[rt->point_count + i] = dp.py;
				rt->point_data[2ull * rt->point_count + i] = dp.pz;
				rt->point_data[3ull * rt->point_count + i] = dp.base_u.x;
				rt->point_data[4ull * rt->point_count + i] = dp.base_u.y;
				rt->point_data[5ull * rt->point_count + i] = dp.base_u.z;
				rt->point_data[6ull * rt->point_count + i] = dp.sigma;
			}
			rt->point_cell.write_to_device();
			rt->point_face.write_to_device();
			rt->point_data.write_to_device();

			for (ulong m = 0ull; m < rt->mode_stride; ++m) {
				for (ulong c = 0ull; c < 10ull; ++c) {
					rt->mode_data[c * rt->mode_stride + m] = mode_data[(size_t)(c * mode_stride + m)];
				}
			}
			rt->mode_data.write_to_device();

			rt->kernel_apply = Kernel(device, rt->point_count, "vk_inlet_apply",
				(uint)0u, 0.0f, 0.0f, 0.0f,
				rt->point_count, rt->mode_count, rt->mode_stride,
				rt->point_cell, rt->point_face, rt->point_data, rt->mode_data,
				solver.lbm_domain[d]->u);
			domains_[d] = std::move(rt);
			active_domains++;
		}
		if (active_domains == 0u) return false;
		println("| VK inlet backend| OpenCL on-the-fly kernels on " + to_string((ulong)active_domains) + " domain(s)         |");
		return true;
	}

	void compute_time_params_(const double t, uint& use_interp, float& t0, float& t1, float& alpha) const {
		const ulong stride = cfg_.update_stride > 1 ? (ulong)cfg_.update_stride : 1ull;
		if (stride <= 1ull) {
			use_interp = 0u; t0 = (float)t; t1 = t0; alpha = 0.0f; return;
		}
		const double stride_d = static_cast<double>(stride);
		const double anchor = std::floor(t / stride_d) * stride_d;
		if (cfg_.stride_interpolation) {
			use_interp = 1u; t0 = (float)anchor; t1 = (float)(anchor + stride_d);
			alpha = (float)((t - anchor) / stride_d);
		} else {
			use_interp = 0u; t0 = (float)anchor; t1 = t0; alpha = 0.0f;
		}
	}

	VkInletRuntimeConfig cfg_;
	std::array<VkFaceData, VK_FACE_COUNT> faces_;
	std::array<std::vector<VkMode>, VK_FACE_COUNT> face_modes_;
	std::vector<std::unique_ptr<DomainRuntime>> domains_;
	bool active_ = false;
	double last_applied_time_ = -std::numeric_limits<double>::infinity();
};

VonKarmanInletUpdater::VonKarmanInletUpdater(const VkInletRuntimeConfig& cfg)
	: impl_(std::make_unique<Impl>(cfg)) {}

VonKarmanInletUpdater::~VonKarmanInletUpdater() = default;
bool VonKarmanInletUpdater::initialize(LBM& solver) { return impl_->initialize(solver); }
bool VonKarmanInletUpdater::active() const { return impl_->active(); }
bool VonKarmanInletUpdater::update(LBM& solver, const ulong t) { return impl_->update(solver, t); }
bool VonKarmanInletUpdater::update_at_lattice_time(LBM& solver, const double lattice_time) {
	return impl_->update_at_lattice_time(solver, lattice_time);
}

} // namespace luw::bc
