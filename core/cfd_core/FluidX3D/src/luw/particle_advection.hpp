#pragma once

#include "particle_advection_config.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

class LBM;

namespace luw {

enum class ParticleStatus : unsigned char {
	unused = 0u,
	pending = 1u,
	active = 2u,
	expired = 3u,
	escaped = 4u,
	solid = 5u,
	invalid = 6u,
};

struct ParticleAdvectionGeometry {
	std::array<double, 3u> lattice_origin_m{};
	double spacing_m = 0.0;
};

struct NestedParticleAdvectionLevel {
	LBM* solver = nullptr;
	std::uint32_t ratio_to_coarse = 1u;
	std::uint32_t physical_first_z = 0u;
	std::uint32_t physical_end_z = 0u;
	std::uint32_t lower_ghost_z = 0u;
	std::uint32_t upper_ghost_z = 0u;
	double spacing_m = 0.0;
	double z_begin_agl_m = 0.0;
	double z_end_agl_m = 0.0;
	std::array<double, 3u> lattice_origin_m{};
	std::string label;
};

std::uint64_t particle_advection_gpu_memory_bytes_per_device(
	std::uint64_t particle_slots,
	std::uint64_t local_lbm_cells,
	std::uint64_t automatic_release_slots = 0u);
std::uint64_t particle_advection_gpu_memory_mb_per_device(
	std::uint64_t particle_slots,
	std::uint64_t local_lbm_cells,
	std::uint64_t automatic_release_slots = 0u);

class ParticleAdvection {
public:
	ParticleAdvection(
		LBM& solver,
		particle_advection::Config config,
		ParticleAdvectionGeometry geometry,
		std::uint64_t total_steps,
		std::filesystem::path case_directory,
		std::filesystem::path output_directory,
		std::string output_stem);
	~ParticleAdvection();

	ParticleAdvection(const ParticleAdvection&) = delete;
	ParticleAdvection& operator=(const ParticleAdvection&) = delete;

	void initialize();
	void refresh_velocity_before_lbm_step();
	void advance_after_lbm_step(std::uint64_t step_begin);
	bool write_snapshot_if_due(std::uint64_t step, bool force = false);

	std::uint64_t particle_count() const;
	std::uint64_t migrated_particles() const;

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

class NestedParticleAdvection {
public:
	NestedParticleAdvection(
		std::vector<NestedParticleAdvectionLevel> levels,
		particle_advection::Config config,
		double coarse_dt_s,
		std::uint64_t total_coarse_steps,
		std::filesystem::path case_directory,
		std::filesystem::path output_directory,
		std::string output_stem);
	~NestedParticleAdvection();

	NestedParticleAdvection(const NestedParticleAdvection&) = delete;
	NestedParticleAdvection& operator=(const NestedParticleAdvection&) = delete;

	void initialize();
	void refresh_velocity_before_coarse_step();
	void advance_after_coarse_step(std::uint64_t coarse_step_begin);
	bool write_snapshot_if_due(std::uint64_t coarse_step, bool force = false);

	std::uint64_t particle_count() const;
	std::uint64_t migrated_particles() const;
	std::uint64_t level_migrated_particles() const;
	std::uint32_t substeps_per_coarse_step() const;
	double substep_dt_s() const;

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace luw
