#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <istream>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace luw::particle_advection {

enum class Mode {
	Prescribed,
	Automatic,
};

enum class Integrator {
	Euler,
	HeunRk2,
	Rk4,
	Rk6,
};

struct Config {
	bool enabled = false;
	Mode mode = Mode::Prescribed;
	Integrator integrator = Integrator::Rk4;
	std::filesystem::path particle_file = "particle.txt";

	std::optional<double> release_time_s;
	std::optional<double> lifetime_s;
	std::optional<double> output_interval_s;
	std::uint64_t max_particles = 1000000u;

	std::optional<double> release_interval_s;
	std::optional<std::array<double, 3u>> automatic_spacing_m;
	std::optional<std::array<double, 3u>> automatic_min_m;
	std::optional<std::array<double, 3u>> automatic_max_m;
};

using RawDeck = std::unordered_map<std::string, std::string>;

bool parse_config(const RawDeck& raw_deck, Config& config, std::string& error);
bool parse_strict_triplet(const std::string& raw, std::array<double, 3u>& values, std::string& error);
const char* mode_name(Mode mode);
const char* integrator_name(Integrator integrator);

struct ParticleSeed {
	std::array<double, 3u> position_m{};
	double release_time_s = 0.0;
	std::size_t source_line = 0u;
};

struct ParticleFileInfo {
	std::size_t rows_with_explicit_release_time = 0u;
	std::size_t rows_using_global_release_time = 0u;
	bool release_time_override_applied = false;
};

bool parse_particle_stream(std::istream& input, const std::string& source_name,
                           const std::optional<double>& release_time_override_s,
                           std::vector<ParticleSeed>& particles, std::string& error,
                           ParticleFileInfo* info = nullptr);

bool read_particle_file(const std::filesystem::path& path,
                        const std::optional<double>& release_time_override_s,
                        std::vector<ParticleSeed>& particles, std::string& error,
                        ParticleFileInfo* info = nullptr);

bool release_step_nearest(double release_time_s, double seconds_per_step,
                          std::uint64_t& release_step, std::string& error);

struct LifetimeSteps {
	bool infinite = true;
	std::uint64_t steps = std::numeric_limits<std::uint64_t>::max();
};

bool lifetime_steps_floor(const std::optional<double>& lifetime_s, double seconds_per_step,
                          LifetimeSteps& lifetime, std::string& error);

struct QuantizedParticleSeed {
	std::array<double, 3u> position_m{};
	std::uint64_t release_step = 0u;
	std::size_t source_line = 0u;
};

bool quantize_particle_releases(const std::vector<ParticleSeed>& particles, double seconds_per_step,
                                std::vector<QuantizedParticleSeed>& quantized, std::string& error);

struct ReleaseBatch {
	std::uint64_t step = 0u;
	std::uint64_t multiplicity = 0u;
};

bool build_automatic_release_schedule(double start_time_s, double interval_s, double seconds_per_step,
                                      std::uint64_t final_step, std::vector<ReleaseBatch>& schedule,
                                      std::string& error, std::uint64_t maximum_nominal_releases = 10000000u);

// Conservative VRAM estimate (in MiB) per device for particle advection buffers.
std::uint64_t gpu_memory_mb_per_device(std::uint64_t max_particles, std::uint64_t local_cells,
                                       std::uint64_t release_slots = 0u);

} // namespace luw::particle_advection
