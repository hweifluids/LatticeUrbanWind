#include "particle_advection.hpp"
#include "opencl_kernels.hpp"
#include "../lbm.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace luw {
namespace {

using particle_advection::Config;
using particle_advection::Integrator;
using particle_advection::LifetimeSteps;
using particle_advection::Mode;
using particle_advection::ParticleFileInfo;
using particle_advection::QuantizedParticleSeed;
using particle_advection::ReleaseBatch;

constexpr ulong infinite_step = std::numeric_limits<ulong>::max();
constexpr uint kMigrateUpSentinel = 0xFFFFFFFDu;
constexpr uint kMigrateDownSentinel = 0xFFFFFFFEu;

float clamp_float_half_open(const double value, const float lo, const float hi) {
	float v = static_cast<float>(value);
	if(v < lo) v = lo;
	if(v >= hi) v = std::nextafter(hi, lo);
	return v;
}

struct HostMigration {
	ulong id = 0ull;
	float x = 0.0f, y = 0.0f, z = 0.0f;
};

bool inside_global(const std::array<double, 3u>& p, const uint nx, const uint ny, const uint nz) {
	return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
	       p[0] >= -0.5 && p[0] < (double)nx - 0.5 &&
	       p[1] >= -0.5 && p[1] < (double)ny - 0.5 &&
	       p[2] >= -0.5 && p[2] < (double)nz - 0.5;
}

uint owner_axis(const double coord, const uint extent, const uint domains) {
	long long cell = (long long)std::floor(coord + 0.5);
	cell = std::max(0ll, std::min(cell, (long long)extent - 1ll));
	const uint owner = (uint)cell / (extent / domains);
	return std::min(owner, domains - 1u);
}

uint owner_domain(const std::array<double, 3u>& p, const LBM& solver) {
	const uint dx = owner_axis(p[0], solver.get_Nx(), solver.get_Dx());
	const uint dy = owner_axis(p[1], solver.get_Ny(), solver.get_Dy());
	const uint dz = owner_axis(p[2], solver.get_Nz(), solver.get_Dz());
	return dx + (dy + dz * solver.get_Dy()) * solver.get_Dx();
}

ulong checked_death_step(const ulong birth, const LifetimeSteps& lifetime) {
	if(lifetime.infinite) return infinite_step;
	if(lifetime.steps > (std::uint64_t)(infinite_step - birth))
		throw std::runtime_error("finite particle lifetime overflows the lattice-step range");
	return birth + (ulong)lifetime.steps;
}

const char* status_name(const ParticleStatus status) {
	switch(status) {
	case ParticleStatus::unused: return "unused";
	case ParticleStatus::pending: return "pending";
	case ParticleStatus::active: return "active";
	case ParticleStatus::expired: return "expired";
	case ParticleStatus::escaped: return "escaped";
	case ParticleStatus::solid: return "solid";
	case ParticleStatus::invalid: return "invalid";
	}
	return "invalid";
}

int integrator_method_code(const Integrator integrator) {
	switch(integrator) {
	case Integrator::Euler: return 1;
	case Integrator::HeunRk2: return 2;
	case Integrator::Rk4: return 4;
	case Integrator::Rk6: return 6;
	}
	return 4;
}

std::uint64_t checked_multiply(const std::uint64_t a, const std::uint64_t b, const char* qty) {
	if(a != 0u && b > std::numeric_limits<std::uint64_t>::max() / a)
		throw std::runtime_error(std::string(qty) + " overflows uint64");
	return a * b;
}

uint regular_count(const double minimum, const double maximum, const double spacing, const char axis) {
	if(!(std::isfinite(minimum) && std::isfinite(maximum) && std::isfinite(spacing) && spacing > 0.0 && maximum >= minimum))
		throw std::runtime_error(std::string("invalid automatic ") + axis + " bounds/spacing");
	const long double real_count = std::floor(((long double)maximum - (long double)minimum) / (long double)spacing + 1.0e-12L) + 1.0L;
	if(real_count < 1.0L || real_count > (long double)std::numeric_limits<uint>::max())
		throw std::runtime_error(std::string("automatic ") + axis + " point count is out of range");
	return (uint)real_count;
}

} // namespace

std::uint64_t particle_advection_gpu_memory_bytes_per_device(
	const std::uint64_t particle_slots,
	const std::uint64_t local_lbm_cells,
	const std::uint64_t automatic_release_slots) {
	constexpr std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
	std::uint64_t total = 0u;
	const auto add = [&](const std::uint64_t count, const std::uint64_t bpe) {
		const std::uint64_t bytes = (count != 0u && bpe > limit / count) ? limit : count * bpe;
		total = bytes > limit - total ? limit : total + bytes;
	};
	add(particle_slots, 3u * sizeof(float));
	add(particle_slots, sizeof(ulong));
	add(particle_slots, sizeof(ulong));
	add(particle_slots, sizeof(ulong));
	add(particle_slots, sizeof(uchar));
	add(local_lbm_cells, 3u * sizeof(float));
	add(1u, sizeof(uint));
	add(particle_slots, sizeof(ulong));
	add(particle_slots, sizeof(uint));
	add(particle_slots, 3u * sizeof(float));
	add(particle_slots, sizeof(ulong));
	add(particle_slots, 3u * sizeof(float));
	add(automatic_release_slots, sizeof(ulong));
	return total;
}

std::uint64_t particle_advection_gpu_memory_mb_per_device(
	const std::uint64_t particle_slots,
	const std::uint64_t local_lbm_cells,
	const std::uint64_t automatic_release_slots) {
	return particle_advection::gpu_memory_mb_per_device(particle_slots, local_lbm_cells, automatic_release_slots);
}

class ParticleAdvection::Impl {
public:
	struct DomainState {
		LBM_Domain* domain = nullptr;
		ulong count = 0ull;
		cl::Program program;

		Memory<float> positions;
		Memory<ulong> birth_steps;
		Memory<ulong> death_steps;
		Memory<ulong> termination_steps;
		Memory<uchar> statuses;
		Memory<float> previous_velocity;

		Memory<uint> migration_count;
		Memory<ulong> migration_ids;
		Memory<uint> migration_destinations;
		Memory<float> migration_positions;

		Memory<ulong> incoming_ids;
		Memory<float> incoming_positions;
		std::unique_ptr<Memory<ulong>> release_steps;

		Kernel copy_velocity;
		Kernel initialize_regular;
		Kernel activate;
		Kernel step;
		Kernel insert;
	};

	Impl(LBM& solver, Config config, ParticleAdvectionGeometry geometry,
	     const std::uint64_t total_steps, std::filesystem::path case_directory,
	     std::filesystem::path output_directory, std::string output_stem)
		: solver_(solver), config_(std::move(config)), geometry_(geometry),
		  total_steps_(total_steps), case_directory_(std::move(case_directory)),
		  output_directory_(std::move(output_directory)), output_stem_(std::move(output_stem)) {
		if(!config_.enabled) throw std::runtime_error("ParticleAdvection cannot be constructed while disabled");
		if(!(std::isfinite(geometry_.spacing_m) && geometry_.spacing_m > 0.0))
			throw std::runtime_error("particle-advection lattice spacing must be finite and positive");
		if(total_steps_ == 0u) throw std::runtime_error("particle advection requires at least one LBM step");
		if(config_.max_particles == 0u || config_.max_particles > (std::uint64_t)std::numeric_limits<uint>::max())
			throw std::runtime_error("culbm_advection_max_particles must fit a 32-bit OpenCL atomic queue");
	}

	void set_seconds_per_step(const double sps) {
		if(initialized_) throw std::runtime_error("particle-advection time scale cannot change after initialization");
		if(!(std::isfinite(sps) && sps > 0.0)) throw std::runtime_error("particle-advection seconds per LBM step must be positive");
		seconds_per_step_ = sps;
	}

	void initialize() {
		if(initialized_) return;
		if(!(seconds_per_step_ > 0.0)) throw std::runtime_error("particle-advection seconds per LBM step was not configured");
		std::string error;
		if(!particle_advection::lifetime_steps_floor(config_.lifetime_s, seconds_per_step_, lifetime_, error))
			throw std::runtime_error(error);
		if(!lifetime_.infinite && lifetime_.steps > std::numeric_limits<std::uint64_t>::max() - total_steps_)
			throw std::runtime_error("finite particle lifetime extends beyond the uint64 lattice-step range");

		if(config_.mode == Mode::Prescribed) prepare_prescribed();
		else prepare_automatic();
		if(particle_count_ == 0ull) throw std::runtime_error("particle-advection plan contains no particles");
		if(particle_count_ > (ulong)config_.max_particles)
			throw std::runtime_error("particle-advection plan exceeds culbm_advection_max_particles");

		allocate_domains();
		solver_.prepare_advection();
		initialize_domain_data();
		for(auto& state : domains_) {
			state->copy_velocity.enqueue_run();
			state->activate.set_parameters(6u, (ulong)0ull).enqueue_run();
		}
		finish_domains();
		build_output_schedule();
		initialized_ = true;
	}

	void advance(const std::uint64_t step_begin) {
		if(!initialized_) throw std::runtime_error("particle advection must be initialized before advancing");
		if(step_begin >= total_steps_) throw std::runtime_error("particle-advection step is outside the configured run");
		solver_.prepare_advection();
		for(auto& state : domains_) {
			if(domains_.size() > 1u) {
				state->migration_count[0] = 0u;
				state->migration_count.enqueue_write_to_device();
			}
			state->step.set_parameters(9u, (ulong)step_begin).enqueue_run();
		}
		finish_domains();
		if(domains_.size() > 1u) migrate();
		const ulong step_end = (ulong)(step_begin + 1u);
		for(auto& state : domains_) {
			state->activate.set_parameters(6u, step_end).enqueue_run();
			state->copy_velocity.enqueue_run();
		}
		finish_domains();
	}

	void refresh_velocity_before_lbm_step() {
		if(!initialized_) throw std::runtime_error("particle advection must be initialized before refreshing velocity");
		solver_.prepare_advection();
		for(auto& state : domains_) state->copy_velocity.enqueue_run();
		finish_domains();
	}

	bool write_snapshot(const std::uint64_t step, const bool force) {
		if(!initialized_) return false;
		if(last_snapshot_step_.has_value() && *last_snapshot_step_ == step) return false;
		bool due = force;
		while(next_output_ < output_steps_.size() && output_steps_[next_output_] < step) ++next_output_;
		if(next_output_ < output_steps_.size() && output_steps_[next_output_] == step) {
			due = true; ++next_output_;
		}
		if(!due) return false;

		struct SnapshotRow {
			bool seen = false;
			ParticleStatus status = ParticleStatus::unused;
			ulong termination = infinite_step;
			float x = 0.0f, y = 0.0f, z = 0.0f;
		};
		std::vector<SnapshotRow> rows((size_t)particle_count_);
		domains_.front()->birth_steps.read_from_device();
		const ulong* const births = domains_.front()->birth_steps.data();
		for(auto& state : domains_) {
			state->statuses.read_from_device();
			state->termination_steps.read_from_device();
			state->positions.read_from_device();
			for(ulong id = 0ull; id < particle_count_; ++id) {
				const ParticleStatus st = (ParticleStatus)state->statuses[id];
				if(st == ParticleStatus::unused) continue;
				SnapshotRow& row = rows[(size_t)id];
				if(row.seen) throw std::runtime_error("particle slot owned by more than one domain");
				row.seen = true;
				row.status = st;
				row.termination = state->termination_steps[id];
				row.x = state->positions[id];
				row.y = state->positions[particle_count_ + id];
				row.z = state->positions[2ull * particle_count_ + id];
			}
		}

		std::filesystem::create_directories(output_directory_);
		const std::filesystem::path path = output_directory_ / (output_stem_ + "_particles_" + std::to_string(step) + ".csv");
		std::ofstream output(path, std::ios::out | std::ios::trunc);
		if(!output.is_open()) throw std::runtime_error("could not open particle snapshot '" + path.string() + "'");
		output << "id,x_m,y_m,z_m,release_time_s,age_s,status,termination_time_s\n";
		output << std::setprecision(10);
		for(ulong id = 0ull; id < particle_count_; ++id) {
			const SnapshotRow& row = rows[(size_t)id];
			if(!row.seen) throw std::runtime_error("particle slot has no owning domain");
			const double x_m = geometry_.lattice_origin_m[0] + (double)row.x * geometry_.spacing_m;
			const double y_m = geometry_.lattice_origin_m[1] + (double)row.y * geometry_.spacing_m;
			const double z_m = geometry_.lattice_origin_m[2] + (double)row.z * geometry_.spacing_m;
			const ulong birth = births[id];
			const ulong age_end = row.termination != infinite_step
				? row.termination : (ulong)std::max<std::uint64_t>(step, (std::uint64_t)birth);
			const double age_s = age_end > birth ? (double)(age_end - birth) * seconds_per_step_ : 0.0;
			output << (std::uint64_t)id << ',' << x_m << ',' << y_m << ',' << z_m << ','
			       << (double)birth * seconds_per_step_ << ',' << age_s << ',' << status_name(row.status) << ',';
			if(row.termination != infinite_step) output << (double)row.termination * seconds_per_step_;
			output << '\n';
		}
		output.close();
		last_snapshot_step_ = step;
		print_info("Particle snapshot \"" + path.string() + "\" saved.");
		return true;
	}

	std::uint64_t particle_count() const { return (std::uint64_t)particle_count_; }
	std::uint64_t migrated_particles() const { return migrated_particles_; }

private:
	LBM& solver_;
	Config config_;
	ParticleAdvectionGeometry geometry_;
	std::uint64_t total_steps_ = 0u;
	std::filesystem::path case_directory_;
	std::filesystem::path output_directory_;
	std::string output_stem_;
	double seconds_per_step_ = 0.0;
	LifetimeSteps lifetime_{};
	ulong particle_count_ = 0ull;
	bool initialized_ = false;
	std::uint64_t migrated_particles_ = 0u;

	std::vector<QuantizedParticleSeed> prescribed_;
	std::vector<ulong> automatic_release_steps_;
	std::array<double, 3u> automatic_min_lattice_{};
	std::array<double, 3u> automatic_spacing_lattice_{};
	std::array<uint, 3u> automatic_counts_{};
	std::vector<std::unique_ptr<DomainState>> domains_;
	std::vector<std::uint64_t> output_steps_;
	std::size_t next_output_ = 0u;
	std::optional<std::uint64_t> last_snapshot_step_;

	std::array<double, 3u> prescribed_lattice_position(const QuantizedParticleSeed& seed) const {
		std::array<double, 3u> pos{};
		for(std::size_t a = 0u; a < 3u; ++a) {
			pos[a] = (double)(float)((seed.position_m[a] - geometry_.lattice_origin_m[a]) / geometry_.spacing_m);
		}
		return pos;
	}

	void prepare_prescribed() {
		std::filesystem::path path = config_.particle_file;
		if(path.is_relative()) path = case_directory_ / path;
		std::vector<particle_advection::ParticleSeed> seeds;
		ParticleFileInfo info;
		std::string error;
		if(!particle_advection::read_particle_file(path, config_.release_time_s, seeds, error, &info))
			throw std::runtime_error(error);
		if(!particle_advection::quantize_particle_releases(seeds, seconds_per_step_, prescribed_, error))
			throw std::runtime_error(error);
		if(info.release_time_override_applied) {
			print_info("Particle release override applies to " + std::to_string(info.rows_using_global_release_time) + " row(s).");
		}
		particle_count_ = (ulong)prescribed_.size();
		for(const QuantizedParticleSeed& seed : prescribed_) {
			if(seed.release_step > total_steps_)
				throw std::runtime_error(path.string() + ":" + std::to_string(seed.source_line) + ": particle release is after final frame");
			const std::array<double, 3u> p = prescribed_lattice_position(seed);
			if(!inside_global(p, solver_.get_Nx(), solver_.get_Ny(), solver_.get_Nz()))
				throw std::runtime_error(path.string() + ":" + std::to_string(seed.source_line) + ": particle position is outside lattice");
		}
	}

	void prepare_automatic() {
		if(!config_.release_interval_s.has_value() || !config_.automatic_spacing_m.has_value())
			throw std::runtime_error("automatic particle advection requires interval and spacing");
		std::vector<ReleaseBatch> schedule;
		std::string error;
		if(!particle_advection::build_automatic_release_schedule(
				config_.release_time_s.value_or(0.0), *config_.release_interval_s,
				seconds_per_step_, total_steps_, schedule, error, config_.max_particles))
			throw std::runtime_error(error);
		for(const ReleaseBatch& b : schedule)
			for(std::uint64_t i = 0u; i < b.multiplicity; ++i) automatic_release_steps_.push_back((ulong)b.step);
		if(automatic_release_steps_.empty())
			throw std::runtime_error("automatic release schedule has no event inside this run");

		const std::array<uint, 3u> extents = { solver_.get_Nx(), solver_.get_Ny(), solver_.get_Nz() };
		std::array<double, 3u> minimum_m{}, maximum_m{};
		if(config_.automatic_min_m.has_value()) {
			minimum_m = *config_.automatic_min_m;
			maximum_m = *config_.automatic_max_m;
		} else {
			for(std::size_t a = 0u; a < 3u; ++a) {
				if(extents[a] < 3u) throw std::runtime_error("automatic particle seeding needs at least 3 cells per axis");
				minimum_m[a] = geometry_.lattice_origin_m[a] + geometry_.spacing_m;
				maximum_m[a] = geometry_.lattice_origin_m[a] + (double)(extents[a] - 2u) * geometry_.spacing_m;
			}
		}
		for(std::size_t a = 0u; a < 3u; ++a) {
			automatic_min_lattice_[a] = (minimum_m[a] - geometry_.lattice_origin_m[a]) / geometry_.spacing_m;
			const double max_lat = (maximum_m[a] - geometry_.lattice_origin_m[a]) / geometry_.spacing_m;
			if(automatic_min_lattice_[a] < -0.5 || automatic_min_lattice_[a] >= (double)extents[a] - 0.5 ||
			   max_lat < -0.5 || max_lat >= (double)extents[a] - 0.5)
				throw std::runtime_error(std::string("automatic ") + "xyz"[a] + " bounds are outside lattice");
			automatic_spacing_lattice_[a] = (*config_.automatic_spacing_m)[a] / geometry_.spacing_m;
			automatic_counts_[a] = regular_count(automatic_min_lattice_[a], max_lat, automatic_spacing_lattice_[a], "xyz"[a]);
		}
		const std::uint64_t pts_xy = checked_multiply(automatic_counts_[0], automatic_counts_[1], "automatic points per release");
		const std::uint64_t pts = checked_multiply(pts_xy, automatic_counts_[2], "automatic points per release");
		particle_count_ = (ulong)checked_multiply(pts, automatic_release_steps_.size(), "automatic particle count");
	}

	void allocate_domains() {
		domains_.reserve(solver_.get_D());
		const string adv_code = opencl_c_luw_advection_kernels();
		const int method = integrator_method_code(config_.integrator);
		for(uint d = 0u; d < solver_.get_D(); ++d) {
			LBM_Domain& domain = *solver_.lbm_domain[d];
			Device& device = domain.get_device_mutable();
			auto state = std::make_unique<DomainState>();
			state->domain = &domain;
			state->count = particle_count_;
			state->program = device.build_auxiliary_program(adv_code, false);

			state->positions = Memory<float>(device, particle_count_, 3u, true, true, 0.0f);
			state->birth_steps = Memory<ulong>(device, particle_count_, 1u, true, true, 0ull);
			state->death_steps = Memory<ulong>(device, particle_count_, 1u, true, true, infinite_step);
			state->termination_steps = Memory<ulong>(device, particle_count_, 1u, true, true, infinite_step);
			state->statuses = Memory<uchar>(device, particle_count_, 1u, true, true, (uchar)ParticleStatus::unused);
			state->previous_velocity = Memory<float>(device, domain.get_N(), 3u, false, true, 0.0f);
			state->migration_count = Memory<uint>(device, 1ull, 1u, true, true, 0u);
			state->migration_ids = Memory<ulong>(device, particle_count_, 1u, true, true, 0ull);
			state->migration_destinations = Memory<uint>(device, particle_count_, 1u, true, true, 0u);
			state->migration_positions = Memory<float>(device, particle_count_, 3u, true, true, 0.0f);
			state->incoming_ids = Memory<ulong>(device, particle_count_, 1u, true, true, 0ull);
			state->incoming_positions = Memory<float>(device, particle_count_, 3u, true, true, 0.0f);

			const ulong vel_floats = 3ull * domain.get_N();
			state->copy_velocity = Kernel(device, state->program, vel_floats, "luw_advection_copy_velocity",
				state->previous_velocity, domain.u, vel_floats);
			state->activate = Kernel(device, state->program, particle_count_, "luw_advection_activate",
				state->positions, state->birth_steps, state->death_steps,
				state->termination_steps, state->statuses, domain.flags,
				(ulong)0ull, particle_count_,
				solver_.get_Nx(), solver_.get_Ny(), solver_.get_Nz(),
				solver_.get_Dx(), solver_.get_Dy(), solver_.get_Dz(), d,
				domain.get_Nx(), domain.get_Ny(), domain.get_Nz(),
				domain.get_Ox(), domain.get_Oy(), domain.get_Oz());
			state->step = Kernel(device, state->program, particle_count_, "luw_advection_step",
				method, state->positions, state->birth_steps, state->death_steps,
				state->termination_steps, state->statuses,
				state->previous_velocity, domain.u, domain.flags,
				(ulong)0ull, state->migration_count, state->migration_ids,
				state->migration_destinations, state->migration_positions,
				particle_count_,
				solver_.get_Nx(), solver_.get_Ny(), solver_.get_Nz(),
				solver_.get_Dx(), solver_.get_Dy(), solver_.get_Dz(), d,
				domain.get_Nx(), domain.get_Ny(), domain.get_Nz(),
				domain.get_Ox(), domain.get_Oy(), domain.get_Oz());
			state->insert = Kernel(device, state->program, particle_count_, "luw_advection_insert_migrants",
				state->incoming_ids, state->incoming_positions,
				(ulong)0ull, particle_count_, state->positions,
				state->termination_steps, state->statuses);
			domains_.push_back(std::move(state));
		}
	}

	void initialize_domain_data() {
		if(config_.mode == Mode::Automatic) {
			for(uint d = 0u; d < (uint)domains_.size(); ++d) {
				DomainState& state = *domains_[d];
				Device& device = state.domain->get_device_mutable();
				state.release_steps = std::make_unique<Memory<ulong>>(device, (ulong)automatic_release_steps_.size(), 1u, true, true, 0ull);
				std::copy(automatic_release_steps_.begin(), automatic_release_steps_.end(), state.release_steps->data());
				state.release_steps->write_to_device();
				state.initialize_regular = Kernel(device, state.program, particle_count_, "luw_advection_initialize_regular",
					state.positions, state.birth_steps, state.death_steps,
					state.termination_steps, state.statuses, *state.release_steps,
					(ulong)automatic_release_steps_.size(),
					automatic_counts_[0], automatic_counts_[1], automatic_counts_[2],
					(float)automatic_min_lattice_[0], (float)automatic_min_lattice_[1], (float)automatic_min_lattice_[2],
					(float)automatic_spacing_lattice_[0], (float)automatic_spacing_lattice_[1], (float)automatic_spacing_lattice_[2],
					(ulong)lifetime_.steps, particle_count_,
					solver_.get_Nx(), solver_.get_Ny(), solver_.get_Nz(),
					solver_.get_Dx(), solver_.get_Dy(), solver_.get_Dz(), d);
				state.initialize_regular.enqueue_run();
			}
			finish_domains();
			return;
		}
		for(uint d = 0u; d < (uint)domains_.size(); ++d) {
			DomainState& state = *domains_[d];
			std::fill(state.statuses.data(), state.statuses.data() + particle_count_, (uchar)ParticleStatus::unused);
			for(ulong id = 0ull; id < particle_count_; ++id) {
				const QuantizedParticleSeed& seed = prescribed_[(size_t)id];
				const std::array<double, 3u> p = prescribed_lattice_position(seed);
				state.birth_steps[id] = (ulong)seed.release_step;
				state.death_steps[id] = checked_death_step((ulong)seed.release_step, lifetime_);
				state.termination_steps[id] = infinite_step;
				if(owner_domain(p, solver_) != d) continue;
				state.positions[id] = (float)p[0];
				state.positions[particle_count_ + id] = (float)p[1];
				state.positions[2ull * particle_count_ + id] = (float)p[2];
				state.statuses[id] = (uchar)ParticleStatus::pending;
			}
			state.positions.write_to_device();
			state.birth_steps.write_to_device();
			state.death_steps.write_to_device();
			state.termination_steps.write_to_device();
			state.statuses.write_to_device();
		}
	}

	void migrate() {
		std::vector<std::vector<HostMigration>> incoming(domains_.size());
		for(auto& src_ptr : domains_) {
			DomainState& src = *src_ptr;
			src.migration_count.read_from_device();
			const ulong count = std::min((ulong)src.migration_count[0], particle_count_);
			if(count == 0ull) continue;
			src.migration_ids.read_from_device(0ull, count);
			src.migration_destinations.read_from_device(0ull, count);
			src.migration_positions.read_from_device(0ull, count);
			src.migration_positions.read_from_device(particle_count_, count);
			src.migration_positions.read_from_device(2ull * particle_count_, count);
			for(ulong i = 0ull; i < count; ++i) {
				const uint dest = src.migration_destinations[i];
				if(dest >= incoming.size()) throw std::runtime_error("particle migration targets invalid domain");
				incoming[dest].push_back(HostMigration{
					src.migration_ids[i],
					src.migration_positions[i],
					src.migration_positions[particle_count_ + i],
					src.migration_positions[2ull * particle_count_ + i]});
			}
			migrated_particles_ += (std::uint64_t)count;
		}
		for(uint d = 0u; d < (uint)domains_.size(); ++d) {
			DomainState& dst = *domains_[d];
			const auto& recs = incoming[d];
			const ulong count = (ulong)recs.size();
			if(count == 0ull) continue;
			for(ulong i = 0ull; i < count; ++i) {
				dst.incoming_ids[i] = recs[(size_t)i].id;
				dst.incoming_positions[i] = recs[(size_t)i].x;
				dst.incoming_positions[particle_count_ + i] = recs[(size_t)i].y;
				dst.incoming_positions[2ull * particle_count_ + i] = recs[(size_t)i].z;
			}
			dst.incoming_ids.write_to_device(0ull, count);
			dst.incoming_positions.write_to_device(0ull, count);
			dst.incoming_positions.write_to_device(particle_count_, count);
			dst.incoming_positions.write_to_device(2ull * particle_count_, count);
			dst.insert.set_ranges(count).set_parameters(2u, count).enqueue_run();
		}
		finish_domains();
	}

	void build_output_schedule() {
		output_steps_.clear();
		if(!config_.output_interval_s.has_value()) return;
		std::vector<ReleaseBatch> schedule;
		std::string error;
		if(!particle_advection::build_automatic_release_schedule(
				0.0, *config_.output_interval_s, seconds_per_step_, total_steps_, schedule, error))
			throw std::runtime_error("invalid particle output interval: " + error);
		for(const ReleaseBatch& b : schedule) output_steps_.push_back(b.step);
		std::sort(output_steps_.begin(), output_steps_.end());
		output_steps_.erase(std::unique(output_steps_.begin(), output_steps_.end()), output_steps_.end());
	}

	void finish_domains() {
		for(auto& state : domains_) state->domain->finish_queue();
	}
};

ParticleAdvection::ParticleAdvection(LBM& solver, particle_advection::Config config,
                                     ParticleAdvectionGeometry geometry, const std::uint64_t total_steps,
                                     std::filesystem::path case_directory, std::filesystem::path output_directory,
                                     std::string output_stem)
	: impl_(std::make_unique<Impl>(solver, std::move(config), geometry, total_steps,
	                               std::move(case_directory), std::move(output_directory), std::move(output_stem))) {}

ParticleAdvection::~ParticleAdvection() = default;
void ParticleAdvection::initialize() { impl_->set_seconds_per_step((double)units.si_t((ulong)1u)); impl_->initialize(); }
void ParticleAdvection::advance_after_lbm_step(const std::uint64_t step_begin) { impl_->advance(step_begin); }
void ParticleAdvection::refresh_velocity_before_lbm_step() { impl_->refresh_velocity_before_lbm_step(); }
bool ParticleAdvection::write_snapshot_if_due(const std::uint64_t step, const bool force) { return impl_->write_snapshot(step, force); }
std::uint64_t ParticleAdvection::particle_count() const { return impl_->particle_count(); }
std::uint64_t ParticleAdvection::migrated_particles() const { return impl_->migrated_particles(); }

class NestedParticleAdvection::Impl {
public:
	struct DomainState {
		LBM_Domain* domain = nullptr;
		ulong count = 0ull;
		cl::Program program;

		Memory<float> positions;
		Memory<ulong> birth_steps;
		Memory<ulong> death_steps;
		Memory<ulong> termination_steps;
		Memory<uchar> statuses;
		Memory<float> previous_velocity;

		Memory<uint> migration_count;
		Memory<ulong> migration_ids;
		Memory<uint> migration_destinations;
		Memory<float> migration_positions;

		Memory<ulong> incoming_ids;
		Memory<float> incoming_positions;
		std::unique_ptr<Memory<ulong>> release_steps;

		Kernel copy_velocity;
		Kernel initialize_regular;
		Kernel activate;
		Kernel step;
		Kernel insert;
	};

	struct LevelState {
		NestedParticleAdvectionLevel spec;
		bool has_lower_level = false;
		bool has_upper_level = false;
		float z_lo_f = -0.5f;
		float z_hi_f = 0.0f;
		double z_min_m = 0.0;
		double z_max_m = 0.0;
		float z_min_m_f = 0.0f;
		float z_max_m_f = 0.0f;
		float dt_scale = 1.0f;
		std::vector<std::unique_ptr<DomainState>> domains;
	};

	struct FaceSlice {
		LBM_Domain* domain = nullptr;
		uint x0 = 0u, y0 = 0u, nx = 0u, ny = 0u;
		uint hx = 0u, hy = 0u, local_z = 0u;
	};

	Impl(std::vector<NestedParticleAdvectionLevel> levels, Config config,
	     const double coarse_dt_s, const std::uint64_t total_coarse_steps,
	     std::filesystem::path case_directory, std::filesystem::path output_directory,
	     std::string output_stem)
		: config_(std::move(config)), coarse_dt_s_(coarse_dt_s),
		  total_coarse_steps_(total_coarse_steps),
		  case_directory_(std::move(case_directory)),
		  output_directory_(std::move(output_directory)),
		  output_stem_(std::move(output_stem)) {
		if(!config_.enabled) throw std::runtime_error("NestedParticleAdvection cannot be constructed while disabled");
		if(levels.size() < 2u) throw std::runtime_error("NestedParticleAdvection requires at least two nested levels");
		if(!(std::isfinite(coarse_dt_s_) && coarse_dt_s_ > 0.0))
			throw std::runtime_error("nested particle-advection coarse dt must be finite and positive");
		if(total_coarse_steps_ == 0u) throw std::runtime_error("nested particle advection requires at least one coarse step");
		if(config_.max_particles == 0u || config_.max_particles > (std::uint64_t)std::numeric_limits<uint>::max())
			throw std::runtime_error("culbm_advection_max_particles must fit a 32-bit OpenCL atomic queue");

		levels_.reserve(levels.size());
		std::uint32_t max_ratio = 1u;
		for(std::size_t i = 0u; i < levels.size(); ++i) {
			const NestedParticleAdvectionLevel& spec = levels[i];
			if(spec.solver == nullptr) throw std::runtime_error("nested particle-advection level has no LBM solver");
			if(!(std::isfinite(spec.spacing_m) && spec.spacing_m > 0.0))
				throw std::runtime_error("nested particle-advection level spacing must be positive");
			if(spec.ratio_to_coarse == 0u) throw std::runtime_error("nested particle-advection ratio must be positive");
			const uint nz = spec.solver->get_Nz();
			if(spec.physical_first_z >= spec.physical_end_z || spec.physical_end_z > nz)
				throw std::runtime_error("nested particle-advection physical z range is invalid");
			if(i > 0u) {
				const NestedParticleAdvectionLevel& upper = levels[i - 1u];
				if(spec.ratio_to_coarse != 2u * upper.ratio_to_coarse)
					throw std::runtime_error("nested particle advection requires 2:1 refinement between adjacent levels");
			}
			max_ratio = std::max(max_ratio, spec.ratio_to_coarse);
			LevelState state;
			state.spec = spec;
			state.has_upper_level = (i > 0u);
			state.has_lower_level = (i + 1u < levels.size());
			state.z_lo_f = state.has_lower_level ? (static_cast<float>(spec.physical_first_z) - 0.5f) : -0.5f;
			state.z_hi_f = state.has_upper_level ? (static_cast<float>(spec.physical_end_z) - 0.5f) : (static_cast<float>(nz) - 0.5f);
			state.z_min_m = spec.lattice_origin_m[2] + (double)state.z_lo_f * spec.spacing_m;
			state.z_max_m = spec.lattice_origin_m[2] + (double)state.z_hi_f * spec.spacing_m;
			state.z_min_m_f = static_cast<float>(state.z_min_m);
			state.z_max_m_f = static_cast<float>(state.z_max_m);
			levels_.push_back(std::move(state));
		}
		for(std::size_t i = 0u; i + 1u < levels_.size(); ++i) {
			levels_[i + 1u].z_max_m = levels_[i].z_min_m;
			levels_[i + 1u].z_max_m_f = levels_[i].z_min_m_f;
		}
		substeps_per_coarse_ = max_ratio;
		substep_dt_s_ = coarse_dt_s_ / static_cast<double>(substeps_per_coarse_);
		total_substeps_ = checked_multiply(total_coarse_steps_, (std::uint64_t)substeps_per_coarse_, "nested particle substeps");
		for(LevelState& lvl : levels_) {
			lvl.dt_scale = static_cast<float>(lvl.spec.ratio_to_coarse) / static_cast<float>(substeps_per_coarse_);
		}
	}

	void initialize() {
		if(initialized_) return;
		std::string error;
		if(!particle_advection::lifetime_steps_floor(config_.lifetime_s, substep_dt_s_, lifetime_, error))
			throw std::runtime_error(error);
		if(!lifetime_.infinite && lifetime_.steps > std::numeric_limits<std::uint64_t>::max() - total_substeps_)
			throw std::runtime_error("finite particle lifetime extends beyond uint64 substep range");
		if(config_.mode == Mode::Prescribed) prepare_prescribed();
		else prepare_automatic();
		if(particle_count_ == 0ull) throw std::runtime_error("nested particle-advection plan contains no particles");
		if(particle_count_ > (ulong)config_.max_particles)
			throw std::runtime_error("nested particle-advection plan exceeds culbm_advection_max_particles");

		allocate_levels();
		prepare_all_level_velocities();
		initialize_level_data();
		for(LevelState& lvl : levels_) {
			for(auto& state : lvl.domains) {
				state->copy_velocity.enqueue_run();
				state->activate.set_parameters(6u, (ulong)0ull).enqueue_run();
			}
		}
		finish_all_levels();
		build_output_schedule();
		initialized_ = true;
	}

	void refresh_velocity_before_coarse_step() {
		if(!initialized_) throw std::runtime_error("nested particle advection must be initialized first");
		prepare_all_level_velocities();
		for(LevelState& lvl : levels_)
			for(auto& state : lvl.domains) state->copy_velocity.enqueue_run();
		finish_all_levels();
	}

	void advance_after_coarse_step(const std::uint64_t coarse_step_begin) {
		if(!initialized_) throw std::runtime_error("nested particle advection must be initialized before advancing");
		if(coarse_step_begin >= total_coarse_steps_) throw std::runtime_error("nested particle coarse step out of range");
		prepare_all_level_velocities();
		const float dt_frac = 1.0f / static_cast<float>(substeps_per_coarse_);
		const ulong base_substep = (ulong)coarse_step_begin * (ulong)substeps_per_coarse_;
		for(std::uint32_t s = 0u; s < substeps_per_coarse_; ++s) {
			const ulong substep_begin = base_substep + (ulong)s;
			const ulong substep_end = substep_begin + 1ull;
			const float tau_begin = static_cast<float>(s) / static_cast<float>(substeps_per_coarse_);
			for(LevelState& lvl : levels_) {
				for(auto& state : lvl.domains) {
					state->migration_count[0] = 0u;
					state->migration_count.enqueue_write_to_device();
					state->step.set_parameters(9u, substep_begin, tau_begin, dt_frac, lvl.dt_scale).enqueue_run();
				}
			}
			finish_all_levels();
			migrate(substep_end);
			for(LevelState& lvl : levels_)
				for(auto& state : lvl.domains)
					state->activate.set_parameters(6u, substep_end).enqueue_run();
			finish_all_levels();
		}
		for(LevelState& lvl : levels_)
			for(auto& state : lvl.domains) state->copy_velocity.enqueue_run();
		finish_all_levels();
	}

	bool write_snapshot(const std::uint64_t coarse_step, const bool force) {
		if(!initialized_) return false;
		if(last_snapshot_step_.has_value() && *last_snapshot_step_ == coarse_step) return false;
		bool due = force;
		while(next_output_ < output_steps_.size() && output_steps_[next_output_] < coarse_step) ++next_output_;
		if(next_output_ < output_steps_.size() && output_steps_[next_output_] == coarse_step) { due = true; ++next_output_; }
		if(!due) return false;

		struct SnapshotRow {
			bool seen = false;
			std::size_t level_index = 0u;
			ParticleStatus status = ParticleStatus::unused;
			ulong termination = infinite_step;
			float x = 0.0f, y = 0.0f, z = 0.0f;
		};
		std::vector<SnapshotRow> rows((size_t)particle_count_);
		levels_.front().domains.front()->birth_steps.read_from_device();
		const ulong* const births = levels_.front().domains.front()->birth_steps.data();
		for(std::size_t li = 0u; li < levels_.size(); ++li) {
			for(auto& state : levels_[li].domains) {
				state->statuses.read_from_device();
				state->termination_steps.read_from_device();
				state->positions.read_from_device();
				for(ulong id = 0ull; id < particle_count_; ++id) {
					const ParticleStatus st = (ParticleStatus)state->statuses[id];
					if(st == ParticleStatus::unused) continue;
					SnapshotRow& row = rows[(size_t)id];
					if(row.seen) throw std::runtime_error("nested particle slot owned by more than one level/domain");
					row.seen = true;
					row.level_index = li;
					row.status = st;
					row.termination = state->termination_steps[id];
					row.x = state->positions[id];
					row.y = state->positions[particle_count_ + id];
					row.z = state->positions[2ull * particle_count_ + id];
				}
			}
		}

		const std::uint64_t current_substep = coarse_step * (std::uint64_t)substeps_per_coarse_;
		std::filesystem::create_directories(output_directory_);
		const std::filesystem::path path = output_directory_ / (output_stem_ + "_particles_" + std::to_string(coarse_step) + ".csv");
		std::ofstream output(path, std::ios::out | std::ios::trunc);
		if(!output.is_open()) throw std::runtime_error("could not open nested particle snapshot '" + path.string() + "'");
		output << "id,x_m,y_m,z_m,release_time_s,age_s,status,termination_time_s\n";
		output << std::setprecision(10);
		for(ulong id = 0ull; id < particle_count_; ++id) {
			const SnapshotRow& row = rows[(size_t)id];
			if(!row.seen) throw std::runtime_error("nested particle slot has no owning level/domain");
			const NestedParticleAdvectionLevel& spec = levels_[row.level_index].spec;
			const double x_m = spec.lattice_origin_m[0] + (double)row.x * spec.spacing_m;
			const double y_m = spec.lattice_origin_m[1] + (double)row.y * spec.spacing_m;
			const double z_m = spec.lattice_origin_m[2] + (double)row.z * spec.spacing_m;
			const ulong birth = births[id];
			const ulong age_end = row.termination != infinite_step
				? row.termination : (ulong)std::max<std::uint64_t>(current_substep, (std::uint64_t)birth);
			const double age_s = age_end > birth ? (double)(age_end - birth) * substep_dt_s_ : 0.0;
			output << (std::uint64_t)id << ',' << x_m << ',' << y_m << ',' << z_m << ','
			       << (double)birth * substep_dt_s_ << ',' << age_s << ',' << status_name(row.status) << ',';
			if(row.termination != infinite_step) output << (double)row.termination * substep_dt_s_;
			output << '\n';
		}
		output.close();
		last_snapshot_step_ = coarse_step;
		print_info("Particle snapshot \"" + path.string() + "\" saved.");
		return true;
	}

	std::uint64_t particle_count() const { return (std::uint64_t)particle_count_; }
	std::uint64_t migrated_particles() const { return migrated_particles_; }
	std::uint64_t level_migrated_particles() const { return level_migrated_particles_; }
	std::uint32_t substeps_per_coarse_step() const { return substeps_per_coarse_; }
	double substep_dt_s() const { return substep_dt_s_; }

private:
	Config config_;
	double coarse_dt_s_ = 0.0;
	std::uint64_t total_coarse_steps_ = 0u;
	std::uint32_t substeps_per_coarse_ = 1u;
	double substep_dt_s_ = 0.0;
	std::uint64_t total_substeps_ = 0u;
	std::filesystem::path case_directory_;
	std::filesystem::path output_directory_;
	std::string output_stem_;
	LifetimeSteps lifetime_{};
	ulong particle_count_ = 0ull;
	bool initialized_ = false;
	std::uint64_t migrated_particles_ = 0u;
	std::uint64_t level_migrated_particles_ = 0u;

	std::vector<LevelState> levels_;
	std::vector<QuantizedParticleSeed> prescribed_;
	std::vector<ulong> automatic_release_steps_;
	std::array<double, 3u> automatic_min_m_{};
	std::array<double, 3u> automatic_spacing_m_{};
	std::array<uint, 3u> automatic_counts_{};
	std::vector<std::uint64_t> output_steps_;
	std::size_t next_output_ = 0u;
	std::optional<std::uint64_t> last_snapshot_step_;

	double global_x_min_m() const { const auto& c = levels_.front().spec; return c.lattice_origin_m[0] - 0.5 * c.spacing_m; }
	double global_x_max_m() const { const auto& c = levels_.front().spec; return c.lattice_origin_m[0] + ((double)c.solver->get_Nx() - 0.5) * c.spacing_m; }
	double global_y_min_m() const { const auto& c = levels_.front().spec; return c.lattice_origin_m[1] - 0.5 * c.spacing_m; }
	double global_y_max_m() const { const auto& c = levels_.front().spec; return c.lattice_origin_m[1] + ((double)c.solver->get_Ny() - 0.5) * c.spacing_m; }
	double global_z_min_m() const { return levels_.back().z_min_m; }
	double global_z_max_m() const { return levels_.front().z_max_m; }

	bool find_owning_level(const std::array<double, 3u>& pos_m, std::size_t& out_level, std::array<double, 3u>& out_lat) const {
		if(!(std::isfinite(pos_m[0]) && std::isfinite(pos_m[1]) && std::isfinite(pos_m[2]))) return false;
		if(pos_m[0] < global_x_min_m() || pos_m[0] >= global_x_max_m() ||
		   pos_m[1] < global_y_min_m() || pos_m[1] >= global_y_max_m() ||
		   pos_m[2] < global_z_min_m() || pos_m[2] >= global_z_max_m()) return false;
		for(std::size_t li = 0u; li < levels_.size(); ++li) {
			const LevelState& lvl = levels_[li];
			if((lvl.has_lower_level && pos_m[2] < lvl.z_min_m) ||
			   (lvl.has_upper_level && pos_m[2] >= lvl.z_max_m)) continue;
			const float xf = clamp_float_half_open((pos_m[0] - lvl.spec.lattice_origin_m[0]) / lvl.spec.spacing_m, -0.5f, (float)lvl.spec.solver->get_Nx() - 0.5f);
			const float yf = clamp_float_half_open((pos_m[1] - lvl.spec.lattice_origin_m[1]) / lvl.spec.spacing_m, -0.5f, (float)lvl.spec.solver->get_Ny() - 0.5f);
			const float zf = clamp_float_half_open((pos_m[2] - lvl.spec.lattice_origin_m[2]) / lvl.spec.spacing_m, lvl.z_lo_f, lvl.z_hi_f);
			out_level = li;
			out_lat = { (double)xf, (double)yf, (double)zf };
			return true;
		}
		return false;
	}

	static std::vector<FaceSlice> find_face_slices(LBM& solver, const uint z_global) {
		const uint dx_c = solver.get_Dx(), dy_c = solver.get_Dy(), dz_c = solver.get_Dz();
		const uint nx_i = solver.get_Nx() / dx_c, ny_i = solver.get_Ny() / dy_c, nz_i = solver.get_Nz() / dz_c;
		std::vector<FaceSlice> res;
		for(uint d = 0u; d < solver.get_D(); ++d) {
			const uint dom_x = (d % (dx_c * dy_c)) % dx_c;
			const uint dom_y = (d % (dx_c * dy_c)) / dx_c;
			const uint dom_z = d / (dx_c * dy_c);
			const uint z0 = dom_z * nz_i;
			if(z_global < z0 || z_global >= z0 + nz_i) continue;
			FaceSlice s;
			s.domain = solver.lbm_domain[d];
			s.x0 = dom_x * nx_i; s.y0 = dom_y * ny_i; s.nx = nx_i; s.ny = ny_i;
			s.hx = dx_c > 1u ? 1u : 0u; s.hy = dy_c > 1u ? 1u : 0u;
			s.local_z = (z_global - z0) + (dz_c > 1u ? 1u : 0u);
			res.push_back(s);
		}
		return res;
	}

	void sync_interface_ghost_velocities(const std::size_t upper_li, const std::size_t lower_li) {
		const auto& u_spec = levels_[upper_li].spec;
		const auto& l_spec = levels_[lower_li].spec;
		LBM& u_solver = *u_spec.solver;
		LBM& l_solver = *l_spec.solver;
		const uint c_nx = u_solver.get_Nx(), c_ny = u_solver.get_Ny();
		const uint f_nx = l_solver.get_Nx();

		auto read_plane = [](LBM& s, uint z_global, std::vector<float>& ux, std::vector<float>& uy,
		                     std::vector<float>& uz, std::vector<uchar>& fl) {
			const uint nx = s.get_Nx(), ny = s.get_Ny();
			const std::size_t n = (std::size_t)nx * (std::size_t)ny;
			ux.assign(n, 0.0f); uy.assign(n, 0.0f); uz.assign(n, 0.0f); fl.assign(n, 0u);
			const auto slices = find_face_slices(s, z_global);
			for(const FaceSlice& sl : slices) {
				const ulong pc = (ulong)sl.domain->get_Nx() * (ulong)sl.domain->get_Ny();
				const ulong base = (ulong)sl.local_z * pc;
				const ulong tot = sl.domain->get_N();
				sl.domain->u.enqueue_read_from_device(base, pc);
				sl.domain->u.enqueue_read_from_device(tot + base, pc);
				sl.domain->u.enqueue_read_from_device(2ull * tot + base, pc);
				sl.domain->flags.enqueue_read_from_device(base, pc);
			}
			for(const FaceSlice& sl : slices) sl.domain->finish_queue();
			for(const FaceSlice& sl : slices) {
				const ulong lnx = sl.domain->get_Nx(), lny = sl.domain->get_Ny();
				for(uint y = 0u; y < sl.ny; ++y) {
					for(uint x = 0u; x < sl.nx; ++x) {
						const ulong loc = (ulong)(sl.hx + x) + ((ulong)(sl.hy + y) + (ulong)sl.local_z * lny) * lnx;
						const std::size_t g = (std::size_t)(sl.x0 + x) + (std::size_t)(sl.y0 + y) * (std::size_t)nx;
						ux[g] = sl.domain->u.x[loc]; uy[g] = sl.domain->u.y[loc]; uz[g] = sl.domain->u.z[loc];
						fl[g] = sl.domain->flags[loc];
					}
				}
			}
		};
		auto write_vel_plane = [](LBM& s, uint z_global, const std::vector<float>& ux,
		                          const std::vector<float>& uy, const std::vector<float>& uz) {
			const uint nx = s.get_Nx();
			const auto slices = find_face_slices(s, z_global);
			for(const FaceSlice& sl : slices) {
				const ulong lnx = sl.domain->get_Nx(), lny = sl.domain->get_Ny();
				const ulong pc = lnx * lny;
				const ulong base = (ulong)sl.local_z * pc;
				const ulong tot = sl.domain->get_N();
				for(uint y = 0u; y < sl.ny; ++y) {
					for(uint x = 0u; x < sl.nx; ++x) {
						const ulong loc = (ulong)(sl.hx + x) + ((ulong)(sl.hy + y) + (ulong)sl.local_z * lny) * lnx;
						const std::size_t g = (std::size_t)(sl.x0 + x) + (std::size_t)(sl.y0 + y) * (std::size_t)nx;
						sl.domain->u.x[loc] = ux[g]; sl.domain->u.y[loc] = uy[g]; sl.domain->u.z[loc] = uz[g];
					}
				}
				sl.domain->u.enqueue_write_to_device(base, pc);
				sl.domain->u.enqueue_write_to_device(tot + base, pc);
				sl.domain->u.enqueue_write_to_device(2ull * tot + base, pc);
			}
			for(const FaceSlice& sl : slices) sl.domain->finish_queue();
		};

		std::vector<float> cd_ux, cd_uy, cd_uz, cg_ux, cg_uy, cg_uz;
		std::vector<float> fd_ux, fd_uy, fd_uz, fg_ux, fg_uy, fg_uz;
		std::vector<uchar> cd_fl, cg_fl, fd_fl, fg_fl;
		read_plane(u_solver, u_spec.physical_first_z, cd_ux, cd_uy, cd_uz, cd_fl);
		read_plane(u_solver, u_spec.lower_ghost_z, cg_ux, cg_uy, cg_uz, cg_fl);
		read_plane(l_solver, l_spec.physical_end_z - 1u, fd_ux, fd_uy, fd_uz, fd_fl);
		read_plane(l_solver, l_spec.upper_ghost_z, fg_ux, fg_uy, fg_uz, fg_fl);

		for(uint cy = 0u; cy < c_ny; ++cy) {
			for(uint cx = 0u; cx < c_nx; ++cx) {
				const std::size_t ci = (std::size_t)cx + (std::size_t)cy * (std::size_t)c_nx;
				if((cg_fl[ci] & (uchar)3u) == 0u) {
					float sx = 0.0f, sy = 0.0f, sz = 0.0f;
					uint open = 0u;
					for(uint oy = 0u; oy < 2u; ++oy) {
						for(uint ox = 0u; ox < 2u; ++ox) {
							const std::size_t fi = (std::size_t)(2u * cx + ox) + (std::size_t)(2u * cy + oy) * (std::size_t)f_nx;
							if((fd_fl[fi] & (uchar)1u) == 0u) { sx += fd_ux[fi]; sy += fd_uy[fi]; sz += fd_uz[fi]; ++open; }
						}
					}
					if(open > 0u) { const float inv = 1.0f / (float)open; cg_ux[ci] = sx * inv; cg_uy[ci] = sy * inv; cg_uz[ci] = sz * inv; }
					else { cg_ux[ci] = cg_uy[ci] = cg_uz[ci] = 0.0f; }
				}
				const bool cd_open = (cd_fl[ci] & (uchar)1u) == 0u;
				const float ux = cd_open ? cd_ux[ci] : 0.0f, uy = cd_open ? cd_uy[ci] : 0.0f, uz = cd_open ? cd_uz[ci] : 0.0f;
				for(uint oy = 0u; oy < 2u; ++oy) {
					for(uint ox = 0u; ox < 2u; ++ox) {
						const std::size_t fi = (std::size_t)(2u * cx + ox) + (std::size_t)(2u * cy + oy) * (std::size_t)f_nx;
						if((fg_fl[fi] & (uchar)3u) == 0u) { fg_ux[fi] = ux; fg_uy[fi] = uy; fg_uz[fi] = uz; }
					}
				}
			}
		}
		write_vel_plane(u_solver, u_spec.lower_ghost_z, cg_ux, cg_uy, cg_uz);
		write_vel_plane(l_solver, l_spec.upper_ghost_z, fg_ux, fg_uy, fg_uz);
	}

	void prepare_all_level_velocities() {
		for(LevelState& lvl : levels_) lvl.spec.solver->prepare_advection();
		for(std::size_t i = 0u; i + 1u < levels_.size(); ++i) sync_interface_ghost_velocities(i, i + 1u);
		for(LevelState& lvl : levels_) {
			if(lvl.spec.solver->get_D() > 1u) lvl.spec.solver->prepare_advection();
		}
		finish_all_levels();
	}

	void prepare_prescribed() {
		std::filesystem::path path = config_.particle_file;
		if(path.is_relative()) path = case_directory_ / path;
		std::vector<particle_advection::ParticleSeed> seeds;
		ParticleFileInfo info;
		std::string error;
		if(!particle_advection::read_particle_file(path, config_.release_time_s, seeds, error, &info))
			throw std::runtime_error(error);
		if(!particle_advection::quantize_particle_releases(seeds, substep_dt_s_, prescribed_, error))
			throw std::runtime_error(error);
		particle_count_ = (ulong)prescribed_.size();
		for(const QuantizedParticleSeed& seed : prescribed_) {
			if(seed.release_step > total_substeps_)
				throw std::runtime_error(path.string() + ":" + std::to_string(seed.source_line) + ": particle release is after final frame");
			std::size_t lvl = 0u;
			std::array<double, 3u> lat{};
			if(!find_owning_level(seed.position_m, lvl, lat))
				throw std::runtime_error(path.string() + ":" + std::to_string(seed.source_line) + ": particle position is outside nested hierarchy");
		}
	}

	void prepare_automatic() {
		if(!config_.release_interval_s.has_value() || !config_.automatic_spacing_m.has_value())
			throw std::runtime_error("automatic particle advection requires interval and spacing");
		std::vector<ReleaseBatch> schedule;
		std::string error;
		if(!particle_advection::build_automatic_release_schedule(
				config_.release_time_s.value_or(0.0), *config_.release_interval_s,
				substep_dt_s_, total_substeps_, schedule, error, config_.max_particles))
			throw std::runtime_error(error);
		for(const ReleaseBatch& b : schedule)
			for(std::uint64_t i = 0u; i < b.multiplicity; ++i) automatic_release_steps_.push_back((ulong)b.step);
		if(automatic_release_steps_.empty())
			throw std::runtime_error("automatic release schedule has no event inside this run");

		std::array<double, 3u> minimum_m{}, maximum_m{};
		if(config_.automatic_min_m.has_value()) {
			minimum_m = *config_.automatic_min_m;
			maximum_m = *config_.automatic_max_m;
		} else {
			const auto& coarse = levels_.front().spec;
			const auto& finest = levels_.back().spec;
			if(coarse.solver->get_Nx() < 3u || coarse.solver->get_Ny() < 3u)
				throw std::runtime_error("automatic nested particle seeding needs at least 3 coarse cells in x/y");
			minimum_m[0] = coarse.lattice_origin_m[0] + coarse.spacing_m;
			maximum_m[0] = coarse.lattice_origin_m[0] + (double)(coarse.solver->get_Nx() - 2u) * coarse.spacing_m;
			minimum_m[1] = coarse.lattice_origin_m[1] + coarse.spacing_m;
			maximum_m[1] = coarse.lattice_origin_m[1] + (double)(coarse.solver->get_Ny() - 2u) * coarse.spacing_m;
			minimum_m[2] = finest.lattice_origin_m[2] + (double)finest.physical_first_z * finest.spacing_m;
			maximum_m[2] = coarse.lattice_origin_m[2] + (double)(coarse.physical_end_z - 1u) * coarse.spacing_m;
		}
		const std::array<double, 3u> gmin = { global_x_min_m(), global_y_min_m(), global_z_min_m() };
		const std::array<double, 3u> gmax = { global_x_max_m(), global_y_max_m(), global_z_max_m() };
		for(std::size_t a = 0u; a < 3u; ++a) {
			if(minimum_m[a] < gmin[a] || minimum_m[a] >= gmax[a] || maximum_m[a] < gmin[a] || maximum_m[a] >= gmax[a])
				throw std::runtime_error(std::string("automatic ") + "xyz"[a] + " bounds are outside nested hierarchy");
			automatic_min_m_[a] = minimum_m[a];
			automatic_spacing_m_[a] = (*config_.automatic_spacing_m)[a];
			automatic_counts_[a] = regular_count(minimum_m[a], maximum_m[a], automatic_spacing_m_[a], "xyz"[a]);
		}
		const std::uint64_t pts_xy = checked_multiply(automatic_counts_[0], automatic_counts_[1], "automatic points");
		const std::uint64_t pts = checked_multiply(pts_xy, automatic_counts_[2], "automatic points");
		particle_count_ = (ulong)checked_multiply(pts, automatic_release_steps_.size(), "automatic particle count");
	}

	void allocate_levels() {
		const string adv_code = opencl_c_luw_advection_kernels();
		const int method = integrator_method_code(config_.integrator);
		for(LevelState& lvl : levels_) {
			LBM& solver = *lvl.spec.solver;
			lvl.domains.reserve(solver.get_D());
			for(uint d = 0u; d < solver.get_D(); ++d) {
				LBM_Domain& domain = *solver.lbm_domain[d];
				Device& device = domain.get_device_mutable();
				auto state = std::make_unique<DomainState>();
				state->domain = &domain;
				state->count = particle_count_;
				state->program = device.build_auxiliary_program(adv_code, false);

				state->positions = Memory<float>(device, particle_count_, 3u, true, true, 0.0f);
				state->birth_steps = Memory<ulong>(device, particle_count_, 1u, true, true, 0ull);
				state->death_steps = Memory<ulong>(device, particle_count_, 1u, true, true, infinite_step);
				state->termination_steps = Memory<ulong>(device, particle_count_, 1u, true, true, infinite_step);
				state->statuses = Memory<uchar>(device, particle_count_, 1u, true, true, (uchar)ParticleStatus::unused);
				state->previous_velocity = Memory<float>(device, domain.get_N(), 3u, false, true, 0.0f);
				state->migration_count = Memory<uint>(device, 1ull, 1u, true, true, 0u);
				state->migration_ids = Memory<ulong>(device, particle_count_, 1u, true, true, 0ull);
				state->migration_destinations = Memory<uint>(device, particle_count_, 1u, true, true, 0u);
				state->migration_positions = Memory<float>(device, particle_count_, 3u, true, true, 0.0f);
				state->incoming_ids = Memory<ulong>(device, particle_count_, 1u, true, true, 0ull);
				state->incoming_positions = Memory<float>(device, particle_count_, 3u, true, true, 0.0f);

				const ulong vel_floats = 3ull * domain.get_N();
				state->copy_velocity = Kernel(device, state->program, vel_floats, "luw_advection_copy_velocity",
					state->previous_velocity, domain.u, vel_floats);
				state->activate = Kernel(device, state->program, particle_count_, "luw_advection_nested_activate",
					state->positions, state->birth_steps, state->death_steps,
					state->termination_steps, state->statuses, domain.flags,
					(ulong)0ull, particle_count_, lvl.z_lo_f, lvl.z_hi_f,
					solver.get_Nx(), solver.get_Ny(), solver.get_Nz(),
					solver.get_Dx(), solver.get_Dy(), solver.get_Dz(), d,
					domain.get_Nx(), domain.get_Ny(), domain.get_Nz(),
					domain.get_Ox(), domain.get_Oy(), domain.get_Oz());
				state->step = Kernel(device, state->program, particle_count_, "luw_advection_nested_step",
					method, state->positions, state->birth_steps, state->death_steps,
					state->termination_steps, state->statuses,
					state->previous_velocity, domain.u, domain.flags,
					(ulong)0ull, 0.0f, 1.0f, lvl.dt_scale,
					lvl.z_lo_f, lvl.z_hi_f,
					lvl.has_lower_level ? 1u : 0u, lvl.has_upper_level ? 1u : 0u,
					state->migration_count, state->migration_ids,
					state->migration_destinations, state->migration_positions,
					particle_count_,
					solver.get_Nx(), solver.get_Ny(), solver.get_Nz(),
					solver.get_Dx(), solver.get_Dy(), solver.get_Dz(), d,
					domain.get_Nx(), domain.get_Ny(), domain.get_Nz(),
					domain.get_Ox(), domain.get_Oy(), domain.get_Oz());
				state->insert = Kernel(device, state->program, particle_count_, "luw_advection_nested_insert_migrants",
					state->incoming_ids, state->incoming_positions,
					(ulong)0ull, particle_count_, (ulong)0ull,
					state->positions, state->death_steps,
					state->termination_steps, state->statuses, domain.flags,
					domain.get_Nx(), domain.get_Ny(), domain.get_Nz(),
					domain.get_Ox(), domain.get_Oy(), domain.get_Oz());
				lvl.domains.push_back(std::move(state));
			}
		}
	}

	void initialize_level_data() {
		if(config_.mode == Mode::Automatic) {
			for(std::size_t li = 0u; li < levels_.size(); ++li) {
				LevelState& lvl = levels_[li];
				LBM& solver = *lvl.spec.solver;
				for(uint d = 0u; d < (uint)lvl.domains.size(); ++d) {
					DomainState& state = *lvl.domains[d];
					Device& device = state.domain->get_device_mutable();
					state.release_steps = std::make_unique<Memory<ulong>>(device, (ulong)automatic_release_steps_.size(), 1u, true, true, 0ull);
					std::copy(automatic_release_steps_.begin(), automatic_release_steps_.end(), state.release_steps->data());
					state.release_steps->write_to_device();
					state.initialize_regular = Kernel(device, state.program, particle_count_, "luw_advection_nested_initialize_regular",
						state.positions, state.birth_steps, state.death_steps,
						state.termination_steps, state.statuses, *state.release_steps,
						(ulong)automatic_release_steps_.size(),
						automatic_counts_[0], automatic_counts_[1], automatic_counts_[2],
						(float)automatic_min_m_[0], (float)automatic_min_m_[1], (float)automatic_min_m_[2],
						(float)automatic_spacing_m_[0], (float)automatic_spacing_m_[1], (float)automatic_spacing_m_[2],
						(float)lvl.spec.lattice_origin_m[0], (float)lvl.spec.lattice_origin_m[1],
						(float)lvl.spec.lattice_origin_m[2], (float)lvl.spec.spacing_m,
						lvl.z_min_m_f, lvl.z_max_m_f, lvl.z_lo_f, lvl.z_hi_f,
						lvl.has_lower_level ? 1u : 0u, lvl.has_upper_level ? 1u : 0u,
						(ulong)lifetime_.steps, particle_count_,
						solver.get_Nx(), solver.get_Ny(), solver.get_Nz(),
						solver.get_Dx(), solver.get_Dy(), solver.get_Dz(), d);
					state.initialize_regular.enqueue_run();
				}
			}
			finish_all_levels();
			return;
		}
		std::vector<std::size_t> seed_levels((size_t)particle_count_, 0u);
		std::vector<uint> seed_domains((size_t)particle_count_, 0u);
		std::vector<std::array<float, 3u>> seed_pos((size_t)particle_count_);
		for(ulong id = 0ull; id < particle_count_; ++id) {
			std::size_t lvl = 0u;
			std::array<double, 3u> lat{};
			if(!find_owning_level(prescribed_[(size_t)id].position_m, lvl, lat))
				throw std::runtime_error("prescribed nested particle failed level assignment");
			seed_levels[(size_t)id] = lvl;
			seed_domains[(size_t)id] = owner_domain(lat, *levels_[lvl].spec.solver);
			seed_pos[(size_t)id] = { (float)lat[0], (float)lat[1], (float)lat[2] };
		}
		for(std::size_t li = 0u; li < levels_.size(); ++li) {
			for(uint d = 0u; d < (uint)levels_[li].domains.size(); ++d) {
				DomainState& state = *levels_[li].domains[d];
				std::fill(state.statuses.data(), state.statuses.data() + particle_count_, (uchar)ParticleStatus::unused);
				for(ulong id = 0ull; id < particle_count_; ++id) {
					const QuantizedParticleSeed& seed = prescribed_[(size_t)id];
					state.birth_steps[id] = (ulong)seed.release_step;
					state.death_steps[id] = checked_death_step((ulong)seed.release_step, lifetime_);
					state.termination_steps[id] = infinite_step;
					if(seed_levels[(size_t)id] != li || seed_domains[(size_t)id] != d) continue;
					state.positions[id] = seed_pos[(size_t)id][0];
					state.positions[particle_count_ + id] = seed_pos[(size_t)id][1];
					state.positions[2ull * particle_count_ + id] = seed_pos[(size_t)id][2];
					state.statuses[id] = (uchar)ParticleStatus::pending;
				}
				state.positions.write_to_device();
				state.birth_steps.write_to_device();
				state.death_steps.write_to_device();
				state.termination_steps.write_to_device();
				state.statuses.write_to_device();
			}
		}
	}

	void migrate(const ulong substep_end) {
		std::vector<std::vector<std::vector<HostMigration>>> incoming(levels_.size());
		for(std::size_t li = 0u; li < levels_.size(); ++li) incoming[li].resize(levels_[li].domains.size());
		bool any = false;
		for(std::size_t src_li = 0u; src_li < levels_.size(); ++src_li) {
			LevelState& src_lvl = levels_[src_li];
			for(auto& src_ptr : src_lvl.domains) {
				DomainState& src = *src_ptr;
				src.migration_count.read_from_device();
				const ulong count = std::min((ulong)src.migration_count[0], particle_count_);
				if(count == 0ull) continue;
				any = true;
				src.migration_ids.read_from_device(0ull, count);
				src.migration_destinations.read_from_device(0ull, count);
				src.migration_positions.read_from_device(0ull, count);
				src.migration_positions.read_from_device(particle_count_, count);
				src.migration_positions.read_from_device(2ull * particle_count_, count);
				for(ulong i = 0ull; i < count; ++i) {
					const ulong id = src.migration_ids[i];
					const uint dest = src.migration_destinations[i];
					const float sx = src.migration_positions[i];
					const float sy = src.migration_positions[particle_count_ + i];
					const float sz = src.migration_positions[2ull * particle_count_ + i];
					if(dest == kMigrateUpSentinel || dest == kMigrateDownSentinel) {
						const bool going_up = (dest == kMigrateUpSentinel);
						const double z_m = src_lvl.spec.lattice_origin_m[2] + (double)sz * src_lvl.spec.spacing_m;
						std::size_t dst_li = going_up ? (src_li - 1u) : (src_li + 1u);
						if(going_up) { while(dst_li > 0u && z_m >= levels_[dst_li].z_max_m) --dst_li; }
						else { while(dst_li + 1u < levels_.size() && z_m < levels_[dst_li].z_min_m) ++dst_li; }
						const LevelState& dst_lvl = levels_[dst_li];
						const double scale = (double)dst_lvl.spec.ratio_to_coarse / (double)src_lvl.spec.ratio_to_coarse;
						const double x_dst = ((double)sx + 0.5) * scale - 0.5;
						const double y_dst = ((double)sy + 0.5) * scale - 0.5;
						const double z_agl = src_lvl.spec.z_begin_agl_m +
							((double)sz - (double)src_lvl.spec.physical_first_z + 0.5) * src_lvl.spec.spacing_m;
						const double z_dst = (z_agl - dst_lvl.spec.z_begin_agl_m) / dst_lvl.spec.spacing_m +
							(double)dst_lvl.spec.physical_first_z - 0.5;
						const float xf = clamp_float_half_open(x_dst, -0.5f, (float)dst_lvl.spec.solver->get_Nx() - 0.5f);
						const float yf = clamp_float_half_open(y_dst, -0.5f, (float)dst_lvl.spec.solver->get_Ny() - 0.5f);
						float zf = static_cast<float>(z_dst);
						if(going_up && zf < dst_lvl.z_lo_f) zf = dst_lvl.z_lo_f;
						else if(!going_up && zf >= dst_lvl.z_hi_f) zf = std::nextafter(dst_lvl.z_hi_f, dst_lvl.z_lo_f);
						zf = clamp_float_half_open(zf, dst_lvl.z_lo_f, dst_lvl.z_hi_f);
						const uint dst_dom = owner_domain({ (double)xf, (double)yf, (double)zf }, *dst_lvl.spec.solver);
						incoming[dst_li][dst_dom].push_back(HostMigration{ id, xf, yf, zf });
						++level_migrated_particles_;
					} else {
						if(dest >= incoming[src_li].size()) throw std::runtime_error("invalid nested intra-level domain");
						incoming[src_li][dest].push_back(HostMigration{ id, sx, sy, sz });
					}
				}
				migrated_particles_ += (std::uint64_t)count;
			}
		}
		if(!any) return;
		for(std::size_t li = 0u; li < levels_.size(); ++li) {
			for(uint d = 0u; d < (uint)levels_[li].domains.size(); ++d) {
				DomainState& dst = *levels_[li].domains[d];
				const auto& recs = incoming[li][d];
				const ulong count = (ulong)recs.size();
				if(count == 0ull) continue;
				for(ulong i = 0ull; i < count; ++i) {
					dst.incoming_ids[i] = recs[(size_t)i].id;
					dst.incoming_positions[i] = recs[(size_t)i].x;
					dst.incoming_positions[particle_count_ + i] = recs[(size_t)i].y;
					dst.incoming_positions[2ull * particle_count_ + i] = recs[(size_t)i].z;
				}
				dst.incoming_ids.write_to_device(0ull, count);
				dst.incoming_positions.write_to_device(0ull, count);
				dst.incoming_positions.write_to_device(particle_count_, count);
				dst.incoming_positions.write_to_device(2ull * particle_count_, count);
				dst.insert.set_ranges(count).set_parameters(2u, count).set_parameters(4u, substep_end).enqueue_run();
			}
		}
		finish_all_levels();
	}

	void build_output_schedule() {
		output_steps_.clear();
		if(!config_.output_interval_s.has_value()) return;
		std::vector<ReleaseBatch> schedule;
		std::string error;
		if(!particle_advection::build_automatic_release_schedule(
				0.0, *config_.output_interval_s, coarse_dt_s_, total_coarse_steps_, schedule, error))
			throw std::runtime_error("invalid nested particle output interval: " + error);
		for(const ReleaseBatch& b : schedule) output_steps_.push_back(b.step);
		std::sort(output_steps_.begin(), output_steps_.end());
		output_steps_.erase(std::unique(output_steps_.begin(), output_steps_.end()), output_steps_.end());
	}

	void finish_all_levels() {
		for(LevelState& lvl : levels_)
			for(auto& state : lvl.domains) state->domain->finish_queue();
	}
};

NestedParticleAdvection::NestedParticleAdvection(
	std::vector<NestedParticleAdvectionLevel> levels, particle_advection::Config config,
	const double coarse_dt_s, const std::uint64_t total_coarse_steps,
	std::filesystem::path case_directory, std::filesystem::path output_directory, std::string output_stem)
	: impl_(std::make_unique<Impl>(std::move(levels), std::move(config), coarse_dt_s, total_coarse_steps,
	                               std::move(case_directory), std::move(output_directory), std::move(output_stem))) {}

NestedParticleAdvection::~NestedParticleAdvection() = default;
void NestedParticleAdvection::initialize() { impl_->initialize(); }
void NestedParticleAdvection::refresh_velocity_before_coarse_step() { impl_->refresh_velocity_before_coarse_step(); }
void NestedParticleAdvection::advance_after_coarse_step(const std::uint64_t step) { impl_->advance_after_coarse_step(step); }
bool NestedParticleAdvection::write_snapshot_if_due(const std::uint64_t step, const bool force) { return impl_->write_snapshot(step, force); }
std::uint64_t NestedParticleAdvection::particle_count() const { return impl_->particle_count(); }
std::uint64_t NestedParticleAdvection::migrated_particles() const { return impl_->migrated_particles(); }
std::uint64_t NestedParticleAdvection::level_migrated_particles() const { return impl_->level_migrated_particles(); }
std::uint32_t NestedParticleAdvection::substeps_per_coarse_step() const { return impl_->substeps_per_coarse_step(); }
double NestedParticleAdvection::substep_dt_s() const { return impl_->substep_dt_s(); }

} // namespace luw
