#include "particle_advection.hpp"

#include "particle_advection_kernels.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace coollbm {
namespace {

using particle_advection::Config;
using particle_advection::Integrator;
using particle_advection::LifetimeSteps;
using particle_advection::Mode;
using particle_advection::ParticleFileInfo;
using particle_advection::QuantizedParticleSeed;
using particle_advection::ReleaseBatch;

constexpr ulong infinite_step = std::numeric_limits<ulong>::max();

struct HostMigration {
    ulong id = 0ull;
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

bool inside_global(const std::array<double, 3u>& p,
                   const uint nx,
                   const uint ny,
                   const uint nz) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
        p[0] >= -0.5 && p[0] < (double)nx - 0.5 &&
        p[1] >= -0.5 && p[1] < (double)ny - 0.5 &&
        p[2] >= -0.5 && p[2] < (double)nz - 0.5;
}

uint owner_axis(const double coordinate,
                const uint extent,
                const uint domains) {
    long long cell = (long long)std::floor(coordinate + 0.5);
    cell = std::max(0ll, std::min(cell, (long long)extent - 1ll));
    const uint owner = (uint)cell / (extent / domains);
    return std::min(owner, domains - 1u);
}

uint owner_domain(const std::array<double, 3u>& p, const coollbm::solver::Solver& solver) {
    const uint dx = owner_axis(p[0], solver.grid().size(0u), solver.grid().split(0u));
    const uint dy = owner_axis(p[1], solver.grid().size(1u), solver.grid().split(1u));
    const uint dz = owner_axis(p[2], solver.grid().size(2u), solver.grid().split(2u));
    return dx + (dy + dz * solver.grid().split(1u)) * solver.grid().split(0u);
}

ulong checked_death_step(const ulong birth, const LifetimeSteps& lifetime) {
    if(lifetime.infinite) return infinite_step;
    if(lifetime.steps > (std::uint64_t)(infinite_step - birth)) {
        throw std::runtime_error(
            "finite particle lifetime overflows the lattice-step range");
    }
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

const char* integrator_kernel_name(const Integrator integrator) {
    switch(integrator) {
    case Integrator::Euler: return "coollbm_advection_step_euler";
    case Integrator::HeunRk2: return "coollbm_advection_step_rk2";
    case Integrator::Rk4: return "coollbm_advection_step_rk4";
    case Integrator::Rk6: return "coollbm_advection_step_rk6";
    }
    return "coollbm_advection_step_rk4";
}

const char* nested_integrator_kernel_name(const Integrator integrator) {
    switch(integrator) {
    case Integrator::Euler: return "coollbm_advection_nested_step_euler";
    case Integrator::HeunRk2: return "coollbm_advection_nested_step_rk2";
    case Integrator::Rk4: return "coollbm_advection_nested_step_rk4";
    case Integrator::Rk6: return "coollbm_advection_nested_step_rk6";
    }
    return "coollbm_advection_nested_step_rk4";
}

constexpr uint kMigrateUpSentinel = 0xFFFFFFFDu;
constexpr uint kMigrateDownSentinel = 0xFFFFFFFEu;

float clamp_float_half_open(const double value, const float lo, const float hi) {
    float v = static_cast<float>(value);
    if(v < lo) v = lo;
    if(v >= hi) v = std::nextafter(hi, lo);
    return v;
}

std::uint64_t checked_multiply(const std::uint64_t a,
                               const std::uint64_t b,
                               const char* quantity) {
    if(a != 0u && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw std::runtime_error(std::string(quantity) + " overflows uint64");
    }
    return a * b;
}

uint regular_count(const double minimum,
                   const double maximum,
                   const double spacing,
                   const char axis) {
    if(!(std::isfinite(minimum) && std::isfinite(maximum) &&
         std::isfinite(spacing) && spacing > 0.0 && maximum >= minimum)) {
        throw std::runtime_error(
            std::string("invalid automatic ") + axis + " bounds/spacing");
    }
    const long double real_count =
        std::floor(((long double)maximum - (long double)minimum) /
                   (long double)spacing + 1.0e-12L) + 1.0L;
    if(real_count < 1.0L ||
       real_count > (long double)std::numeric_limits<uint>::max()) {
        throw std::runtime_error(
            std::string("automatic ") + axis + " point count is out of range");
    }
    return (uint)real_count;
}

} // namespace

std::uint64_t particle_advection_gpu_memory_bytes_per_device(
    const std::uint64_t particle_slots,
    const std::uint64_t local_lbm_cells,
    const std::uint64_t automatic_release_slots) {
    constexpr std::uint64_t limit =
        std::numeric_limits<std::uint64_t>::max();
    std::uint64_t total = 0u;
    const auto add = [&](const std::uint64_t count,
                         const std::uint64_t bytes_per_element) {
        const std::uint64_t bytes =
            count != 0u && bytes_per_element > limit / count
                ? limit
                : count * bytes_per_element;
        total = bytes > limit - total ? limit : total + bytes;
    };

    add(particle_slots, 3u * sizeof(float)); // positions
    add(particle_slots, sizeof(ulong));      // birth_steps
    add(particle_slots, sizeof(ulong));      // death_steps
    add(particle_slots, sizeof(ulong));      // termination_steps
    add(particle_slots, sizeof(uchar));      // statuses
    add(local_lbm_cells, 3u * sizeof(float)); // previous_velocity
    add(1u, sizeof(uint));                   // migration_count
    add(particle_slots, sizeof(ulong));      // migration_ids
    add(particle_slots, sizeof(uint));       // migration_destinations
    add(particle_slots, 3u * sizeof(float)); // migration_positions
    add(particle_slots, sizeof(ulong));      // incoming_ids
    add(particle_slots, 3u * sizeof(float)); // incoming_positions
    add(automatic_release_slots, sizeof(ulong)); // release_steps
    return total;
}

std::uint64_t particle_advection_gpu_memory_mb_per_device(
    const std::uint64_t particle_slots,
    const std::uint64_t local_lbm_cells,
    const std::uint64_t automatic_release_slots) {
    constexpr std::uint64_t mib = 1048576u;
    constexpr std::uint64_t limit =
        std::numeric_limits<std::uint64_t>::max();
    std::uint64_t total_mb = 0u;
    const auto add = [&](const std::uint64_t count,
                         const std::uint64_t bytes_per_element) {
        if(count == 0u) return;
        const std::uint64_t bytes =
            bytes_per_element > limit / count
                ? limit
                : count * bytes_per_element;
        const std::uint64_t allocation_mb =
            bytes == limit ? limit : bytes / mib + (bytes % mib != 0u);
        total_mb = allocation_mb > limit - total_mb
            ? limit
            : total_mb + allocation_mb;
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
    return total_mb;
}

class ParticleAdvection::Impl {
public:
    struct DomainState {
        coollbm::solver::Subdomain* domain = nullptr;
        ulong count = 0ull;

        gpu::MirroredBuffer<float> positions;
        gpu::MirroredBuffer<ulong> birth_steps;
        gpu::MirroredBuffer<ulong> death_steps;
        gpu::MirroredBuffer<ulong> termination_steps;
        gpu::MirroredBuffer<uchar> statuses;
        gpu::Buffer<float> previous_velocity; // device only

        gpu::MirroredBuffer<uint> migration_count;
        gpu::MirroredBuffer<ulong> migration_ids;
        gpu::MirroredBuffer<uint> migration_destinations;
        gpu::MirroredBuffer<float> migration_positions;

        gpu::MirroredBuffer<ulong> incoming_ids;
        gpu::MirroredBuffer<float> incoming_positions;
        std::unique_ptr<gpu::MirroredBuffer<ulong>> release_steps;

        gpu::Launch copy_velocity;
        gpu::Launch initialize_regular;
        gpu::Launch activate;
        gpu::Launch step;
        gpu::Launch insert;
    };

    Impl(coollbm::solver::Solver& solver,
         Config config,
         ParticleAdvectionGeometry geometry,
         const std::uint64_t total_steps,
         std::filesystem::path case_directory,
         std::filesystem::path output_directory,
         std::string output_stem)
        : solver_(solver),
          config_(std::move(config)),
          geometry_(geometry),
          total_steps_(total_steps),
          case_directory_(std::move(case_directory)),
          output_directory_(std::move(output_directory)),
          output_stem_(std::move(output_stem)) {
        if(!config_.enabled) {
            throw std::runtime_error(
                "ParticleAdvection cannot be constructed while disabled");
        }
        if(solver_.distributed()) {
            throw std::runtime_error(
                "CoolLBM particle advection does not yet support MPI-distributed runs");
        }
        if(!(std::isfinite(geometry_.spacing_m) &&
             geometry_.spacing_m > 0.0)) {
            throw std::runtime_error(
                "particle-advection lattice spacing must be finite and positive");
        }
        if(total_steps_ == 0u) {
            throw std::runtime_error(
                "particle advection requires at least one LBM step");
        }
        if(config_.max_particles == 0u ||
           config_.max_particles > (std::uint64_t)std::numeric_limits<uint>::max()) {
            throw std::runtime_error(
                "culbm_advection_max_particles must fit a CUDA uint queue");
        }
    }

    void set_seconds_per_step(const double seconds_per_step) {
        if(initialized_) {
            throw std::runtime_error(
                "particle-advection time scale cannot change after initialization");
        }
        if(!(std::isfinite(seconds_per_step) && seconds_per_step > 0.0)) {
            throw std::runtime_error(
                "particle-advection seconds per LBM step must be positive");
        }
        seconds_per_step_ = seconds_per_step;
    }

    void initialize() {
        if(initialized_) return;
        if(!(seconds_per_step_ > 0.0)) {
            throw std::runtime_error(
                "particle-advection seconds per LBM step was not configured");
        }
        std::string error;
        if(!particle_advection::lifetime_steps_floor(
                config_.lifetime_s, seconds_per_step_, lifetime_, error)) {
            throw std::runtime_error(error);
        }
        if(!lifetime_.infinite &&
           lifetime_.steps >
               std::numeric_limits<std::uint64_t>::max() - total_steps_) {
            throw std::runtime_error(
                "finite particle lifetime extends beyond the uint64 lattice-step range");
        }

        if(config_.mode == Mode::Prescribed) prepare_prescribed();
        else prepare_automatic();
        if(particle_count_ == 0ull) {
            throw std::runtime_error(
                "particle-advection plan contains no particles");
        }
        if(particle_count_ > (ulong)config_.max_particles) {
            throw std::runtime_error(
                "particle-advection plan needs " +
                std::to_string((std::uint64_t)particle_count_) +
                " slots, exceeding culbm_advection_max_particles=" +
                std::to_string(config_.max_particles));
        }

        preflight_gpu_memory();
        allocate_domains();
        solver_.prepare_advection();
        initialize_domain_data();
        for(auto& state : domains_) {
            state->copy_velocity.submit();
            state->activate.bind(6u, (ulong)0u).submit();
        }
        finish_domains();
        build_output_schedule();
        initialized_ = true;
    }

    void advance(const std::uint64_t step_begin) {
        if(!initialized_) {
            throw std::runtime_error(
                "particle advection must be initialized before advancing");
        }
        if(step_begin >= total_steps_) {
            throw std::runtime_error(
                "particle-advection step is outside the configured run");
        }

        solver_.prepare_advection();
        for(auto& state : domains_) {
            if(domains_.size() > 1u) state->migration_count.fill(0u);
            state->step.bind(8u, (ulong)step_begin).submit();
        }
        finish_domains();
        // A single CUDA domain can never change owners. Avoid the otherwise
        // unnecessary per-step device-to-host queue-count synchronization.
        if(domains_.size() > 1u) migrate();

        const ulong step_end = (ulong)(step_begin + 1u);
        for(auto& state : domains_) {
            state->activate.bind(6u, step_end).submit();
            state->copy_velocity.submit();
        }
        finish_domains();
    }

    void refresh_velocity_before_lbm_step() {
        if(!initialized_) {
            throw std::runtime_error(
                "particle advection must be initialized before refreshing velocity");
        }
        solver_.prepare_advection();
        for(auto& state : domains_) {
            state->copy_velocity.submit();
        }
        finish_domains();
    }

    bool write_snapshot(const std::uint64_t step, const bool force) {
        if(!initialized_) return false;
        if(last_snapshot_step_.has_value() &&
           *last_snapshot_step_ == step) {
            return false;
        }
        bool due = force;
        while(next_output_ < output_steps_.size() &&
              output_steps_[next_output_] < step) {
            ++next_output_;
        }
        if(next_output_ < output_steps_.size() &&
           output_steps_[next_output_] == step) {
            due = true;
            ++next_output_;
        }
        if(!due) return false;

        struct SnapshotRow {
            bool seen = false;
            ParticleStatus status = ParticleStatus::unused;
            ulong termination = infinite_step;
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
        };
        std::vector<SnapshotRow> rows((size_t)particle_count_);

        domains_.front()->birth_steps.download();
        const ulong* const births = domains_.front()->birth_steps.data();
        for(auto& state : domains_) {
            state->statuses.download();
            state->termination_steps.download();
            state->positions.download();
            for(ulong id = 0ull; id < particle_count_; ++id) {
                const ParticleStatus status =
                    (ParticleStatus)state->statuses[id];
                if(status == ParticleStatus::unused) continue;
                SnapshotRow& row = rows[(size_t)id];
                if(row.seen) {
                    throw std::runtime_error(
                        "particle slot " + std::to_string((std::uint64_t)id) +
                        " is owned by more than one CUDA domain");
                }
                row.seen = true;
                row.status = status;
                row.termination = state->termination_steps[id];
                row.x = state->positions[id];
                row.y = state->positions[particle_count_ + id];
                row.z = state->positions[2ull * particle_count_ + id];
            }
        }

        std::filesystem::create_directories(output_directory_);
        const std::filesystem::path path =
            output_directory_ /
            (output_stem_ + "_particles_" + std::to_string(step) + ".csv");
        std::ofstream output(path, std::ios::out | std::ios::trunc);
        if(!output.is_open()) {
            throw std::runtime_error(
                "could not open particle snapshot '" + path.string() + "'");
        }
        output << "id,x_m,y_m,z_m,release_time_s,age_s,status,termination_time_s\n";
        output << std::setprecision(10);
        for(ulong id = 0ull; id < particle_count_; ++id) {
            const SnapshotRow& row = rows[(size_t)id];
            if(!row.seen) {
                throw std::runtime_error(
                    "particle slot " + std::to_string((std::uint64_t)id) +
                    " has no owning CUDA domain");
            }
            const double x_m = geometry_.lattice_origin_m[0] +
                (double)row.x * geometry_.spacing_m;
            const double y_m = geometry_.lattice_origin_m[1] +
                (double)row.y * geometry_.spacing_m;
            const double z_m = geometry_.lattice_origin_m[2] +
                (double)row.z * geometry_.spacing_m;
            const ulong birth = births[id];
            const ulong age_end =
                row.termination != infinite_step
                ? row.termination
                : (ulong)std::max<std::uint64_t>(step, (std::uint64_t)birth);
            const double age_s =
                age_end > birth
                ? (double)(age_end - birth) * seconds_per_step_
                : 0.0;
            output << (std::uint64_t)id << ','
                   << x_m << ',' << y_m << ',' << z_m << ','
                   << (double)birth * seconds_per_step_ << ','
                   << age_s << ','
                   << status_name(row.status) << ',';
            if(row.termination != infinite_step) {
                output << (double)row.termination * seconds_per_step_;
            }
            output << '\n';
        }
        output.close();
        last_snapshot_step_ = step;
        log_info("Particle snapshot \"" + path.string() + "\" saved.");
        return true;
    }

    std::uint64_t particle_count() const {
        return (std::uint64_t)particle_count_;
    }

    std::uint64_t migrated_particles() const {
        return migrated_particles_;
    }

private:
    coollbm::solver::Solver& solver_;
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

    void preflight_gpu_memory() const {
        constexpr std::uint64_t mib = 1048576u;
        constexpr std::uint64_t limit =
            std::numeric_limits<std::uint64_t>::max();
        std::uint64_t maximum_required_mb = 0u;
        const std::uint64_t release_slots =
            config_.mode == Mode::Automatic
                ? (std::uint64_t)automatic_release_steps_.size()
                : 0u;
        for(uint d = 0u; d < solver_.local_count(); ++d) {
            const coollbm::solver::Subdomain& domain = solver_.local(d);
            const gpu::Device& device = domain.device();
            const std::uint64_t required_mb =
                particle_advection_gpu_memory_mb_per_device(
                    (std::uint64_t)particle_count_,
                    (std::uint64_t)domain.cells(),
                    release_slots);
            const std::uint64_t required_bytes =
                required_mb > limit / mib ? limit : required_mb * mib;
            const std::uint64_t free_bytes =
                (std::uint64_t)device.free_memory_bytes();
            const std::uint64_t total_bytes =
                (std::uint64_t)device.total_memory_bytes();
            const std::uint64_t reserve_bytes =
                std::min<std::uint64_t>(256u * mib, total_bytes / 10u);
            maximum_required_mb =
                std::max(maximum_required_mb, required_mb);
            if(required_bytes > free_bytes ||
               free_bytes - required_bytes < reserve_bytes) {
                throw std::runtime_error(
                    "GPU " + std::to_string(device.ordinal()) +
                    " needs " + std::to_string(required_mb) +
                    " MB for independent particle advection, but only " +
                    std::to_string(free_bytes / mib) +
                    " MB is currently free and " +
                    std::to_string(reserve_bytes / mib) +
                    " MB must remain reserved; reduce the grid, particle "
                    "capacity, or other GPU usage");
            }
        }
        log_info(
            "Particle-advection VRAM preflight: up to " +
            std::to_string(maximum_required_mb) +
            " MB per GPU for " +
            std::to_string((std::uint64_t)particle_count_) +
            " particle slots.");
    }

    std::array<double, 3u> prescribed_lattice_position(
        const QuantizedParticleSeed& seed) const {
        std::array<double, 3u> position{};
        for(std::size_t axis = 0u; axis < 3u; ++axis) {
            const double lattice =
                (seed.position_m[axis] - geometry_.lattice_origin_m[axis]) /
                geometry_.spacing_m;
            // The CUDA kernels store and classify positions as float. Make
            // host ownership and boundary validation use the exact same
            // representable coordinate.
            position[axis] = (double)(float)lattice;
        }
        return position;
    }

    void prepare_prescribed() {
        std::filesystem::path path = config_.particle_file;
        if(path.is_relative()) path = case_directory_ / path;
        std::vector<particle_advection::ParticleSeed> seeds;
        ParticleFileInfo info;
        std::string error;
        if(!particle_advection::read_particle_file(
                path, config_.release_time_s, seeds, error, &info)) {
            throw std::runtime_error(error);
        }
        if(!particle_advection::quantize_particle_releases(
                seeds, seconds_per_step_, prescribed_, error)) {
            throw std::runtime_error(error);
        }
        if(info.release_time_override_applied) {
            log_info(
                "Particle release override applies to " +
                std::to_string(info.rows_using_global_release_time) +
                " row(s); per-row T values are ignored.");
        }
        particle_count_ = (ulong)prescribed_.size();
        for(const QuantizedParticleSeed& seed : prescribed_) {
            if(seed.release_step > total_steps_) {
                throw std::runtime_error(
                    path.string() + ":" + std::to_string(seed.source_line) +
                    ": particle release is after the final CoolLBM frame");
            }
            const std::array<double, 3u> p =
                prescribed_lattice_position(seed);
            if(!inside_global(
                    p, solver_.grid().size(0u), solver_.grid().size(1u), solver_.grid().size(2u))) {
                throw std::runtime_error(
                    path.string() + ":" + std::to_string(seed.source_line) +
                    ": particle position is outside the CoolLBM lattice");
            }
        }
    }

    void prepare_automatic() {
        if(!config_.release_interval_s.has_value() ||
           !config_.automatic_spacing_m.has_value()) {
            throw std::runtime_error(
                "automatic particle advection requires interval and spacing");
        }
        std::vector<ReleaseBatch> schedule;
        std::string error;
        if(!particle_advection::build_automatic_release_schedule(
                config_.release_time_s.value_or(0.0),
                *config_.release_interval_s,
                seconds_per_step_,
                total_steps_,
                schedule,
                error,
                config_.max_particles)) {
            throw std::runtime_error(error);
        }
        for(const ReleaseBatch& batch : schedule) {
            for(std::uint64_t i = 0u; i < batch.multiplicity; ++i) {
                automatic_release_steps_.push_back((ulong)batch.step);
            }
        }
        if(automatic_release_steps_.empty()) {
            throw std::runtime_error(
                "automatic release schedule has no event inside this run");
        }

        std::array<double, 3u> minimum_m{};
        std::array<double, 3u> maximum_m{};
        if(config_.automatic_min_m.has_value()) {
            minimum_m = *config_.automatic_min_m;
            maximum_m = *config_.automatic_max_m;
        } else {
            const std::array<uint, 3u> extents = {
                solver_.grid().size(0u), solver_.grid().size(1u), solver_.grid().size(2u)};
            for(std::size_t axis = 0u; axis < 3u; ++axis) {
                if(extents[axis] < 3u) {
                    throw std::runtime_error(
                        "automatic particle seeding needs at least 3 cells per axis");
                }
                minimum_m[axis] = geometry_.lattice_origin_m[axis] +
                    geometry_.spacing_m;
                maximum_m[axis] = geometry_.lattice_origin_m[axis] +
                    (double)(extents[axis] - 2u) * geometry_.spacing_m;
            }
        }
        const std::array<uint, 3u> extents = {
            solver_.grid().size(0u), solver_.grid().size(1u), solver_.grid().size(2u)};
        for(std::size_t axis = 0u; axis < 3u; ++axis) {
            automatic_min_lattice_[axis] =
                (minimum_m[axis] - geometry_.lattice_origin_m[axis]) /
                geometry_.spacing_m;
            const double maximum_lattice =
                (maximum_m[axis] - geometry_.lattice_origin_m[axis]) /
                geometry_.spacing_m;
            const double global_min = -0.5;
            const double global_max = (double)extents[axis] - 0.5;
            if(automatic_min_lattice_[axis] < global_min ||
               automatic_min_lattice_[axis] >= global_max ||
               maximum_lattice < global_min ||
               maximum_lattice >= global_max) {
                throw std::runtime_error(
                    std::string("automatic ") + "xyz"[axis] +
                    " bounds are outside the CoolLBM lattice");
            }
            automatic_spacing_lattice_[axis] =
                (*config_.automatic_spacing_m)[axis] / geometry_.spacing_m;
            automatic_counts_[axis] = regular_count(
                automatic_min_lattice_[axis],
                maximum_lattice,
                automatic_spacing_lattice_[axis],
                "xyz"[axis]);
        }
        const std::uint64_t points_xy = checked_multiply(
            automatic_counts_[0], automatic_counts_[1],
            "automatic points per release");
        const std::uint64_t points = checked_multiply(
            points_xy, automatic_counts_[2],
            "automatic points per release");
        particle_count_ = (ulong)checked_multiply(
            points, automatic_release_steps_.size(),
            "automatic particle count");
    }

    void allocate_domains() {
        domains_.reserve(solver_.local_count());
        const char* const step_kernel = integrator_kernel_name(config_.integrator);
        for(uint d = 0u; d < solver_.local_count(); ++d) {
            coollbm::solver::Subdomain& domain = solver_.local(d);
            const gpu::Device& device = domain.device();
            auto state = std::make_unique<DomainState>();
            state->domain = &domain;
            state->count = particle_count_;
            // Pageable host mirrors: written once at initialization, read by
            // snapshots and by the multi-domain migration.
            state->positions = gpu::MirroredBuffer<float>(device, particle_count_, 3u);
            state->birth_steps = gpu::MirroredBuffer<ulong>(device, particle_count_);
            state->death_steps = gpu::MirroredBuffer<ulong>(device, particle_count_);
            state->termination_steps = gpu::MirroredBuffer<ulong>(
                device, particle_count_, 1u, gpu::HostMemory::pageable, infinite_step);
            state->statuses = gpu::MirroredBuffer<uchar>(device, particle_count_);
            state->previous_velocity = gpu::Buffer<float>(device, domain.cells(), 3u);
            state->migration_count = gpu::MirroredBuffer<uint>(device, 1ull);
            state->migration_ids = gpu::MirroredBuffer<ulong>(device, particle_count_);
            state->migration_destinations =
                gpu::MirroredBuffer<uint>(device, particle_count_);
            state->migration_positions =
                gpu::MirroredBuffer<float>(device, particle_count_, 3u);
            state->incoming_ids = gpu::MirroredBuffer<ulong>(device, particle_count_);
            state->incoming_positions =
                gpu::MirroredBuffer<float>(device, particle_count_, 3u);

            state->copy_velocity = gpu::Launch(
                device, "coollbm_advection_copy_velocity", domain.fields().velocity.size()).push(
                state->previous_velocity, domain.fields().velocity, domain.fields().velocity.size());
            state->activate = gpu::Launch(
                device, "coollbm_advection_activate", particle_count_).push(
                state->positions, state->birth_steps, state->death_steps,
                state->termination_steps, state->statuses, domain.fields().flags,
                (ulong)0u, particle_count_,
                solver_.grid().size(0u), solver_.grid().size(1u), solver_.grid().size(2u),
                solver_.grid().split(0u), solver_.grid().split(1u), solver_.grid().split(2u), d,
                domain.extent(0u), domain.extent(1u), domain.extent(2u),
                domain.origin(0u), domain.origin(1u), domain.origin(2u));
            state->step = gpu::Launch(device, step_kernel, particle_count_).push(
                state->positions, state->birth_steps, state->death_steps,
                state->termination_steps, state->statuses,
                state->previous_velocity, domain.fields().velocity, domain.fields().flags,
                (ulong)0u, state->migration_count, state->migration_ids,
                state->migration_destinations, state->migration_positions,
                particle_count_,
                solver_.grid().size(0u), solver_.grid().size(1u), solver_.grid().size(2u),
                solver_.grid().split(0u), solver_.grid().split(1u), solver_.grid().split(2u), d,
                domain.extent(0u), domain.extent(1u), domain.extent(2u),
                domain.origin(0u), domain.origin(1u), domain.origin(2u));
            state->insert = gpu::Launch(
                device, "coollbm_advection_insert_migrants", particle_count_).push(
                state->incoming_ids, state->incoming_positions,
                (ulong)0u, particle_count_, state->positions,
                state->termination_steps, state->statuses);
            domains_.push_back(std::move(state));
        }
    }

    void initialize_domain_data() {
        if(config_.mode == Mode::Automatic) {
            initialize_automatic_domains();
            return;
        }
        for(uint d = 0u; d < (uint)domains_.size(); ++d) {
            DomainState& state = *domains_[d];
            std::fill(
                state.statuses.data(),
                state.statuses.data() + particle_count_,
                (uchar)ParticleStatus::unused);
            for(ulong id = 0ull; id < particle_count_; ++id) {
                const QuantizedParticleSeed& seed = prescribed_[(size_t)id];
                const std::array<double, 3u> p =
                    prescribed_lattice_position(seed);
                state.birth_steps[id] = (ulong)seed.release_step;
                state.death_steps[id] =
                    checked_death_step((ulong)seed.release_step, lifetime_);
                state.termination_steps[id] = infinite_step;
                if(owner_domain(p, solver_) != d) continue;
                state.positions[id] = (float)p[0];
                state.positions[particle_count_ + id] = (float)p[1];
                state.positions[2ull * particle_count_ + id] = (float)p[2];
                state.statuses[id] = (uchar)ParticleStatus::pending;
            }
            state.positions.upload();
            state.birth_steps.upload();
            state.death_steps.upload();
            state.termination_steps.upload();
            state.statuses.upload();
        }
    }

    void initialize_automatic_domains() {
        for(uint d = 0u; d < (uint)domains_.size(); ++d) {
            DomainState& state = *domains_[d];
            const gpu::Device& device = state.domain->device();
            state.release_steps = std::make_unique<gpu::MirroredBuffer<ulong>>(
                device, (ulong)automatic_release_steps_.size());
            std::copy(
                automatic_release_steps_.begin(),
                automatic_release_steps_.end(),
                state.release_steps->data());
            state.release_steps->upload();
            state.initialize_regular = gpu::Launch(
                device, "coollbm_advection_initialize_regular", particle_count_).push(
                state.positions, state.birth_steps, state.death_steps,
                state.termination_steps, state.statuses, *state.release_steps,
                (ulong)automatic_release_steps_.size(),
                automatic_counts_[0], automatic_counts_[1], automatic_counts_[2],
                (float)automatic_min_lattice_[0],
                (float)automatic_min_lattice_[1],
                (float)automatic_min_lattice_[2],
                (float)automatic_spacing_lattice_[0],
                (float)automatic_spacing_lattice_[1],
                (float)automatic_spacing_lattice_[2],
                (ulong)lifetime_.steps, particle_count_,
                solver_.grid().size(0u), solver_.grid().size(1u), solver_.grid().size(2u),
                solver_.grid().split(0u), solver_.grid().split(1u), solver_.grid().split(2u), d);
            state.initialize_regular.submit();
        }
        finish_domains();
    }

    void migrate() {
        std::vector<std::vector<HostMigration>> incoming(domains_.size());
        for(auto& source_ptr : domains_) {
            DomainState& source = *source_ptr;
            source.migration_count.download();
            const ulong count = std::min(
                (ulong)source.migration_count[0], particle_count_);
            if(count == 0ull) continue;
            source.migration_ids.download(0ull, count);
            source.migration_destinations.download(0ull, count);
            source.migration_positions.download(0ull, count);
            source.migration_positions.download(particle_count_, count);
            source.migration_positions.download(2ull * particle_count_, count);
            for(ulong i = 0ull; i < count; ++i) {
                const uint destination = source.migration_destinations[i];
                if(destination >= incoming.size()) {
                    throw std::runtime_error(
                        "particle migration targets a non-local CUDA domain");
                }
                incoming[destination].push_back(HostMigration{
                    source.migration_ids[i],
                    source.migration_positions[i],
                    source.migration_positions[particle_count_ + i],
                    source.migration_positions[2ull * particle_count_ + i]});
            }
            migrated_particles_ += (std::uint64_t)count;
        }

        for(uint d = 0u; d < (uint)domains_.size(); ++d) {
            DomainState& destination = *domains_[d];
            const auto& records = incoming[d];
            const ulong count = (ulong)records.size();
            if(count == 0ull) continue;
            for(ulong i = 0ull; i < count; ++i) {
                destination.incoming_ids[i] = records[(size_t)i].id;
                destination.incoming_positions[i] = records[(size_t)i].x;
                destination.incoming_positions[particle_count_ + i] =
                    records[(size_t)i].y;
                destination.incoming_positions[2ull * particle_count_ + i] =
                    records[(size_t)i].z;
            }
            destination.incoming_ids.upload(0ull, count);
            destination.incoming_positions.upload(0ull, count);
            destination.incoming_positions.upload(particle_count_, count);
            destination.incoming_positions.upload(2ull * particle_count_, count);
            destination.insert.over(count).bind(2u, count).submit();
        }
        finish_domains();
    }

    void build_output_schedule() {
        output_steps_.clear();
        if(!config_.output_interval_s.has_value()) return;
        std::vector<ReleaseBatch> schedule;
        std::string error;
        if(!particle_advection::build_automatic_release_schedule(
                0.0, *config_.output_interval_s, seconds_per_step_,
                total_steps_, schedule, error)) {
            throw std::runtime_error(
                "invalid particle output interval: " + error);
        }
        for(const ReleaseBatch& batch : schedule) {
            output_steps_.push_back(batch.step);
        }
        std::sort(output_steps_.begin(), output_steps_.end());
        output_steps_.erase(
            std::unique(output_steps_.begin(), output_steps_.end()),
            output_steps_.end());
    }

    void finish_domains() {
        for(auto& state : domains_) state->domain->synchronize();
    }
};

ParticleAdvection::ParticleAdvection(
    coollbm::solver::Solver& solver,
    particle_advection::Config config,
    ParticleAdvectionGeometry geometry,
    const std::uint64_t total_steps,
    std::filesystem::path case_directory,
    std::filesystem::path output_directory,
    std::string output_stem)
    : impl_(std::make_unique<Impl>(
          solver, std::move(config), geometry, total_steps,
          std::move(case_directory), std::move(output_directory),
          std::move(output_stem))) {}

ParticleAdvection::~ParticleAdvection() = default;

void ParticleAdvection::initialize() {
    // Units is the single source of truth for the online solver time scale.
    impl_->set_seconds_per_step((double)units.si_t((ulong)1u));
    impl_->initialize();
}

void ParticleAdvection::advance_after_lbm_step(
    const std::uint64_t step_begin) {
    impl_->advance(step_begin);
}

void ParticleAdvection::refresh_velocity_before_lbm_step() {
    impl_->refresh_velocity_before_lbm_step();
}

bool ParticleAdvection::write_snapshot_if_due(
    const std::uint64_t step,
    const bool force) {
    return impl_->write_snapshot(step, force);
}

std::uint64_t ParticleAdvection::particle_count() const {
    return impl_->particle_count();
}

std::uint64_t ParticleAdvection::migrated_particles() const {
    return impl_->migrated_particles();
}

class NestedParticleAdvection::Impl {
public:
    struct DomainState {
        coollbm::solver::Subdomain* domain = nullptr;
        ulong count = 0ull;

        gpu::MirroredBuffer<float> positions;
        gpu::MirroredBuffer<ulong> birth_steps;
        gpu::MirroredBuffer<ulong> death_steps;
        gpu::MirroredBuffer<ulong> termination_steps;
        gpu::MirroredBuffer<uchar> statuses;
        gpu::Buffer<float> previous_velocity;

        gpu::MirroredBuffer<uint> migration_count;
        gpu::MirroredBuffer<ulong> migration_ids;
        gpu::MirroredBuffer<uint> migration_destinations;
        gpu::MirroredBuffer<float> migration_positions;

        gpu::MirroredBuffer<ulong> incoming_ids;
        gpu::MirroredBuffer<float> incoming_positions;
        std::unique_ptr<gpu::MirroredBuffer<ulong>> release_steps;

        gpu::Launch copy_velocity;
        gpu::Launch initialize_regular;
        gpu::Launch activate;
        gpu::Launch step;
        gpu::Launch insert;
    };

    struct LevelState {
        NestedParticleAdvectionLevel spec;
        bool has_lower_level = false;
        bool has_upper_level = false;
        float z_lo_f = -0.5f;
        float z_hi_f = 0.0f;
        double z_min_m = 0.0;
        double z_max_m = 0.0;
        float dt_scale = 1.0f;
        std::vector<std::unique_ptr<DomainState>> domains;
    };

    struct FaceSlice {
        coollbm::solver::Subdomain* domain = nullptr;
        uint x0 = 0u;
        uint y0 = 0u;
        uint nx = 0u;
        uint ny = 0u;
        uint hx = 0u;
        uint hy = 0u;
        uint local_z = 0u;
    };

    struct InterfaceGpuPair {
        coollbm::solver::Subdomain* upper_domain = nullptr;
        coollbm::solver::Subdomain* lower_domain = nullptr;
        gpu::Launch sync_velocity;
    };

    struct InterfaceSync {
        std::size_t upper_level = 0u;
        std::size_t lower_level = 0u;
        bool use_gpu = false;
        std::vector<InterfaceGpuPair> gpu_pairs;
    };

    Impl(std::vector<NestedParticleAdvectionLevel> levels,
         Config config,
         const double coarse_dt_s,
         const std::uint64_t total_coarse_steps,
         std::filesystem::path case_directory,
         std::filesystem::path output_directory,
         std::string output_stem)
        : config_(std::move(config)),
          coarse_dt_s_(coarse_dt_s),
          total_coarse_steps_(total_coarse_steps),
          case_directory_(std::move(case_directory)),
          output_directory_(std::move(output_directory)),
          output_stem_(std::move(output_stem)) {
        if(!config_.enabled) {
            throw std::runtime_error(
                "NestedParticleAdvection cannot be constructed while disabled");
        }
        if(levels.size() < 2u) {
            throw std::runtime_error(
                "NestedParticleAdvection requires at least two nested levels");
        }
        if(!(std::isfinite(coarse_dt_s_) && coarse_dt_s_ > 0.0)) {
            throw std::runtime_error(
                "nested particle-advection coarse dt must be finite and positive");
        }
        if(total_coarse_steps_ == 0u) {
            throw std::runtime_error(
                "nested particle advection requires at least one coarse LBM step");
        }
        if(config_.max_particles == 0u ||
           config_.max_particles > (std::uint64_t)std::numeric_limits<uint>::max()) {
            throw std::runtime_error(
                "culbm_advection_max_particles must fit a CUDA uint queue");
        }

        levels_.reserve(levels.size());
        std::uint32_t max_ratio = 1u;
        for(std::size_t i = 0u; i < levels.size(); ++i) {
            const NestedParticleAdvectionLevel& spec = levels[i];
            if(spec.solver == nullptr) {
                throw std::runtime_error(
                    "nested particle-advection level has no solver instance");
            }
            if(spec.solver->distributed()) {
                throw std::runtime_error(
                    "CoolLBM nested particle advection does not yet support MPI-distributed runs");
            }
            if(!(std::isfinite(spec.spacing_m) && spec.spacing_m > 0.0)) {
                throw std::runtime_error(
                    "nested particle-advection level spacing must be finite and positive");
            }
            if(spec.ratio_to_coarse == 0u) {
                throw std::runtime_error(
                    "nested particle-advection level refinement ratio must be positive");
            }
            const uint nz = spec.solver->grid().size(2u);
            if(spec.physical_first_z >= spec.physical_end_z || spec.physical_end_z > nz) {
                throw std::runtime_error(
                    "nested particle-advection physical z range is invalid");
            }
            if(i > 0u) {
                const NestedParticleAdvectionLevel& upper = levels[i - 1u];
                if(spec.ratio_to_coarse != 2u * upper.ratio_to_coarse) {
                    throw std::runtime_error(
                        "nested particle advection requires 2:1 refinement between adjacent levels");
                }
                const double tol = std::max(1.0e-6, 1.0e-5 * spec.spacing_m);
                if(std::fabs(spec.z_end_agl_m - upper.z_begin_agl_m) > tol) {
                    throw std::runtime_error(
                        "nested particle-advection levels do not meet on a shared z interface");
                }
            }
            max_ratio = std::max(max_ratio, spec.ratio_to_coarse);
            LevelState state;
            state.spec = spec;
            state.has_upper_level = (i > 0u);
            state.has_lower_level = (i + 1u < levels.size());
            state.z_lo_f = state.has_lower_level
                ? (static_cast<float>(spec.physical_first_z) - 0.5f)
                : -0.5f;
            state.z_hi_f = state.has_upper_level
                ? (static_cast<float>(spec.physical_end_z) - 0.5f)
                : (static_cast<float>(nz) - 0.5f);
            state.z_min_m = spec.lattice_origin_m[2] + (double)state.z_lo_f * spec.spacing_m;
            state.z_max_m = spec.lattice_origin_m[2] + (double)state.z_hi_f * spec.spacing_m;
            levels_.push_back(std::move(state));
        }

        // Enforce exact bit-identical physical interface z boundaries so
        // every particle maps to a unique owning level with zero gap/overlap.
        for(std::size_t i = 0u; i + 1u < levels_.size(); ++i) {
            const double shared_iface_m = levels_[i].z_min_m;
            levels_[i + 1u].z_max_m = shared_iface_m;
        }

        substeps_per_coarse_ = max_ratio;
        substep_dt_s_ = coarse_dt_s_ / static_cast<double>(substeps_per_coarse_);
        total_substeps_ = checked_multiply(
            total_coarse_steps_,
            static_cast<std::uint64_t>(substeps_per_coarse_),
            "nested particle total substeps");
        for(LevelState& level : levels_) {
            level.dt_scale = static_cast<float>(level.spec.ratio_to_coarse) /
                             static_cast<float>(substeps_per_coarse_);
        }
    }

    void initialize() {
        if(initialized_) return;
        std::string error;
        if(!particle_advection::lifetime_steps_floor(
                config_.lifetime_s, substep_dt_s_, lifetime_, error)) {
            throw std::runtime_error(error);
        }
        if(!lifetime_.infinite &&
           lifetime_.steps >
               std::numeric_limits<std::uint64_t>::max() - total_substeps_) {
            throw std::runtime_error(
                "finite particle lifetime extends beyond the uint64 substep range");
        }

        if(config_.mode == Mode::Prescribed) prepare_prescribed();
        else prepare_automatic();
        if(particle_count_ == 0ull) {
            throw std::runtime_error(
                "nested particle-advection plan contains no particles");
        }
        if(particle_count_ > (ulong)config_.max_particles) {
            throw std::runtime_error(
                "nested particle-advection plan needs " +
                std::to_string((std::uint64_t)particle_count_) +
                " slots, exceeding culbm_advection_max_particles=" +
                std::to_string(config_.max_particles));
        }

        preflight_gpu_memory();
        allocate_levels();
        build_interface_syncs();
        prepare_all_level_velocities();
        initialize_level_data();
        for(LevelState& level : levels_) {
            for(auto& state : level.domains) {
                state->copy_velocity.submit();
                state->activate.bind(6u, (ulong)0ull).submit();
            }
        }
        finish_all_levels();
        build_output_schedule();
        initialized_ = true;
    }

    void refresh_velocity_before_coarse_step() {
        if(!initialized_) {
            throw std::runtime_error(
                "nested particle advection must be initialized before refreshing velocity");
        }
        prepare_all_level_velocities();
        for(LevelState& level : levels_) {
            for(auto& state : level.domains) {
                state->copy_velocity.submit();
            }
        }
        finish_all_levels();
    }

    void advance_after_coarse_step(const std::uint64_t coarse_step_begin) {
        if(!initialized_) {
            throw std::runtime_error(
                "nested particle advection must be initialized before advancing");
        }
        if(coarse_step_begin >= total_coarse_steps_) {
            throw std::runtime_error(
                "nested particle-advection coarse step is outside the configured run");
        }

        prepare_all_level_velocities();

        const float dt_frac = 1.0f / static_cast<float>(substeps_per_coarse_);
        const ulong base_substep =
            static_cast<ulong>(coarse_step_begin) * static_cast<ulong>(substeps_per_coarse_);

        for(std::uint32_t s = 0u; s < substeps_per_coarse_; ++s) {
            const ulong substep_begin = base_substep + static_cast<ulong>(s);
            const ulong substep_end = substep_begin + 1ull;
            const float tau_begin =
                static_cast<float>(s) / static_cast<float>(substeps_per_coarse_);

            for(LevelState& level : levels_) {
                for(auto& state : level.domains) {
                    state->migration_count.fill(0u);
                    state->step.bind(8u, substep_begin, tau_begin, dt_frac, level.dt_scale).submit();
                }
            }
            finish_all_levels();

            migrate(substep_end);

            for(LevelState& level : levels_) {
                for(auto& state : level.domains) {
                    state->activate.bind(6u, substep_end).submit();
                }
            }
            finish_all_levels();
        }

        for(LevelState& level : levels_) {
            for(auto& state : level.domains) {
                state->copy_velocity.submit();
            }
        }
        finish_all_levels();
    }

    bool write_snapshot(const std::uint64_t coarse_step, const bool force) {
        if(!initialized_) return false;
        if(last_snapshot_step_.has_value() &&
           *last_snapshot_step_ == coarse_step) {
            return false;
        }
        bool due = force;
        while(next_output_ < output_steps_.size() &&
              output_steps_[next_output_] < coarse_step) {
            ++next_output_;
        }
        if(next_output_ < output_steps_.size() &&
           output_steps_[next_output_] == coarse_step) {
            due = true;
            ++next_output_;
        }
        if(!due) return false;

        struct SnapshotRow {
            bool seen = false;
            std::size_t level_index = 0u;
            ParticleStatus status = ParticleStatus::unused;
            ulong termination = infinite_step;
            float x = 0.0f;
            float y = 0.0f;
            float z = 0.0f;
        };
        std::vector<SnapshotRow> rows((size_t)particle_count_);

        levels_.front().domains.front()->birth_steps.download();
        const ulong* const births = levels_.front().domains.front()->birth_steps.data();

        for(std::size_t li = 0u; li < levels_.size(); ++li) {
            for(auto& state : levels_[li].domains) {
                state->statuses.download();
                state->termination_steps.download();
                state->positions.download();
                for(ulong id = 0ull; id < particle_count_; ++id) {
                    const ParticleStatus status =
                        (ParticleStatus)state->statuses[id];
                    if(status == ParticleStatus::unused) continue;
                    SnapshotRow& row = rows[(size_t)id];
                    if(row.seen) {
                        throw std::runtime_error(
                            "nested particle slot " +
                            std::to_string((std::uint64_t)id) +
                            " is owned by more than one nested level/domain");
                    }
                    row.seen = true;
                    row.level_index = li;
                    row.status = status;
                    row.termination = state->termination_steps[id];
                    row.x = state->positions[id];
                    row.y = state->positions[particle_count_ + id];
                    row.z = state->positions[2ull * particle_count_ + id];
                }
            }
        }

        const std::uint64_t current_substep =
            coarse_step * static_cast<std::uint64_t>(substeps_per_coarse_);
        std::filesystem::create_directories(output_directory_);
        const std::filesystem::path path =
            output_directory_ /
            (output_stem_ + "_particles_" + std::to_string(coarse_step) + ".csv");
        std::ofstream output(path, std::ios::out | std::ios::trunc);
        if(!output.is_open()) {
            throw std::runtime_error(
                "could not open nested particle snapshot '" + path.string() + "'");
        }
        output << "id,x_m,y_m,z_m,release_time_s,age_s,status,termination_time_s\n";
        output << std::setprecision(10);
        for(ulong id = 0ull; id < particle_count_; ++id) {
            const SnapshotRow& row = rows[(size_t)id];
            if(!row.seen) {
                throw std::runtime_error(
                    "nested particle slot " +
                    std::to_string((std::uint64_t)id) +
                    " has no owning nested level/domain");
            }
            const NestedParticleAdvectionLevel& spec = levels_[row.level_index].spec;
            const double x_m = spec.lattice_origin_m[0] + (double)row.x * spec.spacing_m;
            const double y_m = spec.lattice_origin_m[1] + (double)row.y * spec.spacing_m;
            const double z_m = spec.lattice_origin_m[2] + (double)row.z * spec.spacing_m;
            const ulong birth = births[id];
            const ulong age_end =
                row.termination != infinite_step
                ? row.termination
                : (ulong)std::max<std::uint64_t>(current_substep, (std::uint64_t)birth);
            const double age_s =
                age_end > birth
                ? (double)(age_end - birth) * substep_dt_s_
                : 0.0;
            output << (std::uint64_t)id << ','
                   << x_m << ',' << y_m << ',' << z_m << ','
                   << (double)birth * substep_dt_s_ << ','
                   << age_s << ','
                   << status_name(row.status) << ',';
            if(row.termination != infinite_step) {
                output << (double)row.termination * substep_dt_s_;
            }
            output << '\n';
        }
        output.close();
        last_snapshot_step_ = coarse_step;
        log_info("Particle snapshot \"" + path.string() + "\" saved.");
        return true;
    }

    std::uint64_t particle_count() const {
        return (std::uint64_t)particle_count_;
    }

    std::uint64_t migrated_particles() const {
        return migrated_particles_;
    }

    std::uint64_t level_migrated_particles() const {
        return level_migrated_particles_;
    }

    std::uint32_t substeps_per_coarse_step() const {
        return substeps_per_coarse_;
    }

    double substep_dt_s() const {
        return substep_dt_s_;
    }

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
    std::vector<InterfaceSync> interfaces_;
    std::vector<QuantizedParticleSeed> prescribed_;
    std::vector<ulong> automatic_release_steps_;
    std::array<double, 3u> automatic_min_m_{};
    std::array<double, 3u> automatic_spacing_m_{};
    std::array<uint, 3u> automatic_counts_{};
    std::vector<std::uint64_t> output_steps_;
    std::size_t next_output_ = 0u;
    std::optional<std::uint64_t> last_snapshot_step_;

    double global_x_min_m() const {
        const auto& c = levels_.front().spec;
        return c.lattice_origin_m[0] - 0.5 * c.spacing_m;
    }
    double global_x_max_m() const {
        const auto& c = levels_.front().spec;
        return c.lattice_origin_m[0] + ((double)c.solver->grid().size(0u) - 0.5) * c.spacing_m;
    }
    double global_y_min_m() const {
        const auto& c = levels_.front().spec;
        return c.lattice_origin_m[1] - 0.5 * c.spacing_m;
    }
    double global_y_max_m() const {
        const auto& c = levels_.front().spec;
        return c.lattice_origin_m[1] + ((double)c.solver->grid().size(1u) - 0.5) * c.spacing_m;
    }
    double global_z_min_m() const {
        return levels_.back().z_min_m;
    }
    double global_z_max_m() const {
        return levels_.front().z_max_m;
    }

    bool find_owning_level(const std::array<double, 3u>& pos_m,
                           std::size_t& out_level,
                           std::array<double, 3u>& out_lattice) const {
        if(!(std::isfinite(pos_m[0]) && std::isfinite(pos_m[1]) && std::isfinite(pos_m[2]))) {
            return false;
        }
        if(pos_m[0] < global_x_min_m() || pos_m[0] >= global_x_max_m() ||
           pos_m[1] < global_y_min_m() || pos_m[1] >= global_y_max_m() ||
           pos_m[2] < global_z_min_m() || pos_m[2] >= global_z_max_m()) {
            return false;
        }
        for(std::size_t li = 0u; li < levels_.size(); ++li) {
            const LevelState& lvl = levels_[li];
            const bool ge_lo = !lvl.has_lower_level || pos_m[2] >= lvl.z_min_m;
            const bool lt_hi = !lvl.has_upper_level || pos_m[2] < lvl.z_max_m;
            if(!ge_lo || !lt_hi) continue;
            const uint nx = lvl.spec.solver->grid().size(0u);
            const uint ny = lvl.spec.solver->grid().size(1u);
            const float xf = clamp_float_half_open(
                (pos_m[0] - lvl.spec.lattice_origin_m[0]) / lvl.spec.spacing_m,
                -0.5f, static_cast<float>(nx) - 0.5f);
            const float yf = clamp_float_half_open(
                (pos_m[1] - lvl.spec.lattice_origin_m[1]) / lvl.spec.spacing_m,
                -0.5f, static_cast<float>(ny) - 0.5f);
            const float zf = clamp_float_half_open(
                (pos_m[2] - lvl.spec.lattice_origin_m[2]) / lvl.spec.spacing_m,
                lvl.z_lo_f, lvl.z_hi_f);
            out_level = li;
            out_lattice = { (double)xf, (double)yf, (double)zf };
            return true;
        }
        return false;
    }

    void preflight_gpu_memory() const {
        constexpr std::uint64_t mib = 1048576u;
        constexpr std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t release_slots =
            config_.mode == Mode::Automatic
                ? (std::uint64_t)automatic_release_steps_.size()
                : 0u;
        struct GpuUsage {
            std::uint64_t required_mb = 0u;
            std::uint64_t free_bytes = 0u;
            std::uint64_t total_bytes = 0u;
        };
        std::map<uint, GpuUsage> by_gpu;
        for(const LevelState& level : levels_) {
            const coollbm::solver::Solver& solver = *level.spec.solver;
            for(uint d = 0u; d < solver.local_count(); ++d) {
                const coollbm::solver::Subdomain& domain = solver.local(d);
                const gpu::Device& device = domain.device();
                const std::uint64_t level_mb =
                    particle_advection_gpu_memory_mb_per_device(
                        (std::uint64_t)particle_count_,
                        (std::uint64_t)domain.cells(),
                        release_slots);
                auto& entry = by_gpu[device.ordinal()];
                entry.free_bytes = (std::uint64_t)device.free_memory_bytes();
                entry.total_bytes = (std::uint64_t)device.total_memory_bytes();
                entry.required_mb = level_mb > limit - entry.required_mb
                    ? limit
                    : entry.required_mb + level_mb;
            }
        }
        std::uint64_t maximum_required_mb = 0u;
        for(const auto& kv : by_gpu) {
            const uint ordinal = kv.first;
            const GpuUsage& usage = kv.second;
            const std::uint64_t required_bytes =
                usage.required_mb > limit / mib ? limit : usage.required_mb * mib;
            const std::uint64_t reserve_bytes =
                std::min<std::uint64_t>(256u * mib, usage.total_bytes / 10u);
            maximum_required_mb = std::max(maximum_required_mb, usage.required_mb);
            if(required_bytes > usage.free_bytes ||
               usage.free_bytes - required_bytes < reserve_bytes) {
                throw std::runtime_error(
                    "GPU " + std::to_string(ordinal) +
                    " needs " + std::to_string(usage.required_mb) +
                    " MB across all nested levels for particle advection, but only " +
                    std::to_string(usage.free_bytes / mib) +
                    " MB is currently free and " +
                    std::to_string(reserve_bytes / mib) +
                    " MB must remain reserved; reduce the grid, particle "
                    "capacity, or other GPU usage");
            }
        }
        log_info(
            "Nested particle-advection VRAM preflight: up to " +
            std::to_string(maximum_required_mb) +
            " MB per GPU across " + std::to_string(levels_.size()) +
            " level(s) for " +
            std::to_string((std::uint64_t)particle_count_) +
            " particle slots.");
    }

    void prepare_prescribed() {
        std::filesystem::path path = config_.particle_file;
        if(path.is_relative()) path = case_directory_ / path;
        std::vector<particle_advection::ParticleSeed> seeds;
        ParticleFileInfo info;
        std::string error;
        if(!particle_advection::read_particle_file(
                path, config_.release_time_s, seeds, error, &info)) {
            throw std::runtime_error(error);
        }
        if(!particle_advection::quantize_particle_releases(
                seeds, substep_dt_s_, prescribed_, error)) {
            throw std::runtime_error(error);
        }
        if(info.release_time_override_applied) {
            log_info(
                "Particle release override applies to " +
                std::to_string(info.rows_using_global_release_time) +
                " row(s); per-row T values are ignored.");
        }
        particle_count_ = (ulong)prescribed_.size();
        for(const QuantizedParticleSeed& seed : prescribed_) {
            if(seed.release_step > total_substeps_) {
                throw std::runtime_error(
                    path.string() + ":" + std::to_string(seed.source_line) +
                    ": particle release is after the final CoolLBM frame");
            }
            std::size_t owner_level = 0u;
            std::array<double, 3u> lattice{};
            if(!find_owning_level(seed.position_m, owner_level, lattice)) {
                throw std::runtime_error(
                    path.string() + ":" + std::to_string(seed.source_line) +
                    ": particle position is outside the nested CoolLBM hierarchy");
            }
        }
    }

    void prepare_automatic() {
        if(!config_.release_interval_s.has_value() ||
           !config_.automatic_spacing_m.has_value()) {
            throw std::runtime_error(
                "automatic particle advection requires interval and spacing");
        }
        std::vector<ReleaseBatch> schedule;
        std::string error;
        if(!particle_advection::build_automatic_release_schedule(
                config_.release_time_s.value_or(0.0),
                *config_.release_interval_s,
                substep_dt_s_,
                total_substeps_,
                schedule,
                error,
                config_.max_particles)) {
            throw std::runtime_error(error);
        }
        for(const ReleaseBatch& batch : schedule) {
            for(std::uint64_t i = 0u; i < batch.multiplicity; ++i) {
                automatic_release_steps_.push_back((ulong)batch.step);
            }
        }
        if(automatic_release_steps_.empty()) {
            throw std::runtime_error(
                "automatic release schedule has no event inside this run");
        }

        std::array<double, 3u> minimum_m{};
        std::array<double, 3u> maximum_m{};
        if(config_.automatic_min_m.has_value()) {
            minimum_m = *config_.automatic_min_m;
            maximum_m = *config_.automatic_max_m;
        } else {
            const auto& coarse = levels_.front().spec;
            const auto& finest = levels_.back().spec;
            if(coarse.solver->grid().size(0u) < 3u ||
               coarse.solver->grid().size(1u) < 3u) {
                throw std::runtime_error(
                    "automatic nested particle seeding needs at least 3 coarse cells in x/y");
            }
            minimum_m[0] = coarse.lattice_origin_m[0] + coarse.spacing_m;
            maximum_m[0] = coarse.lattice_origin_m[0] +
                (double)(coarse.solver->grid().size(0u) - 2u) * coarse.spacing_m;
            minimum_m[1] = coarse.lattice_origin_m[1] + coarse.spacing_m;
            maximum_m[1] = coarse.lattice_origin_m[1] +
                (double)(coarse.solver->grid().size(1u) - 2u) * coarse.spacing_m;
            // Start at the center of the first air cell above compact ground
            // and stop one coarse cell below the global sky row.
            minimum_m[2] = finest.lattice_origin_m[2] +
                (double)finest.physical_first_z * finest.spacing_m;
            maximum_m[2] = coarse.lattice_origin_m[2] +
                (double)(coarse.physical_end_z - 1u) * coarse.spacing_m;
            if(maximum_m[2] < minimum_m[2]) {
                throw std::runtime_error(
                    "automatic nested particle seeding has insufficient vertical air domain");
            }
        }

        const std::array<double, 3u> global_min = {
            global_x_min_m(), global_y_min_m(), global_z_min_m() };
        const std::array<double, 3u> global_max = {
            global_x_max_m(), global_y_max_m(), global_z_max_m() };
        for(std::size_t axis = 0u; axis < 3u; ++axis) {
            if(minimum_m[axis] < global_min[axis] ||
               minimum_m[axis] >= global_max[axis] ||
               maximum_m[axis] < global_min[axis] ||
               maximum_m[axis] >= global_max[axis]) {
                throw std::runtime_error(
                    std::string("automatic ") + "xyz"[axis] +
                    " bounds are outside the nested CoolLBM hierarchy");
            }
            automatic_min_m_[axis] = minimum_m[axis];
            automatic_spacing_m_[axis] = (*config_.automatic_spacing_m)[axis];
            automatic_counts_[axis] = regular_count(
                minimum_m[axis],
                maximum_m[axis],
                automatic_spacing_m_[axis],
                "xyz"[axis]);
        }

        const std::uint64_t points_xy = checked_multiply(
            automatic_counts_[0], automatic_counts_[1],
            "automatic points per release");
        const std::uint64_t points = checked_multiply(
            points_xy, automatic_counts_[2],
            "automatic points per release");
        particle_count_ = (ulong)checked_multiply(
            points, automatic_release_steps_.size(),
            "automatic particle count");
    }

    void allocate_levels() {
        const char* const step_kernel = nested_integrator_kernel_name(config_.integrator);
        for(LevelState& level : levels_) {
            coollbm::solver::Solver& solver = *level.spec.solver;
            level.domains.reserve(solver.local_count());
            for(uint d = 0u; d < solver.local_count(); ++d) {
                coollbm::solver::Subdomain& domain = solver.local(d);
                const gpu::Device& device = domain.device();
                auto state = std::make_unique<DomainState>();
                state->domain = &domain;
                state->count = particle_count_;
                state->positions = gpu::MirroredBuffer<float>(device, particle_count_, 3u);
                state->birth_steps = gpu::MirroredBuffer<ulong>(device, particle_count_);
                state->death_steps = gpu::MirroredBuffer<ulong>(device, particle_count_);
                state->termination_steps = gpu::MirroredBuffer<ulong>(
                    device, particle_count_, 1u, gpu::HostMemory::pageable, infinite_step);
                state->statuses = gpu::MirroredBuffer<uchar>(device, particle_count_);
                state->previous_velocity = gpu::Buffer<float>(device, domain.cells(), 3u);
                state->migration_count = gpu::MirroredBuffer<uint>(device, 1ull);
                state->migration_ids = gpu::MirroredBuffer<ulong>(device, particle_count_);
                state->migration_destinations =
                    gpu::MirroredBuffer<uint>(device, particle_count_);
                state->migration_positions =
                    gpu::MirroredBuffer<float>(device, particle_count_, 3u);
                state->incoming_ids = gpu::MirroredBuffer<ulong>(device, particle_count_);
                state->incoming_positions =
                    gpu::MirroredBuffer<float>(device, particle_count_, 3u);

                state->copy_velocity = gpu::Launch(
                    device, "coollbm_advection_copy_velocity", domain.fields().velocity.size()).push(
                    state->previous_velocity, domain.fields().velocity, domain.fields().velocity.size());
                state->activate = gpu::Launch(
                    device, "coollbm_advection_nested_activate", particle_count_).push(
                    state->positions, state->birth_steps, state->death_steps,
                    state->termination_steps, state->statuses, domain.fields().flags,
                    (ulong)0ull, particle_count_,
                    level.z_lo_f, level.z_hi_f,
                    solver.grid().size(0u), solver.grid().size(1u), solver.grid().size(2u),
                    solver.grid().split(0u), solver.grid().split(1u), solver.grid().split(2u), d,
                    domain.extent(0u), domain.extent(1u), domain.extent(2u),
                    domain.origin(0u), domain.origin(1u), domain.origin(2u));
                state->step = gpu::Launch(device, step_kernel, particle_count_).push(
                    state->positions, state->birth_steps, state->death_steps,
                    state->termination_steps, state->statuses,
                    state->previous_velocity, domain.fields().velocity, domain.fields().flags,
                    (ulong)0ull, 0.0f, 1.0f, level.dt_scale,
                    level.z_lo_f, level.z_hi_f,
                    level.has_lower_level ? 1u : 0u,
                    level.has_upper_level ? 1u : 0u,
                    state->migration_count, state->migration_ids,
                    state->migration_destinations, state->migration_positions,
                    particle_count_,
                    solver.grid().size(0u), solver.grid().size(1u), solver.grid().size(2u),
                    solver.grid().split(0u), solver.grid().split(1u), solver.grid().split(2u), d,
                    domain.extent(0u), domain.extent(1u), domain.extent(2u),
                    domain.origin(0u), domain.origin(1u), domain.origin(2u));
                state->insert = gpu::Launch(
                    device, "coollbm_advection_nested_insert_migrants", particle_count_).push(
                    state->incoming_ids, state->incoming_positions,
                    (ulong)0ull, particle_count_, (ulong)0ull,
                    state->positions, state->death_steps,
                    state->termination_steps, state->statuses,
                    domain.fields().flags,
                    domain.extent(0u), domain.extent(1u), domain.extent(2u),
                    domain.origin(0u), domain.origin(1u), domain.origin(2u));
                level.domains.push_back(std::move(state));
            }
        }
    }

    static std::vector<FaceSlice> find_face_slices(coollbm::solver::Solver& solver,
                                                   const uint z_global) {
        const uint dx_count = solver.grid().split(0u);
        const uint dy_count = solver.grid().split(1u);
        const uint dz_count = solver.grid().split(2u);
        const uint nx_inner = solver.grid().size(0u) / dx_count;
        const uint ny_inner = solver.grid().size(1u) / dy_count;
        const uint nz_inner = solver.grid().size(2u) / dz_count;
        std::vector<FaceSlice> result;
        for(uint local = 0u; local < solver.local_count(); ++local) {
            const uint domain_x = (local % (dx_count * dy_count)) % dx_count;
            const uint domain_y = (local % (dx_count * dy_count)) / dx_count;
            const uint domain_z = local / (dx_count * dy_count);
            const uint z0 = domain_z * nz_inner;
            if(z_global < z0 || z_global >= z0 + nz_inner) continue;
            FaceSlice slice;
            slice.domain = &solver.local(local);
            slice.x0 = domain_x * nx_inner;
            slice.y0 = domain_y * ny_inner;
            slice.nx = nx_inner;
            slice.ny = ny_inner;
            slice.hx = dx_count > 1u ? 1u : 0u;
            slice.hy = dy_count > 1u ? 1u : 0u;
            const uint hz = dz_count > 1u ? 1u : 0u;
            slice.local_z = (z_global - z0) + hz;
            result.push_back(slice);
        }
        return result;
    }

    void build_interface_syncs() {
        interfaces_.clear();
        for(std::size_t i = 0u; i + 1u < levels_.size(); ++i) {
            InterfaceSync sync;
            sync.upper_level = i;
            sync.lower_level = i + 1u;
            const auto& u_spec = levels_[i].spec;
            const auto& l_spec = levels_[i + 1u].spec;
            const auto u_donor = find_face_slices(*u_spec.solver, u_spec.physical_first_z);
            const auto u_ghost = find_face_slices(*u_spec.solver, u_spec.lower_ghost_z);
            const auto l_donor = find_face_slices(*l_spec.solver, l_spec.physical_end_z - 1u);
            const auto l_ghost = find_face_slices(*l_spec.solver, l_spec.upper_ghost_z);
            bool gpu_ok = !u_donor.empty() &&
                u_donor.size() == u_ghost.size() &&
                u_donor.size() == l_donor.size() &&
                u_donor.size() == l_ghost.size();
            for(std::size_t p = 0u; gpu_ok && p < u_donor.size(); ++p) {
                if(u_donor[p].domain != u_ghost[p].domain ||
                   l_donor[p].domain != l_ghost[p].domain) {
                    gpu_ok = false;
                } else if(u_donor[p].domain->device().context() !=
                          l_donor[p].domain->device().context()) {
                    gpu_ok = false;
                } else if(l_donor[p].x0 != 2u * u_donor[p].x0 ||
                          l_donor[p].y0 != 2u * u_donor[p].y0 ||
                          l_donor[p].nx != 2u * u_donor[p].nx ||
                          l_donor[p].ny != 2u * u_donor[p].ny) {
                    gpu_ok = false;
                }
            }
            if(gpu_ok) {
                sync.use_gpu = true;
                sync.gpu_pairs.reserve(u_donor.size());
                for(std::size_t p = 0u; p < u_donor.size(); ++p) {
                    InterfaceGpuPair pair;
                    pair.upper_domain = u_donor[p].domain;
                    pair.lower_domain = l_donor[p].domain;
                    auto& c = *pair.upper_domain;
                    auto& f = *pair.lower_domain;
                    const ulong c_inner_count = (ulong)u_donor[p].nx * (ulong)u_donor[p].ny;
                    const ulong cp = (ulong)c.extent(0u) * (ulong)c.extent(1u);
                    const ulong fp = (ulong)f.extent(0u) * (ulong)f.extent(1u);
                    pair.sync_velocity = gpu::Launch(
                        c.device(), "coollbm_advection_nested_sync_ghost_velocity", c_inner_count).push(
                        c.fields().velocity, c.fields().flags,
                        f.fields().velocity, f.fields().flags,
                        u_donor[p].nx, u_donor[p].ny,
                        u_donor[p].hx, u_donor[p].hy, c.extent(0u), cp, c.cells(),
                        l_donor[p].hx, l_donor[p].hy, f.extent(0u), fp, f.cells(),
                        (ulong)u_donor[p].local_z, (ulong)u_ghost[p].local_z,
                        (ulong)l_donor[p].local_z, (ulong)l_ghost[p].local_z);
                    sync.gpu_pairs.push_back(std::move(pair));
                }
            }
            interfaces_.push_back(std::move(sync));
        }
    }

    void sync_interface_host_fallback(const InterfaceSync& iface) {
        const auto& u_spec = levels_[iface.upper_level].spec;
        const auto& l_spec = levels_[iface.lower_level].spec;
        coollbm::solver::Solver& u_solver = *u_spec.solver;
        coollbm::solver::Solver& l_solver = *l_spec.solver;
        const uint c_nx = u_solver.grid().size(0u);
        const uint c_ny = u_solver.grid().size(1u);
        const uint f_nx = l_solver.grid().size(0u);
        const uint f_ny = l_solver.grid().size(1u);

        auto download_plane = [](coollbm::solver::Solver& s, uint z_global,
                                 std::vector<float>& ux, std::vector<float>& uy,
                                 std::vector<float>& uz, std::vector<uchar>& fl) {
            const uint nx = s.grid().size(0u);
            const uint ny = s.grid().size(1u);
            const std::size_t n = (std::size_t)nx * (std::size_t)ny;
            ux.assign(n, 0.0f);
            uy.assign(n, 0.0f);
            uz.assign(n, 0.0f);
            fl.assign(n, 0u);
            const auto slices = find_face_slices(s, z_global);
            for(const FaceSlice& sl : slices) {
                const ulong lnx = sl.domain->extent(0u);
                const ulong lny = sl.domain->extent(1u);
                sl.domain->fields().velocity.download_plane_async(
                    sl.hx, sl.hx + sl.nx, sl.hy, sl.hy + sl.ny, sl.local_z, lnx, lny);
                sl.domain->fields().flags.download_plane_async(
                    sl.hx, sl.hx + sl.nx, sl.hy, sl.hy + sl.ny, sl.local_z, lnx, lny);
            }
            for(const FaceSlice& sl : slices) sl.domain->synchronize();
            for(const FaceSlice& sl : slices) {
                const ulong lnx = sl.domain->extent(0u);
                const ulong lny = sl.domain->extent(1u);
                for(uint y = 0u; y < sl.ny; ++y) {
                    for(uint x = 0u; x < sl.nx; ++x) {
                        const ulong loc = (ulong)(sl.hx + x) +
                            ((ulong)(sl.hy + y) + (ulong)sl.local_z * lny) * lnx;
                        const std::size_t g = (std::size_t)(sl.x0 + x) +
                            (std::size_t)(sl.y0 + y) * (std::size_t)nx;
                        ux[g] = sl.domain->fields().velocity.component(0u)[loc];
                        uy[g] = sl.domain->fields().velocity.component(1u)[loc];
                        uz[g] = sl.domain->fields().velocity.component(2u)[loc];
                        fl[g] = sl.domain->fields().flags[loc];
                    }
                }
            }
        };

        auto upload_velocity_plane = [](coollbm::solver::Solver& s, uint z_global,
                                        const std::vector<float>& ux,
                                        const std::vector<float>& uy,
                                        const std::vector<float>& uz) {
            const uint nx = s.grid().size(0u);
            const auto slices = find_face_slices(s, z_global);
            for(const FaceSlice& sl : slices) {
                const ulong lnx = sl.domain->extent(0u);
                const ulong lny = sl.domain->extent(1u);
                for(uint y = 0u; y < sl.ny; ++y) {
                    for(uint x = 0u; x < sl.nx; ++x) {
                        const ulong loc = (ulong)(sl.hx + x) +
                            ((ulong)(sl.hy + y) + (ulong)sl.local_z * lny) * lnx;
                        const std::size_t g = (std::size_t)(sl.x0 + x) +
                            (std::size_t)(sl.y0 + y) * (std::size_t)nx;
                        sl.domain->fields().velocity.component(0u)[loc] = ux[g];
                        sl.domain->fields().velocity.component(1u)[loc] = uy[g];
                        sl.domain->fields().velocity.component(2u)[loc] = uz[g];
                    }
                }
                sl.domain->fields().velocity.upload_plane_async(
                    sl.hx, sl.hx + sl.nx, sl.hy, sl.hy + sl.ny, sl.local_z, lnx, lny);
            }
            for(const FaceSlice& sl : slices) sl.domain->synchronize();
        };

        std::vector<float> cd_ux, cd_uy, cd_uz, cg_ux, cg_uy, cg_uz;
        std::vector<float> fd_ux, fd_uy, fd_uz, fg_ux, fg_uy, fg_uz;
        std::vector<uchar> cd_fl, cg_fl, fd_fl, fg_fl;
        download_plane(u_solver, u_spec.physical_first_z, cd_ux, cd_uy, cd_uz, cd_fl);
        download_plane(u_solver, u_spec.lower_ghost_z, cg_ux, cg_uy, cg_uz, cg_fl);
        download_plane(l_solver, l_spec.physical_end_z - 1u, fd_ux, fd_uy, fd_uz, fd_fl);
        download_plane(l_solver, l_spec.upper_ghost_z, fg_ux, fg_uy, fg_uz, fg_fl);

        for(uint cy = 0u; cy < c_ny; ++cy) {
            for(uint cx = 0u; cx < c_nx; ++cx) {
                const std::size_t ci = (std::size_t)cx + (std::size_t)cy * (std::size_t)c_nx;
                if((cg_fl[ci] & (uchar)3u) == 0u) {
                    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                    uint open = 0u;
                    for(uint oy = 0u; oy < 2u; ++oy) {
                        for(uint ox = 0u; ox < 2u; ++ox) {
                            const std::size_t fi = (std::size_t)(2u * cx + ox) +
                                (std::size_t)(2u * cy + oy) * (std::size_t)f_nx;
                            if((fd_fl[fi] & (uchar)1u) == 0u) {
                                sx += fd_ux[fi];
                                sy += fd_uy[fi];
                                sz += fd_uz[fi];
                                ++open;
                            }
                        }
                    }
                    if(open > 0u) {
                        const float inv = 1.0f / (float)open;
                        cg_ux[ci] = sx * inv;
                        cg_uy[ci] = sy * inv;
                        cg_uz[ci] = sz * inv;
                    } else {
                        cg_ux[ci] = cg_uy[ci] = cg_uz[ci] = 0.0f;
                    }
                }
                const bool cd_open = (cd_fl[ci] & (uchar)1u) == 0u;
                const float ux = cd_open ? cd_ux[ci] : 0.0f;
                const float uy = cd_open ? cd_uy[ci] : 0.0f;
                const float uz = cd_open ? cd_uz[ci] : 0.0f;
                for(uint oy = 0u; oy < 2u; ++oy) {
                    for(uint ox = 0u; ox < 2u; ++ox) {
                        const std::size_t fi = (std::size_t)(2u * cx + ox) +
                            (std::size_t)(2u * cy + oy) * (std::size_t)f_nx;
                        if((fg_fl[fi] & (uchar)3u) == 0u) {
                            fg_ux[fi] = ux;
                            fg_uy[fi] = uy;
                            fg_uz[fi] = uz;
                        }
                    }
                }
            }
        }
        upload_velocity_plane(u_solver, u_spec.lower_ghost_z, cg_ux, cg_uy, cg_uz);
        upload_velocity_plane(l_solver, l_spec.upper_ghost_z, fg_ux, fg_uy, fg_uz);
    }

    void prepare_all_level_velocities() {
        // 1. Refresh macroscopic velocity and halos on every level's interior.
        for(LevelState& level : levels_) {
            level.spec.solver->prepare_advection();
        }
        // 2. Populate fresh adjacent-level velocities into open internal
        //    interface ghost rows (CELL_GAS under Rohde volumetric bridge).
        for(InterfaceSync& iface : interfaces_) {
            if(iface.use_gpu) {
                for(auto& pair : iface.gpu_pairs) {
                    pair.upper_domain->synchronize();
                    pair.lower_domain->synchronize();
                }
                for(auto& pair : iface.gpu_pairs) {
                    pair.sync_velocity.submit();
                }
                for(auto& pair : iface.gpu_pairs) {
                    pair.upper_domain->synchronize();
                }
            } else {
                sync_interface_host_fallback(iface);
            }
        }
        // 3. Exchange XY/Z halos again on split levels so the freshly populated
        //    interface ghost rows have consistent 1-cell halos across GPU seams.
        for(LevelState& level : levels_) {
            if(level.spec.solver->grid().any_split()) {
                level.spec.solver->halos().exchange(coollbm::solver::HaloField::macros);
            }
        }
        finish_all_levels();
    }

    void initialize_level_data() {
        if(config_.mode == Mode::Automatic) {
            initialize_automatic_levels();
            return;
        }
        std::vector<std::size_t> seed_levels((size_t)particle_count_, 0u);
        std::vector<uint> seed_domains((size_t)particle_count_, 0u);
        std::vector<std::array<float, 3u>> seed_pos((size_t)particle_count_);
        for(ulong id = 0ull; id < particle_count_; ++id) {
            const QuantizedParticleSeed& seed = prescribed_[(size_t)id];
            std::size_t owner_level = 0u;
            std::array<double, 3u> lattice{};
            if(!find_owning_level(seed.position_m, owner_level, lattice)) {
                throw std::runtime_error(
                    "prescribed nested particle failed level assignment");
            }
            seed_levels[(size_t)id] = owner_level;
            seed_domains[(size_t)id] = owner_domain(lattice, *levels_[owner_level].spec.solver);
            seed_pos[(size_t)id] = { (float)lattice[0], (float)lattice[1], (float)lattice[2] };
        }

        for(std::size_t li = 0u; li < levels_.size(); ++li) {
            LevelState& level = levels_[li];
            for(uint d = 0u; d < (uint)level.domains.size(); ++d) {
                DomainState& state = *level.domains[d];
                std::fill(
                    state.statuses.data(),
                    state.statuses.data() + particle_count_,
                    (uchar)ParticleStatus::unused);
                for(ulong id = 0ull; id < particle_count_; ++id) {
                    const QuantizedParticleSeed& seed = prescribed_[(size_t)id];
                    state.birth_steps[id] = (ulong)seed.release_step;
                    state.death_steps[id] =
                        checked_death_step((ulong)seed.release_step, lifetime_);
                    state.termination_steps[id] = infinite_step;
                    if(seed_levels[(size_t)id] != li || seed_domains[(size_t)id] != d) {
                        continue;
                    }
                    state.positions[id] = seed_pos[(size_t)id][0];
                    state.positions[particle_count_ + id] = seed_pos[(size_t)id][1];
                    state.positions[2ull * particle_count_ + id] = seed_pos[(size_t)id][2];
                    state.statuses[id] = (uchar)ParticleStatus::pending;
                }
                state.positions.upload();
                state.birth_steps.upload();
                state.death_steps.upload();
                state.termination_steps.upload();
                state.statuses.upload();
            }
        }
    }

    void initialize_automatic_levels() {
        for(std::size_t li = 0u; li < levels_.size(); ++li) {
            LevelState& level = levels_[li];
            coollbm::solver::Solver& solver = *level.spec.solver;
            for(uint d = 0u; d < (uint)level.domains.size(); ++d) {
                DomainState& state = *level.domains[d];
                const gpu::Device& device = state.domain->device();
                state.release_steps = std::make_unique<gpu::MirroredBuffer<ulong>>(
                    device, (ulong)automatic_release_steps_.size());
                std::copy(
                    automatic_release_steps_.begin(),
                    automatic_release_steps_.end(),
                    state.release_steps->data());
                state.release_steps->upload();
                state.initialize_regular = gpu::Launch(
                    device, "coollbm_advection_nested_initialize_regular", particle_count_).push(
                    state.positions, state.birth_steps, state.death_steps,
                    state.termination_steps, state.statuses, *state.release_steps,
                    (ulong)automatic_release_steps_.size(),
                    automatic_counts_[0], automatic_counts_[1], automatic_counts_[2],
                    automatic_min_m_[0], automatic_min_m_[1], automatic_min_m_[2],
                    automatic_spacing_m_[0], automatic_spacing_m_[1], automatic_spacing_m_[2],
                    level.spec.lattice_origin_m[0],
                    level.spec.lattice_origin_m[1],
                    level.spec.lattice_origin_m[2],
                    level.spec.spacing_m,
                    level.z_min_m, level.z_max_m,
                    level.z_lo_f, level.z_hi_f,
                    level.has_lower_level ? 1u : 0u,
                    level.has_upper_level ? 1u : 0u,
                    (ulong)lifetime_.steps, particle_count_,
                    solver.grid().size(0u), solver.grid().size(1u), solver.grid().size(2u),
                    solver.grid().split(0u), solver.grid().split(1u), solver.grid().split(2u), d);
                state.initialize_regular.submit();
            }
        }
        finish_all_levels();
    }

    void migrate(const ulong substep_end) {
        std::vector<std::vector<std::vector<HostMigration>>> incoming(levels_.size());
        for(std::size_t li = 0u; li < levels_.size(); ++li) {
            incoming[li].resize(levels_[li].domains.size());
        }

        bool any_migrants = false;
        for(std::size_t src_li = 0u; src_li < levels_.size(); ++src_li) {
            LevelState& src_level = levels_[src_li];
            for(auto& source_ptr : src_level.domains) {
                DomainState& source = *source_ptr;
                source.migration_count.download();
                const ulong count = std::min(
                    (ulong)source.migration_count[0], particle_count_);
                if(count == 0ull) continue;
                any_migrants = true;
                source.migration_ids.download(0ull, count);
                source.migration_destinations.download(0ull, count);
                source.migration_positions.download(0ull, count);
                source.migration_positions.download(particle_count_, count);
                source.migration_positions.download(2ull * particle_count_, count);

                for(ulong i = 0ull; i < count; ++i) {
                    const ulong id = source.migration_ids[i];
                    const uint dest = source.migration_destinations[i];
                    const float sx = source.migration_positions[i];
                    const float sy = source.migration_positions[particle_count_ + i];
                    const float sz = source.migration_positions[2ull * particle_count_ + i];

                    if(dest == kMigrateUpSentinel || dest == kMigrateDownSentinel) {
                        const bool going_up = (dest == kMigrateUpSentinel);
                        const double z_m = src_level.spec.lattice_origin_m[2] +
                            (double)sz * src_level.spec.spacing_m;
                        std::size_t dst_li = going_up ? (src_li - 1u) : (src_li + 1u);
                        if(going_up) {
                            while(dst_li > 0u && z_m >= levels_[dst_li].z_max_m) {
                                --dst_li;
                            }
                        } else {
                            while(dst_li + 1u < levels_.size() && z_m < levels_[dst_li].z_min_m) {
                                ++dst_li;
                            }
                        }
                        const LevelState& dst_level = levels_[dst_li];
                        const double ratio_scale =
                            (double)dst_level.spec.ratio_to_coarse /
                            (double)src_level.spec.ratio_to_coarse;
                        const double x_dst = ((double)sx + 0.5) * ratio_scale - 0.5;
                        const double y_dst = ((double)sy + 0.5) * ratio_scale - 0.5;
                        const double z_agl = src_level.spec.z_begin_agl_m +
                            ((double)sz - (double)src_level.spec.physical_first_z + 0.5) *
                            src_level.spec.spacing_m;
                        const double z_dst =
                            (z_agl - dst_level.spec.z_begin_agl_m) / dst_level.spec.spacing_m +
                            (double)dst_level.spec.physical_first_z - 0.5;

                        const uint dnx = dst_level.spec.solver->grid().size(0u);
                        const uint dny = dst_level.spec.solver->grid().size(1u);
                        const float xf = clamp_float_half_open(
                            x_dst, -0.5f, static_cast<float>(dnx) - 0.5f);
                        const float yf = clamp_float_half_open(
                            y_dst, -0.5f, static_cast<float>(dny) - 0.5f);
                        float zf = static_cast<float>(z_dst);
                        if(going_up && zf < dst_level.z_lo_f) {
                            zf = dst_level.z_lo_f;
                        } else if(!going_up && zf >= dst_level.z_hi_f) {
                            zf = std::nextafter(dst_level.z_hi_f, dst_level.z_lo_f);
                        }
                        zf = clamp_float_half_open(zf, dst_level.z_lo_f, dst_level.z_hi_f);

                        const uint dst_dom = owner_domain(
                            { (double)xf, (double)yf, (double)zf }, *dst_level.spec.solver);
                        if(dst_dom >= incoming[dst_li].size()) {
                            throw std::runtime_error(
                                "nested cross-level particle migration targets a non-local CUDA domain");
                        }
                        incoming[dst_li][dst_dom].push_back(HostMigration{ id, xf, yf, zf });
                        ++level_migrated_particles_;
                    } else {
                        if(dest >= incoming[src_li].size()) {
                            throw std::runtime_error(
                                "nested intra-level particle migration targets a non-local CUDA domain");
                        }
                        incoming[src_li][dest].push_back(HostMigration{ id, sx, sy, sz });
                    }
                }
                migrated_particles_ += (std::uint64_t)count;
            }
        }
        if(!any_migrants) return;

        for(std::size_t li = 0u; li < levels_.size(); ++li) {
            for(uint d = 0u; d < (uint)levels_[li].domains.size(); ++d) {
                DomainState& destination = *levels_[li].domains[d];
                const auto& records = incoming[li][d];
                const ulong count = (ulong)records.size();
                if(count == 0ull) continue;
                for(ulong i = 0ull; i < count; ++i) {
                    destination.incoming_ids[i] = records[(size_t)i].id;
                    destination.incoming_positions[i] = records[(size_t)i].x;
                    destination.incoming_positions[particle_count_ + i] =
                        records[(size_t)i].y;
                    destination.incoming_positions[2ull * particle_count_ + i] =
                        records[(size_t)i].z;
                }
                destination.incoming_ids.upload(0ull, count);
                destination.incoming_positions.upload(0ull, count);
                destination.incoming_positions.upload(particle_count_, count);
                destination.incoming_positions.upload(2ull * particle_count_, count);
                destination.insert.over(count).bind(2u, count).bind(4u, substep_end).submit();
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
                0.0, *config_.output_interval_s, coarse_dt_s_,
                total_coarse_steps_, schedule, error)) {
            throw std::runtime_error(
                "invalid nested particle output interval: " + error);
        }
        for(const ReleaseBatch& batch : schedule) {
            output_steps_.push_back(batch.step);
        }
        std::sort(output_steps_.begin(), output_steps_.end());
        output_steps_.erase(
            std::unique(output_steps_.begin(), output_steps_.end()),
            output_steps_.end());
    }

    void finish_all_levels() {
        for(LevelState& level : levels_) {
            for(auto& state : level.domains) state->domain->synchronize();
        }
    }
};

NestedParticleAdvection::NestedParticleAdvection(
    std::vector<NestedParticleAdvectionLevel> levels,
    particle_advection::Config config,
    const double coarse_dt_s,
    const std::uint64_t total_coarse_steps,
    std::filesystem::path case_directory,
    std::filesystem::path output_directory,
    std::string output_stem)
    : impl_(std::make_unique<Impl>(
          std::move(levels), std::move(config), coarse_dt_s, total_coarse_steps,
          std::move(case_directory), std::move(output_directory),
          std::move(output_stem))) {}

NestedParticleAdvection::~NestedParticleAdvection() = default;

void NestedParticleAdvection::initialize() {
    impl_->initialize();
}

void NestedParticleAdvection::refresh_velocity_before_coarse_step() {
    impl_->refresh_velocity_before_coarse_step();
}

void NestedParticleAdvection::advance_after_coarse_step(
    const std::uint64_t coarse_step_begin) {
    impl_->advance_after_coarse_step(coarse_step_begin);
}

bool NestedParticleAdvection::write_snapshot_if_due(
    const std::uint64_t coarse_step,
    const bool force) {
    return impl_->write_snapshot(coarse_step, force);
}

std::uint64_t NestedParticleAdvection::particle_count() const {
    return impl_->particle_count();
}

std::uint64_t NestedParticleAdvection::migrated_particles() const {
    return impl_->migrated_particles();
}

std::uint64_t NestedParticleAdvection::level_migrated_particles() const {
    return impl_->level_migrated_particles();
}

std::uint32_t NestedParticleAdvection::substeps_per_coarse_step() const {
    return impl_->substeps_per_coarse_step();
}

double NestedParticleAdvection::substep_dt_s() const {
    return impl_->substep_dt_s();
}

} // namespace coollbm
