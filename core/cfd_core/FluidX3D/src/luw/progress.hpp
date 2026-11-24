#pragma once

#include "../utilities.hpp"

#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

namespace luw::app {

inline constexpr std::uint64_t open_ended = std::numeric_limits<std::uint64_t>::max();

enum class ProgressOutput { automatic, line, json, off };

bool parse_progress_output(const std::string& text, ProgressOutput& output);
const char* progress_output_name(ProgressOutput output);

struct Workload {
	std::uint64_t cell_updates = 0u;
	std::uint64_t bytes = 0u;
	unsigned levels = 1u;
};

class StepRate {
public:
	void clear() { samples_.clear(); }
	void add(double seconds, std::uint64_t step);
	double rate() const;
private:
	std::deque<std::pair<double, std::uint64_t>> samples_;
};

class PhaseEta {
public:
	void clear() { *this = PhaseEta(); }
	void plan(std::uint64_t total_steps, std::uint64_t window_start, std::uint64_t window_steps,
		double plain_rate_hint, double sample_seconds_hint, std::uint64_t stride);
	void record(bool in_window, double seconds, bool sampled, double fallback);
	bool planned() const { return planned_; }
	bool timed() const { return step_count_ > 0u; }
	double plain_step_seconds(double fallback) const;
	double sample_seconds() const { return sample_count_ ? sample_sum_ / (double)sample_count_ : 0.0; }
	double window_step_seconds(double fallback) const { return plain_step_seconds(fallback) + sample_seconds() / (double)stride_; }
	double remaining(std::uint64_t t, double fallback) const;
	std::uint64_t samples_after(std::uint64_t t) const;
private:
	bool planned_ = false;
	bool window_ = false;
	std::uint64_t total_ = 0u, start_ = 0u, stride_ = 1u;
	double step_sum_ = 0.0, sample_sum_ = 0.0;
	std::uint64_t step_count_ = 0u, sample_count_ = 0u;
};

struct ProgressSnapshot {
	std::uint64_t step = 0u;
	std::uint64_t first = 0u;
	std::uint64_t last = open_ended;
	double elapsed = 0.0;
	double steps_per_second = 0.0;
	double eta = -1.0;
	Workload work;
	double mlups() const { return (double)work.cell_updates * steps_per_second * 1.0E-6; }
	double bandwidth_gbs() const { return (double)work.bytes * steps_per_second * 1.0E-9; }
};

std::string progress_status_row(const ProgressSnapshot& s);
std::string progress_summary_row(const ProgressSnapshot& s);
std::string progress_record(const ProgressSnapshot& s, const char* event);

class RunProgress {
public:
	using ClockFunction = double (*)();

	void select_output(ProgressOutput output) { requested_.store(output); }
	ProgressOutput output() const;
	void use_clock(ClockFunction clock) { clock_ = clock; }

	void begin(const void* owner, const Workload& work, std::uint64_t step, std::uint64_t first, std::uint64_t last);
	bool runs(const void* owner) const;
	bool retarget(const void* owner, std::uint64_t first, std::uint64_t last);
	void advance(const std::uint64_t step) noexcept { step_.store(step, std::memory_order_relaxed); }
	void end(const void* owner);
	void abandon(const std::string& reason);

	void plan_phases(std::uint64_t total_steps, std::uint64_t window_start, std::uint64_t window_steps,
		double plain_rate_hint, double sample_seconds_hint, std::uint64_t stride);
	void record_iteration(bool in_window, double seconds, bool sampled);
	double plain_steps_per_second() const;
	double window_steps_per_second() const;

	double steps_per_second() const;
	double eta_seconds() const;
	ProgressSnapshot snapshot() const;

	void poll();

private:
	double now() const;
	void sample_locked(double now) const;
	double measured_step_seconds_locked() const;
	double eta_locked(double now, std::uint64_t step) const;
	ProgressSnapshot snapshot_locked(double now) const;
	void publish(unsigned session, const std::string& row, const std::string& record);

	std::atomic<ProgressOutput> requested_{ProgressOutput::automatic};
	ClockFunction clock_ = nullptr;
	std::atomic<std::uint64_t> step_{0u};
	std::atomic<unsigned> session_{0u};

	mutable std::mutex mutex_;
	mutable StepRate rate_;
	bool active_ = false;
	const void* owner_ = nullptr;
	Workload work_;
	std::uint64_t first_ = 0u, last_ = open_ended, begin_step_ = 0u;
	double begin_time_ = 0.0, line_time_ = 0.0, record_time_ = 0.0;
	PhaseEta eta_;
};

RunProgress& run_progress();
void poll_run_progress();

} // namespace luw::app
