#pragma once

#include "progress.hpp"

#include <cstdint>
#include <vector>

class LBM;

namespace luw {
struct NestedLbmLevel;
}

namespace luw::app {

void print_run_report(const LBM& solver, std::uint64_t last_step);

Workload workload_of(const LBM& solver);
Workload workload_of(const std::vector<luw::NestedLbmLevel>& levels);

void run_steps(LBM& solver, std::uint64_t steps = open_ended,
               std::uint64_t total_steps = open_ended, bool synchronize_after = true);

void begin_nested_progress(const void* owner, const std::vector<luw::NestedLbmLevel>& levels,
                           std::uint64_t step, std::uint64_t last_step);

} // namespace luw::app
