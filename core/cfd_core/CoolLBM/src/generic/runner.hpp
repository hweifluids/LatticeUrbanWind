#pragma once

#include "deck.hpp"

#include <string>

namespace coollbm::generic {

struct RunSummary {
    bool succeeded = false;
    std::uint64_t steps_completed = 0u;
    double preprocess_seconds = 0.0;
    double solve_seconds = 0.0;
    double total_seconds = 0.0;
    std::uint64_t avg_samples = 0u;
    std::uint64_t particles_total = 0u;
    std::uint64_t particles_migrated = 0u;
    std::uint64_t particles_cross_level = 0u;
    std::string error;
};

// Runs a validated CoolLBMDeck on GPU (single-level or vertically nested,
// single-GPU, multi-GPU, or MPI), writing all configured field, statistics,
// probe, diagnostics, and Lagrangian particle outputs.
bool run_coollbm_case(const CoolLBMDeck& deck, RunSummary& summary);

} // namespace coollbm::generic
