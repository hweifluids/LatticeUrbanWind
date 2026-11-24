#pragma once

// Console reports of a CoolLBM run: the banner at start-up, the run report
// printed once a solver is initialized (lattice, decomposition, GPUs, memory,
// momentum lattice and DDF storage, enabled features, transport coefficients),
// and the workload a solver or a nested hierarchy advances per reported step,
// which is the basis of the MLUPS and GB/s figures of the run progress.

#include "progress.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace coollbm::solver {
class Solver;
}
namespace coollbm {
struct NestedLbmLevel;
}

namespace coollbm::app {

void print_banner(const std::vector<std::string>& subtitle_lines = {
	"CoolLBM Version 4.0.0 - General LBM",
	"General-Purpose Multi-GPU / MPI CUDA Lattice-Boltzmann Solver"
});
// `last_step` is the step the run ends at (open_ended when unknown).
void print_run_report(const coollbm::solver::Solver& solver, std::uint64_t last_step);

// One step of the lattice: every cell once.
Workload workload_of(const coollbm::solver::Solver& solver);
// One coarse step of a nested hierarchy: every level as often as it subcycles.
Workload workload_of(const std::vector<coollbm::NestedLbmLevel>& levels);

// Advances `solver` by `steps` time steps with run progress. The first call
// initializes the solver, prints the run report and starts the progress over
// steps 0..total_steps (or over this call's steps when total_steps is
// open_ended); the progress closes when total_steps is reached.
void run_steps(coollbm::solver::Solver& solver, std::uint64_t steps = open_ended,
	std::uint64_t total_steps = open_ended, bool synchronize_after = true);

// Prints the workload of a nested run and starts its progress (coarse steps
// `step` to `last_step`).
void begin_nested_progress(const void* owner, const std::vector<coollbm::NestedLbmLevel>& levels,
	std::uint64_t step, std::uint64_t last_step);

} // namespace coollbm::app
