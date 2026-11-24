#pragma once

#include "../utilities.hpp"

namespace luw::cases {
struct CaseSettings;
}

namespace luw::run {

struct RunSchedule {
	static constexpr ulong default_run_steps = 20001ull;
	ulong base_run_steps = 0ull;
	ulong extra_run_steps = 0ull;
	ulong total_steps = 0ull;
	ulong unsteady_interval = 0ull;
	bool do_avg = false;
	ulong avg_window = 0ull;
	ulong avg_stride = 1ull;
	ulong avg_start_t = max_ulong;
	ulong probe_window = 0ull;
	ulong probe_start_t = max_ulong;
};

RunSchedule make_run_schedule(const cases::CaseSettings& deck, bool probes_requested);

} // namespace luw::run
