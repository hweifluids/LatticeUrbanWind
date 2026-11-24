#pragma once

// Worker threads of the host-side boundary construction.

namespace coollbm::bc {

// Active processors of all processor groups (Windows), else the hardware
// concurrency; 4 when unknown.
unsigned available_worker_threads();

} // namespace coollbm::bc
