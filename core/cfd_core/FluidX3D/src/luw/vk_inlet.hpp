#pragma once

#include "vk_inlet_settings.hpp"

#include <memory>

class LBM;

namespace luw::bc {

class VonKarmanInletUpdater {
public:
	explicit VonKarmanInletUpdater(const VkInletRuntimeConfig& cfg);
	~VonKarmanInletUpdater();
	VonKarmanInletUpdater(const VonKarmanInletUpdater&) = delete;
	VonKarmanInletUpdater& operator=(const VonKarmanInletUpdater&) = delete;

	bool initialize(LBM& solver);
	bool active() const;
	bool update(LBM& solver, ulong t);
	bool update_at_lattice_time(LBM& solver, double lattice_time);

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

} // namespace luw::bc
