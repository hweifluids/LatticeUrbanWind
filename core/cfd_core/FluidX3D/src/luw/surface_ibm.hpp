#pragma once

#include "surface_ibm_config.hpp"
#include "surface_ibm_geometry.hpp"
#include "lattice_config.hpp"

#include <cstdint>
#include <memory>
#include <vector>

class LBM;

namespace luw::surface_ibm {

void verify_attach_preflight(
	const Config& config,
	const std::vector<Marker>& markers,
	bool initialized,
	bool already_attached,
	bool storage_enabled);

struct Statistics {
	bool valid = false;
	std::uint64_t markers = 0u;
	std::uint64_t fragments = 0u;
	std::uint64_t active_cells = 0u;
	std::uint64_t cleared_solid_cells = 0u;
	bool wall_model = false;
	std::uint64_t wall_model_core_cells = 0u;
	bool device_resident = false;
	unsigned iterations = 0u;
	bool converged = false;
	std::uint64_t nonconverged_steps = 0u;
	float minimum_coupling = 0.0f;
	float maximum_coupling = 0.0f;
	float max_slip_lu = 0.0f;
	float peak_max_slip_lu = 0.0f;
	float rms_slip_lu = 0.0f;
	float3 reaction_force_lu{};
	float3 reaction_torque_lu{};
};

class Runtime final : public luw::ImmersedForcing {
public:
	Runtime(LBM& solver, const std::vector<Marker>& markers, const Config& config);
	~Runtime() override;

	Runtime(const Runtime&) = delete;
	Runtime& operator=(const Runtime&) = delete;

	void prepare_step() override;
	Statistics statistics() const;

private:
	class Impl;
	std::unique_ptr<Impl> impl_;
};

void attach(LBM& solver, const std::vector<Marker>& markers);
Statistics statistics(const LBM& solver);

} // namespace luw::surface_ibm
