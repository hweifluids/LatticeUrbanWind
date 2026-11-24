#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

class LBM;

namespace luw {

struct NestedDeviceFace;
struct NestedVolumetricFace;

enum class NestedPlaneSide : std::uint8_t {
	Bottom,
	Top
};

enum class NestedPlaneLocation : std::uint8_t {
	Boundary,
	AdjacentInterior
};

struct NestedMacroPlane {
	std::uint32_t nx = 0u;
	std::uint32_t ny = 0u;
	std::vector<float> rho;
	std::vector<float> ux;
	std::vector<float> uy;
	std::vector<float> uz;
	std::vector<float> temperature;
	std::vector<unsigned char> flags;
	std::vector<std::uint8_t> aperture_mask;

	std::uint64_t size() const;
	bool valid() const;
};

struct NestedLbmLevel {
	LBM* solver = nullptr;
	std::uint32_t refinement_to_parent = 1u;
	double dt_si = 0.0;
	std::string label;

	std::uint32_t lower_ghost_z = 0u;
	std::uint32_t upper_ghost_z = 0u;
	std::uint32_t physical_first_z = 0u;
	std::uint32_t physical_end_z = 0u;
	std::shared_ptr<NestedDeviceFace> lower_face_cache;
	std::shared_ptr<NestedVolumetricFace> lower_vol_cache;
};

struct NestedPlaneWriteOptions {
	bool write_flags = false;
};

class NestedMacroPlaneBridge {
public:
	static NestedMacroPlane read(
		NestedLbmLevel& level,
		NestedPlaneSide side,
		NestedPlaneLocation location = NestedPlaneLocation::AdjacentInterior);
	static void write(NestedLbmLevel& level,
	                  NestedPlaneSide side,
	                  const NestedMacroPlane& plane,
	                  NestedPlaneWriteOptions options = {},
	                  NestedPlaneLocation location = NestedPlaneLocation::Boundary);

	static NestedMacroPlane restrict_4_to_1(const NestedMacroPlane& fine);
	static NestedMacroPlane prolong_1_to_4(const NestedMacroPlane& coarse);

	static void exchange(NestedLbmLevel& upper,
	                     NestedLbmLevel& lower,
	                     NestedPlaneWriteOptions options = {});
	static void exchange_host(NestedLbmLevel& upper,
	                          NestedLbmLevel& lower,
	                          NestedPlaneWriteOptions options = {});
};

enum class NestedExchangePhase : std::uint8_t {
	Initial,
	BeforeFinerStep,
	AfterFinerStep
};

class NestedVolumetricBridge {
public:
	static bool supported(NestedLbmLevel& upper, NestedLbmLevel& lower);
	static void exchange(NestedLbmLevel& upper,
	                     NestedLbmLevel& lower,
	                     NestedExchangePhase phase);
};

using NestedLevelStepHook = std::function<void(NestedLbmLevel&, double time_si, std::uint64_t native_step)>;
using NestedInterfaceHook = std::function<void(NestedLbmLevel& upper, NestedLbmLevel& lower, NestedExchangePhase phase)>;

class NestedLbmScheduler {
public:
	explicit NestedLbmScheduler(std::vector<NestedLbmLevel> levels);

	void set_level_before_step_hook(NestedLevelStepHook hook);
	void set_level_after_step_hook(NestedLevelStepHook hook);
	void set_interface_hook(NestedInterfaceHook hook);

	void initialize();
	void advance_one_coarse_step();
	void finish();

	bool initialized() const { return initialized_; }
	std::uint64_t coarse_step_count() const { return coarse_step_count_; }
	double physical_time_si() const { return physical_time_si_; }
	const std::vector<NestedLbmLevel>& levels() const { return levels_; }
	std::vector<NestedLbmLevel>& levels() { return levels_; }

private:
	void validate_or_fail() const;
	void advance_recursive(std::size_t level_index);
	void call_interface(std::size_t upper_index, NestedExchangePhase phase);

	std::vector<NestedLbmLevel> levels_;
	std::vector<double> level_time_si_;
	NestedLevelStepHook before_step_hook_;
	NestedLevelStepHook after_step_hook_;
	NestedInterfaceHook interface_hook_;
	bool initialized_ = false;
	std::uint64_t coarse_step_count_ = 0u;
	double physical_time_si_ = 0.0;
};

class NestedRunDriver {
public:
	explicit NestedRunDriver(NestedLbmScheduler& scheduler) : scheduler_(scheduler) {}

	void initialize();
	void run_one();
	void run(std::uint64_t coarse_steps, const std::function<void(NestedLbmScheduler&)>& after_step = {});

private:
	NestedLbmScheduler& scheduler_;
};

} // namespace luw
