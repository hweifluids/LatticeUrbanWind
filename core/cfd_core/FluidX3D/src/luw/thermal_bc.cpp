#include "thermal_bc.hpp"
#include "context.hpp"
#include "report.hpp"

namespace luw::bc {

using namespace luw::cases;

void resolve_thermal_coupling_stage(CaseContext& ctx) {
	CaseSettings& deck = ctx.deck;
	const InflowData& inflow = ctx.inflow;
	ThermalReference& thermal = ctx.thermal;
	thermal.thermal_boundary_available =
		!deck.dataset_generation && !deck.profile_generation &&
		inflow.csv_has_temperature && inflow.csv_rows_with_temperature > 0ull;
	thermal.thermal_coupling =
		luw::cfd::resolve_thermal_coupling(
			deck.buoyancy_enabled, thermal.thermal_boundary_available);
	deck.buoyancy_enabled = thermal.thermal_coupling.buoyancy_active;
	if (thermal.thermal_coupling.fallback_applied) {
		print_kv_row("Buoyancy active",
			"false (fallback: no valid temperature boundary)");
		print_kv_row("WARNING",
			"buoyancy requested without a temperature boundary; feedback disabled");
	} else {
		print_kv_row("Buoyancy active", deck.buoyancy_enabled
			? string("true (temperature boundary detected)")
			: string("false (requested off)"));
	}
}

} // namespace luw::bc
