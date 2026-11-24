#include "damping_layers.hpp"
#include "patch_fields.hpp"
#include "settings.hpp"
#include "status_line.hpp"
#include "../lbm.hpp"

namespace luw::bc {

void configure_temperature_outlet(LBM& solver, const cases::CaseSettings& deck, const std::string& bc) {
	const int face = deck.downstream_open_face ? buffer_face_id_from_bc(bc) : 0;
	if (!solver.set_temperature_outlet_face(face)) {
		abort_case("| ERROR: scalar outlet needs at least two cells per GPU domain along its normal. |");
	}
}

} // namespace luw::bc
