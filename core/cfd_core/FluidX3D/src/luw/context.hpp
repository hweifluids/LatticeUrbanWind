#pragma once

#include "domain.hpp"
#include "geometry.hpp"
#include "physics.hpp"
#include "settings.hpp"
#include "terrain.hpp"
#include "inflow_data.hpp"
#include "thermal_bc.hpp"
#include "probes.hpp"

namespace luw::cases {

struct CaseContext {
	CaseSettings deck;
	run::ProbePlan probes;
	CaseDomain domain;
	bc::InflowData inflow;
	bc::ThermalReference thermal;
	CasePhysics physics;
	CaseGeometry geometry;
	CaseTerrain terrain;
	double last_normal_steps_per_second_hint = 0.0;
};

} // namespace luw::cases
