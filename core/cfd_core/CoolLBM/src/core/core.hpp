#pragma once

// CULBM host foundation library (umbrella header).
//
// The implementation lives in namespace coollbm::core. The solver sources call
// these helpers unqualified from the global namespace, so the names they use
// are re-declared here at global scope. Arithmetic operators of the vector
// types are found through argument-dependent lookup.
//
// Modules:
//   types.hpp          scalar aliases, constants, CONSOLE_WIDTH
//   scalar.hpp         sq/cb/sign, integer min/max, to_uint, reverse_bytes, hermite_spline
//   vec.hpp            uint3, float3, float3x3, dot/cross/length
//   text.hpp           to_string, alignment, string predicates, print_time
//   console.hpp        print/println/reprint/wait, log_info/log_warning/log_error/fatal_error
//   console_log.hpp    console lock and log file            (LUW-owned, carried over)
//   console_table.hpp  console table layout                 (LUW-owned, carried over)
//   progress.hpp       LUW GUI progress lines               (LUW-owned, carried over)
//   status_line.hpp    live status line and StatusPause
//   system.hpp         Clock, sleep, parallel_for, paths and files
//   mesh.hpp           Mesh, read_stl
//   lattice_units.hpp  Units (include it instead of this header where units are needed)

#include "types.hpp"
#include "scalar.hpp"
#include "vec.hpp"
#include "text.hpp"
#include "console.hpp"
#include "progress.hpp"
#include "status_line.hpp"
#include "system.hpp"
#include "mesh.hpp"
#include "../coollbm_mpi.hpp"

// Standard headers the solver sources have always received through the host
// utility header.
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using std::string;
using std::vector;
using std::thread;

using uchar = coollbm::core::uchar;
using ushort = coollbm::core::ushort;
using uint = coollbm::core::uint;
using slong = coollbm::core::slong;
using ulong = coollbm::core::ulong;

using coollbm::core::pi;
using coollbm::core::pif;
using coollbm::core::max_uint;
using coollbm::core::max_ulong;
using coollbm::core::CONSOLE_WIDTH;

// scalar.hpp
using coollbm::core::sq;
using coollbm::core::cb;
using coollbm::core::sign;
using coollbm::core::min;
using coollbm::core::max;
using coollbm::core::to_uint;
using coollbm::core::reverse_bytes;
using coollbm::core::hermite_spline;

// vec.hpp
using coollbm::core::uint3;
using coollbm::core::float3;
using coollbm::core::float3x3;
using coollbm::core::dot;
using coollbm::core::cross;
using coollbm::core::length; // float3 and std::string overloads

// text.hpp
using coollbm::core::to_string;
using coollbm::core::contains;
using coollbm::core::begins_with;
using coollbm::core::trim;
using coollbm::core::substring;
using coollbm::core::alignl;
using coollbm::core::alignr;
using coollbm::core::alignc;
using coollbm::core::print_time;

// console.hpp, console_log.hpp, progress.hpp, status_line.hpp
using coollbm::core::print;
using coollbm::core::println;
using coollbm::core::reprint;
using coollbm::core::wait;
using coollbm::core::log_info;
using coollbm::core::log_warning;
using coollbm::core::log_error;
using coollbm::core::fatal_error;
using coollbm::core::set_console_log_file;
using coollbm::core::close_console_log_file;
using coollbm::core::get_console_log_file;
using coollbm::core::luw_progress_gui_mode;
using coollbm::core::luw_emit_progress;
using coollbm::core::StatusPause;

// system.hpp
using coollbm::core::Clock;
using coollbm::core::sleep;
using coollbm::core::parallel_for;
using coollbm::core::get_exe_path;
using coollbm::core::create_folder;
using coollbm::core::create_file_extension;
using coollbm::core::coollbm_getenv;
using coollbm::core::write_file;

// mesh.hpp (Mesh itself is a global type)
using coollbm::core::read_stl;
