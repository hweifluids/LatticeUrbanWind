cmake_minimum_required(VERSION 3.24)

project(CoolLBM_LUW VERSION 4.0.0 LANGUAGES C CXX)

include(CTest)

set(COOLLBM_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../CoolLBM" CACHE PATH
    "Path to the CoolLBM submodule source directory")
get_filename_component(COOLLBM_SOURCE_DIR "${COOLLBM_SOURCE_DIR}" ABSOLUTE)

if(NOT EXISTS "${COOLLBM_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "CoolLBM submodule source tree was not found at:\n"
        "  ${COOLLBM_SOURCE_DIR}\n"
        "Initialize the submodule first:\n"
        "  git submodule update --init --recursive")
endif()

if(NOT DEFINED COOLLBM_ENABLE_VTKHDF OR COOLLBM_ENABLE_VTKHDF)
    find_package(HDF5 CONFIG QUIET)
endif()

add_subdirectory("${COOLLBM_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/CoolLBM")

function(luw_adapter_apply_compiler_flags target_name)
    target_compile_features(${target_name} PRIVATE cxx_std_17)
    if(MSVC)
        set_property(TARGET ${target_name} PROPERTY
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        target_compile_options(${target_name} PRIVATE
            /O2 /Oi /Ot /MP /W3 /Gy /sdl /permissive-
            /wd4146 /wd4267 /wd4334 /wd4996)
    else()
        target_compile_options(${target_name} PRIVATE
            -O3 -pthread -Wno-comment)
    endif()
endfunction()

function(luw_adapter_apply_exe_link_flags target_name)
    if(MSVC)
        target_link_options(${target_name} PRIVATE
            /NODEFAULTLIB:LIBCMT /NODEFAULTLIB:LIBCMTD)
        target_link_libraries(${target_name} PRIVATE
            user32 gdi32 shell32 advapi32)
    else()
        target_link_options(${target_name} PRIVATE -pthread)
    endif()
endfunction()

set(LUW_ADAPTER_SRC_DIR "${CMAKE_CURRENT_LIST_DIR}/src")
set(LUW_ADAPTER_FILES
    app/launch.cpp
    app/main.cpp
    case/case_dump.cpp
    case/config_dump.cpp
    case/deck.cpp
    case/domain.cpp
    case/features.cpp
    case/geometry.cpp
    case/memory_fit.cpp
    case/physics.cpp
    case/report.cpp
    case/settings_reader.cpp
    case/terrain.cpp
    bc/worker_threads.cpp
    bc/inflow/inflow_data.cpp
    bc/inflow/interpolation.cpp
    bc/inflow/interpolation_hd.cpp
    bc/inflow/normal_boundaries.cpp
    bc/inflow/profile_boundaries.cpp
    bc/inflow/samples.cpp
    bc/inflow/uniform_boundaries.cpp
    bc/outflow/damping_layers.cpp
    bc/outflow/fluxcorrection.cpp
    bc/thermal/thermal_bc.cpp
    run/case_runner.cpp
    run/console_log.cpp
    run/nested_run.cpp
    run/physical_fields.cpp
    run/probes.cpp
    run/schedule.cpp
    run/uniform_outputs.cpp
    run/uniform_run.cpp)

set(LUW_ADAPTER_SOURCES)
foreach(adapter_file IN LISTS LUW_ADAPTER_FILES)
    set(full_path "${LUW_ADAPTER_SRC_DIR}/${adapter_file}")
    if(NOT EXISTS "${full_path}")
        message(FATAL_ERROR "CoolLBM for LatticeUrbanWind source is missing: ${full_path}")
    endif()
    list(APPEND LUW_ADAPTER_SOURCES "${full_path}")
endforeach()

add_executable(CoolLBM_LUW ${LUW_ADAPTER_SOURCES})
luw_adapter_apply_compiler_flags(CoolLBM_LUW)
luw_adapter_apply_exe_link_flags(CoolLBM_LUW)
target_include_directories(CoolLBM_LUW PRIVATE "${LUW_ADAPTER_SRC_DIR}")
target_link_libraries(CoolLBM_LUW PRIVATE coollbm_core)
set_target_properties(CoolLBM_LUW PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_LIST_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_LIST_DIR}/bin"
    OUTPUT_NAME "CoolLBM_LUW")

if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET AND TARGET "${COOLLBM_HDF5_RUNTIME_TARGET}")
    add_custom_command(TARGET CoolLBM_LUW POST_BUILD
        COMMAND ${CMAKE_COMMAND}
            "-DTARGET_EXE=$<TARGET_FILE:CoolLBM_LUW>"
            "-DSEARCH_DIR=$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>"
            "-DDEST_DIR=$<TARGET_FILE_DIR:CoolLBM_LUW>"
            -P "${COOLLBM_SOURCE_DIR}/cmake/DeployHdf5RuntimeDlls.cmake"
        COMMENT "Deploying HDF5 and transitive runtime DLLs alongside CoolLBM_LUW.exe")
endif()

if(BUILD_TESTING)
    find_package(Threads REQUIRED)

    add_executable(LUWAdapter-thermal-coupling-policy-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_thermal_coupling_policy.cpp")
    target_compile_features(LUWAdapter-thermal-coupling-policy-test PRIVATE cxx_std_17)
    target_include_directories(LUWAdapter-thermal-coupling-policy-test PRIVATE
        "${LUW_ADAPTER_SRC_DIR}" "${COOLLBM_SOURCE_DIR}/src")
    add_test(NAME LUWAdapter.ThermalCouplingPolicy
        COMMAND LUWAdapter-thermal-coupling-policy-test)
    set_tests_properties(LUWAdapter.ThermalCouplingPolicy PROPERTIES
        LABELS "temperature;config;luw-adapter")

    add_executable(LUWAdapter-run-progress-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_run_progress.cpp"
        "${COOLLBM_SOURCE_DIR}/src/app/progress.cpp"
        "${LUW_ADAPTER_SRC_DIR}/app/launch.cpp"
        "${COOLLBM_SOURCE_DIR}/src/coollbm_mpi.cpp")
    target_compile_features(LUWAdapter-run-progress-test PRIVATE cxx_std_17)
    target_include_directories(LUWAdapter-run-progress-test PRIVATE
        "${COOLLBM_SOURCE_DIR}/src" "${LUW_ADAPTER_SRC_DIR}")
    target_link_libraries(LUWAdapter-run-progress-test PRIVATE Threads::Threads)
    add_test(
        NAME LUWAdapter.RunProgress
        COMMAND "${CMAKE_COMMAND}" -E env
            --unset=COOLLBM_PROGRESS
            --unset=CULBM_PROGRESS
            --unset=LUW_PROGRESS_MODE
            --unset=COOLLBM_MPI
            --unset=CULBM_MPI
            $<TARGET_FILE:LUWAdapter-run-progress-test>)

    add_executable(LUWAdapter-case-deck-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_case_deck.cpp"
        "${LUW_ADAPTER_SRC_DIR}/case/config_dump.cpp"
        "${LUW_ADAPTER_SRC_DIR}/case/deck.cpp"
        "${LUW_ADAPTER_SRC_DIR}/run/schedule.cpp"
        "${COOLLBM_SOURCE_DIR}/src/coollbm_mpi.cpp")
    target_compile_features(LUWAdapter-case-deck-test PRIVATE cxx_std_17)
    target_include_directories(LUWAdapter-case-deck-test PRIVATE
        "${COOLLBM_SOURCE_DIR}/src" "${LUW_ADAPTER_SRC_DIR}")
    target_link_libraries(LUWAdapter-case-deck-test PRIVATE Threads::Threads)
    add_test(NAME LUWAdapter.CaseDeck COMMAND LUWAdapter-case-deck-test)
endif()
