cmake_minimum_required(VERSION 3.20)

project(FluidX3D VERSION 3.5.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FLUIDX3D_BUILD_EXECUTABLE "Build the FluidX3D OpenCL executable" ON)
option(FLUIDX3D_ENABLE_VTKHDF "Enable optional HDF5-backed VTKHDF physical output" OFF)

include(CTest)
find_package(Threads REQUIRED)

set(FLUIDX3D_LUW_HOST_SOURCES
    src/luw/case_dump.cpp
    src/luw/config_dump.cpp
    src/luw/console_log.cpp
    src/luw/damping_layers.cpp
    src/luw/deck.cpp
    src/luw/domain.cpp
    src/luw/features.cpp
    src/luw/geometry.cpp
    src/luw/inflow_data.cpp
    src/luw/lattice_config.cpp
    src/luw/launch.cpp
    src/luw/memory_fit.cpp
    src/luw/opencl_kernels_advection.cpp
    src/luw/opencl_kernels_lbm.cpp
    src/luw/opencl_kernels_runtime.cpp
    src/luw/opencl_kernels_surface_ibm.cpp
    src/luw/particle_advection_config.cpp
    src/luw/physical_fields.cpp
    src/luw/physical_output.cpp
    src/luw/physics.cpp
    src/luw/probes.cpp
    src/luw/profile_inflow.cpp
    src/luw/progress.cpp
    src/luw/report.cpp
    src/luw/samples.cpp
    src/luw/schedule.cpp
    src/luw/settings_reader.cpp
    src/luw/surface_ibm_config.cpp
    src/luw/surface_ibm_geometry.cpp
    src/luw/terrain.cpp
    src/luw/thermal_bc.cpp
    src/luw/vk_inlet_settings.cpp
    src/luw/vtk_output.cpp
    src/luw/worker_threads.cpp
)

set(FLUIDX3D_RUNTIME_SOURCES
    src/info.cpp
    src/lbm.cpp
    src/main.cpp
    src/setup.cpp
    src/luw/case_runner.cpp
    src/luw/damping_layers_runtime.cpp
    src/luw/fluxcorrection.cpp
    src/luw/interpolation.cpp
    src/luw/interpolation_hd.cpp
    src/luw/nested_run.cpp
    src/luw/nested_runtime.cpp
    src/luw/nested_solver.cpp
    src/luw/normal_boundaries.cpp
    src/luw/particle_advection.cpp
    src/luw/profile_boundaries.cpp
    src/luw/run_report.cpp
    src/luw/surface_ibm.cpp
    src/luw/thermal_bc_runtime.cpp
    src/luw/uniform_boundaries.cpp
    src/luw/uniform_outputs.cpp
    src/luw/uniform_run.cpp
    src/luw/vk_inlet.cpp
)

function(fluidx3d_apply_common_options target_name)
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_link_libraries(${target_name} PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_definitions(${target_name} PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
        target_compile_options(${target_name} PRIVATE /W3 /bigobj /wd26451 /wd6386)
    else()
        target_compile_options(${target_name} PRIVATE -Wno-comment)
    endif()
    if(FLUIDX3D_ENABLE_VTKHDF)
        find_package(HDF5 REQUIRED COMPONENTS C)
        target_compile_definitions(${target_name} PRIVATE FLUIDX3D_HAS_VTKHDF=1)
        target_include_directories(${target_name} PRIVATE ${HDF5_INCLUDE_DIRS})
        target_link_libraries(${target_name} PRIVATE ${HDF5_C_LIBRARIES})
    endif()
endfunction()

if(FLUIDX3D_BUILD_EXECUTABLE)
    add_executable(FluidX3D
        ${FLUIDX3D_LUW_HOST_SOURCES}
        ${FLUIDX3D_RUNTIME_SOURCES}
    )
    fluidx3d_apply_common_options(FluidX3D)
    target_include_directories(FluidX3D PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/OpenCL/include")

    if(APPLE)
        target_link_libraries(FluidX3D PRIVATE "-framework OpenCL")
    elseif(ANDROID)
        target_link_directories(FluidX3D PRIVATE /system/vendor/lib64)
        target_link_libraries(FluidX3D PRIVATE OpenCL)
    elseif(WIN32)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/OpenCL/lib/OpenCL.lib")
            target_link_libraries(FluidX3D PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/OpenCL/lib/OpenCL.lib")
        else()
            find_package(OpenCL REQUIRED)
            target_link_libraries(FluidX3D PRIVATE OpenCL::OpenCL)
        endif()
    else()
        find_package(OpenCL QUIET)
        if(OpenCL_FOUND)
            target_link_libraries(FluidX3D PRIVATE OpenCL::OpenCL)
        else()
            target_link_directories(FluidX3D PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/OpenCL/lib")
            target_link_libraries(FluidX3D PRIVATE OpenCL)
        endif()
    endif()

    set_target_properties(FluidX3D PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
endif()

if(BUILD_TESTING)
    # Pure CPU host-only non-compute test binary: intentionally links NO OpenCL library or runtime.
    add_executable(fluidx3d_host_tests
        tests/test_host_parity.cpp
        ${FLUIDX3D_LUW_HOST_SOURCES}
    )
    fluidx3d_apply_common_options(fluidx3d_host_tests)
    set_target_properties(fluidx3d_host_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(NAME fluidx3d.host_parity COMMAND fluidx3d_host_tests)
endif()
