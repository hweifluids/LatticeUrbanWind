cmake_minimum_required(VERSION 3.24)

project(CoolLBM VERSION 4.0.0 LANGUAGES C CXX)

include(CTest)
find_package(CUDAToolkit 12.0 REQUIRED)
find_package(Threads REQUIRED)
list(GET CUDAToolkit_INCLUDE_DIRS 0 COOLLBM_CUDA_PRIMARY_INCLUDE_DIR)

# Legacy CULBM_* cache aliases so existing build/HPC scripts keep working seamlessly.
if(DEFINED CULBM_ENABLE_VTKHDF AND NOT DEFINED COOLLBM_ENABLE_VTKHDF)
    set(COOLLBM_ENABLE_VTKHDF "${CULBM_ENABLE_VTKHDF}")
endif()
if(DEFINED CULBM_ENABLE_MPI AND NOT DEFINED COOLLBM_ENABLE_MPI)
    set(COOLLBM_ENABLE_MPI "${CULBM_ENABLE_MPI}")
endif()
if(DEFINED CULBM_REQUIRE_MPI AND NOT DEFINED COOLLBM_REQUIRE_MPI)
    set(COOLLBM_REQUIRE_MPI "${CULBM_REQUIRE_MPI}")
endif()
if(DEFINED CULBM_BUILD_PHYSICAL_OUTPUT_BENCHMARKS AND NOT DEFINED COOLLBM_BUILD_PHYSICAL_OUTPUT_BENCHMARKS)
    set(COOLLBM_BUILD_PHYSICAL_OUTPUT_BENCHMARKS "${CULBM_BUILD_PHYSICAL_OUTPUT_BENCHMARKS}")
endif()

option(
    COOLLBM_ENABLE_VTKHDF
    "Enable the optional HDF5-backed VTKHDF physical-output writer when HDF5 is available"
    ON)
option(
    COOLLBM_ENABLE_MPI
    "Enable one-domain-per-rank multi-node execution when MPI is available"
    ON)
option(
    COOLLBM_REQUIRE_MPI
    "Fail configuration unless MPI support is enabled and available"
    OFF)
option(
    COOLLBM_BUILD_LUW_ADAPTER
    "Build the LatticeUrbanWind wind-coupling compatibility shell (CULBM executable)"
    ON)
option(
    COOLLBM_BUILD_PHYSICAL_OUTPUT_BENCHMARKS
    "Build manually-run large physical-output format benchmarks"
    OFF)

if(COOLLBM_REQUIRE_MPI AND NOT COOLLBM_ENABLE_MPI)
    message(FATAL_ERROR
        "COOLLBM_REQUIRE_MPI=ON is incompatible with COOLLBM_ENABLE_MPI=OFF")
endif()

set(COOLLBM_VTKHDF_ENABLED OFF)
set(COOLLBM_HDF5_LINK_LIBRARIES)
set(COOLLBM_HDF5_INCLUDE_DIRS)
set(COOLLBM_HDF5_RUNTIME_TARGET)
if(COOLLBM_ENABLE_VTKHDF)
    find_package(HDF5 CONFIG QUIET)
    if(TARGET hdf5::hdf5-shared)
        set(COOLLBM_HDF5_LINK_LIBRARIES hdf5::hdf5-shared)
        set(COOLLBM_HDF5_RUNTIME_TARGET hdf5::hdf5-shared)
        set(COOLLBM_VTKHDF_ENABLED ON)
    elseif(TARGET hdf5::hdf5)
        set(COOLLBM_HDF5_LINK_LIBRARIES hdf5::hdf5)
        set(COOLLBM_VTKHDF_ENABLED ON)
    elseif(TARGET HDF5::HDF5)
        set(COOLLBM_HDF5_LINK_LIBRARIES HDF5::HDF5)
        set(COOLLBM_VTKHDF_ENABLED ON)
    else()
        find_package(HDF5 QUIET COMPONENTS C)
        if(TARGET HDF5::HDF5)
            set(COOLLBM_HDF5_LINK_LIBRARIES HDF5::HDF5)
            set(COOLLBM_VTKHDF_ENABLED ON)
        elseif(HDF5_FOUND)
            set(COOLLBM_HDF5_LINK_LIBRARIES ${HDF5_C_LIBRARIES})
            set(COOLLBM_HDF5_INCLUDE_DIRS ${HDF5_INCLUDE_DIRS})
            set(COOLLBM_VTKHDF_ENABLED ON)
        endif()
    endif()
endif()
if(COOLLBM_VTKHDF_ENABLED)
    message(STATUS "CoolLBM VTKHDF physical output enabled with HDF5")
elseif(COOLLBM_ENABLE_VTKHDF)
    message(STATUS "CoolLBM VTKHDF physical output disabled: HDF5 C library was not found")
endif()

if(COOLLBM_ENABLE_MPI)
    find_package(MPI QUIET COMPONENTS CXX)
    if(NOT MPI_CXX_FOUND)
        if(COOLLBM_REQUIRE_MPI)
            message(FATAL_ERROR
                "MPI C++ support is required but was not found. Load the "
                "cluster MPI development environment before configuring CoolLBM.")
        else()
            message(WARNING
                "MPI C++ support was not found. CoolLBM will retain its "
                "single-process arbitrary-GPU mode, but mpiexec multi-node "
                "execution will be disabled.")
        endif()
    endif()
endif()

# CUDA device code has one canonical source of truth under src/device.
set(COOLLBM_DEVICE_SRC "${CMAKE_CURRENT_LIST_DIR}/src/device")
set(COOLLBM_GENERATED_CUDA_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/cuda")
set(COOLLBM_CUDA_EMBED_SCRIPT "${CMAKE_CURRENT_LIST_DIR}/cmake/EmbedCudaSource.cmake")

function(coollbm_embed_cuda_source source_name output_name)
    set(input_file "${COOLLBM_DEVICE_SRC}/${source_name}")
    set(output_file "${COOLLBM_GENERATED_CUDA_DIR}/${output_name}.inc")
    if(NOT EXISTS "${input_file}")
        message(FATAL_ERROR "CoolLBM native CUDA source is missing: ${input_file}")
    endif()
    set_property(
        DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${input_file}" "${COOLLBM_CUDA_EMBED_SCRIPT}")
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DINPUT_FILE=${input_file}"
            "-DOUTPUT_FILE=${output_file}"
            -P "${COOLLBM_CUDA_EMBED_SCRIPT}"
        RESULT_VARIABLE embed_result
        ERROR_VARIABLE embed_error)
    if(NOT embed_result EQUAL 0)
        message(FATAL_ERROR
            "Failed to embed native CUDA source ${source_name}: ${embed_error}")
    endif()
endfunction()

coollbm_embed_cuda_source(cuda_prelude.cuh coollbm_cuda_prelude)
coollbm_embed_cuda_source(lbm_kernels.cu coollbm_lbm_kernels)
coollbm_embed_cuda_source(runtime_kernels.cu coollbm_runtime_kernels)
coollbm_embed_cuda_source(particle_advection_kernels.cu coollbm_particle_advection_kernels)
coollbm_embed_cuda_source(surface_ibm_kernels.cu coollbm_surface_ibm_kernels)
include_directories(BEFORE "${COOLLBM_GENERATED_CUDA_DIR}")

# ---------------------------------------------------------------------------
# Layer 1: coollbm_core (pure general-purpose CUDA LBM library, ZERO wind/LUW code)
# ---------------------------------------------------------------------------
set(COOLLBM_SOLVER_SRC "${CMAKE_CURRENT_LIST_DIR}/src/solver")
set(COOLLBM_SOLVER_CORE_SOURCES
    "${COOLLBM_SOLVER_SRC}/kernel.cpp"
    "${COOLLBM_SOLVER_SRC}/case_validator.cpp"
    "${COOLLBM_SOLVER_SRC}/field_set.cpp"
    "${COOLLBM_SOLVER_SRC}/field_table.cpp"
    "${COOLLBM_SOLVER_SRC}/field_view.cpp"
    "${COOLLBM_SOLVER_SRC}/halo_exchanger.cpp"
    "${COOLLBM_SOLVER_SRC}/kernel_set.cpp"
    "${COOLLBM_SOLVER_SRC}/lattice_config.cpp"
    "${COOLLBM_SOLVER_SRC}/solver.cpp"
    "${COOLLBM_SOLVER_SRC}/step_pipeline.cpp"
    "${COOLLBM_SOLVER_SRC}/subdomain.cpp"
    "${COOLLBM_SOLVER_SRC}/voxelizer.cpp")

set(COOLLBM_GPU_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/gpu/buffer.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gpu/device.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gpu/driver.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gpu/launch.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gpu/program.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gpu/selection.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/gpu/vram.cpp")

set(COOLLBM_REPORT_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/app/progress.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/app/run_report.cpp")

set(COOLLBM_SURFACE_IBM_RUNTIME_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/surface_ibm_config.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/surface_ibm_kernels.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/surface_ibm.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/surface_ibm_geometry.cpp")

set(COOLLBM_CORE_SOURCES
    ${COOLLBM_SOLVER_CORE_SOURCES}
    ${COOLLBM_GPU_SOURCES}
    ${COOLLBM_REPORT_SOURCES}
    ${COOLLBM_SURFACE_IBM_RUNTIME_SOURCES}
    "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/nested_runtime.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/nested_solver.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/particle_advection_config.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/particle_advection_kernels.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/particle_advection.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/physical_output.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/vk_inlet.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/vtk_output.cpp")

foreach(core_file IN LISTS COOLLBM_CORE_SOURCES)
    if(NOT EXISTS "${core_file}")
        message(FATAL_ERROR "CoolLBM core source is missing: ${core_file}")
    endif()
endforeach()

function(coollbm_apply_compiler_flags target_name)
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

function(coollbm_apply_exe_link_flags target_name)
    if(MSVC)
        target_link_options(${target_name} PRIVATE
            /NODEFAULTLIB:LIBCMT /NODEFAULTLIB:LIBCMTD)
        target_link_libraries(${target_name} PRIVATE
            user32 gdi32 shell32 advapi32)
    else()
        target_link_options(${target_name} PRIVATE -pthread)
    endif()
endfunction()

add_library(coollbm_core STATIC ${COOLLBM_CORE_SOURCES})
coollbm_apply_compiler_flags(coollbm_core)
target_include_directories(coollbm_core PUBLIC
    "${COOLLBM_SOLVER_SRC}"
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${COOLLBM_GENERATED_CUDA_DIR}"
    "${CUDAToolkit_INCLUDE_DIRS}")
target_link_libraries(coollbm_core PUBLIC
    CUDA::cuda_driver
    CUDA::nvrtc
    Threads::Threads)
target_compile_definitions(coollbm_core PUBLIC
    COOLLBM_BACKEND=1
    "COOLLBM_INCLUDE_DIR=\"${COOLLBM_CUDA_PRIMARY_INCLUDE_DIR}\"")
if(COOLLBM_VTKHDF_ENABLED)
    target_include_directories(coollbm_core PUBLIC ${COOLLBM_HDF5_INCLUDE_DIRS})
    target_link_libraries(coollbm_core PUBLIC ${COOLLBM_HDF5_LINK_LIBRARIES})
    target_compile_definitions(coollbm_core PUBLIC COOLLBM_HAS_VTKHDF=1)
else()
    target_compile_definitions(coollbm_core PUBLIC COOLLBM_HAS_VTKHDF=0)
endif()
if(MPI_CXX_FOUND)
    target_compile_definitions(coollbm_core PUBLIC COOLLBM_ENABLE_MPI=1)
    target_link_libraries(coollbm_core PUBLIC MPI::MPI_CXX)
endif()

# ---------------------------------------------------------------------------
# Layer 2: coollbm_generic + CoolLBM executable (standalone general LBM solver)
# ---------------------------------------------------------------------------
set(COOLLBM_GENERIC_SOURCES
    "${CMAKE_CURRENT_LIST_DIR}/src/generic/toml_parser.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/generic/deck.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/generic/geometry_builder.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/generic/boundary_builder.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/generic/runner.cpp")

add_library(coollbm_generic STATIC ${COOLLBM_GENERIC_SOURCES})
coollbm_apply_compiler_flags(coollbm_generic)
target_link_libraries(coollbm_generic PUBLIC coollbm_core)

add_executable(CoolLBM "${CMAKE_CURRENT_LIST_DIR}/src/generic/main.cpp")
coollbm_apply_compiler_flags(CoolLBM)
coollbm_apply_exe_link_flags(CoolLBM)
target_link_libraries(CoolLBM PRIVATE coollbm_generic)
set_target_properties(CoolLBM PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_LIST_DIR}/bin"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_LIST_DIR}/bin"
    OUTPUT_NAME "CoolLBM")
if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
    add_custom_command(TARGET CoolLBM POST_BUILD
        COMMAND ${CMAKE_COMMAND}
            "-DTARGET_EXE=$<TARGET_FILE:CoolLBM>"
            "-DSEARCH_DIR=$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>"
            "-DDEST_DIR=$<TARGET_FILE_DIR:CoolLBM>"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/DeployHdf5RuntimeDlls.cmake"
        COMMENT "Deploying HDF5 and transitive runtime DLLs alongside CoolLBM.exe")
endif()

# ---------------------------------------------------------------------------
# Layer 3 (Optional): LUW atmospheric wind-coupling compatibility shell (CULBM)
# ---------------------------------------------------------------------------
if(COOLLBM_BUILD_LUW_ADAPTER)
    set(COOLLBM_LUW_ADAPTER_DIR "${CMAKE_CURRENT_LIST_DIR}/src/luw_adapter")
    set(COOLLBM_LUW_ADAPTER_FILES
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
    set(COOLLBM_LUW_ADAPTER_SOURCES)
    foreach(luw_file IN LISTS COOLLBM_LUW_ADAPTER_FILES)
        set(full_path "${COOLLBM_LUW_ADAPTER_DIR}/${luw_file}")
        if(NOT EXISTS "${full_path}")
            message(FATAL_ERROR "CoolLBM LUW adapter source is missing: ${full_path}")
        endif()
        list(APPEND COOLLBM_LUW_ADAPTER_SOURCES "${full_path}")
    endforeach()

    add_executable(CULBM ${COOLLBM_LUW_ADAPTER_SOURCES})
    coollbm_apply_compiler_flags(CULBM)
    coollbm_apply_exe_link_flags(CULBM)
    target_include_directories(CULBM PRIVATE "${COOLLBM_LUW_ADAPTER_DIR}")
    target_link_libraries(CULBM PRIVATE coollbm_core)
    set_target_properties(CULBM PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_LIST_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_CURRENT_LIST_DIR}/bin"
        OUTPUT_NAME "CULBM")
    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        add_custom_command(TARGET CULBM POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                "-DTARGET_EXE=$<TARGET_FILE:CULBM>"
                "-DSEARCH_DIR=$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>"
                "-DDEST_DIR=$<TARGET_FILE_DIR:CULBM>"
                -P "${CMAKE_CURRENT_LIST_DIR}/cmake/DeployHdf5RuntimeDlls.cmake"
            COMMENT "Deploying HDF5 and transitive runtime DLLs alongside CULBM.exe")
    endif()
endif()

if(COOLLBM_BUILD_PHYSICAL_OUTPUT_BENCHMARKS)
    if(NOT COOLLBM_VTKHDF_ENABLED)
        message(FATAL_ERROR
            "COOLLBM_BUILD_PHYSICAL_OUTPUT_BENCHMARKS requires COOLLBM_ENABLE_VTKHDF=ON and HDF5")
    endif()
    add_executable(
        CoolLBM-physical-output-gib-benchmark
        "${CMAKE_CURRENT_LIST_DIR}/tests/benchmark_physical_output_gib.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/physical_output.cpp")
    target_compile_features(CoolLBM-physical-output-gib-benchmark PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-physical-output-gib-benchmark PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/src" ${COOLLBM_HDF5_INCLUDE_DIRS})
    target_link_libraries(CoolLBM-physical-output-gib-benchmark PRIVATE ${COOLLBM_HDF5_LINK_LIBRARIES})
    target_compile_definitions(CoolLBM-physical-output-gib-benchmark PRIVATE COOLLBM_HAS_VTKHDF=1)
endif()

# ---------------------------------------------------------------------------
# Regression, Unit, GPU, MPI, and Generic Solver Tests
# ---------------------------------------------------------------------------
if(BUILD_TESTING)
    # Helper for specialized compile-time variant test executables (FP32/TRT/FREE_SLIP/etc.)
    set(COOLLBM_VARIANT_CORE_SOURCES
        "${CMAKE_CURRENT_LIST_DIR}/src/particle_advection_kernels.cpp"
        ${COOLLBM_SURFACE_IBM_RUNTIME_SOURCES}
        ${COOLLBM_REPORT_SOURCES}
        ${COOLLBM_SOLVER_CORE_SOURCES}
        ${COOLLBM_GPU_SOURCES}
        "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/nested_runtime.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/nested_solver.cpp")

    function(coollbm_configure_variant_target target_name)
        coollbm_apply_compiler_flags(${target_name})
        coollbm_apply_exe_link_flags(${target_name})
        target_include_directories(${target_name} PRIVATE
            "${COOLLBM_SOLVER_SRC}"
            "${CMAKE_CURRENT_LIST_DIR}/src"
            "${COOLLBM_GENERATED_CUDA_DIR}"
            "${CUDAToolkit_INCLUDE_DIRS}")
        target_link_libraries(${target_name} PRIVATE
            CUDA::cuda_driver CUDA::nvrtc Threads::Threads)
        target_compile_definitions(${target_name} PRIVATE
            COOLLBM_BACKEND=1
            "COOLLBM_INCLUDE_DIR=\"${COOLLBM_CUDA_PRIMARY_INCLUDE_DIR}\"")
        if(MPI_CXX_FOUND)
            target_compile_definitions(${target_name} PRIVATE COOLLBM_ENABLE_MPI=1)
            target_link_libraries(${target_name} PRIVATE MPI::MPI_CXX)
        endif()
    endfunction()

    # --- Generic CoolLBM Deck & Solver Tests ---
    add_executable(CoolLBM-generic-deck-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_generic_deck.cpp")
    coollbm_apply_compiler_flags(CoolLBM-generic-deck-test)
    coollbm_apply_exe_link_flags(CoolLBM-generic-deck-test)
    target_link_libraries(CoolLBM-generic-deck-test PRIVATE coollbm_generic)
    add_test(NAME CoolLBM.GenericDeck COMMAND CoolLBM-generic-deck-test)
    set_tests_properties(CoolLBM.GenericDeck PROPERTIES LABELS "generic;deck;config")
    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        set_tests_properties(CoolLBM.GenericDeck PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
    endif()

    add_executable(CoolLBM-generic-solver-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_generic_solver_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-generic-solver-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-generic-solver-gpu-test)
    target_link_libraries(CoolLBM-generic-solver-gpu-test PRIVATE coollbm_generic)
    add_test(NAME CoolLBM.GenericSolverGPU COMMAND CoolLBM-generic-solver-gpu-test)
    set_tests_properties(CoolLBM.GenericSolverGPU PROPERTIES
        SKIP_RETURN_CODE 77
        TIMEOUT 300
        RUN_SERIAL TRUE
        LABELS "gpu;generic;nested;advection;surface-ibm")
    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        set_tests_properties(CoolLBM.GenericSolverGPU PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
    endif()

    add_test(
        NAME CoolLBM.GenericCliValidate
        COMMAND $<TARGET_FILE:CoolLBM> --validate
                "${CMAKE_CURRENT_LIST_DIR}/examples/lid_driven_cavity_3d.coollbm")
    set_tests_properties(CoolLBM.GenericCliValidate PROPERTIES LABELS "generic;cli")

    # --- Core CUDA Source Embedding ---
    add_executable(CoolLBM-cuda-source-embedding-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_cuda_source_embedding.cpp")
    target_compile_features(CoolLBM-cuda-source-embedding-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-cuda-source-embedding-test PRIVATE "${COOLLBM_GENERATED_CUDA_DIR}")
    add_test(
        NAME CoolLBM.CudaSourceEmbedding
        COMMAND CoolLBM-cuda-source-embedding-test
            "${COOLLBM_DEVICE_SRC}/cuda_prelude.cuh"
            "${COOLLBM_DEVICE_SRC}/lbm_kernels.cu"
            "${COOLLBM_DEVICE_SRC}/runtime_kernels.cu"
            "${COOLLBM_DEVICE_SRC}/particle_advection_kernels.cu"
            "${COOLLBM_DEVICE_SRC}/surface_ibm_kernels.cu")
    set_tests_properties(CoolLBM.CudaSourceEmbedding PROPERTIES LABELS "cuda;source;build")

    # --- SurfaceIBM Tests ---
    add_executable(CoolLBM-surface-ibm-config-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_surface_ibm_config.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/surface_ibm_config.cpp")
    target_compile_features(CoolLBM-surface-ibm-config-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-surface-ibm-config-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(NAME CoolLBM.SurfaceIBMConfig COMMAND CoolLBM-surface-ibm-config-test)
    set_tests_properties(CoolLBM.SurfaceIBMConfig PROPERTIES LABELS "surface-ibm;config")

    add_executable(CoolLBM-surface-ibm-geometry-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_surface_ibm_geometry.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/surface_ibm_config.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/surface_ibm_geometry.cpp")
    target_compile_features(CoolLBM-surface-ibm-geometry-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-surface-ibm-geometry-test PRIVATE
        "${COOLLBM_SOLVER_SRC}" "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(NAME CoolLBM.SurfaceIBMGeometry COMMAND CoolLBM-surface-ibm-geometry-test)
    set_tests_properties(CoolLBM.SurfaceIBMGeometry PROPERTIES LABELS "surface-ibm;geometry")

    add_executable(CoolLBM-surface-ibm-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_surface_ibm_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-surface-ibm-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-surface-ibm-gpu-test)
    target_link_libraries(CoolLBM-surface-ibm-gpu-test PRIVATE coollbm_core)
    add_test(NAME CoolLBM.SurfaceIBMGPU COMMAND CoolLBM-surface-ibm-gpu-test)
    add_test(NAME CoolLBM.SurfaceIBMMultiGPU COMMAND CoolLBM-surface-ibm-gpu-test --multi-gpu)
    set_tests_properties(CoolLBM.SurfaceIBMGPU CoolLBM.SurfaceIBMMultiGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE LABELS "gpu;surface-ibm;integration")
    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        set_tests_properties(CoolLBM.SurfaceIBMGPU CoolLBM.SurfaceIBMMultiGPU PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
    endif()
    if(MPI_CXX_FOUND AND MPIEXEC_EXECUTABLE)
        add_test(
            NAME CoolLBM.SurfaceIBMMPIGPU
            COMMAND "${CMAKE_COMMAND}" -E env
                "COOLLBM_MPI=1"
                "${MPIEXEC_EXECUTABLE}"
                "${MPIEXEC_NUMPROC_FLAG}" "2"
                ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:CoolLBM-surface-ibm-gpu-test>
                ${MPIEXEC_POSTFLAGS}
                --mpi)
        set_tests_properties(CoolLBM.SurfaceIBMMPIGPU PROPERTIES
            SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE PROCESSORS 2
            LABELS "gpu;mpi;surface-ibm;integration")
        if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
            set_tests_properties(CoolLBM.SurfaceIBMMPIGPU PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
        endif()
    endif()

    # --- VRAM Accounting, Codec, Nested SurfaceIBM, Nested Volumetric ---
    add_executable(CoolLBM-vram-accounting-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_vram_accounting_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-vram-accounting-test)
    coollbm_apply_exe_link_flags(CoolLBM-vram-accounting-test)
    target_link_libraries(CoolLBM-vram-accounting-test PRIVATE coollbm_core)
    add_test(NAME CoolLBM.VramAccountingGPU COMMAND CoolLBM-vram-accounting-test)
    set_tests_properties(CoolLBM.VramAccountingGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE LABELS "gpu;vram;accounting")

    add_executable(CoolLBM-device-codec-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_device_codec_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-device-codec-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-device-codec-gpu-test)
    target_link_libraries(CoolLBM-device-codec-gpu-test PRIVATE coollbm_core)
    add_test(NAME CoolLBM.DeviceCodecGPU COMMAND CoolLBM-device-codec-gpu-test)
    set_tests_properties(CoolLBM.DeviceCodecGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 300 RUN_SERIAL TRUE LABELS "gpu;device;codec")

    add_executable(CoolLBM-nested-surface-ibm-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_nested_surface_ibm.cpp")
    coollbm_apply_compiler_flags(CoolLBM-nested-surface-ibm-test)
    coollbm_apply_exe_link_flags(CoolLBM-nested-surface-ibm-test)
    target_link_libraries(CoolLBM-nested-surface-ibm-test PRIVATE coollbm_core)
    add_test(NAME CoolLBM.NestedSurfaceIBMGPU COMMAND CoolLBM-nested-surface-ibm-test)
    set_tests_properties(CoolLBM.NestedSurfaceIBMGPU PROPERTIES RUN_SERIAL TRUE TIMEOUT 240)

    add_executable(CoolLBM-nested-volumetric-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_nested_volumetric_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-nested-volumetric-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-nested-volumetric-gpu-test)
    target_link_libraries(CoolLBM-nested-volumetric-gpu-test PRIVATE coollbm_core)
    add_test(NAME CoolLBM.NestedVolumetricGPU COMMAND CoolLBM-nested-volumetric-gpu-test)
    set_tests_properties(CoolLBM.NestedVolumetricGPU PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE TIMEOUT 240 LABELS "gpu;nested;volumetric")

    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        set_tests_properties(
            CoolLBM.VramAccountingGPU CoolLBM.DeviceCodecGPU
            CoolLBM.NestedSurfaceIBMGPU CoolLBM.NestedVolumetricGPU PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
    endif()

    # --- SurfaceIBM Validation Binaries ---
    foreach(prec IN ITEMS fp16c fp32)
        foreach(val_pair IN ITEMS
                "physical-validation|surface_ibm_physical_validation.cpp"
                "3d-channel-validation|surface_ibm_3d_channel_validation.cpp"
                "stl-pipeline-validation|surface_ibm_stl_pipeline_validation.cpp"
                "ray-pipeline-validation|surface_ibm_ray_pipeline_validation.cpp")
            string(REPLACE "|" ";" pair_list "${val_pair}")
            list(GET pair_list 0 val_slug)
            list(GET pair_list 1 val_src)
            set(val_target "CoolLBM-surface-ibm-${val_slug}-${prec}")
            add_executable(${val_target}
                "${CMAKE_CURRENT_LIST_DIR}/validation/surface_ibm/${val_src}"
                ${COOLLBM_VARIANT_CORE_SOURCES})
            coollbm_configure_variant_target(${val_target})
            if(prec STREQUAL "fp32")
                target_compile_definitions(${val_target} PRIVATE COOLLBM_DISABLE_FP16C=1)
            endif()
        endforeach()
    endforeach()

    # --- Particle Advection Tests ---
    add_executable(CoolLBM-particle-advection-config-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_particle_advection_config.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/particle_advection_config.cpp")
    target_compile_features(CoolLBM-particle-advection-config-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-particle-advection-config-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(NAME CoolLBM.ParticleAdvectionConfig COMMAND CoolLBM-particle-advection-config-test)

    add_executable(CoolLBM-particle-advection-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_particle_advection_gpu.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/particle_advection_kernels.cpp"
        ${COOLLBM_GPU_SOURCES}
        "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp")
    coollbm_apply_compiler_flags(CoolLBM-particle-advection-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-particle-advection-gpu-test)
    target_include_directories(CoolLBM-particle-advection-gpu-test PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/src" "${COOLLBM_SOLVER_SRC}" "${COOLLBM_GENERATED_CUDA_DIR}" "${CUDAToolkit_INCLUDE_DIRS}")
    target_link_libraries(CoolLBM-particle-advection-gpu-test PRIVATE
        CUDA::cuda_driver CUDA::nvrtc Threads::Threads)
    target_compile_definitions(CoolLBM-particle-advection-gpu-test PRIVATE
        COOLLBM_BACKEND=1 "COOLLBM_INCLUDE_DIR=\"${COOLLBM_CUDA_PRIMARY_INCLUDE_DIR}\"")
    add_test(NAME CoolLBM.ParticleAdvectionGPU COMMAND CoolLBM-particle-advection-gpu-test)
    set_tests_properties(CoolLBM.ParticleAdvectionGPU PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;advection")

    add_executable(CoolLBM-nested-particle-advection-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_nested_particle_advection_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-nested-particle-advection-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-nested-particle-advection-gpu-test)
    target_link_libraries(CoolLBM-nested-particle-advection-gpu-test PRIVATE coollbm_core)
    add_test(NAME CoolLBM.NestedParticleAdvectionGPU COMMAND CoolLBM-nested-particle-advection-gpu-test)
    set_tests_properties(CoolLBM.NestedParticleAdvectionGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 300 RUN_SERIAL TRUE LABELS "gpu;nested;advection")
    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        set_tests_properties(CoolLBM.NestedParticleAdvectionGPU PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
    endif()

    # --- Subgrid & Wall Model Tests ---
    add_executable(CoolLBM-subgrid-formula-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_subgrid_formula.cpp")
    target_compile_features(CoolLBM-subgrid-formula-test PRIVATE cxx_std_17)
    add_test(NAME CoolLBM.SubgridFormula COMMAND CoolLBM-subgrid-formula-test)
    set_tests_properties(CoolLBM.SubgridFormula PROPERTIES LABELS "subgrid;formula")

    add_executable(CoolLBM-subgrid-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_subgrid_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-subgrid-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-subgrid-gpu-test)
    target_link_libraries(CoolLBM-subgrid-gpu-test PRIVATE coollbm_core)
    add_test(NAME CoolLBM.SubgridGPU COMMAND CoolLBM-subgrid-gpu-test)
    add_test(NAME CoolLBM.SubgridMultiGPU COMMAND CoolLBM-subgrid-gpu-test --multi-gpu)
    set_tests_properties(CoolLBM.SubgridGPU CoolLBM.SubgridMultiGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE LABELS "gpu;subgrid;temperature")

    add_executable(CoolLBM-subgrid-gpu-fp32-test EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_subgrid_gpu.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-subgrid-gpu-fp32-test)
    target_compile_definitions(CoolLBM-subgrid-gpu-fp32-test PRIVATE COOLLBM_DISABLE_FP16C=1)

    add_executable(CoolLBM-wall-model-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_wall_model_gpu.cpp")
    coollbm_apply_compiler_flags(CoolLBM-wall-model-gpu-test)
    coollbm_apply_exe_link_flags(CoolLBM-wall-model-gpu-test)
    target_link_libraries(CoolLBM-wall-model-gpu-test PRIVATE coollbm_core)

    add_executable(CoolLBM-wall-model-gpu-fp32-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_wall_model_gpu.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-wall-model-gpu-fp32-test)
    target_compile_definitions(CoolLBM-wall-model-gpu-fp32-test PRIVATE COOLLBM_DISABLE_FP16C=1)

    add_executable(CoolLBM-wall-model-gpu-fp32-freeslip-test EXCLUDE_FROM_ALL
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_wall_model_gpu.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-wall-model-gpu-fp32-freeslip-test)
    target_compile_definitions(CoolLBM-wall-model-gpu-fp32-freeslip-test PRIVATE
        COOLLBM_DISABLE_FP16C=1 FREE_SLIP_BOUNDARIES=1)

    add_test(NAME CoolLBM.WallModelGPU COMMAND CoolLBM-wall-model-gpu-fp32-test)
    add_test(NAME CoolLBM.WallModelMultiGPU COMMAND CoolLBM-wall-model-gpu-test --multi-gpu)
    add_test(NAME CoolLBM.WallModelGPU.D3Q27 COMMAND CoolLBM-wall-model-gpu-fp32-test)
    add_test(NAME CoolLBM.WallModelMultiGPU.D3Q27 COMMAND CoolLBM-wall-model-gpu-test --multi-gpu)
    add_test(NAME CoolLBM.SubgridGPU.D3Q27 COMMAND CoolLBM-subgrid-gpu-test)
    set_tests_properties(CoolLBM.WallModelGPU CoolLBM.WallModelMultiGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE LABELS "gpu;wall-model")
    set_tests_properties(
        CoolLBM.WallModelGPU.D3Q27 CoolLBM.WallModelMultiGPU.D3Q27 CoolLBM.SubgridGPU.D3Q27 PROPERTIES
        ENVIRONMENT "COOLLBM_TEST_VELOCITY_SET=D3Q27"
        SKIP_RETURN_CODE 77 TIMEOUT 900 RUN_SERIAL TRUE LABELS "gpu;d3q27;wall-model;subgrid")
    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        set_tests_properties(
            CoolLBM.SubgridGPU CoolLBM.SubgridMultiGPU CoolLBM.WallModelMultiGPU
            CoolLBM.WallModelMultiGPU.D3Q27 CoolLBM.SubgridGPU.D3Q27 PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
    endif()

    # --- Temperature Analytic / TRT / Manual Fields ---
    add_executable(CoolLBM-temperature-analytic-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_temperature_analytic_gpu.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-temperature-analytic-gpu-test)
    target_compile_definitions(CoolLBM-temperature-analytic-gpu-test PRIVATE FREE_SLIP_BOUNDARIES=1)
    add_test(NAME CoolLBM.TemperatureAnalyticGPU COMMAND CoolLBM-temperature-analytic-gpu-test)
    add_test(NAME CoolLBM.TemperatureHaloMultiGPU COMMAND CoolLBM-temperature-analytic-gpu-test --multi-gpu-halo)
    set_tests_properties(CoolLBM.TemperatureAnalyticGPU CoolLBM.TemperatureHaloMultiGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE LABELS "gpu;temperature;analytic")

    add_executable(CoolLBM-temperature-analytic-gpu-trt-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_temperature_analytic_gpu.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-temperature-analytic-gpu-trt-test)
    target_compile_definitions(CoolLBM-temperature-analytic-gpu-trt-test PRIVATE
        COOLLBM_USE_TRT=1 FREE_SLIP_BOUNDARIES=1)
    add_test(NAME CoolLBM.TemperatureAnalyticGPU.TRT COMMAND CoolLBM-temperature-analytic-gpu-trt-test)
    set_tests_properties(CoolLBM.TemperatureAnalyticGPU.TRT PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE LABELS "gpu;temperature;analytic;trt")

    add_executable(CoolLBM-manual-fields-forcing-gpu-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_temperature_analytic_gpu.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-manual-fields-forcing-gpu-test)
    target_compile_definitions(CoolLBM-manual-fields-forcing-gpu-test PRIVATE
        COOLLBM_DISABLE_UPDATE_FIELDS=1 FREE_SLIP_BOUNDARIES=1)
    add_test(NAME CoolLBM.ManualFieldsForcingGPU
        COMMAND CoolLBM-manual-fields-forcing-gpu-test --manual-update-fields-forcing)
    set_tests_properties(CoolLBM.ManualFieldsForcingGPU PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 600 RUN_SERIAL TRUE LABELS "gpu;temperature;forcing;manual-fields")

    # --- GEA Validation Binaries ---
    add_executable(CoolLBM-gea-validation
        "${CMAKE_CURRENT_LIST_DIR}/validation/gea/gea_validation.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-gea-validation)
    target_compile_definitions(CoolLBM-gea-validation PRIVATE
        FREE_SLIP_BOUNDARIES=1 COOLLBM_DISABLE_FP16C=1 COOLLBM_DISABLE_SUBGRID=1)

    add_executable(CoolLBM-gea-validation-sgs
        "${CMAKE_CURRENT_LIST_DIR}/validation/gea/gea_validation.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-gea-validation-sgs)
    target_compile_definitions(CoolLBM-gea-validation-sgs PRIVATE
        COOLLBM_GEA_SGS_DEFAULT=1 FREE_SLIP_BOUNDARIES=1 COOLLBM_DISABLE_FP16C=1)

    add_executable(CoolLBM-gea-validation-trt
        "${CMAKE_CURRENT_LIST_DIR}/validation/gea/gea_validation.cpp"
        ${COOLLBM_VARIANT_CORE_SOURCES})
    coollbm_configure_variant_target(CoolLBM-gea-validation-trt)
    target_compile_definitions(CoolLBM-gea-validation-trt PRIVATE
        COOLLBM_USE_TRT=1 FREE_SLIP_BOUNDARIES=1 COOLLBM_DISABLE_FP16C=1 COOLLBM_DISABLE_SUBGRID=1)

    # --- Host Unit Tests ---
    add_executable(CoolLBM-topology-test "${CMAKE_CURRENT_LIST_DIR}/tests/test_domain_topology.cpp")
    target_compile_features(CoolLBM-topology-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-topology-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(NAME CoolLBM.DomainTopology COMMAND CoolLBM-topology-test)

    add_executable(CoolLBM-solver-layout-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_solver_layout.cpp"
        "${COOLLBM_SOLVER_SRC}/field_table.cpp"
        "${COOLLBM_SOLVER_SRC}/step_pipeline.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/gpu/vram.cpp")
    target_compile_features(CoolLBM-solver-layout-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-solver-layout-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(NAME CoolLBM.SolverLayout COMMAND CoolLBM-solver-layout-test)

    add_executable(CoolLBM-nested-grid-plan-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_nested_grid_plan.cpp")
    target_compile_features(CoolLBM-nested-grid-plan-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-nested-grid-plan-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(NAME CoolLBM.NestedGridPlan COMMAND CoolLBM-nested-grid-plan-test)

    add_executable(CoolLBM-nested-interface-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_nested_interface.cpp")
    target_compile_features(CoolLBM-nested-interface-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-nested-interface-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(NAME CoolLBM.NestedInterface COMMAND CoolLBM-nested-interface-test)

    add_executable(CoolLBM-physical-output-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_physical_output.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/physical_output.cpp")
    target_compile_features(CoolLBM-physical-output-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-physical-output-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    if(COOLLBM_VTKHDF_ENABLED)
        target_include_directories(CoolLBM-physical-output-test PRIVATE ${COOLLBM_HDF5_INCLUDE_DIRS})
        target_link_libraries(CoolLBM-physical-output-test PRIVATE ${COOLLBM_HDF5_LINK_LIBRARIES})
        target_compile_definitions(CoolLBM-physical-output-test PRIVATE COOLLBM_HAS_VTKHDF=1)
    else()
        target_compile_definitions(CoolLBM-physical-output-test PRIVATE COOLLBM_HAS_VTKHDF=0)
    endif()
    add_test(NAME CoolLBM.PhysicalOutput COMMAND CoolLBM-physical-output-test)
    if(WIN32 AND COOLLBM_HDF5_RUNTIME_TARGET)
        set_tests_properties(CoolLBM.PhysicalOutput PROPERTIES
            ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${COOLLBM_HDF5_RUNTIME_TARGET}>")
    endif()

    # --- LUW Adapter Tests (only when LUW adapter is enabled) ---
    if(COOLLBM_BUILD_LUW_ADAPTER)
        add_executable(CoolLBM-thermal-coupling-policy-test
            "${CMAKE_CURRENT_LIST_DIR}/tests/test_thermal_coupling_policy.cpp")
        target_compile_features(CoolLBM-thermal-coupling-policy-test PRIVATE cxx_std_17)
        target_include_directories(CoolLBM-thermal-coupling-policy-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
        add_test(NAME CoolLBM.ThermalCouplingPolicy COMMAND CoolLBM-thermal-coupling-policy-test)
        set_tests_properties(CoolLBM.ThermalCouplingPolicy PROPERTIES LABELS "temperature;config;luw-adapter")

        add_executable(CoolLBM-run-progress-test
            "${CMAKE_CURRENT_LIST_DIR}/tests/test_run_progress.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/app/progress.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/luw_adapter/app/launch.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp")
        target_compile_features(CoolLBM-run-progress-test PRIVATE cxx_std_17)
        target_include_directories(CoolLBM-run-progress-test PRIVATE
            "${CMAKE_CURRENT_LIST_DIR}/src" "${CMAKE_CURRENT_LIST_DIR}/src/luw_adapter")
        target_link_libraries(CoolLBM-run-progress-test PRIVATE Threads::Threads)
        add_test(
            NAME CoolLBM.RunProgress
            COMMAND "${CMAKE_COMMAND}" -E env
                --unset=COOLLBM_PROGRESS
                --unset=CULBM_PROGRESS
                --unset=LUW_PROGRESS_MODE
                --unset=COOLLBM_MPI
                --unset=CULBM_MPI
                $<TARGET_FILE:CoolLBM-run-progress-test>)

        add_executable(CoolLBM-case-deck-test
            "${CMAKE_CURRENT_LIST_DIR}/tests/test_case_deck.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/luw_adapter/case/config_dump.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/luw_adapter/case/deck.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/luw_adapter/run/schedule.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp")
        target_compile_features(CoolLBM-case-deck-test PRIVATE cxx_std_17)
        target_include_directories(CoolLBM-case-deck-test PRIVATE
            "${CMAKE_CURRENT_LIST_DIR}/src" "${CMAKE_CURRENT_LIST_DIR}/src/luw_adapter")
        target_link_libraries(CoolLBM-case-deck-test PRIVATE Threads::Threads)
        add_test(NAME CoolLBM.CaseDeck COMMAND CoolLBM-case-deck-test)
    endif()

    # --- MPI Runtime Guard & Multi-Rank Tests ---
    add_executable(CoolLBM-mpi-unavailable-runtime-test
        "${CMAKE_CURRENT_LIST_DIR}/tests/test_mpi_direct_runtime.cpp"
        "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp")
    target_compile_features(CoolLBM-mpi-unavailable-runtime-test PRIVATE cxx_std_17)
    target_include_directories(CoolLBM-mpi-unavailable-runtime-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
    add_test(
        NAME CoolLBM.MPIUnavailableDirectRuntime
        COMMAND "${CMAKE_COMMAND}" -E env
            --unset=COOLLBM_MPI --unset=CULBM_MPI
            --unset=PMI_RANK --unset=PMIX_RANK
            --unset=OMPI_COMM_WORLD_RANK --unset=MV2_COMM_WORLD_RANK
            --unset=MPI_LOCALRANKID --unset=SLURM_PROCID
            --unset=ALPS_APP_PE --unset=PALS_RANKID
            $<TARGET_FILE:CoolLBM-mpi-unavailable-runtime-test>)
    add_test(
        NAME CoolLBM.MPIUnavailableForcedRuntime
        COMMAND "${CMAKE_COMMAND}"
            "-DTEST_EXECUTABLE=$<TARGET_FILE:CoolLBM-mpi-unavailable-runtime-test>"
            "-DTEST_MODE=forced"
            -P "${CMAKE_CURRENT_LIST_DIR}/tests/expect_mpi_unavailable.cmake")
    add_test(
        NAME CoolLBM.MPIUnavailableLauncherRuntime
        COMMAND "${CMAKE_COMMAND}"
            "-DTEST_EXECUTABLE=$<TARGET_FILE:CoolLBM-mpi-unavailable-runtime-test>"
            "-DTEST_MODE=launcher"
            -P "${CMAKE_CURRENT_LIST_DIR}/tests/expect_mpi_unavailable.cmake")

    if(MPI_CXX_FOUND AND MPIEXEC_EXECUTABLE)
        add_executable(CoolLBM-mpi-direct-runtime-test
            "${CMAKE_CURRENT_LIST_DIR}/tests/test_mpi_direct_runtime.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp")
        target_compile_features(CoolLBM-mpi-direct-runtime-test PRIVATE cxx_std_17)
        target_include_directories(CoolLBM-mpi-direct-runtime-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
        target_compile_definitions(CoolLBM-mpi-direct-runtime-test PRIVATE COOLLBM_ENABLE_MPI=1)
        target_link_libraries(CoolLBM-mpi-direct-runtime-test PRIVATE MPI::MPI_CXX)
        add_test(
            NAME CoolLBM.MPIDirectRuntime
            COMMAND "${CMAKE_COMMAND}" -E env --unset=COOLLBM_MPI --unset=CULBM_MPI
                $<TARGET_FILE:CoolLBM-mpi-direct-runtime-test>)
        add_test(
            NAME CoolLBM.MPIForcedSingleRuntime
            COMMAND CoolLBM-mpi-direct-runtime-test --expect-initialized)
        set_tests_properties(CoolLBM.MPIForcedSingleRuntime PROPERTIES ENVIRONMENT "COOLLBM_MPI=1")

        add_executable(CoolLBM-mpi-runtime-test
            "${CMAKE_CURRENT_LIST_DIR}/tests/test_mpi_runtime.cpp"
            "${CMAKE_CURRENT_LIST_DIR}/src/coollbm_mpi.cpp")
        target_compile_features(CoolLBM-mpi-runtime-test PRIVATE cxx_std_17)
        target_include_directories(CoolLBM-mpi-runtime-test PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
        target_compile_definitions(CoolLBM-mpi-runtime-test PRIVATE COOLLBM_ENABLE_MPI=1)
        target_link_libraries(CoolLBM-mpi-runtime-test PRIVATE MPI::MPI_CXX Threads::Threads)
        add_test(
            NAME CoolLBM.MPIRuntime
            COMMAND "${CMAKE_COMMAND}" -E env "COOLLBM_MPI=1"
                "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "2"
                $<TARGET_FILE:CoolLBM-mpi-runtime-test>)
        add_test(
            NAME CoolLBM.MPIAutoDetectRuntime
            COMMAND "${CMAKE_COMMAND}" -E env --unset=COOLLBM_MPI --unset=CULBM_MPI
                "${MPIEXEC_EXECUTABLE}" "${MPIEXEC_NUMPROC_FLAG}" "2"
                $<TARGET_FILE:CoolLBM-mpi-runtime-test>)
        set_tests_properties(CoolLBM.MPIRuntime CoolLBM.MPIAutoDetectRuntime PROPERTIES
            TIMEOUT 120 PROCESSORS 2 LABELS "mpi;concurrency")
    endif()
endif()
