cmake_minimum_required(VERSION 3.20)
project(MLIRSconemlProject)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

if(APPLE)
  enable_language(OBJCXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(LLVM 22.1 REQUIRED)
message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")
set(MLIR_DIR "${LLVM_DIR}/../mlir")
message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
find_package(MLIR 22.1 REQUIRED)

# Add cmake path
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")

# include lib
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

# Packages contain the parts of LLVM and MLIR that they use, so that installing
# them does not need LLVM. Development builds link the shared libraries, which is
# faster and keeps the tests small.
option(SCONEML_STATIC_LLVM "Link LLVM and MLIR statically into libsconeml" OFF)
add_library(SconeMLLLVM INTERFACE)
if(SCONEML_STATIC_LLVM AND NOT APPLE)
  message(FATAL_ERROR "SCONEML_STATIC_LLVM supports only macOS")
elseif(SCONEML_STATIC_LLVM)
  file(GLOB SCONEML_LLVM_ARCHIVES
    ${LLVM_LIBRARY_DIRS}/libMLIR*.a
    ${LLVM_LIBRARY_DIRS}/libLLVM*.a)
  if(NOT SCONEML_LLVM_ARCHIVES)
    message(FATAL_ERROR "SCONEML_STATIC_LLVM needs the static archives of LLVM and MLIR")
  endif()
  find_library(SCONEML_ZSTD_ARCHIVE libzstd.a REQUIRED)
  # One linker argument instead of hundreds keeps the configuration fast.
  list(JOIN SCONEML_LLVM_ARCHIVES "\n" SCONEML_LLVM_LIST)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/llvm-archives.txt "${SCONEML_LLVM_LIST}\n")
  target_link_libraries(SconeMLLLVM INTERFACE
    -Wl,-filelist,${CMAKE_CURRENT_BINARY_DIR}/llvm-archives.txt ${SCONEML_ZSTD_ARCHIVE} z)
else()
  target_link_libraries(SconeMLLLVM INTERFACE MLIR MLIRExecutionEngine)
endif()

# include dir
include_directories(${LLVM_INCLUDE_DIRS})
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${CMAKE_CURRENT_BINARY_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_definitions(${LLVM_DEFINITIONS})

# Metal kernels embed the elementary functions that the host also compiles.
file(READ src/tensor/ElementaryF32.inc SCONEML_ELEMENTARY_F32)
configure_file(src/tensor/ElementaryF32Source.h.in ElementaryF32Source.h @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  src/tensor/ElementaryF32.inc)

# tablegen definition
set(LLVM_TARGET_DEFINITIONS src/dialect/LetAlgDialect.td)

mlir_tablegen(LetAlgDialectDialect.h.inc -gen-dialect-decls)
mlir_tablegen(LetAlgDialectDialect.cpp.inc -gen-dialect-defs)
mlir_tablegen(LetAlgDialectOps.h.inc -gen-op-decls)
mlir_tablegen(LetAlgDialectOps.cpp.inc -gen-op-defs)
# mlir_tablegen(LetAlgTypes.h.inc -gen-typedef-decls)
# mlir_tablegen(LetAlgTypes.cpp.inc -gen-typedef-defs)

add_public_tablegen_target(LetAlgDialectIncGen)

# Sources that several targets contain are compiled once, as an object library, and
# ${name} stands for its objects. The targets contain them as if they compiled the
# sources themselves. So a test of a stub still decides which file it links, while an
# archive would offer the linker both. Nothing in src may depend on a definition that
# only some targets have.
function(add_shared_objects name)
  add_library(${name} OBJECT ${ARGN})
  target_compile_options(${name} PRIVATE -fexceptions)
  add_dependencies(${name} LetAlgDialectIncGen)
  set(${name} $<TARGET_OBJECTS:${name}> PARENT_SCOPE)
endfunction()
add_shared_objects(SconeMLDialectObjects src/dialect/LetAlgDialect.cpp)
add_shared_objects(SconeMLCPURunnerObjects src/tensor/CPURunner.cpp)
add_shared_objects(SconeMLGPURunnerObjects src/tensor/GPURunner.cpp)
add_shared_objects(SconeMLMetalLaunchObjects src/tensor/MetalLaunch.cpp)
add_shared_objects(SconeMLSumObjects src/tensor/SumGPU.cpp src/tensor/SumKernel.cpp)
add_shared_objects(SconeMLMatmulObjects src/tensor/MatmulGPU.cpp
  src/tensor/MatmulTiled.cpp src/tensor/MatmulBlocked.cpp src/tensor/MatmulFast.cpp
  src/tensor/MatmulKernel.cpp)
add_shared_objects(SconeMLProgramGPUObjects src/tensor/TensorProgramGPU.cpp)
add_shared_objects(SconeMLResidentObjects src/tensor/TensorProgramResidentExecution.cpp)
add_shared_objects(SconeMLSessionObjects src/tensor/MatmulTuning.cpp
  src/tensor/TensorProgramSession.cpp)
add_shared_objects(SconeMLDeviceBufferObjects src/runtime/DeviceBuffer.cpp)
add_shared_objects(SconeMLTunerObjects src/runtime/Tuner.cpp)
add_shared_objects(SconeMLKernelObjects src/kernel/KernelParser.cpp
  src/kernel/KernelMetal.cpp src/kernel/KernelInterpreter.cpp
  src/kernel/KernelArithmetic.cpp src/kernel/KernelValues.cpp)
add_shared_objects(SconeMLToolObjects src/tools/KernelSpecification.cpp
  src/tools/ToolInput.cpp)
# What replaces Metal on other systems is built and tested on macOS as well.
add_shared_objects(SconeMLMetalRuntimeStub src/tensor/MetalRuntimeStub.cpp)
add_shared_objects(SconeMLSumMetalStub src/tensor/SumMetalStub.cpp)
add_shared_objects(SconeMLMatmulMetalStub src/tensor/MatmulMetalStub.cpp)
add_shared_objects(SconeMLResidentMetalStub src/tensor/TensorProgramResidentStub.cpp)
add_shared_objects(SconeMLMetalContextStub src/runtime/MetalContextStub.cpp)
add_shared_objects(SconeMLKernelMetalStub src/kernel/KernelMetalStub.cpp)
if(APPLE)
  set_source_files_properties(src/tensor/MetalRuntime.mm src/tensor/SumMetal.mm
    PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  add_shared_objects(SconeMLMetalRuntimeObjects src/tensor/MetalRuntime.mm)
  add_shared_objects(SconeMLSumMetalObjects src/tensor/SumMetal.mm)
  set(SCONEML_GPU_RUNTIME ${SconeMLMetalRuntimeObjects})
  set(SCONEML_SUM_METAL ${SconeMLSumMetalObjects})
else()
  set(SCONEML_GPU_RUNTIME ${SconeMLMetalRuntimeStub})
  set(SCONEML_SUM_METAL ${SconeMLSumMetalStub})
endif()

add_llvm_executable(mlir_example
  src/main.cpp
  ${SconeMLDialectObjects}
)

target_compile_options(mlir_example PRIVATE -fexceptions)

add_dependencies(mlir_example LetAlgDialectIncGen)

get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(translation_libs GLOBAL PROPERTY MLIR_TRANSLATION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

target_link_libraries(mlir_example
  PRIVATE
  ${dialect_libs}
  ${extension_libs}
  ${conversion_libs}
  ${translation_libs}
  MLIRDialect
  MLIRIR
  MLIRParser
  MLIRSupport
  MLIRTransforms
  MLIRTransformUtils
  MLIRAnalysis
  MLIRExecutionEngine
)

target_include_directories(mlir_example 
  PRIVATE 
  ${CMAKE_CURRENT_BINARY_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
)

# The language frontend and its dialect. Archives that use them name this library, so
# that linkers which read archives once, in order, find every symbol.
add_library(SconeMLFrontend STATIC src/tensor/TensorFrontend.cpp
  ${SconeMLDialectObjects})
add_dependencies(SconeMLFrontend LetAlgDialectIncGen)
target_compile_options(SconeMLFrontend PRIVATE -fexceptions)
target_link_libraries(SconeMLFrontend PUBLIC SconeMLLLVM)

add_llvm_executable(tester
  test/tester.cpp
)

target_compile_options(tester PRIVATE -fexceptions)


get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)
get_property(translation_libs GLOBAL PROPERTY MLIR_TRANSLATION_LIBS)
get_property(extension_libs GLOBAL PROPERTY MLIR_EXTENSION_LIBS)

target_link_libraries(tester
  PRIVATE
  SconeMLLLVM
)

target_include_directories(tester 
  PRIVATE 
  ${CMAKE_CURRENT_BINARY_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${MLIR_INCLUDE_DIRS}
  ${LLVM_INCLUDE_DIRS}
)

# Pipeline libraries are also consumed by the unified test runner.
add_library(SconeMLTensorGPU STATIC src/conversion/LowerTensorToGPU.cpp
  src/conversion/LowerShapedTensorToGPU.cpp)
target_link_libraries(SconeMLTensorGPU PUBLIC
  SconeMLFrontend)

add_library(SconeMLMapKernel STATIC src/tensor/MapKernel.cpp src/tensor/MovementKernel.cpp)
target_compile_options(SconeMLMapKernel PRIVATE -fexceptions)
target_link_libraries(SconeMLMapKernel PUBLIC SconeMLKernel)
add_library(SconeMLMetalExporter STATIC src/conversion/MetalExporter.cpp)
target_compile_options(SconeMLMetalExporter PRIVATE -fexceptions)
target_link_libraries(SconeMLMetalExporter PUBLIC
  SconeMLFrontend SconeMLMapKernel)

add_library(SconeMLTestSpec STATIC test/runner/TestSpec.cpp)
target_compile_options(SconeMLTestSpec PRIVATE -fexceptions)
target_link_libraries(SconeMLTestSpec PUBLIC SconeMLLLVM)

if(APPLE)
  set(SCONEML_TEST_METAL test/runner/MetalAdapter.mm)
  set_source_files_properties(test/runner/MetalAdapter.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
else()
  set(SCONEML_TEST_METAL test/runner/MetalAdapterStub.cpp)
endif()
target_sources(tester PRIVATE
  test/runner/Pipelines.cpp
  test/runner/MapExecution.cpp
  test/runner/Assertions.cpp
  ${SconeMLCPURunnerObjects}
  ${SconeMLGPURunnerObjects}
  ${SconeMLMetalLaunchObjects}
  ${SCONEML_GPU_RUNTIME}
  ${SCONEML_TEST_METAL})
target_compile_definitions(tester PRIVATE SCONEML_TEST_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/test")
target_link_libraries(tester PRIVATE
  SconeMLTestSpec SconeMLTensorGPU SconeMLMetalExporter $<TARGET_FILE:LLVMFileCheck>)
# ExecutionEngine uses the monolithic MLIR/LLVM libraries in this distribution.
# Avoid mixing component archives (and duplicate interface TypeIDs) with MLIR.
# FileCheck itself is a separate archive; its Support symbols come from LLVM.
add_dependencies(tester LLVMFileCheck)
if(APPLE)
  target_link_libraries(tester PRIVATE "-framework Foundation" "-framework Metal")
endif()

# Keep only interface-level contracts that cannot be expressed as program data.
# This target intentionally does not link CPU runner/ExecutionEngine.
add_llvm_executable(tensor_interfaces
  test/runner/Interfaces.cpp)
target_compile_options(tensor_interfaces PRIVATE -fexceptions)
target_link_libraries(tensor_interfaces PRIVATE
  SconeMLTestSpec SconeMLTensorGPU SconeMLMetalExporter SconeMLLLVM)

add_executable(metal_runtime_checks
  test/runner/MetalRuntimeChecks.cpp
  ${SconeMLMetalLaunchObjects}
  ${SCONEML_GPU_RUNTIME})
target_compile_options(metal_runtime_checks PRIVATE -fexceptions)
if(APPLE)
  target_link_libraries(metal_runtime_checks PRIVATE "-framework Foundation" "-framework Metal")
endif()

add_executable(metal_stub_checks
  test/runner/MetalRuntimeChecks.cpp
  ${SconeMLMetalLaunchObjects}
  ${SconeMLMetalRuntimeStub})
target_compile_options(metal_stub_checks PRIVATE -fexceptions)
target_compile_definitions(metal_stub_checks PRIVATE SCONEML_EXPECT_METAL_STUB)

add_llvm_executable(cpu_input_contracts
  test/runner/CPUInputContracts.cpp
  ${SconeMLCPURunnerObjects})
target_compile_options(cpu_input_contracts PRIVATE -fexceptions)
target_link_libraries(cpu_input_contracts PRIVATE SconeMLTestSpec SconeMLFrontend)

function(add_gpu_input_contract_target target runtime)
  add_llvm_executable(${target}
    test/runner/GPUInputContracts.cpp
    ${SconeMLGPURunnerObjects}
    ${SconeMLMetalLaunchObjects}
    ${runtime})
  target_compile_options(${target} PRIVATE -fexceptions)
  target_link_libraries(${target} PRIVATE
    SconeMLTestSpec SconeMLTensorGPU SconeMLMetalExporter SconeMLLLVM)
endfunction()
add_gpu_input_contract_target(gpu_input_contracts ${SCONEML_GPU_RUNTIME})
if(APPLE)
  target_link_libraries(gpu_input_contracts PRIVATE "-framework Foundation" "-framework Metal")
else()
  target_compile_definitions(gpu_input_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_gpu_input_contract_target(gpu_input_stub_contracts ${SconeMLMetalRuntimeStub})
target_compile_definitions(gpu_input_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)

add_executable(grouped_spec_checks test/runner/GroupedSpecChecks.cpp)
target_compile_options(grouped_spec_checks PRIVATE -fexceptions)
target_link_libraries(grouped_spec_checks PRIVATE SconeMLTestSpec)

add_llvm_executable(shaped_cpu_contracts
  test/runner/ShapedCPUContracts.cpp
  ${SconeMLCPURunnerObjects})
target_compile_options(shaped_cpu_contracts PRIVATE -fexceptions)
target_link_libraries(shaped_cpu_contracts PRIVATE SconeMLTestSpec SconeMLFrontend)

function(add_shaped_gpu_contract_target target runtime)
  add_llvm_executable(${target}
    test/runner/ShapedGPUContracts.cpp
    test/runner/BroadcastGPUContracts.cpp
    ${SconeMLGPURunnerObjects}
    ${SconeMLMetalLaunchObjects}
    ${runtime})
  target_compile_options(${target} PRIVATE -fexceptions)
  target_link_libraries(${target} PRIVATE SconeMLTestSpec SconeMLTensorGPU SconeMLMetalExporter SconeMLLLVM)
endfunction()
add_shaped_gpu_contract_target(shaped_gpu_contracts ${SCONEML_GPU_RUNTIME})
if(APPLE)
  target_link_libraries(shaped_gpu_contracts PRIVATE "-framework Foundation" "-framework Metal")
else()
  target_compile_definitions(shaped_gpu_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_shaped_gpu_contract_target(shaped_gpu_stub_contracts ${SconeMLMetalRuntimeStub})
target_compile_definitions(shaped_gpu_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)

enable_testing()
add_test(NAME shaped_gpu_contracts COMMAND shaped_gpu_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/shaped_gpu/semantics.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/broadcast_gpu/semantics.ml)
add_test(NAME shaped_gpu_stub_contracts COMMAND shaped_gpu_stub_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/shaped_gpu/semantics.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/broadcast_gpu/semantics.ml)
add_test(NAME shaped_gpu_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_shaped_gpu.py --check)
add_test(NAME shaped_cpu_contracts COMMAND shaped_cpu_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/shaped_input/same_shape.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/shaped_input/broadcast/semantics.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/shaped_input/broadcast/empty.ml)
add_test(NAME grouped_spec_contracts COMMAND grouped_spec_checks
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m2/matrix/single-input-launch-boundaries.ml)
add_test(NAME compiler_suite COMMAND tester)
add_test(NAME tensor_interfaces COMMAND tensor_interfaces
  ${CMAKE_CURRENT_SOURCE_DIR}/test/tensor/polynomial.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/metal_exporter/shared_square.mlir)
add_test(NAME metal_runtime_contracts COMMAND metal_runtime_checks)
add_test(NAME metal_stub_contracts COMMAND metal_stub_checks)
add_test(NAME cpu_input_contracts COMMAND cpu_input_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/external_input/polynomial.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/multi_input/alias.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m2/lifetime.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m2/overlap.ml)
add_test(NAME gpu_input_contracts COMMAND gpu_input_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/external_input/polynomial.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/multi_input/alias.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m2/lifetime.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m2/overlap.ml)
add_test(NAME gpu_input_stub_contracts COMMAND gpu_input_stub_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/external_input/polynomial.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/multi_input/alias.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m2/lifetime.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m2/overlap.ml)
add_test(NAME reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate.py --check)
add_test(NAME multi_input_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m2.py --check)
add_test(NAME broadcast_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_broadcast.py --check)
add_test(NAME gpu_broadcast_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_gpu_broadcast.py --check)
add_test(NAME shaped_acceptance_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m3.py --check)
add_test(NAME runner_contracts COMMAND ${CMAKE_COMMAND}
  -DRUNNER=$<TARGET_FILE:tester>
  -DDATA_ROOT=${CMAKE_CURRENT_SOURCE_DIR}/test
  -DSCRATCH=${CMAKE_CURRENT_BINARY_DIR}/runner-contracts
  -P ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/RunnerChecks.cmake)

add_llvm_executable(f32_cpu_contracts
  test/runner/F32CPUContracts.cpp
  ${SconeMLCPURunnerObjects})
target_compile_options(f32_cpu_contracts PRIVATE -fexceptions)
target_link_libraries(f32_cpu_contracts PRIVATE SconeMLTestSpec SconeMLFrontend)
add_test(NAME f32_cpu_contracts COMMAND f32_cpu_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/f32_cpu/semantics.ml)

function(add_f32_gpu_contract_target target runtime)
  add_llvm_executable(${target}
    test/runner/F32GPUContracts.cpp
    ${SconeMLGPURunnerObjects}
    ${SconeMLMetalLaunchObjects}
    ${runtime})
  target_compile_options(${target} PRIVATE -fexceptions)
  target_link_libraries(${target} PRIVATE SconeMLTestSpec SconeMLTensorGPU SconeMLMetalExporter SconeMLLLVM)
endfunction()
add_f32_gpu_contract_target(f32_gpu_contracts ${SCONEML_GPU_RUNTIME})
if(APPLE)
  target_link_libraries(f32_gpu_contracts PRIVATE "-framework Foundation" "-framework Metal")
else()
  target_compile_definitions(f32_gpu_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_f32_gpu_contract_target(f32_gpu_stub_contracts ${SconeMLMetalRuntimeStub})
target_compile_definitions(f32_gpu_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
add_test(NAME f32_gpu_contracts COMMAND f32_gpu_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/f32_gpu/semantics.ml)
add_test(NAME f32_gpu_stub_contracts COMMAND f32_gpu_stub_contracts
  ${CMAKE_CURRENT_SOURCE_DIR}/test/f32_gpu/semantics.ml)

add_test(NAME f32_acceptance_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m4.py --check)

add_library(SconeMLSumCPU STATIC src/tensor/SumFrontend.cpp src/tensor/SumCPU.cpp ${SconeMLCPURunnerObjects})
target_compile_options(SconeMLSumCPU PRIVATE -fexceptions)
target_link_libraries(SconeMLSumCPU PUBLIC SconeMLFrontend)
target_sources(tester PRIVATE test/runner/SumExecution.cpp)
target_link_libraries(tester PRIVATE SconeMLSumCPU)
add_llvm_executable(sum_cpu_contracts test/runner/SumCPUContracts.cpp)
target_compile_options(sum_cpu_contracts PRIVATE -fexceptions)
target_link_libraries(sum_cpu_contracts PRIVATE SconeMLSumCPU SconeMLTestSpec SconeMLFrontend)
add_test(NAME sum_cpu_contracts COMMAND sum_cpu_contracts ${CMAKE_CURRENT_SOURCE_DIR}/test/sum_cpu/semantics.ml ${CMAKE_CURRENT_SOURCE_DIR}/test/map_sum/semantics.ml)
add_test(NAME sum_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_sum.py --check)
add_library(SconeMLSumGPU STATIC ${SconeMLSumObjects} ${SCONEML_SUM_METAL}
  ${SconeMLGPURunnerObjects} ${SconeMLMetalLaunchObjects} ${SCONEML_GPU_RUNTIME})
target_compile_options(SconeMLSumGPU PRIVATE -fexceptions)
target_link_libraries(SconeMLSumGPU PUBLIC SconeMLSumCPU SconeMLTensorGPU SconeMLMetalExporter SconeMLKernel)
if(APPLE)
  target_link_libraries(SconeMLSumGPU PUBLIC "-framework Foundation" "-framework Metal")
endif()
target_link_libraries(tester PRIVATE SconeMLSumGPU)
function(add_sum_gpu_contract target runtime map_runtime)
  add_llvm_executable(${target} test/runner/SumGPUContracts.cpp
    ${SconeMLSumObjects} ${runtime}
    ${SconeMLGPURunnerObjects} ${SconeMLMetalLaunchObjects} ${map_runtime})
  target_compile_options(${target} PRIVATE -fexceptions)
  target_link_libraries(${target} PRIVATE SconeMLSumCPU SconeMLTestSpec SconeMLTensorGPU SconeMLMetalExporter SconeMLKernel SconeMLLLVM)
endfunction()
add_sum_gpu_contract(sum_gpu_contracts ${SCONEML_SUM_METAL} ${SCONEML_GPU_RUNTIME})
if(APPLE)
  target_link_libraries(sum_gpu_contracts PRIVATE "-framework Foundation" "-framework Metal")
else()
  target_compile_definitions(sum_gpu_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_sum_gpu_contract(sum_gpu_stub_contracts ${SconeMLSumMetalStub}
  ${SconeMLMetalRuntimeStub})
target_compile_definitions(sum_gpu_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
add_test(NAME sum_gpu_contracts COMMAND sum_gpu_contracts ${CMAKE_CURRENT_SOURCE_DIR}/test/sum_gpu/semantics.ml ${CMAKE_CURRENT_SOURCE_DIR}/test/map_sum/semantics.ml)
add_test(NAME sum_gpu_stub_contracts COMMAND sum_gpu_stub_contracts ${CMAKE_CURRENT_SOURCE_DIR}/test/sum_gpu/semantics.ml ${CMAKE_CURRENT_SOURCE_DIR}/test/map_sum/semantics.ml)

add_llvm_executable(sum_walkthrough examples/sum_walkthrough.cpp)
target_compile_options(sum_walkthrough PRIVATE -fexceptions)
target_link_libraries(sum_walkthrough PRIVATE SconeMLSumGPU SconeMLSumCPU SconeMLLLVM)
add_test(NAME sum_walkthrough COMMAND sum_walkthrough)

# Observational benchmark, deliberately excluded from timing-based CTest gates.
add_llvm_executable(sum_benchmark examples/sum_benchmark.cpp)
target_compile_options(sum_benchmark PRIVATE -fexceptions)
target_link_libraries(sum_benchmark PRIVATE SconeMLSumGPU SconeMLLLVM)

add_test(NAME map_sum_residency_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m6.py --check)

add_library(SconeMLMatmulCPU STATIC src/tensor/MatmulFrontend.cpp src/tensor/MatmulCPU.cpp)
target_compile_options(SconeMLMatmulCPU PRIVATE -fexceptions)
target_link_libraries(SconeMLMatmulCPU PUBLIC SconeMLLLVM)
target_sources(tester PRIVATE test/runner/MatmulExecution.cpp)
target_link_libraries(tester PRIVATE SconeMLMatmulCPU)
add_executable(matmul_cpu_contracts test/runner/MatmulCPUContracts.cpp)
target_compile_options(matmul_cpu_contracts PRIVATE -fexceptions)
target_link_libraries(matmul_cpu_contracts PRIVATE SconeMLMatmulCPU)
add_test(NAME matmul_cpu_contracts COMMAND matmul_cpu_contracts)
add_test(NAME matmul_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_matmul.py --check)

if(APPLE)
  set(SCONEML_MATMUL_METAL src/tensor/MatmulMetal.mm)
  set_source_files_properties(src/tensor/MatmulMetal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
else()
  set(SCONEML_MATMUL_METAL ${SconeMLMatmulMetalStub})
endif()
add_library(SconeMLMatmulGPU STATIC ${SconeMLMatmulObjects} ${SCONEML_MATMUL_METAL}
  ${SconeMLMetalLaunchObjects} ${SCONEML_GPU_RUNTIME})
target_compile_options(SconeMLMatmulGPU PRIVATE -fexceptions)
target_link_libraries(SconeMLMatmulGPU PUBLIC SconeMLMatmulCPU SconeMLKernel)
if(APPLE)
  target_link_libraries(SconeMLMatmulGPU PUBLIC "-framework Foundation" "-framework Metal")
endif()
target_link_libraries(tester PRIVATE SconeMLMatmulGPU)
add_executable(matmul_gpu_contracts test/runner/MatmulGPUContracts.cpp)
target_compile_options(matmul_gpu_contracts PRIVATE -fexceptions)
target_link_libraries(matmul_gpu_contracts PRIVATE SconeMLMatmulGPU)
if(NOT APPLE)
  target_compile_definitions(matmul_gpu_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_executable(matmul_gpu_stub_contracts test/runner/MatmulGPUContracts.cpp
  ${SconeMLMatmulObjects} ${SconeMLMatmulMetalStub}
  ${SconeMLMetalLaunchObjects} ${SconeMLMetalRuntimeStub})
target_compile_options(matmul_gpu_stub_contracts PRIVATE -fexceptions)
target_compile_definitions(matmul_gpu_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
target_link_libraries(matmul_gpu_stub_contracts PRIVATE SconeMLMatmulCPU SconeMLKernel)
add_test(NAME matmul_gpu_contracts COMMAND matmul_gpu_contracts)
add_test(NAME matmul_gpu_stub_contracts COMMAND matmul_gpu_stub_contracts)

add_test(NAME matmul_runner_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/MatmulRunnerChecks.py --runner $<TARGET_FILE:tester>)
add_executable(matmul_benchmark examples/matmul_benchmark.cpp)
target_compile_options(matmul_benchmark PRIVATE -fexceptions)
target_link_libraries(matmul_benchmark PRIVATE SconeMLMatmulGPU)

add_executable(compiled_matmul_cpu_contracts test/runner/CompiledMatmulCPUContracts.cpp)
target_compile_options(compiled_matmul_cpu_contracts PRIVATE -fexceptions)
target_link_libraries(compiled_matmul_cpu_contracts PRIVATE SconeMLMatmulCPU)
add_test(NAME compiled_matmul_cpu_contracts COMMAND compiled_matmul_cpu_contracts)

add_executable(compiled_matmul_gpu_contracts test/runner/CompiledMatmulGPUContracts.cpp)
target_compile_options(compiled_matmul_gpu_contracts PRIVATE -fexceptions)
target_link_libraries(compiled_matmul_gpu_contracts PRIVATE SconeMLMatmulGPU)
if(NOT APPLE)
  target_compile_definitions(compiled_matmul_gpu_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_executable(compiled_matmul_gpu_stub_contracts test/runner/CompiledMatmulGPUContracts.cpp
  ${SconeMLMatmulObjects} ${SconeMLMatmulMetalStub}
  ${SconeMLMetalLaunchObjects} ${SconeMLMetalRuntimeStub})
target_compile_options(compiled_matmul_gpu_stub_contracts PRIVATE -fexceptions)
target_compile_definitions(compiled_matmul_gpu_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
target_link_libraries(compiled_matmul_gpu_stub_contracts PRIVATE SconeMLMatmulCPU SconeMLKernel)
add_test(NAME compiled_matmul_gpu_contracts COMMAND compiled_matmul_gpu_contracts)
add_test(NAME compiled_matmul_gpu_stub_contracts COMMAND compiled_matmul_gpu_stub_contracts)

add_executable(compiled_matmul_acceptance test/runner/CompiledMatmulAcceptance.cpp)
target_compile_options(compiled_matmul_acceptance PRIVATE -fexceptions)
target_link_libraries(compiled_matmul_acceptance PRIVATE SconeMLMatmulGPU SconeMLTestSpec)
add_test(NAME compiled_matmul_acceptance COMMAND compiled_matmul_acceptance
  ${CMAKE_CURRENT_SOURCE_DIR}/test/matmul_cpu/semantics.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m7/numerics.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m10/numerics.ml)
add_test(NAME compiled_matmul_cpu_acceptance COMMAND compiled_matmul_acceptance --no-metal
  ${CMAKE_CURRENT_SOURCE_DIR}/test/matmul_cpu/semantics.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m7/numerics.ml
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m10/numerics.ml)
add_executable(compiled_matmul_benchmark examples/compiled_matmul_benchmark.cpp)
target_compile_options(compiled_matmul_benchmark PRIVATE -fexceptions)
target_link_libraries(compiled_matmul_benchmark PRIVATE SconeMLMatmulGPU)

add_executable(matmul_execution_benchmark examples/matmul_execution_benchmark.cpp)
target_compile_options(matmul_execution_benchmark PRIVATE -fexceptions)
target_link_libraries(matmul_execution_benchmark PRIVATE SconeMLMatmulGPU)

add_executable(matmul_buffer_contracts test/runner/MatmulBufferContracts.cpp)
target_compile_options(matmul_buffer_contracts PRIVATE -fexceptions)
target_link_libraries(matmul_buffer_contracts PRIVATE SconeMLMatmulGPU)
if(NOT APPLE)
  target_compile_definitions(matmul_buffer_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_executable(matmul_buffer_stub_contracts test/runner/MatmulBufferContracts.cpp
  ${SconeMLMatmulObjects} ${SconeMLMatmulMetalStub}
  ${SconeMLMetalLaunchObjects} ${SconeMLMetalRuntimeStub})
target_compile_options(matmul_buffer_stub_contracts PRIVATE -fexceptions)
target_compile_definitions(matmul_buffer_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
target_link_libraries(matmul_buffer_stub_contracts PRIVATE SconeMLMatmulCPU SconeMLKernel)
add_test(NAME matmul_buffer_contracts COMMAND matmul_buffer_contracts)
add_test(NAME matmul_buffer_stub_contracts COMMAND matmul_buffer_stub_contracts)

add_executable(matmul_buffer_acceptance test/runner/MatmulBufferAcceptance.cpp)
target_compile_options(matmul_buffer_acceptance PRIVATE -fexceptions)
target_link_libraries(matmul_buffer_acceptance PRIVATE SconeMLMatmulGPU)
add_test(NAME matmul_buffer_acceptance COMMAND matmul_buffer_acceptance)
add_test(NAME matmul_execution_observations COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/examples/summarize_matmul_execution.py
  ${CMAKE_CURRENT_SOURCE_DIR}/docs/benchmarks/m9-a-m1.csv
  ${CMAKE_CURRENT_SOURCE_DIR}/docs/benchmarks/m9-c-m1.csv)

add_executable(matmul_tile_plans test/runner/MatmulTilePlans.cpp)
target_compile_options(matmul_tile_plans PRIVATE -fexceptions)
target_link_libraries(matmul_tile_plans PRIVATE SconeMLMatmulGPU)
add_test(NAME matmul_tile_plans COMMAND matmul_tile_plans
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/msl/matmul-tiled16.msl)
if(APPLE)
  add_executable(matmul_tile_compile test/runner/MatmulTileCompile.mm)
  set_source_files_properties(test/runner/MatmulTileCompile.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
  target_compile_options(matmul_tile_compile PRIVATE -fexceptions)
  target_link_libraries(matmul_tile_compile PRIVATE SconeMLMatmulGPU)
  add_test(NAME matmul_tile_compile COMMAND matmul_tile_compile)
endif()

add_executable(matmul_tile_execution test/runner/MatmulTileExecution.cpp)
target_compile_options(matmul_tile_execution PRIVATE -fexceptions)
target_link_libraries(matmul_tile_execution PRIVATE SconeMLMatmulGPU)
if(NOT APPLE)
  target_compile_definitions(matmul_tile_execution PRIVATE SCONEML_EXPECT_METAL_STUB)
endif()
add_executable(matmul_tile_stub_execution test/runner/MatmulTileExecution.cpp
  ${SconeMLMatmulObjects} ${SconeMLMatmulMetalStub}
  ${SconeMLMetalLaunchObjects} ${SconeMLMetalRuntimeStub})
target_compile_options(matmul_tile_stub_execution PRIVATE -fexceptions)
target_compile_definitions(matmul_tile_stub_execution PRIVATE SCONEML_EXPECT_METAL_STUB)
target_link_libraries(matmul_tile_stub_execution PRIVATE SconeMLMatmulCPU SconeMLKernel)
add_test(NAME matmul_tile_execution COMMAND matmul_tile_execution)
add_test(NAME matmul_tile_stub_execution COMMAND matmul_tile_stub_execution)

add_executable(matmul_blocked_contracts test/runner/MatmulBlockedContracts.cpp)
target_compile_options(matmul_blocked_contracts PRIVATE -fexceptions)
target_link_libraries(matmul_blocked_contracts PRIVATE SconeMLMatmulGPU)
add_test(NAME matmul_blocked_contracts COMMAND matmul_blocked_contracts)
add_executable(matmul_fast_contracts test/runner/MatmulFastContracts.cpp)
target_compile_options(matmul_fast_contracts PRIVATE -fexceptions)
target_link_libraries(matmul_fast_contracts PRIVATE SconeMLMatmulGPU)
add_test(NAME matmul_fast_contracts COMMAND matmul_fast_contracts)

add_test(NAME tiled_matmul_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m10.py --check)

add_executable(tiled_matmul_benchmark examples/tiled_matmul_benchmark.cpp)
target_compile_options(tiled_matmul_benchmark PRIVATE -fexceptions)
target_link_libraries(tiled_matmul_benchmark PRIVATE SconeMLMatmulGPU)
add_test(NAME tiled_matmul_observations COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/examples/summarize_tiled_matmul.py
  ${CMAKE_CURRENT_SOURCE_DIR}/docs/benchmarks/m10-c-m1.csv)

add_library(SconeMLTensorProgram STATIC src/tensor/TensorProgram.cpp
  src/tensor/TensorProgramBuilder.cpp src/tensor/TensorProgramGradients.cpp
  src/tensor/TensorProgramVerifier.cpp src/tensor/Movement.cpp)
target_compile_options(SconeMLTensorProgram PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgram PUBLIC SconeMLMatmulCPU SconeMLSumCPU SconeMLMapKernel)
add_executable(tensor_program_plans test/runner/TensorProgramPlans.cpp)
target_compile_options(tensor_program_plans PRIVATE -fexceptions)
target_link_libraries(tensor_program_plans PRIVATE SconeMLTensorProgram)
add_test(NAME tensor_program_plans COMMAND tensor_program_plans)
add_executable(tensor_program_builder_contracts test/runner/TensorProgramBuilderContracts.cpp)
target_compile_options(tensor_program_builder_contracts PRIVATE -fexceptions)
target_link_libraries(tensor_program_builder_contracts PRIVATE SconeMLTensorProgramResident)
add_test(NAME tensor_program_builder_contracts COMMAND tensor_program_builder_contracts)
target_sources(SconeMLTensorProgram PRIVATE src/tensor/TensorProgramCPU.cpp)
add_executable(tensor_program_cpu_contracts test/runner/TensorProgramCPUContracts.cpp)
target_compile_options(tensor_program_cpu_contracts PRIVATE -fexceptions)
target_link_libraries(tensor_program_cpu_contracts PRIVATE SconeMLTensorProgram)
add_test(NAME tensor_program_cpu_contracts COMMAND tensor_program_cpu_contracts)

add_library(SconeMLTensorProgramGPU STATIC ${SconeMLProgramGPUObjects})
target_compile_options(SconeMLTensorProgramGPU PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgramGPU PUBLIC SconeMLTensorProgram SconeMLMatmulGPU SconeMLSumGPU)
add_executable(tensor_program_gpu_contracts test/runner/TensorProgramGPUContracts.cpp)
target_compile_options(tensor_program_gpu_contracts PRIVATE -fexceptions)
target_link_libraries(tensor_program_gpu_contracts PRIVATE SconeMLTensorProgramGPU)
add_test(NAME tensor_program_gpu_contracts COMMAND tensor_program_gpu_contracts)
add_executable(tensor_program_stub_contracts test/runner/TensorProgramGPUContracts.cpp
  ${SconeMLProgramGPUObjects}
  ${SconeMLMatmulObjects} ${SconeMLMatmulMetalStub}
  ${SconeMLSumObjects} ${SconeMLSumMetalStub} ${SconeMLGPURunnerObjects}
  ${SconeMLMetalLaunchObjects} ${SconeMLMetalRuntimeStub})
target_compile_options(tensor_program_stub_contracts PRIVATE -fexceptions)
target_compile_definitions(tensor_program_stub_contracts PRIVATE SCONEML_EXPECT_METAL_STUB)
target_link_libraries(tensor_program_stub_contracts PRIVATE SconeMLTensorProgram SconeMLTensorGPU SconeMLMetalExporter SconeMLKernel)
add_test(NAME tensor_program_stub_contracts COMMAND tensor_program_stub_contracts)
target_sources(tester PRIVATE test/runner/TensorProgramExecution.cpp)
target_link_libraries(tester PRIVATE SconeMLTensorProgramGPU)
add_test(NAME tensor_program_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m11.py --check)
add_test(NAME tensor_program_runner_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/TensorProgramRunnerChecks.py
  --runner $<TARGET_FILE:tester> --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m11)
target_sources(SconeMLTensorProgramGPU PRIVATE src/tensor/TensorProgramResident.cpp)
add_executable(tensor_program_resident_plans test/runner/TensorProgramResidentPlans.cpp)
target_compile_options(tensor_program_resident_plans PRIVATE -fexceptions)
target_link_libraries(tensor_program_resident_plans PRIVATE SconeMLTensorProgramGPU)
add_test(NAME tensor_program_resident_plans COMMAND tensor_program_resident_plans)
if(APPLE)
  set(SCONEML_RESIDENT_METAL src/tensor/TensorProgramResidentMetal.mm)
  set_source_files_properties(src/tensor/TensorProgramResidentMetal.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
else()
  set(SCONEML_RESIDENT_METAL ${SconeMLResidentMetalStub})
endif()
# Device memory, asynchronous submission and the shared queue.
if(APPLE)
  set(SCONEML_RUNTIME_PLATFORM src/runtime/MetalContext.mm)
  set_source_files_properties(src/runtime/MetalContext.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
else()
  set(SCONEML_RUNTIME_PLATFORM ${SconeMLMetalContextStub})
endif()
add_library(SconeMLRuntime STATIC ${SconeMLDeviceBufferObjects} ${SconeMLTunerObjects}
  ${SCONEML_RUNTIME_PLATFORM})
target_compile_options(SconeMLRuntime PRIVATE -fexceptions)
if(APPLE)
  target_link_libraries(SconeMLRuntime PUBLIC "-framework Foundation" "-framework Metal")
endif()
add_executable(runtime_contracts test/runner/RuntimeContracts.cpp)
target_compile_options(runtime_contracts PRIVATE -fexceptions)
target_link_libraries(runtime_contracts PRIVATE SconeMLKernel SconeMLTensorProgramResident)
add_test(NAME runtime_contracts COMMAND runtime_contracts)
add_library(SconeMLTensorProgramResident STATIC ${SconeMLResidentObjects}
  ${SconeMLSessionObjects} ${SCONEML_RESIDENT_METAL})
target_compile_options(SconeMLTensorProgramResident PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgramResident PUBLIC SconeMLTensorProgramGPU SconeMLRuntime)
add_executable(tensor_program_resident_contracts test/runner/TensorProgramResidentContracts.cpp)
target_compile_options(tensor_program_resident_contracts PRIVATE -fexceptions)
target_link_libraries(tensor_program_resident_contracts PRIVATE SconeMLTensorProgramResident)
add_test(NAME tensor_program_resident_contracts COMMAND tensor_program_resident_contracts)
add_executable(tensor_program_resident_stub_contracts test/runner/TensorProgramResidentContracts.cpp
  ${SconeMLResidentObjects} ${SconeMLResidentMetalStub}
  ${SconeMLDeviceBufferObjects} ${SconeMLMetalContextStub})
target_compile_options(tensor_program_resident_stub_contracts PRIVATE -fexceptions)
target_compile_definitions(tensor_program_resident_stub_contracts PRIVATE SCONEML_EXPECT_RESIDENT_STUB)
target_link_libraries(tensor_program_resident_stub_contracts PRIVATE SconeMLTensorProgramGPU)
add_test(NAME tensor_program_resident_stub_contracts COMMAND tensor_program_resident_stub_contracts)
target_link_libraries(tester PRIVATE SconeMLTensorProgramResident)
add_test(NAME resident_tensor_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m12.py --check)
add_executable(resident_tensor_benchmark examples/resident_tensor_benchmark.cpp)
target_compile_options(resident_tensor_benchmark PRIVATE -fexceptions)
target_link_libraries(resident_tensor_benchmark PRIVATE SconeMLTensorProgramResident)
add_test(NAME resident_tensor_runner_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/TensorProgramRunnerChecks.py
  --runner $<TARGET_FILE:tester> --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m12)
add_test(NAME resident_tensor_observations COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/examples/summarize_resident_tensor.py
  ${CMAKE_CURRENT_SOURCE_DIR}/docs/benchmarks/m12-c-m1.csv)
add_executable(resident_tensor_acceptance test/runner/ResidentTensorAcceptance.cpp)
target_compile_options(resident_tensor_acceptance PRIVATE -fexceptions)
target_link_libraries(resident_tensor_acceptance PRIVATE SconeMLTensorProgramResident SconeMLTestSpec)
add_test(NAME resident_tensor_acceptance COMMAND resident_tensor_acceptance
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m12/numerics.ml)
target_sources(SconeMLTensorProgramGPU PRIVATE src/tensor/TensorProgramOptimization.cpp)
add_executable(tensor_program_optimization_plans test/runner/TensorProgramOptimizationPlans.cpp)
target_compile_options(tensor_program_optimization_plans PRIVATE -fexceptions)
target_link_libraries(tensor_program_optimization_plans PRIVATE SconeMLTensorProgramResident)
add_test(NAME tensor_program_optimization_plans COMMAND tensor_program_optimization_plans)
add_executable(tensor_program_optimized_contracts test/runner/TensorProgramOptimizedContracts.cpp)
target_compile_options(tensor_program_optimized_contracts PRIVATE -fexceptions)
target_link_libraries(tensor_program_optimized_contracts PRIVATE SconeMLTensorProgramResident)
add_test(NAME tensor_program_optimized_contracts COMMAND tensor_program_optimized_contracts)
add_executable(tensor_program_optimized_stub_contracts test/runner/TensorProgramOptimizedContracts.cpp
  ${SconeMLResidentObjects} ${SconeMLResidentMetalStub}
  ${SconeMLDeviceBufferObjects} ${SconeMLMetalContextStub})
target_compile_options(tensor_program_optimized_stub_contracts PRIVATE -fexceptions)
target_compile_definitions(tensor_program_optimized_stub_contracts PRIVATE SCONEML_EXPECT_RESIDENT_STUB)
target_link_libraries(tensor_program_optimized_stub_contracts PRIVATE SconeMLTensorProgramGPU)
add_test(NAME tensor_program_optimized_stub_contracts COMMAND tensor_program_optimized_stub_contracts)
add_test(NAME optimized_tensor_reference_fixtures COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/reference/generate_m13.py --check)
add_test(NAME optimized_tensor_runner_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/TensorProgramRunnerChecks.py
  --runner $<TARGET_FILE:tester> --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m13)
add_test(NAME optimized_tensor_acceptance COMMAND resident_tensor_acceptance --optimized
  ${CMAKE_CURRENT_SOURCE_DIR}/test/acceptance_m13/numerics.ml)
add_executable(optimized_tensor_benchmark examples/optimized_tensor_benchmark.cpp)
target_compile_options(optimized_tensor_benchmark PRIVATE -fexceptions)
target_link_libraries(optimized_tensor_benchmark PRIVATE SconeMLTensorProgramResident)
add_test(NAME optimized_tensor_observations COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/examples/summarize_optimized_tensor.py
  ${CMAKE_CURRENT_SOURCE_DIR}/docs/benchmarks/m13-c-m1.csv)
add_library(SconeMLTensorProgramAPI STATIC src/tensor/TensorProgramAPI.cpp)
target_compile_options(SconeMLTensorProgramAPI PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgramAPI PUBLIC SconeMLTensorProgramResident)
add_executable(tensor_program_api_contracts test/runner/TensorProgramAPIContracts.cpp)
target_compile_options(tensor_program_api_contracts PRIVATE -fexceptions)
target_link_libraries(tensor_program_api_contracts PRIVATE SconeMLTensorProgramAPI)
add_executable(elementwise_contracts test/runner/ElementwiseContracts.cpp)
target_compile_options(elementwise_contracts PRIVATE -fexceptions)
target_link_libraries(elementwise_contracts PRIVATE SconeMLTensorProgramAPI)
add_test(NAME elementwise_contracts COMMAND elementwise_contracts)
add_executable(shape_contracts test/runner/ShapeContracts.cpp)
target_compile_options(shape_contracts PRIVATE -fexceptions)
target_link_libraries(shape_contracts PRIVATE SconeMLTensorProgramAPI)
add_test(NAME shape_contracts COMMAND shape_contracts)
add_executable(mixed_type_contracts test/runner/MixedTypeContracts.cpp)
target_compile_options(mixed_type_contracts PRIVATE -fexceptions)
target_link_libraries(mixed_type_contracts PRIVATE SconeMLTensorProgramAPI)
add_test(NAME mixed_type_contracts COMMAND mixed_type_contracts)
add_executable(gradient_contracts test/runner/GradientContracts.cpp)
target_compile_options(gradient_contracts PRIVATE -fexceptions)
target_link_libraries(gradient_contracts PRIVATE SconeMLTensorProgramAPI)
add_test(NAME gradient_contracts COMMAND gradient_contracts)
add_executable(elementary_contracts test/runner/ElementaryContracts.cpp)
target_compile_options(elementary_contracts PRIVATE -fexceptions)
target_link_libraries(elementary_contracts PRIVATE SconeMLTensorProgramAPI)
add_test(NAME elementary_contracts COMMAND elementary_contracts)
add_test(NAME tensor_program_api_contracts COMMAND tensor_program_api_contracts)
add_test(NAME version_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/VersionChecks.py)
add_test(NAME documentation_links
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/DocumentationChecks.py)
add_test(NAME sconeml_cli_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/CLIChecks.py --cli $<TARGET_FILE:sconeml>)
add_test(NAME sconeml_answers_1_0 COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/AnswerChecks.py --cli $<TARGET_FILE:sconeml>)
# Runs the solver z3.
add_test(NAME sconeml_check_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/CheckCommandChecks.py --cli $<TARGET_FILE:sconeml>)
add_test(NAME sconeml_specification_lock_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/SpecificationLockChecks.py --cli $<TARGET_FILE:sconeml>)
add_test(NAME sconeml_general_proof_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/GeneralProofChecks.py --cli $<TARGET_FILE:sconeml>)
# Python cannot load a library that was built with sanitizers.
if(NOT LLVM_USE_SANITIZER)
  add_test(NAME agent_benchmark_contracts COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/AgentBenchmarkChecks.py --cli $<TARGET_FILE:sconeml>
    --library $<TARGET_FILE:SconeMLCAPI>)
endif()
target_compile_features(SconeMLTensorProgramAPI PUBLIC cxx_std_20)
target_include_directories(SconeMLTensorProgramAPI PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR})
target_include_directories(SconeMLTensorProgramAPI SYSTEM PUBLIC
  ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})

# Kernel language: explicit threads, groups and address spaces.
if(APPLE)
  set(SCONEML_KERNEL_METAL src/kernel/KernelMetalRuntime.mm)
  set_source_files_properties(${SCONEML_KERNEL_METAL} PROPERTIES COMPILE_FLAGS "-fobjc-arc")
else()
  set(SCONEML_KERNEL_METAL ${SconeMLKernelMetalStub})
endif()
add_library(SconeMLKernel STATIC ${SconeMLKernelObjects}
  src/kernel/KernelTerms.cpp src/kernel/KernelConditions.cpp src/kernel/KernelVerifier.cpp
  src/kernel/KernelFormulas.cpp src/kernel/KernelLaunches.cpp src/kernel/KernelMutation.cpp
  src/kernel/Solver.cpp ${SCONEML_KERNEL_METAL})
target_compile_options(SconeMLKernel PRIVATE -fexceptions)
target_link_libraries(SconeMLKernel PUBLIC SconeMLRuntime)
add_executable(kernel_contracts test/runner/KernelContracts.cpp)
target_compile_options(kernel_contracts PRIVATE -fexceptions)
target_link_libraries(kernel_contracts PRIVATE SconeMLKernel)
add_test(NAME kernel_contracts COMMAND kernel_contracts)
# Runs the solver z3.
add_executable(kernel_verify_contracts test/runner/KernelVerifyContracts.cpp)
target_compile_options(kernel_verify_contracts PRIVATE -fexceptions)
target_link_libraries(kernel_verify_contracts PRIVATE SconeMLKernel)
add_test(NAME kernel_verify_known_contracts COMMAND kernel_verify_contracts known)
add_test(NAME kernel_verify_requirement_contracts COMMAND kernel_verify_contracts requirements)
add_test(NAME kernel_verify_random_contracts COMMAND kernel_verify_contracts fuzz 150)
add_test(NAME kernel_symbolic_contracts COMMAND kernel_verify_contracts symbolic 3000)
add_executable(sum_kernel_contracts test/runner/SumKernelContracts.cpp)
target_compile_options(sum_kernel_contracts PRIVATE -fexceptions)
target_link_libraries(sum_kernel_contracts PRIVATE SconeMLSumGPU)
add_test(NAME sum_kernel_launch_contracts COMMAND sum_kernel_contracts launches)
add_test(NAME sum_kernel_refutation_contracts COMMAND sum_kernel_contracts refutations)
foreach(part 0 1 2 3)
  add_test(NAME sum_kernel_proof_contracts_${part} COMMAND sum_kernel_contracts proofs ${part} 4)
endforeach()
add_executable(matmul_kernel_contracts test/runner/MatmulKernelContracts.cpp)
target_compile_options(matmul_kernel_contracts PRIVATE -fexceptions)
target_link_libraries(matmul_kernel_contracts PRIVATE SconeMLMatmulGPU)
foreach(mode launches refutations)
  add_test(NAME matmul_kernel_${mode}_contracts COMMAND matmul_kernel_contracts ${mode})
endforeach()
# All kernels take minutes, and with sanitizers most of the time of all tests. What
# a sample leaves out there is checked by every build without this option.
if(LLVM_USE_SANITIZER)
  set(SCONEML_KERNEL_FAMILY_STEP_DEFAULT 16)
else()
  set(SCONEML_KERNEL_FAMILY_STEP_DEFAULT 1)
endif()
set(SCONEML_KERNEL_FAMILY_STEP ${SCONEML_KERNEL_FAMILY_STEP_DEFAULT} CACHE STRING
  "matmul_kernel_family_contracts checks one of this many blocked kernels")
add_test(NAME matmul_kernel_family_contracts
  COMMAND matmul_kernel_contracts family ${SCONEML_KERNEL_FAMILY_STEP})
foreach(part 0 1 2 3)
  add_test(NAME matmul_kernel_proof_contracts_${part} COMMAND matmul_kernel_contracts proofs ${part} 4)
endforeach()
add_executable(map_kernel_contracts test/runner/MapKernelContracts.cpp)
target_compile_options(map_kernel_contracts PRIVATE -fexceptions)
target_link_libraries(map_kernel_contracts PRIVATE SconeMLSumGPU)
foreach(mode launches family refutations)
  add_test(NAME map_kernel_${mode}_contracts COMMAND map_kernel_contracts ${mode})
endforeach()
foreach(part 0 1 2 3)
  add_test(NAME map_kernel_proof_contracts_${part} COMMAND map_kernel_contracts proofs ${part} 4)
endforeach()
add_executable(kernel_launches_contracts test/runner/KernelLaunchesContracts.cpp)
target_compile_options(kernel_launches_contracts PRIVATE -fexceptions)
target_link_libraries(kernel_launches_contracts PRIVATE SconeMLKernel)
add_test(NAME kernel_launches_contracts COMMAND kernel_launches_contracts)
add_executable(kernel_values_contracts test/runner/KernelValuesContracts.cpp)
target_compile_options(kernel_values_contracts PRIVATE -fexceptions)
target_link_libraries(kernel_values_contracts PRIVATE SconeMLKernel)
add_test(NAME kernel_values_contracts COMMAND kernel_values_contracts)
# Kernels against tensor programs.
add_library(SconeMLEquality STATIC src/equality/ProgramValues.cpp
  src/equality/ValueSolver.cpp src/equality/ValueProver.cpp src/equality/GeneralEquality.cpp src/equality/KernelEquality.cpp)
target_compile_options(SconeMLEquality PRIVATE -fexceptions)
target_link_libraries(SconeMLEquality PUBLIC SconeMLTensorProgramAPI SconeMLKernel)
add_executable(equality_contracts test/runner/EqualityContracts.cpp)
target_compile_options(equality_contracts PRIVATE -fexceptions)
target_link_libraries(equality_contracts PRIVATE SconeMLEquality)
foreach(mode known rows programs builtin mutations)
  add_test(NAME equality_${mode}_contracts COMMAND equality_contracts ${mode})
endforeach()
add_executable(general_equality_contracts test/runner/GeneralEqualityContracts.cpp
  ${SconeMLToolObjects})
target_compile_options(general_equality_contracts PRIVATE -fexceptions)
target_link_libraries(general_equality_contracts PRIVATE SconeMLEquality)
foreach(mode known mutations)
  add_test(NAME general_equality_${mode}_contracts COMMAND general_equality_contracts ${mode})
endforeach()
# Without Metal: host buffers and the interpreter only.
add_executable(kernel_stub_contracts test/runner/KernelContracts.cpp
  ${SconeMLKernelObjects} ${SconeMLKernelMetalStub}
  ${SconeMLDeviceBufferObjects} ${SconeMLMetalContextStub})
target_compile_options(kernel_stub_contracts PRIVATE -fexceptions)
add_test(NAME kernel_stub_contracts COMMAND kernel_stub_contracts)

add_library(SconeMLSelfTest STATIC src/tools/SelfTest.cpp)
target_compile_options(SconeMLSelfTest PRIVATE -fexceptions)
target_link_libraries(SconeMLSelfTest PUBLIC SconeMLTensorProgramAPI SconeMLKernel)
add_executable(self_test_contracts test/runner/SelfTestContracts.cpp)
target_compile_options(self_test_contracts PRIVATE -fexceptions)
target_link_libraries(self_test_contracts PRIVATE SconeMLSelfTest)
add_test(NAME self_test_contracts COMMAND self_test_contracts)

# C-only public boundary; consumers need neither C++ nor MLIR headers.
add_library(SconeMLCAPI SHARED src/capi/sconeml.cpp src/tools/sconeml.cpp
  src/tools/KernelCheck.cpp src/tools/KernelMutants.cpp ${SconeMLToolObjects})
target_compile_options(SconeMLCAPI PRIVATE -fexceptions)
target_include_directories(SconeMLCAPI PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(SconeMLCAPI PRIVATE SconeMLSelfTest SconeMLEquality
  SconeMLTensorProgramAPI SconeMLKernel)
set_target_properties(SconeMLCAPI PROPERTIES OUTPUT_NAME sconeml SOVERSION 1 VERSION 1.0.0)
if(SCONEML_STATIC_LLVM)
  # Only the C ABI is visible: another LLVM in the same process stays separate.
  target_link_options(SconeMLCAPI PRIVATE -Wl,-dead_strip -Wl,-dead_strip_dylibs
    -Wl,-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/packages/exports.txt)
  set_target_properties(SconeMLCAPI PROPERTIES
    LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/packages/exports.txt)
endif()
add_executable(sconeml src/tools/main.cpp)
target_link_libraries(sconeml PRIVATE SconeMLCAPI)
if(APPLE)
  set_target_properties(sconeml PROPERTIES INSTALL_RPATH "@loader_path/../lib")
else()
  set_target_properties(sconeml PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
endif()
install(TARGETS SconeMLCAPI sconeml LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(FILES include/sconeml.h DESTINATION include)
add_executable(c_api_contracts test/runner/CAPIContracts.c)
set_target_properties(c_api_contracts PROPERTIES C_STANDARD 11)
target_link_libraries(c_api_contracts PRIVATE SconeMLCAPI)
add_test(NAME c_api_contracts COMMAND c_api_contracts)
target_compile_options(c_api_contracts PRIVATE -UNDEBUG)
# Programs that were written and compiled for the first release of ABI 1, with its header.
foreach(client programs sessions kernels)
  add_executable(c_abi_0_3_0_${client} test/abi/0.3.0/${client}.c)
  # CMake finds this path by itself only if the library was built before.
  set_target_properties(c_abi_0_3_0_${client} PROPERTIES C_STANDARD 11
    BUILD_RPATH $<TARGET_FILE_DIR:SconeMLCAPI>)
  target_compile_options(c_abi_0_3_0_${client} PRIVATE -UNDEBUG)
  target_include_directories(c_abi_0_3_0_${client} BEFORE PRIVATE test/abi/0.3.0)
  target_link_libraries(c_abi_0_3_0_${client} PRIVATE $<TARGET_LINKER_FILE:SconeMLCAPI>)
  add_dependencies(c_abi_0_3_0_${client} SconeMLCAPI)
  add_test(NAME c_abi_0_3_0_${client} COMMAND c_abi_0_3_0_${client})
endforeach()
add_test(NAME c_abi_contracts COMMAND ${Python3_EXECUTABLE}
  ${CMAKE_CURRENT_SOURCE_DIR}/test/runner/ABIChecks.py --library $<TARGET_FILE:SconeMLCAPI>)
find_package(Threads REQUIRED)
add_executable(c_api_concurrent_contracts test/runner/CAPIConcurrentContracts.cpp)
target_compile_options(c_api_concurrent_contracts PRIVATE -fexceptions)
target_link_libraries(c_api_concurrent_contracts PRIVATE SconeMLCAPI Threads::Threads)
add_test(NAME c_api_concurrent_contracts COMMAND c_api_concurrent_contracts)

add_executable(tensor_program_session_contracts test/runner/TensorProgramSessionContracts.cpp)
target_compile_options(tensor_program_session_contracts PRIVATE -fexceptions)
target_link_libraries(tensor_program_session_contracts PRIVATE SconeMLTensorProgramResident)
add_test(NAME tensor_program_session_contracts COMMAND tensor_program_session_contracts)
add_executable(profile_contracts test/runner/ProfileContracts.cpp)
target_compile_options(profile_contracts PRIVATE -fexceptions)
target_link_libraries(profile_contracts PRIVATE SconeMLTensorProgramResident)
add_test(NAME profile_contracts COMMAND profile_contracts)
# Other work on the device would change the times.
set_tests_properties(profile_contracts PROPERTIES RUN_SERIAL TRUE)
add_executable(tensor_program_session_stub_contracts test/runner/TensorProgramSessionContracts.cpp
  ${SconeMLSessionObjects} ${SconeMLResidentObjects} ${SconeMLResidentMetalStub}
  ${SconeMLDeviceBufferObjects} ${SconeMLTunerObjects} ${SconeMLMetalContextStub})
target_compile_options(tensor_program_session_stub_contracts PRIVATE -fexceptions)
target_compile_definitions(tensor_program_session_stub_contracts PRIVATE SCONEML_EXPECT_RESIDENT_STUB)
target_link_libraries(tensor_program_session_stub_contracts PRIVATE SconeMLTensorProgramGPU)
add_test(NAME tensor_program_session_stub_contracts COMMAND tensor_program_session_stub_contracts)
add_executable(c_api_session_contracts test/runner/CAPISessionContracts.c)
set_target_properties(c_api_session_contracts PROPERTIES C_STANDARD 11)
target_compile_options(c_api_session_contracts PRIVATE -UNDEBUG)
target_link_libraries(c_api_session_contracts PRIVATE SconeMLCAPI)
add_test(NAME c_api_session_contracts COMMAND c_api_session_contracts)
add_executable(c_api_kernel_contracts test/runner/CAPIKernelContracts.c)
set_target_properties(c_api_kernel_contracts PROPERTIES C_STANDARD 11)
target_compile_options(c_api_kernel_contracts PRIVATE -UNDEBUG)
target_link_libraries(c_api_kernel_contracts PRIVATE SconeMLCAPI)
add_test(NAME c_api_kernel_contracts COMMAND c_api_kernel_contracts)
add_executable(session_benchmark examples/session_benchmark.cpp)
target_compile_options(session_benchmark PRIVATE -fexceptions)
target_link_libraries(session_benchmark PRIVATE SconeMLTensorProgramAPI)
