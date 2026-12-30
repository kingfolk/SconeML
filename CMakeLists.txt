cmake_minimum_required(VERSION 3.20)
project(MLIRSconemlProject)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

if(APPLE)
  enable_language(OBJCXX)
endif()

# Objects that another copy of the repository has compiled are found again: paths below this
# folder count as relative ones. A launcher that is already set stays, also an empty one.
find_program(SCONEML_CCACHE ccache)
if(SCONEML_CCACHE)
  execute_process(COMMAND ${SCONEML_CCACHE} --version OUTPUT_VARIABLE SCONEML_CCACHE_VERSION)
  string(REGEX MATCH "[0-9]+\\.[0-9]+" SCONEML_CCACHE_VERSION "${SCONEML_CCACHE_VERSION}")
endif()
if(SCONEML_CCACHE_VERSION VERSION_GREATER_EQUAL 4.8) # the first one with options here
  foreach(language C CXX OBJCXX)
    if(NOT DEFINED CMAKE_${language}_COMPILER_LAUNCHER)
      set(CMAKE_${language}_COMPILER_LAUNCHER
        ${SCONEML_CCACHE} base_dir=${CMAKE_CURRENT_SOURCE_DIR} hash_dir=false)
    endif()
  endforeach()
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

add_library(SconeMLSumCPU STATIC src/tensor/SumFrontend.cpp src/tensor/SumCPU.cpp ${SconeMLCPURunnerObjects})
target_compile_options(SconeMLSumCPU PRIVATE -fexceptions)
target_link_libraries(SconeMLSumCPU PUBLIC SconeMLFrontend)
add_library(SconeMLSumGPU STATIC ${SconeMLSumObjects} ${SCONEML_SUM_METAL}
  ${SconeMLGPURunnerObjects} ${SconeMLMetalLaunchObjects} ${SCONEML_GPU_RUNTIME})
target_compile_options(SconeMLSumGPU PRIVATE -fexceptions)
target_link_libraries(SconeMLSumGPU PUBLIC SconeMLSumCPU SconeMLTensorGPU SconeMLMetalExporter SconeMLKernel)
if(APPLE)
  target_link_libraries(SconeMLSumGPU PUBLIC "-framework Foundation" "-framework Metal")
endif()

add_llvm_executable(sum_walkthrough examples/sum_walkthrough.cpp)
target_compile_options(sum_walkthrough PRIVATE -fexceptions)
target_link_libraries(sum_walkthrough PRIVATE SconeMLSumGPU SconeMLSumCPU SconeMLLLVM)

# Observational benchmark, deliberately excluded from timing-based CTest gates.
add_llvm_executable(sum_benchmark examples/sum_benchmark.cpp)
target_compile_options(sum_benchmark PRIVATE -fexceptions)
target_link_libraries(sum_benchmark PRIVATE SconeMLSumGPU SconeMLLLVM)

add_library(SconeMLMatmulCPU STATIC src/tensor/MatmulFrontend.cpp src/tensor/MatmulCPU.cpp)
target_compile_options(SconeMLMatmulCPU PRIVATE -fexceptions)
target_link_libraries(SconeMLMatmulCPU PUBLIC SconeMLLLVM)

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

add_executable(matmul_benchmark examples/matmul_benchmark.cpp)
target_compile_options(matmul_benchmark PRIVATE -fexceptions)
target_link_libraries(matmul_benchmark PRIVATE SconeMLMatmulGPU)

add_executable(compiled_matmul_benchmark examples/compiled_matmul_benchmark.cpp)
target_compile_options(compiled_matmul_benchmark PRIVATE -fexceptions)
target_link_libraries(compiled_matmul_benchmark PRIVATE SconeMLMatmulGPU)

add_executable(matmul_execution_benchmark examples/matmul_execution_benchmark.cpp)
target_compile_options(matmul_execution_benchmark PRIVATE -fexceptions)
target_link_libraries(matmul_execution_benchmark PRIVATE SconeMLMatmulGPU)

add_executable(tiled_matmul_benchmark examples/tiled_matmul_benchmark.cpp)
target_compile_options(tiled_matmul_benchmark PRIVATE -fexceptions)
target_link_libraries(tiled_matmul_benchmark PRIVATE SconeMLMatmulGPU)

add_library(SconeMLTensorProgram STATIC src/tensor/TensorProgram.cpp
  src/tensor/TensorProgramBuilder.cpp src/tensor/TensorProgramGradients.cpp
  src/tensor/TensorProgramVerifier.cpp src/tensor/Movement.cpp)
target_compile_options(SconeMLTensorProgram PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgram PUBLIC SconeMLMatmulCPU SconeMLSumCPU SconeMLMapKernel)
target_sources(SconeMLTensorProgram PRIVATE src/tensor/TensorProgramCPU.cpp)

add_library(SconeMLTensorProgramGPU STATIC ${SconeMLProgramGPUObjects})
target_compile_options(SconeMLTensorProgramGPU PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgramGPU PUBLIC SconeMLTensorProgram SconeMLMatmulGPU SconeMLSumGPU)
target_sources(SconeMLTensorProgramGPU PRIVATE src/tensor/TensorProgramResident.cpp)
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
add_library(SconeMLTensorProgramResident STATIC ${SconeMLResidentObjects}
  ${SconeMLSessionObjects} ${SCONEML_RESIDENT_METAL})
target_compile_options(SconeMLTensorProgramResident PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgramResident PUBLIC SconeMLTensorProgramGPU SconeMLRuntime)
add_executable(resident_tensor_benchmark examples/resident_tensor_benchmark.cpp)
target_compile_options(resident_tensor_benchmark PRIVATE -fexceptions)
target_link_libraries(resident_tensor_benchmark PRIVATE SconeMLTensorProgramResident)
target_sources(SconeMLTensorProgramGPU PRIVATE src/tensor/TensorProgramOptimization.cpp)
add_executable(optimized_tensor_benchmark examples/optimized_tensor_benchmark.cpp)
target_compile_options(optimized_tensor_benchmark PRIVATE -fexceptions)
target_link_libraries(optimized_tensor_benchmark PRIVATE SconeMLTensorProgramResident)
add_library(SconeMLTensorProgramAPI STATIC src/tensor/TensorProgramAPI.cpp)
target_compile_options(SconeMLTensorProgramAPI PRIVATE -fexceptions)
target_link_libraries(SconeMLTensorProgramAPI PUBLIC SconeMLTensorProgramResident)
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
# Kernels against tensor programs.
add_library(SconeMLEquality STATIC src/equality/ProgramValues.cpp
  src/equality/ValueSolver.cpp src/equality/ValueProver.cpp src/equality/GeneralEquality.cpp src/equality/KernelEquality.cpp)
target_compile_options(SconeMLEquality PRIVATE -fexceptions)
target_link_libraries(SconeMLEquality PUBLIC SconeMLTensorProgramAPI SconeMLKernel)

add_library(SconeMLSelfTest STATIC src/tools/SelfTest.cpp)
target_compile_options(SconeMLSelfTest PRIVATE -fexceptions)
target_link_libraries(SconeMLSelfTest PUBLIC SconeMLTensorProgramAPI SconeMLKernel)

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

add_executable(session_benchmark examples/session_benchmark.cpp)
target_compile_options(session_benchmark PRIVATE -fexceptions)
target_link_libraries(session_benchmark PRIVATE SconeMLTensorProgramAPI)

# Tests are not part of a package, so the workflow of a release does not watch this file.
include(test/CMakeLists.txt)
