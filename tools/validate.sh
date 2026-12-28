#!/usr/bin/env bash
set -euo pipefail
# Use an already configured tree. No dependency installs, network or Git writes.
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
task_build="build"
task_mode=""
if [[ "$#" -eq 1 && "$1" == "--help" ]]; then
  printf 'usage: tools/validate.sh [BUILD_DIR] [--require-metal]\n'
  exit 0
fi
if [[ "$#" -eq 1 && "$1" == "--require-metal" ]]; then
  task_mode="$1"
else
  task_build="${1:-build}"
  task_mode="${2:-}"
fi
if [[ "$#" -gt 2 || ( -n "$task_mode" && "$task_mode" != "--require-metal" ) ]]; then
  printf 'usage: tools/validate.sh [BUILD_DIR] [--require-metal]\n' >&2
  exit 2
fi
case "$task_build" in /*) ;; *) task_build="$PWD/$task_build" ;; esac
cmake --build "$task_build" --parallel "${SCONEML_JOBS:-3}"
ctest --test-dir "$task_build" --output-on-failure --parallel "${SCONEML_JOBS:-3}"
if [[ "$task_mode" == "--require-metal" ]]; then
  "$task_build/tester" --require-metal
  "$task_build/matmul_tile_compile" --require-metal
  "$task_build/matmul_blocked_contracts" --require-metal
  "$task_build/matmul_fast_contracts" --require-metal
  "$task_build/compiled_matmul_acceptance" --require-metal \
    "$task_root/test/matmul_cpu/semantics.ml" \
    "$task_root/test/acceptance_m7/numerics.ml" \
    "$task_root/test/acceptance_m10/numerics.ml"
  "$task_build/matmul_buffer_acceptance" --require-metal
  "$task_build/tensor_program_gpu_contracts" --require-metal
  "$task_build/tensor_program_resident_contracts" --require-metal
  "$task_build/tensor_program_optimized_contracts" --require-metal
  "$task_build/resident_tensor_acceptance" --require-metal \
    "$task_root/test/acceptance_m12/numerics.ml"
  "$task_build/resident_tensor_acceptance" --optimized --require-metal \
    "$task_root/test/acceptance_m13/numerics.ml"
  "$task_build/elementwise_contracts" --require-metal
  "$task_build/shape_contracts" --require-metal
  "$task_build/mixed_type_contracts" --require-metal
  "$task_build/gradient_contracts" --require-metal
  "$task_build/elementary_contracts" --require-metal
  "$task_build/tensor_program_api_contracts" --require-metal
  "$task_build/tensor_program_builder_contracts" --require-metal
  "$task_build/c_api_contracts" --require-metal
  "$task_build/tensor_program_session_contracts" --require-metal
  "$task_build/profile_contracts" --require-metal
  "$task_build/c_api_session_contracts" --require-metal
  "$task_build/runtime_contracts" --require-metal
  "$task_build/kernel_contracts" --require-metal
  "$task_build/self_test_contracts" --require-metal
  "$task_build/c_api_kernel_contracts" --require-metal
  python3 "$task_root/test/runner/CLIChecks.py" --cli "$task_build/sconeml" --require-metal
  python3 "$task_root/test/runner/AnswerChecks.py" --cli "$task_build/sconeml" --require-metal
fi
