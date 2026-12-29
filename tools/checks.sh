# Runs checks beside each other. The scripts that validate read this file; it is no program.
task_logs="$(mktemp -d "${TMPDIR:-/tmp}/sconeml-checks.XXXXXX")"
trap 'rm -rf "$task_logs"' EXIT

# Runs one named check, keeps its output together, and leaves a mark if it fails.
run_check() {
  local name="$1"
  shift
  if "$@" >"$task_logs/$name.log" 2>&1; then
    cat "$task_logs/$name.log"
  else
    printf 'FAILED %s (status %s)\n%s\n' "$name" "$?" "$(cat "$task_logs/$name.log")"
    : >"$task_logs/$name.failed"
  fi
}
# Waits for the checks that were started, and stops if one has failed.
finish_checks() {
  wait
  if compgen -G "$task_logs/*.failed" >/dev/null; then
    exit 1
  fi
}
