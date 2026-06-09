#!/usr/bin/env bash
set -euo pipefail

# Run this script on the GPU server, in a directory that also contains
# laplace_mpi_cuda.cu.
#
# Optional overrides:
#   RANKS="1 2 4" STRONG_N=4096 WEAK_NX=4096 WEAK_LOCAL_Y=4094 ITERS=500 CUDA_ARCH=sm_80 ./run_multigpu_on_server.sh

RANKS="${RANKS:-1 2 4}"
STRONG_N="${STRONG_N:-4096}"
WEAK_NX="${WEAK_NX:-4096}"
WEAK_LOCAL_Y="${WEAK_LOCAL_Y:-4094}"
ITERS="${ITERS:-500}"
BLOCK_X="${BLOCK_X:-16}"
BLOCK_Y="${BLOCK_Y:-16}"
CUDA_ARCH="${CUDA_ARCH:-sm_80}"

SRC="${SRC:-laplace_mpi_cuda.cu}"
BIN="${BIN:-laplace_mpi_cuda}"
RESULT_DIR="${RESULT_DIR:-results}"
mkdir -p "$RESULT_DIR"

STAMP="$(date +%Y%m%d_%H%M%S)"
RAW_LOG="$RESULT_DIR/multigpu_raw_${STAMP}.log"
STRONG_CSV="$RESULT_DIR/multigpu_strong_scaling.csv"
WEAK_CSV="$RESULT_DIR/multigpu_weak_scaling.csv"

printf 'scaling,ranks,nx,ny,iterations,time_sec,mupdates_per_sec,speedup,parallel_efficiency,local_ny_min,local_ny_max\n' > "$STRONG_CSV"
printf 'scaling,ranks,nx,ny,weak_local_y,iterations,time_sec,mupdates_per_sec,time_efficiency,throughput_efficiency,local_ny_min,local_ny_max\n' > "$WEAK_CSV"

exec > >(tee "$RAW_LOG") 2>&1

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "ERROR: required command not found: $1" >&2
    echo "CSV files were created with headers only because setup failed." >&2
    exit 1
  fi
}

mpi_compile_flags() {
  local flags=""
  flags="$(mpicxx --showme:compile 2>/dev/null || true)"
  if [[ -n "$flags" ]]; then
    for token in $flags; do
      case "$token" in
        -pthread)
          printf '%s ' "-Xcompiler" "-pthread"
          ;;
        *)
          printf '%s ' "$token"
          ;;
      esac
    done
    printf '\n'
    return 0
  fi

  local show=""
  show="$(mpicxx -show 2>/dev/null || true)"
  if [[ -n "$show" ]]; then
    for token in $show; do
      case "$token" in
        -I*|-D*|-pthread)
          if [[ "$token" == "-pthread" ]]; then
            printf '%s ' "-Xcompiler" "-pthread"
          else
            printf '%s ' "$token"
          fi
          ;;
      esac
    done
    printf '\n'
    return 0
  fi

  printf '\n'
}

build_solver() {
  require_cmd nvcc
  require_cmd mpicxx
  require_cmd mpirun

  if [[ ! -f "$SRC" ]]; then
    echo "ERROR: $SRC not found in $(pwd)" >&2
    echo "Put laplace_mpi_cuda.cu in this directory, then rerun this script." >&2
    echo "CSV files were created with headers only because source file is missing." >&2
    exit 1
  fi

  local cuda_home
  cuda_home="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
  local cuda_lib="$cuda_home/lib64"
  local mpi_flags
  mpi_flags="$(mpi_compile_flags)"

  echo "== compile =="
  echo "CUDA_HOME=$cuda_home"
  echo "MPI compile flags=$mpi_flags"
  echo "+ nvcc -O3 -std=c++17 -arch=$CUDA_ARCH $mpi_flags -c $SRC -o ${BIN}.o"
  nvcc -O3 -std=c++17 -arch="$CUDA_ARCH" $mpi_flags -c "$SRC" -o "${BIN}.o"
  echo "+ mpicxx -O3 -std=c++17 ${BIN}.o -L$cuda_lib -lcudart -o $BIN"
  mpicxx -O3 -std=c++17 "${BIN}.o" -L"$cuda_lib" -lcudart -o "$BIN"
}

kv_get() {
  local line="$1"
  local key="$2"
  printf '%s\n' "$line" | tr ',' '\n' | awk -F= -v key="$key" '$1 == key {gsub(/^"|"$/, "", $2); print $2; exit}'
}

float_div() {
  awk -v a="$1" -v b="$2" 'BEGIN { if (b == 0) print "nan"; else printf "%.8f", a / b }'
}

float_eff() {
  awk -v a="$1" -v b="$2" -v p="$3" 'BEGIN { if (b == 0 || p == 0) print "nan"; else printf "%.8f", a / b / p }'
}

run_case() {
  local ranks="$1"
  local nx="$2"
  local ny="$3"
  mpirun -np "$ranks" "./$BIN" \
    --nx "$nx" \
    --ny "$ny" \
    --max-iters "$ITERS" \
    --tol 0 \
    --check-every "$ITERS" \
    --block-x "$BLOCK_X" \
    --block-y "$BLOCK_Y" \
    --no-verify
}

append_strong_row() {
  local line="$1"
  local base_time="$2"
  local ranks nx ny iterations time_sec mups speedup eff local_min local_max
  ranks="$(kv_get "$line" ranks)"
  nx="$(kv_get "$line" nx)"
  ny="$(kv_get "$line" ny)"
  iterations="$(kv_get "$line" iterations)"
  time_sec="$(kv_get "$line" time_sec)"
  mups="$(kv_get "$line" mupdates_per_sec)"
  local_min="$(kv_get "$line" local_ny_min)"
  local_max="$(kv_get "$line" local_ny_max)"
  speedup="$(float_div "$base_time" "$time_sec")"
  eff="$(float_eff "$base_time" "$time_sec" "$ranks")"
  printf 'strong,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$ranks" "$nx" "$ny" "$iterations" "$time_sec" "$mups" "$speedup" "$eff" "$local_min" "$local_max" >> "$STRONG_CSV"
}

append_weak_row() {
  local line="$1"
  local base_time="$2"
  local base_mups="$3"
  local ranks nx ny iterations time_sec mups time_eff throughput_eff local_min local_max
  ranks="$(kv_get "$line" ranks)"
  nx="$(kv_get "$line" nx)"
  ny="$(kv_get "$line" ny)"
  iterations="$(kv_get "$line" iterations)"
  time_sec="$(kv_get "$line" time_sec)"
  mups="$(kv_get "$line" mupdates_per_sec)"
  local_min="$(kv_get "$line" local_ny_min)"
  local_max="$(kv_get "$line" local_ny_max)"
  time_eff="$(float_div "$base_time" "$time_sec")"
  throughput_eff="$(awk -v m="$mups" -v base="$base_mups" -v p="$ranks" 'BEGIN { if (base == 0 || p == 0) print "nan"; else printf "%.8f", m / (base * p) }')"
  printf 'weak,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$ranks" "$nx" "$ny" "$WEAK_LOCAL_Y" "$iterations" "$time_sec" "$mups" "$time_eff" "$throughput_eff" "$local_min" "$local_max" >> "$WEAK_CSV"
}

echo "== environment =="
echo "host=$(hostname)"
echo "pwd=$(pwd)"
echo "ranks=$RANKS"
echo "strong_n=$STRONG_N"
echo "weak_nx=$WEAK_NX"
echo "weak_local_y=$WEAK_LOCAL_Y"
echo "iters=$ITERS"
echo "cuda_arch=$CUDA_ARCH"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
fi
nvcc --version | tail -n 1 || true
mpirun --version | head -n 1 || true

build_solver

echo "== strong scaling =="
base_strong_time=""
for p in $RANKS; do
  echo "-- strong: ranks=$p nx=$STRONG_N ny=$STRONG_N"
  out="$(run_case "$p" "$STRONG_N" "$STRONG_N")"
  echo "scaling=strong,$out"
  if [[ -z "$base_strong_time" ]]; then
    base_strong_time="$(kv_get "$out" time_sec)"
  fi
  append_strong_row "$out" "$base_strong_time"
done

echo "== weak scaling =="
base_weak_time=""
base_weak_mups=""
for p in $RANKS; do
  ny=$((WEAK_LOCAL_Y * p + 2))
  echo "-- weak: ranks=$p nx=$WEAK_NX ny=$ny local_y_per_gpu=$WEAK_LOCAL_Y"
  out="$(run_case "$p" "$WEAK_NX" "$ny")"
  echo "scaling=weak,weak_local_y=$WEAK_LOCAL_Y,$out"
  if [[ -z "$base_weak_time" ]]; then
    base_weak_time="$(kv_get "$out" time_sec)"
    base_weak_mups="$(kv_get "$out" mupdates_per_sec)"
  fi
  append_weak_row "$out" "$base_weak_time" "$base_weak_mups"
done

echo "== outputs =="
echo "raw_log=$RAW_LOG"
echo "strong_csv=$STRONG_CSV"
echo "weak_csv=$WEAK_CSV"
