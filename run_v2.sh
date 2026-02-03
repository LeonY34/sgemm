#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CONFIG_FILE=${CONFIG:-config.env}
if [[ "$CONFIG_FILE" != /* ]]; then
	CONFIG_FILE="$PWD/$CONFIG_FILE"
fi
if [ -f "$CONFIG_FILE" ]; then
	declare -A OVERRIDES=()
	for key in MM MN MK BlockX BlockY BM BK BN TM TN WM WN WMITER ALPHA BETA DEFAULT_KERNEL KERNEL CLEAN RESULTS_DIR SQLITE AUTOTUNE_OUT WORKDIR; do
		if [[ ${!key+x} ]]; then
			OVERRIDES[$key]="${!key-}"
		fi
	done
	# shellcheck disable=SC1090
	source "$CONFIG_FILE"
	for key in "${!OVERRIDES[@]}"; do
		export "$key"="${OVERRIDES[$key]}"
	done
fi

# Compile-time/run-time parameters (keep in sync with Makefile defaults; can be overridden via env)
MM=${MM:-4096}
MN=${MN:-4096}
MK=${MK:-4096}
BlockX=${BlockX:-8}
BlockY=${BlockY:-8}
BM=${BM:-64}
BK=${BK:-8}
BN=${BN:-128}
TM=${TM:-4}
TN=${TN:-4}
WM=${WM:-32}
WN=${WN:-64}
WMITER=${WMITER:-2}
ALPHA=${ALPHA:-0.4}
BETA=${BETA:-0.6}
DEFAULT_KERNEL=${DEFAULT_KERNEL:-sgemm_warp}

# Kernel to run; falls back to DEFAULT_KERNEL
KERNEL=${KERNEL:-$DEFAULT_KERNEL}

# Warmup (helps avoid cuBLAS lazy init overhead in profiled run)
WARMUP=${WARMUP:-1}

CLEAN=${CLEAN:-false}

if [ "$CLEAN" = true ]; then
	echo "cleaning previous builds..."
	make clean
fi

echo "[build] make with parameters..."
make \
	MM=$MM MN=$MN MK=$MK \
	BlockX=$BlockX BlockY=$BlockY \
	BM=$BM BK=$BK BN=$BN \
	TM=$TM TN=$TN WM=$WM WN=$WN WMITER=$WMITER \
	ALPHA=$ALPHA BETA=$BETA \
	DEFAULT_KERNEL=$DEFAULT_KERNEL

if [ "$WARMUP" != "0" ]; then
	echo "[warmup] running once without profiling ..."
	./gemm "$KERNEL" >/dev/null
fi

NCU="/usr/local/cuda-12.8/bin/ncu"
APP="./gemm $KERNEL"
OUT=gemm_profile

echo "Running Nsight Compute profiling for kernel: $KERNEL"

echo
echo "=== Nsight Compute profiling ==="

sudo $NCU \
--launch-count 1 \
--set full \
-o $OUT \
-f \
$APP

echo
echo "=== Export CSV ==="

$NCU \
--import ${OUT}.ncu-rep \
--page raw \
--csv > ${OUT}.csv

echo
echo "Done."
echo "Generated:"
echo "  ${OUT}.ncu-rep"
echo "  ${OUT}.csv"

echo
echo "=== Running ncu_fetcher to get crucial metrics ==="
python3 ncu_fetcher.py