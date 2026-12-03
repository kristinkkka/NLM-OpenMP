#!/bin/bash
set -euo pipefail

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DISPLAY_AFFINITY=TRUE

echo "Host: $(hostname)"
lscpu
echo "Compiler:"
g++ --version
echo "Libraries:"
ldd ./nlm

csv="results-${SLURM_JOB_ID}.csv"
folder="runs-${SLURM_JOB_ID}"

mkdir -p "$folder"

echo "threads,repeat,time_s,sha256" > "$csv"

for rep in 1 2 3 4 5
do
    for p in 1 2 4 8 14
    do
        export OMP_NUM_THREADS=$p

        echo "THREADS = $p, REPEAT = $rep"

        output="$folder/out_${p}.pgm"
        log="$folder/p${p}_rep${rep}.txt"

        srun -n 1 -c "$p" ./nlm input.pgm "$output" \
            omp 2 7 20 1.5 "$p" 2>&1 | tee "$log"

        time_s=$(awk '/^NLM_TIME = / {print $3}' "$log")
        hash=$(sha256sum "$output" | awk '{print $1}')

        if [ -z "$time_s" ]; then
            echo "ERROR: execution time not found"
            exit 1
        fi

        if ! cmp -s pilot_1.pgm "$output"; then
            echo "ERROR: different output"
            exit 1
        fi

        echo "$p,$rep,$time_s,$hash" >> "$csv"
    done
done

echo "ALL BENCHMARKS COMPLETED"
cat "$csv"
