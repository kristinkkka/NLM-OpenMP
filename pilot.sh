#!/bin/bash -l
set -e

module load gcc/11.3.0

echo "Host: $(hostname)"
echo "CPU information:"
lscpu

export OMP_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DISPLAY_AFFINITY=TRUE

for p in 1 8
do
    export OMP_NUM_THREADS=$p

    echo "THREADS = $p"

    srun -n 1 -c "$p" --cpu_bind=cores \
        ./nlm input.pgm pilot_${p}.pgm omp 2 7 20 1.5 "$p"
done

echo "Correctness check:"
sha256sum pilot_1.pgm pilot_8.pgm
