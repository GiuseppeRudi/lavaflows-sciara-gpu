#!/bin/sh

# Eseguibile da profilare (compilato in build/)
prog="./build/sciara_cuda"

# Controllo veloce che esista ed è eseguibile
if [ ! -x "$prog" ]; then
  echo "Errore: eseguibile $prog non trovato o non eseguibile"
  exit 1
fi

# 1) Profilazione FLOPs e transactions -> log_flops_transactions.csv
nvprof --metrics flop_count_dp --metrics flop_count_sp --metrics flop_count_hp \
  --metrics gld_transactions --metrics gst_transactions \
  --metrics atomic_transactions \
  --metrics local_load_transactions --metrics local_store_transactions \
  --metrics shared_load_transactions --metrics shared_store_transactions \
  --metrics l2_read_transactions --metrics l2_write_transactions \
  --metrics dram_read_transactions --metrics dram_write_transactions \
  "$prog" "$@"

# 2) Profilazione tempi GPU -> log_elapsed_times.csv
nvprof "$prog" "$@"

echo "Profiled flops and transactions written to log_flops_transactions.csv"
echo "Profiled elapsed times written to log_elapsed_times.csv"
