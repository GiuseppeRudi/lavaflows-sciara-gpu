#!/bin/sh

prog="../build/sciara_cuda"

if [ ! -x "$prog" ]; then
  echo "Errore: eseguibile $prog non trovato o non eseguibile"
  exit 1
fi

METRICS_LIST="flop_count_dp,flop_count_sp,flop_count_hp,gld_transactions,gst_transactions,atomic_transactions,local_load_transactions,local_store_transactions,shared_load_transactions,shared_store_transactions,l2_read_transactions,l2_write_transactions,dram_read_transactions,dram_write_transactions"

nvprof --profile-from-start off --csv --log-file log_flops_transactions.csv --metrics "$METRICS_LIST" "$prog" ../data/2006/2006_000000000000.cfg ../data/2006/output_2006 1000 1000 1.0
nvprof --csv --log-file log_elapsed_times.csv "$prog" ../data/2006/2006_000000000000.cfg ../data/2006/output_2006 1000 1000 1.0

echo "Profiled flops and transactions written to log_flops_transactions.csv"
echo "Profiled elapsed times written to log_elapsed_times.csv"
