# ============================================================
# Roofline Model (FP64) – Modern / Paper-ready Style
# ============================================================

load "./profiling_results/roofline_specs.gp"

# -------------------- General Settings ----------------------
set title "Roofline Model (FP64)" font "Arial Bold,18"
set xlabel "Operational Intensity [FLOP / Byte]" font ",14" offset 0,0.5
set ylabel "Performance [GFLOP/s]" font ",14" offset 1,0

set logscale xy
set xrange [0.0001:10]
set yrange [0.09:peak_flops * 1.6]

set border lw 1.5
set tics font ",11"
set xtics offset 0,0.2
set ytics offset 0.5,0

set grid xtics ytics mxtics mytics \
    lc rgb "#d0d0d0" lw 1 lt 1

set key bottom right spacing 1.3 font ",11" box lw 1 lc rgb "#aaaaaa"

# -------------------- Roofline Function ---------------------
roof(bw, x) = (bw * x < peak_flops) ? bw * x : peak_flops

# -------------------- Styles --------------------------------
# Roofline lines
set style line 1 lc rgb "#8B0000" lw 2

# Kernel markers
set style line 10 lc rgb '#8B0000' pt 7  ps 1.3   # Global
set style line 11 lc rgb '#E74C3C' pt 9  ps 1.3   # Cfame
set style line 12 lc rgb '#2980B9' pt 13 ps 1.3   # Cfamo
set style line 13 lc rgb '#27AE60' pt 5  ps 1.3   # Tiled
set style line 14 lc rgb '#F1C40F' pt 11 ps 1.4   # Tiled Halo

# -------------------- Roofline Labels ------------------------
angle = 45
lx_dram   = 0.008
lx_l1     = 0.0009
lx_shared = 0.003

set label 1 gprintf("DRAM  %.0f GB/s", bw_dram) \
    at lx_dram, roof(bw_dram, lx_dram)*1.15 \
    rotate by angle font ",11" tc rgb "#444444"

set label 2 gprintf("L1/Tex  %.0f GB/s", bw_l1) \
    at lx_l1, roof(bw_l1, lx_l1)*1.15 \
    rotate by angle font ",11" tc rgb "#444444"

set label 3 gprintf("Shared  %.0f GB/s", bw_shared) \
    at lx_shared, roof(bw_shared, lx_shared)*1.15 \
    rotate by angle font ",11" tc rgb "#444444"

set label 4 gprintf("Peak FP64  %.0f GFLOP/s", peak_flops) \
    at 1, peak_flops*1.08 \
    font ",11" tc rgb "#444444"

# -------------------- Peak Intersection ---------------------
peak_ai = peak_flops / bw_dram

# ============================================================
# PNG OUTPUT
# ============================================================
set terminal pngcairo size 1400,900 enhanced font "Arial,12"
set output "./profiling_results/roofline_fp64.png"

plot \
    roof(bw_dram, x)    ls 1 title "DRAM Roofline", \
    roof(bw_l1, x)      ls 1 title "L1 Roofline", \
    roof(bw_shared, x)  ls 1 title "Shared Roofline", \
    (x >= peak_ai ? peak_flops : 1/0) ls 1 notitle, \
    "profiling_results/roofline_data.dat" \
        using (stringcolumn(6) eq "Global" ? $2 : 1/0):5 \
        with points ls 10 title "Global", \
    "" using (stringcolumn(6) eq "Cfame" ? $2 : 1/0):5 \
        with points ls 11 title "Cfame", \
    "" using (stringcolumn(6) eq "Cfamo" ? $2 : 1/0):5 \
        with points ls 12 title "Cfamo", \
    "" using (stringcolumn(6) eq "Tiled" ? $2 : 1/0):5 \
        with points ls 13 title "Tiled", \
    "" using (stringcolumn(6) eq "Tiled Halo" ? $2 : 1/0):5 \
        with points ls 14 title "Tiled Halo", \
    "" using 2:5:1 with labels center offset 0,0.6 \
        font ",9" tc rgb "#333333" notitle

# ============================================================
# SVG OUTPUT
# ============================================================
set terminal svg size 1400,900 enhanced font "Arial,12"
set output "./profiling_results/roofline_fp64.svg"

plot \
    roof(bw_dram, x)    ls 1 title "DRAM Roofline", \
    roof(bw_l1, x)      ls 1 title "L1 Roofline", \
    roof(bw_shared, x)  ls 1 title "Shared Roofline", \
    (x >= peak_ai ? peak_flops : 1/0) ls 1 notitle, \
    "profiling_results/roofline_data.dat" \
        using (stringcolumn(6) eq "Global" ? $2 : 1/0):5 \
        with points ls 10 title "Global", \
    "" using (stringcolumn(6) eq "Cfame" ? $2 : 1/0):5 \
        with points ls 11 title "Cfame", \
    "" using (stringcolumn(6) eq "Cfamo" ? $2 : 1/0):5 \
        with points ls 12 title "Cfamo", \
    "" using (stringcolumn(6) eq "Tiled" ? $2 : 1/0):5 \
        with points ls 13 title "Tiled", \
    "" using (stringcolumn(6) eq "Tiled Halo" ? $2 : 1/0):5 \
        with points ls 14 title "Tiled Halo", \
    "" using 2:5:1 with labels center offset 0,0.6 \
        font ",9" tc rgb "#333333" notitle
