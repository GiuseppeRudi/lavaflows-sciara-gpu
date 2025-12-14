if (!require("ggplot2")) install.packages("ggplot2")
if (!require("tidyr")) install.packages("tidyr")
if (!require("dplyr")) install.packages("dplyr")
if (!require("readxl")) install.packages("readxl")
if (!require("stringr")) install.packages("stringr")

library(ggplot2)
library(tidyr)
library(dplyr)
library(readxl)
library(stringr)

file_path <- "TimeExecution.csv"
data <- read.csv(file_path, sep = ";", header = TRUE)


colnames(data) <- c("BlockSize","Global","Tiled","Tiled_wH","CfA_Me","CfA_Mo")


data_long <- data %>%
  pivot_longer(
    cols = c("Global", "Tiled", "Tiled_wH", "CfA_Me", "CfA_Mo"),
    names_to = "Method",
    values_to = "Time"
  ) %>%
  mutate(Time = as.numeric(Time))

data_long$BlockSize <- factor(data_long$BlockSize, levels = unique(data$BlockSize))
data_long$Method <- factor(data_long$Method, 
                           levels = c("Global", "Tiled", "Tiled_wH", "CfA_Me", "CfA_Mo"))


overall_best <- data_long %>%
  slice_min(order_by = Time, n = 1, with_ties = FALSE)

method_levels <- levels(data_long$Method)
method_index <- which(method_levels == as.character(overall_best$Method))
n_methods <- length(method_levels)

dodge_width <- 0.85
bar_width <- 0.75
offset <- (method_index - (n_methods + 1)/2) * dodge_width / n_methods

overall_best$x_position <- as.numeric(overall_best$BlockSize) + offset


scientific_colors <- c(
  "Global"   = "#6baed680",
  "Tiled"    = "#fd8d3c80",
  "Tiled_wH" = "#e6550d80",
  "CfA_Me"   = "#74c47680",
  "CfA_Mo"   = "#9e9ac880"
)

p <- ggplot(data_long, aes(x = BlockSize, y = Time, fill = Method)) +
  
  geom_col(position = position_dodge(width = 0.85), 
           width = 0.75, 
           color = "#404040", 
           linewidth = 0.25,
           alpha = 0.85) +
  
  geom_point(data = overall_best,
             aes(x = x_position, y = Time/2),
             shape = 8,
             size = 2,
             color = "gold",
             stroke = 1,
             inherit.aes = FALSE) +
  
  scale_fill_manual(values = scientific_colors,
                    labels = c("Global", "Tiled", "Tiled w/ Halo", "CfAMe", "CfAMo")) +
  
  theme_bw(base_size = 11, base_family = "sans") +
  theme(
    panel.background = element_rect(fill = "white", color = NA),
    plot.background = element_rect(fill = "white", color = NA),
    panel.grid.major.y = element_line(color = "grey90", linewidth = 0.3),
    panel.grid.minor.y = element_line(color = "grey95", linewidth = 0.15),
    panel.grid.major.x = element_blank(),
    panel.grid.minor.x = element_blank(),
    panel.border = element_rect(color = "grey30", linewidth = 0.5),
    
    axis.line = element_blank(),
    axis.text = element_text(color = "black", size = 10),
    axis.title = element_text(face = "bold", color = "black", size = 11),
    axis.text.x = element_text(margin = margin(t = 5)),
    axis.ticks = element_line(color = "grey30", linewidth = 0.3),
    axis.ticks.length = unit(0.12, "cm"),
    
    legend.position = "top",
    legend.justification = "center",
    legend.title = element_blank(),
    legend.text = element_text(size = 9),
    legend.key.size = unit(0.45, "cm"),
    legend.key = element_rect(color = "grey50", linewidth = 0.2),
    legend.background = element_blank(),
    legend.margin = margin(b = 8),
    legend.box.spacing = unit(0.15, "cm"),
    
    plot.title = element_text(hjust = 0.5, 
                              face = "bold", 
                              size = 12, 
                              color = "black",
                              margin = margin(b = 12)),
    
    plot.margin = margin(12, 40, 10, 10),
  ) +
  
  labs(
    title = "Execution Time Comparison Across Different Block Sizes",
    x = "Block Size Configuration",
    y = "Elapsed Time (s)"
  ) +
  
  scale_y_continuous(expand = expansion(mult = c(0.02, 0.12)),
                     breaks = scales::pretty_breaks(n = 8))


print(p)

cat("\n========================================\n")
cat("BEST OVERALL PERFORMANCE:\n")
cat("========================================\n")
cat(sprintf("Method:     %s\n", overall_best$Method))
cat(sprintf("Block Size: %s\n", overall_best$BlockSize))
cat(sprintf("Time:       %.4f seconds\n", overall_best$Time))
cat("========================================\n\n")

ggsave("Performance_Comparison_Scientific.pdf", 
       plot = p, 
       width = 18, 
       height = 10, 
       units = "cm",
       device = cairo_pdf,
       dpi = 600)

ggsave("Performance_Comparison_Scientific.png", 
       plot = p, 
       width = 18, 
       height = 10, 
       units = "cm", 
       dpi = 600)

ggsave("Performance_Comparison_Scientific.eps",
       plot = p,
       width = 18,
       height = 10,
       units = "cm",
       device = cairo_ps)

cat("  - PDF: Performance_Comparison_Scientific.pdf (600 DPI)\n")
cat("  - PNG: Performance_Comparison_Scientific.png (600 DPI)\n")
cat("  - EPS: Performance_Comparison_Scientific.eps (per LaTeX)\n")