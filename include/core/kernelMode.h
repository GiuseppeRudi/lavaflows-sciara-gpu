#pragma once

enum class KernelMode {
    GLOBAL,
    TILED,
    TILED_HALO,
    CFAME,
    CFAMO
};

const char* toString(KernelMode mode) {
    switch (mode) {
        case KernelMode::GLOBAL: return "GLOBAL";
        case KernelMode::TILED: return "TILED";
        case KernelMode::TILED_HALO: return "TILED_HALO";
        case KernelMode::CFAME: return "CFAME";
        default: return "CFAMO";
    }
}