//
// Created by giu20 on 19/11/2025.
//
#pragma once


constexpr int COLS = 517;
constexpr int ROWS = 378;


constexpr int BLOCK_DIM_X = 16;
constexpr int BLOCK_DIM_Y = 16;

constexpr int GRID_SIZE_X = ceil((float)COLS / BLOCK_DIM_X);
constexpr int GRID_SIZE_Y = ceil((float)ROWS / BLOCK_DIM_Y);

// Dimensioni tile standard
constexpr int TILE_X = 16;
constexpr int TILE_Y = 16;

// Per il kernel con ghost/halo
constexpr int HALO = 1;

// Dimensioni tile con halo
constexpr int TILE_X_HALO = TILE_X + 2*HALO;
constexpr int TILE_Y_HALO = TILE_Y + 2*HALO;
