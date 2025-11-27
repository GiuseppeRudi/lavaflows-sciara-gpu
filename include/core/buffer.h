#pragma once
// ----------------------------------------------------------------------------
// Read/Write access macros linearizing single/multi layer buffer 2D indices
// ----------------------------------------------------------------------------
#define SET(M, columns, i, j, value) \
    ((M)[(((i) * (columns)) + (j))] = (value))

#define GET(M, columns, i, j) \
    (M[(((i) * (columns)) + (j))])

#define BUF_SET(M, rows, columns, n, i, j, value) \
    ((M)[(((n) * (rows) * (columns)) + ((i) * (columns)) + (j))] = (value))

#define BUF_GET(M, rows, columns, n, i, j) \
    ((M)[(((n) * (rows) * (columns)) + ((i) * (columns)) + (j))])

