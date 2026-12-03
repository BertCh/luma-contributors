// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const GRAPH_FOURIER_ID = 'graph-fourier';

/** Bounds the strided accumulation of one mode to 64 values per lane in luma.gl 10. */
export const GPU_GRAPH_FOURIER_MAXIMUM_VERTEX_COUNT = 16_384;

/** Keeps the dense squared-terms buffer at or below 16 MiB. */
export const GPU_GRAPH_FOURIER_MAXIMUM_BASIS_ELEMENT_COUNT = 4_194_304;

/** Absolute tolerance applied to the float32 squared norm and distance from one. */
export const GPU_GRAPH_FOURIER_BASIS_NORM_TOLERANCE = 1e-4;

/** Fixed workgroup width used by the published matvec and reductions. */
export const GRAPH_FOURIER_WORKGROUP_SIZE = 256;

/** The portable minimum reducer uses three uint32 scratch arrays of workgroup width. */
export const GRAPH_FOURIER_WORKGROUP_STORAGE_BYTE_LENGTH =
  3 * GRAPH_FOURIER_WORKGROUP_SIZE * Uint32Array.BYTES_PER_ELEMENT;

/** Five local kernels, one matvec, one segmented sum and up to three nodes per scalar reduction. */
export const GRAPH_FOURIER_COMMAND_NODE_ALLOWANCE = 13;
