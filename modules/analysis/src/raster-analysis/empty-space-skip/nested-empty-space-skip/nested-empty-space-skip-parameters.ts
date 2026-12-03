// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT} from '../empty-space-skip-parameters';

/** One root plus whole octets of two-word records, within a 64 MiB binding. */
export const GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT = 1 + 8 * (2 ** 20 - 1);

/** Allows a separate word per voxel even when every brick stores just one cell. */
export const GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT =
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT;

/** Caps the four-word result binding at 16 MiB before alignment. */
export const GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT = 2 ** 20;

/** Tags for the first word of a brick record. */
export const GPU_NESTED_EMPTY_SPACE_SKIP_BRICK_KIND = Object.freeze({
  unknown: 0,
  empty: 1,
  branch: 2,
  cells: 3
});

/** Two-bit codes in a densely stored brick. Reserved code 3 also blocks certification. */
export const GPU_NESTED_EMPTY_SPACE_SKIP_CELL_STATE = Object.freeze({
  unknown: 0,
  empty: 1,
  occupied: 2
});
