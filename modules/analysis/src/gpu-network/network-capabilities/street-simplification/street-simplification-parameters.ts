// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Keeps the two five-word jump tables at 40 MiB each and half-edge indices in u32. */
export const MAXIMUM_STREET_EDGE_COUNT = 2 ** 20;
/** Keeps the atomic degree and incidence tables at 16 MiB each. */
export const MAXIMUM_STREET_NODE_COUNT = 2 ** 22;
/** Limits turn scratch to 16 MiB per scalar column and limits the sum to 2^24 radians. */
export const MAXIMUM_STREET_TURN_COUNT = 2 ** 22;
/** Smallest nonzero coordinate whose next larger float32 has normal spacing. */
export const MINIMUM_STREET_COORDINATE_EXPONENT = -103;

export const CYCLE_STATE_WORD_COUNT = 2;
export const PATH_STATE_WORD_COUNT = 5;

/** GPUScan uses at most three commands per level at this contributor's half-edge limit. */
export const STREET_SCAN_COMMAND_NODE_ALLOWANCE = 12;
