// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Hand-enumerated first-free IDs for the same declarations used on Node and WebGPU. */
export const SCRATCH_RESOURCE_RETRY_CASES = [
  {occupied: [], expectedId: 'owner-status'},
  {occupied: ['owner-status'], expectedId: 'owner-internal-status'},
  {
    occupied: ['owner-status', 'owner-internal-status'],
    expectedId: 'owner-internal-status-1'
  },
  {
    occupied: ['owner-status', 'owner-internal-status', 'owner-internal-status-1'],
    expectedId: 'owner-internal-status-2'
  }
] as const;

/** Scratch stores 7 and 13. The two publish invocations add 2 and 3 respectively. */
export const SCRATCH_RESOURCE_RETRY_OUTPUT = [9, 16] as const;

/** Both published words retain these initial values when the indirect gate is disarmed. */
export const SCRATCH_RESOURCE_RETRY_SENTINELS = [37, 91] as const;
