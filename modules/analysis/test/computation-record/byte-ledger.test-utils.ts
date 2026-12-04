// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Independent mask oracle. Count incoming selected rows for each destination. */
export function countMaskByDestination(
  flags: readonly number[],
  targets: readonly number[],
  destinationCount: number
): number[] {
  return Array.from(
    {length: destinationCount},
    (_, destination) =>
      flags.filter((flag, source) => flag !== 0 && targets[source] === destination).length
  );
}

/** Fixed WebGPU fixture with hand-counted storage and transfer payloads. */
export const transferMaskLedgerOracle = {
  declaredStorage: {residentBytes: 32 + 32, transientBytes: 24},
  nodes: {
    'transfer-clear': {residentBytes: 0, transientBytes: 24, viewBytes: 12},
    // The input views cover [4, 20) and [12, 28). The scratch view covers [4, 16).
    'transfer-scatter': {residentBytes: 32, transientBytes: 24, viewBytes: 24 + 12},
    // The copy uses 12 bytes of each of two distinct backings.
    'copy-result': {residentBytes: 32, transientBytes: 24, viewBytes: 12 + 12},
    // The second 16-byte scratch handle reuses the first 24-byte backing.
    'reuse-scratch': {residentBytes: 32, transientBytes: 24, viewBytes: 12 + 12}
  },
  declaredTransfers: {uploadBytes: 24, readbackBytes: 12},
  observedTransfers: {uploadBytes: 24 + 24, readbackBytes: 12 + 12}
};
