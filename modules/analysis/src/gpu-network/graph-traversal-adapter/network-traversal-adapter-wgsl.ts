// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Builds the fixed-slot dense conversion. Float32 cells are classified and copied as bits. */
export function getDenseTraversalAdapterKernel(nodeCount: number, weighted: boolean) {
  const decodeCell = weighted
    ? `let magnitudeBits = cell & 0x7fffffffu;
  let present = magnitudeBits < INFINITY_BITS && (cell == magnitudeBits || magnitudeBits == 0u);
  let costBits = cell;`
    : `let present = cell != 0u;
  let costBits = 0x3f800000u;`;
  return {
    declarations: `const NODE_COUNT: u32 = ${nodeCount}u;
const SLOT_COUNT: u32 = NODE_COUNT * NODE_COUNT;
const MISSING_DESTINATION: u32 = 0xffffffffu;
const INFINITY_BITS: u32 = 0x7f800000u;`,
    body: `if (index <= NODE_COUNT) {
    offsets[offsetsOffset + index] = index * NODE_COUNT;
  }
  if (index >= SLOT_COUNT) {
    return;
  }
  let cell = adjacency[adjacencyOffset + index];
  ${decodeCell}
  neighbors[neighborsOffset + index] = select(MISSING_DESTINATION, index % NODE_COUNT, present);
  weights[weightsOffset + index] = select(INFINITY_BITS, costBits, present);`
  };
}
