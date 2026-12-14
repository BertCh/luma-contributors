// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Fixed width of a cost-table or cost-weights CSR chunk. @internal */
export const NETWORK_COST_WORKGROUP_SIZE = 256;

/**
 * Inclusive row prefix and chunk total for ordered CSR writes. Alternate two banks of
 * workgroup memory so each stride needs only one barrier. All lanes must participate,
 * including the zero-padded tail. The last barrier protects the total across chunks.
 * @internal
 */
export const NETWORK_COST_PREFIX_WGSL = /* wgsl */ `
var<workgroup> costPrefix: array<u32, ${2 * NETWORK_COST_WORKGROUP_SIZE}>;
fn getCostPrefix(laneIndex: u32, value: u32) -> vec2<u32> {
  var bank = 0u;
  var sum = value;
  costPrefix[laneIndex] = sum;
  workgroupBarrier();
  for (var stride = 1u; stride < ${NETWORK_COST_WORKGROUP_SIZE}u; stride *= 2u) {
    if (laneIndex >= stride) {
      sum += costPrefix[bank + laneIndex - stride];
    }
    bank = ${NETWORK_COST_WORKGROUP_SIZE}u - bank;
    costPrefix[bank + laneIndex] = sum;
    workgroupBarrier();
  }
  let total = costPrefix[bank + ${NETWORK_COST_WORKGROUP_SIZE - 1}u];
  workgroupBarrier();
  return vec2<u32>(sum, total);
}`;
