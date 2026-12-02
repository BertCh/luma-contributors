// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SCALAR_FIELD_PERSISTENCE_ID = 'scalar-field-persistence';

/** Keeps the reconstruction tree to at most 640 bounded splice rounds and 10 MiB per scratch binding. */
export const GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT = 2 ** 18;

/** Number of float32 words in the persistence parameter view. */
export const GPU_SCALAR_FIELD_PERSISTENCE_PARAMETER_LENGTH = 1;

/** Packs the nonnegative float32 cutoff for a GPUParameterBuffer. Zero retains all births. */
export function getGPUScalarFieldPersistenceParameterValues(
  persistenceThreshold = 0
): Float32Array {
  validateFiniteNumber(
    SCALAR_FIELD_PERSISTENCE_ID,
    'persistenceThreshold',
    persistenceThreshold,
    0
  );
  return new Float32Array([persistenceThreshold]);
}

/** The GPU also checks values written directly to the parameter view. @internal */
export const PERSISTENCE_THRESHOLD_WGSL = /* wgsl */ `
fn readThreshold() -> f32 {
  return settings[settingsOffset];
}

fn hasValidThreshold() -> bool {
  let bits = bitcast<u32>(readThreshold());
  let magnitude = bits & 0x7fffffffu;
  return magnitude < 0x7f800000u && (bits == magnitude || magnitude == 0u);
}

fn isPersistenceBelowThreshold(death: f32, birth: f32) -> bool {
  let signBit = 0x80000000u;
  let magnitudeMask = 0x7fffffffu;
  let deathBits = bitcast<u32>(death);
  let birthBits = bitcast<u32>(birth);
  // Same-sign subtraction fits. Opposite signs sum magnitudes. If the larger magnitude
  // exceeds half the largest finite f32, its remaining headroom is an exact subtraction.
  if (((deathBits ^ birthBits) & signBit) != 0u) {
    let larger = max(deathBits & magnitudeMask, birthBits & magnitudeMask);
    if (larger > 0x7effffffu) {
      let smaller = min(deathBits & magnitudeMask, birthBits & magnitudeMask);
      let headroom = bitcast<f32>(0x7f7fffffu) - bitcast<f32>(larger);
      if (smaller > bitcast<u32>(headroom)) { return false; }
    }
  }
  let persistence = abs(death - birth);
  let threshold = bitcast<u32>(readThreshold()) & magnitudeMask;
  return (bitcast<u32>(persistence) & magnitudeMask) < threshold;
}
`;
