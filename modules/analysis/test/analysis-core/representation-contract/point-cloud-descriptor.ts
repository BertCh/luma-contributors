// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURepresentationDescriptor} from '../../../src/analysis-core/representation-contract/index';

/** Only the centre sampler's fixed-row point payload, excluding optional attributes and status. */
export const POINT_CLOUD_DESCRIPTOR = {
  kind: 'point-cloud',
  frame: {id: 'sample-scene', axes: ['x', 'y', 'z'], units: ['native', 'native', 'native']},
  fields: {
    positions: {
      format: 'float32x3',
      byteStride: 12,
      rowDomain: 'points',
      unit: 'native',
      empty: {kind: 'validity', field: 'validity', invalidValue: NaN}
    },
    sourceRows: {
      format: 'uint32',
      byteStride: 4,
      rowDomain: 'points',
      unit: 'index',
      empty: {kind: 'sentinel', value: 0xffffffff}
    },
    validity: {
      format: 'uint32',
      byteStride: 4,
      rowDomain: 'points',
      unit: 'flag',
      empty: {kind: 'none'}
    }
  }
} as const satisfies GPURepresentationDescriptor;
