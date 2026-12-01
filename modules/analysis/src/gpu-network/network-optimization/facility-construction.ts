// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import type {GPUNetworkFacilityOptimizationProps} from './gpu-network-facility-optimization';

/** Capture compile-time controls and ports without copying graph storage. @internal */
export function snapshotFacilityConstructionProps(props: GPUNetworkFacilityOptimizationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'operation',
    'facilityCount',
    'selectCount',
    'costs',
    'costsComplete',
    'costLimit',
    'demand',
    'capacities',
    'threshold',
    'maximumCandidates',
    'output'
  ]);
  const output = captureConstructionFields(snapshot.output, [
    'selectedFacilities',
    'assignments',
    'objective',
    'summary',
    'status'
  ]);
  const status: Readonly<Record<string, GPUStatusScalar | undefined>> | undefined = output.status;
  return Object.freeze({
    ...snapshot,
    output: Object.freeze({
      ...output,
      // Preserve unsupported own fields so construction still rejects them.
      ...(status
        ? {
            status: captureConstructionFieldSubset(status, [
              ...new Set([
                ...Object.keys(status),
                'complete',
                'invalidCount',
                'iterationCount',
                'converged',
                'iterationLimitReached'
              ])
            ])
          }
        : {})
    })
  });
}
