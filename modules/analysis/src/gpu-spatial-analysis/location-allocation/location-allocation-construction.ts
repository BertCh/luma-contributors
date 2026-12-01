// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPULocationAllocationProps} from './gpu-location-allocation';
import type {GPUBoundedFacilityAllocationProps} from './gpu-bounded-facility-allocation';
import type {LocationAllocationOperationProps} from './gpu-location-allocation-operation';

/** @internal Snapshot metadata while retaining graph view identity and per-frame buffer contents. */
export function snapshotLocationAllocationProps(props: GPULocationAllocationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'costs',
    'sparseCosts',
    'facilityCount',
    'demandWeights',
    'operation',
    'maximumFacilityCount',
    'maximumSwapIterations',
    'coverageDistance',
    'costsComplete',
    'costLimit',
    'output'
  ]);
  return Object.freeze({
    ...snapshot,
    ...(snapshot.sparseCosts
      ? {
          sparseCosts: captureConstructionFields(snapshot.sparseCosts, [
            'offsets',
            'facilities',
            'costs'
          ])
        }
      : {}),
    output: captureConstructionFields(snapshot.output, [
      'selectedFacilities',
      'assignments',
      'assignedCosts',
      'objective',
      'status'
    ])
  });
}

/** @internal The operation factory and CPU closure must capture the same construction snapshot. */
export function snapshotLocationAllocationOperationProps(props: LocationAllocationOperationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'demandCount',
    'facilityCount',
    'costs',
    'sparseCosts',
    'demandWeights',
    'operation',
    'maximumFacilityCount',
    'maximumSwapIterations',
    'coverageDistance',
    'costsComplete',
    'costLimit',
    'output'
  ]);
  return Object.freeze({
    ...snapshot,
    ...(snapshot.sparseCosts
      ? {
          sparseCosts: captureConstructionFields(snapshot.sparseCosts, [
            'offsets',
            'facilities',
            'costs'
          ])
        }
      : {}),
    output: captureConstructionFields(snapshot.output, [
      'selectedFacilities',
      'assignments',
      'assignedCosts',
      'objective',
      'status'
    ])
  });
}

/** @internal Capture bounded solver dimensions, objective and output bindings. */
export function snapshotBoundedFacilityProps(props: GPUBoundedFacilityAllocationProps) {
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
    'output'
  ]);
  const output = captureConstructionFields(snapshot.output, [
    'selectedFacilities',
    'assignments',
    'objective',
    'status',
    'ports'
  ]);
  const ports = output.ports && captureConstructionFields(output.ports, ['status']);
  return Object.freeze({
    ...snapshot,
    output: Object.freeze({
      ...output,
      ...(ports && {
        ports: Object.freeze({status: captureConstructionFields(ports.status, ['complete'])})
      })
    })
  });
}
