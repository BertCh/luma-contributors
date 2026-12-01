// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {
  GPURegionSelection,
  GPURegionShape,
  GPURegionMaskOutput,
  GPURegionStatisticsOutput
} from './region-statistics-types';

/** Capture a selection's declared fields without cloning per-frame views. @internal */
export function snapshotRegionSelection(selection: GPURegionShape): Readonly<GPURegionShape>;
export function snapshotRegionSelection(
  selection: GPURegionSelection
): Readonly<GPURegionSelection>;
export function snapshotRegionSelection(selection: GPURegionSelection) {
  let result: GPURegionSelection;
  switch (selection.kind) {
    case 'rectangle':
      result = {
        ...captureConstructionFields(selection, ['bounds', 'screenTransform']),
        kind: 'rectangle'
      };
      break;
    case 'polygon':
      result = {
        ...captureConstructionFields(selection, ['vertices', 'vertexCount', 'screenTransform']),
        kind: 'polygon'
      };
      break;
    case 'radius':
      result = {...captureConstructionFields(selection, ['circle']), kind: 'radius'};
      break;
    case 'mask': {
      const captured = captureConstructionFields(selection, ['mask', 'summary', 'status']);
      result = {
        ...captured,
        kind: 'mask',
        ...(captured.status
          ? {status: captureConstructionFields(captured.status, ['overflow'])}
          : {})
      };
      break;
    }
    case 'pick-region':
      result = {
        ...captureConstructionFields(selection, ['picks', 'batchIndex']),
        kind: 'pick-region'
      };
      break;
  }
  return Object.freeze(result);
}

/** Capture mask/status port identities, keeping GPU contents live. @internal */
export function snapshotRegionMaskOutput(output: GPURegionMaskOutput) {
  const result = captureConstructionFields(output, ['mask', 'status']);
  return Object.freeze({
    ...result,
    status: captureConstructionFields(result.status, [
      'overflow',
      'antimeridianUncertainCount',
      'poleUncertainCount'
    ])
  });
}

/** Capture summary, compact-output and status maps. @internal */
export function snapshotRegionStatisticsOutput(output: GPURegionStatisticsOutput) {
  const result = captureConstructionFields(output, [
    'summary',
    'mask',
    'selectedRows',
    'drawInstanceCount',
    'status'
  ]);
  const selected =
    result.selectedRows && captureConstructionFields(result.selectedRows, ['ids', 'status']);
  return Object.freeze({
    ...result,
    ...(result.status
      ? {
          status: captureConstructionFields(result.status, [
            'overflow',
            'candidateOverflow',
            'antimeridianUncertainCount',
            'poleUncertainCount'
          ])
        }
      : {}),
    ...(selected
      ? {
          selectedRows: Object.freeze({
            ...selected,
            status: captureConstructionFields(selected.status, [
              'count',
              'requiredCount',
              'overflow',
              'candidateOverflow'
            ])
          })
        }
      : {})
  });
}
