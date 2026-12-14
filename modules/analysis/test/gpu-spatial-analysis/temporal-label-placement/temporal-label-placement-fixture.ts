// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUTemporalLabelPlacementStatus} from '../../../src/gpu-spatial-analysis/temporal-label-placement/index';

export type TemporalFixtureFormat = 'float32' | 'float32x2' | 'float32x4' | 'uint32' | 'uint32x4';

export function mapTemporalStatus<Value>(
  create: (name: keyof GPUTemporalLabelPlacementStatus) => Value
): Record<keyof GPUTemporalLabelPlacementStatus, Value> {
  return {
    count: create('count'),
    unresolvedCount: create('unresolvedCount'),
    invalidCount: create('invalidCount'),
    candidateOverflow: create('candidateOverflow'),
    iterationCount: create('iterationCount'),
    converged: create('converged'),
    iterationLimitReached: create('iterationLimitReached'),
    approximation: create('approximation'),
    complete: create('complete'),
    validity: create('validity'),
    appearanceCount: create('appearanceCount'),
    disappearanceCount: create('disappearanceCount')
  };
}

export function createTemporalOutput(
  rowCount: number,
  create: <Format extends TemporalFixtureFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>
) {
  return {
    chosenPositions: create('chosen-positions', 'uint32', rowCount),
    boxes: create('boxes', 'float32x4', rowCount),
    opacity: create('opacity', 'float32', rowCount),
    validity: create('draw-validity', 'uint32', rowCount),
    status: mapTemporalStatus(name => create(`status-${name}`, 'uint32', 1))
  };
}
