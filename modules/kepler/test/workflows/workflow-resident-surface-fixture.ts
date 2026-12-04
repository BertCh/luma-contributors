// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import type {CatalogParameterValue} from '../../src/analysis/catalog-binding-types';
import type {CatalogRasterInput} from '../../src/analysis/catalog-raster-input';
import {CURATED_SURFACE_PREPARATION_BINDING} from '../../src/curated/bindings/curated-surface-preparation-binding';
import {profileKeplerWorkbenchData} from '../../src/descriptors/workbench-adapters';
import {makeWorkflowRasterData} from '../../src/workflows/workflow-data';
import {createWorkflowDocument} from '../../src/workflows/workflow-document';
import {addWorkflowStep} from '../../src/workflows/workflow-edit';
import {
  createWorkflowOperationRegistry,
  makeWorkflowOperationFromCatalogBinding
} from '../../src/workflows/workflow-operations';
import {getWorkflowSourceOperations} from '../../src/workflows/workflow-source-operations';
import {makeFixtureHost} from './workflow-fixtures';

/** A three-cell gap needs two distance-one passes. Rows differ to expose a bad row stride. */
function makeNearestSurface(): CatalogRasterInput {
  return {
    type: 'raster',
    id: 'source-elevation',
    grid: {width: 5, height: 2, affine: [3, 0, 100, 0, -2, 200], pixelInterpretation: 'point'},
    band: {
      index: 7,
      name: 'Elevation',
      values: Float32Array.of(10, -999, 555, -999, 30, 20, -999, 555, -999, 40),
      validity: Uint8Array.of(2, 1, 0, 1, 1, 1, 1, 0, 1, 1),
      noDataValue: -999
    },
    crs: 'planar',
    cellSizeMode: 'uniform'
  };
}

export function makeResidentSurfaceFixture(
  device: Device | null = null,
  surface = makeNearestSurface(),
  firstParameters: Record<string, CatalogParameterValue> = {},
  secondParameters: Record<string, CatalogParameterValue> = {}
) {
  const data = makeWorkflowRasterData(surface, 10);
  const host = makeFixtureHost(
    [
      {
        id: surface.id,
        label: 'Elevation',
        rowCount: 0,
        resident: false,
        fields: [],
        geometryFields: []
      }
    ],
    {[surface.id]: data}
  );
  host.getDevice = () => device;
  host.getAnalysisProfile = () => profileKeplerWorkbenchData(data);
  const operation = makeWorkflowOperationFromCatalogBinding(CURATED_SURFACE_PREPARATION_BINDING);
  const registry = createWorkflowOperationRegistry([...getWorkflowSourceOperations(), operation]);
  const source = addWorkflowStep(
    createWorkflowDocument({title: 'Fill a gap in two passes'}),
    registry,
    {
      id: 'source',
      operationId: 'source-dataset',
      parameters: {dataset: surface.id, geometryMode: 'none'}
    }
  );
  const first = addWorkflowStep(source.document, registry, {
    id: 'first',
    operationId: operation.id,
    parameters: {maximumDistance: 1, method: 'nearest', filter: false, ...firstParameters},
    connectFrom: {stepId: source.stepId, output: 'data'}
  });
  const second = addWorkflowStep(first.document, registry, {
    id: 'second',
    operationId: operation.id,
    parameters: {maximumDistance: 1, method: 'nearest', filter: false, ...secondParameters},
    connectFrom: {stepId: first.stepId, output: 'prepared-surface'}
  });
  return {document: second.document, host, registry, surface, operation};
}

export function makeRankedInverseDistanceFixture(device: Device) {
  const surface = makeNearestSurface();
  return makeResidentSurfaceFixture(
    device,
    {
      ...surface,
      grid: {...surface.grid, width: 7, height: 1},
      band: {
        ...surface.band,
        values: Float32Array.of(2, -999, 10, -999, -999, -999, 26),
        validity: Uint8Array.of(1, 0, 1, 0, 0, 0, 1)
      }
    },
    {
      method: 'inverse-distance',
      filter: true,
      radius: 1,
      quantile: 0,
      borderMode: 'clamp',
      noDataPolicy: 'ignore'
    },
    {method: 'inverse-distance'}
  );
}

/** Independent distance-one oracle. Among equal-distance donors, the smallest row-major cell wins. */
export function fillNearestCardinalOnCPU(
  width: number,
  values: ArrayLike<number>,
  mask: ArrayLike<number>,
  noDataValue: number | null
) {
  const observed = Array.from(
    values,
    (value, index) => mask[index] !== 0 && Number.isFinite(value) && value !== noDataValue
  );
  const distances = (first: number, second: number): number =>
    Math.abs((first % width) - (second % width)) +
    Math.abs(Math.floor(first / width) - Math.floor(second / width));
  const donors = observed.map((valid, cell) =>
    valid
      ? cell
      : observed.findIndex((candidate, index) => candidate && distances(cell, index) === 1)
  );
  return {
    values: Float32Array.from(donors, donor => (donor === -1 ? NaN : values[donor])),
    validity: Uint32Array.from(donors, donor => Number(donor !== -1)),
    originalValidity: observed,
    filled: donors.map((donor, cell) => donor !== -1 && !observed[cell]),
    unresolvedCount: donors.filter(donor => donor === -1).length
  };
}
