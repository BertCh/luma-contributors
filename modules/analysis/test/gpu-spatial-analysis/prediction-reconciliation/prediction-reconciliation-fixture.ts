// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUPredictionReconciliationParameterValues,
  getGPUPredictionReconciliationRasterParameterValues,
  type GPUPredictionReconciliationFeatureOutput,
  type GPUPredictionReconciliationProps,
  type GPUPredictionReconciliationSummaryOutput,
  type GPUPredictionReconciliationZones
} from '../../../src/gpu-spatial-analysis/prediction-reconciliation/index';
import {
  building,
  flattenConflationGeometry
} from '../feature-conflation/feature-conflation-reference';
import {
  POLYGON_ZONES,
  RASTER_GRID,
  RASTER_NO_DATA,
  RASTER_VALIDITY,
  RASTER_ZONE_COUNT,
  RASTER_ZONE_LABELS,
  type ReconciliationScene,
  type Rectangle
} from './prediction-reconciliation-reference';

export type ReconciliationTestFormat =
  | 'float32'
  | 'float32x2'
  | 'float32x3'
  | 'uint32'
  | 'uint32x2'
  | 'uint32x3';
export type TestZoneMode = 'polygons' | 'area' | 'point';

export const RECONCILIATION_TEST_THRESHOLDS = {
  conflation: {minimumMatchScore: 0.25},
  maximumUnshiftedDistance: 0.25,
  maximumUnreshapedDistance: 0.25
};

export type ReconciliationTestInput = <Format extends ReconciliationTestFormat>(
  name: string,
  format: Format,
  length: number,
  values: Float32Array | Uint32Array
) => GraphDataView<Format>;

export type ReconciliationZoneFixture = {
  polygons?: readonly Rectangle[];
  raster?: {
    grid: GPURasterMetadata;
    labels: Uint32Array;
    zoneCount: number;
    validity?: Uint32Array;
    noDataValue?: number;
  };
};

export function createReconciliationProps(
  scene: ReconciliationScene,
  input: ReconciliationTestInput,
  output: <Format extends ReconciliationTestFormat>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>,
  zoneMode?: TestZoneMode,
  zoneFixture?: ReconciliationZoneFixture
): GPUPredictionReconciliationProps {
  const geometry = (name: string, rectangles: readonly Rectangle[]) => {
    const {positions, featureOffsets, polygonOffsets, ringOffsets} = flattenConflationGeometry(
      rectangles.map(rectangle => building(...rectangle))
    );
    return {
      kind: 'polygons' as const,
      positions: input(`${name}-positions`, 'float32x2', positions.length / 2, positions),
      featureOffsets: input(
        `${name}-feature-offsets`,
        'uint32',
        featureOffsets.length,
        featureOffsets
      ),
      polygonOffsets: input(
        `${name}-polygon-offsets`,
        'uint32',
        polygonOffsets.length,
        polygonOffsets
      ),
      ringOffsets: input(`${name}-ring-offsets`, 'uint32', ringOffsets.length, ringOffsets)
    };
  };
  const features = (name: string, count: number): GPUPredictionReconciliationFeatureOutput => ({
    matchRows: output(`${name}.matchRows`, 'uint32', count),
    changeFlags: output(`${name}.changeFlags`, 'uint32', count),
    metrics: output(`${name}.metrics`, 'float32x3', count),
    distances: output(`${name}.distances`, 'float32x2', count),
    zoneRows: output(`${name}.zoneRows`, 'uint32', count),
    validity: output(`${name}.validity`, 'uint32', count)
  });
  const summary = (name: string, count: number): GPUPredictionReconciliationSummaryOutput => ({
    counts: output(`${name}.counts`, 'uint32x3', count),
    changeCounts: output(`${name}.changeCounts`, 'uint32x2', count),
    metrics: output(`${name}.metrics`, 'float32x3', count),
    validity: output(`${name}.validity`, 'uint32', count)
  });
  const scalar = (name: string) => output(`status.${name}`, 'uint32', 1);
  const comparisonParameters = getGPUPredictionReconciliationParameterValues(
    RECONCILIATION_TEST_THRESHOLDS
  );
  let zones: GPUPredictionReconciliationZones | undefined;
  let zoneCount = 0;
  if (zoneMode === 'polygons') {
    const polygons = zoneFixture?.polygons ?? POLYGON_ZONES;
    zoneCount = polygons.length;
    zones = {kind: 'polygons', geometry: geometry('zones', polygons), candidateCapacity: 24};
  } else if (zoneMode !== undefined) {
    const raster = zoneFixture?.raster ?? {
      grid: RASTER_GRID,
      labels: RASTER_ZONE_LABELS,
      zoneCount: RASTER_ZONE_COUNT,
      validity: RASTER_VALIDITY,
      noDataValue: RASTER_NO_DATA
    };
    zoneCount = raster.zoneCount;
    const zoneParameters = getGPUPredictionReconciliationRasterParameterValues(raster.grid);
    zones = {
      kind: 'raster',
      grid: {width: raster.grid.width, height: raster.grid.height, pixelInterpretation: zoneMode},
      zoneCount,
      band: {
        id: 'labels',
        format: 'uint32',
        storage: {
          kind: 'buffer',
          values: input('raster-labels', 'uint32', raster.labels.length, raster.labels)
        },
        validity:
          raster.validity &&
          input('raster-validity', 'uint32', raster.validity.length, raster.validity),
        noDataValue: raster.noDataValue
      },
      parameters: input('raster-parameters', 'float32', zoneParameters.length, zoneParameters)
    };
  }
  return {
    prediction: geometry('prediction', scene.prediction),
    reference: geometry('reference', scene.reference),
    candidateCapacity: 16,
    maximumVerticesPerFeature: 8,
    maximumIterations: 8,
    parameters: input(
      'comparison-parameters',
      'float32',
      comparisonParameters.length,
      comparisonParameters
    ),
    predictionStatus: {complete: input('prediction-complete', 'uint32', 1, Uint32Array.of(1))},
    zones,
    output: {
      prediction: features('prediction', scene.prediction.length),
      reference: features('reference', scene.reference.length),
      summary: summary('summary', 1),
      zones: zones && summary('zones', zoneCount),
      status: {
        complete: scalar('complete'),
        candidateOverflow: scalar('candidateOverflow'),
        inputIncomplete: scalar('inputIncomplete'),
        invalidCount: scalar('invalidCount'),
        unresolvedCount: scalar('unresolvedCount'),
        approximation: scalar('approximation'),
        iterationCount: scalar('iterationCount'),
        converged: scalar('converged'),
        iterationLimitReached: scalar('iterationLimitReached')
      }
    }
  };
}
