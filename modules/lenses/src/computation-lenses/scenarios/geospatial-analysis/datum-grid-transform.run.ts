// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPUDatumGridTransformProps} from '@luma-contributors/analysis/geospatial-analysis';
import type {
  GPUComputationCaptureGeometry,
  GPUComputationKeySpace
} from '@luma-contributors/analysis/computation-record';
import {LensCommandGraph} from '../../lens-view-snapshot';
import type {LensScenarioRunOptions} from '../../types';
import {runSeamLens, type SeamLensSession} from '../seam-lens-session';
import {runExample} from './datum-grid-transform.example';
import {
  DATUM_GRID_DATASET,
  DATUM_GRID_TRANSFORM_FORMULA,
  DATUM_GRID_TRANSFORM_SCENARIO_ID,
  GEOSPATIAL_COMPUTATION_PACK_ID
} from './pack';

const GRID = {width: 2, height: 2, sampleOffset: 0, origin: [10, 20], spacing: [2, 4]} as const;
const POINTS = {
  id: 'points',
  label: 'Position row',
  size: 4,
  indexSpace: '1d'
} as const satisfies GPUComputationKeySpace;
const SAMPLES = {
  id: 'samples',
  label: 'Grid sample, increasing longitude then latitude',
  size: GRID.width * GRID.height,
  indexSpace: '2d',
  shape: [GRID.width, GRID.height]
} as const satisfies GPUComputationKeySpace;
const POINT_GEOMETRY: GPUComputationCaptureGeometry = {
  kind: 'points',
  coordinateModel: 'geographic'
};
const OPERATION = 'combined';
const HEIGHT_UNIT_METRES = 1;

export function createDatumGridFixture(
  session: SeamLensSession,
  graph: GPUCommandGraph<undefined>
): GPUDatumGridTransformProps {
  const pointMetadata = {keySpace: POINTS.id, geometry: POINT_GEOMETRY};
  const positions = session.input(
    'positions',
    'float32x3',
    Float32Array.of(10, 20, 7, 11, 21, 13, 12, 24, -2, 13, 21, 30),
    {...pointMetadata, meaning: 'Source longitude and latitude in degrees, then height in metres.'}
  );
  const samples = session.input(
    'samples',
    'float32x3',
    Float32Array.of(0.125, -0.25, 6, 0.125, -0.25, 6, 0.125, -0.25, 6, 0.125, -0.25, 6),
    {
      keySpace: SAMPLES.id,
      meaning: 'Longitude, latitude and height corrections in degrees, degrees and metres.'
    }
  );
  const mask = session.input('mask', 'uint32', Uint32Array.of(1, 1, 1, 1), {
    keySpace: SAMPLES.id,
    meaning: 'One for a usable correction sample.'
  });
  const transformedPositions = session.output('transformedPositions', 'float32x3', POINTS.size, {
    ...pointMetadata,
    meaning: 'Shifted longitude, latitude and height. Failed rows contain three NaNs.'
  });
  const status = session.output('status', 'uint32', POINTS.size, {
    keySpace: POINTS.id,
    meaning: 'Zero for success. The uncovered row has status 2.'
  });
  return {
    positions: graph.importGPUVector('positions', positions.vector).data[0],
    samples: graph.importGPUVector('samples', samples.vector).data[0],
    mask: graph.importGPUVector('mask', mask.vector).data[0],
    grids: [GRID],
    operation: OPERATION,
    direction: 'forward',
    heightUnitMeters: HEIGHT_UNIT_METRES,
    sourceVerticalReference: 'synthetic-source-height',
    targetVerticalReference: 'synthetic-shifted-height',
    output: {
      positions: graph.importGPUVector('transformedPositions', transformedPositions.vector).data[0],
      status: graph.importGPUVector('status', status.vector).data[0]
    }
  };
}

export async function addDatumGridFixture(
  session: SeamLensSession,
  graph: GPUCommandGraph<undefined>
) {
  const props = createDatumGridFixture(session, graph);
  const transform = await runExample(graph, props);
  return {
    graph,
    formulaNodeId: transform.id,
    views: {
      positions: props.positions,
      samples: props.samples,
      mask: props.mask,
      transformedPositions: props.output.positions,
      status: props.output.status
    }
  };
}

export function run(device: Device, options?: LensScenarioRunOptions) {
  return runSeamLens(
    device,
    {
      id: DATUM_GRID_TRANSFORM_SCENARIO_ID,
      domain: GEOSPATIAL_COMPUTATION_PACK_ID,
      datasetVersion: `${DATUM_GRID_DATASET.id}:1`,
      formula: DATUM_GRID_TRANSFORM_FORMULA,
      keySpaces: [POINTS, SAMPLES],
      datum: POINTS,
      choices: [
        {
          stage: 'support',
          name: 'heightUnitMeters',
          value: HEIGHT_UNIT_METRES,
          unit: 'm',
          sweepable: false
        },
        {stage: 'operator', name: 'operation', value: OPERATION, sweepable: false},
        {stage: 'operator', name: 'direction', value: 'forward', sweepable: false}
      ]
    },
    session =>
      addDatumGridFixture(
        session,
        new LensCommandGraph<undefined>(device, {id: DATUM_GRID_TRANSFORM_SCENARIO_ID})
      ),
    options
  );
}
