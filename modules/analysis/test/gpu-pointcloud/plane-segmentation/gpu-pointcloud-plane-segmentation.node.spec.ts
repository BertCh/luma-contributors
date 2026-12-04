// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS,
  GPUPointCloudPlaneSegmentation,
  GPUPointCloudPlaneSegmentationOperation,
  getGPUPointCloudPlaneSegmentationParameterValues,
  type GPUPointCloudPlaneSegmentationProps
} from '../../../src/pointcloud-analysis/plane-segmentation/index';
import {PLANE_PROPOSAL_DOMAIN} from '../../../src/pointcloud-analysis/plane-segmentation/plane-segmentation-parameters';
import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  ANALYTIC_ROOF_DISTANCE_THRESHOLD,
  ANALYTIC_ROOF_INLIERS,
  ANALYTIC_ROOF_PLANE,
  ANALYTIC_ROOF_POINTS,
  COLLINEAR_POINTS,
  NOISY_ROOF_DISTANCE_THRESHOLD,
  NOISY_ROOF_POINTS,
  TETRAHEDRON_ERROR_RANKING_SEED,
  TETRAHEDRON_POINTS,
  ZERO_ANGLE_FIXTURES,
  ZERO_ANGLE_SEED
} from './plane-segmentation-fixtures';
import {
  drawReferenceTriangle,
  fitExhaustivePlane,
  getAbsolutePlaneResidual
} from './plane-segmentation-reference';

function makeNodeFixture(pointCount = 7) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length = 1
  ) => createTransientView(graph, `plane-view-${serial++}`, format, length);
  const props = {
    id: 'plane-test',
    positions: view('float32x3', pointCount),
    output: {
      sourceRows: view('uint32', 3),
      coefficients: view('float32x4'),
      anchor: view('float32x3'),
      rootMeanSquareError: view('float32'),
      validity: view('uint32'),
      status: {
        code: view('uint32'),
        count: view('uint32'),
        requiredCount: view('uint32'),
        overflow: view('uint32'),
        iterationCount: view('uint32'),
        converged: view('uint32'),
        iterationLimitReached: view('uint32'),
        approximation: view('uint32')
      }
    }
  } satisfies GPUPointCloudPlaneSegmentationProps;
  return {device, graph, view, props};
}

it('finds the analytic roof rows and their plane by exhaustive binary64 triangle consensus', () => {
  const roof = fitExhaustivePlane(ANALYTIC_ROOF_POINTS, {
    distanceThreshold: ANALYTIC_ROOF_DISTANCE_THRESHOLD
  })!;
  expect(roof.sourceRows).toEqual(ANALYTIC_ROOF_INLIERS);
  roof.coefficients.forEach((coefficient, component) =>
    expect(coefficient).toBeCloseTo(ANALYTIC_ROOF_PLANE[component], 13)
  );
  expect(roof.rootMeanSquareError).toBeLessThan(1e-13);
  for (const row of [1, 4, 6, 8, 12]) {
    expect(getAbsolutePlaneResidual(roof.coefficients, ANALYTIC_ROOF_POINTS[row])).toBeGreaterThan(
      1
    );
  }
});

it('uses inclusive distance for points exactly on the threshold', () => {
  const roof = fitExhaustivePlane(NOISY_ROOF_POINTS, {
    distanceThreshold: NOISY_ROOF_DISTANCE_THRESHOLD
  })!;
  expect(roof.sourceRows).toEqual(Array.from({length: 11}, (_, row) => row));
  expect(roof.coefficients[2]).toBe(1);
  expect(roof.coefficients[3]).toBe(-2);
  expect(roof.rootMeanSquareError).toBeCloseTo(0.125 * Math.sqrt(2 / 11), 13);
  expect(fitExhaustivePlane(COLLINEAR_POINTS, {distanceThreshold: 1})).toBeUndefined();
});

it('accepts parallel and antiparallel row normals at zero degrees and excludes tilted normals', () => {
  expect(drawReferenceTriangle(4, ZERO_ANGLE_SEED)).toEqual([0, 1, 2]);
  for (const {points, normals, sourceRows} of ZERO_ANGLE_FIXTURES) {
    const result = fitExhaustivePlane(points, {
      distanceThreshold: 0.125,
      maximumNormalAngleDegrees: 0,
      normals
    });
    expect(result?.sourceRows).toEqual(sourceRows);
  }
});

it('pins two equal-support draws with different errors and the versioned Philox words', () => {
  const seed = TETRAHEDRON_ERROR_RANKING_SEED;
  expect(drawReferenceTriangle(4, seed, 0)).toEqual([0, 2, 3]);
  expect(drawReferenceTriangle(4, seed, 1)).toEqual([1, 2, 3]);
  const dedicatedWords = [0x87304a84, 0xb90ef7f2, 0xd9d417cd, 0x487c5589];
  expect(PLANE_PROPOSAL_DOMAIN).toBe(0x504c4e45);
  expect(getPhilox4x32([1, 1, 0, PLANE_PROPOSAL_DOMAIN], [seed, 4])).toEqual(dedicatedWords);
  const result = fitExhaustivePlane(TETRAHEDRON_POINTS, {distanceThreshold: 3})!;
  expect(result.sourceRows).toEqual([0, 1, 2, 3]);
  expect(result.rootMeanSquareError).toBeCloseTo(1 / Math.sqrt(3), 13);
  expect(result.coefficients[3]).toBeCloseTo(-2 / Math.sqrt(3), 13);
});

it('validates packed inputs, literal bounds, writable status and the spatial context', () => {
  const {device, view, props} = makeNodeFixture();
  try {
    const normals = view('float32x3', 7);
    const refusals: [Partial<GPUPointCloudPlaneSegmentationProps>, RegExp][] = [
      [{positions: undefined}, /^plane-test positions must be one packed view/],
      [{positions: view('float32x3', 131073)}, /^plane-test positions.length .*131072/],
      [{mask: view('uint32', 1)}, /^plane-test mask must have 7 rows/],
      [{normals: view('float32x3', 2)}, /^plane-test normals must have 7 rows/],
      [{normalStatus: view('uint32', 7)}, /^plane-test normalStatus requires normals/],
      [{normals, normalStatus: view('uint32', 1)}, /^plane-test normalStatus must have 7 rows/],
      [{parameters: view('uint32', 2)}, /^plane-test parameters must have 3 rows/],
      [{seed: -1}, /^plane-test seed .*4294967295/],
      [{seed: 0.25}, /^plane-test seed must be an integer/],
      [{distanceThreshold: 0}, /^plane-test distanceThreshold must be/],
      [{distanceThreshold: 2 ** 120}, /^plane-test distanceThreshold .*16777216/],
      [{normals, maximumNormalAngleDegrees: 91}, /^plane-test maximumNormalAngleDegrees must be/],
      [{maximumNormalAngleDegrees: 30}, /^plane-test maximumNormalAngleDegrees requires normals/],
      [{maximumIterations: 0}, /^plane-test maximumIterations .*256/],
      [{maximumIterations: 257}, /^plane-test maximumIterations .*256/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
        /^plane-test does not support longitude-latitude/
      ],
      [
        {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
        /^plane-test does not support the none metric/
      ],
      [{output: undefined}, /^plane-test output must be a record/],
      [
        {output: {...props.output, sourceRows: view('uint32', 131073)}},
        /^plane-test output.sourceRows.length .*131072/
      ],
      [
        {output: {...props.output, coefficients: view('float32x4', 2)}},
        /^plane-test output.coefficients must have 1 rows/
      ],
      [
        {output: {...props.output, anchor: view('float32x3', 2)}},
        /^plane-test output.anchor must have 1 rows/
      ],
      [
        {output: {...props.output, rootMeanSquareError: view('float32', 2)}},
        /^plane-test output.rootMeanSquareError must have 1 rows/
      ],
      [
        {output: {...props.output, validity: view('uint32', 2)}},
        /^plane-test output.validity must have 1 rows/
      ],
      [
        {output: {...props.output, status: {...props.output.status, count: view('uint32', 2)}}},
        /^plane-test output.status.count must have 1 rows/
      ],
      [
        {
          output: {
            ...props.output,
            status: {...props.output.status, requiredCount: props.output.status.count}
          }
        },
        /^plane-test .*overlap/
      ],
      [
        {mask: props.output.sourceRows, positions: view('float32x3', 3)},
        /^plane-test outputs must not share buffers with inputs: output.sourceRows conflicts with mask/
      ]
    ];
    for (const [override, message] of refusals) {
      expect(() => new GPUPointCloudPlaneSegmentation({...props, ...override})).toThrow(message);
    }
    const statusWithUnwrittenField = {...props.output.status, complete: view('uint32')};
    expect(
      () =>
        new GPUPointCloudPlaneSegmentation({
          ...props,
          output: {...props.output, status: statusWithUnwrittenField}
        })
    ).toThrow(/^plane-test output.status.complete is unsupported/);
  } finally {
    device.destroy();
  }
});

it('admits disjoint status words in separate dispatches and rejects co-bound overlap', () => {
  const {device, graph, view, props} = makeNodeFixture();
  try {
    const words = view('uint32', 2);
    const firstWord = graph.createDataView(words.buffer, {format: 'uint32', length: 1});
    const secondWord = graph.createDataView(words.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const status = {...props.output.status, count: firstWord, code: secondWord};
    expect(() =>
      new GPUPointCloudPlaneSegmentation({
        ...props,
        output: {...props.output, status}
      }).getCommandNodes(graph)
    ).not.toThrow();
    expect(
      () =>
        new GPUPointCloudPlaneSegmentation({
          ...props,
          output: {
            ...props.output,
            status: {...status, requiredCount: secondWord, code: props.output.status.code}
          }
        })
    ).toThrow(/^plane-test .*aligned binding byte ranges must not overlap/);
  } finally {
    device.destroy();
  }
});

it('accepts an unbound terminal row view and checks its graph ownership', () => {
  const {device, graph, view, props} = makeNodeFixture(3);
  try {
    const backing = view('uint32');
    const terminalRows = graph.createDataView(backing.buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: 4
    });
    const contributor = new GPUPointCloudPlaneSegmentation({
      ...props,
      output: {...props.output, sourceRows: terminalRows}
    });
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    expect(sources.has('plane-test-scatter-inliers')).toBe(false);
    expect(sources.has('plane-test-publish-cardinality')).toBe(true);

    const foreignGraph = new GPUCommandGraph(device);
    const foreignBacking = createTransientView(foreignGraph, 'foreign-rows', 'uint32', 1);
    const foreignRows = foreignGraph.createDataView(foreignBacking.buffer, {
      format: 'uint32',
      length: 0,
      byteOffset: 4
    });
    expect(() =>
      new GPUPointCloudPlaneSegmentation({
        ...props,
        output: {...props.output, sourceRows: foreignRows}
      }).getCommandNodes(graph)
    ).toThrow(/^plane-test views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('declares the short-cloud route when the empty position view ends at its backing buffer', () => {
  const {device, graph, props, view} = makeNodeFixture(0);
  try {
    const backing = view('float32x3');
    const positions = graph.createDataView(backing.buffer, {
      format: 'float32x3',
      length: 0,
      byteOffset: 12
    });
    const contributor = new GPUPointCloudPlaneSegmentation({...props, positions});
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    expect(sources.has('plane-test-empty-plane')).toBe(true);
    expect(sources.has('plane-test-score')).toBe(false);
  } finally {
    device.destroy();
  }
});

it('preflights named graph ports and declares the same anchor and compact outputs', () => {
  const props = {
    positions: 'xyz',
    normals: 'normals',
    normalStatus: 'feature-flags',
    sourceRowCapacity: 0,
    output: {
      sourceRows: 'inliers',
      coefficients: 'plane',
      anchor: 'plane-anchor',
      rootMeanSquareError: 'plane-error',
      validity: 'plane-valid',
      status: {
        count: 'inlier-count',
        requiredCount: 'plane-support',
        overflow: 'row-overflow',
        iterationCount: 'proposal-count',
        converged: 'converged',
        iterationLimitReached: 'exhausted',
        approximation: 'approximate',
        code: 'outcome'
      }
    }
  };
  const operation = new GPUPointCloudPlaneSegmentationOperation(props);
  expect(operation.inputs).toEqual({
    positions: 'xyz',
    normals: 'normals',
    normalStatus: 'feature-flags'
  });
  expect(operation.getOutput('anchor')).toEqual({
    value: 'plane-anchor',
    format: 'float32x3',
    length: 1
  });
  expect(operation.getOutput('sourceRows')).toEqual({
    value: 'inliers',
    format: 'uint32',
    length: 0
  });
  expect(operation.getOutput('requiredCount')).toEqual({
    value: 'plane-support',
    format: 'uint32',
    length: 1
  });
  expect(
    () => new GPUPointCloudPlaneSegmentationOperation({...props, sourceRowCapacity: -1})
  ).toThrow(/^gpu-pointcloud-plane-segmentation sourceRowCapacity/);
  expect(
    () =>
      new GPUPointCloudPlaneSegmentationOperation({
        ...props,
        output: {...props.output, anchor: 'plane'}
      })
  ).toThrow(/^gpu-pointcloud-plane-segmentation outputs.anchor must name a graph value/);
  expect(() => new GPUPointCloudPlaneSegmentationOperation({...props, normals: undefined})).toThrow(
    /^gpu-pointcloud-plane-segmentation normalStatus requires normals/
  );
});

it('packs the full-width seed and rounded float fields', () => {
  const words = getGPUPointCloudPlaneSegmentationParameterValues({
    seed: 0xffffffff,
    distanceThreshold: 0.125,
    maximumNormalAngleDegrees: 90
  });
  expect(words[0]).toBe(0xffffffff);
  expect(Array.from(new Float32Array(words.buffer).subarray(1))).toEqual([0.125, 1]);
  expect(() =>
    getGPUPointCloudPlaneSegmentationParameterValues({
      distanceThreshold: GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD
    })
  ).not.toThrow();
  expect(() => getGPUPointCloudPlaneSegmentationParameterValues({distanceThreshold: NaN})).toThrow(
    /^gpu-pointcloud-plane-segmentation distanceThreshold must be/
  );
});

it('snapshots caller ports and declares a bounded, race-free score hierarchy', () => {
  const {device, graph, view, props} = makeNodeFixture(
    GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS
  );
  try {
    const maximalProps = {
      ...props,
      parameters: view('uint32', 3),
      mask: view('uint32', props.positions.length),
      normals: view('float32x3', props.positions.length),
      normalStatus: view('uint32', props.positions.length),
      maximumIterations: GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS
    };
    const contributor = new GPUPointCloudPlaneSegmentation(maximalProps);
    maximalProps.maximumIterations = 1;
    maximalProps.output.sourceRows = view('uint32', 1);
    maximalProps.output.status.code = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('plane-test-score')).toContain('if (workgroupIndex >= 524288u)');
    expect(sources.get('plane-test-score')).toContain('row * 3u');
    expect(sources.get('plane-test-score')).toContain('workgroupBarrier()');
    expect(sources.get('plane-test-score')).toContain('memberships[membershipBase + 1u]');
    expect(sources.get('plane-test-propose')).toContain(
      'proposals[base + 8u] = proposal.areaDirection.z'
    );
    expect(sources.get('plane-test-score')).toContain(
      'planeDirectionsAreParallel(plane.areaDirection, rowNormal)'
    );
    expect(sources.get('plane-test-fold-32')).toBeDefined();
    expect(sources.get('plane-test-fold-1')).toBeDefined();
    expect(sources.get('plane-test-scatter-inliers')).toContain('destination < 3u');
    for (const {source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants)).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});
