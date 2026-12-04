// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPUProbabilisticGeometry,
  type GPUProbabilisticGeometryAreaVarianceOutput,
  type GPUProbabilisticGeometryPolygon,
  type GPUProbabilisticGeometryProps
} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  AREA_MIXED_AXIS_LOADINGS,
  AREA_TRIANGLE,
  AREA_TRIANGLE_DEVIATIONS,
  AREA_WITH_HOLE,
  ASYMMETRIC_LOADING_TRIANGLE,
  ASYMMETRIC_LOADINGS,
  CANCELLING_AREA_TRIANGLE,
  CANCELLING_PROJECTION_LOADINGS,
  CANCELLING_PROJECTION_TRIANGLE,
  HOLE_AREA_LOADINGS,
  referenceAreaVariance,
  rotateAreaTriangle,
  TINY_AREA_TRIANGLE,
  TRANSLATED_AREA_TRIANGLE,
  TRANSLATION_LOADINGS
} from './area-variance-oracle';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createFixture(pairCount = 2) {
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32' | 'uint32x3'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `area-fixture-${sequence++}`, format, length);
  const areaVariance: GPUProbabilisticGeometryAreaVarianceOutput = {
    signedArea: view('float32', pairCount),
    variance: view('float32', pairCount),
    validity: view('uint32', pairCount),
    status: {approximation: view('uint32', 1), unresolvedCount: view('uint32', 1)}
  };
  const covarianceFactor = view('float32x2', 6);
  const predicate = {
    kind: 'polygon' as const,
    sampleCount: 4,
    polygon: {
      geometryOffsets: view('uint32', pairCount + 1),
      polygonOffsets: view('uint32', 2),
      ringOffsets: view('uint32', 2),
      positions: view('float32x2', 3)
    },
    parameters: view('uint32', 2),
    vertexUncertainty: {kind: 'covariance-factor' as const, factorCount: 2, covarianceFactor}
  };
  const props = {
    id: 'test-area',
    spatialContext: {coordinateSpace: 'planar', metric: 'native'},
    points: view('float32x2', pairCount),
    standardDeviation: view('float32', pairCount),
    predicate,
    output: {
      probability: view('float32', pairCount),
      probabilityInterval: view('float32x2', pairCount),
      validity: view('uint32', pairCount),
      drawCounts: view('uint32x3', pairCount),
      status: {approximation: view('uint32', 1), unresolvedCount: view('uint32', 1)},
      areaVariance
    }
  } satisfies GPUProbabilisticGeometryProps;
  return {graph, view, props, areaVariance, predicate};
}

it('recovers the signed gradient by central differences with anisotropic independent errors', () => {
  const result = referenceAreaVariance(AREA_TRIANGLE, [0, 3], {
    standardDeviation: AREA_TRIANGLE_DEVIATIONS
  });
  // The triangle has base 4 and height 2. Its axis derivatives at the three
  // vertices are (-1, -2), (1, 0), and (0, 2), including the two closing-edge terms.
  expect(result.projections).toEqual([-2, -6, 4, 0, 0, 2]);
  expect(result.signedArea).toBe(4);
  expect(result.variance).toBe(60);
  const reversed = referenceAreaVariance([0, 0, 0, 2, 4, 0], [0, 3], {
    standardDeviation: [2, 3, 5, 1, 4, 7]
  });
  expect(reversed.signedArea).toBe(-4);
  expect(reversed.variance).toBe(60);
});

it('separates common translation from cross-ring covariance in the oracle', () => {
  expect(
    referenceAreaVariance(TRANSLATED_AREA_TRIANGLE, [0, 3], {
      factorCount: 2,
      covarianceFactor: TRANSLATION_LOADINGS
    })
  ).toEqual({signedArea: 4, variance: 0, projections: [0, 0]});
  expect(
    referenceAreaVariance(AREA_WITH_HOLE, [0, 3, 6], {
      factorCount: 2,
      covarianceFactor: HOLE_AREA_LOADINGS
    })
  ).toEqual({signedArea: 35, variance: 31.25, projections: [3 - 0.5, 6 - 1]});
});

it('checks the thin and tiny areas and the asymmetric and mixed-axis projections by hand', () => {
  const fixed = {standardDeviation: [0, 0, 0, 0, 0, 0]};
  // The horizontal edge has length 2^-13 and lies 8192 above the first vertex.
  for (const firstVertex of [0, 1, 2]) {
    const positions = rotateAreaTriangle(CANCELLING_AREA_TRIANGLE, firstVertex);
    expect(referenceAreaVariance(positions, [0, 3], fixed).signedArea).toBe(-0.5);
  }
  expect(referenceAreaVariance(TINY_AREA_TRIANGLE, [0, 3], fixed).signedArea).toBe(2 ** -121);
  // In the first triangle only the x derivative of the second vertex contributes.
  expect(
    referenceAreaVariance(ASYMMETRIC_LOADING_TRIANGLE, [0, 3], {
      factorCount: 1,
      covarianceFactor: ASYMMETRIC_LOADINGS
    })
  ).toEqual({signedArea: -16384, variance: 0.25, projections: [0.5]});
  expect(
    referenceAreaVariance(AREA_TRIANGLE, [0, 3], {
      factorCount: 1,
      covarianceFactor: AREA_MIXED_AXIS_LOADINGS
    })
  ).toEqual({signedArea: 4, variance: 9, projections: [-3]});
  expect(
    referenceAreaVariance(CANCELLING_PROJECTION_TRIANGLE, [0, 3], {
      factorCount: 1,
      covarianceFactor: CANCELLING_PROJECTION_LOADINGS
    })
  ).toEqual({signedArea: 3.5, variance: 0.25, projections: [0.5]});
});

it('checks the local frame for area when opted in and distance when opted out', () => {
  const {props} = createFixture();
  const construct = (
    kind: 'local-lambert-equal-area' | 'local-azimuthal-equidistant',
    areaVariance?: GPUProbabilisticGeometryAreaVarianceOutput
  ) =>
    new GPUProbabilisticGeometry({
      ...props,
      spatialContext: {...props.spatialContext, frame: {id: 'test-frame', kind}},
      output: {...props.output, areaVariance}
    });
  expect(
    construct('local-lambert-equal-area', props.output.areaVariance).spatialContext.frame?.kind
  ).toBe('local-lambert-equal-area');
  expect(() => construct('local-azimuthal-equidistant', props.output.areaVariance)).toThrow(
    'test-area measures area; project into a lambert-equal-area frame'
  );
  expect(construct('local-azimuthal-equidistant').spatialContext.frame?.kind).toBe(
    'local-azimuthal-equidistant'
  );
  expect(() => construct('local-lambert-equal-area')).toThrow(
    'test-area measures distance; project into an azimuthal-equidistant frame'
  );
});

it('validates polygon storage and the optional completeness view at construction', () => {
  const {props, view, predicate} = createFixture();
  const construct = (polygon: GPUProbabilisticGeometryPolygon) =>
    new GPUProbabilisticGeometry({...props, predicate: {...predicate, polygon}});
  expect(() =>
    construct({
      ...predicate.polygon,
      storage: 'unknown' as unknown as GPUProbabilisticGeometryPolygon['storage']
    })
  ).toThrow('test-area predicate.polygon.storage must be compact or resident-capacity');
  expect(() => construct({...predicate.polygon, status: {complete: view('uint32', 2)}})).toThrow(
    'test-area predicate.polygon.status.complete must have 1 rows'
  );
  expect(() =>
    construct({
      ...predicate.polygon,
      storage: 'resident-capacity',
      status: {complete: view('uint32', 1)}
    })
  ).not.toThrow();
});

it('refuses area variance without a polygon vertex-error model or writable named destinations', () => {
  const {graph, props, view, predicate, areaVariance} = createFixture();
  const reject = (area: GPUProbabilisticGeometryAreaVarianceOutput, message: string) =>
    expect(
      () =>
        new GPUProbabilisticGeometry({
          ...props,
          output: {...props.output, areaVariance: area}
        })
    ).toThrow(`test-area ${message}`);
  const modelMessage =
    'test-area output.areaVariance requires predicate.vertexUncertainty on a single polygon operand';
  expect(
    () =>
      new GPUProbabilisticGeometry({
        ...props,
        predicate: {...predicate, vertexUncertainty: undefined}
      })
  ).toThrow(modelMessage);
  expect(
    () =>
      new GPUProbabilisticGeometry({
        ...props,
        predicate: {kind: 'half-plane', lineStarts: props.points, lineEnds: props.points}
      })
  ).toThrow(modelMessage);
  reject(
    null as unknown as typeof areaVariance,
    'output.areaVariance must provide signedArea, variance, validity and status views'
  );
  reject(
    {...areaVariance, status: null as unknown as typeof areaVariance.status},
    'output.areaVariance.status must provide approximation and unresolvedCount views'
  );

  for (const [key, format] of [
    ['signedArea', 'float32'],
    ['variance', 'float32'],
    ['validity', 'uint32']
  ] as const) {
    const wrongFormat = view(format === 'float32' ? 'uint32' : 'float32', 2);
    reject({...areaVariance, [key]: wrongFormat}, `output.areaVariance.${key} must be packed`);
    reject(
      {...areaVariance, [key]: view(format, 1)},
      `output.areaVariance.${key} must have at least 2 rows`
    );
  }
  for (const key of ['approximation', 'unresolvedCount'] as const) {
    reject(
      {...areaVariance, status: {...areaVariance.status, [key]: view('uint32', 2)}},
      `output.areaVariance.status.${key} must have 1 rows`
    );
    reject(
      {...areaVariance, status: {...areaVariance.status, [key]: view('float32', 1)}},
      `output.areaVariance.status.${key} must be packed`
    );
  }
  const unexpectedStatus = {...areaVariance.status, complete: view('uint32', 1)};
  reject(
    {...areaVariance, status: unexpectedStatus},
    'output.areaVariance.status.complete has no writer; supported fields: approximation, unresolvedCount'
  );
  reject(
    {...areaVariance, variance: props.standardDeviation},
    'outputs must not share buffers with inputs: output.areaVariance.variance conflicts with standardDeviation'
  );
  const copyBuffer = graph.createTransientBuffer({
    id: 'area-without-storage',
    usage: Buffer.COPY_DST,
    byteLength: 8
  });
  reject(
    {...areaVariance, variance: graph.createDataView(copyBuffer, {format: 'float32', length: 2})},
    'output.areaVariance.variance buffer usage must include Buffer.STORAGE'
  );
  expect(
    () =>
      new GPUProbabilisticGeometry({
        ...props,
        output: {
          ...props.output,
          areaVariance: {...areaVariance, signedArea: props.output.probability}
        }
      })
  ).toThrow(/test-area.*output\.areaVariance\.signedArea/);
});

it('snapshots the opt-in views and factor rank and declares cooperative projected sums', () => {
  const {graph, view, props, areaVariance, predicate} = createFixture();
  const originalVariance = areaVariance.variance;
  const originalUnresolvedCount = areaVariance.status.unresolvedCount;
  const contributor = new GPUProbabilisticGeometry(props);
  areaVariance.variance = view('float32', 1);
  areaVariance.status.unresolvedCount = view('uint32', 2);
  predicate.vertexUncertainty.factorCount = 16;

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const area = nodes.find(node => node.id === 'test-area-area-variance');
  expect(area).toBeDefined();
  const areaSource = [...sources.values()].find(source => source.includes('fn getAreaPosition'));
  expect(areaSource).toContain('@workgroup_size(32)');
  expect(areaSource).toContain('vertexRow * 2u + factorIndex');
  expect(areaSource).toContain('addAreaEdge(&area, current, following)');
  expect(areaSource).toContain('mergeAreaSignedSum(&area, areaPartials[lane + stride])');
  expect(areaSource).toContain('!probabilityPointsCoincide(loading, firstLoading)');
  expect(areaSource).toContain('addExactFloat32Product(sum, coordinates[term], loadings[term]');
  expect(areaSource).toContain('workgroupBarrier();');
  expect(areaSource).toContain('squareAreaProjection(roundAreaSignedSum(&sum, true))');
  expect(areaSource).not.toContain('CounterRandomKey');
  const boundViews = (suffix: string) =>
    nodes
      .find(node => node.id === `test-area-${suffix}`)
      ?.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : []));
  expect(boundViews('publish-area-variance')).toContain(originalVariance);
  expect(boundViews('area-variance-status')).toContain(originalUnresolvedCount);
});

it('declares only scalar status writes for an empty batch', () => {
  const {graph, props} = createFixture(0);
  const contributor = new GPUProbabilisticGeometry(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(1);
  expect(contributor.estimatedCommandNodeCount).toBe(1);
  const source = [...getParsedKernelSources(nodes).values()].join('\n');
  expect(source).toContain('areaApproximation[areaApproximationOffset] = 0u;');
  expect(source).toContain('areaUnresolvedCount[areaUnresolvedCountOffset] = 0u;');
});
