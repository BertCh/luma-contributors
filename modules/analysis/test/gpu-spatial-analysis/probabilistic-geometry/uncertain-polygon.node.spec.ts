// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {afterAll, expect, it} from 'vitest';
import {
  GPUProbabilisticGeometry,
  type GPUProbabilisticGeometryProps,
  type GPUProbabilisticGeometryVertexUncertainty
} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/gpu-probabilistic-geometry';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {normalMass} from './probabilistic-geometry-oracle';
import {
  COVARIANCE_ERRORS,
  INDEPENDENT_ERRORS,
  RECTANGLE,
  sampleUncertainPolygon
} from './uncertain-polygon-oracle';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createFixture(fixtureDevice = device) {
  const graph = new GPUCommandGraph(fixtureDevice);
  let sequence = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32' | 'uint32x3'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `uncertain-polygon-${sequence++}`, format, length);
  const polygon = {
    geometryOffsets: view('uint32', 3),
    polygonOffsets: view('uint32', 2),
    ringOffsets: view('uint32', 2),
    positions: view('float32x2', 4)
  };
  const independent = {
    kind: 'independent',
    standardDeviation: view('float32x2', 4)
  } as const;
  const covariance = {
    kind: 'covariance-factor' as const,
    factorCount: 2,
    covarianceFactor: view('float32x2', 8)
  };
  const predicate = {
    kind: 'polygon' as const,
    sampleCount: 7,
    polygon,
    parameters: view('uint32', 2),
    vertexUncertainty: independent
  };
  const output = {
    probability: view('float32', 2),
    probabilityInterval: view('float32x2', 2),
    validity: view('uint32', 2),
    drawCounts: view('uint32x3', 3),
    status: {approximation: view('uint32', 1), unresolvedCount: view('uint32', 1)}
  };
  const props = {
    spatialContext: {coordinateSpace: 'planar', metric: 'native'},
    points: view('float32x2', 2),
    standardDeviation: view('float32', 2),
    output,
    predicate
  } satisfies GPUProbabilisticGeometryProps;
  return {graph, view, props, predicate, independent, covariance, output};
}

it('distinguishes independent endpoints, correlated endpoints and the exact rectangle', () => {
  const options = {
    point: [0.5, 0] as const,
    polygon: [[RECTANGLE]],
    sampleCount: 4096,
    seed: 23,
    scenario: 9
  };
  // At y = 0 the moving right edge is the average of its two endpoint abscissas.
  // Their independent jitters yield variance 1/2. With the factor, the signed loadings
  // cancel and the shared loading gives variance 1/16.
  const independent = sampleUncertainPolygon({...options, uncertainty: INDEPENDENT_ERRORS});
  const correlated = sampleUncertainPolygon({...options, uncertainty: COVARIANCE_ERRORS});
  expect(Math.abs(independent - normalMass(Math.SQRT1_2, Infinity))).toBeLessThan(0.04);
  expect(Math.abs(correlated - normalMass(2, Infinity))).toBeLessThan(0.02);
  expect(independent - correlated).toBeGreaterThan(0.15);
  const offMidpoint = sampleUncertainPolygon({
    ...options,
    point: [0.5, 2],
    uncertainty: COVARIANCE_ERRORS
  });
  const offMidpointScale = Math.hypot(0.5, 0.25);
  expect(Math.abs(offMidpoint - normalMass(0.5 / offMidpointScale, Infinity))).toBeLessThan(0.04);
  expect(offMidpoint - correlated).toBeGreaterThan(0.1);

  const fixed = {
    ...options,
    sampleCount: 3,
    uncertainty: {
      kind: 'independent',
      standardDeviation: [
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0]
      ]
    } as const
  };
  expect(sampleUncertainPolygon(fixed)).toBe(0);
  expect(sampleUncertainPolygon({...fixed, point: [-1, 0]})).toBe(1);
  expect(sampleUncertainPolygon({...fixed, point: [0, 0]})).toBe(1);
});

it('requires an explicit vertex error model and aligned packed input views', () => {
  const {view, props, predicate, independent, covariance} = createFixture();
  const reject = (vertexUncertainty: unknown, reason: string) =>
    expect(
      () =>
        new GPUProbabilisticGeometry({
          ...props,
          predicate: {
            ...predicate,
            vertexUncertainty: vertexUncertainty as GPUProbabilisticGeometryVertexUncertainty
          }
        })
    ).toThrow(`probabilistic-geometry predicate.vertexUncertainty${reason}`);

  reject(null, ' must be an independent or covariance-factor object');
  reject({kind: 'unknown'}, '.kind must be independent or covariance-factor');
  reject({kind: 'independent'}, '.standardDeviation must be one packed view');
  reject(
    {...independent, standardDeviation: view('float32', 4)},
    '.standardDeviation must be packed, uint32-aligned float32x2 GPU data'
  );
  reject(
    {...independent, standardDeviation: view('float32x2', 3)},
    '.standardDeviation must have 4 rows'
  );
  for (const factorCount of [0, 17, 1.5]) {
    reject({...covariance, factorCount}, '.factorCount must be an integer in [1, 16]');
  }
  reject({...covariance, covarianceFactor: undefined}, '.covarianceFactor must be one packed view');
  reject(
    {...covariance, covarianceFactor: view('uint32', 8)},
    '.covarianceFactor must be packed, uint32-aligned float32x2 GPU data'
  );
  reject(
    {...covariance, covarianceFactor: view('float32x2', 7)},
    '.covarianceFactor must have 8 rows'
  );
  expect(
    () =>
      new GPUProbabilisticGeometry({
        ...props,
        predicate: {...predicate, intersection: predicate.polygon}
      })
  ).toThrow(
    'probabilistic-geometry predicate.intersection must be omitted with predicate.vertexUncertainty'
  );
});

it('validates the diagnostic rows and their caller-owned storage', () => {
  const {graph, view, props, predicate, output} = createFixture();
  const reject = (drawCounts: unknown, message: string) =>
    expect(
      () =>
        new GPUProbabilisticGeometry({
          ...props,
          output: {...output, drawCounts: drawCounts as GraphDataView<'uint32x3'>}
        })
    ).toThrow(`probabilistic-geometry ${message}`);

  reject(undefined, 'output.drawCounts is required with predicate.vertexUncertainty');
  reject(view('uint32', 3), 'output.drawCounts must be packed, uint32-aligned uint32x3 GPU data');
  reject(view('uint32x3', 1), 'output.drawCounts must have at least 2 rows');
  const copyBuffer = graph.createTransientBuffer({
    id: 'draw-counts-without-storage',
    usage: Buffer.COPY_DST,
    byteLength: 24
  });
  reject(
    graph.createDataView(copyBuffer, {format: 'uint32x3', length: 2}),
    'output.drawCounts buffer usage must include Buffer.STORAGE'
  );
  reject(
    graph.createDataView(predicate.polygon.positions.buffer, {format: 'uint32x3', length: 2}),
    'outputs must not share buffers with inputs: output.drawCounts conflicts with predicate.polygon.positions'
  );
  expect(
    () =>
      new GPUProbabilisticGeometry({
        ...props,
        predicate: {...predicate, vertexUncertainty: undefined}
      })
  ).toThrow('probabilistic-geometry output.drawCounts requires predicate.vertexUncertainty');
});

it('snapshots covariance rank and views and declares bounded draw reductions', () => {
  const {graph, view, props, predicate, covariance, output} = createFixture();
  const originalFactor = covariance.covarianceFactor;
  const originalDrawCounts = output.drawCounts;
  const contributor = new GPUProbabilisticGeometry({
    ...props,
    predicate: {...predicate, vertexUncertainty: covariance}
  });
  covariance.factorCount = 99;
  covariance.covarianceFactor = view('float32x2', 1);
  output.drawCounts = view('uint32x3', 1);

  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = [...getParsedKernelSources(nodes).values()].join('\n');
  expect(sources).toContain('factorIndex < 2u');
  expect(sources).toContain('CounterRandomKey(seed, scenario, 0u, drawIndex, 4u + factorIndex)');
  expect(sources).toContain('let classifiedRow = drawIndex * 2u + pair;');
  expect(sources).toContain('let drawVertex = drawIndex * 4u + vertexRow;');
  expect(sources).toContain('let unresolvedCount = (diagnosticTotal >> 13u) & 8191u;');
  expect(sources).not.toMatch(/\blet diagnostic\b/);
  expect(sources).toContain('drawEdgeCertifiesContact(query');
  const boundViews = (suffix: string) =>
    nodes
      .find(node => node.id === `probabilistic-geometry-${suffix}`)
      ?.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : []));
  expect(boundViews('sample-polygon-vertices')).toContain(originalFactor);
  expect(boundViews('publish-vertex-draws')).toContain(originalDrawCounts);
});

it('preflights only bound vertex resources for pairs with no vertices', () => {
  const limitedDevice = createNullWebGPUDevice();
  Object.assign(limitedDevice.limits, {maxStorageBufferBindingSize: 512});
  try {
    const {graph, view, props, predicate} = createFixture(limitedDevice);
    const viewAtBufferEnd = () =>
      graph.createDataView(view('float32x2', 1).buffer, {
        format: 'float32x2',
        length: 0,
        byteOffset: 8
      });
    const polygon = {
      ...predicate.polygon,
      polygonOffsets: view('uint32', 1),
      ringOffsets: view('uint32', 1),
      positions: viewAtBufferEnd()
    };
    const unusedUncertainty = viewAtBufferEnd();
    const models: GPUProbabilisticGeometryVertexUncertainty[] = [
      {kind: 'independent', standardDeviation: unusedUncertainty},
      {kind: 'covariance-factor', factorCount: 16, covarianceFactor: unusedUncertainty}
    ];
    for (const vertexUncertainty of models) {
      const contributor = new GPUProbabilisticGeometry({
        ...props,
        id: `empty-${vertexUncertainty.kind}`,
        predicate: {...predicate, polygon, sampleCount: 16, vertexUncertainty}
      });
      const nodeIds = contributor.getCommandNodes(graph).map(node => node.id);
      expect(nodeIds.some(id => id.endsWith('-publish-vertex-draws'))).toBe(true);
      expect(nodeIds.some(id => id.endsWith('-sample-polygon-vertices'))).toBe(false);
      expect(nodeIds.some(id => id.endsWith('-sample-covariance-normals'))).toBe(false);
    }
  } finally {
    limitedDevice.destroy();
  }
});

it('preflights the added covariance normal scratch before declaring nodes', () => {
  const limitedDevice = createNullWebGPUDevice();
  Object.assign(limitedDevice.limits, {maxStorageBufferBindingSize: 1024});
  try {
    const {graph, view, props, predicate, covariance} = createFixture(limitedDevice);
    const contributor = new GPUProbabilisticGeometry({
      ...props,
      predicate: {
        ...predicate,
        sampleCount: 31,
        vertexUncertainty: {...covariance, factorCount: 16, covarianceFactor: view('float32x2', 64)}
      }
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'probabilistic-geometry polygon draw scratch needs 1984 bytes in one binding (limit 1024)'
    );
  } finally {
    limitedDevice.destroy();
  }
});
