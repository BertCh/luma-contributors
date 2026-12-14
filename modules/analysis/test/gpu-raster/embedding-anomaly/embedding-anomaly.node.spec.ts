// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPURasterEmbeddingAnomaly,
  getGPURasterEmbeddingAnomalyParameterValues,
  type GPURasterEmbeddingAnomalyProps
} from '../../../src/raster-analysis/embedding-anomaly/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  recordShaderModules,
  type RecordedShaderModule
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createVectorView} from '../../utils/gpu-contributor-test-utils';
import {
  getDistantBandReferenceFixture,
  getMahalanobisReference,
  getNearestLabelReference,
  getSingularSchurReferenceFixture,
  getWideEuclideanReferenceFixture,
  NON_POSITIVE_DEFINITE_COVARIANCES
} from './embedding-anomaly-reference';

it('checks the float64 inverse against correlated, singular, regularized and distant-band analytic distances', () => {
  // C^-1 = [[3, -2],[-2,4]] / 8. At delta [2, 1], d² = (12 - 8 + 4)/8.
  expect(getMahalanobisReference([1, 1, 3, 2], [1, 1], [4, 2, 2, 3])).toEqual({
    distance: [0, 1],
    modelValidity: 1,
    notPositiveDefinite: 0
  });
  expect(getMahalanobisReference([2, 0], [0, 0], [1, 1, 1, 1])).toEqual({
    distance: [NaN],
    modelValidity: 0,
    notPositiveDefinite: 1
  });
  const regularized = getMahalanobisReference([2, 0], [0, 0], [1, 1, 1, 1], 1);
  expect(regularized.distance[0]).toBeCloseTo(Math.sqrt(8 / 3), 12);
  expect(regularized.modelValidity).toBe(1);
  expect(regularized.notPositiveDefinite).toBe(0);
  const {vectors, mean, covariance} = getDistantBandReferenceFixture();
  const distantBands = getMahalanobisReference(vectors, mean, covariance);
  // The 3x3 active submatrix times [2/3, 1/3, 2/3] is [2, 2, 2].
  expect(distantBands.distance[0]).toBe(0);
  expect(distantBands.distance[1]).toBeCloseTo(Math.sqrt(10 / 3), 12);
});

it('distinguishes exact singularity from a small positive pivot and checks the extreme-range references', () => {
  const singular = getSingularSchurReferenceFixture();
  expect(getMahalanobisReference(singular.vectors, singular.mean, singular.covariance)).toEqual({
    distance: [NaN, NaN],
    modelValidity: 0,
    notPositiveDefinite: 1
  });
  expect(getMahalanobisReference([0, 1], [0, 0], [1, 1, 1, 1 + 2 ** -22])).toEqual({
    distance: [2048],
    modelValidity: 1,
    notPositiveDefinite: 0
  });
  expect(getMahalanobisReference([2 ** 127], [-(2 ** 127)], [4]).distance).toEqual([2 ** 127]);
  expect(getMahalanobisReference([2 ** 64], [0], [2 ** 127], 2 ** 127).distance).toEqual([1]);
  expect(getNearestLabelReference([0], 1, [2 ** -79, 2 ** -80], 'euclidean')).toEqual({
    distance: [2 ** -80],
    nearestLabelIndex: [1]
  });
  expect(getNearestLabelReference([0], 1, [2 ** 70], 'euclidean')).toEqual({
    distance: [2 ** 70],
    nearestLabelIndex: [0]
  });
  expect(getNearestLabelReference([1, 0], 2, [1, 2 ** -28], 'cosine').distance).toEqual([2 ** -57]);
  expect(getNearestLabelReference([1, 0], 2, [1, 2 ** -28, 1, 0], 'cosine')).toEqual({
    distance: [0],
    nearestLabelIndex: [1]
  });
});

it.each(NON_POSITIVE_DEFINITE_COVARIANCES)('rejects $name in the float64 reference', ({
  covariance
}) => {
  expect(getMahalanobisReference([0, 1], [0, 0], covariance)).toEqual({
    distance: [NaN],
    modelValidity: 0,
    notPositiveDefinite: 1
  });
});

it('checks a sub-ULP ridge against the analytic inverse', () => {
  const ridge = 2 ** -25;
  const secondSchurPivot = (ridge * (2 + ridge)) / (1 + ridge);
  const expectedDistance = 1 / Math.sqrt(secondSchurPivot);
  expect(Math.fround(secondSchurPivot)).toBe(2 * ridge);
  expect(Math.fround(expectedDistance)).toBe(4096);
  const result = getMahalanobisReference([0, 1], [0, 0], [1, 1, 1, 1], ridge);
  expect(result.modelValidity).toBe(1);
  expect(result.notPositiveDefinite).toBe(0);
  expect(result.distance[0]).toBeCloseTo(expectedDistance, 10);
});

it('checks nearest-label ties, cosine zero vectors and missing values against hand-computed results', () => {
  const vectors = [1, 1, 0, 0, NaN, 0, 5, 5];
  const labels = [NaN, 0, 2, 0, 0, 2, 0, 0];
  expect(getNearestLabelReference(vectors, 2, labels, 'euclidean', [1, 1, 1, 0])).toEqual({
    distance: [Math.SQRT2, 0, NaN, NaN],
    nearestLabelIndex: [1, 3, 0xffffffff, 0xffffffff]
  });
  const cosine = getNearestLabelReference(vectors, 2, labels, 'cosine', [1, 1, 1, 0]);
  expect(cosine.nearestLabelIndex).toEqual([1, 3, 0xffffffff, 0xffffffff]);
  expect(cosine.distance[0]).toBeCloseTo(1 - Math.SQRT1_2, 12);
  expect(cosine.distance.slice(1)).toEqual([0, NaN, NaN]);
});

it('ranks the wide Euclidean fixture and preserves the lowest index for proportional cosine directions', () => {
  const {query, labels} = getWideEuclideanReferenceFixture();
  expect(Math.sqrt(1 + (query.length - 1) * 2 ** -24)).toBeGreaterThan(1 + 2 ** -16);
  expect(getNearestLabelReference(query, query.length, labels, 'euclidean')).toEqual({
    distance: [1 + 2 ** -16],
    nearestLabelIndex: [1]
  });
  expect(getNearestLabelReference([1, 1], 2, [3, 3, 1, 1], 'cosine')).toEqual({
    distance: [0],
    nearestLabelIndex: [0]
  });
});

it('checks the ridge parameter range and packs only its first word', () => {
  expect(getGPURasterEmbeddingAnomalyParameterValues()).toEqual(Float32Array.of(0));
  const destination = Float32Array.of(0, 17);
  expect(getGPURasterEmbeddingAnomalyParameterValues({ridgeLambda: 0.25}, destination)).toBe(
    destination
  );
  expect(destination).toEqual(Float32Array.of(0.25, 17));
  for (const ridgeLambda of [-1, Infinity, NaN, 1e100]) {
    expect(() => getGPURasterEmbeddingAnomalyParameterValues({ridgeLambda})).toThrow(
      /^raster-embedding-anomaly ridgeLambda must be a finite number in \[0, Infinity\]/
    );
  }
  expect(() =>
    getGPURasterEmbeddingAnomalyParameterValues({ridgeLambda: -Number.MIN_VALUE})
  ).toThrow(/^raster-embedding-anomaly ridgeLambda must be nonnegative before rounding/);
  expect(() => getGPURasterEmbeddingAnomalyParameterValues({}, new Float32Array(0))).toThrow(
    /^raster-embedding-anomaly parameter values must hold at least 1 float32 word/
  );
});

it('rejects malformed dimensions, model ports, output layouts and aliases at construction', () => {
  const {device, view} = createKernelAuditContext('anomaly-refusals');
  try {
    const model = {
      method: 'mahalanobis' as const,
      mean: view('float32', 2),
      covariance: view('float32', 4),
      parameters: view('float32', 1)
    };
    const status = {validity: view('uint32', 1), notPositiveDefinite: view('uint32', 1)};
    const output = {distance: view('float32', 2), validity: view('uint32', 2), status};
    const base = {pixelCount: 2, dimensions: 2, vectors: view('float32', 4), model, output};
    const labelModel = {
      method: 'nearest-label' as const,
      labelVectors: view('float32', 4),
      labelCount: 2
    };
    const labelOutput = {...output, status: undefined, nearestLabelIndex: view('uint32', 2)};
    const labelBase = {...base, model: labelModel, output: labelOutput};
    const cases: [GPURasterEmbeddingAnomalyProps, string][] = [
      [{...base, pixelCount: 0}, 'pixelCount must be an integer in [1, 4294967295]'],
      [{...base, dimensions: 129}, 'dimensions must be an integer in [1, 128]'],
      [{...labelBase, dimensions: 1025}, 'dimensions must be an integer in [1, 1024]'],
      [
        {...base, model: {...model, method: 'other' as 'mahalanobis'}},
        'model.method must be mahalanobis or nearest-label'
      ],
      [
        {...base, output: {...output, distance: view('float32', 1)}},
        'output.distance must have 2 rows'
      ],
      [
        {...base, output: {...output, validity: view('uint32', 1)}},
        'output.validity must have 2 rows'
      ],
      [
        {...base, vectors: view('float32', 3)},
        'vectors must hold pixelCount times dimensions entries'
      ],
      [
        {...base, mask: createVectorView('mask', 'uint32', [view('uint32', 1), view('uint32', 1)])},
        'mask must match vectors chunk topology'
      ],
      [
        {...base, output: {...output, pValue: view('float32', 1)}},
        'output.pValue chunk 0 must hold complete pixel records'
      ],
      [
        {...base, output: {...output, nearestLabelIndex: view('uint32', 2)}},
        'output.nearestLabelIndex requires nearest-label'
      ],
      [
        {...base, output: {...output, status: undefined}},
        'output.status is required for mahalanobis'
      ],
      [
        {...base, output: {...output, status: {...status, notPositiveDefinite: view('uint32', 2)}}},
        'output.status.notPositiveDefinite must have 1 rows'
      ],
      [{...base, model: {...model, mean: view('float32', 1)}}, 'model.mean must have 2 rows'],
      [
        {...base, model: {...model, covariance: view('float32', 3)}},
        'model.covariance must have 4 rows'
      ],
      [
        {
          ...base,
          model: {...model, covariance: view('uint32', 4) as unknown as GraphDataView<'float32'>}
        },
        'model.covariance must be packed, uint32-aligned float32 GPU data'
      ],
      [
        {...base, model: {...model, parameters: view('float32', 2)}},
        'model.parameters must have 1 rows'
      ],
      [
        {...base, output: {...output, distance: model.mean}},
        'output[0] chunk 0 logical byte ranges must not overlap'
      ],
      [{...labelBase, output}, 'output.pValue and output.status require mahalanobis'],
      [
        {...labelBase, output: {...labelOutput, nearestLabelIndex: undefined}},
        'output.nearestLabelIndex is required for nearest-label'
      ],
      [
        {...labelBase, model: {...labelModel, metric: 'dot' as 'cosine'}},
        'model.metric must be euclidean or cosine'
      ],
      [
        {...labelBase, model: {...labelModel, labelCount: 257}},
        'model.labelCount must be an integer in [1, 256]'
      ],
      [
        {...labelBase, model: {...labelModel, labelVectors: view('float32', 3)}},
        'model.labelVectors must have 4 rows'
      ]
    ];
    const unsupportedStatus = {...status, complete: view('uint32', 1)};
    cases.push([
      {...base, output: {...output, status: unsupportedStatus}},
      'output.status.complete has no writer'
    ]);
    for (const [props, message] of cases) {
      expect(() => new GPURasterEmbeddingAnomaly(props), message).toThrow(
        expect.objectContaining({
          message: expect.stringContaining(`raster-embedding-anomaly ${message}`)
        })
      );
    }
  } finally {
    device.destroy();
  }
});

it('declares one compensated factor and shares one scoring shader across unequal chunks at 128 dimensions', () => {
  const {device, graph, view} = createKernelAuditContext('anomaly-factor');
  try {
    const rows = <Format extends 'float32' | 'uint32'>(format: Format, components = 1) =>
      createVectorView(format, format, [view(format, components), view(format, 2 * components)]);
    const model = {
      method: 'mahalanobis' as const,
      mean: view('float32', 128),
      covariance: view('float32', 128 * 128),
      parameters: view('float32', 1)
    };
    const modelValidity = view('uint32', 1);
    const status = {validity: modelValidity, notPositiveDefinite: view('uint32', 1)};
    const props = {
      pixelCount: 3,
      dimensions: 128,
      vectors: rows('float32', 128),
      mask: rows('uint32'),
      model,
      output: {distance: rows('float32'), validity: rows('uint32'), pValue: rows('float32'), status}
    };
    const contributor = new GPURasterEmbeddingAnomaly(props);
    props.dimensions = 1;
    model.covariance = view('float32', 1);
    status.validity = view('uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.getCommandNodes(graph)).toBe(nodes);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.endsWith('-factor'))).toHaveLength(1);
    for (const [index, node] of nodes.filter(node => node.id.includes('-score-')).entries()) {
      expect(
        node.resources?.some(resource => 'buffer' in resource && resource.buffer === modelValidity)
      ).toBe(true);
      expect(node.id).toMatch(new RegExp(`-score-${index}$`));
    }
    const kernels: RecordedShaderModule[] = [];
    recordShaderModules([...nodes], module => kernels.push(module));
    const factor = kernels.find(kernel => kernel.nodeId.endsWith('-factor'))!.source;
    const scores = kernels.filter(kernel => kernel.nodeId.includes('-score-'));
    expect(factor).toContain('value = sub_fp64(value, mul_fp64(weighted, lower));');
    expect(factor).toContain('let lower = div_fp64(weighted, diagonal);');
    expect(factor).toContain('return sum_fp64(value, vec2f(getScaledCovariance(ridgeLambda,');
    expect(factor).toContain('fn fp64_div_fp64_normalized(');
    expect(factor).toContain('const DIMENSIONS = 128u');
    expect(scores).toHaveLength(2);
    expect(scores[0].source).toBe(scores[1].source);
    expect(scores[0].source).toContain(
      'getChiSquareSurvivalValue(squaredDistance, f32(DIMENSIONS))'
    );
    for (const {source, constants, declaredBindings, nodeId} of kernels) {
      expect(() => new WgslReflect(source)).not.toThrow();
      expect(auditWGSLModule(source, constants, declaredBindings), nodeId).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('refuses a seven-binding device before declaring factor scratch when Mahalanobis needs eight', () => {
  const context = createKernelAuditContext('anomaly-binding-limit');
  const {device, graph, view} = context;
  try {
    Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {value: 7});
    const contributor = new GPURasterEmbeddingAnomaly({
      pixelCount: 1,
      dimensions: 2,
      vectors: view('float32', 2),
      mask: view('uint32', 1),
      model: {method: 'mahalanobis', mean: view('float32', 2), covariance: view('float32', 4)},
      output: {
        distance: view('float32', 1),
        validity: view('uint32', 1),
        pValue: view('float32', 1),
        status: {validity: view('uint32', 1), notPositiveDefinite: view('uint32', 1)}
      }
    });
    const before = getAuditResourceCounts(context);
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^raster-embedding-anomaly kernel storage binding count must be an integer in \[1, 7\]/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    device.destroy();
  }
});

it.each([
  'mahalanobis',
  'nearest-label'
] as const)('does not bind an empty terminal chunk in %s', method => {
  const {device, graph, view} = createKernelAuditContext('anomaly-empty-chunk');
  try {
    const rows = <Format extends 'float32' | 'uint32'>(name: string, format: Format) => {
      const first = view(format, 1);
      expect(first.buffer.byteLength).toBe(4);
      const empty = graph.createDataView(first.buffer, {format, length: 0, byteOffset: 4});
      return createVectorView(name, format, [first, empty]);
    };
    const contributor = new GPURasterEmbeddingAnomaly({
      pixelCount: 1,
      dimensions: 1,
      vectors: rows('vectors', 'float32'),
      mask: rows('mask', 'uint32'),
      model:
        method === 'mahalanobis'
          ? {method, mean: view('float32', 1), covariance: view('float32', 1)}
          : {method, labelVectors: view('float32', 1), labelCount: 1},
      output: {
        distance: rows('distance', 'float32'),
        validity: rows('validity', 'uint32'),
        ...(method === 'mahalanobis'
          ? {status: {validity: view('uint32', 1), notPositiveDefinite: view('uint32', 1)}}
          : {nearestLabelIndex: rows('nearest-label', 'uint32')})
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.filter(node => node.id.includes('-score-'))).toHaveLength(1);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  } finally {
    device.destroy();
  }
});

it('accounts for all published nearest-label nodes when alignment headroom splits both sides', () => {
  const {device, graph, view} = createKernelAuditContext('anomaly-search');
  try {
    Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 512});
    const rowCount = 128; // 512 bytes fit one binding, but upstream reserves 255 bytes per tile.
    const contributor = new GPURasterEmbeddingAnomaly({
      pixelCount: rowCount,
      dimensions: 1,
      vectors: view('float32', rowCount),
      model: {
        method: 'nearest-label',
        labelCount: rowCount,
        labelVectors: view('float32', rowCount)
      },
      output: {
        distance: view('float32', rowCount),
        validity: view('uint32', rowCount),
        nearestLabelIndex: view('uint32', rowCount)
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.filter(node => node.id.includes('-search-dataset-'))).toHaveLength(4);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const kernels: RecordedShaderModule[] = [];
    recordShaderModules([...nodes], module => kernels.push(module));
    expect(kernels).toHaveLength(nodes.length - 1);
    for (const {source, constants, declaredBindings, nodeId} of kernels) {
      expect(() => new WgslReflect(source)).not.toThrow();
      expect(auditWGSLModule(source, constants, declaredBindings), nodeId).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('audits maximum-dimension cosine refinement with all optional pixel bindings', () => {
  const {device, graph, view} = createKernelAuditContext('anomaly-cosine');
  try {
    const contributor = new GPURasterEmbeddingAnomaly({
      pixelCount: 1,
      dimensions: 1024,
      vectors: view('float32', 1024),
      mask: view('uint32', 1),
      model: {
        method: 'nearest-label',
        metric: 'cosine',
        labelCount: 256,
        labelVectors: view('float32', 256 * 1024)
      },
      output: {
        distance: view('float32', 1),
        validity: view('uint32', 1),
        nearestLabelIndex: view('uint32', 1)
      }
    });
    const kernels: RecordedShaderModule[] = [];
    recordShaderModules([...contributor.getCommandNodes(graph)], module => kernels.push(module));
    const refinement = kernels.find(kernel => kernel.nodeId.includes('-score-'))!;
    expect(refinement.source).toContain('getDirectionComponent(labelValue, exampleNorm)');
    expect(refinement.source).toContain('const LABEL_COUNT = 256u');
    expect(refinement.source).toContain('const DIMENSIONS = 1024u');
    expect(() => new WgslReflect(refinement.source)).not.toThrow();
    expect(
      auditWGSLModule(refinement.source, refinement.constants, refinement.declaredBindings)
    ).toEqual([]);
  } finally {
    device.destroy();
  }
});
