// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUContiguityWeights,
  GPULocalPermutationTest,
  GPUMultivariateLocalGearyPermutationTest,
  GPUQuantileLISA
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {expect, test, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../analysis/src/testing/gpu-contributor-test-utils';
import {addKeplerPointBivariateLocalMoran} from '../src/analysis/point-bivariate-local-moran';
import {addKeplerPointMultivariateLocalGeary} from '../src/analysis/point-multivariate-local-geary';
import {addKeplerPolygonQuantileLISA} from '../src/analysis/polygon-quantile-lisa';
import {
  addKeplerPolygonWeights,
  type KeplerPolygonWeightsBinding
} from '../src/analysis/polygon-weights';
import {addKeplerPointLocalMoran} from '../src/analysis/point-local-moran';
import {addKeplerPointQuantileLISA} from '../src/analysis/point-quantile-lisa';
import {getKeplerPointWeightSpatialContext} from '../src/analysis/point-weight-coordinates';
import type {KeplerPointWeightsBinding} from '../src/analysis/point-weights';
import {addKeplerAnalysisRecipe} from '../src/analysis/recipe-bindings';
import {
  restoreKeplerAnalysisRecipe,
  serializeKeplerAnalysisRecipe,
  type KeplerAnalysisRecipe
} from '../src/recipes/analysis-recipe';
import {
  addWeightedQuantileLISA,
  type WeightedQuantileLISAProps
} from '../src/analysis/weighted-quantile-lisa';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `quantile-overlap-${serial++}`, format, length);
  const source = {datasetId: 'quantile-overlap', revision: 1};
  const resources = {
    offsets: view('uint32', 4),
    neighbors: view('uint32', 3),
    weights: view('float32', 3)
  };
  const props: WeightedQuantileLISAProps = {
    source,
    population: 'all',
    values: view('float32', 3),
    mask: view('uint32', 3),
    settings: {
      quantileCount: 2,
      selectedQuantile: 2,
      permutationCount: 9,
      seed: 1,
      significanceLevel: 0.05,
      multipleTesting: 'none',
      islands: 'exclude',
      quantileMethod: 'type-5',
      alternative: 'greater'
    },
    topology: {
      source,
      mask: view('uint32', 3),
      maximumNeighbors: 1,
      status: {
        overflow: view('uint32', 1),
        requiredCount: view('uint32', 1),
        invalidCount: view('uint32', 1)
      },
      weights: {
        ...resources,
        information: {rowCount: 3, transform: 'binary', hasSelfWeights: false, symmetric: false}
      }
    }
  };
  const weightsSettings = {
    kind: 'knn',
    longitudeColumn: 'longitude',
    latitudeColumn: 'latitude',
    k: 1,
    coordinateSpace: 'longitude-latitude',
    metric: 'great-circle',
    units: 'meters'
  } as const;
  const pointWeights: KeplerPointWeightsBinding = {
    source,
    settings: weightsSettings,
    coordinateMask: props.topology.mask,
    status: props.topology.status,
    weights: {
      ...resources,
      spatialContext: getKeplerPointWeightSpatialContext(weightsSettings),
      information: {
        rowCount: 3,
        transform: 'binary',
        hasSelfWeights: false,
        symmetric: false,
        provenance: {source: 'GPUNeighborSearch', criterion: 'knn', neighborCount: 1}
      }
    }
  };
  return {device, graph, props, pointWeights, view};
}

test('Quantile LISA rejects overlapping diagnostic destinations before adding graph work', () => {
  const {device, graph, props, view} = makeFixture();
  const add = vi.spyOn(graph, 'add');
  const sharedDiagnostic = view('uint32', 1);
  try {
    expect(() =>
      addWeightedQuantileLISA(graph, {
        ...props,
        outputs: {status: {weightsOverflow: sharedDiagnostic, candidateOverflow: sharedDiagnostic}}
      })
    ).toThrow(/status\.weightsOverflow.*status\.candidateOverflow.*must not overlap/);
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

test('Quantile LISA captures the caller destination once and preserves the read-only overflow alias', () => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const first = view('uint32', 1);
  const second = view('uint32', 1);
  const getIneligibleCount = vi.fn().mockReturnValueOnce(first).mockReturnValue(second);
  const result = addKeplerPointQuantileLISA(graph, {
    ...props,
    pointWeights,
    outputs: {
      status: Object.create({
        get ineligibleCount() {
          return getIneligibleCount();
        },
        weightsOverflow: pointWeights.status.overflow
      })
    }
  });
  try {
    expect(getIneligibleCount).toHaveBeenCalledTimes(1);
    expect(result.status.ineligibleCount).toBe(first);
    expect(result.status.weightsOverflow).toBe(pointWeights.status.overflow);
  } finally {
    result.destroyParameters();
    device.destroy();
  }
});

test('point Quantile LISA captures an inherited weights certificate before wiring inference', () => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const certificate = view('uint32', 1);
  const candidateOverflow = view('uint32', 1);
  const readCertificate = vi.fn(() => certificate);
  const readStatus = vi.fn(() =>
    Object.create({
      candidateOverflow,
      get complete() {
        return readCertificate();
      }
    })
  );
  Object.defineProperty(pointWeights.weights, 'status', {get: readStatus});
  const result = addKeplerPointQuantileLISA(graph, {...props, pointWeights});
  try {
    expect(readStatus).toHaveBeenCalledTimes(1);
    expect(readCertificate).toHaveBeenCalledTimes(1);
    expect(result.pointWeights.weights.status?.complete).toBe(certificate);
    expect(result.status.stages.find(({stage}) => stage === 'weights')?.status).toMatchObject({
      candidateOverflow,
      complete: certificate
    });
  } finally {
    result.destroyParameters();
    device.destroy();
  }
});

test('Quantile LISA rejects an exclusion-count destination overlapping a borrowed required count', () => {
  const {device, graph, props, pointWeights} = makeFixture();
  const add = vi.spyOn(graph, 'add');
  try {
    expect(() =>
      addKeplerPointQuantileLISA(graph, {
        ...props,
        pointWeights,
        outputs: {status: {ineligibleCount: pointWeights.status.requiredCount}}
      })
    ).toThrow(/ineligibleCount.*requiredCount/);
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

const analyticSettings = {
  minimumNeighbors: 1,
  islands: 'exclude',
  multipleTesting: 'none',
  significanceLevel: 0.05,
  quadrantGating: 'analytic'
} as const;

test('analytic point Local Moran rejects disagreeing overlapping status fields', () => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const otherOverflow = view('uint32', 1);
  const readOverflow = vi.fn(() => otherOverflow);
  Object.defineProperty(pointWeights.weights, 'status', {
    value: Object.defineProperty({}, 'overflow', {get: readOverflow})
  });
  try {
    expect(() =>
      addKeplerPointLocalMoran(graph, {
        ...props,
        settings: analyticSettings,
        pointWeights
      })
    ).toThrow(/weights.status.overflow.*must share the same view/);
    expect(readOverflow).toHaveBeenCalledTimes(1);
  } finally {
    device.destroy();
  }
});

test('Local Moran rejects an invalid-count destination overlapping a borrowed required count', () => {
  const {device, graph, props, pointWeights} = makeFixture();
  const add = vi.spyOn(graph, 'add');
  try {
    expect(() =>
      addKeplerPointLocalMoran(graph, {
        ...props,
        settings: analyticSettings,
        pointWeights,
        outputs: {status: {invalidCount: pointWeights.status.requiredCount}}
      })
    ).toThrow(/invalidCount.*requiredCount/);
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

test.each([
  'root',
  'child'
] as const)('serialized Quantile LISA admits a %s certificate and checks its graph', placement => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const certificate = view('uint32', 1);
  const foreignGraph = new GPUCommandGraph(device);
  const foreignCertificate = createTransientView(foreignGraph, 'foreign', 'uint32', 1);
  const recipe = restoreKeplerAnalysisRecipe(
    serializeKeplerAnalysisRecipe({
      schemaVersion: 1,
      algorithmVersion: 1,
      id: 'serialized-quantile',
      source: props.source,
      population: 'all',
      backendPolicy: 'require-gpu',
      operation: {
        kind: 'quantile-lisa-points',
        column: 'reading',
        weights: pointWeights.settings,
        ...props.settings
      }
    }),
    {resolveDatasetRevision: () => props.source.revision}
  );
  const packedWeights = pointWeights.weights;
  if ('chunks' in packedWeights) throw new Error('Expected a packed fixture');
  const makeBindings = (status: typeof packedWeights.status) => ({
    source: props.source,
    columns: {reading: props.values},
    pointWeights: {
      ...pointWeights,
      weights:
        placement === 'root'
          ? {...packedWeights, status}
          : {
              rowCount: 3,
              spatialContext: packedWeights.spatialContext,
              information: {...packedWeights.information!, hasSelfWeights: true},
              chunks: [{rowStart: 0, rowCount: 3, weights: {...packedWeights, status}}]
            }
    }
  });
  const readCertificate = vi.fn(() => certificate);
  try {
    expect(() =>
      addKeplerAnalysisRecipe(graph, recipe, makeBindings({complete: foreignCertificate}))
    ).toThrow('Point weights must be imported into the consumer graph');
    const bindings = makeBindings(Object.defineProperty({}, 'complete', {get: readCertificate}));
    const add = vi.spyOn(graph, 'add');
    const ineligibleCount = view('uint32', 1);
    const readOutputsStatus = vi.fn(() => ({ineligibleCount}));
    const result = addKeplerAnalysisRecipe(graph, recipe, {
      ...bindings,
      outputs: {quantileLisa: Object.defineProperty({}, 'status', {get: readOutputsStatus})}
    });
    try {
      if (
        !('pointWeights' in result) ||
        !('operation' in result) ||
        result.operation !== 'quantile-lisa'
      )
        throw new Error('Expected a Quantile LISA result');
      const weights = result.pointWeights?.weights;
      const status =
        weights && ('chunks' in weights ? weights.chunks[0].weights.status : weights.status);
      expect(status?.complete).toBe(certificate);
      expect(readCertificate).toHaveBeenCalledTimes(1);
      expect(readOutputsStatus).toHaveBeenCalledTimes(1);
      expect(result.status.ineligibleCount).toBe(ineligibleCount);
      const contributor = add.mock.calls
        .map(([node]) => node)
        .find(node => node instanceof GPUQuantileLISA);
      const wiredWeights = contributor?.props.weights;
      const wiredStatus =
        wiredWeights &&
        ('chunks' in wiredWeights ? wiredWeights.chunks[0].weights.status : wiredWeights.status);
      expect(wiredStatus?.complete).toBe(certificate);
      expect(contributor?.props.output.status?.ineligibleCount).toBe(ineligibleCount);
    } finally {
      result.destroyParameters();
    }
  } finally {
    device.destroy();
  }
});

function restoreRecipe(
  source: KeplerAnalysisRecipe['source'],
  operation: KeplerAnalysisRecipe['operation']
) {
  return restoreKeplerAnalysisRecipe(
    serializeKeplerAnalysisRecipe({
      schemaVersion: 1,
      algorithmVersion: 1,
      id: 'saved-analysis',
      source,
      population: 'all',
      backendPolicy: 'require-gpu',
      operation
    }),
    {resolveDatasetRevision: () => source.revision}
  );
}

test.each([
  'root',
  'child'
] as const)('saved point diagnostic copies protect the borrowed %s certificate before adding any copy', placement => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const certificate = view('uint32', 1);
  const packedWeights = pointWeights.weights;
  if ('chunks' in packedWeights) throw new Error('Expected a packed fixture');
  const readCertificate = vi.fn(() => certificate);
  const status = Object.defineProperty({}, 'complete', {get: readCertificate});
  pointWeights.weights =
    placement === 'root'
      ? {...packedWeights, status}
      : {
          rowCount: 3,
          spatialContext: packedWeights.spatialContext,
          information: {...packedWeights.information!, hasSelfWeights: true},
          chunks: [{rowStart: 0, rowCount: 3, weights: {...packedWeights, status}}]
        };
  const recipe = restoreRecipe(props.source, {
    kind: 'quantile-lisa-points',
    column: 'reading',
    weights: pointWeights.settings,
    ...props.settings
  });
  const add = vi.spyOn(graph, 'add');
  const bindings = {source: props.source, columns: {reading: props.values}, pointWeights};
  try {
    expect(() =>
      addKeplerAnalysisRecipe(graph, recipe, {
        ...bindings,
        outputs: {
          pointWeights: {
            ...pointWeights.status,
            overflow: view('uint32', 1),
            requiredCount: certificate
          }
        }
      })
    ).toThrow(/requiredCount.*complete|complete.*requiredCount/);
    expect(readCertificate).toHaveBeenCalledTimes(1);
    expect(add).not.toHaveBeenCalled();
    const result = addKeplerAnalysisRecipe(graph, recipe, {
      ...bindings,
      outputs: {pointWeights: pointWeights.status}
    });
    try {
      expect(add.mock.calls.some(([node]) => 'id' in node && /point-.*-copy/.test(node.id))).toBe(
        false
      );
    } finally {
      result.destroyParameters();
    }
  } finally {
    device.destroy();
  }
});

test.each([
  'direct',
  'saved'
] as const)('%s polygon Quantile LISA wires the first candidate flag and the root certificate', route => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const weights = pointWeights.weights;
  if ('chunks' in weights) throw new Error('Expected a packed fixture');
  const certificate = view('uint32', 1);
  const firstCandidate = view('uint32', 1);
  const readCandidate = vi
    .fn()
    .mockReturnValueOnce(firstCandidate)
    .mockReturnValue(view('uint32', 1));
  const readCertificate = vi.fn(() => certificate);
  const polygonWeights: KeplerPolygonWeightsBinding = {
    source: props.source,
    settings: {
      kind: 'contiguity',
      geometryColumn: 'geometry',
      criterion: 'queen',
      equality: 'exact-source-xy',
      neighborCapacity: 3,
      pairCapacity: 4
    },
    geometryMask: pointWeights.coordinateMask,
    status: {
      ...pointWeights.status,
      get candidateOverflow() {
        return readCandidate();
      }
    },
    weights: {
      offsets: weights.offsets,
      neighbors: weights.neighbors,
      weights: weights.weights,
      status: Object.create({
        get complete() {
          return readCertificate();
        }
      }),
      information: {
        rowCount: 3,
        transform: 'binary',
        symmetric: true,
        hasSelfWeights: false,
        provenance: {source: 'GPUContiguityWeights', criterion: 'queen'}
      }
    }
  };
  const add = vi.spyOn(graph, 'add');
  const result =
    route === 'direct'
      ? addKeplerPolygonQuantileLISA(graph, {...props, polygonWeights})
      : addKeplerAnalysisRecipe(
          graph,
          restoreRecipe(props.source, {
            kind: 'quantile-lisa-polygons',
            column: 'reading',
            weights: polygonWeights.settings,
            ...props.settings
          }),
          {source: props.source, columns: {reading: props.values}, polygonWeights}
        );
  try {
    const contributor = add.mock.calls
      .map(([node]) => node)
      .find(node => node instanceof GPUQuantileLISA);
    expect(contributor?.props.weights.status).toMatchObject({
      complete: certificate,
      candidateOverflow: firstCandidate
    });
    expect(readCandidate).toHaveBeenCalledTimes(1);
    expect(readCertificate).toHaveBeenCalledTimes(1);
  } finally {
    result.destroyParameters();
    device.destroy();
  }
});

test('the polygon weights producer validates and writes the same borrowed candidate destination', () => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const candidateOverflow = view('uint32', 1);
  const readCandidate = vi
    .fn()
    .mockReturnValueOnce(candidateOverflow)
    .mockReturnValue(view('uint32', 1));
  const add = vi.spyOn(graph, 'add');
  try {
    const result = addKeplerPolygonWeights(graph, {
      source: props.source,
      settings: {
        kind: 'contiguity',
        geometryColumn: 'geometry',
        criterion: 'queen',
        equality: 'exact-source-xy',
        neighborCapacity: 3,
        pairCapacity: 4
      },
      polygons: {
        kind: 'polygons',
        positions: createTransientView(graph, 'polygon-tokens', 'float32x2', 6),
        featureOffsets: view('uint32', 4),
        polygonOffsets: view('uint32', 3),
        ringOffsets: view('uint32', 3)
      },
      geometryMask: pointWeights.coordinateMask,
      status: {
        ...pointWeights.status,
        get candidateOverflow() {
          return readCandidate();
        }
      }
    });
    const contributor = add.mock.calls
      .map(([node]) => node)
      .find(node => node instanceof GPUContiguityWeights);
    expect(result.status.candidateOverflow).toBe(candidateOverflow);
    expect(contributor?.props.output.status.candidateOverflow).toBe(candidateOverflow);
    expect(readCandidate).toHaveBeenCalledTimes(1);
  } finally {
    device.destroy();
  }
});

test.each([
  'bivariate Moran',
  'multivariate Geary'
] as const)('direct %s snapshots inherited point loss evidence before recording inference', operation => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const complete = view('uint32', 1);
  const candidateOverflow = view('uint32', 1);
  const readCertificate = vi.fn(() => complete);
  const readStatus = vi.fn(() =>
    Object.create({
      candidateOverflow,
      get complete() {
        return readCertificate();
      }
    })
  );
  Object.defineProperty(pointWeights.weights, 'status', {get: readStatus});
  const otherValues = view('float32', 3);
  const add = vi.spyOn(graph, 'add');
  try {
    const result =
      operation === 'bivariate Moran'
        ? addKeplerPointBivariateLocalMoran(graph, {
            ...props,
            pointWeights,
            secondValues: otherValues
          })
        : addKeplerPointMultivariateLocalGeary(graph, {
            ...props,
            pointWeights,
            variables: [props.values, otherValues],
            settings: {...props.settings, tail: 'equal-tail', correction: 'none'}
          });
    try {
      const contributor = add.mock.calls
        .map(([node]) => node)
        .find(
          node =>
            node instanceof GPULocalPermutationTest ||
            node instanceof GPUMultivariateLocalGearyPermutationTest
        );
      expect(contributor?.props.weights.status).toMatchObject({complete, candidateOverflow});
      expect(readStatus).toHaveBeenCalledTimes(1);
      expect(readCertificate).toHaveBeenCalledTimes(1);
    } finally {
      if ('destroyParameters' in result) result.destroyParameters();
    }
  } finally {
    device.destroy();
  }
});

test.each([
  'coordinateMask',
  'offsets'
] as const)('Quantile LISA protects the first word of borrowed %s from adapter writes', input => {
  const {device, graph, props, pointWeights} = makeFixture();
  const weights = pointWeights.weights;
  if ('chunks' in weights) throw new Error('Expected a packed fixture');
  const borrowed = input === 'coordinateMask' ? pointWeights.coordinateMask : weights.offsets;
  const destination = graph.createDataView(borrowed.buffer, {format: 'uint32', length: 1});
  const add = vi.spyOn(graph, 'add');
  try {
    expect(() =>
      addKeplerPointQuantileLISA(graph, {
        ...props,
        pointWeights,
        outputs: {
          status:
            input === 'coordinateMask'
              ? {ineligibleCount: destination}
              : {weightsRequiredCount: destination}
        }
      })
    ).toThrow(input === 'coordinateMask' ? /topology\.mask/ : /weights\.offsets/);
    expect(add).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

test('saved Quantile LISA uses the first outputs object and captures its primary fallback once', () => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const first = view('float32', 3);
  const second = view('float32', 3);
  const readValues = vi.fn().mockReturnValueOnce(first).mockReturnValue(second);
  const readOutputs = vi
    .fn()
    .mockReturnValueOnce(
      Object.create({
        get values() {
          return readValues();
        }
      })
    )
    .mockReturnValue({values: second});
  const result = addKeplerAnalysisRecipe(
    graph,
    restoreRecipe(props.source, {
      kind: 'quantile-lisa-points',
      column: 'reading',
      weights: pointWeights.settings,
      ...props.settings
    }),
    {
      source: props.source,
      columns: {reading: props.values},
      pointWeights,
      get outputs() {
        return readOutputs();
      }
    }
  );
  try {
    if (!('operation' in result) || result.operation !== 'quantile-lisa')
      throw new Error('Expected Quantile LISA');
    expect(result.outputs.pseudoPValues).toBe(first);
    expect(readOutputs).toHaveBeenCalledTimes(1);
    expect(readValues).toHaveBeenCalledTimes(1);
  } finally {
    result.destroyParameters();
    device.destroy();
  }
});

test('saved Local Moran preserves inherited output status and the first explicit primary output', () => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const invalidCount = view('uint32', 1);
  const first = view('float32', 3);
  const readStatus = vi.fn(() => Object.create({invalidCount}));
  const readLocalI = vi.fn().mockReturnValueOnce(first).mockReturnValue(view('float32', 3));
  const {quadrantGating, ...settings} = analyticSettings;
  const result = addKeplerAnalysisRecipe(
    graph,
    restoreRecipe(props.source, {
      kind: 'local-moran-points',
      column: 'reading',
      weights: pointWeights.settings,
      inference: 'analytic-conditional-normal-two-sided',
      ...settings
    }),
    {
      source: props.source,
      columns: {reading: props.values},
      pointWeights,
      outputs: {
        localMoran: Object.create({
          get status() {
            return readStatus();
          },
          get localI() {
            return readLocalI();
          }
        })
      }
    }
  );
  try {
    if (!('operation' in result) || result.operation !== 'local-moran')
      throw new Error('Expected Local Moran');
    expect(result.outputs.localI).toBe(first);
    expect(result.status.invalidCount).toBe(invalidCount);
    expect(readLocalI).toHaveBeenCalledTimes(1);
    expect(readStatus).toHaveBeenCalledTimes(1);
  } finally {
    result.destroyParameters();
    device.destroy();
  }
});

test.each([
  'root',
  'child'
] as const)('saved permutation Local Moran wires a %s certificate and analytic Local Moran rejects it', placement => {
  const {device, graph, props, pointWeights, view} = makeFixture();
  const complete = view('uint32', 1);
  const readCertificate = vi.fn(() => complete);
  const status = Object.defineProperty({}, 'complete', {get: readCertificate});
  const weights = pointWeights.weights;
  if ('chunks' in weights) throw new Error('Expected a packed fixture');
  pointWeights.weights =
    placement === 'root'
      ? {...weights, status}
      : {
          rowCount: 3,
          spatialContext: weights.spatialContext,
          information: {...weights.information!, hasSelfWeights: true},
          chunks: [{rowStart: 0, rowCount: 3, weights: {...weights, status}}]
        };
  const {quadrantGating, ...settings} = analyticSettings;
  const operation = {
    kind: 'local-moran-points',
    column: 'reading',
    weights: pointWeights.settings,
    ...settings
  } as const;
  const bindings = {source: props.source, columns: {reading: props.values}, pointWeights};
  const add = vi.spyOn(graph, 'add');
  try {
    expect(() =>
      addKeplerAnalysisRecipe(
        graph,
        restoreRecipe(props.source, {
          ...operation,
          inference: 'analytic-conditional-normal-two-sided'
        }),
        bindings
      )
    ).toThrow(/requires a completeness-aware consumer/);
    expect(add).not.toHaveBeenCalled();
    expect(readCertificate).toHaveBeenCalledTimes(1);
    readCertificate.mockClear();
    const result = addKeplerAnalysisRecipe(
      graph,
      restoreRecipe(props.source, {
        ...operation,
        inference: 'permutation-conditional-two-sided',
        seed: 1,
        permutationCount: 9
      }),
      bindings
    );
    try {
      const contributor = add.mock.calls
        .map(([node]) => node)
        .find(node => node instanceof GPULocalPermutationTest);
      const wired = contributor?.props.weights;
      expect(
        wired && ('chunks' in wired ? wired.chunks[0].weights.status : wired.status)?.complete
      ).toBe(complete);
      expect(readCertificate).toHaveBeenCalledTimes(1);
    } finally {
      result.destroyParameters();
    }
  } finally {
    device.destroy();
  }
});
