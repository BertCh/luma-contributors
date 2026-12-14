// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  GPUColumnCorrelation,
  type GPUColumnCorrelationProps
} from '../../../src/dataframe-analysis/column-components/gpu-column-correlation';
import {
  GPUColumnPCA,
  type GPUColumnPCAProps
} from '../../../src/dataframe-analysis/column-components/gpu-column-pca';
import {
  computeCompleteCaseCovariance,
  computePairwiseCorrelation,
  NUMPY_REFERENCE,
  NUMPY_SCENE,
  PAIRWISE_SCENE,
  REPEATED_SCENE,
  sumLoadingOuterProducts
} from './column-components-oracle';

function withFixture(
  check: (
    pca: GPUColumnPCAProps,
    correlation: GPUColumnCorrelationProps,
    graph: GPUCommandGraph,
    view: <Format extends 'float32' | 'uint32' | 'float32x2'>(
      format: Format,
      length: number
    ) => GraphDataView<Format>
  ) => void,
  rowCount = 3
): void {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let serial = 0;
    const view = <Format extends 'float32' | 'uint32' | 'float32x2'>(
      format: Format,
      length: number
    ) => createTransientView(graph, `view-${serial++}`, format, length);
    const values = view('float32', rowCount * 3);
    const mask = view('uint32', rowCount * 3);
    const pca: GPUColumnPCAProps = {
      id: 'test-pca',
      values,
      mask,
      columnCount: 3,
      componentCount: 2,
      output: {
        covariance: view('float32', 9),
        mean: view('float32', 3),
        eigenvalues: view('float32', 2),
        loadings: view('float32', 6),
        explainedVarianceRatio: view('float32', 2),
        scores: view('float32x2', rowCount),
        validity: view('uint32', rowCount),
        sourceRows: view('uint32', rowCount),
        validCount: view('uint32', 1),
        status: {
          validity: view('uint32', 1),
          complete: view('uint32', 1),
          converged: view('uint32', 1),
          iterationLimitReached: view('uint32', 1),
          iterationCount: view('uint32', 1)
        }
      }
    };
    check(
      pca,
      {
        id: 'test-pearson',
        values,
        mask,
        columnCount: 3,
        output: {
          correlation: view('float32', 9),
          pairCounts: view('uint32', 9),
          validity: view('uint32', 9)
        }
      },
      graph,
      view
    );
  } finally {
    device.destroy();
  }
}

it('rejects invalid shared shapes and names the input and limit', () => {
  withFixture((pca, correlation, graph, view) => {
    expect(() => new GPUColumnCorrelation({...correlation, columnCount: 0})).toThrow(
      /^test-pearson columnCount must be an integer in \[1, 16\]/
    );
    expect(() => new GPUColumnPCA({...pca, columnCount: 17})).toThrow(
      /^test-pca columnCount must be an integer in \[1, 16\]/
    );
    expect(() => new GPUColumnPCA({...pca, values: view('float32', 10)})).toThrow(
      /^test-pca values.length must be a multiple of columnCount/
    );
    expect(
      () =>
        new GPUColumnCorrelation({
          ...correlation,
          values: view('float32', 3 * (2 ** 20 + 1))
        })
    ).toThrow(
      /^test-pearson rowCount \(values.length \/ columnCount\) must be an integer in \[0, 1048576\]/
    );
    expect(() => new GPUColumnCorrelation({...correlation, mask: view('uint32', 3)})).toThrow(
      /^test-pearson mask must have 9 rows/
    );
    expect(
      () =>
        new GPUColumnCorrelation({
          ...correlation,
          mask: view('float32', 9) as unknown as GraphDataView<'uint32'>
        })
    ).toThrow(/^test-pearson mask must be packed, uint32-aligned uint32 GPU data/);
    const wideView = view('float32', 18);
    const strided = graph.createDataView(wideView.buffer, {
      format: 'float32',
      length: 9,
      byteStride: 8
    });
    expect(() => new GPUColumnPCA({...pca, values: strided})).toThrow(
      /^test-pca values must be packed, uint32-aligned float32 GPU data/
    );
    expect(
      () =>
        new GPUColumnCorrelation({
          ...correlation,
          values: view('uint32', 9) as unknown as GraphDataView<'float32'>
        })
    ).toThrow(/^test-pearson values must be packed, uint32-aligned float32 GPU data/);
  });
});

it('rejects invalid output shapes, overlap and unsupported status destinations', () => {
  withFixture((pca, correlation, unusedGraph, view) => {
    expect(() => new GPUColumnPCA({...pca, componentCount: 4})).toThrow(
      /^test-pca componentCount must be an integer in \[1, 3\]/
    );
    for (const maximumIterations of [-1, 33, 1.5]) {
      expect(() => new GPUColumnPCA({...pca, maximumIterations})).toThrow(
        /^test-pca maximumIterations must be an integer in \[0, 32\]/
      );
    }
    const {output} = pca;
    const invalidPCAOutputs = {
      covariance: [view('float32', 8), 9],
      mean: [view('float32', 1), 3],
      eigenvalues: [view('float32', 1), 2],
      loadings: [view('float32', 2), 6],
      explainedVarianceRatio: [view('float32', 3), 2],
      scores: [view('float32x2', 2), 3],
      validity: [view('uint32', 2), 3],
      sourceRows: [view('uint32', 2), 3],
      validCount: [view('uint32', 2), 1]
    } as const;
    for (const [name, [invalid, expected]] of Object.entries(invalidPCAOutputs)) {
      expect(() => new GPUColumnPCA({...pca, output: {...output, [name]: invalid}})).toThrow(
        `test-pca output.${name} must have ${expected} rows`
      );
    }
    for (const name of Object.keys(output.status)) {
      expect(
        () =>
          new GPUColumnPCA({
            ...pca,
            output: {...output, status: {...output.status, [name]: view('uint32', 2)}}
          })
      ).toThrow(`test-pca output.status.${name} must have 1 rows`);
    }
    const extraStatus = {...output.status, overflow: view('uint32', 1)};
    expect(() => new GPUColumnPCA({...pca, output: {...output, status: extraStatus}})).toThrow(
      /^test-pca output.status.overflow has no writer/
    );
    const statusWithoutComplete: Partial<typeof output.status> = {...output.status};
    delete statusWithoutComplete.complete;
    expect(
      () =>
        new GPUColumnPCA({
          ...pca,
          output: {...output, status: statusWithoutComplete as typeof output.status}
        })
    ).toThrow(/^test-pca output.status.complete must be one packed view/);
    expect(
      () =>
        new GPUColumnPCA({
          ...pca,
          componentCount: 1,
          output: {
            ...output,
            eigenvalues: view('float32', 1),
            loadings: view('float32', 3),
            explainedVarianceRatio: view('float32', 1)
          }
        })
    ).toThrow(/^test-pca output.scores must be packed, uint32-aligned float32 GPU data/);
    expect(
      () => new GPUColumnPCA({...pca, output: {...output, sourceRows: output.validity}})
    ).toThrow(/^test-pca .*validity.*sourceRows.*aligned binding byte ranges must not overlap/);
    for (const [name, invalid] of Object.entries({
      correlation: view('float32', 3),
      pairCounts: view('uint32', 3),
      validity: view('uint32', 3)
    })) {
      expect(
        () =>
          new GPUColumnCorrelation({
            ...correlation,
            output: {...correlation.output, [name]: invalid}
          })
      ).toThrow(`test-pearson output.${name} must have 9 rows`);
    }
    expect(
      () =>
        new GPUColumnCorrelation({
          ...correlation,
          output: {...correlation.output, correlation: correlation.values}
        })
    ).toThrow(
      /^test-pearson outputs must not share buffers with inputs: correlation conflicts with values/
    );
  });
});

it('captures shape and ports and declares bounded tiles, one local eigensolve and row publication', () => {
  withFixture((pca, correlation, graph, view) => {
    pca.maximumIterations = 0;
    const principalComponents = new GPUColumnPCA(pca);
    const pearson = new GPUColumnCorrelation(correlation);
    const originalConverged = pca.output.status.converged;
    const originalValidity = correlation.output.validity;
    pca.columnCount = 16;
    pca.maximumIterations = 32;
    pca.output.status.converged = view('uint32', originalConverged.length);
    correlation.output.validity = view('uint32', originalValidity.length);
    const pcaNodes = principalComponents.getCommandNodes(graph);
    const pearsonNodes = pearson.getCommandNodes(graph);
    const statusBindings = pcaNodes.find(node => node.id === 'test-pca-status')?.resources;
    const correlationBindings = pearsonNodes.find(
      node => node.id === 'test-pearson-correlation'
    )?.resources;
    const writes = (resources: typeof statusBindings, destination: GraphDataView<'uint32'>) =>
      resources?.some(
        use => 'buffer' in use && use.buffer === destination && use.usage === 'storage-read-write'
      );
    expect(writes(statusBindings, originalConverged)).toBe(true);
    expect(writes(statusBindings, pca.output.status.converged)).toBe(false);
    expect(writes(correlationBindings, originalValidity)).toBe(true);
    expect(writes(correlationBindings, correlation.output.validity)).toBe(false);
    expect(pcaNodes).toHaveLength(principalComponents.estimatedCommandNodeCount);
    expect(pearsonNodes).toHaveLength(pearson.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources([...pcaNodes, ...pearsonNodes]);
    const fits = kernels.filter(kernel => kernel.source.includes('fn getSymmetricEigen_3('));
    expect(fits).toHaveLength(1);
    expect(fits[0].constants).toMatchObject({MAXIMUM_ITERATIONS: 0, INVOCATION_COUNT: 1});
    expect(fits[0].source).toContain('COLUMN_COUNT: u32 = 3u');
    // 2,061 rows give 17, 2, then 1 tile. Three columns share two packed extent
    // records for PCA, while Pearson requires all six pair-specific records.
    const extentInvocations = (id: string) =>
      kernels
        .filter(kernel => kernel.id.includes(id) && kernel.id.includes('-extents'))
        .map(kernel => kernel.constants['INVOCATION_COUNT']);
    expect(extentInvocations('test-pca')).toEqual([34, 4, 2]);
    expect(extentInvocations('test-pearson')).toEqual([102, 12, 6]);
    expect(
      kernels.filter(kernel => kernel.source.includes('override PREVIOUS_TILE_COUNT'))
    ).toHaveLength(8);
    expect(
      kernels.some(kernel => kernel.source.includes('sourceRows[sourceRowsOffset + index] = index'))
    ).toBe(true);
    const pearsonTile = kernels.find(kernel => kernel.id.includes('test-pearson-tile-moments'));
    expect(pearsonTile?.source).toContain('return scaleDownFloat32(value, u32(power));');
    expect(pearsonTile?.source).toContain('normalizeColumnValue(value, frame.power)');
    for (const {source} of kernels) {
      expect(new WgslReflect(source).entry.compute).toHaveLength(1);
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    }
  }, 2061);
});

it('binds only result destinations for an empty table and still checks graph ownership', () => {
  withFixture((pca, correlation, graph, view) => {
    const end = <Format extends 'float32' | 'uint32' | 'float32x2'>(view: GraphDataView<Format>) =>
      graph.createDataView(view.buffer, {
        format: view.format,
        length: 0,
        byteOffset: view.buffer.byteLength
      });
    const values = end(view('float32', 1));
    const mask = end(view('uint32', 1));
    const emptyRows = end(view('uint32', 1));
    const scores = end(view('float32x2', 1));
    const emptyCorrelation = {...correlation, values, mask};
    const emptyPCA = {
      ...pca,
      values,
      mask,
      output: {...pca.output, scores, validity: emptyRows, sourceRows: emptyRows}
    };
    const correlationContributor = new GPUColumnCorrelation(emptyCorrelation);
    const pcaContributor = new GPUColumnPCA(emptyPCA);
    const correlationNodes = correlationContributor.getCommandNodes(graph);
    const pcaNodes = pcaContributor.getCommandNodes(graph);
    expect(correlationNodes.map(node => node.id)).toEqual(['test-pearson-correlation']);
    expect(pcaNodes.map(node => node.id)).toEqual(['test-pca-fit', 'test-pca-status']);
    expect(correlationNodes).toHaveLength(correlationContributor.estimatedCommandNodeCount);
    expect(pcaNodes).toHaveLength(pcaContributor.estimatedCommandNodeCount);
    const boundViews = [...correlationNodes, ...pcaNodes].flatMap(
      node =>
        node.resources?.map(use => {
          expect(use.usage).toBe('storage-read-write');
          return 'buffer' in use ? use.buffer : undefined;
        }) ?? []
    );
    const {covariance, mean, eigenvalues, loadings, explainedVarianceRatio, validCount, status} =
      emptyPCA.output;
    const destinations = [
      ...Object.values(emptyCorrelation.output),
      covariance,
      mean,
      eigenvalues,
      loadings,
      explainedVarianceRatio,
      validCount,
      ...Object.values(status)
    ];
    expect(boundViews).toHaveLength(destinations.length);
    for (const destination of destinations) {
      expect(boundViews.includes(destination)).toBe(true);
    }

    const foreign = new GPUCommandGraph(graph.device);
    const foreignValues = createTransientView(foreign, 'foreign-values', 'float32', 0);
    const foreignRows = createTransientView(foreign, 'foreign-rows', 'uint32', 0);
    const foreignScores = createTransientView(foreign, 'foreign-scores', 'float32x2', 0);
    for (const inputs of [{values: foreignValues}, {mask: foreignRows}]) {
      expect(() =>
        new GPUColumnCorrelation({...emptyCorrelation, ...inputs}).getCommandNodes(graph)
      ).toThrow(/^test-pearson views must belong to the target graph/);
      expect(() => new GPUColumnPCA({...emptyPCA, ...inputs}).getCommandNodes(graph)).toThrow(
        /^test-pca views must belong to the target graph/
      );
    }
    for (const rowOutput of [
      {scores: foreignScores},
      {validity: foreignRows},
      {sourceRows: foreignRows}
    ]) {
      expect(() =>
        new GPUColumnPCA({
          ...emptyPCA,
          output: {...emptyPCA.output, ...rowOutput}
        }).getCommandNodes(graph)
      ).toThrow(/^test-pca views must belong to the target graph/);
    }
  }, 0);
});

it('retries ordinary scratch collisions and propagates unrelated errors', () => {
  withFixture((pca, correlation, graph) => {
    const correlationScratch = 'test-pearson-internal-extents-0';
    const pcaScratch = 'test-pca-internal-model';
    createTransientView(graph, correlationScratch, 'float32', 1);
    createTransientView(graph, pcaScratch, 'float32', 1);
    new GPUColumnCorrelation(correlation).getCommandNodes(graph);
    new GPUColumnPCA(pca).getCommandNodes(graph);
    for (const resourceId of [correlationScratch, pcaScratch]) {
      expect(() => createTransientView(graph, `${resourceId}-1`, 'float32', 1)).toThrow(
        'already in use'
      );
    }
    const allocationError = new Error('simulated unrelated scratch allocation failure');
    const allocate = vi.spyOn(graph, 'createTransientBuffer').mockImplementationOnce(() => {
      throw allocationError;
    });
    try {
      expect(() => new GPUColumnCorrelation(correlation).getCommandNodes(graph)).toThrow(
        allocationError
      );
      expect(allocate).toHaveBeenCalledOnce();
    } finally {
      allocate.mockRestore();
    }
  });
});

it('the independent references distinguish pairwise deletion and complete-case covariance', () => {
  const pairwise = computePairwiseCorrelation(PAIRWISE_SCENE);
  expect(pairwise.pairCounts).toEqual([4, 2, 2, 4, 2, 4, 2, 4, 2, 2, 4, 4, 4, 4, 4, 6]);
  expect(pairwise.correlation).toEqual([
    1,
    1,
    1,
    NaN,
    1,
    1,
    -1,
    NaN,
    1,
    -1,
    1,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN
  ]);
  expect(computeCompleteCaseCovariance(PAIRWISE_SCENE).completeRows).toEqual([]);
  const complete = computeCompleteCaseCovariance(NUMPY_SCENE);
  expect(complete.completeRows).toEqual([0, 2, 3, 4, 6]);
  expect(complete.mean).toEqual(NUMPY_REFERENCE.mean);
  const reconstruction = sumLoadingOuterProducts(
    NUMPY_REFERENCE.loadings,
    NUMPY_REFERENCE.eigenvalues,
    4
  );
  for (const [index, expected] of NUMPY_REFERENCE.covariance.entries()) {
    expect(complete.covariance[index]).toBeCloseTo(expected, 13);
    expect(reconstruction[index]).toBeCloseTo(expected, 13);
  }
  expect(computeCompleteCaseCovariance(REPEATED_SCENE).covariance).toEqual([
    1, -0.5, -0.5, -0.5, 1, -0.5, -0.5, -0.5, 1
  ]);
});
