// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it, vi} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUAnalysisAwareCodecParameterValues,
  GPUAnalysisAwareCodecSelection,
  type GPUAnalysisAwareCodecSelectionProps,
  type GPUAnalysisAwareCodecTask
} from '../../../src/raster-analysis/analysis-aware-codec/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {decodeBlockCodecOracle, encodeBlockCodecOracle} from '../block-codec/block-codec-oracle';
import {evaluateCodecChoices} from './analysis-aware-codec-reference';
import {getFocalTaskResult, makeQuantizedFocalFixture} from './compressed-focal-reference';
import {getCoreFocalResults, makeCoreFocalFixture} from './core-window-reference';

function makeProps(
  graph: GPUCommandGraph,
  observeTask?: (id: string, grid: Readonly<GPURasterMetadata>) => void,
  rowCount = 2
): GPUAnalysisAwareCodecSelectionProps {
  const word = (id: string, length: number) => createTransientView(graph, id, 'uint32', length);
  const float = (id: string, length: number) => createTransientView(graph, id, 'float32', length);
  return {
    grid: {width: 5, height: 3, affine: [2, 1, 10, 0, -3, 40], pixelInterpretation: 'area'},
    band: {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: float('source', 15)},
      validity: word('mask', 15)
    },
    task: {
      kind: 'classification',
      rowCount,
      estimatedCommandNodeCount: 1,
      getCommandNodes(graph, {id, grid, result}) {
        observeTask?.(id, grid);
        expect(this.rowCount).toBe(rowCount);
        const scratch = createTransientView(graph, `${id}-values`, 'uint32', this.rowCount);
        for (const view of [result.values, result.validity, result.status.complete]) {
          expect(view.buffer.usage & Buffer.COPY_DST).toBe(Buffer.COPY_DST);
        }
        return [
          createWGSLKernelNode(graph, {
            id,
            operation: 'AnalysisAwareCodecFixture',
            variant: 'labels',
            invocationCount: this.rowCount,
            bindings: [
              {name: 'scratch', view: scratch, type: 'u32', access: 'read_write'},
              {name: 'values', view: result.values, type: 'u32', access: 'read_write'},
              {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
              {name: 'complete', view: result.status.complete, type: 'u32', access: 'read_write'}
            ],
            body: `scratch[scratchOffset + index] = index;
  values[valuesOffset + index] = scratch[scratchOffset + index];
  validity[validityOffset + index] = 1u;
  if (index == 0u) { complete[completeOffset] = 1u; }`
          })
        ];
      }
    },
    candidates: [{kind: 'uncompressed'}, {kind: 'bc4'}],
    parameters: float('parameters', 1),
    output: {
      table: {
        encodedByteLength: word('bytes', 2),
        error: float('error', 2),
        count: word('count', 2),
        validity: word('table-validity', 2),
        withinTolerance: word('within-tolerance', 2)
      },
      selectedCandidateIndex: word('selected', 1),
      status: {
        complete: word('complete', 1),
        validity: word('selection-validity', 1),
        approximation: word('approximation', 1)
      }
    }
  };
}

it('validates compressed focal task options and snapshots them for direct BC4 graph declaration', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const complete = createTransientView(graph, 'bc4-complete', 'uint32', 1);
    const candidateStatus = {complete};
    const candidates = [{kind: 'uncompressed'}, {kind: 'bc4', status: candidateStatus}] as const;
    const options = {radius: 1, statistic: 'minimum' as const};
    const taskCalls: string[] = [];
    const task: GPUAnalysisAwareCodecTask = {
      kind: 'statistic',
      rowCount: 15,
      estimatedCommandNodeCount: 7,
      compressedFocal: options,
      getCommandNodes(graph, {id, result}) {
        taskCalls.push(id);
        expect(this.compressedFocal).toEqual({radius: 1, statistic: 'minimum'});
        return [
          createWGSLKernelNode(graph, {
            id,
            operation: 'AnalysisAwareCodecFixture',
            invocationCount: this.rowCount,
            bindings: [
              {name: 'values', view: result.values, type: 'f32', access: 'read_write'},
              {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
              {name: 'complete', view: result.status.complete, type: 'u32', access: 'read_write'}
            ],
            body: `values[valuesOffset + index] = 0.0;
  validity[validityOffset + index] = 0u;
  if (index == 0u) { complete[completeOffset] = 1u; }`
          })
        ];
      }
    };
    const refuse = (patch: Partial<GPUAnalysisAwareCodecTask>, requirement: string) =>
      expect(
        () => new GPUAnalysisAwareCodecSelection({...props, candidates, task: {...task, ...patch}})
      ).toThrow(`analysis-aware-codec-selection ${requirement}`);
    refuse(
      {compressedFocal: null as unknown as typeof options},
      'task.compressedFocal must supply radius and statistic'
    );
    refuse({kind: 'classification'}, 'task.kind must be statistic for task.compressedFocal');
    refuse({rowCount: 14}, 'task.rowCount must be 15 for task.compressedFocal');
    for (const radius of [-1, 1.5, 9]) {
      refuse(
        {compressedFocal: {...options, radius}},
        'task.compressedFocal.radius must be an integer in [0, 8]'
      );
    }
    refuse(
      {compressedFocal: {...options, statistic: 'mean' as 'minimum'}},
      'task.compressedFocal.statistic must be minimum or maximum'
    );

    expect(() => new GPUAnalysisAwareCodecSelection({...props, task})).toThrow(
      'analysis-aware-codec-selection candidates[1].status.complete is required when task.compressedFocal is supplied'
    );
    const constructWithComplete = (view: typeof complete) =>
      new GPUAnalysisAwareCodecSelection({
        ...props,
        task,
        candidates: [candidates[0], {kind: 'bc4', status: {complete: view}}]
      });
    expect(() => constructWithComplete(props.output.table.count)).toThrow(
      'analysis-aware-codec-selection candidates[1].status.complete must have 1 rows'
    );
    expect(() => constructWithComplete(props.parameters as unknown as typeof complete)).toThrow(
      /analysis-aware-codec-selection candidates\[1\]\.status\.complete must be packed.*uint32/
    );
    expect(() => constructWithComplete(undefined as unknown as typeof complete)).toThrow(
      'analysis-aware-codec-selection candidates[1].status.complete must be one packed view'
    );
    expect(() => constructWithComplete(props.output.status.complete)).toThrow(
      'outputs must not share buffers with inputs'
    );
    expect(
      () =>
        new GPUAnalysisAwareCodecSelection({
          ...props,
          task,
          candidates: [
            candidates[0],
            {kind: 'bc4', status: null as unknown as typeof candidateStatus}
          ]
        })
    ).toThrow('analysis-aware-codec-selection candidates[1].status must supply complete');

    const selector = new GPUAnalysisAwareCodecSelection({...props, candidates, task});
    const denseSelector = new GPUAnalysisAwareCodecSelection({
      ...props,
      candidates,
      task: {...task, compressedFocal: undefined}
    });
    // The dense candidate budgets encode + decode + 7 adapter nodes; direct uses three nodes.
    expect(denseSelector.estimatedCommandNodeCount - selector.estimatedCommandNodeCount).toBe(6);
    options.radius = 9;
    task.compressedFocal = undefined;
    candidateStatus.complete = props.output.status.complete;
    const nodes = selector.getCommandNodes(graph);
    expect(taskCalls).toEqual(['analysis-aware-codec-selection-reference-adapter']);
    expect(nodes.length).toBeLessThanOrEqual(selector.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toContain(
      'analysis-aware-codec-selection-candidate-1-task-complete'
    );
    const scoreNode = nodes.find(node => node.id.endsWith('-candidate-1-score'));
    expect(
      scoreNode?.resources?.some(
        resource =>
          'buffer' in resource && resource.buffer === complete && resource.usage === 'storage-read'
      )
    ).toBe(true);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const codecKernels = kernels.filter(kernel => kernel.operation === 'GPURasterBlockCodec');
    expect(codecKernels.map(kernel => kernel.id)).toEqual([
      'analysis-aware-codec-selection-candidate-1-encode'
    ]);
    const focalKernels = kernels.filter(
      kernel => kernel.operation === 'GPURasterBlockCompressedStatistics'
    );
    expect(focalKernels).toHaveLength(1);
    expect(focalKernels[0].id).toBe('analysis-aware-codec-selection-candidate-1-task-focal');
    expect(focalKernels[0].constants).toMatchObject({RADIUS: 1, BLOCK_COLUMNS: 2});
    expect(focalKernels[0].source).toContain('getRasterBlockCodecAddress');
    expect(() => new WgslParser().parse(focalKernels[0].source)).not.toThrow();
    const score = kernels.find(kernel => kernel.id.endsWith('-candidate-1-score'));
    expect(score?.source).toContain('codecComplete[codecCompleteOffset] == 1u');
    const comparison = kernels.find(kernel => kernel.id.endsWith('-candidate-1-compare'));
    expect(comparison?.constants).toMatchObject({INVOCATION_COUNT: 15});
  } finally {
    device.destroy();
  }
});

it('scores the whole supplied grid, including a halo center that changes feasibility', () => {
  const {grid, source, mask} = makeQuantizedFocalFixture();
  const encoded = encodeBlockCodecOracle({...grid, values: source, validity: mask});
  const decoded = decodeBlockCodecOracle(encoded.words, grid.width, grid.height);
  const reference = getFocalTaskResult(grid, source, mask, 1, 'minimum');
  const result = getFocalTaskResult(grid, decoded.values, decoded.validity, 1, 'minimum');
  const score = (sourceTask: typeof reference, candidateTask: typeof result) =>
    evaluateCodecChoices('statistic', 0, sourceTask, [
      {result: sourceTask, encodedByteLength: source.length * 8, approximate: false},
      {result: candidateTask, encodedByteLength: 32, approximate: true}
    ]);
  const retainCore = (task: typeof reference) => ({...task, rows: task.rows.slice(8, 13)});
  expect(retainCore(reference).rows).toEqual([0, 0, 0, 3, 20]);
  expect(retainCore(result).rows).toEqual(retainCore(reference).rows);
  expect(reference.rows[14]).toBe(source[14]);
  expect(result.rows[14]).toBe(3);
  expect(score(retainCore(reference), retainCore(result)).selectedCandidateIndex).toBe(1);
  expect(score(reference, result).selectedCandidateIndex).toBe(0);
});

it('validates and captures the half-open task core before declaring compact comparisons', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, undefined, 15);
    const core = {column: 1, row: 1, width: 3, height: 2};
    const task: GPUAnalysisAwareCodecTask = {...props.task, kind: 'statistic', core};
    const refuse = (patch: Partial<GPUAnalysisAwareCodecTask>, message: string) => {
      expect(
        () =>
          new GPUAnalysisAwareCodecSelection({
            ...props,
            id: 'core-validation',
            task: {...task, ...patch}
          })
      ).toThrow(`core-validation ${message}`);
    };
    refuse(
      {core: null as unknown as typeof core},
      'task.core must supply column, row, width and height within the grid'
    );
    refuse({core: {...core, column: -1}}, 'task.core.column must be an integer in [0, 5]');
    refuse({core: {...core, row: 1.5}}, 'task.core.row must be an integer in [0, 3]');
    refuse({core: {...core, width: 5}}, 'task.core.width must be an integer in [0, 4]');
    refuse({core: {...core, height: 3}}, 'task.core.height must be an integer in [0, 2]');
    refuse({rowCount: 14}, 'task.rowCount must be 15 for task.core (one row per grid cell)');

    const selectors = [
      {
        selector: new GPUAnalysisAwareCodecSelection({...props, id: 'core', task}),
        expected: {INVOCATION_COUNT: 6, CORE_START: 6, CORE_WIDTH: 3, GRID_WIDTH: 5, CORE_EMPTY: 0}
      },
      {
        selector: new GPUAnalysisAwareCodecSelection({
          ...props,
          id: 'shifted-core',
          task: {...task, core: {...core, column: 2}}
        }),
        // Same dispatch extent, with a different fixed row mapping for this tile graph.
        expected: {INVOCATION_COUNT: 6, CORE_START: 7, CORE_WIDTH: 3, GRID_WIDTH: 5, CORE_EMPTY: 0}
      },
      {
        selector: new GPUAnalysisAwareCodecSelection({
          ...props,
          id: 'empty-core',
          task: {...task, core: {column: 5, row: 3, width: 0, height: 0}}
        }),
        expected: {INVOCATION_COUNT: 1, CORE_START: 20, CORE_WIDTH: 1, GRID_WIDTH: 5, CORE_EMPTY: 1}
      }
    ];
    core.column = 3;
    task.core = undefined;
    for (const {selector, expected} of selectors) {
      const nodes = selector.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(selector.estimatedCommandNodeCount);
      const comparisons = getGPUCommandNodeKernelSources(nodes).filter(kernel =>
        kernel.id.endsWith('-compare')
      );
      expect(comparisons).toHaveLength(2);
      for (const kernel of comparisons) {
        expect(kernel.constants).toMatchObject(expected);
        expect(kernel.source).toContain('referenceValuesOffset + cellIndex');
        expect(kernel.source).toContain('decodedValuesOffset + cellIndex');
        expect(kernel.source).toContain('exceedsTolerance[exceedsToleranceOffset + index] = 0u;');
        expect(() => new WgslParser().parse(kernel.source)).not.toThrow();
      }
    }
  } finally {
    device.destroy();
  }
});

it('declares every candidate when selector scratch IDs are occupied', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    for (const name of [
      'tile-scores',
      'tile-reference-result-values',
      'tile-candidate-0-differences',
      'tile-candidate-0-reduce-error-level-0-values',
      'tile-candidate-1-compressed',
      'tile-candidate-1-decoded',
      'tile-candidate-1-task-result-values'
    ]) {
      createTransientView(graph, name, 'uint32', 1);
    }
    const selector = new GPUAnalysisAwareCodecSelection({...props, id: 'tile'});
    const nodes = selector.getCommandNodes(graph);
    expect(nodes.map(node => node.id)).toContain('tile-candidate-0-compare');

    for (const occupiedId of [
      'tile-internal-candidate-0-differences',
      'tile-internal-candidate-1-task-result-complete'
    ]) {
      const collisionGraph = new GPUCommandGraph(device);
      const adapterCalls: string[] = [];
      const collisionProps = makeProps(collisionGraph, invocationId => {
        adapterCalls.push(invocationId);
      });
      const caller = createTransientView(collisionGraph, occupiedId, 'uint32', 1);
      createTransientView(collisionGraph, `${occupiedId}-1`, 'uint32', 1);
      const allocate = vi.spyOn(collisionGraph, 'createTransientBuffer');
      const selectorWithCollision = new GPUAnalysisAwareCodecSelection({
        ...collisionProps,
        id: 'tile'
      });
      const collisionNodes = selectorWithCollision.getCommandNodes(collisionGraph);
      expect(collisionNodes.map(node => node.id)).toEqual(nodes.map(node => node.id));
      expect(
        allocate.mock.results.some(
          result => result.type === 'return' && result.value.id === `${occupiedId}-2`
        )
      ).toBe(true);
      expect(
        collisionGraph.createDataView(caller.buffer, {format: 'uint32', length: 1}).buffer
      ).toBe(caller.buffer);
      expect(adapterCalls).toEqual(['tile-reference-adapter', 'tile-candidate-1-task-adapter']);
    }
  } finally {
    device.destroy();
  }
});

it('crops focal results after reading the halo and leaves empty cores unscorable', () => {
  const {grid, source, mask, core} = makeCoreFocalFixture();
  const options = {radius: 1, statistic: 'minimum'} as const;
  const whole = getCoreFocalResults(grid, source, mask, options);
  const cropped = getCoreFocalResults(grid, source, mask, options, core);
  expect(cropped.reference.rows.slice(0, 6)).toEqual([0, 0, 0, 3, 200, undefined]);
  expect(cropped.reference.rows.slice(6)).toEqual([0, 0, 0, 7, undefined, undefined]);
  expect(cropped.result.rows).toEqual(cropped.reference.rows);
  expect(whole.reference.rows[14]).toBe(source[14]);
  expect(whole.result.rows[14]).toBe(3);

  const score = ({reference, result, encodedByteLength}: typeof whole) =>
    evaluateCodecChoices('statistic', 0, reference, [
      {result: reference, encodedByteLength: source.length * 8, approximate: false},
      {result, encodedByteLength, approximate: true}
    ]);
  expect(score(whole)).toMatchObject({selectedCandidateIndex: 0, complete: 1});
  expect(score(cropped)).toMatchObject({selectedCandidateIndex: 1, complete: 1, approximation: 1});
  expect(score(cropped).table[1]).toMatchObject({error: 0, count: 9, withinTolerance: 1});
  for (const empty of [
    {...core, width: 0},
    {...core, height: 0}
  ]) {
    const scores = score(getCoreFocalResults(grid, source, mask, options, empty));
    expect(scores).toMatchObject({
      selectedCandidateIndex: 0xffffffff,
      complete: 0,
      validity: 0,
      approximation: 0
    });
    for (const row of scores.table) {
      expect(row).toMatchObject({error: NaN, count: 0, validity: 0, withinTolerance: 0});
    }
  }
});

it('excludes empty focal rows and uses valid neighbors of masked or nonfinite centers', () => {
  const grid: GPURasterMetadata = {
    width: 5,
    height: 1,
    affine: [1, 0, 0, 0, -1, 0],
    pixelInterpretation: 'area'
  };
  const mask = Uint32Array.of(1, 0, 1, 1, 0);
  const source = Float32Array.of(1, 999, -2, NaN, 9);
  const decoded = Float32Array.of(1, 999, -1.5, NaN, 9);
  const reference = getFocalTaskResult(grid, source, mask, 1, 'minimum');
  const result = getFocalTaskResult(grid, decoded, mask, 1, 'minimum');
  expect(reference.rows).toEqual([1, -2, -2, -2, undefined]);
  expect(result.rows).toEqual([1, -1.5, -1.5, -1.5, undefined]);
  expect(getFocalTaskResult(grid, source, mask, 1, 'maximum').rows).toEqual([
    1,
    1,
    -2,
    -2,
    undefined
  ]);
  const candidates = [
    {result: reference, encodedByteLength: 40, approximate: false},
    {result, encodedByteLength: 16, approximate: true}
  ];
  const feasible = evaluateCodecChoices('statistic', 0.5, reference, candidates);
  const infeasible = evaluateCodecChoices('statistic', 0.5 - 2 ** -25, reference, candidates);
  expect(feasible.table[1]).toMatchObject({count: 4, error: 0.5, withinTolerance: 1});
  expect(infeasible.table[1]).toMatchObject({count: 4, error: 0.5, withinTolerance: 0});
  expect(feasible.selectedCandidateIndex).toBe(1);
  expect(infeasible.selectedCandidateIndex).toBe(0);
});

it('keeps the selector and its headless fixture independent of the neural codec stream', () => {
  const sources = import.meta.glob<string>(
    ['../../../src/raster-analysis/analysis-aware-codec/*.ts', './analysis-aware-codec.spec.ts'],
    {eager: true, import: 'default', query: '?raw'}
  );
  expect(Object.keys(sources)).toEqual(
    expect.arrayContaining([
      '../../../src/raster-analysis/analysis-aware-codec/analysis-aware-codec-candidates.ts',
      './analysis-aware-codec.spec.ts'
    ])
  );
  for (const [path, contents] of Object.entries(sources)) {
    expect(contents, path).not.toContain('/neural-tile-codec');
  }
});

it('accepts adapter-specific packed formats and refuses invalid side-input layouts', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const packed = createTransientView(graph, 'task-side-input', 'float32x3', 2);
    const construct = (view: NonNullable<GPUAnalysisAwareCodecTask['inputs']>[string]) =>
      new GPUAnalysisAwareCodecSelection({
        ...props,
        task: {...props.task, inputs: {coordinates: view}}
      });
    expect(() => construct(packed)).not.toThrow();

    const strided = graph.createDataView(packed.buffer, {
      format: 'float32x3',
      length: 1,
      byteStride: 16
    });
    const wrongRowWidth = graph.createDataView(packed.buffer, {
      format: 'float32x3',
      length: 1,
      rowByteLength: 4
    });
    const misaligned = graph.createDataView(packed.buffer, {
      format: 'float32x3',
      length: 1,
      byteOffset: 2
    });
    const variableLength = graph.createDataView(packed.buffer, {
      format: 'vertex-list<float32x3>',
      length: 1
    });
    for (const view of [strided, wrongRowWidth, misaligned, variableLength]) {
      expect(() => construct(view)).toThrow(
        'analysis-aware-codec-selection task.inputs.coordinates must be a packed, uint32-aligned, fixed-width GPU data view'
      );
    }
  } finally {
    device.destroy();
  }
});

it('rejects incompatible shapes, representations, status ports and graph budgets at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const refuse = (patch: Partial<GPUAnalysisAwareCodecSelectionProps>, requirement: string) =>
      expect(() => new GPUAnalysisAwareCodecSelection({...props, ...patch})).toThrow(
        `analysis-aware-codec-selection ${requirement}`
      );
    refuse({grid: {...props.grid, width: 0}}, 'grid.width must be an integer in [1, 4294967295]');
    refuse(
      {grid: {...props.grid, width: 8388608, height: 2}},
      'grid cell count must be at most 8388608'
    );
    refuse(
      {grid: {...props.grid, affine: [NaN, 0, 0, 0, 1, 0]}},
      'grid.affine must contain six finite values'
    );
    refuse({grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}}, 'grid.affine must be invertible');
    refuse(
      {grid: {...props.grid, level: -1}},
      'grid.level must be an integer in [0, 9007199254740991]'
    );
    refuse(
      {grid: {...props.grid, levelZeroOrigin: [NaN, 0]}},
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
    refuse(
      {grid: {...props.grid, pixelInterpretation: 'other' as 'area'}},
      'grid.pixelInterpretation must be area or point'
    );
    refuse({band: {...props.band, id: ''}}, 'band.id must be a nonempty string');
    refuse({band: {...props.band, format: 'uint32' as 'float32'}}, 'band.format must be float32');
    refuse(
      {band: {...props.band, storage: {...props.band.storage, kind: 'texture' as 'buffer'}}},
      'band.storage.kind must be buffer'
    );
    refuse({band: {...props.band, scale: 2}}, 'band.scale must be 1 when supplied');
    refuse({band: {...props.band, offset: 2}}, 'band.offset must be 0 when supplied');
    refuse({band: {...props.band, noDataValue: -999}}, 'band.noDataValue must be omitted or NaN');
    refuse(
      {band: {...props.band, storage: {...props.band.storage, values: props.parameters}}},
      'band.storage.values must have 15 rows'
    );
    refuse(
      {band: {...props.band, validity: props.output.status.complete}},
      'band.validity must have 15 rows'
    );
    const paddedValues = createTransientView(graph, 'padded-values', 'float32', 16);
    const paddedValidity = createTransientView(graph, 'padded-validity', 'uint32', 16);
    refuse(
      {band: {...props.band, storage: {...props.band.storage, values: paddedValues}}},
      'band.storage.values must have 15 rows'
    );
    refuse({band: {...props.band, validity: paddedValidity}}, 'band.validity must have 15 rows');
    refuse(
      {task: {...props.task, rowCount: 8388609}},
      'task.rowCount must be an integer in [1, 8388608]'
    );
    refuse(
      {task: {...props.task, kind: 'other' as 'statistic'}},
      'task.kind must be statistic or classification'
    );
    refuse(
      {
        task: {
          ...props.task,
          getCommandNodes: undefined as unknown as GPUAnalysisAwareCodecTask['getCommandNodes']
        }
      },
      'task.getCommandNodes must be a function'
    );
    refuse(
      {task: {...props.task, estimatedCommandNodeCount: 0}},
      'task.estimatedCommandNodeCount must be an integer in [1, 4294967295]'
    );
    refuse(
      {task: {...props.task, estimatedCommandNodeCount: 32768}},
      'estimated command node count must be at most 32768'
    );
    refuse(
      {task: {...props.task, copyRaster: 'yes' as unknown as boolean}},
      'task.copyRaster must be boolean when supplied'
    );
    const copyingTask = {...props.task, copyRaster: true};
    const sourceCopyMessage =
      'buffer usage must include Buffer.COPY_SRC when task.copyRaster is true';
    refuse({task: copyingTask}, `band.storage.values ${sourceCopyMessage}`);
    const copyableValues = createTransientView(
      graph,
      'copyable-values',
      'float32',
      15,
      Buffer.STORAGE | Buffer.COPY_SRC
    );
    const copyableBand = {...props.band, storage: {...props.band.storage, values: copyableValues}};
    refuse({task: copyingTask, band: copyableBand}, `band.validity ${sourceCopyMessage}`);
    const complete = createTransientView(graph, 'external-complete', 'uint32', 1);
    const decoded = {
      kind: 'decoded',
      band: props.band,
      encodedByteLength: 12,
      status: {complete}
    } as const;
    refuse(
      {task: copyingTask, band: {...copyableBand, validity: undefined}, candidates: [decoded]},
      `candidates[0].band.storage.values ${sourceCopyMessage}`
    );
    refuse(
      {candidates: [{...decoded, encodedByteLength: 0}]},
      'candidates[0].encodedByteLength must be an integer in [1, 4294967295]'
    );
    refuse(
      {candidates: [{...decoded, band: {...decoded.band, validity: paddedValidity}}]},
      'candidates[0].band.validity must have 15 rows'
    );
    refuse(
      {candidates: [{...decoded, status: {complete: paddedValidity}}]},
      'candidates[0].status.complete must have 1 rows'
    );
    refuse({candidates: []}, 'candidates.length must be an integer in [1, 16]');
    const oversized = new Array<GPUAnalysisAwareCodecSelectionProps['candidates'][number]>(17);
    Object.defineProperty(oversized, '0', {
      get() {
        throw new Error('candidate getter must not run');
      }
    });
    refuse({candidates: oversized}, 'candidates.length must be an integer in [1, 16]');
    refuse(
      {candidates: [{kind: 'wrong' as 'bc4'}]},
      'candidates[0].kind must be bc4, decoded or uncompressed'
    );
    refuse({parameters: props.output.table.error}, 'parameters must have 1 rows');
    refuse(
      {
        parameters: props.output
          .selectedCandidateIndex as unknown as GPUAnalysisAwareCodecSelectionProps['parameters']
      },
      'parameters must be packed, uint32-aligned float32 GPU data'
    );
    refuse(
      {output: {...props.output, table: {...props.output.table, error: props.parameters}}},
      'output.table.error length must be an integer in [2, 4294967295]'
    );
    refuse(
      {
        output: {
          ...props.output,
          status: {...props.output.status, validity: props.output.table.validity}
        }
      },
      'output.status.validity must have 1 rows'
    );
    const unsupportedStatus = {
      ...props.output.status,
      overflow: props.output.selectedCandidateIndex
    };
    refuse(
      {output: {...props.output, status: unsupportedStatus}},
      'output.status.overflow has no writer'
    );
    refuse(
      {output: {...props.output, table: {...props.output.table, error: props.band.storage.values}}},
      'outputs must not share buffers with inputs'
    );
    expect(
      () =>
        new GPUAnalysisAwareCodecSelection({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, validity: props.output.status.complete}
          }
        })
    ).toThrow(/^analysis-aware-codec-selection .*output\.status\./);
    expect(getGPUAnalysisAwareCodecParameterValues({tolerance: 1 / 14})).toEqual(
      Float32Array.of(1 / 14)
    );
    for (const tolerance of [-0.5, NaN, Infinity, 1e100]) {
      expect(() => getGPUAnalysisAwareCodecParameterValues({tolerance})).toThrow(
        'analysis-aware-codec-selection tolerance must be a finite number in [0, Infinity]'
      );
    }
  } finally {
    device.destroy();
  }
});

it('snapshots candidate order, the affine and the adapter before bounded GPU graph declaration', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const taskCalls: string[] = [];
    const props = makeProps(graph, (id, grid) => {
      expect(grid.affine).toEqual([2, 1, 10, 0, -3, 40]);
      taskCalls.push(id);
    });
    const selector = new GPUAnalysisAwareCodecSelection(props);
    props.candidates = [];
    props.grid.affine = [1, 0, 0, 0, 1, 0];
    props.task.rowCount = 3;
    props.task.getCommandNodes = () => [];
    const nodes = selector.getCommandNodes(graph);
    expect(taskCalls).toEqual([
      'analysis-aware-codec-selection-reference-adapter',
      'analysis-aware-codec-selection-candidate-1-task-adapter'
    ]);
    expect(nodes.length).toBeLessThanOrEqual(selector.estimatedCommandNodeCount);
    const kernels = getGPUCommandNodeKernelSources(nodes).filter(
      kernel => kernel.operation === 'GPUAnalysisAwareCodecSelection'
    );
    expect(kernels).toHaveLength(6);
    for (const kernel of kernels) expect(() => new WgslParser().parse(kernel.source)).not.toThrow();
    expect(
      kernels.find(kernel => kernel.id.endsWith('-candidate-1-score'))?.constants
    ).toMatchObject({
      CANDIDATE_INDEX: 1,
      ENCODED_BYTE_LENGTH: 32
    });
    expect(kernels.find(kernel => kernel.id.endsWith('-selection'))?.constants).toMatchObject({
      CANDIDATE_LENGTH: 2
    });
    const otherGraph = new GPUCommandGraph(device);
    const otherProps = makeProps(otherGraph);
    const excessiveTask: GPUAnalysisAwareCodecTask = {
      ...otherProps.task,
      getCommandNodes(graph, invocation) {
        const invocationNodes = otherProps.task.getCommandNodes(graph, invocation);
        return [...invocationNodes, ...invocationNodes];
      }
    };
    expect(() =>
      new GPUAnalysisAwareCodecSelection({
        ...otherProps,
        id: 'excessive',
        task: excessiveTask
      }).getCommandNodes(otherGraph)
    ).toThrow(
      'excessive-reference task.getCommandNodes returned command node count must be at most 1'
    );
  } finally {
    device.destroy();
  }
});

it('compares the unrounded errors with the packed binary32 tolerance in the independent oracle', () => {
  const referenceClasses = {rows: new Array<number>(10).fill(0), complete: true};
  const candidateClasses = {
    result: {rows: [1, 1, 1, 1, 1, 1, 1, 0, 0, 0], complete: true},
    encodedByteLength: 8,
    approximate: true
  };
  const lower = Math.fround(0.7);
  const upper = 0.7000000476837158;
  expect(
    evaluateCodecChoices('classification', lower, referenceClasses, [candidateClasses]).table[0]
  ).toMatchObject({error: lower, count: 10, withinTolerance: 0});
  expect(
    evaluateCodecChoices('classification', upper, referenceClasses, [candidateClasses]).table[0]
      .withinTolerance
  ).toBe(1);
  const referenceStatistic = {rows: [1], complete: true};
  const candidateStatistic = {
    result: {rows: [-(2 ** -25)], complete: true},
    encodedByteLength: 8,
    approximate: true
  };
  expect(
    evaluateCodecChoices('statistic', 1, referenceStatistic, [candidateStatistic]).table[0]
  ).toMatchObject({error: 1, count: 1, withinTolerance: 0});
});

it('scores only downstream results, counts one-sided missing rows and separates completeness from a winner', () => {
  const reference = {rows: [2, undefined, 4, 8, undefined], complete: true};
  const candidates = [
    {
      result: {rows: [2, undefined, 3, undefined, 5], complete: true},
      encodedByteLength: 1,
      approximate: true
    },
    {
      result: {rows: [3, undefined, 4, 8, undefined], complete: true},
      encodedByteLength: 8,
      approximate: true
    },
    {result: reference, encodedByteLength: 8, approximate: false},
    {result: reference, encodedByteLength: 0, approximate: true, complete: false}
  ];
  const statistics = evaluateCodecChoices('statistic', 1, reference, candidates);
  expect(
    statistics.table.map(row => [row.count, row.error, row.validity, row.withinTolerance])
  ).toEqual([
    [4, Infinity, 1, 0],
    [3, 1, 1, 1],
    [3, 0, 1, 1],
    [0, NaN, 0, 0]
  ]);
  expect(statistics).toMatchObject({
    selectedCandidateIndex: 1,
    complete: 0,
    validity: 1,
    approximation: 1
  });
  const classes = evaluateCodecChoices('classification', 0.75, reference, candidates.slice(0, 3));
  expect(classes.table.map(row => row.error)).toEqual([0.75, Math.fround(1 / 3), 0]);
  expect(classes).toMatchObject({
    selectedCandidateIndex: 0,
    complete: 1,
    validity: 1,
    approximation: 1
  });
});
