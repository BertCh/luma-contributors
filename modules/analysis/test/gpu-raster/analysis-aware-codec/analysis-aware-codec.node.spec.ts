// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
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
import {evaluateCodecChoices} from './analysis-aware-codec-reference';

function makeProps(
  graph: GPUCommandGraph,
  observeTask?: (id: string, grid: Readonly<GPURasterMetadata>) => void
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
      rowCount: 2,
      estimatedCommandNodeCount: 1,
      getCommandNodes(graph, {id, grid, result}) {
        observeTask?.(id, grid);
        expect(this.rowCount).toBe(2);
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
