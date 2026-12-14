// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, expectTypeOf, it, vi} from 'vitest';
import {GPUCellAggregation} from '../../../src/gpu-spatial-analysis/cell-aggregation/index';
import {GPUCellTableCompare} from '../../../src/gpu-spatial-analysis/cell-table-compare/index';
import {
  addPeriodComparisonRecipe,
  type GPUPeriodComparisonRecipeProps,
  type GPUPeriodComparisonRecipeResult
} from '../../../src/gpu-spatial-analysis/recipes/period-comparison-recipe';
import {
  getGPUClassBreaksParameterValues,
  getGPUColorScaleParameterValues
} from '../../../src/dataframe-analysis/column-classification/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function createProps(graph: GPUCommandGraph): GPUPeriodComparisonRecipeProps {
  const parameterValues = getGPUClassBreaksParameterValues(
    {method: 'custom', customEdges: [-1, 0, 1]},
    2
  );
  const colorValues = getGPUColorScaleParameterValues({
    scale: 'threshold',
    domainCount: 3,
    paletteCount: 2
  });
  return {
    family: 'quadbin' as const,
    resolution: 0,
    tableCapacity: 1,
    measure: 'sum' as const,
    sumScale: 2 ** 18,
    before: {
      positions: createTransientView(graph, 'before-positions', 'float32x2', 1),
      values: createTransientView(graph, 'before-values', 'float32', 1)
    },
    after: {
      positions: createTransientView(graph, 'after-positions', 'float32x2', 1),
      values: createTransientView(graph, 'after-values', 'float32', 1)
    },
    classBreaksParameters: createTransientView(
      graph,
      'break-parameters',
      'float32',
      parameterValues.length
    ),
    maximumClassCount: 2,
    methods: ['custom'] as const,
    palette: createTransientView(graph, 'palette', 'uint32', 2),
    colorScaleParameters: createTransientView(
      graph,
      'color-parameters',
      'float32',
      colorValues.length
    ),
    maximumPaletteCount: 2
  };
}

it.each([
  ['counts', 'rowCount', 'uint32'],
  ['sums', 'fixedPointSum', 'uint32x2'],
  ['fixedPointSums', 'fixedPointSum', 'uint32x2'],
  ['sumValues', 'sum', 'float32'],
  ['minimums', 'minimum', 'float32'],
  ['maximums', 'maximum', 'float32']
] as const)('rejects retired scratch column %s on either period', (retired, current, format) => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const rowCount = createTransientView(graph, 'row-count', 'uint32', 1);
    const destination = createTransientView(graph, 'retired-column', format, 1);
    for (const period of ['before', 'after'] as const) {
      let reads = 0;
      const table = {
        rowCount,
        get [retired]() {
          reads++;
          return destination;
        }
      };
      expect(() =>
        addPeriodComparisonRecipe(graph, {...props, scratch: {[period]: table}})
      ).toThrow(`period-comparison scratch.${period}.${retired} was renamed to ${current}`);
      expect(reads).toBe(1);
    }
  } finally {
    device.destroy();
  }
});

it('forwards one selected sum scale to both period aggregations and the comparison', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const providedSumOverflow = createTransientView(
      graph,
      'provided-before-sum-overflow',
      'uint32',
      1
    );
    const providedComparisonOverflow = createTransientView(
      graph,
      'provided-compare-sum-overflow',
      'uint32',
      1
    );
    const inputs = {
      ...props,
      scratch: {before: {status: {sumOverflow: providedSumOverflow}}},
      output: {
        comparison: {
          status: {
            get sumOverflow() {
              return providedComparisonOverflow;
            }
          }
        }
      }
    };
    const recipe = addPeriodComparisonRecipe(graph, inputs);
    inputs.scratch.before.status.sumOverflow = createTransientView(
      graph,
      'mutated-before-sum-overflow',
      'uint32',
      1
    );
    expect(recipe.before.status.sumOverflow).toBe(providedSumOverflow);
    expect(recipe.comparison.status.sumOverflow).toBe(providedComparisonOverflow);
    const compare = recipe.contributors.find(
      contributor => contributor instanceof GPUCellTableCompare
    );
    expect(compare instanceof GPUCellTableCompare && compare.props.before.status.sumOverflow).toBe(
      providedSumOverflow
    );
    const sumScales = recipe.contributors.flatMap(contributor =>
      contributor instanceof GPUCellAggregation || contributor instanceof GPUCellTableCompare
        ? [contributor.sumScale]
        : []
    );
    expect(sumScales).toEqual([2 ** 18, 2 ** 18, 2 ** 18]);
    expect(recipe.before.status.sumOverflow).toBeDefined();
    expect(recipe.after.status.sumOverflow).toBeDefined();
    expect(recipe.comparison.status).toHaveProperty('sumOverflow');
    expect(recipe.status.stages.map(stage => stage.status.sumOverflow)).toEqual([
      recipe.before.status.sumOverflow,
      recipe.after.status.sumOverflow,
      recipe.comparison.status.sumOverflow
    ]);
  } finally {
    device.destroy();
  }
});

it('rejects unwritten inherited scratch and own comparison status destinations', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const complete = createTransientView(graph, 'unwritten-complete', 'uint32', 1);
    const sumOverflow = createTransientView(graph, 'written-sum-overflow', 'uint32', 1);
    for (const period of ['before', 'after'] as const) {
      const status = Object.assign(Object.create({complete}), {sumOverflow});
      expect(() =>
        addPeriodComparisonRecipe(graph, {...props, scratch: {[period]: {status}}})
      ).toThrow(
        new RegExp(`^period-comparison scratch\\.${period}\\.status\\.complete has no writer`)
      );
    }
    const status = {sumOverflow, complete};
    expect(() =>
      addPeriodComparisonRecipe(graph, {...props, output: {comparison: {status}}})
    ).toThrow(/^period-comparison output\.comparison\.status\.complete has no writer/);
    const supportedStatus = Object.create({sumOverflow});
    const result = addPeriodComparisonRecipe(graph, {
      ...props,
      scratch: {before: {status: supportedStatus}}
    });
    expect(result.before.status.sumOverflow).toBe(sumOverflow);
  } finally {
    device.destroy();
  }
});

it.each([
  'rowCount',
  'status',
  'sum',
  'minimum',
  'maximum'
] as const)('rejects distinct overlapping %s views before mutating the graph', column => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    props.tableCapacity = 2;
    const storage = createTransientView(graph, 'shared-table-storage', 'uint32', 3).buffer;
    const createView = <Format extends 'uint32' | 'float32'>(format: Format, byteOffset: number) =>
      graph.createDataView(storage, {format, length: column === 'status' ? 1 : 2, byteOffset});
    const scratch =
      column === 'status'
        ? {
            before: {status: {count: createView('uint32', 0)}},
            after: {status: {sumOverflow: createView('uint32', 0)}}
          }
        : column === 'rowCount'
          ? {
              before: {rowCount: createView('uint32', 0)},
              after: {rowCount: createView('uint32', 4)}
            }
          : {
              before: {[column]: createView('float32', 0)},
              after: {[column]: createView('float32', 4)}
            };
    const add = vi.spyOn(graph, 'add');
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const beforePort = column === 'status' ? 'status.count' : column;
    const afterPort = column === 'status' ? 'status.sumOverflow' : column;
    expect(() => addPeriodComparisonRecipe(graph, {...props, scratch})).toThrow(
      `period-comparison scratch.before.${beforePort} chunk 0 and scratch.after.${afterPort} chunk 0 logical byte ranges must not overlap`
    );
    expect(add).not.toHaveBeenCalled();
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('accepts adjacent period count slices on one buffer', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const before = createTransientView(graph, 'adjacent-period-counts', 'uint32', 2);
    const beforeCounts = graph.createDataView(before.buffer, {format: 'uint32', length: 1});
    const afterCounts = graph.createDataView(before.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: Uint32Array.BYTES_PER_ELEMENT
    });
    const result = addPeriodComparisonRecipe(graph, {
      ...props,
      measure: 'count',
      scratch: {before: {rowCount: beforeCounts}, after: {rowCount: afterCounts}}
    });
    expect(result.before.rowCount).toBe(beforeCounts);
    expect(result.after.rowCount).toBe(afterCounts);
  } finally {
    device.destroy();
  }
});

it('uses the recipe ID when a before-period minimum overlaps after.values', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const add = vi.spyOn(graph, 'add');
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    expect(() =>
      addPeriodComparisonRecipe(graph, {
        ...props,
        id: 'quarterly-change',
        scratch: {before: {minimum: props.after.values}}
      })
    ).toThrow(/^quarterly-change.*scratch\.before\.minimum.*after\.values.*overlap/);
    expect(add).not.toHaveBeenCalled();
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('rejects an after-period minimum destination that overlaps before.values', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    expect(() =>
      addPeriodComparisonRecipe(graph, {
        ...props,
        scratch: {after: {minimum: props.before.values}}
      })
    ).toThrow(/^period-comparison.*scratch\.after\.minimum.*before\.values.*overlap/);
  } finally {
    device.destroy();
  }
});

it.each([false, true])('checks breaks against a returned minimum (adjacent=%s)', adjacent => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const storage = createTransientView(graph, 'minimum-and-breaks', 'float32', 4).buffer;
    const minimum = graph.createDataView(storage, {format: 'float32', length: 1});
    const breaks = graph.createDataView(storage, {
      format: 'float32',
      length: 3,
      byteOffset: adjacent ? Float32Array.BYTES_PER_ELEMENT : 0
    });
    const declare = () =>
      addPeriodComparisonRecipe(graph, {
        ...createProps(graph),
        scratch: {before: {minimum}},
        output: {breaks}
      });
    if (adjacent) {
      const result = declare();
      expect(result.intermediates.before.minimum).toBe(minimum);
      expect(result.outputs.breaks).toBe(breaks);
    } else {
      expect(declare).toThrow(
        /^period-comparison.*scratch\.before\.minimum.*output\.breaks.*overlap/
      );
    }
  } finally {
    device.destroy();
  }
});

it('accepts adjacent slices for a before-period sum destination and after.values', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const storage = createTransientView(graph, 'period-value-storage', 'float32', 2).buffer;
    const sumValues = graph.createDataView(storage, {format: 'float32', length: 1});
    const values = graph.createDataView(storage, {
      format: 'float32',
      length: 1,
      byteOffset: Float32Array.BYTES_PER_ELEMENT
    });
    const result = addPeriodComparisonRecipe(graph, {
      ...props,
      after: {...props.after, values},
      scratch: {before: {sum: sumValues}}
    });
    expect(result.before.sum).toBe(sumValues);
  } finally {
    device.destroy();
  }
});

it('rejects a comparison output that overlaps the palette read during coloring', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    expect(() =>
      addPeriodComparisonRecipe(graph, {
        ...props,
        output: {comparison: {mask: props.palette}}
      })
    ).toThrow(/^period-comparison.*output\.comparison\.mask.*palette.*overlap/);
  } finally {
    device.destroy();
  }
});

it('publishes the caller-provided value columns from both aggregation stages', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const valueColumns = (period: string) => ({
      sum: createTransientView(graph, `${period}-value-sums`, 'float32', 1),
      minimum: createTransientView(graph, `${period}-minimums`, 'float32', 1),
      maximum: createTransientView(graph, `${period}-maximums`, 'float32', 1)
    });
    const scratch = {before: valueColumns('before'), after: valueColumns('after')};
    const result = addPeriodComparisonRecipe(graph, {...createProps(graph), scratch});
    const nodes = (graph as unknown as {nodes: GPUCommandNode[]}).nodes;
    for (const period of ['before', 'after'] as const) {
      const publishers = nodes.filter(node => node.id.startsWith(`period-comparison-${period}-`));
      for (const column of ['sum', 'minimum', 'maximum'] as const) {
        expect(result.intermediates[period][column] === scratch[period][column], column).toBe(true);
        expect(publishers.flatMap(node => node.resources)).toContainEqual({
          buffer: scratch[period][column],
          usage: 'storage-read-write'
        });
      }
    }
  } finally {
    device.destroy();
  }
});

it('uses output.comparison.mask for the writer, both readers and the result', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const mask = createTransientView(graph, 'comparison-mask-destination', 'uint32', 2);
    const result = addPeriodComparisonRecipe(graph, {
      ...createProps(graph),
      output: {comparison: {mask}}
    });
    const nodes = (graph as unknown as {nodes: GPUCommandNode[]}).nodes;
    for (const [stage, usage] of [
      ['compare', 'storage-read-write'],
      ['class-breaks', 'storage-read'],
      ['color-scale', 'storage-read']
    ] as const) {
      const resources = nodes
        .filter(node => node.id.startsWith(`period-comparison-${stage}-`))
        .flatMap(node => node.resources);
      expect(
        resources.some(
          resource =>
            resource && 'buffer' in resource && resource.buffer === mask && resource.usage === usage
        ),
        stage
      ).toBe(true);
    }
    expect(result.outputs.comparison.mask).toBe(mask);
    expect(result.intermediates.mask).toBe(mask);
    expect(result.mask).toBe(mask);
  } finally {
    device.destroy();
  }
});

it('period stage types expose their optional sum-saturation word (S1)', () => {
  type Stage = GPUPeriodComparisonRecipeResult['status']['stages'][number];
  expectTypeOf<Stage['status']['sumOverflow']>().toEqualTypeOf<
    GraphDataView<'uint32'> | undefined
  >();
});
