// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getGPURasterConnectedComponentsParameterValues,
  GPU_RASTER_COMPONENT_NO_LABEL,
  GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH,
  GPURasterConnectedComponents,
  type GPURasterConnectedComponentsProps
} from '../../../src/raster-analysis/connected-components/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  checkerboardScene,
  componentFloat32Error,
  componentGrid,
  computeRasterComponents,
  createComponentTestOutput,
  ringScene,
  snakeScene,
  spiralScene
} from './connected-components-oracle';

const ID = 'components-validation';

function fixture(width = 4, height = 3, capacity = 5, withValues = false) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32' | 'float32'>(format: Format, length: number) =>
    createTransientView(graph, `view-${serial++}`, format, length);
  const cellCount = width * height;
  const props: GPURasterConnectedComponentsProps = {
    id: ID,
    grid: componentGrid(width, height),
    input: {
      id: 'classes',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', cellCount)}
    },
    valueBand: withValues
      ? {
          id: 'values',
          format: 'float32',
          storage: {kind: 'buffer', values: view('float32', cellCount)}
        }
      : undefined,
    maximumIterations: 3,
    output: createComponentTestOutput(view, 'uint32', cellCount, capacity, withValues)
  };
  return {device, graph, props, view};
}

function enableMockComponentPipelines(device: ReturnType<typeof createNullWebGPUDevice>) {
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  Object.defineProperty(device, 'createComputePipeline', {
    value: (props: {id: string}) => ({id: props.id, hash: '', destroy: () => {}})
  });
}

it('refuses invalid grid, categorical band, connectivity, label mode and iteration budget by prop', () => {
  const {device, props, view} = fixture();
  try {
    const {grid, input} = props;
    const invalid = (modified: GPURasterConnectedComponentsProps, message: RegExp) =>
      expect(() => new GPURasterConnectedComponents(modified)).toThrow(message);
    invalid(
      {...props, grid: {...grid, width: 0}},
      /^components-validation grid dimensions must be positive integers/
    );
    invalid(
      {...props, grid: {...grid, width: 1073741824, height: 1}},
      /^components-validation grid cell count .*1073741823/
    );
    invalid(
      {...props, grid: {...grid, affine: [1, 0, 0, 0, NaN, 0]}},
      /^components-validation grid affine must be six finite values/
    );
    invalid({...props, connectivity: 6 as 4}, /^components-validation connectivity must be 4 or 8/);
    invalid(
      {...props, labelMode: 'one-based' as 'dense'},
      /^components-validation labelMode must be/
    );
    for (const maximumIterations of [0, 1.5, 1025]) {
      invalid(
        {...props, maximumIterations},
        /^components-validation maximumIterations must be an integer in \[1, 1024\]/
      );
    }
    invalid(
      {...props, input: {...input, format: 'float32'} as unknown as typeof input},
      /^components-validation input.format must be uint32 or sint32/
    );
    invalid(
      {...props, input: {...input, storage: {kind: 'texture'}} as unknown as typeof input},
      /^components-validation input.storage.kind must be buffer/
    );
    invalid(
      {...props, input: {...input, scale: 2}},
      /^components-validation input.scale and input.offset must be identity/
    );
    invalid(
      {...props, input: {...input, noDataValue: -1}},
      /^components-validation input classes nodata must fit in uint32/
    );
    invalid(
      {...props, input: {...input, validity: view('uint32', 11)}},
      /^components-validation input classes validity must contain exactly one flag per pixel/
    );
    invalid(
      {
        ...props,
        input: {...input, storage: {kind: 'buffer', values: view('uint32', 13)}}
      } as GPURasterConnectedComponentsProps,
      /^components-validation input classes values must contain exactly one sample per pixel/
    );
    invalid(
      {...props, foregroundClasses: view('uint32', 65)},
      /^components-validation foregroundClasses length must be an integer in \[0, 64\]/
    );
    invalid(
      {...props, foregroundClasses: view('sint32', 1)},
      /^components-validation foregroundClasses must be packed, uint32-aligned uint32/
    );
  } finally {
    device.destroy();
  }
});

it('excludes the reserved unsigned category even when valid and allowlisted', () => {
  const {device, graph, props, view} = fixture(1, 1, 1);
  try {
    const input = {...props.input, validity: view('uint32', 1)};
    const nodes = new GPURasterConnectedComponents({
      ...props,
      input,
      foregroundClasses: view('uint32', 1)
    }).getCommandNodes(graph);
    expect(getParsedKernelSources(nodes).get(`${ID}-topology`)).toContain(
      'u32(category != 0xffffffffu && inputValidity'
    );
    const scene = {
      width: 1,
      height: 1,
      classes: Uint32Array.of(0xffffffff),
      classValidity: Uint32Array.of(1),
      foregroundClasses: Uint32Array.of(0xffffffff)
    };
    expect(computeRasterComponents(scene, 4, 'minimum-cell')).toEqual({
      labels: [GPU_RASTER_COMPONENT_NO_LABEL],
      validity: [0],
      components: []
    });
    expect(
      computeRasterComponents(
        {...scene, classes: Int32Array.of(-1), foregroundClasses: Int32Array.of(-1)},
        4,
        'minimum-cell'
      ).labels
    ).toEqual([0]);
  } finally {
    device.destroy();
  }
});

it('refuses mismatched output lengths, native types, unsupported status and buffer aliases', () => {
  const {device, props, view} = fixture();
  const {output} = props;
  const {components} = output;
  try {
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {...output, labels: view('uint32', 11)}
        })
    ).toThrow(/^components-validation output.labels must have 12 rows/);
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {...output, components: {...components, ids: view('uint32', 13)}}
        })
    ).toThrow(/^components-validation output.components capacity must be an integer in \[0, 12\]/);
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {...output, components: {...components, classValues: view('sint32', 5)}}
        })
    ).toThrow(
      /^components-validation output.components.classValues must be packed, uint32-aligned uint32/
    );
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {...output, components: {...components, maximumRow: view('uint32', 6)}}
        })
    ).toThrow(/^components-validation output.components.maximumRow must have 5 rows/);
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {
            ...output,
            components: {
              ...components,
              status: {...components.status, iterationCount: view('uint32', 2)}
            }
          }
        })
    ).toThrow(/^components-validation output.components.status.iterationCount must have 1 rows/);
    const unsupportedStatus = {...components.status, candidateOverflow: view('uint32', 1)};
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {...output, components: {...components, status: unsupportedStatus}}
        })
    ).toThrow(/^components-validation output.components.status.candidateOverflow has no writer/);
    expect(
      () =>
        new GPURasterConnectedComponents({...props, output: {...output, labels: output.validity}})
    ).toThrow(
      /^components-validation output.labels .* and output.validity .* logical byte ranges must not overlap/
    );
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {...output, labels: props.input.storage.values as typeof output.labels}
        })
    ).toThrow(
      /^components-validation outputs must not share buffers with inputs: output.labels conflicts with input.storage.values/
    );
  } finally {
    device.destroy();
  }
});

it('allows disjoint status views written by separate passes and refuses unsafe aliases', () => {
  const {device, graph, props, view} = fixture(2, 1, 2);
  try {
    const {output} = props;
    const {components} = output;
    const storage = view('uint32', 65);
    const scalar = (byteOffset: number) =>
      graph.createDataView(storage.buffer, {format: 'uint32', length: 1, byteOffset});
    const iterationCount = scalar(0);
    const complete = scalar(4);
    const makeProps = (status: Partial<typeof components.status>) => ({
      ...props,
      output: {
        ...output,
        components: {
          ...components,
          status: {...components.status, iterationCount, complete, ...status}
        }
      }
    });
    expect(() => new GPURasterConnectedComponents(makeProps({complete: scalar(0)}))).toThrow(
      /iterationCount .* and .*complete .* logical byte ranges must not overlap/
    );
    expect(() => new GPURasterConnectedComponents(makeProps({count: scalar(8)}))).toThrow(
      /count .* and .*complete .* aligned binding byte ranges must not overlap/
    );
    expect(
      () =>
        new GPURasterConnectedComponents(
          makeProps({converged: scalar(256), complete: components.status.complete})
        )
    ).toThrow(/iterationCount must not share a buffer with read-only .*converged in one dispatch/);
    const validityStorage = view('uint32', 65);
    const sharedWithValidity = graph.createDataView(validityStorage.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const denseAlias = makeProps({requiredCount: sharedWithValidity});
    denseAlias.output.validity = graph.createDataView(validityStorage.buffer, {
      format: 'uint32',
      length: 2
    });
    expect(() => new GPURasterConnectedComponents(denseAlias)).toThrow(
      /output.validity must use a separate buffer from output.components.status.requiredCount/
    );

    enableMockComponentPipelines(device);
    graph.add(new GPURasterConnectedComponents(makeProps({count: scalar(256)})));
    const compiled = graph.compile();
    compiled.destroy();
  } finally {
    device.destroy();
  }
});

it('validates the optional value band and its table columns together', () => {
  const {device, props, view} = fixture(4, 3, 5, true);
  const {output} = props;
  const {components} = output;
  const valueBand = props.valueBand!;
  try {
    expect(() => new GPURasterConnectedComponents({...props, valueBand: undefined})).toThrow(
      /^components-validation valueBand and output.components.values must be supplied together/
    );
    expect(
      () => new GPURasterConnectedComponents({...props, valueBand: {...valueBand, scale: 1e45}})
    ).toThrow(/^components-validation valueBand.scale must be a finite number/);
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          valueBand: {...valueBand, offset: Infinity}
        })
    ).toThrow(/^components-validation valueBand.offset must be a finite number/);
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          valueBand: {...valueBand, format: 'uint32'} as unknown as typeof valueBand
        })
    ).toThrow(/^components-validation valueBand.format must be float32/);
    const values = {...components.values!, mean: view('float32', 4)};
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          output: {...output, components: {...components, values}}
        })
    ).toThrow(/^components-validation output.components.values.mean must have 5 rows/);
  } finally {
    device.destroy();
  }
});

it('refuses scales that cannot be represented as normal nonzero float32 values', () => {
  const {device, props} = fixture(1, 1, 1, true);
  try {
    const construct = (scale: number) =>
      new GPURasterConnectedComponents({...props, valueBand: {...props.valueBand!, scale}});
    const pack = (valueScale: number) =>
      getGPURasterConnectedComponentsParameterValues({classFormat: 'uint32', valueScale});
    // A flushed scale of 2^-127 would turn (2^127 * 2^-127) from exactly one into zero.
    for (const scale of [2 ** -127, -(2 ** -127), 2 ** -150]) {
      expect(() => construct(scale)).toThrow(
        /^components-validation valueBand.scale must be zero or a normal float32/
      );
      expect(() => pack(scale)).toThrow(
        /^getGPURasterConnectedComponentsParameterValues valueScale must be zero or a normal float32/
      );
    }
    for (const scale of [0, 2 ** -126, -(2 ** -126)]) {
      expect(() => construct(scale)).not.toThrow();
      expect(pack(scale)[3]).toBe(new Uint32Array(Float32Array.of(scale).buffer)[0]);
    }
  } finally {
    device.destroy();
  }
});

it('snapshots bindings and composes gated upstream rounds, dense scan and patch metrics inside its budget', () => {
  const {device, graph, props, view} = fixture(65, 35, 64, true);
  const foregroundClasses = view('uint32', 2);
  const contributor = new GPURasterConnectedComponents({
    ...props,
    connectivity: 8,
    foregroundClasses
  });
  const originalIterationCount = props.output.components.status.iterationCount;
  try {
    props.grid.width = 1;
    props.output.components.status.iterationCount = view('uint32', 2);
    props.input.storage.values = view('uint32', 1);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const upstreamRounds = nodes.filter(node => node.id.includes('-weak-components-iteration-'));
    expect(upstreamRounds).toHaveLength(9);
    expect(upstreamRounds.every(node => node.condition?.source === 'gpu')).toBe(true);
    const flatten = nodes.filter(node => node.id.includes('-flatten-'));
    // 2^12 covers a 2275-cell chain, and an even pass count returns to the first buffer.
    expect(flatten).toHaveLength(12);
    expect(flatten.every(node => node.condition?.source === 'gpu')).toBe(true);
    expect(nodes.find(node => node.id.endsWith('-arm'))?.resources).toContainEqual({
      buffer: originalIterationCount,
      usage: 'storage-read-write'
    });
    expect(nodes.some(node => node.id.includes('-dense-scan'))).toBe(true);
    expect(nodes.some(node => node.id.endsWith('-patch-metrics-extents'))).toBe(true);
    const topology = getParsedKernelSources(nodes).get(`${ID}-topology`);
    expect(topology).toContain('const WIDTH: u32 = 65u;');
    expect(topology).toContain('const NEIGHBOR_SLOTS: u32 = 4u;');
    expect(topology).toContain('classValues[classValuesOffset + neighbor] == category');
    expect(topology).toContain('foregroundClasses[foregroundClassesOffset + 1u]');
    enableMockComponentPipelines(device);
    graph.add(nodes);
    const compiled = graph.compile();
    try {
      const scheduled = compiled.preflight.nodes.map(node => node.id);
      const rounds = scheduled.filter(name => /-weak-components-iteration-|-advance-/.test(name));
      expect(rounds).toEqual(
        Array.from({length: 3}, (_, round) => [
          `${ID}-weak-components-iteration-${round}-reset`,
          `${ID}-weak-components-iteration-${round}-hook`,
          `${ID}-weak-components-iteration-${round}-jump`,
          `${ID}-advance-${round}`
        ]).flat()
      );
      expect(scheduled.indexOf(`${ID}-sparse-labels`)).toBeGreaterThan(
        scheduled.indexOf(`${ID}-flatten-11`)
      );
      const workgroupBounds = compiled.preflight.nodes
        .filter(node => node.id.includes('-weak-components-'))
        .map(node => node.maximumWorkgroupCount);
      expect(workgroupBounds).toEqual([9, 1, 9, 9, 1, 9, 9, 1, 9, 9]);
      const denseMark = compiled.preflight.nodes.find(node => node.id === `${ID}-dense-mark-roots`);
      expect(denseMark).toMatchObject({maximumWorkgroupCount: 45, maximumInvocationCount: 2880});
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('prices the solver and dense dispatches of a two-cell, one-round graph', () => {
  const {device, graph, props} = fixture(2, 1, 2);
  try {
    enableMockComponentPipelines(device);
    graph.add(new GPURasterConnectedComponents({...props, maximumIterations: 1}));
    const compiled = graph.compile();
    try {
      const solver = compiled.preflight.nodes.filter(node => node.id.includes('-weak-components-'));
      expect(solver.map(node => node.id)).toEqual([
        `${ID}-weak-components-initialize`,
        `${ID}-weak-components-iteration-0-reset`,
        `${ID}-weak-components-iteration-0-hook`,
        `${ID}-weak-components-iteration-0-jump`
      ]);
      expect(solver.map(node => node.commandCount)).toEqual([1, 1, 1, 1]);
      expect(solver.map(node => node.maximumWorkgroupCount)).toEqual([1, 1, 1, 1]);
      expect(solver.map(node => node.maximumInvocationCount)).toEqual([256, 256, 256, 256]);
      expect(solver.map(node => node.condition?.source)).toEqual([undefined, 'gpu', 'gpu', 'gpu']);
      const dense = compiled.preflight.nodes.filter(node =>
        /^components-validation-dense-(mark-roots|scatter|publish)$/.test(node.id)
      );
      expect(dense.map(node => node.id)).toEqual([
        `${ID}-dense-mark-roots`,
        `${ID}-dense-scatter`,
        `${ID}-dense-publish`
      ]);
      expect(dense.map(node => node.commandCount)).toEqual([1, 1, 1]);
      expect(dense.map(node => node.maximumWorkgroupCount)).toEqual([1, 1, 1]);
      expect(dense.map(node => node.maximumInvocationCount)).toEqual([64, 64, 1]);
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('refuses every deleted required raster, table, value and status output in the constructor', () => {
  const {device, props} = fixture(4, 3, 5, true);
  const {output} = props;
  const {components} = output;
  const groups = [
    ['output', output, ['labels', 'validity', 'components']],
    [
      'output.components',
      components,
      [
        'ids',
        'classValues',
        'cellCount',
        'minimumColumn',
        'minimumRow',
        'maximumColumn',
        'maximumRow',
        'touchesRasterEdge',
        'status'
      ]
    ],
    ['output.components.values', components.values!, ['validCount', 'sum', 'mean']],
    [
      'output.components.status',
      components.status,
      [
        'count',
        'requiredCount',
        'overflow',
        'componentCount',
        'iterationCount',
        'converged',
        'iterationLimitReached',
        'complete'
      ]
    ]
  ] as const;
  try {
    for (const [prefix, ports, names] of groups) {
      for (const name of names) {
        const descriptor = Object.getOwnPropertyDescriptor(ports, name)!;
        Reflect.deleteProperty(ports, name);
        const path = `${prefix}.${name}`.replaceAll('.', '\\.');
        try {
          expect(() => new GPURasterConnectedComponents(props)).toThrow(
            new RegExp(`^${ID} ${path} must `)
          );
        } finally {
          Object.defineProperty(ports, name, descriptor);
        }
      }
    }
    expect(() => new GPURasterConnectedComponents(props)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('packs native and float32 parameter words and validates the borrowed parameter layout', () => {
  const identifier = 'getGPURasterConnectedComponentsParameterValues';
  const {device, graph, props, view} = fixture(4, 3, 5, true);
  try {
    const settings = {
      classFormat: 'sint32' as const,
      classNoDataValue: -2147483648,
      valueNoDataValue: 0.1,
      valueScale: 2.3,
      valueOffset: -1.1
    };
    const target = new Uint32Array(7).fill(42);
    const packed = getGPURasterConnectedComponentsParameterValues(settings, target.subarray(1));
    expect(Array.from(target.subarray(0, 3))).toEqual([42, 3, 0x80000000]);
    const floats = new Float32Array(packed.buffer, packed.byteOffset, packed.length);
    expect(Array.from(floats.subarray(2, 5))).toEqual([0.1, 2.3, -1.1].map(Math.fround));
    expect(target[6]).toBe(42);
    getGPURasterConnectedComponentsParameterValues(
      {classFormat: 'sint32', valueNoDataValue: NaN},
      packed
    );
    expect(Array.from(packed.subarray(0, 3))).toEqual([0, 0, 0]);
    expect(Array.from(floats.subarray(3, 5))).toEqual([1, 0]);
    expect(() =>
      getGPURasterConnectedComponentsParameterValues({...settings, classFormat: 'uint32'})
    ).toThrow(new RegExp(`^${identifier} classNoDataValue must be an integer`));
    expect(() =>
      getGPURasterConnectedComponentsParameterValues({...settings, valueNoDataValue: Infinity})
    ).toThrow(new RegExp(`^${identifier} valueNoDataValue must be a finite number`));
    expect(() =>
      getGPURasterConnectedComponentsParameterValues(settings, new Uint32Array(4))
    ).toThrow(new RegExp(`^${identifier} target must hold 5 values`));
    expect(() =>
      getGPURasterConnectedComponentsParameterValues(
        settings,
        new Float32Array(5) as unknown as Uint32Array
      )
    ).toThrow(new RegExp(`^${identifier} target must be a Uint32Array`));
    expect(
      () =>
        new GPURasterConnectedComponents({
          ...props,
          parameters: view(
            'float32',
            5
          ) as unknown as GPURasterConnectedComponentsProps['parameters']
        })
    ).toThrow(/^components-validation parameters must be packed, uint32-aligned uint32/);
    expect(
      () => new GPURasterConnectedComponents({...props, parameters: view('uint32', 4)})
    ).toThrow(/^components-validation parameters must have 5 rows/);
    const parameters = view('uint32', GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH);
    const nodes = new GPURasterConnectedComponents({
      ...props,
      input: {...props.input, validity: view('uint32', 12)},
      foregroundClasses: view('uint32', 1),
      valueBand: {...props.valueBand!, validity: view('uint32', 12)},
      parameters
    }).getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-topology`)).toContain(
      'category != parameters[parametersOffset + 1u]'
    );
    expect(sources.get(`${ID}-value-contributions`)).toContain(
      'bitcast<f32>(parameters[parametersOffset + 3u])'
    );
    expect(sources.get(`${ID}-value-means`)).toContain(
      'population == 0u || (sumBits & 0x7f800000u) == 0x7f800000u'
    );
  } finally {
    device.destroy();
  }
});

it('preflights adjacency scratch and permits retrying declaration after a device-limit refusal', () => {
  const {device, graph, props} = fixture(16, 16, 0);
  const limits = device.limits;
  const contributor = new GPURasterConnectedComponents({...props, connectivity: 8});
  try {
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBufferBindingSize: 2048}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^components-validation component adjacency neighbors scratch.*4096.*2048/
    );
    Object.defineProperty(device, 'limits', {value: limits});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.some(node => node.id.endsWith('-status'))).toBe(true);
    expect(nodes.some(node => node.id.includes('-patch-metrics'))).toBe(false);
  } finally {
    device.destroy();
  }
});

it('preflights the value reduction dispatch before declaring graph resources', () => {
  const {device, graph, props} = fixture(8, 8, 64, true);
  const limits = device.limits;
  const contributor = new GPURasterConnectedComponents(props);
  try {
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxComputeWorkgroupsPerDimension: 3}
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^components-validation output.components capacity requires 64 workgroups, exceeding the 3D dispatch limit \(maxComputeWorkgroupsPerDimension 3\)/
    );
    Object.defineProperty(device, 'limits', {value: limits});
    expect(contributor.getCommandNodes(graph).some(node => node.id.endsWith('-value-means'))).toBe(
      true
    );
  } finally {
    device.destroy();
  }
});

it('the four/eight oracle keeps class zero, separates classes and preserves row-major first cells', () => {
  const four = computeRasterComponents(checkerboardScene(), 4, 'minimum-cell');
  expect(four.labels).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
  expect(four.components).toHaveLength(12);
  const eight = computeRasterComponents(checkerboardScene(), 8, 'dense');
  expect(eight.labels).toEqual([0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1]);
  expect(
    eight.components.map(({firstCell, classValue, cellCount}) => [firstCell, classValue, cellCount])
  ).toEqual([
    [0, 0, 6],
    [1, 7, 6]
  ]);
});

it('the ring oracle keeps the interior hole and calibrates only valid values', () => {
  const ring = computeRasterComponents(ringScene(), 4, 'minimum-cell');
  expect(ring.labels[12]).toBe(GPU_RASTER_COMPONENT_NO_LABEL);
  expect(ring.labels[18]).toBe(6);
  expect(ring.components).toEqual([
    {
      firstCell: 6,
      classValue: 3,
      cellCount: 8,
      minimumColumn: 1,
      minimumRow: 1,
      maximumColumn: 3,
      maximumRow: 3,
      touchesRasterEdge: 0,
      validCount: 4,
      sum: 24,
      sumMagnitude: 24,
      mean: 6
    }
  ]);
  const spiral = computeRasterComponents(spiralScene(), 4, 'minimum-cell');
  expect(spiral.components).toHaveLength(1);
  expect(spiral.components[0]).toMatchObject({firstCell: 0, cellCount: 71, touchesRasterEdge: 1});
  const snake = computeRasterComponents(snakeScene(), 4, 'minimum-cell');
  expect(snake.components).toHaveLength(1);
  expect(snake.components[0]).toMatchObject({firstCell: 0, cellCount: 1187});
});

it('the value oracle rounds band metadata and uses an error bound that survives cancellation', () => {
  const oneCell = {width: 1, height: 1, classes: Uint32Array.of(7)};
  const nodata = computeRasterComponents(
    {
      ...oneCell,
      values: Float32Array.of(0.1),
      valueNoData: 0.1
    },
    4,
    'minimum-cell'
  ).components[0];
  expect(nodata).toMatchObject({validCount: 0, sum: 0, mean: NaN});
  const calibrated = computeRasterComponents(
    {
      ...oneCell,
      values: Float32Array.of(16777216),
      valueScale: 1 + 2 ** -25,
      valueOffset: -16777216.25
    },
    4,
    'minimum-cell'
  ).components[0];
  expect(calibrated).toMatchObject({validCount: 1, sum: 0, mean: 0});
  const cancellation = computeRasterComponents(
    {
      width: 3,
      height: 1,
      classes: Uint32Array.of(7, 7, 7),
      values: Float32Array.of(16777216, -16777216, 1)
    },
    4,
    'minimum-cell'
  ).components[0];
  expect(cancellation).toMatchObject({validCount: 3, sum: 1, mean: 1 / 3});
  expect(componentFloat32Error(cancellation, 'sum')).toBeGreaterThanOrEqual(1);
  expect(componentFloat32Error(calibrated, 'sum')).toBe(0);
});
