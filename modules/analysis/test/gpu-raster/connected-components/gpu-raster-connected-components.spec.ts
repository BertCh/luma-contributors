// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterConnectedComponentsParameterValues,
  GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE,
  GPU_RASTER_COMPONENT_NO_LABEL,
  GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH,
  GPURasterConnectedComponents,
  type GPURasterConnectedComponentsParameters,
  type GPURasterComponentLabelMode
} from '../../../src/raster-analysis/connected-components/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  checkerboardScene,
  componentFloat32Error,
  componentGrid,
  type ComponentScene,
  computeRasterComponents,
  createComponentTestOutput,
  ringScene,
  snakeScene,
  spiralScene
} from './connected-components-oracle';

type Options = {
  connectivity?: 4 | 8;
  labelMode?: GPURasterComponentLabelMode;
  capacity?: number;
  maximumIterations?: number;
  perFrameParameters?: boolean;
};

function componentGraph(device: Device, scene: ComponentScene, options: Options = {}) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const {width, height} = scene;
  const cellCount = width * height;
  let serial = 0;
  const view = <Format extends 'uint32' | 'sint32' | 'float32'>(format: Format, length: number) => {
    const buffer = createOutputBuffer(device, length);
    const result = importGraphBuffer(graph, `components-view-${serial++}`, buffer, format, length);
    buffers.set(result, buffer);
    return result;
  };
  const write = (destination: GraphDataView, values: Uint32Array | Int32Array | Float32Array) => {
    if (values.length) buffers.get(destination)!.write(values);
  };
  const classBand = (() => {
    if (scene.classes instanceof Int32Array) {
      const values = view('sint32', cellCount);
      write(values, scene.classes);
      return {format: 'sint32' as const, storage: {kind: 'buffer' as const, values}};
    }
    const values = view('uint32', cellCount);
    write(values, scene.classes);
    return {format: 'uint32' as const, storage: {kind: 'buffer' as const, values}};
  })();
  const classValidity = scene.classValidity && view('uint32', cellCount);
  if (classValidity) write(classValidity, scene.classValidity!);
  const foregroundClasses =
    scene.foregroundClasses && view(classBand.format, scene.foregroundClasses.length);
  if (foregroundClasses) write(foregroundClasses, scene.foregroundClasses!);

  const output = createComponentTestOutput(
    view,
    classBand.format,
    cellCount,
    options.capacity ?? cellCount,
    scene.values !== undefined
  );
  const valueSamples = scene.values && view('float32', cellCount);
  const valueValidity = scene.valueValidity && view('uint32', cellCount);
  if (valueSamples) write(valueSamples, scene.values!);
  if (valueValidity) write(valueValidity, scene.valueValidity!);
  const parameterBuffer = options.perFrameParameters
    ? new GPUParameterBuffer(device, {
        id: 'component-settings',
        format: 'uint32',
        length: GPU_RASTER_CONNECTED_COMPONENTS_PARAMETER_LENGTH,
        values: getGPURasterConnectedComponentsParameterValues({
          classFormat: classBand.format,
          classNoDataValue: scene.classNoData,
          valueNoDataValue: scene.valueNoData,
          valueScale: scene.valueScale,
          valueOffset: scene.valueOffset
        })
      })
    : undefined;

  graph.add(
    new GPURasterConnectedComponents({
      grid: componentGrid(width, height),
      input: {...classBand, id: 'classes', validity: classValidity, noDataValue: scene.classNoData},
      foregroundClasses,
      parameters: parameterBuffer?.importToGraph(graph),
      output,
      maximumIterations: options.maximumIterations,
      connectivity: options.connectivity,
      labelMode: options.labelMode,
      valueBand: valueSamples && {
        id: 'values',
        format: 'float32',
        storage: {kind: 'buffer', values: valueSamples},
        validity: valueValidity,
        noDataValue: scene.valueNoData,
        scale: scene.valueScale,
        offset: scene.valueOffset
      }
    })
  );
  const compiled = graph.compile();

  const read = async (source: GraphDataView, length = source.length) => {
    if (!length) return [];
    const buffer = buffers.get(source)!;
    if (source.format === 'float32') return readFloat32(buffer, length);
    const values = await readUint32(buffer, length);
    return source.format === 'sint32' ? values.map(value => value | 0) : values;
  };

  return {
    classValidity,
    foregroundClasses,
    write,
    writeParameters(settings: Omit<GPURasterConnectedComponentsParameters, 'classFormat'>) {
      parameterBuffer!.write(
        getGPURasterConnectedComponentsParameterValues({classFormat: classBand.format, ...settings})
      );
    },
    submit: () => submitGraph(device, compiled),
    async readResult() {
      const {status, values, ...columns} = output.components;
      const statusValues = await Promise.all(
        Object.entries(status).map(
          async ([name, scalar]) => [name, (await read(scalar))[0]] as const
        )
      );
      const length = statusValues.find(([name]) => name === 'count')![1];
      expect(length).toBeLessThanOrEqual(output.components.ids.length);
      const fields = await Promise.all([
        read(output.labels),
        read(output.validity),
        Promise.all(
          Object.entries({...columns, ...values}).map(
            async ([name, column]) => [name, await read(column, length)] as const
          )
        )
      ]);
      return {
        status: Object.fromEntries(statusValues),
        labels: fields[0],
        validity: fields[1],
        columns: Object.fromEntries(fields[2])
      };
    },
    destroy() {
      compiled.destroy();
      parameterBuffer?.destroy();
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

type GPUResult = Awaited<ReturnType<ReturnType<typeof componentGraph>['readResult']>>;

function expectCompleteResult(result: GPUResult, scene: ComponentScene, options: Options) {
  const expected = computeRasterComponents(
    scene,
    options.connectivity ?? 4,
    options.labelMode ?? 'minimum-cell'
  );
  const capacity = options.capacity ?? scene.classes.length;
  const count = Math.min(capacity, expected.components.length);
  const overflow = Number(expected.components.length > capacity);
  const retained = expected.components.slice(0, count);
  expect(result.status).toMatchObject({
    count,
    componentCount: expected.components.length,
    requiredCount: expected.components.length,
    overflow,
    complete: 1 - overflow,
    converged: 1,
    iterationLimitReached: 0
  });
  expect(result.status['iterationCount']).toBeGreaterThan(0);
  expect(result.status['iterationCount']).toBeLessThanOrEqual(options.maximumIterations ?? 32);
  expect(result.labels).toEqual(expected.labels);
  expect(result.validity).toEqual(expected.validity);
  expect(result.columns['ids']).toEqual(retained.map(component => component.firstCell));
  expect(result.columns['classValues']).toEqual(retained.map(component => component.classValue));
  for (const name of [
    'cellCount',
    'minimumColumn',
    'minimumRow',
    'maximumColumn',
    'maximumRow',
    'touchesRasterEdge'
  ] as const) {
    expect(result.columns[name]).toEqual(retained.map(component => component[name]));
  }
  if (scene.values) {
    expect(result.columns['validCount']).toEqual(retained.map(component => component.validCount));
    for (const name of ['sum', 'mean'] as const) {
      for (const [index, component] of retained.entries()) {
        const actual = result.columns[name][index];
        const expectedValue = component[name];
        if (Number.isNaN(expectedValue)) {
          expect(actual).toBeNaN();
        } else {
          expect(Math.abs(actual - expectedValue)).toBeLessThanOrEqual(
            componentFloat32Error(component, name)
          );
        }
      }
    }
  }
}

it('GPURasterConnectedComponents distinguishes checkerboard connectivity and preserves labels on table overflow', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = checkerboardScene();
  for (const options of [
    {connectivity: 4 as const, capacity: 3},
    {connectivity: 8 as const, labelMode: 'dense' as const},
    {connectivity: 4 as const, labelMode: 'dense' as const, capacity: 0}
  ]) {
    const testGraph = componentGraph(device, scene, options);
    try {
      testGraph.submit();
      const result = await testGraph.readResult();
      expectCompleteResult(result, scene, options);
      if (options.connectivity === 4) expect(result.status['iterationCount']).toBe(1);
    } finally {
      testGraph.destroy();
    }
  }
});

it('GPURasterConnectedComponents treats the reserved unsigned category as missing', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 1,
    height: 1,
    classes: Uint32Array.of(0xffffffff),
    classValidity: Uint32Array.of(1)
  };
  for (const foregroundClasses of [undefined, Uint32Array.of(0xffffffff)]) {
    const testGraph = componentGraph(device, {...scene, foregroundClasses});
    try {
      testGraph.submit();
      const result = await testGraph.readResult();
      expect(result.labels).toEqual([GPU_RASTER_COMPONENT_NO_LABEL]);
      expect(result.validity).toEqual([0]);
      expect(result.status['componentCount']).toBe(0);
    } finally {
      testGraph.destroy();
    }
  }
});

it('GPURasterConnectedComponents retains a hole and reloads masks and foreground classes on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = ringScene();
  const options = {labelMode: 'dense' as const};
  const testGraph = componentGraph(device, scene, options);
  try {
    testGraph.submit();
    expectCompleteResult(await testGraph.readResult(), scene, options);
    scene.foregroundClasses![0] = -11;
    scene.classValidity![0] = 0;
    testGraph.write(testGraph.foregroundClasses!, scene.foregroundClasses!);
    testGraph.write(testGraph.classValidity!, scene.classValidity!);
    testGraph.submit();
    const replay = await testGraph.readResult();
    expectCompleteResult(replay, scene, options);
    expect(replay.columns['ids']).toEqual([1, 12]);
    scene.classValidity!.fill(0);
    testGraph.write(testGraph.classValidity!, scene.classValidity!);
    testGraph.submit();
    const empty = await testGraph.readResult();
    expectCompleteResult(empty, scene, options);
    expect(empty.status['iterationCount']).toBe(1);
  } finally {
    testGraph.destroy();
  }
});

it('GPURasterConnectedComponents keeps native classes above float32 integer precision and supports an empty allowlist', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 5,
    height: 1,
    classes: new Int32Array([-2147483648, -2147483648, 16777216, 16777217, 16777218]),
    classNoData: 16777218,
    values: new Float32Array([NaN, Infinity, 1, Infinity, 4])
  };
  for (const foregroundClasses of [undefined, new Int32Array(0)]) {
    const input = {...scene, foregroundClasses};
    const testGraph = componentGraph(device, input);
    try {
      testGraph.submit();
      expectCompleteResult(await testGraph.readResult(), input, {});
    } finally {
      testGraph.destroy();
    }
  }
});

it('GPURasterConnectedComponents matches the flood fill on a spiral and a long one-cell-wide snake', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const options = {maximumIterations: 64, capacity: 1};
  for (const scene of [spiralScene(), snakeScene()]) {
    const testGraph = componentGraph(device, scene, options);
    try {
      testGraph.submit();
      const result = await testGraph.readResult();
      expectCompleteResult(result, scene, options);
      expect(result.status['iterationCount']).toBeGreaterThan(1);
    } finally {
      testGraph.destroy();
    }
  }
});

it('GPURasterConnectedComponents publishes a coherent partial forest after one snake round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = snakeScene();
  const testGraph = componentGraph(device, scene, {maximumIterations: 1});
  try {
    testGraph.submit();
    const result = await testGraph.readResult();
    const expected = computeRasterComponents(scene, 4, 'minimum-cell');
    expect(result.status).toMatchObject({
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0,
      overflow: 0
    });
    expect(result.validity).toEqual(expected.validity);
    const populations = new Map<number, number>();
    for (const [index, label] of result.labels.entries()) {
      if (!expected.validity[index]) {
        expect(label).toBe(GPU_RASTER_COMPONENT_NO_LABEL);
      } else {
        expect(label).toBeLessThanOrEqual(index);
        expect(result.labels[label]).toBe(label);
        expect(scene.classes[label]).toBe(scene.classes[index]);
        populations.set(label, (populations.get(label) ?? 0) + 1);
      }
    }
    const ids = [...populations.keys()].sort((first, second) => first - second);
    expect(result.status['componentCount']).toBe(GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE);
    expect(result.status['requiredCount']).toBe(ids.length);
    expect(result.status['count']).toBe(ids.length);
    expect(result.columns['ids']).toEqual(ids);
    expect(result.columns['cellCount']).toEqual(ids.map(id => populations.get(id)));
  } finally {
    testGraph.destroy();
  }
});

it('GPURasterConnectedComponents keeps the exact count unavailable when two hooks compete', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 2,
    height: 2,
    classes: Uint32Array.of(99, 7, 7, 7),
    classNoData: 99
  };
  expect(computeRasterComponents(scene, 4, 'minimum-cell').components).toHaveLength(1);
  const testGraph = componentGraph(device, scene, {maximumIterations: 1, capacity: 1});
  try {
    testGraph.submit();
    const result = await testGraph.readResult();
    const requiredCount = result.status['requiredCount'];
    // Both one and two partial groups can occur because the two hooks compete for cell 3.
    expect([1, 2]).toContain(requiredCount);
    expect(result.status).toMatchObject({
      count: 1,
      componentCount: GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE,
      overflow: Number(requiredCount > 1),
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0
    });
  } finally {
    testGraph.destroy();
  }
});

it('GPURasterConnectedComponents joins disjoint edges in one round and replays a topology mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 5,
    height: 1,
    classes: Uint32Array.of(7, 7, 99, 7, 7),
    classNoData: 99,
    classValidity: Uint32Array.of(1, 1, 1, 1, 1),
    values: Float32Array.of(2, 4, 0, 100, 200)
  };
  const testGraph = componentGraph(device, scene, {maximumIterations: 1, capacity: 1});
  try {
    for (const maskSecondCell of [false, true]) {
      scene.classValidity[1] = Number(!maskSecondCell);
      testGraph.write(testGraph.classValidity!, scene.classValidity);
      testGraph.submit();
      const result = await testGraph.readResult();
      expect(result.labels).toEqual([
        0,
        maskSecondCell ? GPU_RASTER_COMPONENT_NO_LABEL : 0,
        GPU_RASTER_COMPONENT_NO_LABEL,
        3,
        3
      ]);
      expect(result.validity).toEqual([1, Number(!maskSecondCell), 0, 1, 1]);
      expect(result.status).toMatchObject({
        count: 1,
        requiredCount: 2,
        overflow: 1,
        componentCount: GPU_RASTER_COMPONENT_COUNT_UNAVAILABLE,
        iterationCount: 1,
        converged: 0,
        iterationLimitReached: 1,
        complete: 0
      });
      expect(result.columns).toMatchObject({
        ids: [0],
        cellCount: [maskSecondCell ? 1 : 2],
        validCount: [maskSecondCell ? 1 : 2],
        sum: [maskSecondCell ? 2 : 6],
        mean: [maskSecondCell ? 2 : 3]
      });
    }
    scene.classValidity[4] = 0;
    testGraph.write(testGraph.classValidity!, scene.classValidity);
    testGraph.submit();
    expectCompleteResult(await testGraph.readResult(), scene, {maximumIterations: 1, capacity: 1});
  } finally {
    testGraph.destroy();
  }
});

it('GPURasterConnectedComponents compares float32 nodata and allows rounding under cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const nodata = {
    width: 1,
    height: 1,
    classes: Uint32Array.of(7),
    values: Float32Array.of(0.1),
    valueNoData: 0.1
  };
  const cancellation = {
    width: 3,
    height: 1,
    classes: Uint32Array.of(7, 7, 7),
    values: Float32Array.of(16777216, -16777216, 1)
  };
  const exactCancellation = {...cancellation, values: Float32Array.of(16777216, -16777216, 8)};
  for (const scene of [nodata, cancellation, exactCancellation]) {
    const testGraph = componentGraph(device, scene);
    try {
      testGraph.submit();
      const result = await testGraph.readResult();
      expectCompleteResult(result, scene, {});
      if (scene === nodata) {
        expect(result.columns).toMatchObject({validCount: [0], sum: [0], mean: [NaN]});
      }
      if (scene === exactCancellation) {
        expect(result.columns['sum']).toEqual([8]);
      }
    } finally {
      testGraph.destroy();
    }
  }
});

it('GPURasterConnectedComponents marks a mean unavailable when the reduction produced infinity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const view = <Format extends 'uint32' | 'sint32' | 'float32'>(format: Format, length: number) => {
    const buffer = createOutputBuffer(device, length);
    const result = importGraphBuffer(
      graph,
      `value-mean-view-${buffers.size}`,
      buffer,
      format,
      length
    );
    buffers.set(result, buffer);
    return result;
  };
  const output = createComponentTestOutput(view, 'uint32', 2, 2, true);
  const {validCount, sum, mean} = output.components.values!;
  try {
    const sample = 2 ** 127;
    // Supply the reduction result directly, since WGSL permits an indeterminate result on overflow.
    buffers.get(sum)!.write(Float32Array.of(sample + sample, 8));
    buffers.get(validCount)!.write(Uint32Array.of(2, 2));
    const contributor = new GPURasterConnectedComponents({
      id: 'value-mean',
      grid: componentGrid(2, 1),
      input: {
        id: 'classes',
        format: 'uint32',
        storage: {kind: 'buffer', values: view('uint32', 2)}
      },
      valueBand: {
        id: 'values',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', 2)}
      },
      output
    });
    graph.add(
      contributor.getCommandNodes(graph).find(node => node.id === 'value-mean-value-means')!
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      expect(await readFloat32(buffers.get(mean)!)).toEqual([NaN, 4]);
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers.values()) buffer.destroy();
  }
});

it('GPURasterConnectedComponents replays class nodata, value nodata and calibration from packed parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {
    width: 4,
    height: 1,
    classes: Int32Array.of(-2, -2, 7, 7),
    values: Float32Array.of(1, 2, 0.1, 4),
    classNoData: -2,
    valueNoData: 0.1
  };
  const testGraph = componentGraph(device, scene, {perFrameParameters: true});
  try {
    testGraph.submit();
    const first = await testGraph.readResult();
    expectCompleteResult(first, scene, {});
    expect(first.columns).toMatchObject({ids: [2], validCount: [1], sum: [4], mean: [4]});

    const changed = {...scene, classNoData: 7, valueNoData: 2, valueScale: 2, valueOffset: -1};
    testGraph.writeParameters({
      classNoDataValue: changed.classNoData,
      valueNoDataValue: changed.valueNoData,
      valueScale: changed.valueScale,
      valueOffset: changed.valueOffset
    });
    testGraph.submit();
    const second = await testGraph.readResult();
    expectCompleteResult(second, changed, {});
    expect(second.columns).toMatchObject({ids: [0], validCount: [1], sum: [1], mean: [1]});

    testGraph.writeParameters({});
    testGraph.submit();
    const third = await testGraph.readResult();
    expectCompleteResult(third, {...scene, classNoData: undefined, valueNoData: undefined}, {});
    expect(third.columns).toMatchObject({ids: [0, 2], validCount: [2, 2]});
  } finally {
    testGraph.destroy();
  }
});
