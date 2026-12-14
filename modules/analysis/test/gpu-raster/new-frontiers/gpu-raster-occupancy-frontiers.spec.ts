// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterOccupancyFrontiersParameterValues,
  GPURasterOccupancyFrontiers
} from '../../../src/raster-analysis/connected-components/frontiers/index';
import {GPURasterConnectedComponents} from '../../../src/raster-analysis/connected-components/index';
import {createComponentTestOutput} from '../connected-components/connected-components-oracle';
import {createOutputBuffer, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createFrontierTestOutput,
  enumerateFrontiers,
  frontierGrid,
  frontierScene,
  type FrontierScene
} from './occupancy-frontiers-oracle';

const MISSING = 0xffffffff;
const BEFORE_VIEW = 0xabcdef01;
const AFTER_VIEW = 0xabcdef02;
const WORD_BYTES = Uint32Array.BYTES_PER_ELEMENT;

type Options = {
  connectivity: 4 | 8;
  capacity: number;
  maximumIterations?: number;
  useComponentLabelsAsSourceIds?: boolean;
  parameterizedNoData?: boolean;
};

function createFrontierGraph(device: Device, scene: FrontierScene, options: Options) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<GraphDataView, Buffer>();
  const {width, height} = scene;
  const cellCount = width * height;
  let serial = 0;
  const createView = <Format extends 'uint32' | 'sint32' | 'float32'>(
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length + 2);
    const initial = new Uint32Array(length + 2);
    initial[0] = BEFORE_VIEW;
    initial[length + 1] = AFTER_VIEW;
    buffer.write(initial);
    const backing = importGraphBuffer(graph, `frontier-view-${serial++}`, buffer, format);
    const view = graph.createDataView(backing.buffer, {format, length, byteOffset: WORD_BYTES});
    buffers.set(view, buffer);
    return view;
  };
  const view = (length: number) => createView('uint32', length);
  const write = (destination: GraphDataView<'uint32'>, values: Uint32Array) => {
    if (values.length > 0) buffers.get(destination)!.write(values, destination.byteOffset);
  };
  const read = async (
    source: GraphDataView<'uint32'>,
    length = source.length
  ): Promise<number[]> => {
    if (length === 0) return [];
    const start = source.byteOffset / WORD_BYTES;
    const storage = await readUint32(buffers.get(source)!, start + length);
    return storage.slice(start);
  };
  const upload = (values: Uint32Array) => {
    const destination = view(values.length);
    write(destination, values);
    return destination;
  };

  const occupancy = upload(scene.occupancy);
  const validity = scene.validity && upload(scene.validity);
  const input = {
    id: 'occupancy',
    format: 'uint32' as const,
    storage: {kind: 'buffer' as const, values: occupancy},
    validity,
    noDataValue: scene.noDataValue
  };
  const grid = frontierGrid(width, height);
  const existing = options.useComponentLabelsAsSourceIds
    ? createComponentTestOutput(createView, 'uint32', cellCount, cellCount, false)
    : undefined;
  if (existing) {
    graph.add(
      new GPURasterConnectedComponents({id: 'existing-components', grid, input, output: existing})
    );
  }

  const sourceIds = scene.sourceIds && upload(scene.sourceIds);
  const parameters = options.parameterizedNoData
    ? upload(getGPURasterOccupancyFrontiersParameterValues(scene.noDataValue))
    : undefined;
  const output = createFrontierTestOutput(view, cellCount, options.capacity);
  graph.add(
    new GPURasterOccupancyFrontiers({
      grid,
      input,
      sourceIds: existing?.labels ?? sourceIds,
      parameters,
      connectivity: options.connectivity,
      maximumIterations: options.maximumIterations,
      output
    })
  );
  const compiled = graph.compile();
  return {
    submit: () => submitGraph(device, compiled),
    update(scene: FrontierScene) {
      write(occupancy, scene.occupancy);
      if (validity && scene.validity) write(validity, scene.validity);
      if (sourceIds && scene.sourceIds) write(sourceIds, scene.sourceIds);
      if (parameters) {
        write(parameters, getGPURasterOccupancyFrontiersParameterValues(scene.noDataValue));
      }
    },
    readOccupancy: () => read(occupancy),
    readValidity: () => validity && read(validity),
    readExisting: () => existing && read(existing.labels),
    async expectDestinationCanaries() {
      const {frontiers} = output;
      const destinations = [
        output.labels,
        output.validity,
        frontiers.ids,
        frontiers.cellCount,
        frontiers.sourceIds,
        ...Object.values(frontiers.status)
      ];
      for (const destination of destinations) {
        const storage = await readUint32(buffers.get(destination)!);
        expect([storage[0], storage[destination.length + 1]]).toEqual([BEFORE_VIEW, AFTER_VIEW]);
      }
    },
    async readResult() {
      const {ids, cellCount, sourceIds, status} = output.frontiers;
      const words = Object.fromEntries(
        await Promise.all(
          Object.entries(status).map(async ([name, word]) => [name, (await read(word))[0]] as const)
        )
      );
      const count = words['count'];
      expect(count).toBeLessThanOrEqual(options.capacity);
      const [labels, frontierValidity, representatives, sizes, representativeSourceIds] =
        await Promise.all([
          read(output.labels),
          read(output.validity),
          read(ids, count),
          read(cellCount, count),
          read(sourceIds, count)
        ]);
      return {
        status: words,
        labels,
        validity: frontierValidity,
        ids: representatives,
        sizes,
        sourceIds: representativeSourceIds
      };
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers.values()) buffer.destroy();
    }
  };
}

type Result = Awaited<ReturnType<ReturnType<typeof createFrontierGraph>['readResult']>>;

function expectConvergedFrontiers(result: Result, scene: FrontierScene, options: Options): void {
  const expected = enumerateFrontiers(scene, options.connectivity);
  const requiredCount = expected.frontiers.length;
  const overflow = Number(requiredCount > options.capacity);
  const live = expected.frontiers.slice(0, options.capacity);
  expect(result.labels).toEqual(expected.labels);
  expect(result.validity).toEqual(expected.validity);
  expect(result.ids).toEqual(live.map(region => region.id));
  expect(result.sizes).toEqual(live.map(region => region.cellCount));
  expect(result.sourceIds).toEqual(live.map(region => region.sourceId));
  expect(result.status).toMatchObject({
    count: live.length,
    requiredCount,
    overflow,
    componentCount: requiredCount,
    converged: 1,
    iterationLimitReached: 0,
    complete: 1 - overflow
  });
  expect(result.status['iterationCount']).toBeGreaterThan(0);
  expect(result.status['iterationCount']).toBeLessThanOrEqual(options.maximumIterations ?? 32);
}

it('matches the CPU on fully explored, sealed, diagonal and edge cases', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cases = [
    {scene: frontierScene(['..', '.#']), connectivity: 4 as const},
    {scene: frontierScene(['.....', '.###.', '.#?#.', '.###.', '.....']), connectivity: 8 as const},
    {scene: frontierScene(['?#', '#.']), connectivity: 4 as const},
    {scene: frontierScene(['?#', '#.']), connectivity: 8 as const},
    {scene: frontierScene(['?.', '.?']), connectivity: 4 as const},
    {scene: frontierScene(['?.', '.?']), connectivity: 8 as const},
    {scene: frontierScene(['##.', '?##']), connectivity: 8 as const}
  ];
  for (const {scene, connectivity} of cases) {
    const options = {connectivity, capacity: scene.occupancy.length};
    const fixture = createFrontierGraph(device, scene, options);
    try {
      fixture.submit();
      expectConvergedFrontiers(await fixture.readResult(), scene, options);
      expect(await fixture.readOccupancy()).toEqual(Array.from(scene.occupancy));
    } finally {
      fixture.destroy();
    }
  }
});

it('retains the lowest representative rows on overflow, including a zero-capacity table', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = frontierScene(['..?#.', '#.?##', '.##?.']);
  scene.sourceIds = Uint32Array.from(scene.occupancy, (_, index) => 0xf1234567 - 9 * index);
  for (const capacity of [2, 1, 0]) {
    const options = {connectivity: 4 as const, capacity};
    const fixture = createFrontierGraph(device, scene, options);
    try {
      fixture.submit();
      expectConvergedFrontiers(await fixture.readResult(), scene, options);
    } finally {
      fixture.destroy();
    }
  }
});

it('replays masks and source IDs in packed subviews and preserves destination canaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: FrontierScene = {
    width: 4,
    height: 1,
    occupancy: Uint32Array.of(0, 0, 9, 0),
    validity: Uint32Array.of(7, 0, 7, 1),
    noDataValue: 9,
    sourceIds: Uint32Array.of(0xfabcdef0, 123, 789, 64)
  };
  const options = {connectivity: 4 as const, capacity: 4};
  const fixture = createFrontierGraph(device, scene, options);
  try {
    fixture.submit();
    expectConvergedFrontiers(await fixture.readResult(), scene, options);
    await fixture.expectDestinationCanaries();

    const replay = {
      ...scene,
      validity: Uint32Array.of(7, 1, 7, 1),
      sourceIds: Uint32Array.of(0, 34, 56, 78)
    };
    fixture.update(replay);
    fixture.submit();
    expectConvergedFrontiers(await fixture.readResult(), replay, options);

    const explored = {...replay, occupancy: Uint32Array.of(0, 0, 1, 0)};
    fixture.update(explored);
    fixture.submit();
    expectConvergedFrontiers(await fixture.readResult(), explored, options);
    expect(await fixture.readOccupancy()).toEqual(Array.from(explored.occupancy));
    expect(await fixture.readValidity()).toEqual(Array.from(explored.validity!));
    await fixture.expectDestinationCanaries();
  } finally {
    fixture.destroy();
  }
});

it('changes and disables native nodata through the same compiled graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: FrontierScene = {
    width: 2,
    height: 1,
    occupancy: Uint32Array.of(0, 9),
    noDataValue: 9
  };
  const options = {connectivity: 4 as const, capacity: 2, parameterizedNoData: true};
  const fixture = createFrontierGraph(device, scene, options);
  try {
    fixture.submit();
    const first = await fixture.readResult();
    expectConvergedFrontiers(first, scene, options);
    expect(first.validity).toEqual([1, 0]);

    const differentWord = {...scene, noDataValue: 8};
    fixture.update(differentWord);
    fixture.submit();
    const second = await fixture.readResult();
    expectConvergedFrontiers(second, differentWord, options);
    expect(second.validity).toEqual([0, 0]);

    const disabled = {...scene, occupancy: Uint32Array.of(0, MISSING), noDataValue: undefined};
    fixture.update(disabled);
    fixture.submit();
    const third = await fixture.readResult();
    expectConvergedFrontiers(third, disabled, options);
    expect(third.validity).toEqual([1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves preceding occupancy component labels and uses them as source IDs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = frontierScene(['..?', '#..']);
  const options = {connectivity: 4 as const, capacity: 2, useComponentLabelsAsSourceIds: true};
  const existing = [0, 0, MISSING, 3, 0, 0];
  const fixture = createFrontierGraph(device, scene, options);
  try {
    fixture.submit();
    expectConvergedFrontiers(
      await fixture.readResult(),
      {...scene, sourceIds: Uint32Array.from(existing)},
      options
    );
    expect(await fixture.readOccupancy()).toEqual(Array.from(scene.occupancy));
    expect(await fixture.readExisting()).toEqual(existing);
  } finally {
    fixture.destroy();
  }
});

it('publishes the mask and current partition when the round budget is exhausted', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = frontierScene(['??', '..']);
  const options = {connectivity: 4 as const, capacity: 1, maximumIterations: 1};
  const fixture = createFrontierGraph(device, scene, options);
  try {
    fixture.submit();
    const result = await fixture.readResult();
    expect(result.validity).toEqual(enumerateFrontiers(scene, 4).validity);
    expect(result.labels).toEqual([MISSING, MISSING, 2, 2]);
    expect(result.ids).toEqual([2]);
    expect(result.sizes).toEqual([2]);
    expect(result.sourceIds).toEqual([2]);
    expect(result.status).toEqual({
      count: 1,
      requiredCount: 1,
      overflow: 0,
      componentCount: MISSING,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('clears overflow and exhaustion on replay and counts a stabilization round', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = frontierScene(['??', '..']);
  const limitedOptions = {connectivity: 4 as const, capacity: 0, maximumIterations: 1};
  const limited = createFrontierGraph(device, scene, limitedOptions);
  try {
    limited.submit();
    const exhausted = await limited.readResult();
    expect(exhausted.status).toEqual({
      count: 0,
      requiredCount: 1,
      overflow: 1,
      componentCount: MISSING,
      converged: 0,
      iterationCount: 1,
      iterationLimitReached: 1,
      complete: 0
    });
    const explored = frontierScene(['##', '..']);
    limited.update(explored);
    limited.submit();
    const replay = await limited.readResult();
    expectConvergedFrontiers(replay, explored, limitedOptions);
    expect(replay.status['iterationCount']).toBe(1);
    await limited.expectDestinationCanaries();
  } finally {
    limited.destroy();
  }

  const sufficientOptions = {connectivity: 4 as const, capacity: 1, maximumIterations: 2};
  const sufficient = createFrontierGraph(device, scene, sufficientOptions);
  try {
    sufficient.submit();
    const result = await sufficient.readResult();
    expectConvergedFrontiers(result, scene, sufficientOptions);
    expect(result.status['iterationCount']).toBe(2);
  } finally {
    sufficient.destroy();
  }
});
