// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPURasterZonalDistributionParameterValues,
  GPURasterZonalDistribution
} from '../../../src/raster-analysis/raster-zonal-distribution/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computeDistributionOnCPU,
  type DistributionScene,
  METADATA_ROUNDING_SCENES,
  NO_ZONE,
  SMALL_DISTRIBUTION_SCENE
} from './raster-zonal-distribution-oracle';

function createFixture(
  device: Device,
  scene: DistributionScene,
  storageKind: 'buffer' | 'texture' = 'buffer'
) {
  const graph = new GPUCommandGraph(device);
  const resources: (Buffer | Texture)[] = [];
  function input<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    const buffer = createInputBuffer(device, data);
    resources.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
  }
  function output<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    // Nonzero element offsets and sentinel padding detect writes outside the declared resource.
    const buffer = createOutputBuffer(device, length + 2);
    buffer.write(new Uint32Array(length + 2).fill(0x12345678));
    resources.push(buffer);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    const view = graph.createDataView(handle, {format, length, byteOffset: 4});
    return {buffer, view};
  }
  function createValueBand(validity: GraphDataView<'uint32'>): GPURasterBand<'float32'> {
    const metadata = {
      id: 'observations',
      format: 'float32',
      validity,
      noDataValue: scene.noDataValue,
      scale: scene.scale,
      offset: scene.offset
    } as const;
    if (storageKind === 'buffer') {
      return {
        ...metadata,
        storage: {kind: 'buffer', values: input('values', 'float32', scene.values).view}
      };
    }
    const description = {
      id: 'values-texture',
      format: 'r32float',
      width: scene.width,
      height: scene.height,
      usage: Texture.SAMPLE | Texture.COPY_DST
    } as const;
    const texture = device.createTexture(description);
    resources.push(texture);
    texture.writeData(scene.values);
    const handle = graph.importTexture(description, texture);
    return {
      ...metadata,
      storage: {kind: 'texture', view: graph.createTextureView(handle, {mipLevelCount: 1})}
    };
  }
  try {
    const zones = input('zones', 'uint32', scene.zones);
    const mask = input('mask', 'uint32', scene.mask);
    const edges = input('edges', 'float32', scene.edges);
    const parameters = input(
      'parameters',
      'uint32',
      getGPURasterZonalDistributionParameterValues(scene.ignoredZone)
    );
    const producer = input('producer', 'uint32', Uint32Array.of(0));
    const otherProducer = input('other-producer', 'uint32', Uint32Array.of(0));
    const histogram = output('histogram', 'uint32', scene.zoneCapacity * (scene.edges.length - 1));
    const median = output('median', 'float32', scene.zoneCapacity);
    const majority = output('majority', 'float32', scene.zoneCapacity);
    const validity = output('validity', 'uint32', scene.zoneCapacity);
    const validCount = output('valid-count', 'uint32', scene.zoneCapacity);
    const complete = output('complete', 'uint32', 1);
    const overflow = output('overflow', 'uint32', 1);
    const invalidInput = output('invalid-input', 'uint32', 1);
    const inputIncomplete = output('input-incomplete', 'uint32', 1);
    graph.add(
      new GPURasterZonalDistribution({
        grid: {
          width: scene.width,
          height: scene.height,
          affine: [2, 1, 70, 1, -2, 10],
          pixelInterpretation: 'area'
        },
        zones: zones.view,
        zoneCapacity: scene.zoneCapacity,
        parameters: parameters.view,
        values: createValueBand(mask.view),
        histogramEdges: edges.view,
        producerOverflow: producer.view,
        incompleteSources: [otherProducer.view],
        output: {
          histogram: histogram.view,
          median: median.view,
          majority: majority.view,
          validity: validity.view,
          validCount: validCount.view,
          status: {
            complete: complete.view,
            overflow: overflow.view,
            invalidInput: invalidInput.view,
            inputIncomplete: inputIncomplete.view
          }
        }
      })
    );
    const compiled = graph.compile();
    const readOutput = async ({
      buffer,
      view
    }: {
      buffer: Buffer;
      view: typeof median.view | typeof histogram.view;
    }) => {
      const read = view.format === 'float32' ? readFloat32 : readUint32;
      const words = await read(buffer, view.length + 2);
      const expectedPadding =
        view.format === 'float32'
          ? new Float32Array(Uint32Array.of(0x12345678).buffer)[0]
          : 0x12345678;
      expect(words[0]).toBe(expectedPadding);
      expect(words[view.length + 1]).toBe(expectedPadding);
      return words.slice(1, -1);
    };
    return {
      edges: edges.buffer,
      zones: zones.buffer,
      parameters: parameters.buffer,
      producer: producer.buffer,
      otherProducer: otherProducer.buffer,
      async readMedianWords() {
        return (await readUint32(median.buffer, median.view.length + 2)).slice(1, -1);
      },
      async read() {
        submitGraph(device, compiled);
        return {
          histogram: await readOutput(histogram),
          median: await readOutput(median),
          majority: await readOutput(majority),
          validity: await readOutput(validity),
          validCount: await readOutput(validCount),
          complete: (await readOutput(complete))[0],
          overflow: (await readOutput(overflow))[0],
          invalidInput: (await readOutput(invalidInput))[0],
          inputIncomplete: (await readOutput(inputIncomplete))[0]
        };
      },
      destroy() {
        compiled.destroy();
        for (const resource of resources) resource.destroy();
      }
    };
  } catch (error) {
    for (const resource of resources) resource.destroy();
    throw error;
  }
}

it('matches the oracle on irregular edges, excluded values, ties, empty zones and replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = SMALL_DISTRIBUTION_SCENE;
  const fixture = createFixture(device, scene);
  try {
    expect(await fixture.read()).toEqual(computeDistributionOnCPU(scene));

    const cleanZones = scene.zones.slice();
    cleanZones[15] = scene.ignoredZone;
    cleanZones[17] = scene.ignoredZone;
    fixture.zones.write(cleanZones);
    const cleanScene = {...scene, zones: cleanZones};
    expect(await fixture.read()).toEqual(computeDistributionOnCPU(cleanScene));

    const invalidEdges = Float32Array.of(-8, 0, -0, 10);
    fixture.edges.write(invalidEdges);
    expect(await fixture.read()).toEqual(
      computeDistributionOnCPU({...cleanScene, edges: invalidEdges})
    );

    const newEdges = Float32Array.of(-20, -2, 2, 8);
    fixture.edges.write(newEdges);
    fixture.otherProducer.write(Uint32Array.of(2));
    expect(await fixture.read()).toEqual(
      computeDistributionOnCPU({...cleanScene, edges: newEdges}, 1)
    );

    fixture.otherProducer.write(Uint32Array.of(0));
    fixture.producer.write(Uint32Array.of(1));
    expect(await fixture.read()).toEqual(
      computeDistributionOnCPU({...cleanScene, edges: newEdges}, 1)
    );

    fixture.producer.write(Uint32Array.of(0));
    const unassignedZones = new Uint32Array(scene.zones.length).fill(scene.ignoredZone);
    fixture.zones.write(unassignedZones);
    expect(await fixture.read()).toEqual(
      computeDistributionOnCPU({...scene, edges: newEdges, zones: unassignedZones})
    );
  } finally {
    fixture.destroy();
  }
});

it('reports the all-ones zone as overflow and replays parameter changes between background IDs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: DistributionScene = {
    width: 2,
    height: 1,
    zoneCapacity: 2,
    zones: Uint32Array.of(1, NO_ZONE),
    values: Float32Array.of(4, 6),
    mask: Uint32Array.of(1, 1),
    edges: Float32Array.of(0, 7),
    ignoredZone: 0
  };
  const fixture = createFixture(device, scene);
  try {
    const withOverflow = await fixture.read();
    expect([withOverflow.overflow, withOverflow.complete]).toEqual([1, 0]);
    expect(withOverflow.validCount).toEqual([0, 1]);

    fixture.zones.write(Uint32Array.of(0, 1));
    const ignoringZero = await fixture.read();
    expect([ignoringZero.overflow, ignoringZero.complete]).toEqual([0, 1]);
    expect(ignoringZero.histogram).toEqual([0, 1]);
    expect(ignoringZero.median).toEqual([NaN, 6]);

    fixture.parameters.write(getGPURasterZonalDistributionParameterValues(1));
    const ignoringOne = await fixture.read();
    expect([ignoringOne.overflow, ignoringOne.complete]).toEqual([0, 1]);
    expect(ignoringOne.histogram).toEqual([1, 0]);
    expect(ignoringOne.median).toEqual([4, NaN]);
    expect(ignoringOne.majority).toEqual([4, NaN]);
  } finally {
    fixture.destroy();
  }
});

it('keeps sorted value order through radix sorting and finds runs across workgroups', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximum = Math.fround(3.4028234663852886e38);
  const zones = new Uint32Array(324);
  zones.set([1, 1, 2, 2], 320);
  const values = new Float32Array(324);
  values.fill(1, 0, 170);
  values.fill(-0, 170, 245);
  values.set([maximum, maximum / 2, -2, 2 + 2 ** -22], 320);
  const scene: DistributionScene = {
    width: 18,
    height: 18,
    zones,
    values,
    mask: new Uint32Array(324).fill(1),
    zoneCapacity: 3,
    edges: Float32Array.of(-1, -0, 1, maximum)
  };
  const fixture = createFixture(device, scene);
  try {
    const result = await fixture.read();
    expect(result).toEqual(computeDistributionOnCPU(scene));
    // Sorted ones occupy [150, 320). A run clipped at 256 has only 106 rows and loses to zero.
    expect(result.majority[0]).toBe(1);
    expect(result.validCount[0]).toBe(320);
    expect(result.median[1]).toBe(Math.fround((maximum + maximum / 2) / 2));
    // The grouped linear quantile's high - low intermediate would round to 4 and give zero.
    expect(result.median[2]).toBe(2 ** -23);
  } finally {
    fixture.destroy();
  }
});

it('writes finite midpoint words at both float32 extremes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const samples = Uint32Array.of(
    0x7f7fffff,
    0x7effffff,
    0xff7fffff,
    0xfeffffff,
    0x7f7fffff,
    0x00800000
  );
  const scene: DistributionScene = {
    width: 6,
    height: 1,
    zoneCapacity: 3,
    zones: Uint32Array.of(0, 0, 1, 1, 2, 2),
    values: new Float32Array(samples.buffer),
    mask: new Uint32Array(6).fill(1),
    edges: Float32Array.of(-1, 1)
  };
  const fixture = createFixture(device, scene);
  try {
    expect(await fixture.read()).toEqual(computeDistributionOnCPU(scene));
    // ±0.75 times the largest finite value, then its half rounded beside a tiny operand.
    expect(await fixture.readMedianWords()).toEqual([0x7f3fffff, 0xff3fffff, 0x7effffff]);
  } finally {
    fixture.destroy();
  }
});

it('permits the documented flush of a subnormal even-sample midpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: DistributionScene = {
    width: 2,
    height: 1,
    zoneCapacity: 1,
    zones: Uint32Array.of(0, 0),
    values: Float32Array.of(-(2 ** -126), 2 ** -126 + 2 ** -148),
    mask: Uint32Array.of(1, 1),
    edges: Float32Array.of(-1, 1)
  };
  expect(computeDistributionOnCPU(scene).median).toEqual([2 ** -149]);
  const fixture = createFixture(device, scene);
  try {
    const result = await fixture.read();
    expect(result.validCount).toEqual([2]);
    expect(result.validity).toEqual([1]);
    expect(result.complete).toBe(1);
    const [medianWord] = await fixture.readMedianWords();
    expect([0x00000000, 0x00000001]).toContain(medianWord);
  } finally {
    fixture.destroy();
  }
});

it('uses float32-rounded no-data and calibration metadata on the GPU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [index, scene] of METADATA_ROUNDING_SCENES.entries()) {
    const fixture = createFixture(device, scene);
    try {
      const result = await fixture.read();
      expect(result).toEqual(computeDistributionOnCPU(scene));
      expect(result.validCount).toEqual(index === 0 ? [0] : [1]);
      expect(result.median).toEqual(index === 0 ? [NaN] : [0]);
    } finally {
      fixture.destroy();
    }
  }
});

it('publishes a median-only singleton and certifies range loss without an overflow destination', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const zones = createInputBuffer(device, Uint32Array.of(0));
  const values = createInputBuffer(device, Float32Array.of(-6));
  const median = createOutputBuffer(device, 1);
  const complete = createOutputBuffer(device, 1);
  const compiled = (() => {
    try {
      graph.add(
        new GPURasterZonalDistribution({
          grid: {width: 1, height: 1, affine: [1, 0, 0, 0, 1, 0], pixelInterpretation: 'area'},
          zones: importGraphBuffer(graph, 'zones', zones, 'uint32'),
          values: {
            id: 'values',
            format: 'float32',
            storage: {kind: 'buffer', values: importGraphBuffer(graph, 'values', values, 'float32')}
          },
          zoneCapacity: 1,
          output: {
            median: importGraphBuffer(graph, 'median', median, 'float32'),
            status: {complete: importGraphBuffer(graph, 'complete', complete, 'uint32')}
          }
        })
      );
      return graph.compile();
    } catch (error) {
      for (const buffer of [zones, values, median, complete]) buffer.destroy();
      throw error;
    }
  })();
  try {
    submitGraph(device, compiled);
    expect(await readFloat32(median)).toEqual([-6]);
    expect(await readUint32(complete)).toEqual([1]);
    zones.write(Uint32Array.of(1));
    submitGraph(device, compiled);
    expect(await readFloat32(median)).toEqual([NaN]);
    expect(await readUint32(complete)).toEqual([0]);
  } finally {
    compiled.destroy();
    for (const buffer of [zones, values, median, complete]) buffer.destroy();
  }
});

it('orders calibrated values and excludes the raw no-data value before applying scale and offset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {...SMALL_DISTRIBUTION_SCENE, scale: -2, offset: 4};
  for (const storage of ['buffer', 'texture'] as const) {
    const fixture = createFixture(device, scene, storage);
    try {
      const result = await fixture.read();
      expect(result).toEqual(computeDistributionOnCPU(scene));
      expect(result.median).toEqual([4, -12, 2, NaN]);
      expect(result.majority).toEqual([4, -12, -4, NaN]);
    } finally {
      fixture.destroy();
    }
  }
});
