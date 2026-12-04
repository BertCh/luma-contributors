// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterSpatialSuperResolution,
  type GPURasterSpatialSuperResolutionProps
} from '../../../src/raster-analysis/image-height-surface/spatial-super-resolution/gpu-raster-spatial-super-resolution';
import {getGPURasterSpatialSuperResolutionParameterValues} from '../../../src/raster-analysis/image-height-surface/spatial-super-resolution/spatial-super-resolution-parameters';
import {getGPURepresentationErrorReportParameterValues} from '../../../src/raster-analysis/representation-error/representation-error-parameters';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CENTER_IMPULSE,
  computeSpatialSuperResolutionOracle,
  CONSTANT_FIELD,
  DISTINCT_PHASE_COEFFICIENTS,
  LINEAR_RAMP,
  PHASE_COEFFICIENTS
} from './spatial-super-resolution-oracle';

function createFixture(device: Device, grid: GPURasterMetadata, outputCount: number) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const addBuffer = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const input = (data: Float32Array | Uint32Array) => addBuffer(createInputBuffer(device, data));
  const allocate = (length: number) => addBuffer(createOutputBuffer(device, length));
  const source = allocate(grid.width * grid.height); // readable to verify the source stayed intact
  const sourceValidity = input(new Uint32Array(grid.width * grid.height).fill(7));
  const parameters = input(
    getGPURasterSpatialSuperResolutionParameterValues({
      coefficients: PHASE_COEFFICIENTS,
      maximumAbsoluteResidual: 2
    })
  );
  const values = allocate(outputCount);
  const validity = allocate(outputCount);
  const synthesized = allocate(outputCount);
  const complete = allocate(1);
  const approximation = allocate(1);
  const props: GPURasterSpatialSuperResolutionProps = {
    grid,
    source: {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: importGraphBuffer(graph, 'source', source, 'float32')},
      validity: importGraphBuffer(graph, 'source-validity', sourceValidity, 'uint32'),
      noDataValue: 0.1
    },
    parameters: importGraphBuffer(graph, 'parameters', parameters, 'float32'),
    output: {
      values: importGraphBuffer(graph, 'values', values, 'float32'),
      validity: importGraphBuffer(graph, 'validity', validity, 'uint32'),
      synthesized: importGraphBuffer(graph, 'synthesized', synthesized, 'uint32'),
      status: {
        complete: importGraphBuffer(graph, 'complete', complete, 'uint32'),
        approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32')
      }
    }
  };
  return {
    graph,
    input,
    allocate,
    props,
    source,
    sourceValidity,
    parameters,
    values,
    validity,
    synthesized,
    complete,
    async verify(expected: ReturnType<typeof computeSpatialSuperResolutionOracle>) {
      expect(await readUint32(complete)).toEqual([expected.complete]);
      expect(await readUint32(approximation)).toEqual([expected.approximation]);
      expect(await readUint32(validity)).toEqual(Array.from(expected.validity));
      expect(await readUint32(synthesized)).toEqual(Array.from(expected.synthesized));
      const observed = await readFloat32(values);
      for (const [index, value] of expected.values.entries()) {
        if (Number.isNaN(value)) {
          expect(observed[index], `cell ${index}`).toBeNaN();
        } else if (!Number.isFinite(value)) {
          expect(observed[index], `cell ${index}`).toBe(value);
        } else {
          expect(Math.abs(observed[index] - value), `cell ${index}`).toBeLessThanOrEqual(2e-6);
        }
      }
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('preserves flat and linear fields, injects phased bounded detail and rewrites validity on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 3,
    height: 3,
    affine: [9, 3, 8000000, -6, 12, -6000000],
    pixelInterpretation: 'area'
  };
  const fixture = createFixture(device, grid, 81);
  const {graph, props, source, sourceValidity, parameters} = fixture;
  const settings = {
    width: 3,
    height: 3,
    coefficients: PHASE_COEFFICIENTS,
    maximumAbsoluteResidual: 2
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const contributor = new GPURasterSpatialSuperResolution(props);
    expect(contributor.outputGrid.affine).toEqual([3, 1, 8000000, -2, 4, -6000000]);
    graph.add(contributor);
    compiled = graph.compile();
    for (const values of [CONSTANT_FIELD, LINEAR_RAMP]) {
      source.write(Float32Array.from(values));
      submitGraph(device, compiled);
      await fixture.verify(computeSpatialSuperResolutionOracle({...settings, values}));
    }

    // Distinguish every phase, then prove the same executable uses the new order on replay.
    source.write(Float32Array.from(CENTER_IMPULSE));
    for (const coefficients of [
      DISTINCT_PHASE_COEFFICIENTS,
      [...DISTINCT_PHASE_COEFFICIENTS].reverse()
    ]) {
      const unclipped = {...settings, coefficients, maximumAbsoluteResidual: 8};
      parameters.write(getGPURasterSpatialSuperResolutionParameterValues(unclipped));
      submitGraph(device, compiled);
      await fixture.verify(
        computeSpatialSuperResolutionOracle({
          ...unclipped,
          values: CENTER_IMPULSE
        })
      );
    }
    // Check the clipped residual separately with the same impulse.
    parameters.write(getGPURasterSpatialSuperResolutionParameterValues(settings));
    submitGraph(device, compiled);
    await fixture.verify(
      computeSpatialSuperResolutionOracle({...settings, values: CENTER_IMPULSE})
    );

    // Preserve source words even when their payload is classified as nodata.
    const maskedSource = Float32Array.of(-0, 2 ** -149, 0.1, 6, 12, 0, Infinity, 0, 0);
    const sourceWords = new Uint32Array(maskedSource.buffer);
    sourceWords[7] = 0x7fc12345;
    const mask = Uint32Array.of(1, 7, 1, 0, 1, 1, 1, 1, 1);
    source.write(sourceWords);
    sourceValidity.write(mask);
    submitGraph(device, compiled);
    await fixture.verify(
      computeSpatialSuperResolutionOracle({
        ...settings,
        values: maskedSource,
        validity: mask,
        noDataValue: 0.1
      })
    );
    const outputWords = await readUint32(fixture.values);
    const anchorIndices = [10, 13, 16, 37, 40, 43, 64, 67, 70];
    expect(anchorIndices.map(index => outputWords[index])).toEqual(Array.from(sourceWords));
    expect(await readUint32(source)).toEqual(Array.from(sourceWords));

    const badCoefficients = [...PHASE_COEFFICIENTS.slice(0, 7), NaN];
    parameters.write(Float32Array.of(...badCoefficients, 2));
    submitGraph(device, compiled);
    await fixture.verify(
      computeSpatialSuperResolutionOracle({
        ...settings,
        coefficients: badCoefficients,
        values: maskedSource,
        validity: mask,
        noDataValue: 0.1
      })
    );

    parameters.write(
      getGPURasterSpatialSuperResolutionParameterValues({
        coefficients: PHASE_COEFFICIENTS,
        maximumAbsoluteResidual: 0
      })
    );
    submitGraph(device, compiled);
    await fixture.verify(
      computeSpatialSuperResolutionOracle({
        ...settings,
        maximumAbsoluteResidual: 0,
        values: maskedSource,
        validity: mask,
        noDataValue: 0.1
      })
    );
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('preserves valid saturation at both finite float32 endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 3,
    height: 3,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'area'
  };
  const fixture = createFixture(device, grid, 81);
  const {graph, props, source, parameters, values, validity, synthesized, complete} = fixture;
  const maximumFloat32 = new Float32Array(Uint32Array.of(0x7f7fffff).buffer)[0];
  const base = new Float32Array(Uint32Array.of(0x7efffffb).buffer)[0];
  // The east cell has baseline B and correction 3*(F+B)/8, larger than the headroom F-B.
  const eastIndex = 4 * 9 + 5;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(new GPURasterSpatialSuperResolution(props));
    compiled = graph.compile();
    parameters.write(
      getGPURasterSpatialSuperResolutionParameterValues({
        coefficients: [0, 0, 0, 0, -1, 0, 0, 0],
        maximumAbsoluteResidual: maximumFloat32
      })
    );
    for (const sign of [1, -1]) {
      source.write(
        Float32Array.of(
          0,
          -sign * maximumFloat32,
          0,
          -sign * maximumFloat32,
          sign * base,
          sign * base,
          0,
          -sign * maximumFloat32,
          0
        )
      );
      submitGraph(device, compiled);
      expect((await readUint32(values))[eastIndex]).toBe(sign > 0 ? 0x7f7fffff : 0xff7fffff);
      expect((await readUint32(validity))[eastIndex]).toBe(1);
      expect((await readUint32(synthesized))[eastIndex]).toBe(1);
      expect(await readUint32(complete)).toEqual([1]);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('rejects live signed subnormal gains and accepts the smallest normal gain on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 3,
    height: 1,
    affine: [1, 0, 0, 0, 1, 0],
    pixelInterpretation: 'point'
  };
  const fixture = createFixture(device, grid, 7);
  const {graph, props, source, parameters, values} = fixture;
  const samples = [0, 0, 16];
  // Just west of the middle anchor, the baseline is zero and the curvature is 16 / 8.
  const westIndex = 2;
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    graph.add(new GPURasterSpatialSuperResolution(props));
    compiled = graph.compile();
    source.write(Float32Array.from(samples));
    for (const sign of [1, -1]) {
      const coefficients = [0, 0, 0, sign * 2 ** -127, 0, 0, 0, 0];
      const settings = {coefficients, maximumAbsoluteResidual: 2};
      const oracle = {
        ...settings,
        width: 3,
        height: 1,
        pixelInterpretation: 'point' as const,
        values: samples
      };
      // Bypass the packer to exercise the device's validation on caller-written parameters.
      parameters.write(Float32Array.of(...coefficients, 2));
      submitGraph(device, compiled);
      await fixture.verify(computeSpatialSuperResolutionOracle(oracle));
      expect((await readUint32(values))[westIndex]).toBe(0x7fc00000);

      coefficients[3] = sign * 2 ** -126;
      parameters.write(getGPURasterSpatialSuperResolutionParameterValues(settings));
      submitGraph(device, compiled);
      await fixture.verify(computeSpatialSuperResolutionOracle(oracle));
      expect((await readUint32(values))[westIndex]).toBe(sign > 0 ? 0x01000000 : 0x81000000);
    }
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});

it('measures a registered point-grid reference with the existing tile and global report', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid: GPURasterMetadata = {
    width: 2,
    height: 1,
    affine: [9, 3, 10, -6, 12, 7],
    pixelInterpretation: 'point'
  };
  const fixture = createFixture(device, grid, 4);
  const {graph, props, allocate, input} = fixture;
  const createTable = (name: string, rows: number) => {
    const metrics = allocate(rows * 4);
    const counts = allocate(rows * 4);
    const diagnostics = allocate(rows * 4);
    return {
      metrics,
      counts,
      diagnostics,
      views: {
        metrics: importGraphBuffer(graph, `${name}-metrics`, metrics, 'float32x4'),
        counts: importGraphBuffer(graph, `${name}-counts`, counts, 'uint32x4'),
        diagnostics: importGraphBuffer(graph, `${name}-diagnostics`, diagnostics, 'uint32x4')
      }
    };
  };
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    fixture.source.write(Float32Array.of(0, 3));
    const tiles = createTable('tiles', 2);
    const global = createTable('global', 1);
    const reportValidity = allocate(1);
    const reportComplete = allocate(1);
    const invalidCount = allocate(1);
    const contributor = new GPURasterSpatialSuperResolution({
      ...props,
      reference: {
        grid: {...grid, width: 4, affine: [3, 1, 10, -2, 4, 7]},
        band: {
          id: 'reference',
          format: 'float32',
          storage: {
            kind: 'buffer',
            values: importGraphBuffer(
              graph,
              'reference',
              input(Float32Array.of(0, 2, 0, 3)),
              'float32'
            )
          },
          validity: importGraphBuffer(
            graph,
            'reference-mask',
            input(Uint32Array.of(1, 1, 0, 1)),
            'uint32'
          )
        },
        tileSize: 2,
        parameters: importGraphBuffer(
          graph,
          'report-parameters',
          input(getGPURepresentationErrorReportParameterValues({dataRange: 3, tolerance: 0.5})),
          'float32'
        ),
        output: {
          tiles: tiles.views,
          global: global.views,
          status: {
            validity: importGraphBuffer(graph, 'report-validity', reportValidity, 'uint32'),
            complete: importGraphBuffer(graph, 'report-complete', reportComplete, 'uint32'),
            invalidCount: importGraphBuffer(graph, 'report-invalid', invalidCount, 'uint32')
          }
        }
      }
    });
    expect(contributor.outputGrid).toMatchObject({
      width: 4,
      height: 1,
      affine: [3, 1, 10, -2, 4, 7]
    });
    graph.add(contributor);
    compiled = graph.compile();
    const oracle = {
      width: 2,
      height: 1,
      pixelInterpretation: 'point' as const,
      values: [0, 3],
      coefficients: PHASE_COEFFICIENTS,
      maximumAbsoluteResidual: 2
    };
    submitGraph(device, compiled);
    await fixture.verify(computeSpatialSuperResolutionOracle(oracle));
    expect(await readUint32(tiles.counts)).toEqual([2, 0, 0, 0, 1, 0, 0, 1]);
    expect(await readUint32(global.counts)).toEqual([3, 0, 0, 1]);
    expect(await readUint32(global.diagnostics)).toEqual([1, 0, 1, 0]);
    expect(await readUint32(reportValidity)).toEqual([1]);
    expect(await readUint32(reportComplete)).toEqual([1]);
    expect(await readUint32(invalidCount)).toEqual([1]);
    const metrics = await readFloat32(global.metrics);
    const expectedRMSE = Math.sqrt(1 / 3);
    expect(metrics[0]).toBe(1);
    expect(metrics[1]).toBeCloseTo(expectedRMSE, 6);
    expect(metrics[2]).toBeCloseTo(20 * Math.log10(3 / expectedRMSE), 4);
    expect(metrics[3]).toBeCloseTo(-1 / 3, 6);

    fixture.parameters.write(Float32Array.of(...PHASE_COEFFICIENTS, -1));
    submitGraph(device, compiled);
    await fixture.verify(
      computeSpatialSuperResolutionOracle({...oracle, maximumAbsoluteResidual: -1})
    );
    expect(await readUint32(global.counts)).toEqual([2, 1, 1, 0]);
    expect(await readUint32(reportComplete)).toEqual([1]); // the two bands were fully classified
    expect(await readUint32(invalidCount)).toEqual([2]);
  } finally {
    compiled?.destroy();
    fixture.destroy();
  }
});
