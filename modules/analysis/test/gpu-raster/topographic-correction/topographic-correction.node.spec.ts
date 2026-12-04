// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPURasterTopographicCorrectionParameterValues,
  GPURasterTopographicCorrection,
  GPURasterTopographicCorrectionOperation,
  type GPURasterTopographicCorrectionProps
} from '../../../src/raster-analysis/topographic-correction/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {CLOSED_FORM_COSINE_CASE, correctTopographicPixel} from './topographic-correction-oracle';

function makeProps(width = 3, height = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const count = width * height;
  const props: GPURasterTopographicCorrectionProps = {
    id: 'topolight-test',
    grid: {width, height, affine: [2, 0, 0, 0, -2, 0], pixelInterpretation: 'area'},
    input: {
      id: 'raw',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'raw', 'float32', count)},
      validity: createTransientView(graph, 'raw-validity', 'uint32', count)
    },
    terrain: {
      slope: createTransientView(graph, 'slope', 'float32', count),
      aspect: createTransientView(graph, 'aspect', 'float32', count),
      validity: createTransientView(graph, 'terrain-validity', 'uint32', count)
    },
    sun: {
      azimuth: createTransientView(graph, 'azimuth', 'float32', 1),
      altitude: createTransientView(graph, 'altitude', 'float32', 1)
    },
    parameters: createTransientView(graph, 'settings', 'float32', 2),
    output: {
      incidenceCosine: createTransientView(graph, 'incidence', 'float32', count),
      values: createTransientView(graph, 'corrected', 'float32', count),
      validity: createTransientView(graph, 'validity', 'uint32', count),
      status: createTransientView(graph, 'status', 'uint32', count)
    }
  };
  return {device, graph, props};
}

it('checks the ENU oracle against hand-derived cosine and C-correction values', () => {
  const frozen = CLOSED_FORM_COSINE_CASE;
  for (const [index, slope] of frozen.slope.entries()) {
    const pixel = {
      slope,
      aspect: frozen.aspect[index],
      azimuth: frozen.azimuth,
      altitude: frozen.altitude,
      reflectance: frozen.reflectance[index]
    };
    const result = correctTopographicPixel(pixel);
    expect(result.status).toBe(0);
    expect(result.validity).toBe(1);
    expect(result.incidenceCosine).toBeCloseTo(frozen.incidenceCosine[index], 13);
    expect(result.value).toBeCloseTo(frozen.corrected[index], 13);
  }
  // A band following reflectance = 0.5 * incidence + 0.125 corrects to 0.375 at 30°.
  const c = correctTopographicPixel(
    {
      slope: 30,
      aspect: 90,
      azimuth: 90,
      altitude: 30,
      reflectance: Math.sqrt(3) / 4 + 0.125
    },
    0.25
  );
  expect(c.value).toBeCloseTo(0.375, 14);
  const backFacing = correctTopographicPixel(
    {
      slope: 60,
      aspect: 270,
      azimuth: 90,
      altitude: 30,
      reflectance: 0.25
    },
    0.25
  );
  expect(backFacing.incidenceCosine).toBeCloseTo(-0.5, 14);
  expect(backFacing.status).toBe(2);
  expect(backFacing.validity).toBe(0);
  expect(backFacing.value).toBeNaN();
});

it('preserves a flat pixel under signed C and reports night without valid terrain', () => {
  const flat = {slope: 0, aspect: -1, azimuth: 90, altitude: 30, reflectance: 0.25};
  const signed = correctTopographicPixel(flat, -0.75);
  expect(signed.value).toBe(0.25);
  expect(signed.validity).toBe(1);
  expect(signed.status).toBe(0);
  const night = correctTopographicPixel({...flat, terrainValid: false, altitude: -15});
  expect(night.incidenceCosine).toBeNaN();
  expect(night.value).toBeNaN();
  expect(night.validity).toBe(0);
  expect(night.status).toBe(3);
});

it('refuses wrong layouts, sizes, calibration and aliasing with named limits', () => {
  const {device, graph, props} = makeProps();
  try {
    const single = props.sun.altitude;
    const wrongLength = createTransientView(graph, 'wrong-length', 'float32', 2);
    const wrongFormat = props.output.status as unknown as typeof single;
    const refuse = (overrides: Partial<GPURasterTopographicCorrectionProps>, message: RegExp) => {
      expect(() => new GPURasterTopographicCorrection({...props, ...overrides})).toThrow(message);
    };
    refuse({grid: {...props.grid, height: 0}}, /^topolight-test input dimensions must be positive/);
    refuse(
      {input: {...props.input, scale: Number.MAX_VALUE}},
      /^topolight-test input\.scale must be a finite/
    );
    refuse(
      {input: {...props.input, noDataValue: Infinity}},
      /^topolight-test input raw nodata must be a float32/
    );
    refuse(
      {input: {...props.input, validity: createTransientView(graph, 'short-mask', 'uint32', 1)}},
      /^topolight-test input raw validity must contain exactly one flag per pixel/
    );
    refuse(
      {terrain: {...props.terrain, slope: wrongFormat}},
      /^topolight-test terrain\.slope must be packed.*float32/
    );
    refuse(
      {terrain: {...props.terrain, aspect: single}},
      /^topolight-test terrain\.aspect must have 6 rows/
    );
    refuse(
      {
        terrain: {
          ...props.terrain,
          validity: createTransientView(graph, 'short-terrain-mask', 'uint32', 1)
        }
      },
      /^topolight-test terrain\.validity must have 6 rows/
    );
    refuse(
      {sun: {...props.sun, azimuth: wrongLength}},
      /^topolight-test sun\.azimuth must have 1 or 6 rows/
    );
    refuse(
      {sun: {...props.sun, altitude: wrongLength}},
      /^topolight-test sun\.altitude must have 1 rows/
    );
    refuse({parameters: single}, /^topolight-test parameters must have 2 rows/);
    refuse(
      {output: {...props.output, incidenceCosine: single}},
      /^topolight-test output\.incidenceCosine must have 6 rows/
    );
    refuse(
      {output: {...props.output, values: wrongFormat}},
      /^topolight-test output\.values must be packed.*float32/
    );
    refuse(
      {output: {...props.output, status: props.output.validity}},
      /^topolight-test .*ranges must not overlap/
    );
    refuse(
      {output: {...props.output, values: props.terrain.slope}},
      /^topolight-test .*ranges must not overlap/
    );
  } finally {
    device.destroy();
  }
});

it.each([
  {scale: undefined, offset: undefined},
  {scale: 1, offset: 0}
])('declares two nodes on a wide buffer raster with identity calibration %j', calibration => {
  // The upstream 8-wide conversion would request 65,536 groups, but the linear kernels fit.
  const {device, graph, props} = makeProps(524281, 1);
  try {
    const contributor = new GPURasterTopographicCorrection({
      ...props,
      input: {...props.input, ...calibration}
    });
    expect(contributor.estimatedCommandNodeCount).toBe(2);
    expect(contributor.getCommandNodes(graph)).toHaveLength(2);
  } finally {
    device.destroy();
  }
});

it('allows disjoint regions of one buffer across passes and rejects co-bound uses', () => {
  const {device, graph, props} = makeProps(2, 1);
  try {
    const {buffer} = createTransientView(graph, 'shared', 'float32', 66);
    props.terrain.slope = graph.createDataView(buffer, {format: 'float32', length: 2});
    props.output.values = graph.createDataView(buffer, {
      format: 'float32',
      length: 2,
      byteOffset: 256
    });
    expect(() => new GPURasterTopographicCorrection(props).getCommandNodes(graph)).not.toThrow();
    // The same views cannot coexist if correctedValues also shares with the incidence input.
    expect(
      () =>
        new GPURasterTopographicCorrection({
          ...props,
          output: {...props.output, incidenceCosine: props.terrain.slope},
          terrain: {
            ...props.terrain,
            slope: createTransientView(graph, 'independent-slope', 'float32', 2)
          }
        })
    ).toThrow(/^topolight-test .*must not share buffers in one dispatch/);
  } finally {
    device.destroy();
  }
});

it('packs signed coefficients and rejects invalid coefficients, thresholds and short targets', () => {
  const target = new Float32Array([0, 0, 91]);
  expect(
    getGPURasterTopographicCorrectionParameterValues(
      {cCoefficient: -0.25, minimumCosine: 0.125},
      target
    )
  ).toBe(target);
  expect(Array.from(target)).toEqual([-0.25, 0.125, 91]);
  expect(Array.from(getGPURasterTopographicCorrectionParameterValues())).toEqual([
    0,
    Math.fround(0.0001)
  ]);
  expect(() => getGPURasterTopographicCorrectionParameterValues({}, new Float32Array(1))).toThrow(
    /^getGPURasterTopographicCorrectionParameterValues target must hold 2 values/
  );
  expect(() =>
    getGPURasterTopographicCorrectionParameterValues({cCoefficient: Number.MAX_VALUE})
  ).toThrow(
    /^getGPURasterTopographicCorrectionParameterValues cCoefficient must be a finite number/
  );
  for (const minimumCosine of [0, NaN, 1]) {
    expect(() => getGPURasterTopographicCorrectionParameterValues({minimumCosine})).toThrow(
      /^getGPURasterTopographicCorrectionParameterValues minimumCosine must be in/
    );
  }
});

it('retains validated bindings and keeps both kernels within the portable storage budget', () => {
  const {device, graph, props} = makeProps();
  try {
    const originalValues = props.output.values;
    const contributor = new GPURasterTopographicCorrection(props);
    props.output.values = props.terrain.slope;
    props.sun.azimuth = props.terrain.aspect;
    props.input.scale = 2;
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.correctedBand.storage.values).toBe(originalValues);
    expect(contributor.estimatedCommandNodeCount).toBe(2);
    expect(nodes).toHaveLength(2);
    expect(contributor.getCommandNodes(graph)).toBe(nodes);
    const writableOutput = nodes[1].resources?.find(
      resource => 'buffer' in resource && resource.usage === 'storage-read-write'
    );
    expect(writableOutput && 'buffer' in writableOutput && writableOutput.buffer).toBe(
      originalValues
    );
    const sources = Array.from(getParsedKernelSources(nodes).values());
    expect(sources.map(getStorageBindingCount)).toEqual([7, 8]);
    expect(sources[0]).toContain('let sunRow = 0u;');
    expect(sources[0]).toContain('fn terrainBearingCosine');
    expect(sources[0]).not.toMatch(/\b(?:sin|cos)\(/);
    expect(sources[1]).toContain('let coefficient = settings[settingsOffset];');
    expect(sources[1]).toContain('let minimumCosine = settings[settingsOffset + 1u];');
    expect(sources[1]).toContain('statusWords[statusWordsOffset + index] = statusWord;');
    const productGuard = 'abs(reflectance) > MAXIMUM_AMPLIFIED_PRODUCT / absoluteGain';
    expect(sources[1]).toContain(productGuard);
    expect(sources[1].indexOf(productGuard)).toBeLessThan(
      sources[1].indexOf('let candidate = reflectance * gain;')
    );
  } finally {
    device.destroy();
  }
});

it('declares correction operations with four grid-sized graph value outputs', () => {
  const operation = new GPURasterTopographicCorrectionOperation({
    grid: {width: 2, height: 3, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    input: {id: 'band', format: 'float32', storage: {kind: 'buffer', values: 'raw'}},
    terrain: {slope: 'slope', aspect: 'aspect'},
    sun: {azimuth: 'azimuth', altitude: 'altitude'},
    parameters: 'settings',
    output: {
      incidenceCosine: 'incidence',
      values: 'corrected',
      validity: 'validity',
      status: 'status'
    }
  });
  expect(operation.getOutput('incidenceCosine')).toEqual({
    value: 'incidence',
    format: 'float32',
    length: 6
  });
  expect(operation.getOutput('status')).toEqual({value: 'status', format: 'uint32', length: 6});
});
