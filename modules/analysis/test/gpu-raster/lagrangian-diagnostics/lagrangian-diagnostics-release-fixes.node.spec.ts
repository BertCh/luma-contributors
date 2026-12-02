// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUFiniteTimeLyapunovExponentParameterValues,
  GPUFiniteTimeLyapunovExponent,
  type GPUFiniteTimeLyapunovExponentProps
} from '../../../src/raster-analysis/lagrangian-diagnostics/gpu-finite-time-lyapunov-exponent';
import {
  GPUScalarFieldRidges,
  type GPUScalarFieldRidgesProps
} from '../../../src/raster-analysis/lagrangian-diagnostics/gpu-scalar-field-ridges';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

function createExponentProps(graph: GPUCommandGraph, seedWidth = 2, seedHeight = 2) {
  const count = seedWidth * seedHeight;
  return {
    seedWidth,
    seedHeight,
    positions: createTransientView(graph, 'positions', 'float32x2', count),
    parameters: createTransientView(graph, 'parameters', 'float32', 4),
    output: {
      ftle: createTransientView(graph, 'ftle', 'float32', count),
      validity: createTransientView(graph, 'ftle-validity', 'uint32', count)
    }
  };
}

it('keeps the validated FTLE dispatch and bindings after caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createExponentProps(graph);
    const {positions, parameters, output} = props;
    const {ftle, validity} = output;
    const spatialContext = {coordinateSpace: 'planar', metric: 'none'} as const;
    const inherited: GPUFiniteTimeLyapunovExponentProps = Object.create(props);
    inherited.spatialContext = Object.create({...spatialContext});
    Object.defineProperty(inherited, 'output', {value: Object.create(output)});

    const contributor = new GPUFiniteTimeLyapunovExponent(inherited);
    props.seedWidth = 3;
    inherited.spatialContext!.coordinateSpace = 'longitude-latitude';
    output.ftle = createTransientView(graph, 'replacement-ftle', 'float32', 6);
    output.validity = createTransientView(graph, 'replacement-validity', 'uint32', 6);

    const [node, ...remaining] = contributor.getCommandNodes(graph);
    expect(remaining).toEqual([]);
    const record = getWGSLKernelNodeRecord(graph, node.id)!;
    expect(record.invocationCount).toBe(4);
    expect(record.declarations).toContain('const SEED_WIDTH: u32 = 2u;');
    expect(record.bindings[0].view).toBe(positions);
    expect(record.bindings[1].view).toBe(parameters);
    expect(record.bindings[2].view).toBe(ftle);
    expect(record.bindings[3].view).toBe(validity);
  } finally {
    device.destroy();
  }
});

it('keeps the validated ridge grid, geometry and view identities after caller mutation', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const affine: [number, number, number, number, number, number] = [1, 0, 0, 0, -1, 3];
    const origin: [number, number] = [2, 4];
    const grid: GPURasterMetadata = {
      width: 3,
      height: 3,
      pixelInterpretation: 'area',
      affine,
      levelZeroOrigin: origin
    };
    const values = createTransientView(graph, 'values', 'float32', 9);
    const inputValidity = createTransientView(graph, 'input-validity', 'uint32', 9);
    const storage: GPURasterBufferBand['storage'] = {kind: 'buffer', values};
    const input: GPURasterBufferBand = {
      id: 'scalar',
      format: 'float32',
      storage: Object.create(storage),
      validity: inputValidity
    };
    const ridges = createTransientView(graph, 'ridges', 'uint32', 9);
    const validity = createTransientView(graph, 'validity', 'uint32', 9);
    const strength = createTransientView(graph, 'strength', 'float32', 9);
    const parameters = createTransientView(graph, 'parameters', 'float32', 8);
    const output = {ridges, validity};
    const inherited: GPUScalarFieldRidgesProps = Object.create({input, parameters});
    inherited.grid = Object.create(grid);
    inherited.output = Object.create(output);
    Object.defineProperty(inherited.output, 'strength', {value: strength, writable: true});
    const contributor = new GPUScalarFieldRidges(inherited);

    grid.width = 4;
    affine[0] = 8;
    origin[0] = 12;
    const replacementValues = createTransientView(graph, 'replacement-values', 'float32', 12);
    storage.values = replacementValues;
    input.validity = createTransientView(graph, 'replacement-mask', 'uint32', 12);
    output.ridges = createTransientView(graph, 'replacement-ridges', 'uint32', 12);
    inherited.output.strength = replacementValues;

    expect(contributor.props.grid.affine).toEqual([1, 0, 0, 0, -1, 3]);
    expect(contributor.props.grid.levelZeroOrigin).toEqual([2, 4]);
    const [node, ...remaining] = contributor.getCommandNodes(graph);
    expect(remaining).toEqual([]);
    const record = getWGSLKernelNodeRecord(graph, node.id)!;
    expect(record.invocationCount).toBe(9);
    expect(record.declarations).toContain('const WIDTH: u32 = 3u;');
    for (const [index, view] of [
      values,
      inputValidity,
      parameters,
      ridges,
      validity,
      strength
    ].entries()) {
      expect(record.bindings[index].view).toBe(view);
    }
  } finally {
    device.destroy();
  }
});

it.each([
  1e-50, -1e-50
])('rejects FTLE time %s that encodes as zero without writing the target', integrationTime => {
  const target = Float32Array.of(2, 4, 8, 16, 32);
  const before = new Uint32Array(target.buffer.slice(0));
  expect(() =>
    getGPUFiniteTimeLyapunovExponentParameterValues(
      {seedSpacingX: 1, seedSpacingY: 1, integrationTime},
      target
    )
  ).toThrow(/^GPUFiniteTimeLyapunovExponent integrationTime must be a finite number other than 0/);
  expect(new Uint32Array(target.buffer)).toEqual(before);
});

it('matches the previous FTLE words on ordinary central and one-sided stencils', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = createExponentProps(graph, 3, 3);
    const [node] = new GPUFiniteTimeLyapunovExponent(props).getCommandNodes(graph);
    const record = getWGSLKernelNodeRecord(graph, node.id)!;
    const scaledCalculation = /    let gradientMagnitudes[\s\S]*?\n  }\n  ftle\[/;
    expect(record.body).toMatch(scaledCalculation);
    const legacyNode = createWGSLKernelNode(graph, {
      id: 'old-exponent',
      operation: 'GPUFiniteTimeLyapunovExponent',
      invocationCount: record.invocationCount,
      bindings: record.bindings,
      declarations: record.declarations,
      body: record.body.replace(
        scaledCalculation,
        `    let a = dot(gradientX, gradientX);
    let b = dot(gradientX, gradientY);
    let d = dot(gradientY, gradientY);
    let largest = 0.5 * (a + d) + sqrt(0.25 * (a - d) * (a - d) + b * b);
    exponent = 0.5 * log(largest) / time;
  }
  ftle[`
      )
    });
    const memory = createCPUGraphMemory();
    memory.write(
      props.positions,
      Float32Array.of(
        0,
        0,
        3.2,
        0.6,
        5.7,
        1.2,
        0.3,
        1.7,
        3.8,
        2,
        6.4,
        2.4,
        0.7,
        3,
        4.2,
        3.4,
        7.1,
        3.9
      )
    );
    memory.write(
      props.parameters,
      getGPUFiniteTimeLyapunovExponentParameterValues({
        seedSpacingX: 1.5,
        seedSpacingY: 1.25,
        integrationTime: -2.3
      })
    );
    executeCommandNodesOnCPU([legacyNode], memory);
    const expected = memory.readUint32(props.output.ftle);
    expect(memory.readUint32(props.output.validity)).toEqual(new Uint32Array(9).fill(1));
    memory.write(props.output.ftle, new Float32Array(9).fill(NaN));
    memory.write(props.output.validity, new Uint32Array(9));
    executeCommandNodesOnCPU([node], memory);
    expect(memory.readUint32(props.output.ftle)).toEqual(expected);
    expect(memory.readUint32(props.output.validity)).toEqual(new Uint32Array(9).fill(1));
  } finally {
    device.destroy();
  }
});

it.each([
  {xPower: 35, yPower: 0},
  {xPower: 127, yPower: 0},
  {xPower: -40, yPower: -41},
  {xPower: -80, yPower: -81}
])('keeps the FTLE and validity for gradients 2^$xPower and 2^$yPower', ({xPower, yPower}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createExponentProps(graph);
    const contributor = new GPUFiniteTimeLyapunovExponent(props);
    const memory = createCPUGraphMemory();
    const gradientX = 2 ** xPower;
    const gradientY = 2 ** yPower;
    memory.write(
      props.positions,
      Float32Array.of(0, 0, gradientX, 0, 0, gradientY, gradientX, gradientY)
    );
    memory.write(
      props.parameters,
      getGPUFiniteTimeLyapunovExponentParameterValues({
        seedSpacingX: 1,
        seedSpacingY: 1,
        integrationTime: 1
      })
    );

    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    expect(memory.readUint32(props.output.validity)).toEqual(Uint32Array.of(1, 1, 1, 1));
    for (const exponent of memory.readFloat32(props.output.ftle)) {
      expect(exponent).toBeCloseTo(xPower * Math.LN2, 4);
    }
  } finally {
    device.destroy();
  }
});
