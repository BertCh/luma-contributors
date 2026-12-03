// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/gpu-core';
import {CPUVector} from '@luma.gl/graph/gpu-data';
import {expect, it} from 'vitest';
import {CPURasterWalkingCostOperation} from '../../src/raster-analysis/cost-distance/cpu-raster-walking-cost-operation';
import {GPURasterWalkingCostOperation} from '../../src/raster-analysis/cost-distance/gpu-raster-walking-cost-operation';
import {
  getCPUVectorRows,
  makeCPUVector,
  runOperationGraph
} from '../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  createWalkingAffineInput,
  createWalkingAffineProps,
  createWalkingAffineReplay,
  ORDINARY_WALKING_CARDINAL_WORDS,
  ORDINARY_WALKING_GRID,
  WALKING_AFFINE_CASES,
  WALKING_AFFINE_REPLAY_CASES
} from './raster-walking-cost-affine-oracle';
import {createWalkingGraphInputs} from './raster-walking-cost-operation-fixture';

it.each(WALKING_AFFINE_CASES)('matches explicit walking step lengths on $name', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = createWalkingAffineProps(fixture.grid, fixture.cellSizeMode);
  const inputs = createWalkingGraphInputs(createWalkingAffineInput(props));
  for (const operation of [
    new GPURasterWalkingCostOperation(props),
    new CPURasterWalkingCostOperation(props)
  ]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [operation],
      outputs: ['costs', 'validity', 'converged', 'rounds', 'limit', 'invalid']
    });
    const costs = result['costs'];
    expect(costs).toHaveLength(fixture.expectedCosts.length);
    fixture.expectedCosts.forEach((expected, cell) => {
      // Relative tolerance for the shader's float32 lengths and WGS84 scales.
      expect(Math.abs(costs[cell] - expected), `cell ${cell}`).toBeLessThanOrEqual(expected * 3e-5);
    });
    if (fixture.grid === ORDINARY_WALKING_GRID) {
      const words = new Uint32Array(costs.buffer, costs.byteOffset, costs.length);
      for (const [cell, expectedWord] of ORDINARY_WALKING_CARDINAL_WORDS) {
        expect(words[cell]).toBe(expectedWord);
      }
    }
    expect(result['validity']).toEqual(new Uint32Array(fixture.expectedCosts.length).fill(1));
    expect(result['converged']).toEqual(Uint32Array.of(1));
    expect(result['rounds']).toEqual(Uint32Array.of(2));
    expect(result['limit']).toEqual(Uint32Array.of(0));
    expect(result['invalid']).toEqual(Uint32Array.of(0));
  }
});

it.each(WALKING_AFFINE_REPLAY_CASES)(
  'rejects %s and recovers on the same compiled walking graph',
  async scene => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const {props, input, frames} = createWalkingAffineReplay(scene);
    const outputs = ['costs', 'validity', 'converged', 'rounds', 'limit', 'invalid'];
    for (const operation of [
      new GPURasterWalkingCostOperation(props),
      new CPURasterWalkingCostOperation(props)
    ]) {
      const graph = new GPUGraph({id: 'walking-affine-replay'});
      const graphInputs = Object.fromEntries(
        Object.entries(createWalkingGraphInputs(input)).map(([name, {format, values}]) => {
          const vector = makeCPUVector(format, values);
          graph.addInput(name, gpuGraph.vector(format, {length: vector.length}));
          return [name, vector];
        })
      );
      graph.add(operation);
      const compiled = graph.compile(device, {
        outputs,
        outputLocations: Object.fromEntries(outputs.map(name => [name, 'cpu' as const]))
      });
      try {
        for (const frame of frames) {
          const result = await compiled.run({
            inputs: {...graphInputs, parameters: makeCPUVector('float32', frame.parameters)}
          });
          const getRows = (name: string) => {
            const value = result[name];
            if (!(value instanceof CPUVector)) throw new Error(`Expected a CPU vector for ${name}`);
            return getCPUVectorRows(value);
          };
          const costs = getRows('costs');
          expect(costs[0]).toBe(0);
          if (frame.invalid) expect(costs[1]).toBe(Infinity);
          else expect(Math.abs(costs[1] - frame.cost)).toBeLessThanOrEqual(frame.cost * 3e-5);
          expect(getRows('validity')).toEqual(Uint32Array.of(1, 1));
          expect(getRows('converged')).toEqual(Uint32Array.of(1));
          expect(getRows('rounds')).toEqual(Uint32Array.of(frame.rounds));
          expect(getRows('limit')).toEqual(Uint32Array.of(0));
          expect(getRows('invalid')).toEqual(Uint32Array.of(frame.invalid));
        }
      } finally {
        compiled.destroy();
        if (operation instanceof GPURasterWalkingCostOperation) operation.destroy();
      }
    }
  }
);
