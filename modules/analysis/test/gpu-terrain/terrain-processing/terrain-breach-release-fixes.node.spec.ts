// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraph, gpuGraph} from '@luma.gl/graph/api';
import {CPUVector} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {CPUTerrainBreachOperation} from '../../../src/gpu-terrain/terrain-processing/cpu-terrain-breach-operation';
import {
  GPUTerrainBreachOperation,
  type TerrainBreachOperationProps
} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-breach-operation';
import {GPUTerrainBreach} from '../../../src/gpu-terrain/terrain-processing/gpu-terrain-breach';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  getCPUVectorRows,
  makeCPUVector,
  type OperationGraphInput
} from '../../utils/mixed-execution-test-utils';
import {constructNetworkOperationContributor} from '../../utils/network-operation-test-utils';
import {makeBreachInput, makeBreachProps} from './terrain-breach-operation-fixture';

function getBreachInputs() {
  const input = makeBreachInput();
  return {
    elevation: {format: 'float32', values: input.elevation},
    pitCells: {format: 'uint32', values: input.pitCells},
    validity: {format: 'uint32', values: input.validity},
    burnDepth: {format: 'float32', values: input.burnDepth}
  } satisfies Record<string, OperationGraphInput>;
}

function changeBreachProps(props: TerrainBreachOperationProps): void {
  props.output.elevation = 'changed';
  props.maximumSteps = 1;
  Object.defineProperty(props.grid.affine, 0, {value: NaN});
  props.grid.width = 1;
  props.validity = undefined;
  props.burnDepth = undefined;
}

it('replays a compiled CPU breach with its original destinations, stride and optional inputs', async () => {
  const props = makeBreachProps();
  const device = createNullWebGPUDevice();
  const graph = new GPUGraph();
  const inputs = Object.fromEntries(
    Object.entries(getBreachInputs()).map(([name, {format, values}]) => {
      graph.addInput(name, gpuGraph.vector(format, {length: values.length}));
      return [name, makeCPUVector(format, values)];
    })
  );
  graph.add(new CPUTerrainBreachOperation(props));
  const compiled = graph.compile(device, {
    outputs: ['edited', 'pathCells'],
    outputLocations: {edited: 'cpu', pathCells: 'cpu'}
  });
  const run = async () => {
    const outputs = await compiled.run({inputs});
    return (['edited', 'pathCells'] as const).map(name => {
      const vector = outputs[name];
      if (!(vector instanceof CPUVector)) throw new Error(`Expected CPU output ${name}`);
      return Array.from(getCPUVectorRows(vector));
    });
  };
  try {
    const first = await run();
    expect(first).toEqual([
      [0, 0.5, 1, 5, 0, 1.75, 2, 3.5, 0],
      [2, 1, 0, 0xffffffff, 6, 5, 4, 0xffffffff]
    ]);
    changeBreachProps(props);
    expect(await run()).toEqual(first);
  } finally {
    compiled.destroy();
    device.destroy();
  }
});

it('lowers the GPU breach with inherited settings and nested ports captured at construction', () => {
  const props = makeBreachProps();
  const inheritedProps: TerrainBreachOperationProps = Object.create(props, {
    grid: {value: Object.create(props.grid)},
    output: {value: Object.create(props.output)}
  });
  const operation = new GPUTerrainBreachOperation(inheritedProps);
  changeBreachProps(props);
  const contributor = constructNetworkOperationContributor(
    operation,
    Object.fromEntries(
      Object.entries(getBreachInputs()).map(([name, {format, values}]) => [
        name,
        {format, length: values.length}
      ])
    )
  );
  expect(operation.outputs['elevationOutput'].value).toBe('edited');
  expect(contributor).toBeInstanceOf(GPUTerrainBreach);
  if (contributor instanceof GPUTerrainBreach) {
    expect(contributor.props.grid.affine).toEqual([1, 0, 0, 0, -1, 0]);
    expect(contributor.props.grid.width).toBe(9);
    expect(contributor.props.maximumSteps).toBe(3);
    expect(contributor.props.output.pathCells.length).toBe(8);
    expect(contributor.props.validity?.length).toBe(9);
    expect(contributor.props.burnDepth?.length).toBe(9);
  }
});
