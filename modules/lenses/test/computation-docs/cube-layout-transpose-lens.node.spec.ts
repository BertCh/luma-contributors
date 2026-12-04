// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUCubeLayoutTranspose,
  type GPUCubeLayoutTransposeProps
} from '@luma-contributors/analysis/dataframe-analysis';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {getLensScenario} from '../../src/computation-lenses/index';
import '../../src/computation-lenses/scenarios/gpu-dataframe/index';
import {
  CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID,
  registerCubeLayoutTransposeScenario
} from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/cube-layout-transpose-scenario';
import registrationSource from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/cube-layout-transpose.lens.ts?raw';
import runnerSource from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/cube-layout-transpose.run.ts?raw';
import barrelSource from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/index.ts?raw';
import {runExample} from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/cube-layout-transpose.example';
import {CUBE_LAYOUT_TRANSPOSE_OPERATOR} from '../../src/computation-lenses/scenarios/gpu-dataframe/cube-layout-transpose/operator';
import {createDefaultViewRegistry} from '../../src/computation-views/registry/default-registry';
import {getDataFrameOperatorEntry} from '../../src/gpu-dataframe/computation-pack/pack';
import {declareLensScenario} from '../computation-lenses/scenario-declaration.test-utils';
import {referencePeriodMajorCube} from './cube-layout-transpose-reference';

// Both shared entries are staged with the GPU archive. Partial registration is an error.
const publicScenario = getLensScenario(CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID);
const publicOperator = getDataFrameOperatorEntry('GPUCubeLayoutTranspose');
test.skipIf(!publicScenario && !publicOperator)(
  'the family exposes the cube scenario, operator, and views together',
  () => {
    expect(publicScenario?.element).toBe('GPUCubeLayoutTranspose');
    expect(publicOperator).toBe(CUBE_LAYOUT_TRANSPOSE_OPERATOR);
    expect(createDefaultViewRegistry().get('cube-layout-transpose-result')).toBeDefined();
  }
);

test('the registration and runner use extensionless specifiers the ESM build rewrites', () => {
  const scenarioImport = "from './cube-layout-transpose-scenario'";
  const viewsImport = "from './cube-layout-transpose-views'";
  expect(registrationSource).toContain(scenarioImport);
  expect(registrationSource).toContain(viewsImport);
  expect(runnerSource).toContain(scenarioImport);
  expect(barrelSource).toContain(scenarioImport);
  expect(barrelSource).toContain(viewsImport);
});

test('the operator documents the two opposite permutations with neutral slot labels', () => {
  const {datumKinds, formula} = CUBE_LAYOUT_TRANSPOSE_OPERATOR;
  expect(datumKinds.map(({label}) => label)).toEqual(['Packed input slot', 'Packed output slot']);
  expect(formula.tex).toContain(String.raw`(cP+p,\ pC+c)&\text{from cell-major}`);
  expect(formula.tex).toContain(String.raw`(pC+c,\ cP+p)&\text{from period-major}`);
  expect(formula.ascii).toContain('From cell-major, Y[p * C + c] = X[c * P + p].');
  expect(formula.ascii).toContain('From period-major, Y[c * P + p] = X[p * C + c].');
});

test('the reference reads across cells within each period and keeps the missing word', () => {
  expect(referencePeriodMajorCube([11, 0, 13, 21, 0xffffffff, 23], 2, 3)).toEqual([
    11, 21, 0, 0xffffffff, 13, 23
  ]);
});

test('the example inherits the transpose construction limits', async () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph<undefined>(device);
    const values = createTransientView(graph, 'values', 'uint32', 6);
    const output = createTransientView(graph, 'output', 'uint32', 6);
    const shortView = createTransientView(graph, 'short', 'uint32', 5);
    const floatView = createTransientView(graph, 'floats', 'float32', 6);
    const signedView = createTransientView(graph, 'signed', 'sint32', 6);
    const paddedView = createTransientView(graph, 'padded', 'uint32', 12);
    const stridedView = graph.createDataView(paddedView.buffer, {
      format: 'uint32',
      length: 6,
      byteStride: 8
    });
    const props: GPUCubeLayoutTransposeProps = {
      values,
      output,
      from: 'cell-major',
      cellCount: 2,
      periodCount: 3
    };

    expect(() => new GPUCubeLayoutTranspose({...props, from: 'row-major' as never})).toThrow(
      'cube-layout-transpose from must be cell-major or period-major'
    );
    expect(() => new GPUCubeLayoutTranspose({...props, cellCount: 0})).toThrow(
      'cube-layout-transpose cellCount must be an integer in [1, 4294967295]'
    );
    expect(() => new GPUCubeLayoutTranspose({...props, periodCount: 1.5})).toThrow(
      'cube-layout-transpose periodCount must be an integer in [1, 4294967295]'
    );
    expect(
      () => new GPUCubeLayoutTranspose({...props, cellCount: 65_536, periodCount: 65_536})
    ).toThrow('cube-layout-transpose cellCount * periodCount must be at most 4294967295');
    await expect(runExample(graph, {...props, values: signedView as never})).rejects.toThrow(
      'cube-layout-transpose values must be packed, uint32-aligned uint32 or float32 GPU data; received sint32'
    );
    await expect(runExample(graph, {...props, output: stridedView})).rejects.toThrow(
      'cube-layout-transpose output must be packed, uint32-aligned uint32 GPU data; received uint32'
    );
    await expect(runExample(graph, {...props, output: floatView})).rejects.toThrow(
      'cube-layout-transpose output must be packed, uint32-aligned uint32 GPU data; received float32'
    );
    await expect(runExample(graph, {...props, values: shortView})).rejects.toThrow(
      'cube-layout-transpose values must have 6 rows'
    );
    await expect(runExample(graph, {...props, output: shortView})).rejects.toThrow(
      'cube-layout-transpose output must have 6 rows'
    );
    await expect(runExample(graph, {...props, output: values})).rejects.toThrow(
      'cube-layout-transpose outputs must not share buffers with inputs: outputs[0] conflicts with inputs[0]'
    );
  } finally {
    device.destroy();
  }
});

test('the lens declares both packed orders and snapshots the word copy after its writer', async () => {
  const scenarioId = CUBE_LAYOUT_TRANSPOSE_SCENARIO_ID;
  const unregister = getLensScenario(scenarioId)
    ? undefined
    : registerCubeLayoutTransposeScenario();
  const scenario = getLensScenario(scenarioId);
  unregister?.();
  if (!scenario) throw new Error(`Missing registered scenario ${scenarioId}`);
  expect(scenario.element).toBe('GPUCubeLayoutTranspose');
  expect(scenario.rungs).toEqual(['result', 'datum', 'formula', 'kernel', 'graph']);
  const {record, captureNames} = await declareLensScenario(scenario);
  expect(record.choices.map(choice => choice.name)).toEqual(CUBE_LAYOUT_TRANSPOSE_OPERATOR.choices);
  expect(record.parameters).toEqual({missingCountWord: 0xffffffff});
  expect(captureNames).toEqual(['cellMajorValues', 'periodMajorValues', 'sourceIds', 'sourceRows']);
  expect(record.choices.map(({name, value}) => [name, value])).toEqual([
    ['from', 'cell-major'],
    ['cellCount', 2],
    ['periodCount', 3]
  ]);
  expect(record.axes.keySpaces).toMatchObject([
    {id: 'cell-major', shape: [3, 2], size: 6},
    {id: 'period-major', shape: [2, 3], size: 6}
  ]);
  expect(record.axes.axes).toMatchObject([{id: 'entity', keySpace: 'period-major', size: 6}]);
  expect(record.axes.relations).toMatchObject([
    {from: 'period-major', to: 'cell-major', cardinality: '1:1', ref: {capture: 'sourceRows'}}
  ]);
  expect(record.refs.formulas).toContainEqual(
    expect.objectContaining({
      id: 'gpu-dataframe:GPUCubeLayoutTranspose',
      symbols: [
        {id: 'input', role: 'input', binding: 'wgsl:cube'},
        {id: 'output', role: 'output', binding: 'wgsl:transposed'}
      ]
    })
  );

  const {nodes, resources} = record.graphs[0];
  expect(resources?.find(resource => resource.id === 'periodMajorValues')).toMatchObject({
    ownership: 'imported'
  });
  const writer = nodes.find(node => node.id === 'cube-layout-transpose-transpose');
  expect(writer).toMatchObject({
    constants: {CELL_COUNT: 2, PERIOD_COUNT: 3},
    dispatch: {invocationCount: 6},
    bindings: [
      {
        name: 'cube',
        resource: 'cellMajorValues',
        access: 'read',
        elementType: 'u32',
        elementOffset: 0,
        bindingByteLength: 24,
        length: 6
      },
      {
        name: 'transposed',
        resource: 'periodMajorValues',
        access: 'read_write',
        elementType: 'u32',
        elementOffset: 0,
        bindingByteLength: 24,
        length: 6
      }
    ]
  });
  const source = record.refs.sources.find(reference => reference.id === writer?.source);
  expect(source?.text).toContain('transposedOffset + period * CELL_COUNT + cell');
  expect(source?.text).toContain('cube[cubeOffset + index]');
  const snapshot = nodes.find(node => node.id === `${scenario.id}-snapshot-tap`);
  expect(snapshot?.reads).toEqual(expect.arrayContaining(captureNames));
  expect(nodes.indexOf(writer!)).toBeLessThan(nodes.indexOf(snapshot!));
});
