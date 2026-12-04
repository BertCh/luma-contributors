// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {CPUSpatialInterferenceSensitivityOperation} from '../../../src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/cpu-spatial-interference-sensitivity-operation';
import {GPUSpatialInterferenceSensitivity} from '../../../src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/gpu-spatial-interference-sensitivity';
import {
  GPUSpatialInterferenceSensitivityOperation,
  type SpatialInterferenceSensitivityOperationProps
} from '../../../src/gpu-spatial-analysis/synthetic-control/interference-sensitivity/gpu-spatial-interference-sensitivity-operation';
import {GPUSpatialSyntheticControlOperation} from '../../../src/gpu-spatial-analysis/synthetic-control/gpu-spatial-synthetic-control-operation';
import {
  runOperationGraph,
  type OperationGraphInput,
  type OperationGraphRows
} from '../../utils/mixed-execution-test-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createInterferenceFixture,
  encodeInterferenceNetwork,
  INTERFERENCE_PANEL_OPTIONS,
  recomputeInterferenceFit
} from './interference-sensitivity-oracle';

function expectClose(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  relativeTolerance = 0
) {
  expect(actual.length).toBe(expected.length);
  for (let component = 0; component < expected.length; component++) {
    const value = expected[component];
    if (Number.isNaN(value)) expect(actual[component]).toBeNaN();
    else {
      expect(Number.isFinite(actual[component])).toBe(true);
      expect(Math.abs(actual[component] - value)).toBeLessThanOrEqual(
        1e-4 + relativeTolerance * Math.abs(value)
      );
    }
  }
}

function createGraphFixture(fixture: ReturnType<typeof createInterferenceFixture>) {
  const inputs: Record<string, OperationGraphInput> = {};
  const bind = (name: string, values: Uint32Array | Float32Array) => {
    inputs[name] = {format: values instanceof Uint32Array ? 'uint32' : 'float32', values};
    return name;
  };
  const {panel, configurations} = fixture;
  const props: SpatialInterferenceSensitivityOperationProps = {
    ...INTERFERENCE_PANEL_OPTIONS,
    outcomes: bind('outcomes', panel.outcomes),
    parameters: bind('parameters', panel.parameters),
    treatment: bind('treatment', panel.treatment),
    clusterIds: bind('clusterIds', panel.clusterIds),
    configurations: configurations.map((configuration, index) => {
      const {offsets, neighbors, weights} = encodeInterferenceNetwork(
        configuration.network,
        configuration.strength
      );
      const name = (port: string) => `mapping-${index}-${port}`;
      return {
        spatialWeights: {
          offsets: bind(name('offsets'), offsets),
          neighbors: bind(name('neighbors'), neighbors),
          weights: bind(name('weights'), weights),
          status: {
            complete: bind(
              name('weightsComplete'),
              Uint32Array.of(configuration.inputIncomplete ? 0 : 1)
            )
          }
        },
        output: {
          exposure: name('exposure'),
          coefficients: name('coefficients'),
          standardErrors: name('standardErrors'),
          validity: name('validity'),
          clusterCount: name('clusterCount'),
          supportCounts: name('supportCounts'),
          status: {
            complete: name('complete'),
            invalidCount: name('invalidCount'),
            inputIncomplete: name('inputIncomplete')
          }
        }
      };
    })
  };
  const outputs = props.configurations.flatMap(({output: {status, ...views}}) => [
    ...Object.values(views),
    ...Object.values(status)
  ]);
  return {inputs, outputs, props};
}

function expectFit(
  rows: Record<string, OperationGraphRows>,
  output: SpatialInterferenceSensitivityOperationProps['configurations'][number]['output'],
  expected: ReturnType<typeof recomputeInterferenceFit>
) {
  const {status, ...values} = output;
  const names = {...values, ...status};
  const exposureScale = Math.max(...expected.exposure) || 1;
  const normalizeExposure = (values: ArrayLike<number>) =>
    Array.from(values, value => value / exposureScale);
  expectClose(normalizeExposure(rows[names.exposure]), normalizeExposure(expected.exposure));
  expectClose(rows[names.coefficients], expected.coefficients, 1e-5);
  // Compare spillover uncertainty in normalized predictor units, including near-zero errors.
  const normalizeErrors = (values: ArrayLike<number>) =>
    Array.from(values, (value, component) => (component === 2 ? value * exposureScale : value));
  expectClose(
    normalizeErrors(rows[names.standardErrors]),
    normalizeErrors(expected.standardErrors)
  );
  for (const field of [
    'supportCounts',
    'validity',
    'clusterCount',
    'complete',
    'invalidCount',
    'inputIncomplete'
  ] as const) {
    const actual = rows[names[field]];
    expect(actual).toBeInstanceOf(Uint32Array);
    expect(Array.from(actual)).toEqual(expected[field]);
  }
}

it('compares mapping and strength sensitivity with an independent dense DiD oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInterferenceFixture();
  const {inputs, outputs, props} = createGraphFixture(fixture);
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUSpatialInterferenceSensitivityOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUSpatialInterferenceSensitivityOperation(props)]
  });
  for (const [index, configuration] of fixture.configurations.entries()) {
    const {output} = props.configurations[index];
    const expected = recomputeInterferenceFit(fixture.panel, configuration);
    expectFit(gpu, output, expected);
    expectFit(cpu, output, expected);
  }

  const {configurations, ...panelProps} = props;
  const [
    {
      spatialWeights,
      output: {supportCounts: _supportCounts, ...output}
    }
  ] = configurations;
  const {status, ...views} = output;
  const standaloneOutputs = [...Object.values(views), ...Object.values(status)];
  const baselineInputs = Object.fromEntries(
    [
      props.outcomes,
      props.parameters,
      props.treatment,
      props.clusterIds,
      spatialWeights.offsets,
      spatialWeights.neighbors,
      spatialWeights.weights,
      spatialWeights.status!.complete!
    ].map(name => [name, inputs[name]])
  );
  const standalone = await runOperationGraph(device, {
    inputs: baselineInputs,
    outputs: standaloneOutputs,
    operations: [
      new GPUSpatialSyntheticControlOperation({
        ...panelProps,
        method: 'difference-in-differences',
        spatialWeights,
        output
      })
    ]
  });
  for (const name of standaloneOutputs) {
    const actual = gpu[name];
    const expected = standalone[name];
    expect(new Uint8Array(actual.buffer, actual.byteOffset, actual.byteLength)).toEqual(
      new Uint8Array(expected.buffer, expected.byteOffset, expected.byteLength)
    );
  }
});

it('publishes identifiable coefficients, support and unavailable CR1 with one cluster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInterferenceFixture();
  fixture.panel.clusterIds.fill(0);
  fixture.configurations.splice(1);
  const {inputs, outputs, props} = createGraphFixture(fixture);
  const expected = recomputeInterferenceFit(fixture.panel, fixture.configurations[0]);
  const gpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new GPUSpatialInterferenceSensitivityOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs,
    operations: [new CPUSpatialInterferenceSensitivityOperation(props)]
  });
  expectFit(gpu, props.configurations[0].output, expected);
  expectFit(cpu, props.configurations[0].output, expected);
});

it('runs 17 mappings through the CPU graph with an own __proto__ output', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInterferenceFixture();
  const [baseline] = fixture.configurations;
  fixture.configurations = Array.from({length: 17}, () => baseline);
  const {props, inputs, outputs} = createGraphFixture(fixture);
  const namedOutput = props.configurations[16].output;
  const originalName = namedOutput.supportCounts;
  namedOutput.supportCounts = '__proto__';
  expect(() => new GPUSpatialInterferenceSensitivityOperation(props)).toThrow(
    /^spatial-interference-sensitivity configurations length must be an integer in \[1, 16\]/
  );
  const cpu = await runOperationGraph(device, {
    inputs,
    outputs: outputs.map(name => (name === originalName ? '__proto__' : name)),
    operations: [new CPUSpatialInterferenceSensitivityOperation(props)]
  });
  expect(Object.hasOwn(cpu, '__proto__')).toBe(true);
  const expected = recomputeInterferenceFit(fixture.panel, baseline);
  for (const {output} of props.configurations) expectFit(cpu, output, expected);
});

it('reports CPU graph shape errors with the operation ID and configuration index', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createInterferenceFixture();
  fixture.configurations.splice(2);
  const {props, inputs, outputs} = createGraphFixture(fixture);
  const offsetsName = props.configurations[1].spatialWeights.offsets;
  inputs[offsetsName] = {format: 'uint32', values: new Uint32Array(6)};
  await expect(
    runOperationGraph(device, {
      inputs,
      outputs,
      operations: [
        new CPUSpatialInterferenceSensitivityOperation({...props, id: 'interference-shape'})
      ]
    })
  ).rejects.toThrow(/^interference-shape configurations\[1\]\.offsets must have 7 rows/);
});

it('rewrites only the bound support row on certificate and treatment changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {panel, configurations} = createInterferenceFixture();
  const [{network, strength}] = configurations;
  const {offsets, neighbors, weights} = encodeInterferenceNetwork(network, strength);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const bind = <Format extends 'float32' | 'uint32' | 'uint32x4'>(
    format: Format,
    values: number | Float32Array | Uint32Array
  ) => {
    const buffer =
      typeof values === 'number'
        ? createOutputBuffer(device, values)
        : createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, `port-${buffers.length}`, buffer, format)};
  };
  try {
    const certificate = bind('uint32', Uint32Array.of(1));
    const treatment = bind('uint32', panel.treatment);
    const spatialWeights = {
      offsets: bind('uint32', offsets).view,
      neighbors: bind('uint32', neighbors).view,
      weights: bind('float32', weights).view
    };
    const makeOutput = () => {
      const support = bind('uint32x4', 12);
      support.buffer.write(new Uint32Array(12).fill(99));
      const coefficients = bind('float32', 3);
      const exposure = bind('float32', INTERFERENCE_PANEL_OPTIONS.unitCount);
      const inputIncomplete = bind('uint32', 1);
      return {
        support: support.buffer,
        coefficients: coefficients.buffer,
        exposure: exposure.buffer,
        inputIncomplete: inputIncomplete.buffer,
        views: {
          supportCounts: graph.createDataView(support.view.buffer, {
            format: 'uint32x4',
            byteOffset: 16,
            length: 1
          }),
          coefficients: coefficients.view,
          exposure: exposure.view,
          standardErrors: bind('float32', 3).view,
          validity: bind('uint32', 1).view,
          clusterCount: bind('uint32', 1).view,
          status: {
            complete: bind('uint32', 1).view,
            invalidCount: bind('uint32', 1).view,
            inputIncomplete: inputIncomplete.view
          }
        }
      };
    };
    const first = makeOutput();
    const second = makeOutput();
    graph.add(
      new GPUSpatialInterferenceSensitivity({
        ...INTERFERENCE_PANEL_OPTIONS,
        outcomes: bind('float32', panel.outcomes).view,
        parameters: bind('float32', panel.parameters).view,
        treatment: treatment.view,
        clusterIds: bind('uint32', panel.clusterIds).view,
        configurations: [
          {
            spatialWeights: {...spatialWeights, status: {complete: certificate.view}},
            output: first.views
          },
          {spatialWeights, output: second.views}
        ]
      })
    );
    compiled = graph.compile();
    const surrounding = [99, 99, 99, 99];
    for (const complete of [1, 0, 1]) {
      certificate.buffer.write(Uint32Array.of(complete));
      submitGraph(device, compiled, undefined);
      const expectedCounts = complete ? [1, 2, 1, 2] : [0, 0, 0, 0];
      expect(await readUint32(first.support)).toEqual([
        ...surrounding,
        ...expectedCounts,
        ...surrounding
      ]);
      expect(await readUint32(second.support)).toEqual([
        ...surrounding,
        1,
        2,
        1,
        2,
        ...surrounding
      ]);
      expect(await readUint32(first.inputIncomplete)).toEqual([1 - complete]);
      expect(await readUint32(second.inputIncomplete)).toEqual([0]);
      expectClose(await readFloat32(first.coefficients), complete ? [2, 5, 4] : [NaN, NaN, NaN]);
      expectClose(await readFloat32(second.coefficients), [2, 5, 4]);
    }
    const lastTreatmentByteOffset = (panel.treatment.length - 1) * Uint32Array.BYTES_PER_ELEMENT;
    // The last treated unit is never a neighbor, so changing its label leaves every dose finite.
    for (const treatmentWord of [2, 1]) {
      treatment.buffer.write(Uint32Array.of(treatmentWord), lastTreatmentByteOffset);
      submitGraph(device, compiled, undefined);
      const expectedCounts = treatmentWord === 1 ? [1, 2, 1, 2] : [0, 0, 0, 0];
      for (const output of [first, second]) {
        expect(await readFloat32(output.exposure)).toEqual([0, 1, 2, 0, 1, 2]);
        expect(await readUint32(output.inputIncomplete)).toEqual([0]);
        expect(await readUint32(output.support)).toEqual([
          ...surrounding,
          ...expectedCounts,
          ...surrounding
        ]);
      }
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});
