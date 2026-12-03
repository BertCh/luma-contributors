// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {
  GPUSegregationChange,
  getGPUSegregationChangeValueCount,
  type GPUSegregationChangeOutput
} from '../../../src/gpu-spatial-analysis/segregation-change/index';
import {getGPUSegregationLayout} from '../../../src/gpu-spatial-analysis/segregation/segregation-layout';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  expectClose,
  GraphRig
} from '../../gpu-spatial-analysis/areal-interpolation/areal-interpolation-harness';
import {
  BINARY_DISSIMILARITY_COLUMN,
  BINARY_POPULATIONS,
  computeSegregationChangeReference,
  DIRECTED_WEIGHTS,
  getPairedOrder,
  getPooledOrders,
  getSeededPairedOrders,
  MULTIGROUP_POPULATIONS,
  PAIRED_SWAPS
} from './segregation-change-reference';

function createDestinations(rig: GraphRig, valueCount: number, replicates: number) {
  const indices = rig.output('float32', 4 * valueCount);
  const validity = rig.output('uint32', 4 * valueCount);
  const components = rig.output('float32', 4 * (valueCount + 2));
  components.buffer.write(new Float32Array(4 * (valueCount + 2)).fill(-12345));
  const distribution = rig.output('float32', replicates * valueCount);
  const pValue = rig.output('float32', valueCount);
  const validCount = rig.output('uint32', valueCount);
  const extremeCount = rig.output('uint32', valueCount);
  const complete = rig.output('uint32', 1);
  const approximation = rig.output('uint32', 1);
  const output: GPUSegregationChangeOutput = {
    indices: indices.view,
    validity: validity.view,
    decomposition: rig.graph.createDataView(components.view.buffer, {
      format: 'float32x4',
      length: valueCount,
      byteOffset: 16
    }),
    randomization: {
      distribution: distribution.view,
      pValue: pValue.view,
      validCount: validCount.view,
      extremeCount: extremeCount.view
    },
    status: {complete: complete.view, approximation: approximation.view}
  };
  return {
    output,
    indices,
    validity,
    components,
    distribution,
    pValue,
    validCount,
    extremeCount,
    complete,
    approximation
  };
}

async function expectResults(
  destinations: ReturnType<typeof createDestinations>,
  reference: ReturnType<typeof computeSegregationChangeReference>,
  complete = 1
) {
  const [
    indices,
    validity,
    components,
    distribution,
    pValue,
    validCount,
    extremeCount,
    status,
    approximation
  ] = await Promise.all([
    destinations.indices.readFloat32(),
    destinations.validity.readUint32(),
    destinations.components.readFloat32(),
    destinations.distribution.readFloat32(),
    destinations.pValue.readFloat32(),
    destinations.validCount.readUint32(),
    destinations.extremeCount.readUint32(),
    destinations.complete.readUint32(),
    destinations.approximation.readUint32()
  ]);
  expectClose(indices, reference.indices, 'scenario-major statistics', 2e-5, 3e-6);
  expect(validity).toEqual(reference.validity);
  expectClose(
    components.slice(4, -4),
    reference.decomposition,
    'cell-major Shapley components',
    2e-5,
    3e-6
  );
  expect([...components.slice(0, 4), ...components.slice(-4)]).toEqual(Array(8).fill(-12345));
  expectClose(distribution, reference.distribution, 'replicate-major differences', 2e-5, 3e-6);
  expect(validCount).toEqual(reference.validCount);
  // The float64 oracle checks the values above. Exact ties are defined on the GPU's computed
  // float32 changes; a mathematical tie can round differently when rows are reordered.
  const valueCount = validCount.length;
  const replicates = distribution.length / valueCount;
  for (let value = 0; value < valueCount; value++) {
    const observed = Math.fround(indices[3 * valueCount + value] - indices[value]);
    let extreme = 0;
    for (let replicate = 0; replicate < replicates; replicate++) {
      const difference = distribution[replicate * valueCount + value];
      if (Number.isFinite(difference) && Math.abs(difference) >= Math.abs(observed)) extreme++;
    }
    expect(extremeCount[value]).toBe(extreme);
    if (Number.isFinite(observed) && validCount[value] === replicates) {
      expectClose(
        [pValue[value]],
        [(1 + extreme) / (1 + replicates)],
        'two-sided Monte Carlo plus-one p-value',
        0,
        3e-7
      );
    } else {
      expect(pValue[value]).toBeNaN();
    }
  }
  expect(status).toEqual([complete]);
  expect(approximation).toEqual([1]);
}

it('matches all global columns, counts both exact sign ties and clears inference on invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device);
  try {
    const replicates = PAIRED_SWAPS.length;
    const valueCount = getGPUSegregationChangeValueCount('global', 3, 2);
    const destinations = createDestinations(rig, valueCount, replicates);
    const uploads = BINARY_POPULATIONS.map(values => {
      const upload = rig.output('float32', values.length);
      upload.buffer.write(Float32Array.from(values));
      return upload;
    });
    const populations = [
      uploads[0].view,
      uploads[1].view,
      uploads[2].view,
      uploads[3].view
    ] as const;
    const swaps = rig.output('uint32', 3 * replicates);
    swaps.buffer.write(Uint32Array.from(PAIRED_SWAPS.flat()));
    rig.run(
      new GPUSegregationChange({
        populations,
        groupCount: 2,
        supportId: 'three-aligned-units',
        counterfactualMethod: 'known-interaction',
        randomization: {model: 'paired-support-label-exchange', replicates, swaps: swaps.view},
        output: destinations.output
      })
    );
    const reference = {
      populations: BINARY_POPULATIONS,
      groupCount: 2,
      orders: PAIRED_SWAPS.map(getPairedOrder)
    };
    await expectResults(destinations, computeSegregationChangeReference(reference));
    const pValues = await destinations.pValue.readFloat32();
    expect(pValues[BINARY_DISSIMILARITY_COLUMN]).toBeCloseTo(3 / 5, 6);

    const invalidSwaps = [...PAIRED_SWAPS.slice(0, 2), [2, 0, 0], PAIRED_SWAPS[3]];
    swaps.buffer.write(Uint32Array.from(invalidSwaps.flat()));
    rig.resubmit();
    await expectResults(
      destinations,
      computeSegregationChangeReference({...reference, orders: invalidSwaps.map(getPairedOrder)}),
      0
    );

    // Invalid counterfactual data withholds the components, while observed endpoint inference
    // still has all its draws and continues to report the original p-values.
    const invalidCounterfactual: number[] = [...BINARY_POPULATIONS[1]];
    invalidCounterfactual[0] = NaN;
    uploads[1].buffer.write(Float32Array.from(invalidCounterfactual));
    swaps.buffer.write(Uint32Array.from(PAIRED_SWAPS.flat()));
    rig.resubmit();
    await expectResults(
      destinations,
      computeSegregationChangeReference({
        ...reference,
        populations: [BINARY_POPULATIONS[0], invalidCounterfactual, ...BINARY_POPULATIONS.slice(2)]
      }),
      0
    );
  } finally {
    rig.destroy();
  }
});

it('publishes decomposition alone and writes both words of a packed status buffer', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device);
  try {
    const valueCount = getGPUSegregationChangeValueCount('global', 3, 2);
    const destinations = createDestinations(rig, valueCount, 1);
    const status = rig.output('uint32', 2);
    status.buffer.write(Uint32Array.of(7, 9));
    const statusWord = (byteOffset: number) =>
      rig.graph.createDataView(status.view.buffer, {format: 'uint32', length: 1, byteOffset});
    const [baseline, composition, spatial, finalPopulation] = BINARY_POPULATIONS.map(values =>
      rig.input(Float32Array.from(values), 'float32')
    );
    rig.run(
      new GPUSegregationChange({
        populations: [baseline, composition, spatial, finalPopulation],
        groupCount: 2,
        supportId: 'three-aligned-units',
        counterfactualMethod: 'known-interaction',
        output: {
          ...destinations.output,
          randomization: undefined,
          status: {complete: statusWord(0), approximation: statusWord(4)}
        }
      })
    );
    const components = await destinations.components.readFloat32();
    const start = 4 + 4 * BINARY_DISSIMILARITY_COLUMN;
    expectClose(components.slice(start, start + 4), [8 / 15, 1 / 3, 1 / 5, 0], 'Shapley terms');
    expect(await status.readUint32()).toEqual([1, 0]);
  } finally {
    rig.destroy();
  }
});

it.each([
  'near-tie',
  'undefined-endpoints'
] as const)('counts the supplied draw correctly for %s', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device);
  try {
    const nearTie = fixture === 'near-tie';
    const population = 2 ** 20;
    const baseline = rig.input(
      nearTie ? new Float32Array(4).fill(population) : Float32Array.of(1, 0, 1, 0),
      'float32'
    );
    const finalPopulation = rig.input(
      nearTie
        ? Float32Array.of(population + 1, population - 1, population - 1, population + 1)
        : Float32Array.of(0, 1, 0, 1),
      'float32'
    );
    const valueCount = getGPUSegregationChangeValueCount('global', 2, 2);
    const destinations = createDestinations(rig, valueCount, 1);
    rig.run(
      new GPUSegregationChange({
        populations: [baseline, baseline, finalPopulation, finalPopulation],
        groupCount: 2,
        supportId: 'two-aligned-units',
        counterfactualMethod: fixture,
        randomization: {
          model: 'paired-support-label-exchange',
          replicates: 1,
          swaps: rig.input(Uint32Array.of(1, 0), 'uint32')
        },
        output: destinations.output
      })
    );
    const column = BINARY_DISSIMILARITY_COLUMN;
    const indices = await destinations.indices.readFloat32();
    const distribution = await destinations.distribution.readFloat32();
    expectClose([distribution[column]], [0], 'equal draw dissimilarities', 0, 2 ** -22);
    expect((await destinations.validCount.readUint32())[column]).toBe(1);
    expect((await destinations.extremeCount.readUint32())[column]).toBe(0);
    const pValue = (await destinations.pValue.readFloat32())[column];
    if (nearTie) {
      expectClose(
        [indices[3 * valueCount + column] - indices[column]],
        [1 / population],
        'observed dissimilarity change',
        0,
        2 ** -22
      );
      expect(pValue).toBe(1 / 2);
    } else {
      const validity = await destinations.validity.readUint32();
      expect(validity[column]).toBe(0);
      expect(validity[3 * valueCount + column]).toBe(0);
      expect(pValue).toBeNaN();
    }
  } finally {
    rig.destroy();
  }
});

it('withholds dependent values on invalid self weight and recovers on valid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device);
  try {
    const population = rig.input(Float32Array.of(8, 2, 2, 8), 'float32');
    const parameters = rig.output('float32', 2);
    parameters.buffer.write(Float32Array.of(1, 0.5));
    const weights = {
      offsets: rig.input(Uint32Array.of(0, 1, 2), 'uint32'),
      neighbors: rig.input(Uint32Array.of(1, 0), 'uint32'),
      weights: rig.input(Float32Array.of(2, 2), 'float32')
    };
    const destinations = createDestinations(rig, 8, 1);
    rig.run(
      new GPUSegregationChange({
        populations: [population, population, population, population],
        groupCount: 2,
        scope: 'localEnvironment',
        scales: [null, weights],
        parameters: parameters.view,
        supportId: 'two-aligned-units',
        counterfactualMethod: 'identical-tables',
        randomization: {
          model: 'paired-support-label-exchange',
          replicates: 1,
          swaps: rig.input(Uint32Array.of(0, 0), 'uint32')
        },
        output: destinations.output
      })
    );
    const aspatial = [0.8, 0.2, 0.2, 0.8];
    const check = async (weighted: number[], valid: number) => {
      const indices = await destinations.indices.readFloat32();
      const validity = await destinations.validity.readUint32();
      for (let scenario = 0; scenario < 4; scenario++) {
        expectClose(
          indices.slice(8 * scenario, 8 * (scenario + 1)),
          [...aspatial, ...weighted],
          'shares'
        );
        expect(validity.slice(8 * scenario, 8 * (scenario + 1))).toEqual([
          1,
          1,
          1,
          1,
          valid,
          valid,
          valid,
          valid
        ]);
      }
      expect(await destinations.complete.readUint32()).toEqual([valid]);
      expect(await destinations.validCount.readUint32()).toEqual([
        1,
        1,
        1,
        1,
        valid,
        valid,
        valid,
        valid
      ]);
      expectClose(
        await destinations.pValue.readFloat32(),
        [1, 1, 1, 1, ...new Array(4).fill(valid ? 1 : NaN)],
        'parameter-dependent p-values'
      );
    };
    await check([0.4, 0.6, 0.6, 0.4], 1);
    parameters.buffer.write(Float32Array.of(-1, 0.5));
    rig.resubmit();
    await check([NaN, NaN, NaN, NaN], 0);
    parameters.buffer.write(Float32Array.of(2, 0.5));
    rig.resubmit();
    await check([0.5, 0.5, 0.5, 0.5], 1);
  } finally {
    rig.destroy();
  }
});

it('withholds Atkinson columns when the live aversion is outside the open unit interval', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device);
  try {
    const population = rig.input(Float32Array.of(8, 2, 2, 8), 'float32');
    const parameters = rig.output('float32', 2);
    parameters.buffer.write(Float32Array.of(1, 1));
    const layout = getGPUSegregationLayout(2);
    const destinations = createDestinations(rig, layout.stride, 1);
    rig.run(
      new GPUSegregationChange({
        populations: [population, population, population, population],
        groupCount: 2,
        parameters: parameters.view,
        supportId: 'two-aligned-units',
        counterfactualMethod: 'identical-tables',
        output: {...destinations.output, randomization: undefined}
      })
    );
    const flags = Array.from({length: layout.stride}, (_, column) =>
      Number(column < layout.atkinson || column >= layout.atkinson + 2)
    );
    expect(await destinations.validity.readUint32()).toEqual([
      ...flags,
      ...flags,
      ...flags,
      ...flags
    ]);
    expect(await destinations.complete.readUint32()).toEqual([0]);
  } finally {
    rig.destroy();
  }
});

it('withholds all-zero environment shares when finite counts overflow the total', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device);
  try {
    const population = rig.input(Float32Array.of(2 ** 127, 2 ** 127), 'float32');
    const destinations = createDestinations(rig, 2, 1);
    rig.run(
      new GPUSegregationChange({
        populations: [population, population, population, population],
        groupCount: 2,
        scope: 'localEnvironment',
        supportId: 'one-unit',
        counterfactualMethod: 'identical-tables',
        output: {...destinations.output, randomization: undefined}
      })
    );
    expect(await destinations.validity.readUint32()).toEqual(new Array(8).fill(0));
    expect(await destinations.indices.readFloat32()).toEqual(new Array(8).fill(NaN));
    expect(await destinations.complete.readUint32()).toEqual([0]);
  } finally {
    rig.destroy();
  }
});

it.each([
  ['global', 'environment', 'pooled-row-permutation'],
  ['localEnvironment', 'environment', 'pooled-row-permutation'],
  ['localEntropy', 'environment', 'paired-support-label-exchange'],
  ['localDissimilarity', 'environment', 'paired-support-label-exchange'],
  ['localTheil', 'smoothed-population', 'pooled-row-permutation']
] as const)('matches %s on directed scales in %s form under %s', async (scope, spatialForm, model) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new GraphRig(device);
  try {
    const groupCount = 3;
    const unitCount = 4;
    const replicates = 4;
    const firstSeed = 36431;
    const secondSeed = 831;
    const destinations = createDestinations(
      rig,
      getGPUSegregationChangeValueCount(scope, unitCount, groupCount, 2),
      replicates
    );
    const seed = rig.output('uint32', 1);
    seed.buffer.write(Uint32Array.of(firstSeed));
    const overflow = rig.output('uint32', 1);
    overflow.buffer.write(Uint32Array.of(0));
    const weights = {
      offsets: rig.input(Uint32Array.from(DIRECTED_WEIGHTS.offsets), 'uint32'),
      neighbors: rig.input(Uint32Array.from(DIRECTED_WEIGHTS.neighbors), 'uint32'),
      weights: rig.input(Float32Array.from(DIRECTED_WEIGHTS.weights), 'float32'),
      status: {overflow: overflow.view}
    };
    const selfWeight = 0.75;
    const atkinsonInequalityAversion = Math.fround(0.4);
    const reference = {
      populations: MULTIGROUP_POPULATIONS,
      groupCount,
      scope,
      spatialForm,
      scales: [null, DIRECTED_WEIGHTS],
      selfWeight,
      atkinsonInequalityAversion
    };
    rig.run(
      new GPUSegregationChange({
        populations: [
          rig.input(Float32Array.from(MULTIGROUP_POPULATIONS[0]), 'float32'),
          rig.input(Float32Array.from(MULTIGROUP_POPULATIONS[1]), 'float32'),
          rig.input(Float32Array.from(MULTIGROUP_POPULATIONS[2]), 'float32'),
          rig.input(Float32Array.from(MULTIGROUP_POPULATIONS[3]), 'float32')
        ],
        groupCount,
        scope,
        spatialForm,
        scales: [null, weights],
        selfWeight,
        atkinsonInequalityAversion,
        supportId: 'four-aligned-units',
        counterfactualMethod: 'directed-neighborhood-fixture',
        randomization: {model, replicates, seed: seed.view},
        output: destinations.output
      })
    );
    const getOrders = model === 'pooled-row-permutation' ? getPooledOrders : getSeededPairedOrders;
    const firstReference = computeSegregationChangeReference({
      ...reference,
      orders: getOrders(firstSeed, unitCount, replicates)
    });
    await expectResults(destinations, firstReference);
    seed.buffer.write(Uint32Array.of(secondSeed));
    rig.resubmit();
    const secondReference = computeSegregationChangeReference({
      ...reference,
      orders: getOrders(secondSeed, unitCount, replicates)
    });
    expect(firstReference.distribution).not.toEqual(secondReference.distribution);
    await expectResults(destinations, secondReference);

    if (scope === 'global') {
      const completePValues = await destinations.pValue.readFloat32();
      overflow.buffer.write(Uint32Array.of(1));
      rig.resubmit();
      const {stride, diversity} = getGPUSegregationLayout(groupCount);
      const pValues = await destinations.pValue.readFloat32();
      expectClose(pValues.slice(0, stride), completePValues.slice(0, stride), 'aspatial p-values');
      for (let column = 0; column < stride; column++) {
        if (column === diversity) {
          expect(pValues[stride + column]).toBe(completePValues[stride + column]);
        } else {
          expect(pValues[stride + column]).toBeNaN();
        }
      }
      expect(await destinations.complete.readUint32()).toEqual([0]);
    }
  } finally {
    rig.destroy();
  }
});
