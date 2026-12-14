// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterEndmemberDiscovery,
  GPURasterSpectralISRA,
  GPURasterSpectralNMF,
  getGPUSpectralUnmixingParameterValues
} from '../../../src/raster-analysis/remote-sensing/spectral-unmixing/index';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {createRemoteSensingHarness} from './remote-sensing-test-utils';
import {
  computeISRAIteration,
  computeNMFSweep,
  DISCOVERY_MASK,
  DISCOVERY_SPECTRA,
  findMaximumTriangle,
  getInteriorAnchorSeed,
  NMF_MASK,
  NMF_SPECTRA
} from './spectral-factorization-oracle';

function expectFloat32Values(actual: number[], expected: number[], absoluteTolerance = 2e-5): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(absoluteTolerance);
    }
  }
}

function createStatusOutputs(harness: ReturnType<typeof createRemoteSensingHarness>) {
  return {
    iterationCount: harness.output('iterationCount', 'uint32', 1),
    converged: harness.output('converged', 'uint32', 1),
    iterationLimitReached: harness.output('iterationLimitReached', 'uint32', 1),
    invalidCount: harness.output('invalidCount', 'uint32', 1)
  };
}

function getBuffer(view: GraphDataView): Buffer {
  const buffer = view.buffer.defaultBuffer;
  if (!(buffer instanceof Buffer)) throw new Error('the fixture needs an imported Buffer');
  return buffer;
}

for (const maximumIterations of [0, 1, 4]) {
  it(`discovers the full-band maximum-area triangle under a ${maximumIterations}-round budget`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRemoteSensingHarness(device);
    const seed = getInteriorAnchorSeed();
    const discovery = new GPURasterEndmemberDiscovery({
      cellCount: DISCOVERY_SPECTRA.length,
      bandCount: 3,
      endmemberCount: 3,
      maximumIterations,
      values: harness.input(DISCOVERY_SPECTRA.flat()),
      mask: harness.mask(DISCOVERY_MASK.flat()),
      parameters: harness.mask([...getGPUSpectralUnmixingParameterValues({seed})]),
      output: {
        endmembers: harness.output('endmembers', 'float32', 9),
        sourceCellRows: harness.output('sourceCellRows', 'uint32', 3),
        validity: harness.output('validity', 'uint32', 1),
        status: {
          ...createStatusOutputs(harness),
          approximation: harness.output('approximation', 'uint32', 1)
        }
      }
    });
    const result = await harness.run(discovery);
    const rows = result['sourceCellRows'];
    const oracle = findMaximumTriangle(DISCOVERY_SPECTRA, DISCOVERY_MASK);
    if (maximumIterations === 0) {
      // The seeded interior anchor is followed by the farthest spectrum (row 2)
      // and then the row making the larger triangle with both (row 1).
      expect(rows).toEqual([3, 2, 1]);
    } else {
      expect([...rows].sort()).toEqual(oracle.rows);
    }
    expect(result['endmembers']).toEqual(rows.flatMap(row => DISCOVERY_SPECTRA[row]));
    expect(result['validity']).toEqual([1]);
    expect(result['approximation']).toEqual([1]);
    expect(result['invalidCount']).toEqual([2]);
    expect(result['iterationCount']).toEqual([Math.min(maximumIterations, 2)]);
    expect(result['converged']).toEqual([Number(maximumIterations > 1)]);
    expect(result['iterationLimitReached']).toEqual([Number(maximumIterations <= 1)]);
  });
}

it('retries an ill-conditioned simplex from another vertex during discovery initialization', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRemoteSensingHarness(device);
  const smallEdge = 1 / 4096;
  const result = await harness.run(
    new GPURasterEndmemberDiscovery({
      cellCount: 4,
      bandCount: 2,
      endmemberCount: 3,
      maximumIterations: 0,
      values: harness.input([0, 0, smallEdge, 0, 0, smallEdge, 1, 1]),
      parameters: harness.mask([
        ...getGPUSpectralUnmixingParameterValues({seed: getInteriorAnchorSeed()})
      ]),
      output: {
        endmembers: harness.output('endmembers', 'float32', 6),
        sourceCellRows: harness.output('sourceCellRows', 'uint32', 3),
        validity: harness.output('validity', 'uint32', 1),
        status: {
          ...createStatusOutputs(harness),
          approximation: harness.output('approximation', 'uint32', 1)
        }
      }
    })
  );
  // Anchor 3 and the opposite corner are selected before the third vertex. The two
  // near-axis choices are symmetric, and each gives double area smallEdge.
  const [anchor, opposite, third] = result['sourceCellRows'];
  expect([anchor, opposite]).toEqual([3, 0]);
  expect([1, 2]).toContain(third);
  const [anchorFirst, anchorSecond, oppositeFirst, oppositeSecond, thirdFirst, thirdSecond] =
    result['endmembers'];
  expect(
    Math.abs(
      (oppositeFirst - anchorFirst) * (thirdSecond - anchorSecond) -
        (oppositeSecond - anchorSecond) * (thirdFirst - anchorFirst)
    )
  ).toBe(smallEdge);
  expect(result['validity']).toEqual([1]);
  expect(result['iterationCount']).toEqual([0]);
  expect(result['converged']).toEqual([0]);
  expect(result['iterationLimitReached']).toEqual([1]);
});

it('rewrites discovery outputs when a replay has no resolvable simplex', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRemoteSensingHarness(device);
  const validSpectra = [...DISCOVERY_SPECTRA.slice(0, 4), [0, Number.NaN, 0]].flat();
  const values = harness.input(validSpectra);
  const parameters = harness.mask([
    ...getGPUSpectralUnmixingParameterValues({seed: getInteriorAnchorSeed()})
  ]);
  const output = {
    endmembers: harness.output('endmembers', 'float32', 9),
    sourceCellRows: harness.output('sourceCellRows', 'uint32', 3),
    validity: harness.output('validity', 'uint32', 1),
    status: {
      ...createStatusOutputs(harness),
      approximation: harness.output('approximation', 'uint32', 1)
    }
  };
  const statusViews = [
    output.validity,
    output.status.approximation,
    output.status.invalidCount,
    output.status.iterationCount,
    output.status.converged,
    output.status.iterationLimitReached
  ];
  try {
    harness.graph.add(
      new GPURasterEndmemberDiscovery({
        cellCount: 5,
        bandCount: 3,
        endmemberCount: 3,
        maximumIterations: 1,
        values,
        parameters,
        output
      })
    );
    const compiled = harness.graph.compile();
    try {
      const commonBand = 2 ** 100;
      const unresolvedSpectra = [
        [
          [1, 0, 0],
          [2, 0, 0],
          [3, 0, 0],
          [4, 0, 0],
          [5, 0, 0]
        ],
        // A right triangle whose unit edges underflow when squared at the tile scale.
        [
          [commonBand, 0, 0],
          [commonBand, 1, 0],
          [commonBand, 0, 1],
          [commonBand, 0, 1],
          [commonBand, 1, 0]
        ]
      ];
      for (const spectrum of unresolvedSpectra) {
        getBuffer(values).write(Float32Array.from(validSpectra));
        submitGraph(device, compiled, undefined);
        const validRows = await readUint32(getBuffer(output.sourceCellRows));
        expect([...validRows].sort()).toEqual([0, 1, 2]);
        const validStatus = await Promise.all(statusViews.map(view => readUint32(getBuffer(view))));
        expect(validStatus.flat()).toEqual([1, 1, 1, 1, 0, 1]);
        // A budget exit could already have left this word zero. Poison it to detect a missing writer.
        getBuffer(output.status.converged).write(Uint32Array.of(99));

        getBuffer(values).write(Float32Array.from(spectrum.flat()));
        submitGraph(device, compiled, undefined);
        expect(await readFloat32(getBuffer(output.endmembers))).toEqual(Array(9).fill(Number.NaN));
        expect(await readUint32(getBuffer(output.sourceCellRows))).toEqual(
          Array(3).fill(0xffffffff)
        );
        const invalidStatus = await Promise.all(
          statusViews.map(view => readUint32(getBuffer(view)))
        );
        expect(invalidStatus.flat()).toEqual([0, 0, 0, 0, 0, 0]);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const view of [
      values,
      parameters,
      output.endmembers,
      output.sourceCellRows,
      ...statusViews
    ]) {
      getBuffer(view).destroy();
    }
  }
});

for (const maximumIterations of [0, 1, 2]) {
  it(`reports ISRA coefficients and statuses at a ${maximumIterations}-iteration budget`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRemoteSensingHarness(device);
    const spectra = [
      [4, 3, 1],
      [0, 0, 0],
      [2, -20, 1],
      [4, 0, 0],
      [1, -1, 3]
    ];
    const signatures = [
      [1, 1, 0],
      [1, 0, 1]
    ];
    const mask = [
      [1, 1, 1],
      [1, 1, 1],
      [1, 0, 1],
      [1, 0, 0],
      [1, 1, 1]
    ];
    const abundances = harness.output('abundances', 'float32', 11);
    getBuffer(abundances).write(new Float32Array(11).fill(99));
    const result = await harness.run(
      new GPURasterSpectralISRA({
        cellCount: spectra.length,
        bandCount: 3,
        endmemberCount: 2,
        maximumIterations,
        values: harness.input(spectra.flat()),
        endmembers: harness.input(signatures.flat()),
        parameters: harness.mask([...getGPUSpectralUnmixingParameterValues()]),
        mask: harness.mask(mask.flat()),
        output: {
          abundances,
          residual: harness.output('residual', 'float32', 5),
          validity: harness.output('validity', 'uint32', 5),
          iterationCount: harness.output('iterationCount', 'uint32', 5),
          converged: harness.output('converged', 'uint32', 5),
          iterationLimitReached: harness.output('iterationLimitReached', 'uint32', 5)
        }
      })
    );
    let expected = [
      [4, 4],
      [0, 0],
      [2, 2]
    ];
    for (let iteration = 0; iteration < maximumIterations; iteration++) {
      expected = expected.map((abundance, row) =>
        computeISRAIteration(spectra[row], signatures, abundance, mask[row])
      );
    }
    if (maximumIterations === 2)
      expectFloat32Values(result['abundances'].slice(0, 2), [49 / 19, 25 / 17]);
    expectFloat32Values(result['abundances'].slice(0, 10), [
      ...expected.flat(),
      Number.NaN,
      Number.NaN,
      Number.NaN,
      Number.NaN
    ]);
    expect(result['abundances'][10]).toBe(99);
    const secondStepResidual =
      (49 / 19 + 25 / 17 - 4) ** 2 + (49 / 19 - 3) ** 2 + (25 / 17 - 1) ** 2;
    expectFloat32Values(result['residual'], [
      [26, 8 / 9, secondStepResidual][maximumIterations],
      0,
      maximumIterations === 0 ? 5 : 0,
      Number.NaN,
      Number.NaN
    ]);
    const earlyIterations = Math.min(1, maximumIterations);
    expect(result['validity']).toEqual([1, 1, 1, 0, 0]);
    expect(result['iterationCount']).toEqual([
      maximumIterations,
      earlyIterations,
      earlyIterations,
      0,
      0
    ]);
    expect(result['converged']).toEqual([0, earlyIterations, earlyIterations, 0, 0]);
    expect(result['iterationLimitReached']).toEqual([
      1,
      1 - earlyIterations,
      1 - earlyIterations,
      0,
      0
    ]);
  });
}

it('stops ISRA on a stationary nonzero residual and invalidates a subnormal normalized square', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRemoteSensingHarness(device);
  const result = await harness.run(
    new GPURasterSpectralISRA({
      cellCount: 2,
      bandCount: 2,
      endmemberCount: 1,
      maximumIterations: 3,
      values: harness.input([1, 1, 2 ** 80, 1]),
      endmembers: harness.input([1, 0]),
      parameters: harness.mask([...getGPUSpectralUnmixingParameterValues()]),
      output: {
        abundances: harness.output('abundances', 'float32', 2),
        residual: harness.output('residual', 'float32', 2),
        validity: harness.output('validity', 'uint32', 2),
        iterationCount: harness.output('iterationCount', 'uint32', 2),
        converged: harness.output('converged', 'uint32', 2),
        iterationLimitReached: harness.output('iterationLimitReached', 'uint32', 2)
      }
    })
  );
  expectFloat32Values(result['abundances'], [1, Number.NaN]);
  expectFloat32Values(result['residual'], [1, Number.NaN]);
  expect(result['validity']).toEqual([1, 0]);
  expect(result['iterationCount']).toEqual([1, 1]);
  expect(result['converged']).toEqual([1, 0]);
  expect(result['iterationLimitReached']).toEqual([0, 0]);
});

it('matches the explicit reconstruction NMF oracle and rewrites outputs when parameters change', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRemoteSensingHarness(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'factorization-parameters',
    format: 'uint32',
    length: 2
  });
  const values = harness.input(NMF_SPECTRA.flat());
  const mask = harness.mask(NMF_MASK.flat());
  const output = {
    abundances: harness.output('abundances', 'float32', 11),
    endmembers: harness.output('endmembers', 'float32', 6),
    residual: harness.output('residual', 'float32', 1),
    validity: harness.output('validity', 'uint32', 5),
    status: createStatusOutputs(harness)
  };
  const allViews = [
    values,
    mask,
    output.abundances,
    output.endmembers,
    output.residual,
    output.validity,
    ...Object.values(output.status)
  ];
  try {
    getBuffer(output.abundances).write(new Float32Array(11).fill(99));
    harness.graph.add(
      new GPURasterSpectralNMF({
        cellCount: NMF_SPECTRA.length,
        bandCount: 3,
        endmemberCount: 2,
        maximumIterations: 1,
        values,
        mask,
        parameters: parameters.importToGraph(harness.graph),
        output
      })
    );
    const compiled = harness.graph.compile();
    try {
      for (const seed of [47, undefined, 0xfffffffe, 47]) {
        parameters.write(
          seed === undefined
            ? Uint32Array.of(0, 0x7fc00000)
            : getGPUSpectralUnmixingParameterValues({seed})
        );
        submitGraph(device, compiled, undefined);
        const [
          abundances,
          endmembers,
          residual,
          validity,
          iterationCount,
          converged,
          iterationLimitReached,
          invalidCount
        ] = await Promise.all([
          readFloat32(getBuffer(output.abundances)),
          readFloat32(getBuffer(output.endmembers)),
          readFloat32(getBuffer(output.residual)),
          readUint32(getBuffer(output.validity)),
          readUint32(getBuffer(output.status.iterationCount)),
          readUint32(getBuffer(output.status.converged)),
          readUint32(getBuffer(output.status.iterationLimitReached)),
          readUint32(getBuffer(output.status.invalidCount))
        ]);

        expect(abundances[10]).toBe(99);
        expect(invalidCount).toEqual([2]);
        if (seed === undefined) {
          expect(validity).toEqual(Array(5).fill(0));
          expect(abundances.slice(0, 10)).toEqual(Array(10).fill(Number.NaN));
          expect(endmembers).toEqual(Array(6).fill(Number.NaN));
          expect(residual).toEqual([Number.NaN]);
          expect(iterationCount).toEqual([0]);
          expect(converged).toEqual([0]);
          expect(iterationLimitReached).toEqual([0]);
        } else {
          const initial = computeNMFSweep(NMF_SPECTRA, NMF_MASK, 2, seed, false);
          const expected = computeNMFSweep(NMF_SPECTRA, NMF_MASK, 2, seed, true);
          expectFloat32Values(abundances.slice(0, 10), expected.abundances.flat());
          expectFloat32Values(endmembers, expected.endmembers.flat());
          expectFloat32Values(residual, [expected.residual]);
          expect(residual[0]).toBeLessThan(initial.residual);
          expect(validity).toEqual(expected.validity);
          expect(iterationCount).toEqual([1]);
          expect(converged).toEqual([0]);
          expect(iterationLimitReached).toEqual([1]);
        }
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    parameters.destroy();
    for (const view of allViews) getBuffer(view).destroy();
  }
});

for (const example of [
  {
    name: 'publishes a zero-energy seed',
    values: [0, 0, 0, 0],
    cellCount: 2,
    endmemberCount: 2,
    maximumIterations: 0,
    factor: 0,
    validity: [1, 1],
    invalidCount: 0,
    iterationLimitReached: 1
  },
  {
    name: 'withholds a fit with fewer usable rows than requested members',
    values: [1, 2, 3, -4],
    cellCount: 2,
    endmemberCount: 2,
    maximumIterations: 2,
    factor: Number.NaN,
    validity: [0, 0],
    invalidCount: 1,
    iterationLimitReached: 0
  },
  {
    name: 'withholds a fit whose seed residual overflows in original units',
    values: [2 ** 80, 0],
    cellCount: 1,
    endmemberCount: 1,
    maximumIterations: 1,
    factor: Number.NaN,
    validity: [0],
    invalidCount: 0,
    iterationLimitReached: 0
  }
]) {
  it(`NMF ${example.name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRemoteSensingHarness(device);
    const abundanceCount = example.cellCount * example.endmemberCount;
    const signatureValueCount = example.endmemberCount * 2;
    const result = await harness.run(
      new GPURasterSpectralNMF({
        cellCount: example.cellCount,
        bandCount: 2,
        endmemberCount: example.endmemberCount,
        maximumIterations: example.maximumIterations,
        values: harness.input(example.values),
        parameters: harness.mask([...getGPUSpectralUnmixingParameterValues({seed: 47})]),
        output: {
          abundances: harness.output('abundances', 'float32', abundanceCount),
          endmembers: harness.output('endmembers', 'float32', signatureValueCount),
          residual: harness.output('residual', 'float32', 1),
          validity: harness.output('validity', 'uint32', example.cellCount),
          status: createStatusOutputs(harness)
        }
      })
    );
    expectFloat32Values(result['abundances'], Array<number>(abundanceCount).fill(example.factor));
    expectFloat32Values(
      result['endmembers'],
      Array<number>(signatureValueCount).fill(example.factor)
    );
    expectFloat32Values(result['residual'], [example.factor]);
    expect(result['validity']).toEqual(example.validity);
    expect(result['invalidCount']).toEqual([example.invalidCount]);
    expect(result['iterationCount']).toEqual([0]);
    expect(result['converged']).toEqual([0]);
    expect(result['iterationLimitReached']).toEqual([example.iterationLimitReached]);
  });
}

for (const maximumIterations of [0, 5]) {
  it(`publishes the NMF seed or converged rank-one reconstruction with budget ${maximumIterations}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = createRemoteSensingHarness(device);
    const spectra = [
      [1, 2],
      [3, 6],
      [0, 0]
    ];
    const mask = [
      [1, 1],
      [1, 1],
      [1, 1]
    ];
    const seed = 47;
    const result = await harness.run(
      new GPURasterSpectralNMF({
        cellCount: 3,
        bandCount: 2,
        endmemberCount: 1,
        maximumIterations,
        values: harness.input(spectra.flat()),
        parameters: harness.mask([...getGPUSpectralUnmixingParameterValues({seed})]),
        output: {
          abundances: harness.output('abundances', 'float32', 3),
          endmembers: harness.output('endmembers', 'float32', 2),
          residual: harness.output('residual', 'float32', 1),
          validity: harness.output('validity', 'uint32', 3),
          status: createStatusOutputs(harness)
        }
      })
    );
    expect(result['validity']).toEqual([1, 1, 1]);
    expect(result['invalidCount']).toEqual([0]);
    if (maximumIterations === 0) {
      const expected = computeNMFSweep(spectra, mask, 1, seed, false);
      expectFloat32Values(result['abundances'], expected.abundances.flat());
      expectFloat32Values(result['endmembers'], expected.endmembers.flat());
      expectFloat32Values(result['residual'], [expected.residual]);
      expect(result['iterationCount']).toEqual([0]);
      expect(result['converged']).toEqual([0]);
      expect(result['iterationLimitReached']).toEqual([1]);
    } else {
      const reconstruction = result['abundances'].flatMap(abundance =>
        result['endmembers'].map(value => abundance * value)
      );
      expectFloat32Values(reconstruction, spectra.flat());
      expectFloat32Values(result['residual'], [0], 1e-9);
      expect(result['iterationCount']).toEqual([2]);
      expect(result['converged']).toEqual([1]);
      expect(result['iterationLimitReached']).toEqual([0]);
    }
  });
}
