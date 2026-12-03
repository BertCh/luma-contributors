// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUEnsembleKalmanFilterParameterValues,
  GPUEnsembleKalmanFilter,
  type GPUEnsembleKalmanFilterStatus
} from '../../../src/analysis-core/ensemble-kalman/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeEnsembleKalmanOracle, type EnsembleOracleInput} from './ensemble-kalman-oracle';

const SENTINEL = 777;
const COMPARISON_TOLERANCE = 1e-4;

type StatusValues = Record<keyof GPUEnsembleKalmanFilterStatus, number>;
type EnsembleResult = {
  analysis: number[];
  validity: number[];
  status: StatusValues;
};
type EnsembleFixture = {
  readResult: () => Promise<EnsembleResult>;
  writeParameters: (values: Float32Array) => void;
  writeBackground: (values: number[]) => void;
  writeObservations: (values: number[]) => void;
  writePerturbations: (values: number[]) => void;
  writeCellRows: (values: number[]) => void;
  writeMask: (values: number[]) => void;
};

/** Every port has a leading sentinel row to test scalar binding offsets. */
async function runFixture(
  input: EnsembleOracleInput,
  probe: (fixture: EnsembleFixture) => Promise<void>,
  maximumIterations?: number
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array
  ) => {
    const componentCount = format === 'float32x2' ? 2 : 1;
    const buffer = createOutputBuffer(device, values.length + componentCount);
    buffers.push(buffer);
    const prefix = Array<number>(componentCount).fill(SENTINEL);
    buffer.write(format === 'uint32' ? Uint32Array.from(prefix) : Float32Array.from(prefix));
    const byteOffset = componentCount * 4;
    const write = (newValues: Uint32Array | Float32Array) => {
      if (newValues.length > 0) buffer.write(newValues, byteOffset);
    };
    write(values);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {
      write,
      buffer,
      view: graph.createDataView(handle, {
        format,
        byteOffset,
        length: values.length / componentCount
      })
    };
  };

  try {
    const rows = input.observations;
    const memberCount = input.background[0].length;
    const cellCount = input.background.length;
    const background = bind('background', 'float32', Float32Array.from(input.background.flat()));
    const parameters = bind(
      'parameters',
      'float32',
      getGPUEnsembleKalmanFilterParameterValues(input)
    );
    const cellRows = bind(
      'observation-cells',
      'uint32',
      Uint32Array.from(rows, row => row.cell)
    );
    const measurements = bind(
      'measurements',
      'float32x2',
      Float32Array.from(rows.flatMap(row => [row.value, row.variance]))
    );
    const mask = bind(
      'mask',
      'uint32',
      Uint32Array.from(rows, row => (row.keep === false ? 0 : 9))
    );
    const perturbations =
      input.method === 'stochastic'
        ? bind(
            'perturbations',
            'float32',
            Float32Array.from(rows.flatMap(row => row.perturbations ?? []))
          )
        : undefined;
    const values = bind(
      'analysis',
      'float32',
      new Float32Array(cellCount * memberCount + 1).fill(SENTINEL)
    );
    const validity = bind('validity', 'uint32', new Uint32Array(cellCount + 1).fill(SENTINEL));
    const statusBuffers = {
      approximation: bind('approximation', 'uint32', Uint32Array.of(SENTINEL)),
      complete: bind('complete', 'uint32', Uint32Array.of(SENTINEL)),
      converged: bind('converged', 'uint32', Uint32Array.of(SENTINEL)),
      invalidCount: bind('invalid-count', 'uint32', Uint32Array.of(SENTINEL)),
      iterationCount: bind('iteration-count', 'uint32', Uint32Array.of(SENTINEL)),
      iterationLimitReached: bind('iteration-limit', 'uint32', Uint32Array.of(SENTINEL)),
      unresolvedCount: bind('unresolved-count', 'uint32', Uint32Array.of(SENTINEL))
    };
    graph.add(
      new GPUEnsembleKalmanFilter({
        method: input.method,
        width: input.width,
        height: cellCount / input.width,
        memberCount,
        maximumIterations,
        background: background.view,
        observations: {cellRows: cellRows.view, values: measurements.view, mask: mask.view},
        parameters: parameters.view,
        perturbations: perturbations?.view,
        output: {
          values: values.view,
          validity: validity.view,
          status: {
            approximation: statusBuffers.approximation.view,
            complete: statusBuffers.complete.view,
            converged: statusBuffers.converged.view,
            invalidCount: statusBuffers.invalidCount.view,
            iterationCount: statusBuffers.iterationCount.view,
            iterationLimitReached: statusBuffers.iterationLimitReached.view,
            unresolvedCount: statusBuffers.unresolvedCount.view
          }
        }
      })
    );
    const compiled = graph.compile();
    try {
      await probe({
        readResult: async () => {
          submitGraph(device, compiled, undefined);
          const analysis = await readFloat32(values.buffer);
          const flags = await readUint32(validity.buffer);
          const status = await Promise.all(
            Object.entries(statusBuffers).map(async ([name, {buffer}]) => {
              const [prefix, flag] = await readUint32(buffer);
              expect(prefix).toBe(SENTINEL);
              return [name, flag] as const;
            })
          );
          expect(analysis[0]).toBe(SENTINEL);
          expect(analysis.at(-1)).toBe(SENTINEL);
          expect(flags[0]).toBe(SENTINEL);
          expect(flags.at(-1)).toBe(SENTINEL);
          return {
            analysis: analysis.slice(1, -1),
            validity: flags.slice(1, -1),
            status: Object.fromEntries(status) as StatusValues
          };
        },
        writeParameters: parameters.write,
        writeBackground: data => background.write(Float32Array.from(data)),
        writeObservations: data => measurements.write(Float32Array.from(data)),
        writePerturbations: data => perturbations?.write(Float32Array.from(data)),
        writeCellRows: data => cellRows.write(Uint32Array.from(data)),
        writeMask: data => mask.write(Uint32Array.from(data))
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectMembers(
  actual: number[],
  expected: number[],
  tolerance = COMPARISON_TOLERANCE
): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(tolerance);
    }
  });
}

const COUPLED_FIXTURE: Omit<EnsembleOracleInput, 'method'> = {
  width: 3,
  background: [
    [-1, 0, 1],
    [2, -1, 2],
    [9, 10, 11],
    [3, 1, 2],
    [0, -2, 2],
    [12, 10, 8]
  ],
  observations: [
    {cell: 0, value: 2, variance: 1, perturbations: [0.5, -0.25, 1]},
    {cell: 1, value: -3, variance: 1, perturbations: [-1, 0, 0.5]},
    {cell: 4, value: 3, variance: 2, perturbations: [0.25, -1, 0]}
  ],
  inflation: 1.75,
  localizationRadius: 1
};

it.each([
  'letkf',
  'stochastic'
] as const)('matches each %s member to the observation-space oracle with correlated observations and inflation', async method => {
  const input = {...COUPLED_FIXTURE, method};
  await runFixture(input, async fixture => {
    const {analysis, validity, status} = await fixture.readResult();
    expectMembers(analysis, computeEnsembleKalmanOracle(input).flat());
    expect(validity).toEqual([1, 1, 1, 1, 1, 1]);
    expect(status).toEqual({
      approximation: 0,
      complete: 1,
      converged: 1,
      invalidCount: 0,
      iterationCount: method === 'letkf' ? expect.any(Number) : 0,
      iterationLimitReached: 0,
      unresolvedCount: 0
    });
    if (method === 'letkf') expect(status.iterationCount).toBeGreaterThan(0);
  });
});

it('includes radius-edge observations and excludes a diagonal across the grid row boundary', async () => {
  const input: EnsembleOracleInput = {
    method: 'letkf',
    width: 2,
    background: [
      [-2, 2],
      [-1, 1],
      [-3, 3],
      [3, 1]
    ],
    observations: [{cell: 1, value: 3, variance: 1}],
    localizationRadius: 1
  };
  await runFixture(input, async fixture => {
    const {analysis, status} = await fixture.readResult();
    expectMembers(analysis, computeEnsembleKalmanOracle(input).flat());
    const spread = Math.sqrt(1 / 3);
    expectMembers(analysis, [
      4 - 2 * spread,
      4 + 2 * spread,
      2 - spread,
      2 + spread,
      -3,
      3,
      spread,
      -spread
    ]);
    expect(status).toMatchObject({complete: 1, iterationCount: 1, iterationLimitReached: 0});
  });
});

it('publishes the zero-budget diagonal iterate and a usable but incomplete result', async () => {
  const input: EnsembleOracleInput = {
    method: 'letkf',
    width: 1,
    background: [
      [-1, 1],
      [2, 4]
    ],
    observations: [{cell: 0, value: 3, variance: 1}]
  };
  await runFixture(
    input,
    async fixture => {
      const {analysis, validity, status} = await fixture.readResult();
      // Before a sweep, diag(I + Q^T Q) = (2, 2), and Q^T d = (-3, 3).
      expectMembers(analysis, [3 - Math.SQRT1_2, 3 + Math.SQRT1_2, 2, 4]);
      expect(validity).toEqual([1, 1]);
      expect(status).toEqual({
        approximation: 1,
        complete: 0,
        converged: 0,
        invalidCount: 0,
        iterationCount: 0,
        iterationLimitReached: 1,
        unresolvedCount: 0
      });
    },
    0
  );
});

it('replays changed stochastic perturbations and resets all status after rejected observations', async () => {
  const input: EnsembleOracleInput = {...COUPLED_FIXTURE, method: 'stochastic'};
  const completeStatus: StatusValues = {
    approximation: 0,
    complete: 1,
    converged: 1,
    invalidCount: 0,
    iterationCount: 0,
    iterationLimitReached: 0,
    unresolvedCount: 0
  };
  await runFixture(input, async fixture => {
    const baseline = await fixture.readResult();
    expectMembers(baseline.analysis, computeEnsembleKalmanOracle(input).flat());
    expect(baseline.status).toEqual(completeStatus);

    const newDraws = input.observations.map((row, index) => ({
      ...row,
      perturbations: index === 0 ? [1, 0, -0.5] : row.perturbations
    }));
    fixture.writePerturbations(newDraws.flatMap(row => row.perturbations ?? []));
    const changed = await fixture.readResult();
    expectMembers(
      changed.analysis,
      computeEnsembleKalmanOracle({...input, observations: newDraws}).flat()
    );
    expect(Math.abs(changed.analysis[0] - baseline.analysis[0])).toBeGreaterThan(0.05);

    // Mask the out-of-range row, fail the second on variance and fail the third on one draw.
    fixture.writeCellRows([1000, 1, 4]);
    fixture.writeMask([0, 9, 9]);
    fixture.writeObservations([2, 1, -3, 0, 3, 2]);
    fixture.writePerturbations([1, 0, -0.5, -1, 0, 0.5, 0.25, NaN, 0]);
    const skipped = await fixture.readResult();
    expectMembers(
      skipped.analysis,
      computeEnsembleKalmanOracle({...input, observations: []}).flat()
    );
    expect(skipped.status).toEqual({...completeStatus, complete: 0, invalidCount: 2});

    fixture.writeCellRows(input.observations.map(row => row.cell));
    fixture.writeMask([9, 9, 9]);
    fixture.writeObservations(input.observations.flatMap(row => [row.value, row.variance]));
    fixture.writePerturbations(input.observations.flatMap(row => row.perturbations ?? []));
    const recovered = await fixture.readResult();
    expect(recovered.status).toEqual(completeStatus);
    expectMembers(recovered.analysis, baseline.analysis);
  });
});

it('replays a new radius, invalid parameters and an invalid background cell on the same graph', async () => {
  const input: EnsembleOracleInput = {...COUPLED_FIXTURE, method: 'letkf'};
  await runFixture(input, async fixture => {
    const initial = await fixture.readResult();
    fixture.writeParameters(
      getGPUEnsembleKalmanFilterParameterValues({inflation: 2, localizationRadius: 0})
    );
    const collocated = await fixture.readResult();
    expectMembers(
      collocated.analysis,
      computeEnsembleKalmanOracle({
        ...input,
        inflation: 2,
        localizationRadius: 0
      }).flat()
    );
    const localMean = (members: number[]) => (members[9] + members[10] + members[11]) / 3;
    expect(localMean(collocated.analysis)).toBeCloseTo(2, 6);
    expect(Math.abs(localMean(initial.analysis) - 2)).toBeGreaterThan(0.05);

    fixture.writeParameters(Float32Array.of(1, NaN));
    const invalid = await fixture.readResult();
    expectMembers(invalid.analysis, Array<number>(18).fill(NaN));
    expect(invalid.validity).toEqual(Array<number>(6).fill(0));
    expect(invalid.status).toEqual({
      approximation: 0,
      complete: 0,
      converged: 0,
      invalidCount: 0,
      iterationCount: 0,
      iterationLimitReached: 0,
      unresolvedCount: 6
    });

    fixture.writeParameters(getGPUEnsembleKalmanFilterParameterValues(input));
    const corruptedBackground = input.background.map((row, cell) =>
      cell === 0 ? [-1, NaN, 1] : row
    );
    fixture.writeBackground(corruptedBackground.flat());
    const partial = await fixture.readResult();
    expectMembers(
      partial.analysis,
      computeEnsembleKalmanOracle({
        ...input,
        background: corruptedBackground
      }).flat()
    );
    expect(partial.validity).toEqual([0, 1, 1, 1, 1, 1]);
    expect(partial.status).toMatchObject({
      complete: 0,
      converged: 0,
      invalidCount: 1,
      unresolvedCount: 1
    });

    fixture.writeBackground(input.background.flat());
    const recovered = await fixture.readResult();
    expect(recovered.status).toEqual(initial.status);
    expectMembers(recovered.analysis, initial.analysis);
  });
});

it.each([
  'letkf',
  'stochastic'
] as const)('publishes prior inflation for empty %s observations', async method => {
  const input: EnsembleOracleInput = {
    method,
    width: 2,
    background: [
      [1, 3],
      [6, 6]
    ],
    observations: [],
    inflation: 4
  };
  await runFixture(input, async fixture => {
    const {analysis, validity, status} = await fixture.readResult();
    expect(analysis).toEqual([0, 4, 6, 6]);
    expect(validity).toEqual([1, 1]);
    expect(status).toMatchObject({complete: 1, converged: 1, invalidCount: 0, iterationCount: 0});
  });
});

it.each([
  'letkf',
  'stochastic'
] as const)('runs the 64-member %s solve on a one-cell rank-one forecast', async method => {
  const prior = Array.from({length: 64}, (_, index) => (index < 32 ? -1 : 1));
  const perturbations = prior.map(value => value / 4);
  await runFixture(
    {
      method,
      width: 1,
      background: [prior],
      observations: [{cell: 0, value: 3, variance: 1, perturbations}]
    },
    async fixture => {
      const {analysis, validity, status} = await fixture.readResult();
      // Prior sample variance = 64/63, gain = 64/127, posterior spread multiplier = sqrt(63/127).
      const expected = prior.map((value, member) =>
        method === 'letkf'
          ? 192 / 127 + value * Math.sqrt(63 / 127)
          : value + (64 / 127) * (3 + perturbations[member] - value)
      );
      expectMembers(analysis, expected, 5e-4);
      expect(validity).toEqual([1]);
      expect(status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
    }
  );
});

it.each([
  'letkf',
  'stochastic'
] as const)('preserves a half-ULP forecast innovation at a neighboring cell in %s', async method => {
  const input: EnsembleOracleInput = {
    method,
    width: 2,
    background: [
      [1000000, 1000000.0625],
      [-1, 1]
    ],
    observations: [{cell: 0, value: 1000000, variance: 1 / 512, perturbations: [0, 0]}],
    localizationRadius: 1
  };
  await runFixture(input, async fixture => {
    const {analysis, validity, status} = await fixture.readResult();
    const neighbor = analysis.slice(2, 4);
    expectMembers(neighbor, computeEnsembleKalmanOracle(input)[1]);
    // The exact forecast mean at the observed cell is 1000000 + 1/32. The neighbor gain is 16.
    expect((neighbor[0] + neighbor[1]) / 2).toBeCloseTo(-0.5, 5);
    expect(validity).toEqual([1, 1]);
    expect(status.complete).toBe(1);
  });
});

it('certifies the small LETKF modes independently of a large orthogonal observation', async () => {
  const input: EnsembleOracleInput = {
    method: 'letkf',
    width: 3,
    background: [
      [-1024, 1024, 0, 0, 0],
      [0, 0, -1, 1, 0],
      [0, 0, 0, -1, 1]
    ],
    observations: [
      {cell: 0, value: 4, variance: 1 / 4},
      {cell: 1, value: 2, variance: 1 / 4},
      {cell: 2, value: -1, variance: 1 / 4}
    ],
    localizationRadius: 2
  };
  const expected = computeEnsembleKalmanOracle({
    ...input,
    observations: input.observations.slice(1)
  })
    .slice(1)
    .flat();
  await runFixture(input, async fixture => {
    const together = await fixture.readResult();
    expectMembers(together.analysis.slice(5), expected);
    expect(together.status).toMatchObject({complete: 1, converged: 1, iterationLimitReached: 0});
    expect(together.status.iterationCount).toBeGreaterThan(1);
    fixture.writeMask([0, 9, 9]);
    const smallOnly = await fixture.readResult();
    expectMembers(smallOnly.analysis.slice(5), expected);
    expectMembers(together.analysis.slice(5), smallOnly.analysis.slice(5));
    expect(smallOnly.status).toMatchObject({complete: 1, invalidCount: 0});
  });
});

it('retains a positive stochastic regularizer when the observation Gram diagonal would round it away', async () => {
  const prior = [-4096, 4096];
  const observed = 3;
  const draws = [0.5, -0.5];
  await runFixture(
    {
      method: 'stochastic',
      width: 1,
      background: [prior],
      observations: [{cell: 0, value: observed, variance: 1, perturbations: draws}]
    },
    async fixture => {
      const {analysis, validity, status} = await fixture.readResult();
      // The sample variance is 33554432, so the residual prior weight is 1/33554433.
      const expected = draws.map((draw, member) => {
        const perturbed = observed + draw;
        return perturbed + (prior[member] - perturbed) / 33554433;
      });
      // Allow accumulated float32 error in both the Givens rotations and state reconstruction.
      expectMembers(analysis, expected, 1e-3);
      expect(validity).toEqual([1]);
      expect(status).toMatchObject({complete: 1, converged: 1, unresolvedCount: 0});
    }
  );
});

it('distinguishes an exact radius boundary from a one-cell diagonal on different workspace tiles', async () => {
  const width = 4097;
  const background = Array.from({length: width * 2}, () => [-1, 1]);
  await runFixture(
    {
      method: 'letkf',
      width,
      background,
      localizationRadius: 4096,
      observations: [{cell: width - 1, value: 3, variance: 1}]
    },
    async fixture => {
      const spread = Math.sqrt(1 / 3);
      const expectedUpdate = [2 - spread, 2 + spread];
      const first = await fixture.readResult();
      expectMembers(first.analysis.slice(0, 2), expectedUpdate);
      expect(first.analysis.slice(2 * width, 2 * width + 2)).toEqual([-1, 1]);
      expect(first.status.complete).toBe(1);

      fixture.writeCellRows([2 * width - 1]);
      const second = await fixture.readResult();
      expect(second.analysis.slice(0, 2)).toEqual([-1, 1]);
      expectMembers(second.analysis.slice(2 * width, 2 * width + 2), expectedUpdate);
      expect(second.status.complete).toBe(1);
    }
  );
});

it('recenters a zero-budget transform and clears both limit flags on the same graph', async () => {
  await runFixture(
    {
      method: 'letkf',
      width: 1,
      background: [[-1, -1, 2]],
      observations: [{cell: 0, value: 0, variance: 1}]
    },
    async fixture => {
      const limited = await fixture.readResult();
      const diagonalAnomalies = [-1 / Math.sqrt(1.5), -1 / Math.sqrt(1.5), 2 / Math.sqrt(3)];
      const diagonalMean = diagonalAnomalies.reduce((sum, value) => sum + value, 0) / 3;
      expectMembers(
        limited.analysis,
        diagonalAnomalies.map(value => value - diagonalMean)
      );
      expect(limited.status).toEqual({
        approximation: 1,
        complete: 0,
        converged: 0,
        invalidCount: 0,
        iterationCount: 0,
        iterationLimitReached: 1,
        unresolvedCount: 0
      });

      fixture.writeBackground([2, 2, 2]);
      const resolved = await fixture.readResult();
      expect(resolved.analysis).toEqual([2, 2, 2]);
      expect(resolved.status).toEqual({
        approximation: 0,
        complete: 1,
        converged: 1,
        invalidCount: 0,
        iterationCount: 0,
        iterationLimitReached: 0,
        unresolvedCount: 0
      });
    },
    0
  );
});

it.each([
  'letkf',
  'stochastic'
] as const)('copies extreme finite forecasts through the identity update in %s', async method => {
  const background = [
    [Math.fround(3e38), Math.fround(-3e38)],
    [NaN, 1]
  ];
  await runFixture({method, width: 2, background, observations: []}, async fixture => {
    const {analysis, validity, status} = await fixture.readResult();
    expect(analysis.slice(0, 2)).toEqual(background[0]);
    expect(analysis.slice(2)).toEqual([NaN, NaN]);
    expect(validity).toEqual([1, 0]);
    expect(status).toMatchObject({complete: 0, invalidCount: 0, unresolvedCount: 1});
  });
});
