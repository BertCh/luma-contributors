// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUSplatPrincipalAxesParameterValues,
  getSplatCovarianceValues,
  getSplatNadirCamera,
  GPUSplatPrincipalAxes,
  GPUSplatShapeStatistics,
  GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE,
  GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO,
  GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED,
  GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL,
  type GPUSplatPrincipalAxesProps
} from '@luma-contributors/analysis/splat-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-principal-axes-oracle.json';
import {computeSplatFrameOnCPU} from './reference/splat-reference';

const COVARIANCE_INDICES = [0, 1, 2, 4, 5, 8];
const COVARIANCE_COMPONENTS = [
  [0, 0],
  [0, 1],
  [0, 2],
  [1, 1],
  [1, 2],
  [2, 2]
];
const IDENTITY = [1, 0, 0, 0];
const QUARTER_TURN = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
const COVARIANCE_RELATIVE_TOLERANCE = 1e-5;
const VECTOR_ABSOLUTE_TOLERANCE = 1e-6;

function expectValues(
  actual: readonly number[],
  expected: readonly number[],
  label: string,
  absoluteTolerance: number,
  relativeTolerance = 0
) {
  expect(actual.length, label).toBe(expected.length);
  for (const [index, target] of expected.entries()) {
    const value = actual[index];
    const description = `${label}, component ${index}: ${value} vs ${target}`;
    expect(Number.isFinite(value), description).toBe(true);
    expect(Math.abs(value - target), description).toBeLessThanOrEqual(
      absoluteTolerance + relativeTolerance * Math.abs(target)
    );
  }
}

function getHandedness([major, middle, minor]: readonly number[][]) {
  return (
    (major[1] * middle[2] - major[2] * middle[1]) * minor[0] +
    (major[2] * middle[0] - major[0] * middle[2]) * minor[1] +
    (major[0] * middle[1] - major[1] * middle[0]) * minor[2]
  );
}

it('reports closed-form principal axes and matches 50 seeded float64 covariance oracles on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'axes-parameters',
    format: 'float32',
    length: GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH,
    values: getGPUSplatPrincipalAxesParameterValues()
  });
  try {
    const largestRepresentableScale = 2 ** 64 - 2 ** 40;
    const recoveredRow = 6;
    const toleranceBoundaryRow = 11;
    const diagonalTieRow = 12;
    const strictMagnitudeRow = 13;
    const wideQuaternionRow = 14;
    const cancellationRow = 15;
    const positiveCubeFaceRow = 16;
    const negativeCubeFaceRow = 17;
    const thinZRow = 18;
    const thinXRow = 19;
    const maskedInvalidRow = 20;
    const thinScale = 2 ** -30;
    const closedRows = [
      {scales: [1, 3, 2], quaternion: IDENTITY},
      {scales: [1, 3, 2], quaternion: QUARTER_TURN},
      {scales: [1, 1, 1], quaternion: IDENTITY},
      {scales: [1, 1e-7, 1e-15], quaternion: IDENTITY},
      {scales: [2, 1.999, 1], quaternion: IDENTITY},
      {scales: [1, 3, 2], quaternion: [0, 0, 0, 0]},
      {scales: [3, 2, 1], quaternion: IDENTITY},
      {scales: [2 ** 64, 2, 1], quaternion: IDENTITY},
      {scales: [3, 2, 1], quaternion: [0, 1, -1, 1]},
      {scales: [2 ** -135, 2 ** -136, 2 ** -137], quaternion: IDENTITY},
      {scales: [largestRepresentableScale, 2, 1], quaternion: IDENTITY},
      {scales: [1.05, 1.04999475, 0.5], quaternion: IDENTITY},
      {scales: [1, 3, 2], quaternion: [0, 2, 1, 1]},
      {scales: [1, 3, 2], quaternion: [0, 2, 1 - 2 ** -24, 1]},
      {scales: [1, 3, 2], quaternion: [2 ** -100, 2, 1, 1]},
      {scales: [0.001, 200, 100], quaternion: [1, 2, 2, 2]},
      {scales: [2, 1, 3], quaternion: [2 ** -31, 2, 1, 1]},
      {scales: [2, 1, 3], quaternion: [-(2 ** -31), 2, 1, 1]},
      {scales: [thinScale, thinScale, 2], quaternion: [1, 5, 5, 7]},
      {scales: [2, thinScale, thinScale], quaternion: [1, 7, 5, 5]},
      {scales: [0, 1, 1], quaternion: IDENTITY}
    ];
    const first = oracle.rows[0];
    const opposite = {scales: first.scales, quaternion: first.quaternion.map(value => -value)};
    const rows = [...closedRows, ...oracle.rows, opposite];
    const rowCount = rows.length;
    const positions = new Float32Array(rowCount * 3);
    const scales = new Float32Array(rows.flatMap(row => row.scales));
    const rotations = new Float32Array(rows.flatMap(row => row.quaternion));
    const opacities = new Float32Array(rowCount).fill(0.5);
    opacities.fill(1, toleranceBoundaryRow, cancellationRow + 1);
    opacities.fill(0.25, positiveCubeFaceRow, negativeCubeFaceRow + 1);
    opacities[maskedInvalidRow] = 1;
    const maskValues = new Uint32Array(rowCount).fill(3);
    maskValues[recoveredRow] = 0;
    maskValues[maskedInvalidRow] = 0;

    const rotationsBuffer = fixture.view('float32', rotations, 16);
    const mask = fixture.view('uint32', maskValues);
    const positionsBuffer = fixture.view('float32x3', positions);
    const opacitiesBuffer = fixture.view('float32', opacities);
    const scene = {
      positions: positionsBuffer.view,
      scales: fixture.view('float32x3', scales).view,
      rotations: fixture.graph.createDataView(rotationsBuffer.view.buffer, {
        length: rowCount,
        format: 'float32x4',
        byteOffset: 16
      }),
      opacities: opacitiesBuffer.view,
      mask: mask.view
    };
    const makeTriplets = () => fixture.view('float32x3', new Float32Array(rowCount * 3).fill(NaN));
    const makeCovariances = () =>
      fixture.view(
        'float32',
        new Float32Array(rowCount * GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE).fill(NaN),
        16
      );
    const makeStatus = () => fixture.view('uint32', new Uint32Array(rowCount).fill(0xffffffff));
    const eigenvalues = makeTriplets();
    const majorAxes = makeTriplets();
    const middleAxes = makeTriplets();
    const minorAxes = makeTriplets();
    const anisotropy = makeTriplets();
    const covariance = makeCovariances();
    const rowStatus = makeStatus();
    const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    const minorOnly = makeTriplets();

    fixture.graph.add(
      new GPUSplatPrincipalAxes({
        scene,
        parameters: parameters.importToGraph(fixture.graph),
        output: {
          eigenvalues: eigenvalues.view,
          majorAxes: majorAxes.view,
          middleAxes: middleAxes.view,
          minorAxes: minorAxes.view,
          covariances: covariance.view,
          anisotropy: anisotropy.view,
          rowStatus: rowStatus.view,
          status: {invalidCount: invalidCount.view}
        }
      })
    );
    fixture.graph.add(
      new GPUSplatPrincipalAxes({
        id: 'axes-minor-only',
        scene,
        output: {
          eigenvalues: makeTriplets().view,
          covariances: makeCovariances().view,
          minorAxes: minorOnly.view,
          rowStatus: makeStatus().view
        }
      })
    );
    const grid = {width: 8, height: 8, westEdge: -4, northEdge: 4, cellSize: 1};
    const camera = getSplatNadirCamera(grid, {topElevation: 1, bottomElevation: -1});
    const triplet = (values: number[], row: number) => values.slice(3 * row, 3 * (row + 1));
    const covarianceSlice = (values: number[], row: number) => values.slice(6 * row, 6 * (row + 1));
    const readRecoveredRow = async () => [
      ...triplet(await readFloats(eigenvalues.buffer), recoveredRow),
      ...covarianceSlice(await readFloats(covariance.buffer, 16), recoveredRow),
      ...triplet(await readFloats(anisotropy.buffer), recoveredRow),
      ...triplet(await readFloats(majorAxes.buffer), recoveredRow),
      ...triplet(await readFloats(middleAxes.buffer), recoveredRow),
      ...triplet(await readFloats(minorAxes.buffer), recoveredRow)
    ];
    let recoveredBaseline: number[] = [];

    for (const frameIndex of [0, 1]) {
      if (frameIndex === 1) {
        maskValues[0] = 0;
        maskValues[5] = 0;
        maskValues[recoveredRow] = 3;
        maskValues[7] = 0;
        mask.buffer.write(maskValues);
        parameters.write(getGPUSplatPrincipalAxesParameterValues({degeneracyTolerance: 0.01}));
      }
      await fixture.run();
      const actualValues = await readFloats(eigenvalues.buffer);
      const actualCovariances = await readFloats(covariance.buffer, 16);
      const actualAnisotropy = await readFloats(anisotropy.buffer);
      const actualAxes = await Promise.all(
        [majorAxes, middleAxes, minorAxes].map(axis => readFloats(axis.buffer))
      );
      const actualStatus = await readIntegers(rowStatus.buffer);
      const label = `axes frame ${frameIndex}`;
      const covarianceRow = (row: number) => covarianceSlice(actualCovariances, row);
      const rowAxes = (row: number) => actualAxes.map(axis => triplet(axis, row));
      const numericOutputs = (row: number) => [
        ...triplet(actualValues, row),
        ...covarianceRow(row),
        ...triplet(actualAnisotropy, row),
        ...rowAxes(row).flat()
      ];

      const expectedFlags = Array<number>(rowCount).fill(0);
      expectedFlags[2] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE;
      expectedFlags[5] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID;
      expectedFlags[recoveredRow] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED;
      expectedFlags[7] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW;
      expectedFlags[thinZRow] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE;
      expectedFlags[thinXRow] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE;
      expectedFlags[maskedInvalidRow] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED;
      // Rounding the smaller/larger quotient first crosses the default tolerance threshold.
      expectedFlags[toleranceBoundaryRow] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE;
      if (frameIndex === 1) {
        expectedFlags[0] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED;
        expectedFlags[4] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE;
        expectedFlags[5] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED;
        expectedFlags[recoveredRow] = 0;
        expectedFlags[7] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED;
      }
      const tolerance = frameIndex === 0 ? 1e-5 : 0.01;
      for (const [
        rowIndex,
        {
          eigenvalues: [largest, middle, smallest]
        }
      ] of oracle.rows.entries()) {
        if (
          (largest - middle) / largest <= tolerance ||
          (middle - smallest) / middle <= tolerance
        ) {
          expectedFlags[closedRows.length + rowIndex] = GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE;
        }
      }
      expect(actualStatus, `${label} row rowStatus`).toEqual(expectedFlags);
      const reference = computeSplatFrameOnCPU(
        {positions, scales, rotations, opacities, mask: maskValues},
        camera,
        grid
      );
      expect(await readIntegers(invalidCount.buffer), `${label} invalid count`).toEqual([
        reference.invalidCount
      ]);

      for (const [row, status] of expectedFlags.entries()) {
        if (
          !(
            status &
            (GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID |
              GPU_SPLAT_PRINCIPAL_AXES_STATUS_MASKED |
              GPU_SPLAT_PRINCIPAL_AXES_STATUS_VARIANCE_OVERFLOW)
          )
        ) {
          continue;
        }
        expect(numericOutputs(row), `${label} excluded row ${row} clears all 21 values`).toEqual(
          Array(21).fill(0)
        );
      }

      // The two stored quaternions round to indistinguishable component magnitudes.
      // Their exact Y-column numerators select negative Y and positive X respectively.
      const actualMinorOnly = await readFloats(minorOnly.buffer);
      expectValues(
        triplet(actualMinorOnly, positiveCubeFaceRow),
        [-2 / 3, 2 / 3, -1 / 3],
        'positive scalar chooses the Y component',
        VECTOR_ABSOLUTE_TOLERANCE
      );
      expectValues(
        triplet(actualMinorOnly, negativeCubeFaceRow),
        [2 / 3, -2 / 3, 1 / 3],
        'negative scalar chooses the X component',
        VECTOR_ABSOLUTE_TOLERANCE
      );

      // Squared pairs 1+49 and 25+25 cancel exactly in the thick axis's diagonal.
      // Tangential variance is therefore entirely from the two thin source axes.
      expect(Math.abs(rowAxes(thinZRow)[0][2]), 'shared rotation Rzz').toBe(0);
      expect(Math.abs(rowAxes(thinXRow)[0][0]), 'shared rotation Rxx').toBe(0);
      expectValues(
        [covarianceRow(thinZRow)[5], covarianceRow(thinXRow)[0]],
        [thinScale ** 2, thinScale ** 2],
        'covariance without thick-axis leakage',
        0,
        COVARIANCE_RELATIVE_TOLERANCE
      );

      if (frameIndex === 0) {
        // Using unsorted axes or odd-permutation sign adjustment would break the identity case.
        expect(triplet(actualValues, 0), 'identity eigenvalues').toEqual([9, 4, 1]);
        expect(rowAxes(0), 'identity columns in descending scale order').toEqual([
          [0, 1, 0],
          [0, 0, 1],
          [1, 0, 0]
        ]);
        expect(getHandedness(rowAxes(0)), 'identity basis determinant').toBe(1);
        expect(covarianceRow(0), 'identity covariance').toEqual([1, 0, 0, 9, 0, 4]);
      } else {
        recoveredBaseline = numericOutputs(recoveredRow);
        expectValues(
          recoveredBaseline,
          [9, 4, 1, 9, 0, 0, 4, 0, 1, Math.SQRT1_2, 1.5, 2, 1, 0, 0, 0, 1, 0, 0, 0, 1],
          'previously masked identity row restores all 21 lanes',
          VECTOR_ABSOLUTE_TOLERANCE
        );
        expect(triplet(actualValues, 4), 'near ties preserve eigenvalue order').toEqual([
          4,
          Math.fround(scales[13] ** 2),
          1
        ]);
      }

      // +90° about z maps local +y to -x and local +x to +y. Sign orientation makes +x
      // the major axis; handedness must then flip the minor axis from +y to -y.
      expectValues(
        rowAxes(1).flat(),
        [1, 0, 0, 0, 0, 1, 0, -1, 0],
        `${label} quarter-turn basis`,
        VECTOR_ABSOLUTE_TOLERANCE
      );
      expectValues(
        triplet(actualMinorOnly, 1),
        [0, 1, 0],
        `${label} minor-only sign`,
        VECTOR_ABSOLUTE_TOLERANCE
      );
      expectValues(covarianceRow(1), [9, 0, 0, 1, 0, 4], `${label} quarter-turn covariance`, 8e-6);
      expect(rowAxes(2), 'sphere retains original x, y, z order').toEqual([
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
      ]);
      expectValues(triplet(actualAnisotropy, 2), [0, 1, 1], `${label} sphere anisotropy`, 1e-7);
      expectValues(
        triplet(actualAnisotropy, 3),
        [1, GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO, GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO],
        `${label} line limit and ratio caps`,
        1e-6
      );
      // A half-turn about (1,-1,1)/sqrt(3) gives column x = [-1,-2,2]/3.
      // Choosing the last tied component would leave its negative y component unchanged.
      expectValues(
        rowAxes(8)[0],
        [1 / 3, 2 / 3, -2 / 3],
        `${label} sign tie`,
        VECTOR_ABSOLUTE_TOLERANCE
      );
      expectValues(triplet(actualValues, 9), [0, 0, 0], `${label} tiny eigenvalues`, 0);
      expectValues(
        triplet(actualAnisotropy, 9).slice(1),
        [2, 2],
        `${label} subnormal scale ratios`,
        1e-6
      );
      expectValues(
        covarianceRow(10),
        [Math.fround(largestRepresentableScale ** 2), 0, 0, 4, 0, 1],
        `${label} covariance at the largest finite squared scale`,
        0,
        COVARIANCE_RELATIVE_TOLERANCE
      );
      // A half-turn about (2,1,1)/sqrt(6) yields local y = [2,-2,1]/3.
      // Comparing the rounded diagonal and off-diagonal components can flip it.
      expectValues(
        rowAxes(diagonalTieRow)[0],
        [2 / 3, -2 / 3, 1 / 3],
        `${label} diagonal/off-diagonal sign tie`,
        VECTOR_ABSOLUTE_TOLERANCE
      );
      // A tolerance-only sign rule would merge strict inequalities with exact ties.
      // Decreasing q.y by one float32 step, or increasing q.w from 0 to 2^-100,
      // each makes |R_yy| strictly greater than |R_xy|.
      for (const row of [strictMagnitudeRow, wideQuaternionRow]) {
        expectValues(
          rowAxes(row)[0],
          [-2 / 3, 2 / 3, -1 / 3],
          `${label} strict magnitude ordering at row ${row}`,
          VECTOR_ABSOLUTE_TOLERANCE
        );
      }
      // q = [1,2,2,2] has squared norm 13. For xy the two large signed terms
      // (-12 * 200² and 48 * 100²) cancel exactly in the numerator.
      const smallVariance = Math.fround(0.001) ** 2;
      const expectedCross = (-36 * smallVariance) / 169;
      const absoluteTerms = (36 * smallVariance + 12 * 200 ** 2 + 48 * 100 ** 2) / 169;
      // 32 float32 unit roundoffs cover normalization, rotation components,
      // and the products and additions in this three-term dot product.
      const cancellationAllowance = 32 * 2 ** -24 * absoluteTerms;
      expectValues(
        [covarianceRow(cancellationRow)[1]],
        [expectedCross],
        `${label} cancellation in covariance xy`,
        cancellationAllowance
      );

      for (const [rowIndex, expected] of oracle.rows.entries()) {
        const row = closedRows.length + rowIndex;
        const description = `${label}, seed ${oracle.seed}, sample ${rowIndex}`;
        const variances = triplet(actualValues, row);
        const axes = rowAxes(row);
        const matrix = covarianceRow(row);
        expectValues(variances, expected.eigenvalues, `${description} eigenvalues`, 0, 3e-6);
        expectValues(
          matrix,
          expected.covariance,
          `${description} SciPy covariance`,
          0,
          COVARIANCE_RELATIVE_TOLERANCE
        );
        const host = getSplatCovarianceValues(
          expected.scales as [number, number, number],
          expected.quaternion as [number, number, number, number]
        );
        expectValues(
          matrix,
          COVARIANCE_INDICES.map(index => host[index]),
          `${description} shared host covariance`,
          0,
          COVARIANCE_RELATIVE_TOLERANCE
        );

        // Transposing R or permuting axes independently of eigenvalues fails reconstruction.
        const reconstructed = COVARIANCE_COMPONENTS.map(([firstIndex, secondIndex]) =>
          axes.reduce(
            (sum, axis, component) =>
              sum + variances[component] * axis[firstIndex] * axis[secondIndex],
            0
          )
        );
        expectValues(
          reconstructed,
          matrix,
          `${description} covariance reconstruction`,
          0,
          COVARIANCE_RELATIVE_TOLERANCE
        );
        expectValues([getHandedness(axes)], [1], `${description} determinant`, 2e-6);
        for (const [component, axis] of axes.entries()) {
          const alignment = axis.reduce(
            (sum, value, index) => sum + value * expected.axes[component][index],
            0
          );
          expectValues([Math.abs(alignment)], [1], `${description} eigenvector ${component}`, 1e-6);
        }
        const [largest, middle, smallest] = [...expected.scales].sort(
          (first, second) => second - first
        );
        const mean = expected.eigenvalues.reduce((sum, value) => sum + value, 0) / 3;
        const fractionalAnisotropy =
          (Math.sqrt(1.5) * Math.hypot(...expected.eigenvalues.map(value => value - mean))) /
          Math.hypot(...expected.eigenvalues);
        expectValues(
          triplet(actualAnisotropy, row),
          [fractionalAnisotropy, largest / middle, middle / smallest],
          `${description} anisotropy`,
          1e-6,
          3e-7
        );
      }

      const firstSeeded = closedRows.length;
      const oppositeRow = rowCount - 1;
      expect(actualStatus[oppositeRow], `${label} antipodal rowStatus`).toBe(
        actualStatus[firstSeeded]
      );
      expect(triplet(actualValues, oppositeRow), `${label} antipodal eigenvalues`).toEqual(
        triplet(actualValues, firstSeeded)
      );
      expect(covarianceRow(oppositeRow), `${label} antipodal covariance`).toEqual(
        covarianceRow(firstSeeded)
      );
      expect(rowAxes(oppositeRow), `${label} antipodal axes`).toEqual(rowAxes(firstSeeded));
      expect(triplet(actualAnisotropy, oppositeRow), `${label} antipodal anisotropy`).toEqual(
        triplet(actualAnisotropy, firstSeeded)
      );
    }

    const positionIndex = 3 * recoveredRow;
    const invalidObservations = [
      {
        label: 'position',
        write: (invalid: boolean) => {
          positions[positionIndex] = invalid ? NaN : 0;
          positionsBuffer.buffer.write(positions);
        }
      },
      {
        label: 'opacity',
        write: (invalid: boolean) => {
          opacities[recoveredRow] = invalid ? 1.5 : 0.5;
          opacitiesBuffer.buffer.write(opacities);
        }
      }
    ];
    for (const {label, write} of invalidObservations) {
      write(true);
      await fixture.run();
      expect(
        (await readIntegers(rowStatus.buffer))[recoveredRow],
        `${label} invalid rowStatus`
      ).toBe(GPU_SPLAT_PRINCIPAL_AXES_STATUS_INVALID);
      expect(await readIntegers(invalidCount.buffer), `${label} invalid count`).toEqual([1]);
      expect(await readRecoveredRow(), `${label} clears all 21 lanes`).toEqual(Array(21).fill(0));
      write(false);
      await fixture.run();
      expect(
        (await readIntegers(rowStatus.buffer))[recoveredRow],
        `${label} recovered rowStatus`
      ).toBe(0);
      expect(await readIntegers(invalidCount.buffer), `${label} recovered count`).toEqual([0]);
      expect(await readRecoveredRow(), `${label} restores all 21 lanes`).toEqual(recoveredBaseline);
    }
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('distinguishes tied minor axes from shape normals and reads literal tolerances as data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rotations = fixture.view('float32', new Float32Array([...IDENTITY, ...IDENTITY]));
    const scene = {
      positions: fixture.view('float32x3', new Float32Array(6)).view,
      scales: fixture.view('float32x3', new Float32Array([2, 1, 1, 1, 0.92, 0.5])).view,
      rotations: fixture.graph.createDataView(rotations.view.buffer, {
        length: 2,
        format: 'float32x4'
      }),
      opacities: fixture.view('float32', new Float32Array([1, 1])).view
    };
    const triplets = () => fixture.view('float32x3', new Float32Array(6).fill(NaN));
    const rowStatuses = () => fixture.view('uint32', new Uint32Array(2).fill(0xffffffff));
    const normal = triplets();
    const shapeStatus = rowStatuses();
    const first = {minorAxes: triplets(), eigenvalues: triplets(), rowStatus: rowStatuses()};
    const second = {minorAxes: triplets(), eigenvalues: triplets(), rowStatus: rowStatuses()};
    for (const [destinations, tolerance] of [
      [first, 0.1],
      [second, 0.2]
    ] as const) {
      const props: GPUSplatPrincipalAxesProps = {
        id: `axes-tolerance-${tolerance}`,
        scene,
        degeneracyTolerance: tolerance,
        output: {
          eigenvalues: destinations.eigenvalues.view,
          minorAxes: destinations.minorAxes.view,
          rowStatus: destinations.rowStatus.view,
          covariances: fixture.view('float32', new Float32Array(12)).view
        }
      };
      const axes = new GPUSplatPrincipalAxes(props);
      props.degeneracyTolerance = 0.75;
      fixture.graph.add(axes);
    }
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        output: {normals: normal.view, rowStatus: shapeStatus.view}
      })
    );
    await fixture.run();
    expect((await readFloats(first.eigenvalues.buffer)).slice(0, 3)).toEqual([4, 1, 1]);
    expect((await readFloats(first.minorAxes.buffer)).slice(0, 3)).toEqual([0, 0, 1]);
    expect((await readFloats(normal.buffer)).slice(0, 3)).toEqual([0, 1, 0]);
    expect((await readIntegers(shapeStatus.buffer))[0]).toBe(
      GPU_SPLAT_SHAPE_STATISTICS_STATUS_AMBIGUOUS_NORMAL
    );
    // The second row has a relative gap near 0.1536, between the two stored settings.
    expect(await readIntegers(first.rowStatus.buffer)).toEqual([
      GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE,
      0
    ]);
    expect(await readIntegers(second.rowStatus.buffer)).toEqual([
      GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE,
      GPU_SPLAT_PRINCIPAL_AXES_STATUS_DEGENERATE
    ]);
  } finally {
    fixture.destroy();
  }
});

it('rewrites invalidCount to zero for an empty scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rotations = fixture.view('float32', new Float32Array(4));
    const invalidCount = fixture.view('uint32', new Uint32Array([0xffffffff]));
    fixture.graph.add(
      new GPUSplatPrincipalAxes({
        scene: {
          positions: fixture.view('float32x3', new Float32Array()).view,
          scales: fixture.view('float32x3', new Float32Array()).view,
          rotations: fixture.graph.createDataView(rotations.view.buffer, {
            length: 0,
            format: 'float32x4'
          }),
          opacities: fixture.view('float32', new Float32Array()).view
        },
        output: {
          eigenvalues: fixture.view('float32x3', new Float32Array()).view,
          covariances: fixture.view('float32', new Float32Array()).view,
          rowStatus: fixture.view('uint32', new Uint32Array()).view,
          status: {invalidCount: invalidCount.view}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(invalidCount.buffer), 'empty invalid count').toEqual([0]);
  } finally {
    fixture.destroy();
  }
});
