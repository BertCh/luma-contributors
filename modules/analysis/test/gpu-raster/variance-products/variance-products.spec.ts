// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  makeGPURasterBand,
  type GPURasterBandOptions
} from '../../../src/analysis-core/contracts/raster-band';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getGPURasterGaussianExceedanceParameterValues,
  getGPUVarianceBandCalibrationParameterValues,
  GPURasterChangeSignificance,
  GPURasterGaussianExceedance
} from '../../../src/raster-analysis/variance-products/index';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from '../../../src/splat-analysis/operations/splat-limits';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  CHANGE_CELLS,
  CHANGE_RANGE_CELLS,
  changeReference,
  exceedanceReference,
  FLOAT32_MINIMUM_NORMAL,
  SCIPY_NORMAL_SURVIVAL
} from './variance-products-reference';

function createFixture(device: Device, id: string) {
  const graph = new GPUCommandGraph(device, {id});
  const buffers: Buffer[] = [];
  let compiled: ReturnType<typeof graph.compile> | undefined;
  const input = <Format extends 'float32' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array
  ) => {
    const buffer = createInputBuffer(device, values);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const createResults = (name: string, cellCapacity: number) => {
    const validity = output(`${name}-validity`, 'uint32', cellCapacity);
    const approximation = output(`${name}-approximation`, 'uint32', 1);
    const inputIncomplete = output(`${name}-incomplete`, 'uint32', 1);
    return {
      validity,
      approximation,
      inputIncomplete,
      ports: {
        validity: validity.view,
        status: {approximation: approximation.view, inputIncomplete: inputIncomplete.view}
      }
    };
  };
  return {
    graph,
    input,
    output,
    createResults,
    band(name: string, values: number[], grid: GPURasterMetadata, options?: GPURasterBandOptions) {
      return makeGPURasterBand(
        input(name, 'float32', Float32Array.from(values)).view,
        grid,
        options
      );
    },
    run() {
      compiled ??= graph.compile();
      submitGraph(device, compiled);
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectNumericalValue(actual: number, expected: number, relativeTolerance: number): void {
  if (Number.isNaN(expected)) {
    expect(actual).toBeNaN();
  } else if (expected === 0) {
    expect(actual === 0).toBe(true);
  } else {
    expect(Number.isFinite(actual)).toBe(true);
    expect(Math.abs(actual - expected) / Math.abs(expected)).toBeLessThanOrEqual(relativeTolerance);
  }
}

function expectChangeProbability(actual: number, expected: number): void {
  const rounded = Math.fround(expected);
  if (rounded > 0 && rounded < FLOAT32_MINIMUM_NORMAL) {
    // WebGPU may flush the subnormal result or its intermediate exp. Preserved words must match.
    expect([0, rounded]).toContain(actual);
  } else {
    expectNumericalValue(actual, rounded, 2e-5);
  }
}

it('computes strict Gaussian exceedance, including the SciPy small tails and live parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 'variance-exceedance');
  try {
    const means = [
      ...SCIPY_NORMAL_SURVIVAL.map(([standardized]) => -standardized),
      0,
      2,
      -2,
      3,
      -198,
      4,
      NaN,
      8,
      6
    ];
    const variances = [
      ...SCIPY_NORMAL_SURVIVAL.map(() => 1),
      0,
      0,
      0,
      -1,
      4,
      4,
      4,
      Infinity,
      17 / 4
    ];
    const grid = makeGPURasterMetadata({width: 9, height: 2});
    const cellCount = grid.width * grid.height;
    const maskedCell = cellCount - 4;
    const mask = fixture.input(
      'mean-validity',
      'uint32',
      Uint32Array.from(means, (_, index) => (index === maskedCell ? 0 : 7))
    );
    const complete = fixture.input('complete', 'uint32', Uint32Array.of(1));
    const candidateOverflow = fixture.input('candidate-overflow', 'uint32', Uint32Array.of(0));
    const overflow = fixture.input('overflow', 'uint32', Uint32Array.of(0));
    const probability = fixture.output('probability', 'float32', cellCount + 1);
    const results = fixture.createResults('exceedance', cellCount + 1);
    const parameters = fixture.input(
      'parameters',
      'float32',
      getGPURasterGaussianExceedanceParameterValues(0)
    );
    const rawMeans = means.map(value => (value - 2) / 2);
    const rawVariances = variances.map(value => 4 * value);
    const mean = fixture.band('mean', rawMeans, grid, {validity: mask.view});
    const variance = fixture.band('variance', rawVariances, grid);
    const initialCalibration = getGPUVarianceBandCalibrationParameterValues(
      {scale: 2, offset: 2, noDataValue: -100},
      {scale: 0.25, noDataValue: 17}
    );
    const calibration = fixture.input('calibration', 'float32', initialCalibration);
    probability.buffer.write(Float32Array.from({length: cellCount + 1}, () => -5));
    results.validity.buffer.write(Uint32Array.from({length: cellCount + 1}, () => 17));
    fixture.graph.add(
      new GPURasterGaussianExceedance({
        grid,
        parameters: parameters.view,
        input: {
          kind: 'bands',
          mean,
          variance,
          calibration: calibration.view,
          status: {
            complete: complete.view,
            candidateOverflow: candidateOverflow.view,
            overflow: overflow.view
          }
        },
        output: {probability: probability.view, ...results.ports}
      })
    );

    const check = async (threshold: number, incomplete: boolean, replayedCalibration = false) => {
      fixture.run();
      const actual = await readFloat32(probability.buffer);
      const expected = means.map((value, cell) =>
        replayedCalibration
          ? exceedanceReference(
              rawMeans[cell] - 1,
              rawVariances[cell] * 0.5 + 1,
              threshold,
              cell !== maskedCell && rawMeans[cell] !== -1.5 && rawVariances[cell] !== 16
            )
          : exceedanceReference(
              value,
              variances[cell],
              threshold,
              !incomplete && cell !== maskedCell && value !== -198 && cell !== cellCount - 1
            )
      );
      expected.forEach((value, cell) => expectNumericalValue(actual[cell], value, 2e-5));
      expect(actual[cellCount]).toBe(-5);
      expect(await readUint32(results.validity.buffer)).toEqual([
        ...expected.map(value => Number(Number.isFinite(value))),
        17
      ]);
      expect(await readUint32(results.approximation.buffer)).toEqual([1]);
      expect(await readUint32(results.inputIncomplete.buffer)).toEqual([Number(incomplete)]);
      if (threshold === 0 && !incomplete && !replayedCalibration) {
        SCIPY_NORMAL_SURVIVAL.forEach(([, value], cell) =>
          expectNumericalValue(actual[cell], value, 2e-5)
        );
      }
    };

    await check(0, false);
    parameters.buffer.write(getGPURasterGaussianExceedanceParameterValues(1));
    await check(1, false);
    overflow.buffer.write(Uint32Array.of(1));
    await check(1, true);
    overflow.buffer.write(Uint32Array.of(0));
    await check(1, false);
    complete.buffer.write(Uint32Array.of(0));
    await check(1, true);
    complete.buffer.write(Uint32Array.of(1));
    parameters.buffer.write(Float32Array.of(NaN));
    await check(NaN, false);
    parameters.buffer.write(getGPURasterGaussianExceedanceParameterValues(0));
    await check(0, false);
    calibration.buffer.write(
      getGPUVarianceBandCalibrationParameterValues(
        {scale: 1, offset: -1, noDataValue: -1.5},
        {scale: 0.5, offset: 1, noDataValue: 16}
      )
    );
    await check(0, false, true);
    calibration.buffer.write(initialCalibration);
    await check(0, false);
  } finally {
    fixture.destroy();
  }
});

it('invalidates a stored subnormal variance before it can act as a zero variance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 'exceedance-subnormal-variance');
  try {
    const grid = makeGPURasterMetadata({width: 3, height: 1});
    const threshold = 2 ** -70;
    const input = {
      kind: 'bands' as const,
      mean: fixture.band('mean', [0, 0, 0], grid),
      variance: fixture.band('variance', [2 ** -140, FLOAT32_MINIMUM_NORMAL, 0], grid)
    };
    const parameters = fixture.input('parameters', 'float32', Float32Array.of(threshold));
    const probability = fixture.output('probability', 'float32', 3);
    const results = fixture.createResults('exceedance', 3);
    fixture.graph.add(
      new GPURasterGaussianExceedance({
        grid,
        input,
        parameters: parameters.view,
        output: {probability: probability.view, ...results.ports}
      })
    );
    fixture.run();
    const actual = await readFloat32(probability.buffer);
    expect(actual[0]).toBeNaN();
    expectNumericalValue(
      actual[1],
      exceedanceReference(0, FLOAT32_MINIMUM_NORMAL, threshold),
      2e-5
    );
    expect(actual[2]).toBe(0);
    expect(await readUint32(results.validity.buffer)).toEqual([0, 1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('reads packed kriging result components and uses both splat validity bands and live loss flags', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 'variance-producer-ports');
  try {
    const grid = makeGPURasterMetadata({width: 5, height: 1});
    const parameters = fixture.input('parameters', 'float32', Float32Array.of(0));
    const packed = fixture.input(
      'kriging',
      'float32x4',
      Float32Array.of(
        99,
        99,
        99,
        99,
        -2,
        4,
        200,
        300,
        2,
        4,
        201,
        301,
        0,
        4,
        202,
        302,
        6,
        4,
        203,
        303,
        1,
        0,
        204,
        304
      )
    );
    const values = fixture.graph.createDataView(packed.view.buffer, {
      format: 'float32x4',
      byteOffset: 16,
      length: 5
    });
    const status = fixture.input('kriging-status', 'uint32', Uint32Array.of(0, 1, 2, 3, 0));
    const krigingProbability = fixture.output('kriging-probability', 'float32', 5);
    const kriging = fixture.createResults('kriging', 5);
    fixture.graph.add(
      new GPURasterGaussianExceedance({
        id: 'kriging-exceedance',
        grid,
        parameters: parameters.view,
        input: {kind: 'local-kriging', queryCount: 5, output: {values, status: status.view}},
        output: {probability: krigingProbability.view, ...kriging.ports}
      })
    );

    const sampling = {
      width: 5,
      height: 1,
      depthKind: 'z',
      cameraKind: 'orthographic',
      splatDepth: 'center',
      cameraParameters: fixture.input(
        'camera',
        'float32',
        new Float32Array(GPU_SPLAT_CAMERA_PARAMETER_LENGTH)
      ).view
    } as const;
    const depth = fixture.input('depth', 'float32', Float32Array.of(2, 0, 2, 2, 0));
    const depthValidity = fixture.input('depth-validity', 'uint32', Uint32Array.of(1, 1, 0, 1, 1));
    const variance = fixture.input('splat-variance', 'float32', Float32Array.of(4, 4, 4, 4, 0));
    const varianceValidity = fixture.input(
      'variance-validity',
      'uint32',
      Uint32Array.of(1, 1, 1, 0, 1)
    );
    const depthOverflow = fixture.input('depth-candidate-overflow', 'uint32', Uint32Array.of(0));
    const depthCulls = fixture.input('depth-precision-cull-count', 'uint32', Uint32Array.of(0));
    const varianceOverflow = fixture.input(
      'variance-candidate-overflow',
      'uint32',
      Uint32Array.of(0)
    );
    const ambiguity = fixture.input('ambiguous-count', 'uint32', Uint32Array.of(1));
    const splatProbability = fixture.output('splat-probability', 'float32', 5);
    const splat = fixture.createResults('splat', 5);
    fixture.graph.add(
      new GPURasterGaussianExceedance({
        id: 'splat-exceedance',
        grid,
        parameters: parameters.view,
        input: {
          kind: 'splat-depth',
          mean: {
            ...sampling,
            statistic: 'expected',
            depth: depth.view,
            validity: depthValidity.view,
            status: {candidateOverflow: depthOverflow.view, precisionCullCount: depthCulls.view}
          },
          variance: {
            ...sampling,
            variance: variance.view,
            validity: varianceValidity.view,
            status: {candidateOverflow: varianceOverflow.view, ambiguousCount: ambiguity.view}
          }
        },
        output: {probability: splatProbability.view, ...splat.ports}
      })
    );

    fixture.run();
    const krigingResult = await readFloat32(krigingProbability.buffer);
    [exceedanceReference(-2, 4, 0), NaN, NaN, NaN, 1].forEach((value, cell) =>
      expectNumericalValue(krigingResult[cell], value, 2e-5)
    );
    expect(await readUint32(kriging.validity.buffer)).toEqual([1, 0, 0, 0, 1]);
    const checkSplat = async (incomplete: boolean) => {
      const actual = await readFloat32(splatProbability.buffer);
      const expected = incomplete
        ? [NaN, NaN, NaN, NaN, NaN]
        : [exceedanceReference(2, 4, 0), 0.5, NaN, NaN, 0];
      expected.forEach((value, cell) => expectNumericalValue(actual[cell], value, 2e-5));
      expect(await readUint32(splat.validity.buffer)).toEqual(
        expected.map(value => Number(Number.isFinite(value)))
      );
      expect(await readUint32(splat.inputIncomplete.buffer)).toEqual([Number(incomplete)]);
    };
    await checkSplat(false);
    for (const loss of [depthOverflow, depthCulls, varianceOverflow]) {
      loss.buffer.write(Uint32Array.of(1));
      fixture.run();
      await checkSplat(true);
      loss.buffer.write(Uint32Array.of(0));
      fixture.run();
      await checkSplat(false);
    }
  } finally {
    fixture.destroy();
  }
});

it('matches binary64 difference variance and Gaussian significance with both dependence models', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 'variance-change');
  try {
    const grid = makeGPURasterMetadata({width: CHANGE_CELLS.length, height: 1});
    const beforeOverflow = fixture.input('before-overflow', 'uint32', Uint32Array.of(0));
    const afterOverflow = fixture.input('after-overflow', 'uint32', Uint32Array.of(0));
    const before = {
      kind: 'bands' as const,
      mean: fixture.band(
        'before-mean',
        CHANGE_CELLS.map(cell => cell.beforeMean),
        grid
      ),
      variance: fixture.band(
        'before-variance',
        CHANGE_CELLS.map(cell => cell.beforeVariance),
        grid
      ),
      status: {overflow: beforeOverflow.view}
    };
    const after = {
      kind: 'bands' as const,
      mean: fixture.band(
        'after-mean',
        CHANGE_CELLS.map(cell => cell.afterMean),
        grid
      ),
      variance: fixture.band(
        'after-variance',
        CHANGE_CELLS.map(cell => cell.afterVariance),
        grid
      ),
      status: {overflow: afterOverflow.view}
    };
    const covarianceValidity = fixture.input(
      'covariance-validity',
      'uint32',
      Uint32Array.from(CHANGE_CELLS, cell => Number(cell.covarianceValid !== false))
    );
    const covarianceValues = Float32Array.from(CHANGE_CELLS, cell => cell.covariance);
    const covarianceInput = fixture.input('covariance', 'float32', covarianceValues);
    const covariance = makeGPURasterBand(covarianceInput.view, grid, {
      validity: covarianceValidity.view
    });
    const identityCalibration = getGPUVarianceBandCalibrationParameterValues({});
    const calibration = fixture.input('covariance-calibration', 'float32', identityCalibration);
    const routes = [true, false].map(useCovariance => {
      const id = useCovariance ? 'covariance-change' : 'independent-change';
      const difference = fixture.output(`${id}-difference`, 'float32', CHANGE_CELLS.length);
      const variance = fixture.output(`${id}-variance`, 'float32', CHANGE_CELLS.length);
      const pValue = fixture.output(`${id}-p-value`, 'float32', CHANGE_CELLS.length);
      const results = fixture.createResults(id, CHANGE_CELLS.length);
      results.inputIncomplete.buffer.write(Uint32Array.of(17));
      fixture.graph.add(
        new GPURasterChangeSignificance({
          id,
          grid,
          before,
          after,
          dependence: useCovariance
            ? {kind: 'covariance', covariance, calibration: calibration.view}
            : {kind: 'independent'},
          output: {
            difference: difference.view,
            variance: variance.view,
            pValue: pValue.view,
            ...results.ports
          }
        })
      );
      return {useCovariance, difference, variance, pValue, results};
    });
    const check = async (incomplete: boolean) => {
      fixture.run();
      for (const {useCovariance, difference, variance, pValue, results} of routes) {
        const reference = CHANGE_CELLS.map(cell =>
          incomplete
            ? {difference: NaN, variance: NaN, pValue: NaN, validity: 0}
            : changeReference(cell, useCovariance)
        );
        const differences = await readFloat32(difference.buffer);
        const variances = await readFloat32(variance.buffer);
        const pValues = await readFloat32(pValue.buffer);
        reference.forEach((value, cell) => {
          expectNumericalValue(differences[cell], value.difference, 1e-6);
          expectNumericalValue(variances[cell], value.variance, 1e-6);
          expectChangeProbability(pValues[cell], value.pValue);
        });
        if (!incomplete) {
          const finiteNeighbor = CHANGE_CELLS.indexOf(CHANGE_RANGE_CELLS[1]);
          expect(variances[finiteNeighbor]).toBe(Math.fround(reference[finiteNeighbor].variance));
        }
        expect(await readUint32(results.validity.buffer)).toEqual(
          reference.map(value => value.validity)
        );
        expect(await readUint32(results.approximation.buffer)).toEqual([1]);
        expect(await readUint32(results.inputIncomplete.buffer)).toEqual([Number(incomplete)]);
      }
    };

    await check(false);
    afterOverflow.buffer.write(Uint32Array.of(1));
    await check(true);
    afterOverflow.buffer.write(Uint32Array.of(0));
    await check(false);
    beforeOverflow.buffer.write(Uint32Array.of(1));
    await check(true);
    beforeOverflow.buffer.write(Uint32Array.of(0));
    await check(false);

    covarianceValues[0] = 0.5;
    covarianceInput.buffer.write(covarianceValues);
    fixture.run();
    for (const {useCovariance, variance, pValue} of routes) {
      const reference = changeReference({...CHANGE_CELLS[0], covariance: 0.5}, useCovariance);
      expectNumericalValue((await readFloat32(variance.buffer))[0], reference.variance, 1e-6);
      expectChangeProbability((await readFloat32(pValue.buffer))[0], reference.pValue);
    }

    calibration.buffer.write(
      getGPUVarianceBandCalibrationParameterValues({scale: 0.5, offset: 0.5})
    );
    fixture.run();
    const [covarianceRoute, independentRoute] = routes;
    const reference = changeReference({...CHANGE_CELLS[0], covariance: 0.75}, true);
    expectNumericalValue(
      (await readFloat32(covarianceRoute.variance.buffer))[0],
      reference.variance,
      1e-6
    );
    expectChangeProbability(
      (await readFloat32(covarianceRoute.pValue.buffer))[0],
      reference.pValue
    );
    expect((await readFloat32(independentRoute.variance.buffer))[0]).toBe(4);

    calibration.buffer.write(getGPUVarianceBandCalibrationParameterValues({noDataValue: 0.5}));
    fixture.run();
    expect((await readFloat32(covarianceRoute.difference.buffer))[0]).toBeNaN();
    expect((await readFloat32(covarianceRoute.variance.buffer))[0]).toBeNaN();
    expect((await readFloat32(covarianceRoute.pValue.buffer))[0]).toBeNaN();
    expect((await readUint32(covarianceRoute.results.validity.buffer))[0]).toBe(0);
  } finally {
    fixture.destroy();
  }
});
