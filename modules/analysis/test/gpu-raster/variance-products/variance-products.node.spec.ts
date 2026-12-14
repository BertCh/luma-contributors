// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {describe, expect, it} from 'vitest';
import {makeGPURasterBand} from '../../../src/analysis-core/contracts/raster-band';
import {GPULocalKriging} from '../../../src/gpu-spatial-analysis/spatial-interpolation/gpu-local-kriging';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  getGPURasterGaussianExceedanceParameterValues,
  getGPUVarianceBandCalibrationParameterValues,
  GPURasterChangeSignificance,
  GPURasterGaussianExceedance,
  GPU_VARIANCE_PRODUCTS_MAXIMUM_CELL_COUNT,
  type GPURasterChangeSignificanceProps,
  type GPURasterGaussianExceedanceProps,
  type GPUVarianceProductInput
} from '../../../src/raster-analysis/variance-products/index';
import {GPU_SPLAT_CAMERA_PARAMETER_LENGTH} from '../../../src/splat-analysis/operations/splat-limits';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {recordComputePipelines} from '../../utils/gpu-contributor-test-utils';
import {
  CHANGE_CELLS,
  CHANGE_RANGE_CELLS,
  CHANGE_TAIL_CELLS,
  changeReference,
  COVARIANCE_FEASIBILITY_CELLS,
  exceedanceReference,
  normalSurvivalReference,
  SCIPY_NORMAL_SURVIVAL
} from './variance-products-reference';

function createProps(context: ReturnType<typeof createKernelAuditContext>) {
  const {view} = context;
  const grid = makeGPURasterMetadata({width: 3, height: 2});
  const createEpoch = () => ({
    kind: 'bands' as const,
    mean: makeGPURasterBand(view('float32', 6), grid, {validity: view('uint32', 6)}),
    variance: makeGPURasterBand(view('float32', 6), grid, {validity: view('uint32', 6)})
  });
  const createStatus = () => ({
    approximation: view('uint32', 1),
    inputIncomplete: view('uint32', 1)
  });
  const input = createEpoch();
  const exceedance = {
    grid,
    input,
    parameters: view('float32', 1),
    output: {probability: view('float32', 6), validity: view('uint32', 6), status: createStatus()}
  } satisfies GPURasterGaussianExceedanceProps;
  const change = {
    grid,
    before: input,
    after: createEpoch(),
    dependence: {
      kind: 'covariance' as const,
      covariance: makeGPURasterBand(view('float32', 6), grid, {validity: view('uint32', 6)})
    },
    output: {
      difference: view('float32', 6),
      variance: view('float32', 6),
      pValue: view('float32', 6),
      validity: view('uint32', 6),
      status: createStatus()
    }
  } satisfies GPURasterChangeSignificanceProps;
  return {exceedance, change};
}

describe('Variance product CPU reference', () => {
  it('matches SciPy normal survival values, including far tails', () => {
    for (const [standardized, scipy] of SCIPY_NORMAL_SURVIVAL) {
      const actual = normalSurvivalReference(standardized);
      expect(Math.abs(actual - scipy) / scipy).toBeLessThan(2e-8);
    }
  });

  it('makes strict equality deterministic only for zero variance', () => {
    expect(exceedanceReference(4, 0, 4)).toBe(0);
    expect(exceedanceReference(4, 0, 3)).toBe(1);
    expect(exceedanceReference(4, 0, 5)).toBe(0);
    expect(exceedanceReference(4, 16, 4)).toBe(0.5);
    expect(exceedanceReference(4, -1, 3)).toBeNaN();
    expect(exceedanceReference(4, 1, 3, false)).toBeNaN();
    expect(exceedanceReference(4, Infinity, 3)).toBeNaN();
    expect(exceedanceReference(4, 1, NaN)).toBeNaN();
    expect(exceedanceReference(0, 2 ** -140, 2 ** -70)).toBeNaN();
  });

  it('distinguishes signed covariance, singular covariance, and a one-ULP variance remainder', () => {
    const result = CHANGE_CELLS.map(cell => changeReference(cell, true));
    expect(result.slice(0, 7).map(row => row.variance)).toEqual([4, 3, 9, 1, 0, 0, 2 ** -23]);
    expect(result[0].difference).toBe(2);
    expect(result[2].difference).toBe(-3);
    expect(Math.abs(result[2].pValue - 0.31731050786291415)).toBeLessThan(2e-8);
    expect(Math.abs(result[3].pValue - 0.04550026389635839)).toBeLessThan(2e-8);
    expect(result[4].pValue).toBe(1);
    expect(result[5].pValue).toBe(0);
    expect(result[6].pValue).toBeGreaterThan(0.15);
    expect(result.slice(7, 15).map(row => row.validity)).toEqual([0, 0, 1, 1, 0, 0, 0, 0]);
    expect(result[15].variance).toBe(0);
    expect(result[16].variance).toBe(2 ** 120);
    expect(result[17].validity).toBe(0);
    expect(changeReference(CHANGE_CELLS[1], false).variance).toBe(5);
  });

  it('distinguishes binary32-rounding traps at the covariance, variance, and tail boundaries', () => {
    const [infeasible, feasible] = COVARIANCE_FEASIBILITY_CELLS;
    expect(Math.fround(infeasible.beforeVariance * infeasible.afterVariance)).toBe(1);
    expect(changeReference(infeasible, true).validity).toBe(0);
    expect(changeReference(feasible, true)).toMatchObject({validity: 1, variance: 2 ** -23});

    const [overflow, finite] = CHANGE_RANGE_CELLS;
    const exactVariance =
      overflow.beforeVariance + overflow.afterVariance - 2 * overflow.covariance;
    const twoRoundings = Math.fround(
      Math.fround(overflow.beforeVariance + overflow.afterVariance) - 2 * overflow.covariance
    );
    expect(Math.fround(exactVariance)).toBe(Infinity);
    expect(twoRoundings).toBe(overflow.beforeVariance);
    expect(changeReference(overflow, true).validity).toBe(0);
    expect(changeReference(finite, true).validity).toBe(1);

    const tail = changeReference(CHANGE_TAIL_CELLS[1], true).pValue;
    expect(Math.fround(tail)).toBe(2 ** -149);
    expect(Math.fround(tail / 2)).toBe(0);
  });
});

describe('Variance product construction and declarations', () => {
  it('checks grid, input and destination layout and rejects aliasing', () => {
    const context = createKernelAuditContext('variance-layout');
    const foreign = createKernelAuditContext('variance-foreign');
    try {
      const {exceedance} = createProps(context);
      const {input, output, grid} = exceedance;
      const {view} = context;
      const prefix = 'gpu-raster-gaussian-exceedance';
      const refuse = (patch: Partial<GPURasterGaussianExceedanceProps>, reason: string) =>
        expect(() => new GPURasterGaussianExceedance({...exceedance, ...patch})).toThrow(
          `${prefix} ${reason}`
        );
      refuse({grid: {...grid, height: 0}}, 'grid dimensions must be positive integers');
      refuse(
        {grid: {...grid, width: GPU_VARIANCE_PRODUCTS_MAXIMUM_CELL_COUNT + 1, height: 1}},
        'grid cellCount'
      );
      refuse({grid: {...grid, affine: [1, 0, Infinity, 0, -1, 0]}}, 'grid affine');
      refuse(
        {grid: {width: 3, height: 2, pixelInterpretation: 'area'} as GPURasterMetadata},
        'grid affine must be six finite values'
      );
      refuse(
        {input: {...input, variance: {...input.variance, scale: Number.MAX_VALUE}}},
        'input.variance.scale must be finite float32'
      );
      refuse(
        {input: {...input, mean: {...input.mean, offset: Infinity}}},
        'input.mean.offset must be finite float32'
      );
      refuse(
        {input: {...input, mean: {...input.mean, noDataValue: Number.MAX_VALUE}}},
        'input.mean.noDataValue must be representable as float32'
      );
      for (const noDataValue of [Infinity, -Infinity]) {
        refuse(
          {input: {...input, mean: {...input.mean, noDataValue}}},
          'input.mean.noDataValue must be representable as float32 or NaN'
        );
      }
      expect(
        () =>
          new GPURasterGaussianExceedance({
            ...exceedance,
            input: {...input, mean: {...input.mean, noDataValue: NaN}}
          })
      ).not.toThrow();
      refuse(
        {input: {...input, mean: {...input.mean, validity: view('uint32', 5)}}},
        'input.mean.validity.length'
      );
      refuse(
        {
          input: {
            ...input,
            variance: {
              ...input.variance,
              storage: {kind: 'buffer', values: view('float32', 5)}
            }
          }
        },
        'input.variance.storage.values.length'
      );
      refuse(
        {
          input: {
            ...input,
            mean: {
              ...input.mean,
              storage: {
                kind: 'buffer',
                values: view('uint32', 6) as unknown as GraphDataView<'float32'>
              }
            }
          }
        },
        'input.mean.storage.values must be packed, uint32-aligned float32 GPU data'
      );
      refuse({parameters: view('float32', 2)}, 'parameters.length');
      refuse({output: {...output, probability: view('float32', 5)}}, 'output.probability.length');
      refuse(
        {output: {...output, validity: foreign.view('uint32', 6)}},
        'input.mean.storage.values must use the graph'
      );
      refuse(
        {output: {...output, probability: input.mean.storage.values}},
        'outputs must not share buffers with inputs'
      );
      refuse(
        {
          output: {
            ...output,
            status: {...output.status, inputIncomplete: output.status.approximation}
          }
        },
        'output.status.inputIncomplete must have a separate writable buffer'
      );
      const unsupported = {...output.status, overflow: view('uint32', 1)};
      refuse({output: {...output, status: unsupported}}, 'output.status.overflow');
      refuse(
        {output: {...output, status: {...output.status, approximation: view('uint32', 2)}}},
        'output.status.approximation.length'
      );
      refuse(
        {input: {...input, status: {complete: view('uint32', 2)}}},
        'input.status.complete.length'
      );
      refuse(
        {input: {...input, status: {overflow: view('uint32', 2)}}},
        'input.status.overflow.length'
      );
      refuse({input: {...input, calibration: view('float32', 5)}}, 'input.calibration.length');
    } finally {
      foreign.device.destroy();
      context.device.destroy();
    }
  });

  it('requires an explicit, coherent dependence model and validates packed kriging rows', () => {
    const context = createKernelAuditContext('variance-dependence');
    try {
      const {exceedance, change} = createProps(context);
      const refuse = (dependence: unknown, reason: string) =>
        expect(
          () =>
            new GPURasterChangeSignificance({
              ...change,
              dependence: dependence as GPURasterChangeSignificanceProps['dependence']
            })
        ).toThrow(`gpu-raster-change-significance ${reason}`);
      refuse(undefined, 'dependence must explicitly specify independence or covariance');
      refuse({kind: 'guess'}, 'dependence.kind');
      refuse({kind: 'covariance'}, 'dependence.covariance must be given');
      refuse(
        {kind: 'independent', covariance: change.dependence.covariance},
        'dependence.covariance must be absent'
      );
      refuse(
        {kind: 'independent', calibration: context.view('float32', 3)},
        'dependence.calibration must be absent'
      );
      refuse(
        {...change.dependence, calibration: context.view('float32', 2)},
        'dependence.calibration.length'
      );
      expect(
        () =>
          new GPURasterGaussianExceedance({
            ...exceedance,
            input: {
              kind: 'local-kriging',
              queryCount: 6,
              output: {values: context.view('float32x4', 6), status: context.view('uint32', 5)}
            }
          })
      ).toThrow('gpu-raster-gaussian-exceedance input.output.status.length');
      expect(
        getGPUVarianceBandCalibrationParameterValues({scale: 2, offset: 3}, {noDataValue: -5})
      ).toEqual(Float32Array.of(2, 3, NaN, 1, 0, -5));
      expect(getGPURasterGaussianExceedanceParameterValues(2.5)).toEqual(Float32Array.of(2.5));
      for (const threshold of [NaN, Infinity, Number.MAX_VALUE]) {
        expect(() => getGPURasterGaussianExceedanceParameterValues(threshold)).toThrow(
          'gpu-raster-gaussian-exceedance threshold must be finite float32'
        );
      }
    } finally {
      context.device.destroy();
    }
  });

  it('requires actual kriging query count even when padded producer outputs fit a larger grid', () => {
    const context = createKernelAuditContext('variance-kriging-live-extent');
    try {
      const {exceedance} = createProps(context);
      const producer = new GPULocalKriging({
        positions: context.view('float32x2', 2),
        observations: context.view('float32x4', 2),
        supports: context.view('float32x2', 1),
        mode: 'ordinary',
        sampleIndex: 'brute-force',
        neighborCount: 2,
        covariance: {model: 'exponential', sill: 1, range: 2},
        output: {values: context.view('float32x4', 2), status: context.view('uint32', 2)}
      });
      expect(producer.queryCount).toBe(1);
      const input = {
        kind: 'local-kriging',
        queryCount: producer.queryCount,
        output: producer.props.output
      } as const;
      expect(
        () =>
          new GPURasterGaussianExceedance({
            ...exceedance,
            grid: {...exceedance.grid, width: 2, height: 1},
            input
          })
      ).toThrow('gpu-raster-gaussian-exceedance input.queryCount must be an integer in [2, 2]');
      expect(
        () =>
          new GPURasterGaussianExceedance({
            ...exceedance,
            grid: {...exceedance.grid, width: 1, height: 1},
            input
          })
      ).not.toThrow();
    } finally {
      context.device.destroy();
    }
  });

  it('checks declared datums of the raw means before declaring change', () => {
    const context = createKernelAuditContext('variance-vertical-datum');
    try {
      const {change} = createProps(context);
      const before = {
        ...change.before,
        mean: {...change.before.mean, verticalDatum: 'ellipsoidal'}
      };
      const after = {...change.after, mean: {...change.after.mean, verticalDatum: 'EPSG:5773'}};
      expect(() => new GPURasterChangeSignificance({...change, before, after})).toThrow(
        'gpu-raster-change-significance before.mean.verticalDatum heights are ellipsoidal but elevation is EPSG:5773'
      );
      expect(
        () =>
          new GPURasterChangeSignificance({
            ...change,
            before,
            after: {...after, mean: {...after.mean, verticalDatum: ' Ellipsoidal '}}
          })
      ).not.toThrow();
    } finally {
      context.device.destroy();
    }
  });

  it('requires splat variance and expected depth from a common sampling frame', () => {
    const context = createKernelAuditContext('variance-splat');
    try {
      const {exceedance, change} = createProps(context);
      const {view} = context;
      const sampling = {
        width: 3,
        height: 2,
        depthKind: 'z',
        cameraKind: 'orthographic',
        splatDepth: 'center',
        cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH)
      } as const;
      const makeInput = () =>
        ({
          kind: 'splat-depth',
          mean: {
            ...sampling,
            statistic: 'expected',
            depth: view('float32', 6),
            validity: view('uint32', 6),
            status: {candidateOverflow: view('uint32', 1), precisionCullCount: view('uint32', 1)}
          },
          variance: {
            ...sampling,
            variance: view('float32', 6),
            validity: view('uint32', 6),
            status: {candidateOverflow: view('uint32', 1), ambiguousCount: view('uint32', 1)}
          }
        }) satisfies GPUVarianceProductInput;
      const input = makeInput();
      const otherCamera = view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH);
      expect(
        () =>
          new GPURasterGaussianExceedance({
            ...exceedance,
            input: {...input, variance: {...input.variance, width: 2}}
          })
      ).toThrow('gpu-raster-gaussian-exceedance input.mean and input.variance dimensions');
      expect(
        () =>
          new GPURasterGaussianExceedance({
            ...exceedance,
            input: {...input, variance: {...input.variance, cameraParameters: otherCamera}}
          })
      ).toThrow(
        'gpu-raster-gaussian-exceedance input.mean and input.variance must match cameraParameters'
      );
      expect(
        () =>
          new GPURasterChangeSignificance({
            ...change,
            before: input,
            after: {
              ...input,
              mean: {...input.mean, cameraParameters: otherCamera},
              variance: {...input.variance, cameraParameters: otherCamera}
            }
          })
      ).toThrow(
        'gpu-raster-change-significance before and after splat-depth estimates must share cameraParameters'
      );

      const after = makeInput();
      const nodes = new GPURasterChangeSignificance({
        ...change,
        before: input,
        after
      }).getCommandNodes(context.graph);
      expect(nodes).toHaveLength(5);
      expect(
        recordComputePipelines(nodes).map(
          pipeline => pipeline.source.match(/var<storage,/g)?.length
        )
      ).toEqual([8, 6, 6, 3, 7]);
      const statusViews = nodes[0].resources?.flatMap(resource =>
        'buffer' in resource ? [resource.buffer] : []
      );
      for (const epoch of [input, after]) {
        for (const flag of [
          epoch.mean.status.candidateOverflow,
          epoch.mean.status.precisionCullCount,
          epoch.variance.status.candidateOverflow
        ]) {
          expect(statusViews?.filter(view => view === flag)).toHaveLength(1);
        }
      }
    } finally {
      context.device.destroy();
    }
  });

  it('snapshots output views and records the covariance and direct normal-tail shaders', () => {
    const context = createKernelAuditContext('variance-kernels');
    try {
      const {change} = createProps(context);
      const contributor = new GPURasterChangeSignificance(change);
      const originalPValue = change.output.pValue;
      change.output.pValue = context.view('float32', 6);
      change.grid.width = 2;
      const nodes = contributor.getCommandNodes(context.graph);
      const terminal = nodes[nodes.length - 1];
      const [kernel] = recordComputePipelines([terminal]);
      expect(kernel.constants['INVOCATION_COUNT']).toBe(6);
      expect(kernel.source).toContain('multiplyUint32Wide(firstSignificand');
      expect(kernel.source).toContain('getRoundedDifference(beforeVariance');
      expect(kernel.source).toContain('cellProbability = getVarianceTwoSidedNormalTail');
      expect(kernel.source).toContain('return clamp(erfcValue(');
      expect(kernel.source).toContain('covarianceValue > 0.0 || hasChangeVarianceHeadroom');
      expect(kernel.source).toContain('isUsableChangeVariance(candidateVariance)');
      const views = terminal.resources?.flatMap(resource =>
        'buffer' in resource ? [resource.buffer] : []
      );
      expect(views).toContain(originalPValue);
      expect(views).not.toContain(change.output.pValue);
    } finally {
      context.device.destroy();
    }
  });

  it('reserves change scratch once even when the preferred ID is occupied', () => {
    const context = createKernelAuditContext('variance-atomic-scratch');
    try {
      const {change} = createProps(context);
      const reserve = (id: string) =>
        context.graph.createTransientBuffer({
          id,
          byteLength: 4,
          usage: Buffer.STORAGE
        });
      reserve('occupied-internal-estimates');
      const contributor = new GPURasterChangeSignificance({...change, id: 'occupied'});
      const beforeRetry = getAuditResourceCounts(context);
      contributor.getCommandNodes(context.graph);
      expect(getAuditResourceCounts(context)).toEqual({
        ...beforeRetry,
        buffers: beforeRetry.buffers + 1
      });
      expect(() => reserve('occupied-internal-estimates-1')).toThrow('already in use');

      reserve('legacy-internal-after');
      const beforeDeclaration = getAuditResourceCounts(context);
      new GPURasterChangeSignificance({...change, id: 'legacy'}).getCommandNodes(context.graph);
      expect(getAuditResourceCounts(context)).toEqual({
        ...beforeDeclaration,
        buffers: beforeDeclaration.buffers + 1
      });
    } finally {
      context.device.destroy();
    }
  });
});
