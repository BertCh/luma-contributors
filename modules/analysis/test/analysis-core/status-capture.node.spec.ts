// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {addPreparedRecipe} from '../../src/analysis-core/graph-support/prepared-recipe';
import {
  captureWritableStatusFields,
  type WritableStatusDestinations
} from '../../src/analysis-core/kernels/construction-snapshot';
import {
  getGPUClassBreaksParameterValues,
  getGPUColorScaleParameterValues
} from '../../src/dataframe-analysis/column-classification/index';
import {GPUGroupStatistics} from '../../src/dataframe-analysis/group-statistics/gpu-group-statistics';
import {
  addFleetDwellRecipe,
  addFleetDwellZoneEventsRecipe
} from '../../src/gpu-spatial-analysis/recipes/fleet-dwell-recipe';
import {addPeriodComparisonRecipe} from '../../src/gpu-spatial-analysis/recipes/period-comparison-recipe';
import {
  computeRestrictedRegimeRegressionOnCPU,
  CPURestrictedRegimeRegressionOperation
} from '../../src/gpu-spatial-analysis/spatial-regression/cpu-restricted-regime-regression-operation';
import {GPURestrictedRegimeRegressionOperation} from '../../src/gpu-spatial-analysis/spatial-regression/gpu-restricted-regime-regression-operation';
import {snapshotRestrictedRegimeKernelStatus} from '../../src/gpu-spatial-analysis/spatial-regression/restricted-regime-kernel-snapshot';
import type {RestrictedRegimeKernelStatus} from '../../src/gpu-spatial-analysis/spatial-regression/restricted-regime-robust';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import {
  createHACReferenceInput,
  getCardinalityReference,
  getSingleCellComparisonReference
} from './status-capture-reference';

function withGraph(check: (graph: GPUCommandGraph) => void) {
  const device = createNullWebGPUDevice();
  try {
    check(new GPUCommandGraph(device));
  } finally {
    device.destroy();
  }
}

type CompactStatus = {
  count: GraphDataView<'uint32'>;
  overflow: GraphDataView<'uint32'>;
  requiredCount?: GraphDataView<'uint32'>;
  complete?: GraphDataView<'uint32'>;
};
const COMPACT_FIELDS = ['count', 'overflow', 'requiredCount'] as const;

function mutateOnRead<Status extends object, Key extends keyof Status>(
  kind: 'getter' | 'proxy',
  fields: Status,
  key: Key,
  mutate: (status: Status) => void
) {
  const record = {...fields};
  const read = vi.fn(() => {
    mutate(record);
    return fields[key];
  });
  const status =
    kind === 'getter'
      ? Object.defineProperty(record, key, {enumerable: true, configurable: true, get: read})
      : new Proxy(record, {
          get(source, property, receiver) {
            return property === key ? read() : Reflect.get(source, property, receiver);
          }
        });
  return {status, read};
}

it.each(['getter', 'proxy'] as const)('group table detects %s-installed writable fields', kind => {
  withGraph(graph => {
    const createStatus = (name: string, field: 'requiredCount' | 'complete') =>
      mutateOnRead<CompactStatus, 'overflow'>(
        kind,
        {
          count: createTransientView(graph, `${name}-count-${field}`, 'uint32', 1),
          overflow: createTransientView(graph, `${name}-overflow-${field}`, 'uint32', 1)
        },
        'overflow',
        record => {
          record[field] = createTransientView(graph, `${name}-late-${field}`, 'uint32', 1);
        }
      );
    const keys = createTransientView(graph, 'keys', 'uint32', 3);
    const outputKeys = createTransientView(graph, 'output-keys', 'uint32', 1);
    const rowCount = createTransientView(graph, 'row-count', 'uint32', 1);
    for (const field of ['requiredCount', 'complete'] as const) {
      const direct = createStatus('direct', field);
      const caller = createStatus('caller', field);
      const message = `group-statistics output.status.${field} was added or removed`;
      expect(() =>
        captureWritableStatusFields('group-statistics', direct.status, COMPACT_FIELDS)
      ).toThrow(message);
      expect(
        () =>
          new GPUGroupStatistics({
            keys,
            columns: [],
            output: {keys: outputKeys, rowCount, status: caller.status}
          })
      ).toThrow(message);
      expect(direct.read).toHaveBeenCalledTimes(1);
      expect(caller.read).toHaveBeenCalledTimes(1);
    }
  });
});

it('group columns share one captured status for alias validation', () => {
  withGraph(graph => {
    const firstOverflow = createTransientView(graph, 'first-overflow', 'uint32', 1);
    const secondOverflow = createTransientView(graph, 'second-overflow', 'uint32', 1);
    const read = vi.fn().mockReturnValueOnce(firstOverflow).mockReturnValue(secondOverflow);
    const status = Object.defineProperty({}, 'sumOverflow', {get: read});
    const column = (name: string) => ({
      values: createTransientView(graph, `${name}-values`, 'float32', 3),
      statistics: ['sum'] as const,
      output: {status, fixedPointSum: createTransientView(graph, `${name}-sum`, 'uint32x2', 1)}
    });
    expect(
      () =>
        new GPUGroupStatistics({
          keys: createTransientView(graph, 'keys', 'uint32', 3),
          columns: [column('first'), column('second')],
          output: {
            keys: createTransientView(graph, 'output-keys', 'uint32', 1),
            rowCount: createTransientView(graph, 'row-count', 'uint32', 1),
            status: {
              count: createTransientView(graph, 'count', 'uint32', 1),
              overflow: createTransientView(graph, 'overflow', 'uint32', 1)
            }
          }
        })
    ).toThrow(
      /columns\[0\]\.output\.status\.sumOverflow.*columns\[1\]\.output\.status\.sumOverflow.*overlap/
    );
    expect(read).toHaveBeenCalledTimes(1);
  });
});

it('group columns reject a destination installed between uses of a shared status', () => {
  withGraph(graph => {
    const sumOverflow = createTransientView(graph, 'sum-overflow', 'uint32', 1);
    const read = vi.fn();
    const status = new Proxy<{sumOverflow?: typeof sumOverflow}>(
      {},
      {
        get(record, field, receiver) {
          if (field === 'sumOverflow') read();
          return Reflect.get(record, field, receiver);
        }
      }
    );
    const firstSum = createTransientView(graph, 'first-sum', 'uint32x2', 1);
    const secondSum = createTransientView(graph, 'second-sum', 'uint32x2', 1);
    const secondOutput = vi.fn(() => {
      status.sumOverflow = sumOverflow;
      return {status, fixedPointSum: secondSum};
    });
    expect(
      () =>
        new GPUGroupStatistics({
          keys: createTransientView(graph, 'keys', 'uint32', 3),
          columns: [
            {
              values: createTransientView(graph, 'first-values', 'float32', 3),
              statistics: ['sum'] as const,
              output: {status, fixedPointSum: firstSum}
            },
            {
              values: createTransientView(graph, 'second-values', 'float32', 3),
              statistics: ['sum'] as const,
              get output() {
                return secondOutput();
              }
            }
          ],
          output: {
            keys: createTransientView(graph, 'output-keys', 'uint32', 1),
            rowCount: createTransientView(graph, 'row-count', 'uint32', 1),
            status: {
              count: createTransientView(graph, 'count', 'uint32', 1),
              overflow: createTransientView(graph, 'overflow', 'uint32', 1)
            }
          }
        })
    ).toThrow('group-statistics columns[1].output.status.sumOverflow was added or removed');
    expect(read).toHaveBeenCalledTimes(1);
    expect(secondOutput).toHaveBeenCalledTimes(1);
  });
});

it.each([
  'getter',
  'proxy'
] as const)('HAC captures %s changes in views, names and CPU rows', kind => {
  withGraph(graph => {
    const completeView = createTransientView(graph, 'complete', 'uint32', 1);
    const viewStatus = mutateOnRead<
      {complete: typeof completeView; overflow?: typeof completeView},
      'complete'
    >(kind, {complete: completeView}, 'complete', status => {
      status.overflow = completeView;
    });
    // HAC reads overflow before complete. Overflow would otherwise disappear from the capture.
    expect(() => snapshotRestrictedRegimeKernelStatus('hac-views', viewStatus.status)).toThrow(
      'hac-views robust.kernelWeights.status.overflow was added or removed'
    );
    expect(viewStatus.read).toHaveBeenCalledTimes(1);

    for (const Operation of [
      GPURestrictedRegimeRegressionOperation,
      CPURestrictedRegimeRegressionOperation
    ]) {
      const named = mutateOnRead<{complete: string; overflow?: string}, 'complete'>(
        kind,
        {complete: 'complete'},
        'complete',
        status => {
          status.overflow = 'overflow';
        }
      );
      expect(
        () =>
          new Operation({
            id: 'hac-names',
            rowCount: 8,
            predictors: 'predictors',
            predictorCount: 1,
            response: 'response',
            regimes: 'regimes',
            regimeCount: 2,
            common: [false, true],
            robust: {
              type: 'hac',
              kernelWeights: {
                offsets: 'offsets',
                neighbors: 'neighbors',
                weights: 'weights',
                status: named.status
              }
            },
            output: {
              coefficients: 'coefficients',
              covariance: 'covariance',
              fitted: 'fitted',
              chow: 'chow',
              status: 'status'
            }
          })
      ).toThrow('hac-names robust.kernelWeights.status.overflow was added or removed');
      expect(named.read).toHaveBeenCalledTimes(1);
    }

    const {predictors, response, regimes, ...kernel} = createHACReferenceInput();
    const arrays = mutateOnRead<{complete: Uint32Array; overflow?: Uint32Array}, 'complete'>(
      kind,
      {complete: Uint32Array.of(1)},
      'complete',
      status => {
        status.overflow = Uint32Array.of(1);
      }
    );
    const fit = (status: typeof arrays.status) =>
      computeRestrictedRegimeRegressionOnCPU(
        {predictors, response, regimes},
        {
          predictorCount: 1,
          regimeCount: 2,
          common: [false, true],
          robust: {type: 'hac', kernelWeights: {...kernel, status}}
        }
      );
    expect(() => fit(arrays.status)).toThrow(
      'computeRestrictedRegimeRegressionOnCPU robust.kernelWeights.status.overflow was added or removed'
    );
    expect(arrays.read).toHaveBeenCalledTimes(1);
    expect(fit({complete: Uint32Array.of(1)}).robust?.status[0]).toBe(0);
    expect(fit({complete: Uint32Array.of(0)}).robust?.status[0]).toBe(2);
  });
});

it('HAC refuses a certificate cleared in place for views, resource names and CPU rows', () => {
  withGraph(graph => {
    const expectRefusal = <Value>(
      kind: WritableStatusDestinations,
      certificate: Value,
      capture = (status: RestrictedRegimeKernelStatus<Value>): unknown =>
        snapshotRestrictedRegimeKernelStatus('hac', status, kind)
    ) => {
      const {status, read} = mutateOnRead<RestrictedRegimeKernelStatus<Value>, 'overflow'>(
        'getter',
        {complete: certificate, overflow: certificate},
        'overflow',
        record => {
          record.complete = undefined;
        }
      );
      expect(() => capture(status)).toThrow('robust.kernelWeights.status.complete changed while');
      expect(read).toHaveBeenCalledTimes(1);
    };
    expectRefusal('views', createTransientView(graph, 'complete-view', 'uint32', 1));
    expectRefusal('resource-names', 'complete-resource');
    const data = createHACReferenceInput();
    expectRefusal('cpu-rows', Uint32Array.of(0), status =>
      computeRestrictedRegimeRegressionOnCPU(data, {
        predictorCount: 1,
        regimeCount: 2,
        common: [false, true],
        robust: {type: 'hac', kernelWeights: {...data, status}}
      })
    );
  });
});

it('HAC snapshots descriptors before the retired-name probe and checks strict keys after reads', () => {
  const complete = Uint32Array.of(0);
  const probe = vi.fn((record: {complete?: Uint32Array}) => {
    delete record.complete;
    return undefined;
  });
  const erasedByProbe = new Proxy<{complete?: Uint32Array}>(
    {complete},
    {
      get(record, field, receiver) {
        return field === 'iterationLimit' ? probe(record) : Reflect.get(record, field, receiver);
      }
    }
  );
  expect(() => snapshotRestrictedRegimeKernelStatus('hac', erasedByProbe, 'cpu-rows')).toThrow(
    'hac robust.kernelWeights.status.complete was added or removed'
  );
  expect(probe).toHaveBeenCalledTimes(1);

  const lateKey = mutateOnRead<{complete: Uint32Array; iterationLimit?: number}, 'complete'>(
    'getter',
    {complete},
    'complete',
    status => {
      status.iterationLimit = 1;
    }
  );
  expect(() => snapshotRestrictedRegimeKernelStatus('hac', lateKey.status, 'cpu-rows')).toThrow(
    'hac robust.kernelWeights.status.iterationLimit is unrecognized'
  );
  expect(lateKey.read).toHaveBeenCalledTimes(1);
});

it.each([
  'getter',
  'proxy'
] as const)('detects %s changes to an existing prepared status field', kind => {
  withGraph(graph => {
    const count = createTransientView(graph, 'count', 'uint32', 1);
    const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
    const requiredCount = createTransientView(graph, 'required', 'uint32', 1);
    const createStatus = () =>
      mutateOnRead<CompactStatus, 'overflow'>(
        kind,
        {count, overflow, requiredCount: undefined},
        'overflow',
        record => {
          record.requiredCount = requiredCount;
        }
      );
    const direct = createStatus();
    const prepared = createStatus();
    const fields = ['requiredCount', 'count', 'overflow'] as const;
    const message = 'recipe output.status.requiredCount changed while output.status was being read';
    expect(() => captureWritableStatusFields('recipe', direct.status, fields)).toThrow(message);
    expect(() =>
      addPreparedRecipe(graph, {status: prepared.status}, (_graph, props) =>
        captureWritableStatusFields('recipe', props.status, fields)
      )
    ).toThrow(message);
    expect(direct.read).toHaveBeenCalledTimes(1);
    expect(prepared.read).toHaveBeenCalledTimes(1);

    const stable = mutateOnRead<CompactStatus, 'overflow'>(
      kind,
      {count, overflow},
      'overflow',
      record => {
        Object.assign(record, {label: 'memo'});
      }
    );
    const unsupportedRead = vi.fn(() => count);
    Object.defineProperty(stable.status, 'complete', {get: unsupportedRead});
    const result = addPreparedRecipe(graph, {status: stable.status}, (destinationGraph, props) => {
      const captured = captureWritableStatusFields('recipe', props.status, fields);
      expect(captured.overflow.buffer.graph).toBe(destinationGraph);
      expect(Object.hasOwn(captured, 'requiredCount')).toBe(false);
      return captured;
    });
    expect(result.overflow).toBe(overflow);
    expect(stable.read).toHaveBeenCalledTimes(1);
    expect(unsupportedRead).not.toHaveBeenCalled();
  });
});

it.each([
  ['an added field', {}, 'was added or removed'],
  ['an existing metadata field', {extra: undefined}, 'changed while']
] as const)('period comparison refuses a late scratch destination in %s', (_, metadata, change) => {
  withGraph(graph => {
    const count = createTransientView(graph, 'count', 'uint32', 1);
    const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
    const extra = createTransientView(graph, 'extra', 'uint32', 1);
    const {status, read} = mutateOnRead<CompactStatus & {extra?: typeof extra}, 'count'>(
      'getter',
      {count, overflow, ...metadata},
      'count',
      record => {
        record.extra = extra;
      }
    );
    const parameterValues = getGPUClassBreaksParameterValues(
      {method: 'custom', customEdges: [-1, 0, 1]},
      2
    );
    const colorValues = getGPUColorScaleParameterValues({
      scale: 'threshold',
      domainCount: 3,
      paletteCount: 2
    });
    const props = {
      family: 'quadbin',
      resolution: 0,
      tableCapacity: 1,
      before: {positions: createTransientView(graph, 'before', 'float32x2', 1)},
      after: {positions: createTransientView(graph, 'after', 'float32x2', 1)},
      classBreaksParameters: createTransientView(
        graph,
        'breaks',
        'float32',
        parameterValues.length
      ),
      maximumClassCount: 2,
      methods: ['custom'],
      palette: createTransientView(graph, 'palette', 'uint32', 2),
      colorScaleParameters: createTransientView(graph, 'scale', 'float32', colorValues.length),
      maximumPaletteCount: 2
    } as const;
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const add = vi.spyOn(graph, 'add');
    expect(() => addPeriodComparisonRecipe(graph, {...props, scratch: {before: {status}}})).toThrow(
      `period-comparison scratch.before.status.extra ${change}`
    );
    expect(read).toHaveBeenCalledTimes(1);
    expect(allocate).not.toHaveBeenCalled();
    expect(add).not.toHaveBeenCalled();
  });
});

it('fleet dwell rejects late destinations in both the stop and sparse visit statuses', () => {
  withGraph(graph => {
    const trajectories = {
      kind: 'trajectories',
      positions: createTransientView(graph, 'positions', 'float32x2', 2),
      timestamps: createTransientView(graph, 'times', 'float32', 2),
      trackOffsets: createTransientView(graph, 'track-offsets', 'uint32', 2)
    } as const;
    const zones = {
      kind: 'polygons',
      positions: createTransientView(graph, 'zone-positions', 'float32x2', 4),
      featureOffsets: createTransientView(graph, 'feature-offsets', 'uint32', 2),
      polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', 2),
      ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', 2),
      candidateCapacity: 1
    } as const;
    const parameters = createTransientView(graph, 'parameters', 'float32', 4);
    const visitIds = createTransientView(graph, 'visit-ids', 'uint32', 1);
    const count = createTransientView(graph, 'count', 'uint32', 1);
    const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
    const stops = mutateOnRead<CompactStatus, 'overflow'>(
      'getter',
      {count, overflow},
      'overflow',
      record => {
        record.complete = count;
      }
    );
    const visits = mutateOnRead<CompactStatus, 'overflow'>(
      'proxy',
      {count, overflow},
      'overflow',
      record => {
        record.requiredCount = count;
      }
    );
    expect(() =>
      addFleetDwellRecipe(graph, {
        trajectories,
        zones,
        parameters,
        stopCapacity: 1,
        output: {stops: {status: stops.status}}
      })
    ).toThrow('fleet-dwell output.stops.status.complete was added or removed');
    expect(() =>
      addFleetDwellZoneEventsRecipe(graph, {
        trajectories,
        zones,
        candidateCapacity: 4,
        trackEventCapacity: 4,
        scratch: {visitTable: {ids: visitIds, status: visits.status}}
      })
    ).toThrow(
      'fleet-dwell-zone-events scratch.visitTable.status.requiredCount was added or removed'
    );
    expect(stops.read).toHaveBeenCalledTimes(1);
    expect(visits.read).toHaveBeenCalledTimes(1);
  });
});

it('derives distinct status words for a truncated table and a complete comparison', () => {
  expect(getCardinalityReference([9, 4, 7, 4], 2)).toEqual({
    keys: [4, 7],
    rowCount: [2, 1],
    count: 2,
    overflow: 1,
    requiredCount: 3
  });
  expect(getSingleCellComparisonReference([1], [4, 2])).toEqual({
    count: 1,
    overflow: 0,
    requiredCount: 1,
    delta: 5
  });
});
