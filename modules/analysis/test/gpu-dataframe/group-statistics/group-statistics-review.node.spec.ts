// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {GPUGroupStatistics} from '../../../src/dataframe-analysis/group-statistics/gpu-group-statistics';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {getLinearOrderStatistic} from '../order-statistic-oracle';
import {computeColumnStatistics} from './group-statistics-oracle';

it('B4 group reference wraps published words once and retains wide loss evidence', () => {
  const result = computeColumnStatistics(new Array(4).fill(2 ** 61), {
    variance: 'population',
    fractions: [],
    sumScale: 1
  });
  // 4*2^61=2^63: signed int64 publication is -2^63; the wide total proves numeric loss.
  expect(result.fixedPointSum).toBe(-9223372036854775808n);
  expect(result.wideSum).toBe(9223372036854775808n);
  expect(result.sumOverflow).toBe(true);
});

it('B4 group reference computes float reductions from exact f32 units through cancellation', () => {
  const result = computeColumnStatistics([2 ** 56, 3, -(2 ** 56)], {
    variance: 'population',
    fractions: [],
    sumScale: 1
  });
  // Opposite exact powers cancel; 3 remains, and dividing by three gives 1.
  expect(result.sum).toBe(3);
  expect(result.mean).toBe(1);
  expect(result.fixedPointSum).toBe(3n);
  expect(result.sumOverflow).toBe(false);
});

it('reads the exact grouped percentile endpoints beyond float32 integer precision', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = <Format extends 'uint32' | 'float32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    const probabilities = Float32Array.of(0, 0.25, 1, NaN, -0.5, 1.5);
    const quantiles = view('quantiles', 'float32', 3 * probabilities.length);
    const fractions = view('probabilities', 'float32', probabilities.length);
    const nodes = new GPUGroupStatistics({
      keys: view('keys', 'uint32', 8),
      probabilities: fractions,
      columns: [
        {
          values: view('values', 'float32', 8),
          statistics: ['percentiles'],
          output: {quantiles}
        }
      ],
      output: {
        keys: view('output-keys', 'uint32', 3),
        rowCount: view('counts', 'uint32', 3),
        status: {count: view('count', 'uint32', 1), overflow: view('overflow', 'uint32', 1)}
      }
    }).getCommandNodes(graph);
    const kernel = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.id.endsWith('-percentiles'))
    )[0];
    const largeCount = 2 ** 24 + 2;
    const output = new Float32Array(quantiles.length);
    const buffers: Record<string, Float32Array | Uint32Array> = {
      finiteCounts: Uint32Array.of(largeCount, 3, 0),
      offsets: Uint32Array.of(0, largeCount, largeCount + 3),
      // Synthetic sorted sample: 2^24 + 1 zeros and a final 1, followed by [-2, 0, 5].
      sortedKeys: Uint32Array.of(0x80000000, 0xbf800000, 0x3fffffff, 0x80000000, 0xc0a00000),
      fractions: probabilities,
      percentilesOut: output
    };
    const bindings = Object.fromEntries(
      new WgslReflect(kernel.source).storage.map(binding => [
        binding.binding,
        buffers[binding.name]
      ])
    );
    // Inline the launch uniforms for the interpreter and replace the storage lookup with
    // a compressed array that leaves every production index calculation intact.
    const source =
      kernel.source
        .replace(/^\s*_ = [^;]+;$/gm, '')
        .replace(/groupParameters\[\d+\]\[\d+\]/g, '0u')
        .replace('groupParameters[0].x', `${quantiles.length}u`)
        .replace(/groupParameters\[0\]\.[yz]/g, '1u')
        .replace('@workgroup_size(256)', '@workgroup_size(256, 1, 1)')
        .replace(/sortedKeys\[([^\]]+)\]/g, 'readSyntheticKey($1)') +
      `
fn readSyntheticKey(address: u32) -> u32 {
  return sortedKeys[address - min(address, ${largeCount - 2}u)];
}`;
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', 1, {0: bindings});
    expect(Array.from(output.subarray(0, 6))).toEqual([0, 0, 1, NaN, NaN, NaN]);
    // The CPU reference must agree on the same compressed sample (2^24 + 1 zeros, then 1).
    const largeSample = new Proxy([] as number[], {
      get: (target, property) => {
        if (property === 'length') return largeCount;
        if (typeof property === 'string' && /^\d+$/.test(property)) {
          return Number(property) === largeCount - 1 ? 1 : 0;
        }
        return Reflect.get(target, property);
      }
    });
    expect(
      Array.from(probabilities, probability => getLinearOrderStatistic(largeSample, probability))
    ).toEqual([0, 0, 1, NaN, NaN, NaN]);
    expect(Array.from(output.subarray(6, 12))).toEqual([-2, -1, 5, NaN, NaN, NaN]);
    expect(Array.from(output.subarray(12))).toEqual(Array(6).fill(NaN));
  } finally {
    device.destroy();
  }
});

it('rejects a stale column output name instead of leaving its buffer unwritten', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const view = <Format extends 'uint32' | 'uint32x2' | 'float32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, name, format, length);
    let propsIndex = 0;
    const getProps = (output: Record<string, unknown>) => {
      const suffix = String(propsIndex++);
      return {
        id: 'stale-sum',
        keys: view(`keys-${suffix}`, 'uint32', 4),
        columns: [
          {
            values: view(`values-${suffix}`, 'float32', 4),
            statistics: ['sum' as const],
            output
          }
        ],
        output: {
          keys: view(`output-keys-${suffix}`, 'uint32', 2),
          rowCount: view(`counts-${suffix}`, 'uint32', 2),
          status: {
            count: view(`count-${suffix}`, 'uint32', 1),
            overflow: view(`overflow-${suffix}`, 'uint32', 1)
          }
        }
      };
    };
    const fixedPointSum = view('fixed-point-sum', 'uint32x2', 2);
    expect(
      () =>
        new GPUGroupStatistics(
          getProps({fixedPointSum, sumValues: view('sum-values', 'float32', 2)}) as never
        )
    ).toThrow(/stale-sum columns\[0\]\.output\.sumValues has no writer/);
    expect(
      () =>
        new GPUGroupStatistics(
          getProps({fixedPointSum, sum: view('sum', 'float32', 2), sumValue: undefined}) as never
        )
    ).not.toThrow();
    const status = {
      count: view('table-count', 'uint32', 1),
      complete: view('complete', 'uint32', 1)
    };
    expect(
      () =>
        new GPUGroupStatistics(
          (() => {
            const props = getProps({fixedPointSum});
            return {...props, output: {...props.output, status}};
          })() as never
        )
    ).toThrow(/stale-sum output\.status\.complete has no writer/);
    // A getter is read once: the object validated is the object captured.
    const changingProps = getProps({fixedPointSum});
    const supportedStatus = changingProps.output.status;
    let statusReads = 0;
    const changingOutput = {
      keys: changingProps.output.keys,
      rowCount: changingProps.output.rowCount,
      get status() {
        statusReads++;
        return statusReads === 1
          ? {...supportedStatus, complete: view('late-complete', 'uint32', 1)}
          : supportedStatus;
      }
    };
    expect(
      () => new GPUGroupStatistics({...changingProps, output: changingOutput} as never)
    ).toThrow(/stale-sum output\.status\.complete has no writer/);
    expect(statusReads).toBe(1);
    const lateColumnProps = getProps({fixedPointSum});
    let columnOutputReads = 0;
    const lateColumn = {
      values: lateColumnProps.columns[0].values,
      statistics: lateColumnProps.columns[0].statistics,
      get output() {
        columnOutputReads++;
        return columnOutputReads === 1
          ? {fixedPointSum, sumValues: view('late-sum-values', 'float32', 2)}
          : {fixedPointSum};
      }
    };
    expect(
      () => new GPUGroupStatistics({...lateColumnProps, columns: [lateColumn]} as never)
    ).toThrow(/stale-sum columns\[0\]\.output\.sumValues has no writer/);
    expect(columnOutputReads).toBe(1);
  } finally {
    device.destroy();
  }
});

it('captures shared and self-mutating caller records once and requires one-row status scalars', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let viewIndex = 0;
    const view = <Format extends 'uint32' | 'float32'>(format: Format, length: number) =>
      createTransientView(graph, `round-three-${viewIndex++}`, format, length);
    const getTable = () => ({
      keys: view('uint32', 2),
      rowCount: view('uint32', 2),
      status: {count: view('uint32', 1), overflow: view('uint32', 1)}
    });
    const getProps = (
      columns: readonly unknown[],
      output: Record<string, unknown> = getTable()
    ) => ({id: 'round-three', keys: view('uint32', 4), columns, output});

    // A supported getter that adds an unsupported destination while it is captured.
    const extraView = view('uint32', 1);
    const supportedCount = view('uint32', 1);
    const mutatingStatus: Record<string, unknown> = {
      get count() {
        mutatingStatus['complete'] = extraView;
        return supportedCount;
      },
      overflow: view('uint32', 1)
    };
    expect(
      () =>
        new GPUGroupStatistics(
          getProps(
            [
              {
                values: view('float32', 4),
                statistics: ['count'],
                output: {validCount: view('uint32', 2)}
              }
            ],
            {...getTable(), status: mutatingStatus}
          ) as never
        )
    ).toThrow(/round-three output\.status\.complete was added or removed/);

    // One output object shared by two columns: its getter is read once, so both columns
    // see the same destination and the overlap check rejects it.
    let meanReads = 0;
    const firstMean = view('float32', 2);
    const secondMean = view('float32', 2);
    const sharedOutput = {
      get mean() {
        meanReads++;
        return meanReads === 1 ? firstMean : secondMean;
      }
    };
    expect(
      () =>
        new GPUGroupStatistics(
          getProps([
            {values: view('float32', 4), statistics: ['mean'], output: sharedOutput},
            {values: view('float32', 4), statistics: ['mean'], output: sharedOutput}
          ]) as never
        )
    ).toThrow();
    expect(meanReads).toBe(1);

    // Status scalars are exactly one row, and count and overflow are required.
    const column = () => ({
      values: view('float32', 4),
      statistics: ['count'],
      output: {validCount: view('uint32', 2)}
    });
    for (const name of ['count', 'overflow', 'requiredCount'] as const) {
      const table = getTable();
      expect(
        () =>
          new GPUGroupStatistics(
            getProps([column()], {
              ...table,
              status: {...table.status, [name]: view('uint32', 2)}
            }) as never
          )
      ).toThrow(new RegExp(`output\\.status\\.${name} must contain exactly one uint32 row`));
    }
    expect(
      () => new GPUGroupStatistics(getProps([column()], {...getTable(), status: {}}) as never)
    ).toThrow(/output\.status\.count is required/);
  } finally {
    device.destroy();
  }
});
