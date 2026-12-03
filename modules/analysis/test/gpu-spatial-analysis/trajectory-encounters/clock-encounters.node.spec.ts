// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createOutputBuffer} from '../../utils/gpu-contributor-test-utils';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  addClockEncounters,
  type AddClockEncountersProps
} from '../../../src/gpu-spatial-analysis/trajectory-encounters/clock-encounters';

function createProps(context: KernelAuditContext): AddClockEncountersProps {
  return {
    positions: context.view('float32x2', 4, 'positions'),
    timestamps: context.view('float32', 4, 'timestamps'),
    trackOffsets: context.view('uint32', 3, 'track-offsets'),
    clock: context.view('float32', 4, 'clock'),
    distance: context.view('float32', 1, 'distance'),
    bucketCount: 4,
    bounds: [-2, -2, 2, 2],
    cellSize: 4,
    hitCapacity: 32,
    output: {
      pairs: {
        ids: context.view('uint32', 1, 'ids'),
        status: {
          count: context.view('uint32', 1, 'count'),
          overflow: context.view('uint32', 1, 'overflow')
        }
      },
      status: {candidateOverflow: context.view('uint32', 1, 'candidate-overflow')}
    }
  };
}

it('rejects bucketTimes aliasing source timestamps before declaring the recipe', () => {
  const context = createKernelAuditContext('clock-alias');
  try {
    const props = createProps(context);
    props.output.bucketTimes = props.timestamps as NonNullable<typeof props.output.bucketTimes>;
    const before = getAuditResourceCounts(context);
    expect(() => addClockEncounters(context.graph, props)).toThrow(
      /bucketTimes.*timestamps|timestamps.*bucketTimes/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('preflights encounter scratch limits and accepts a corrected retry on the same graph', () => {
  const context = createKernelAuditContext('clock-preflight');
  try {
    const props = createProps(context);
    const before = getAuditResourceCounts(context);
    const hitCapacity = Math.floor(context.device.limits.maxStorageBufferBindingSize / 8) + 1;
    expect(() => addClockEncounters(context.graph, {...props, hitCapacity})).toThrow(/hit pairs/);
    expect(getAuditResourceCounts(context)).toEqual(before);
    const result = addClockEncounters(context.graph, props);
    expect(result.encounters.props.output.pairs.ids).toBe(props.output.pairs.ids);
    expect(result.encounters.props.samples).toBe(result.samples);
  } finally {
    context.device.destroy();
  }
});

it('allows disjoint timestamp and bucket-time subviews of one physical buffer', () => {
  const context = createKernelAuditContext('clock-disjoint');
  const {graph, device} = context;
  const buffer = createOutputBuffer(device, 68);
  try {
    const props = createProps(context);
    const timestamps = importGraphBuffer(graph, 'source-times', buffer, 'float32', 4);
    const bucketStorage = importGraphBuffer(graph, 'bucket-storage', buffer, 'float32', 68);
    const bucketTimes = graph.createDataView(bucketStorage.buffer, {
      format: 'float32',
      byteOffset: 256,
      length: 4
    });
    expect(() =>
      addClockEncounters(graph, {
        ...props,
        timestamps,
        output: {...props.output, bucketTimes: bucketStorage}
      })
    ).toThrow(/bucketTimes.*timestamps|timestamps.*bucketTimes/);
    const result = addClockEncounters(graph, {
      ...props,
      timestamps,
      output: {...props.output, bucketTimes}
    });
    expect(result.bucketTimes).toBe(bucketTimes);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('checks inherited pair status against recipe inputs and reads each getter once', () => {
  const context = createKernelAuditContext('clock-inherited-status');
  try {
    const props = createProps(context);
    const alias = context.graph.createDataView(props.trackOffsets.buffer, {
      format: 'uint32',
      byteOffset: 4,
      length: 1
    });
    let reads = 0;
    Object.setPrototypeOf(props.output.pairs.status, {
      get requiredCount() {
        reads++;
        return alias;
      }
    });
    const before = getAuditResourceCounts(context);
    expect(() => addClockEncounters(context.graph, props)).toThrow(
      /requiredCount.*trackOffsets|trackOffsets.*requiredCount/
    );
    expect(reads).toBe(1);
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('rejects a pair column that would overwrite a caller-provided bucket time', () => {
  const context = createKernelAuditContext('clock-output-overlap');
  try {
    const props = createProps(context);
    const bucketTimes = context.view('float32', 4, 'bucket-times');
    props.output.bucketTimes = bucketTimes;
    props.output.pairs.minimumDistances = context.graph.createDataView(bucketTimes.buffer, {
      format: 'float32',
      length: 1
    });
    const before = getAuditResourceCounts(context);
    expect(() => addClockEncounters(context.graph, props)).toThrow(
      /bucketTimes.*minimumDistances|minimumDistances.*bucketTimes/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('checks the aligned clock and bucket-time bindings of distinct imports in one dispatch', () => {
  const context = createKernelAuditContext('clock-aligned-bindings');
  const {graph, device} = context;
  const buffer = createOutputBuffer(device, 8);
  try {
    const props = createProps(context);
    const clock = importGraphBuffer(graph, 'clock-source', buffer, 'float32', 4);
    const destination = importGraphBuffer(graph, 'clock-destination', buffer, 'float32', 8);
    const bucketTimes = graph.createDataView(destination.buffer, {
      format: 'float32',
      byteOffset: 16,
      length: 4
    });
    const before = getAuditResourceCounts(context);
    expect(() =>
      addClockEncounters(graph, {
        ...props,
        clock,
        output: {...props.output, bucketTimes}
      })
    ).toThrow(/clock.*bucketTimes.*aligned binding/);
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it('rejects clock and bucketTimes on one physical buffer at disjoint aligned offsets', () => {
  const context = createKernelAuditContext('clock-shared-buffer');
  const {graph, device} = context;
  const buffer = createOutputBuffer(device, 68);
  try {
    const props = createProps(context);
    const clock = importGraphBuffer(graph, 'clock-shared', buffer, 'float32', 4);
    const storage = importGraphBuffer(graph, 'clock-shared-storage', buffer, 'float32', 68);
    const bucketTimes = graph.createDataView(storage.buffer, {
      format: 'float32',
      byteOffset: 256,
      length: 4
    });
    const before = getAuditResourceCounts(context);
    // One dispatch binds clock read-only and bucketTimes writable; WebGPU checks whole buffers.
    expect(() =>
      addClockEncounters(graph, {...props, clock, output: {...props.output, bucketTimes}})
    ).toThrow(/output\.bucketTimes.*clock/);
    expect(getAuditResourceCounts(context)).toEqual(before);
    // The graph stays usable for a corrected retry.
    const result = addClockEncounters(graph, {
      ...props,
      output: {...props.output, bucketTimes}
    });
    expect(result.bucketTimes).toBe(bucketTimes);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

it.each([
  'own',
  'inherited'
] as const)('rejects an %s complete on either clock-encounter status object', shape => {
  const context = createKernelAuditContext(`clock-status-complete-${shape}`);
  try {
    const props = createProps(context);
    const complete = context.view('uint32', 1, 'clock-complete');
    const inherit = <Status extends object>(status: Status): Status =>
      shape === 'own' ? {...status, complete} : Object.assign(Object.create({complete}), status);
    const before = getAuditResourceCounts(context);
    expect(() =>
      addClockEncounters(context.graph, {
        ...props,
        output: {
          ...props.output,
          pairs: {...props.output.pairs, status: inherit(props.output.pairs.status)}
        }
      })
    ).toThrow(/output\.pairs\.status\.complete has no writer/);
    expect(() =>
      addClockEncounters(context.graph, {
        ...props,
        output: {...props.output, status: inherit(props.output.status ?? {})}
      })
    ).toThrow(/output\.status\.complete has no writer/);
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    context.device.destroy();
  }
});

it('validates the effective value a Proxy status returns, not its backing descriptor', () => {
  const context = createKernelAuditContext('clock-status-proxy');
  const foreign = createKernelAuditContext('clock-status-foreign');
  try {
    const props = createProps(context);
    const localCount = props.output.pairs.status.count;
    const complete = context.view('uint32', 1, 'clock-proxy-complete');
    let countReads = 0;
    // Backing `count` is a foreign view; the effective read returns the local one.
    const countProxy = new Proxy(
      {...props.output.pairs.status, count: foreign.view('uint32', 1, 'foreign-count')},
      {
        get(target, key, receiver) {
          if (key === 'count') {
            countReads++;
            return localCount;
          }
          return Reflect.get(target, key, receiver);
        }
      }
    );
    expect(() =>
      addClockEncounters(context.graph, {
        ...props,
        id: 'proxy-count',
        output: {...props.output, pairs: {...props.output.pairs, status: countProxy}}
      })
    ).not.toThrow();
    expect(countReads).toBe(1);
    // Backing `complete` is a label; the effective read returns a view, which has no writer.
    let completeReads = 0;
    const completeProxy = new Proxy(
      {...props.output.pairs.status, complete: 'label'},
      {
        get(target, key, receiver) {
          if (key === 'complete') {
            completeReads++;
            return complete;
          }
          return Reflect.get(target, key, receiver);
        }
      }
    );
    expect(() =>
      addClockEncounters(context.graph, {
        ...props,
        id: 'proxy-complete',
        output: {...props.output, pairs: {...props.output.pairs, status: completeProxy}}
      })
    ).toThrow(/output\.pairs\.status\.complete has no writer/);
    expect(completeReads).toBe(1);
  } finally {
    context.device.destroy();
    foreign.device.destroy();
  }
});
