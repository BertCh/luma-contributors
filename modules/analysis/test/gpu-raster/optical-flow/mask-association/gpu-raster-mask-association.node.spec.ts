// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {afterEach, expect, it} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {
  decodeRasterMaskAssociationStatus,
  MAXIMUM_RASTER_MASK_ASSOCIATION_INSTANCE_COUNT
} from '../../../../src/raster-analysis/optical-flow/mask-association/index';
import {
  GPURasterMaskWarp,
  GPURasterMaskWarpOperation,
  type GPURasterMaskWarpProps,
  type RasterMaskWarpOperationProps
} from '../../../../src/raster-analysis/optical-flow/mask-warp/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../../analysis-core/kernel-audit/kernel-audit-context';
import {getGPUCommandNodeKernelSources} from '../../../utils/gpu-contributor-test-utils';
import {
  associateMaskReference,
  closeAssociationScoresFrame,
  crossedMaskFrame,
  LARGE_INSTANCE,
  MISSING_INSTANCE,
  segmentationLabelHandoffFrame,
  splitMaskFrame,
  wideAssociationProductsFrame
} from './raster-mask-association-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(previousInstanceCapacity = 3, currentInstanceCapacity = 2) {
  const context = createKernelAuditContext('mask-association');
  devices.push(context.device);
  const {view} = context;
  const rows = (length: number) => ({
    matchedInstanceIds: view('uint32', length),
    intersectionOverUnion: view('float32', length),
    associationStatus: view('uint32', length)
  });
  const props = {
    id: 'mask-association-test',
    grid: {width: 3, height: 2},
    input: {id: 'previous', format: 'uint32', storage: {kind: 'buffer', values: view('uint32', 6)}},
    flow: {u: view('float32', 6), v: view('float32', 6)},
    visibility: view('uint32', 6),
    inputComplete: view('uint32', 1),
    flowComplete: view('uint32', 1),
    sampling: 'nearest',
    association: {
      previousInstanceCapacity,
      currentInstanceCapacity,
      previousInstanceIds: view('uint32', previousInstanceCapacity),
      currentInstanceIds: view('uint32', currentInstanceCapacity),
      currentInstances: {
        id: 'current',
        format: 'uint32',
        storage: {kind: 'buffer', values: view('uint32', 6)},
        validity: view('uint32', 6)
      },
      currentComplete: view('uint32', 1)
    },
    output: {
      values: view('uint32', 6),
      validity: view('uint32', 6),
      coverage: view('uint32', 6),
      association: {
        previous: rows(previousInstanceCapacity),
        current: rows(currentInstanceCapacity),
        status: {complete: view('uint32', 1), invalidCount: view('uint32', 1)}
      }
    }
  } satisfies GPURasterMaskWarpProps<'uint32'>;
  return {...context, props};
}

it('enumerates crossed IDs on observed pixels with genuine background in both unions', () => {
  const result = associateMaskReference(crossedMaskFrame());
  expect(result.warp.coverage).toEqual([1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 0, 1]);
  expect(result.warp.values).toEqual([
    LARGE_INSTANCE,
    LARGE_INSTANCE,
    7,
    7,
    0,
    LARGE_INSTANCE,
    MISSING_INSTANCE,
    0,
    7,
    LARGE_INSTANCE,
    LARGE_INSTANCE,
    0,
    MISSING_INSTANCE,
    17
  ]);
  // Previous LARGE_INSTANCE is {0,1,5}, current 2 is {0,1,4}. Intersection {0,1}, union {0,1,4,5}.
  // Previous 7 and current 1 both cover {2,3,8}. Pixels 6, 9, 10 and 12 are unobserved jointly.
  expect(result.previous).toEqual({
    matchedInstanceIds: [1, MISSING_INSTANCE, 2, MISSING_INSTANCE],
    intersectionOverUnion: [1, NaN, 0.5, NaN],
    associationStatus: [1, 0, 1, 4]
  });
  expect(result.current).toEqual({
    matchedInstanceIds: [7, LARGE_INSTANCE, MISSING_INSTANCE],
    intersectionOverUnion: [1, 0.5, NaN],
    associationStatus: [1, 1, 0]
  });
  expect([result.complete, result.invalidCount]).toEqual([1, 0]);
  expect(result.warp.complete).toBe(0);
});

it('withholds an equal-IoU split and a nonreciprocal claim while publishing a separate winner', () => {
  const result = associateMaskReference(splitMaskFrame());
  // LARGE_INSTANCE has six pixels. Its candidates score 2/6 and 3/9, an exact tie.
  // Current 5 covers {9,10,11}; it selects previous 17 ({10,11}) over previous 7 ({9}).
  expect(result.previous).toEqual({
    matchedInstanceIds: [MISSING_INSTANCE, 5, MISSING_INSTANCE, MISSING_INSTANCE],
    intersectionOverUnion: [NaN, 2 / 3, NaN, NaN],
    associationStatus: [2, 1, 2, 4]
  });
  expect(result.current).toEqual({
    matchedInstanceIds: [MISSING_INSTANCE, MISSING_INSTANCE, 17],
    intersectionOverUnion: [NaN, NaN, 2 / 3],
    associationStatus: [2, 2, 1]
  });
  expect([result.complete, result.invalidCount]).toEqual([1, 0]);
  expect([0, 1, 2, 3, 4, 5].map(decodeRasterMaskAssociationStatus)).toEqual([
    'unmatched',
    'matched',
    'ambiguous',
    'unavailable',
    'unused',
    undefined
  ]);
});

it('preserves recipe root zero and observed background with separate per-frame coverage', () => {
  const frame = segmentationLabelHandoffFrame();
  expect(Array.from(frame.source)).toEqual([1, 1, 0, 3, 1, 0]);
  expect(Array.from(frame.current)).toEqual([5, 0, 5, 1, 5, 5]);
  expect(Array.from(frame.previousInstanceIds)).toEqual([1, 3, MISSING_INSTANCE]);
  expect(Array.from(frame.currentInstanceIds)).toEqual([1, 5, MISSING_INSTANCE]);

  const result = associateMaskReference(frame);
  // Only pixels 0–3 are jointly observed. Previous root 0 is {0, 1}, current root 4
  // is {0, 2}, and observed background at 1 and 2 remains in their union.
  expect(result.warp.coverage).toEqual([1, 1, 1, 1, 0, 1]);
  expect(result.previous).toEqual({
    matchedInstanceIds: [5, 1, MISSING_INSTANCE],
    intersectionOverUnion: [1 / 3, 1, NaN],
    associationStatus: [1, 1, 4]
  });
  expect(result.current).toEqual({
    matchedInstanceIds: [3, 1, MISSING_INSTANCE],
    intersectionOverUnion: [1, 1 / 3, NaN],
    associationStatus: [1, 1, 4]
  });
  expect([result.complete, result.invalidCount]).toEqual([1, 0]);

  const unconvertedDictionary = associateMaskReference({
    ...frame,
    previousInstanceIds: Uint32Array.of(0, 2, MISSING_INSTANCE)
  });
  expect([unconvertedDictionary.complete, unconvertedDictionary.invalidCount]).toEqual([0, 1]);
});

it('chooses the larger ratio when its published float32 score cannot distinguish it', () => {
  const intersection = 65536;
  const lower = intersection / (3 * intersection + 1);
  const higher = (intersection + 1) / (3 * intersection + 4);
  expect(higher).toBeGreaterThan(lower);
  expect(Math.fround(lower)).toBe(Math.fround(higher));
  const result = associateMaskReference(closeAssociationScoresFrame());
  expect(result.previous.matchedInstanceIds).toEqual([31]);
  expect(result.previous.intersectionOverUnion).toEqual([higher]);
  expect(result.current.associationStatus).toEqual([2, 1]);
});

it('requires the high product word to choose the larger piece of an unequal split', () => {
  const smallerProduct = 65537;
  const largerProduct = 65536 * 65537;
  expect(largerProduct).toBeGreaterThan(smallerProduct);
  expect(largerProduct % 2 ** 32).toBeLessThan(smallerProduct);
  const result = associateMaskReference(wideAssociationProductsFrame());
  expect(result.previous.matchedInstanceIds).toEqual([31]);
  expect(result.previous.intersectionOverUnion).toEqual([65536 / 65537]);
  expect(result.current.matchedInstanceIds).toEqual([MISSING_INSTANCE, 101]);
  expect(result.current.associationStatus).toEqual([2, 1]);
});

it('counts invalid dictionary rows or undeclared jointly observed pixels and withholds the result', () => {
  const frame = crossedMaskFrame();
  const current = frame.current.slice();
  current[0] = 31;
  current[4] = 31;
  current[6] = 31; // Occluded, so it cannot be counted.
  const unknown = associateMaskReference({...frame, current});
  expect([unknown.complete, unknown.invalidCount]).toEqual([0, 2]);
  expect(unknown.previous.associationStatus).toEqual([3, 3, 3, 3]);
  const malformed = associateMaskReference({
    ...frame,
    current,
    previousInstanceIds: Uint32Array.of(0, MISSING_INSTANCE, 7, 17),
    currentInstanceIds: Uint32Array.of(1, 1, 5)
  });
  expect([malformed.complete, malformed.invalidCount]).toEqual([0, 4]);
  const idsAfterPadding = associateMaskReference({
    ...frame,
    previousInstanceIds: Uint32Array.of(7, MISSING_INSTANCE, 8, 9)
  });
  expect([idsAfterPadding.complete, idsAfterPadding.invalidCount]).toEqual([0, 2]);
  const failedCertificate = associateMaskReference({...frame, current, currentComplete: 2});
  expect([failedCertificate.complete, failedCertificate.invalidCount]).toEqual([0, 0]);
  expect(failedCertificate.warp).toEqual(associateMaskReference(frame).warp);
});

it('requires uint32 association, paired maps, bounded capacities and supported band metadata', () => {
  const {props, view} = fixture();
  const {association, output} = props;
  const reject = (override: Partial<GPURasterMaskWarpProps>, diagnostic: RegExp) =>
    expect(() => new GPURasterMaskWarp({...props, ...override})).toThrow(diagnostic);
  reject({association: undefined}, /^mask-association-test association and output\.association/);
  reject(
    {output: {...output, association: undefined}},
    /^mask-association-test association and output\.association/
  );
  reject(
    {
      input: {
        ...props.input,
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', 6)}
      },
      output: {...output, values: view('float32', 6)}
    },
    /^mask-association-test association requires uint32 instance input/
  );
  reject({association: null as never}, /^mask-association-test association must supply/);
  reject(
    {output: {...output, association: null as never}},
    /^mask-association-test output\.association must supply/
  );
  reject(
    {
      association: {...association, previousInstanceCapacity: 0}
    },
    /^mask-association-test association\.previousInstanceCapacity.*1.*256/
  );
  reject(
    {
      association: {
        ...association,
        currentInstanceCapacity: MAXIMUM_RASTER_MASK_ASSOCIATION_INSTANCE_COUNT + 1
      }
    },
    /^mask-association-test association\.currentInstanceCapacity.*1.*256/
  );
  reject(
    {
      association: {...association, currentInstances: undefined as never}
    },
    /^mask-association-test association\.currentInstances must supply a uint32 raster band/
  );
  reject(
    {
      association: {
        ...association,
        currentInstances: {...association.currentInstances, format: 'float32' as never}
      }
    },
    /^mask-association-test association\.currentInstances must use uint32 buffer storage/
  );
  reject(
    {
      association: {
        ...association,
        currentInstances: {...association.currentInstances, noDataValue: 0}
      }
    },
    /^mask-association-test association\.currentInstances\.noDataValue must be undefined or 0xffffffff/
  );
  reject(
    {
      association: {...association, currentInstances: {...association.currentInstances, scale: 2}}
    },
    /^mask-association-test association\.currentInstances\.scale and offset must be identity/
  );
});

it('validates every association port and refuses aliases with warp or association inputs and outputs', () => {
  const {props, view, graph} = fixture();
  const {association, output} = props;
  const associationOutput = output.association;
  const reject = (override: Partial<GPURasterMaskWarpProps>, diagnostic: RegExp) =>
    expect(() => new GPURasterMaskWarp({...props, ...override})).toThrow(diagnostic);
  const rejectOutputs = (override: Partial<typeof associationOutput>, diagnostic: RegExp) =>
    reject({output: {...output, association: {...associationOutput, ...override}}}, diagnostic);
  const copyOnly = graph.createDataView(
    graph.createTransientBuffer({id: 'copy-only', byteLength: 8, usage: Buffer.COPY_DST}),
    {format: 'uint32', length: 2}
  );
  reject(
    {association: {...association, currentInstanceIds: copyOnly}},
    /^mask-association-test association\.currentInstanceIds buffer usage must include Buffer\.STORAGE/
  );
  reject(
    {association: {...association, previousInstanceIds: view('uint32', 1)}},
    /^mask-association-test association\.previousInstanceIds must have 3 rows/
  );
  reject(
    {
      association: {
        ...association,
        currentInstances: {
          ...association.currentInstances,
          storage: {kind: 'buffer', values: view('uint32', 5)}
        }
      }
    },
    /^mask-association-test association\.currentInstances\.storage\.values must have 6 rows/
  );
  reject(
    {
      association: {
        ...association,
        currentInstances: {
          ...association.currentInstances,
          validity: view('float32', 6) as never
        }
      }
    },
    /^mask-association-test association\.currentInstances\.validity.*packed.*uint32/
  );
  reject(
    {association: {...association, currentComplete: view('uint32', 2)}},
    /^mask-association-test association\.currentComplete must have 1 rows/
  );
  rejectOutputs(
    {previous: null as never},
    /^mask-association-test output\.association\.previous must supply/
  );
  rejectOutputs(
    {status: null as never},
    /^mask-association-test output\.association\.status must supply/
  );
  rejectOutputs(
    {
      status: {
        ...associationOutput.status,
        overflow: view('uint32', 1)
      } as typeof associationOutput.status
    },
    /^mask-association-test output\.association\.status\.overflow has no writer/
  );
  rejectOutputs(
    {status: {...associationOutput.status, complete: undefined as never}},
    /^mask-association-test output\.association\.status\.complete must be one packed view/
  );
  rejectOutputs(
    {status: {...associationOutput.status, invalidCount: view('uint32', 2)}},
    /^mask-association-test output\.association\.status\.invalidCount must have 1 rows/
  );
  rejectOutputs(
    {previous: {...associationOutput.previous, matchedInstanceIds: view('uint32', 2)}},
    /^mask-association-test output\.association\.previous\.matchedInstanceIds must have 3 rows/
  );
  rejectOutputs(
    {current: {...associationOutput.current, intersectionOverUnion: view('uint32', 2) as never}},
    /^mask-association-test output\.association\.current\.intersectionOverUnion.*packed.*float32/
  );
  rejectOutputs(
    {current: {...associationOutput.current, associationStatus: view('uint32', 1)}},
    /^mask-association-test output\.association\.current\.associationStatus must have 2 rows/
  );
  rejectOutputs(
    {current: {...associationOutput.current, matchedInstanceIds: association.currentInstanceIds}},
    /^mask-association-test outputs must not share buffers with inputs: output\.association\.current\.matchedInstanceIds conflicts with association\.currentInstanceIds/
  );
  rejectOutputs(
    {
      current: {
        ...associationOutput.current,
        associationStatus: associationOutput.current.matchedInstanceIds
      }
    },
    /^mask-association-test.*output\.association\.current.*ranges must not overlap/
  );
  reject(
    {
      association: {
        ...association,
        currentInstances: {
          ...association.currentInstances,
          storage: {kind: 'buffer', values: output.values}
        }
      }
    },
    /^mask-association-test outputs must not share buffers with inputs: output\.values conflicts with association\.currentInstances\.storage\.values/
  );
});

it('snapshots association inputs and outputs and declares bounded, offset-aware stages', () => {
  const {props, graph, view} = fixture();
  const original = props.output.association.current.matchedInstanceIds;
  const originalValidity = props.association.currentInstances.validity;
  const producer = new GPURasterMaskWarp(props);
  props.association.currentInstanceCapacity = 999;
  props.association.currentInstances.validity = view('uint32', 1);
  props.output.association.current.matchedInstanceIds = view('uint32', 1);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(9);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(
    nodes.find(node => node.id.endsWith('association-publish-current'))?.resources
  ).toContainEqual({buffer: original, usage: 'storage-read-write'});
  expect(nodes.find(node => node.id.endsWith('association-accumulate'))?.resources).toContainEqual({
    buffer: originalValidity,
    usage: 'storage-read'
  });
  const prefix = `${producer.id}-association-`;
  const associationKernels = getGPUCommandNodeKernelSources(nodes).filter(kernel =>
    kernel.id.startsWith(prefix)
  );
  expect(associationKernels.map(kernel => kernel.id.slice(prefix.length))).toEqual([
    'clear',
    'validate',
    'accumulate',
    'select',
    'publish-previous',
    'publish-current',
    'status'
  ]);
  const accumulation = associationKernels.find(kernel => kernel.id.endsWith('-accumulate'));
  expect(accumulation?.constants).toMatchObject({
    PREVIOUS_INSTANCE_CAPACITY: 3,
    CURRENT_INSTANCE_CAPACITY: 2,
    INVOCATION_COUNT: 6
  });
  expect(accumulation?.source).toContain(
    'atomicAdd(&tallies[intersectionAddress(previousRow, currentRow)], 1u)'
  );
  expect(associationKernels.find(kernel => kernel.id.endsWith('-select'))?.source).toContain(
    'multiplyUint32Wide(intersection, bestUnion)'
  );
  for (const {source} of associationKernels) {
    expect(new WgslParser().parse(source).length).toBeGreaterThan(0);
    expect(source.match(/@binding\(/g)?.length).toBeLessThanOrEqual(7);
  }
});

it('allows adjacent output words across dispatches and rejects overlap within or across dispatches', () => {
  const {props, graph, buffer} = fixture(1, 1);
  const shared = buffer(12);
  const first = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 0});
  const second = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 4});
  const third = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 8});
  const {output} = props;
  const association = {
    ...output.association,
    previous: {...output.association.previous, matchedInstanceIds: first},
    current: {...output.association.current, matchedInstanceIds: second}
  };
  expect(() =>
    graph.add(new GPURasterMaskWarp({...props, output: {...output, association}}))
  ).not.toThrow();
  expect(
    () =>
      new GPURasterMaskWarp({
        ...props,
        output: {
          ...output,
          association: {
            ...association,
            current: {...association.current, matchedInstanceIds: first}
          }
        }
      })
  ).toThrow(
    /^mask-association-test.*previous\.matchedInstanceIds.*current\.matchedInstanceIds.*logical byte ranges must not overlap/
  );
  expect(
    () =>
      new GPURasterMaskWarp({
        ...props,
        output: {
          ...output,
          association: {
            ...association,
            previous: {...association.previous, associationStatus: third}
          }
        }
      })
  ).toThrow(
    /^mask-association-test.*previous\.matchedInstanceIds.*previous\.associationStatus.*aligned binding byte ranges must not overlap/
  );
});

it('refuses a six-binding device before registering warp or association scratch', () => {
  const context = fixture();
  const {device, graph, props, view} = context;
  const limits = device.limits;
  const producer = new GPURasterMaskWarp({
    ...props,
    association: {
      ...props.association,
      currentInstances: {...props.association.currentInstances, validity: undefined}
    },
    output: {...props.output, status: {complete: view('uint32', 1)}}
  });
  const before = getAuditResourceCounts(context);
  Object.defineProperty(device, 'limits', {value: {...limits, maxStorageBuffersPerShaderStage: 6}});
  try {
    expect(() => graph.add(producer)).toThrow(
      /^mask-association-test association storage bindings per shader stage must be at most 6/
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
  } finally {
    Object.defineProperty(device, 'limits', {value: limits});
  }
  expect(() => graph.add(producer)).not.toThrow();
});

it('preflights named association capacities and required graph value names', () => {
  const props = {
    id: 'named-association',
    grid: {width: 2, height: 1},
    sampling: 'nearest',
    input: {format: 'uint32', values: 'source'},
    flow: {u: 'horizontal', v: 'vertical'},
    visibility: 'visible',
    association: {
      previousInstanceCapacity: 2,
      currentInstanceCapacity: 1,
      previousInstanceIds: 'previousIds',
      currentInstanceIds: 'currentIds',
      currentInstances: {values: 'currentValues', validity: 'currentValidity'}
    },
    output: {
      values: 'warped',
      validity: 'validity',
      coverage: 'coverage',
      association: {
        previous: {
          matchedInstanceIds: 'previousMatches',
          intersectionOverUnion: 'previousScores',
          associationStatus: 'previousStatus'
        },
        current: {
          matchedInstanceIds: 'currentMatches',
          intersectionOverUnion: 'currentScores',
          associationStatus: 'currentStatus'
        },
        status: {complete: 'associationComplete', invalidCount: 'invalidCount'}
      }
    }
  } satisfies RasterMaskWarpOperationProps;
  const operation = new GPURasterMaskWarpOperation(props);
  expect(operation.getOutput('output.association.previous.intersectionOverUnion')).toEqual({
    value: 'previousScores',
    format: 'float32',
    length: 2
  });
  expect(operation.getOutput('output.association.current.associationStatus')).toEqual({
    value: 'currentStatus',
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPURasterMaskWarpOperation({
        ...props,
        association: {...props.association, currentInstanceCapacity: 0}
      })
  ).toThrow(/^named-association association\.currentInstanceCapacity.*1.*256/);
  expect(
    () =>
      new GPURasterMaskWarpOperation({
        ...props,
        association: {...props.association, previousInstanceIds: ''}
      })
  ).toThrow(/^named-association.*association\.previousInstanceIds.*non-empty/);
});
