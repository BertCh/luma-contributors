// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatChangeDetection,
  GPUSplatDepthVariance,
  GPUSplatFrame,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  getGPUSplatChangeDetectionParameterValues,
  type GPUSplatChangeDetectionProps,
  type GPUSplatDepthVariancePort
} from '@luma-contributors/analysis/splat-analysis';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, expectTypeOf, it, vi} from 'vitest';
import {createSplatChangeAuditProps} from '../analysis-core/kernel-audit/cases-splat-change';
import {createSplatFrameAuditProps} from '../analysis-core/kernel-audit/cases-splat-frame';
import {createKernelAuditContext} from '../analysis-core/kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

it('rejects excess dimensions, mismatched raster ports and writable aliasing at construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let viewIndex = 0;
    const props = createSplatChangeAuditProps(
      (format, length) => createTransientView(graph, `view-${viewIndex++}`, format, length),
      4,
      4
    );
    expect(
      () => new GPUSplatChangeDetection({...props, width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
    ).toThrow('gpu-splat-change-detection width must be an integer in [1, 8192]');
    expect(
      () => new GPUSplatChangeDetection({...props, height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
    ).toThrow('gpu-splat-change-detection height must be an integer in [1, 8192]');
    // 1985 * 2113 = 4,194,305, one past the pixel cap with both axes under 8192.
    expect(() => new GPUSplatChangeDetection({...props, width: 1985, height: 2113})).toThrow(
      'gpu-splat-change-detection width * height must be an integer in [1, 4194304]'
    );
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          before: {
            ...props.before,
            surface: props.before.validity as unknown as GraphDataView<'float32'>
          }
        })
    ).toThrow(/gpu-splat-change-detection before.surface.*float32/);
    const {varianceRaster: _varianceRaster, ...rawAfter} = props.after;
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          after: {
            ...rawAfter,
            variance: createTransientView(graph, 'short', 'float32', 15)
          }
        })
    ).toThrow('gpu-splat-change-detection after.variance must have 16 rows');
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          parameters: createTransientView(graph, 'short-parameters', 'float32', 4)
        })
    ).toThrow('gpu-splat-change-detection parameters must have 5 rows');
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          output: {...props.output, difference: props.before.surface}
        })
    ).toThrow(
      'gpu-splat-change-detection output.difference and before.surface must use distinct buffers'
    );
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          output: {...props.output, difference: props.output.significance}
        })
    ).toThrow(
      'gpu-splat-change-detection output.significance and output.difference must use distinct buffers'
    );
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          after: {...props.after, colors: undefined, colorValidity: undefined}
        })
    ).toThrow(/gpu-splat-change-detection output.colorDifference.*after.colors/);
    const depthMetadata = {
      depthKind: 'z',
      cameraKind: 'orthographic',
      splatDepth: 'center'
    } as const;
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          surfaceKind: 'depth',
          before: {...props.before, ...depthMetadata},
          after: {...props.after, ...depthMetadata}
        })
    ).toThrow(/gpu-splat-change-detection output.status.gainVolume.*elevation/);
    const statusWithOverflow = {...props.output.status, overflow: props.output.status.changedCount};
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          output: {...props.output, status: statusWithOverflow}
        })
    ).toThrow(/gpu-splat-change-detection output.status.overflow is unsupported/);
    for (const field of ['count', 'invalidCount']) {
      const oldStatus = Object.defineProperty({...props.output.status}, field, {
        value: props.output.status.changedCount
      });
      expect(
        () => new GPUSplatChangeDetection({...props, output: {...props.output, status: oldStatus}})
      ).toThrow(`output.status.${field} is unsupported`);
    }
  } finally {
    device.destroy();
  }
});

it('snapshots nested props and bounds the emitted, auditable WGSL graph', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let viewIndex = 0;
    const props = createSplatChangeAuditProps(
      (format, length) => createTransientView(graph, `view-${viewIndex++}`, format, length),
      4,
      4
    );
    const originalBefore = props.before.surface;
    const originalBeforeLoss = props.before.status?.candidateOverflow;
    const originalColorValidity = props.before.colorValidity;
    const originalClass = props.output.changeClass;
    const originalGainCount = props.output.status.gainCount;
    const contributor = new GPUSplatChangeDetection(props);
    props.width = 128;
    props.before.surface = props.after.surface;
    props.before.variance = undefined;
    props.before.colorValidity = undefined;
    if (props.before.status)
      props.before.status.candidateOverflow = props.after.status?.candidateOverflow;
    props.output.changeClass = props.output.validity;
    props.output.status.gainCount = props.output.status.nonfinitePixelCount;
    props.output.status.gainVolume = undefined;

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.get('gpu-splat-change-detection-prepare-before')).toContain('array<f32>');
    expect(kernels.get('gpu-splat-change-detection-prepare-before')).toContain('varianceOffset');
    expect(
      kernels.constantsById.get('gpu-splat-change-detection-compare')?.['INVOCATION_COUNT']
    ).toBe(16);
    expect(kernels.has('gpu-splat-change-detection-gainVolume-publish')).toBe(true);
    const firstLossKernel = kernels.get('gpu-splat-change-detection-candidate-overflow-0');
    expect(firstLossKernel).toContain('loss0[loss0Offset] != 0u');
    expect(firstLossKernel).not.toContain('candidateOverflow[candidateOverflowOffset] != 0u');
    const lastLossKernel = kernels.get('gpu-splat-change-detection-candidate-overflow-4');
    expect(lastLossKernel).toContain('loss1[loss1Offset] != 1u');
    expect(lastLossKernel).toContain('candidateOverflow[candidateOverflowOffset] != 0u');
    const boundViews = nodes.flatMap(
      node =>
        node.resources?.map(resource => ('buffer' in resource ? resource.buffer : undefined)) ?? []
    );
    expect(boundViews).toContain(originalBefore);
    expect(boundViews).toContain(originalBeforeLoss);
    expect(boundViews).toContain(originalColorValidity);
    expect(boundViews).toContain(originalClass);
    expect(boundViews).toContain(originalGainCount);
    for (const kernel of kernels.configurations) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('requires a loss output for supplied loss indicators and validates the auxiliary masks', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let viewIndex = 0;
    const props = createSplatChangeAuditProps(
      (format, length) => createTransientView(graph, `view-${viewIndex++}`, format, length),
      1,
      1
    );
    const output = {
      ...props.output,
      status: {...props.output.status, candidateOverflow: undefined}
    };
    expect(() => new GPUSplatChangeDetection({...props, output})).toThrow(
      'gpu-splat-change-detection output.status.candidateOverflow is required'
    );
    const longFlag = createTransientView(graph, 'long-flag', 'uint32', 2);
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          before: {...props.before, status: {candidateOverflow: longFlag}}
        })
    ).toThrow('gpu-splat-change-detection before.status.candidateOverflow must have 1 rows');
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          before: {...props.before, variance: undefined}
        })
    ).toThrow('gpu-splat-change-detection before.varianceValidity requires before.variance');
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          after: {...props.after, colorValidity: longFlag}
        })
    ).toThrow('gpu-splat-change-detection after.colorValidity must have 1 rows');
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          after: {...props.after, opacity: undefined}
        })
    ).toThrow('gpu-splat-change-detection after.opacityValidity requires after.opacity');
  } finally {
    device.destroy();
  }
});

it('rejects inherited and non-enumerable unsupported status fields before snapshotting', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let viewIndex = 0;
    const props = createSplatChangeAuditProps(
      (format, length) => createTransientView(graph, `view-${viewIndex++}`, format, length),
      1,
      1
    );
    const flag = createTransientView(graph, 'unsupported-flag', 'uint32', 1);
    for (const hiddenStatus of [
      Object.assign(Object.create({complete: flag}), props.output.status),
      Object.defineProperty({...props.output.status}, 'complete', {value: flag})
    ]) {
      expect(
        () =>
          new GPUSplatChangeDetection({
            ...props,
            output: {...props.output, status: hiddenStatus}
          })
      ).toThrow(/gpu-splat-change-detection output.status.complete is unsupported/);
    }
    for (const hiddenStatus of [
      Object.assign(Object.create({unresolvedCount: flag}), props.before.status),
      Object.defineProperty({...props.before.status}, 'unresolvedCount', {value: flag})
    ]) {
      for (const field of [
        'status',
        'surfaceStatus',
        'varianceStatus',
        'opacityStatus',
        'colorStatus'
      ]) {
        expect(
          () =>
            new GPUSplatChangeDetection({
              ...props,
              before: {...props.before, [field]: hiddenStatus}
            })
        ).toThrow(new RegExp(`before\\.${field}.*unresolvedCount is unsupported`));
      }
    }
  } finally {
    device.destroy();
  }
});

it('packs defaults and rejects unrepresentable runtime settings', () => {
  expect(Array.from(getGPUSplatChangeDetectionParameterValues())).toEqual([
    Math.fround(1.96),
    0,
    0,
    Math.fround(0.05),
    0
  ]);
  for (const [settings, name] of [
    [{confidenceMultiplier: 0}, 'confidenceMultiplier'],
    [{confidenceMultiplier: Number.MIN_VALUE}, 'confidenceMultiplier'],
    [{registrationError: Infinity}, 'registrationError'],
    [{minimumLevelOfDetection: -1}, 'minimumLevelOfDetection'],
    [{colorChangeThreshold: NaN}, 'colorChangeThreshold'],
    [{cellArea: -1}, 'cellArea']
  ] as const) {
    expect(() => getGPUSplatChangeDetectionParameterValues(settings)).toThrow(
      `gpu-splat-change-detection ${name} must be a finite number`
    );
  }
});

it('reads a shared status once and keeps its inactive validCount in alias checks', () => {
  const {device, graph, view} = createKernelAuditContext('change-status');
  try {
    const props = createSplatChangeAuditProps(view, 1, 1);
    const loss = view('uint32', 1);
    const staleLoss = view('uint32', 1);
    const tally = view('uint32', 1);
    const readLoss = vi.fn(() => staleLoss).mockReturnValueOnce(loss);
    const readTally = vi.fn(() => tally);
    const surfaceStatus = Object.create(
      Object.defineProperty({}, 'candidateOverflow', {get: readLoss})
    );
    Object.defineProperty(surfaceStatus, 'validCount', {get: readTally});
    const before = {...props.before, surfaceStatus};
    const after = {...props.after, surfaceStatus};
    const nodes = new GPUSplatChangeDetection({...props, before, after}).getCommandNodes(graph);
    expect(readLoss).toHaveBeenCalledTimes(1);
    expect(readTally).toHaveBeenCalledTimes(1);
    const boundViews = nodes.flatMap(
      node =>
        node.resources?.map(resource => ('buffer' in resource ? resource.buffer : undefined)) ?? []
    );
    expect(boundViews.filter(resource => resource === loss)).toHaveLength(2);
    expect(boundViews).not.toContain(staleLoss);
    expect(boundViews).not.toContain(tally);
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          before,
          output: {...props.output, status: {...props.output.status, changedCount: tally}}
        })
    ).toThrow(
      'output.status.changedCount and before.surfaceStatus.validCount must use distinct buffers'
    );
  } finally {
    device.destroy();
  }
});

it('refuses reuse of an upstream ChangeDetection tally or volume as a downstream output', () => {
  const {device, graph, view} = createKernelAuditContext('change-upstream-diagnostics');
  try {
    const first = createSplatChangeAuditProps(view, 1, 1);
    const second = createSplatChangeAuditProps(view, 1, 1);
    graph.add(new GPUSplatChangeDetection({...first, id: 'first-change'}));
    const before = {
      ...second.before,
      surface: first.output.difference,
      validity: first.output.validity,
      surfaceStatus: first.output.status
    };
    const aliases = [
      ['changedCount', 'gainCount'],
      ['lossCount', 'lossCount'],
      ['gainVolume', 'gainVolume'],
      ['lossVolume', 'lossVolume']
    ] as const;
    for (const [outputField, inputField] of aliases) {
      const output = {
        ...second.output,
        status: {...second.output.status, [outputField]: first.output.status[inputField]}
      };
      expect(() => new GPUSplatChangeDetection({...second, before, output})).toThrow(
        `output.status.${outputField} and before.surfaceStatus.${inputField} must use distinct buffers`
      );
    }
  } finally {
    device.destroy();
  }
});

it('requires a variance-bearing producer and declared DSM sampling in the typed epoch', () => {
  const {device, graph, view} = createKernelAuditContext('change-variance');
  try {
    const frame = new GPUSplatFrame({
      ...createSplatFrameAuditProps(
        {view},
        {width: 1, height: 1, tileSize: 1, rowCount: 1, pairCapacity: 1}
      ),
      cameraKind: 'orthographic'
    });
    const varianceOutput = {
      validity: view('uint32', 1),
      status: {candidateOverflow: view('uint32', 1), ambiguousCount: view('uint32', 1)}
    };
    const deviationOnly = new GPUSplatDepthVariance({
      frame: frame.port,
      output: {...varianceOutput, standardDeviation: view('float32', 1)}
    });
    const variance = new GPUSplatDepthVariance({
      frame: frame.port,
      output: {...varianceOutput, variance: view('float32', 1)}
    });
    expect(deviationOnly.port.variance).toBeNull();
    expectTypeOf(deviationOnly.port).not.toExtend<GPUSplatDepthVariancePort>();
    expectTypeOf(variance.port).toEqualTypeOf<GPUSplatDepthVariancePort>();
    type ElevationEpoch = Extract<
      GPUSplatChangeDetectionProps,
      {surfaceKind: 'elevation'}
    >['before'];
    const rawEpoch = {surface: view('float32', 1), validity: view('uint32', 1)};
    const epoch = {...rawEpoch, varianceRaster: variance.port};
    expectTypeOf(epoch).not.toExtend<ElevationEpoch>();
    const matched = {...epoch, splatDepth: 'center' as const};
    expectTypeOf(matched).toExtend<ElevationEpoch>();
    const props = createSplatChangeAuditProps(view, 1, 1);
    const output = {...props.output, colorDifference: undefined, colorChanged: undefined};
    const unavailableEpoch = {
      ...rawEpoch,
      splatDepth: 'center' as const,
      varianceRaster: deviationOnly.port
    };
    const wired = {...props, before: unavailableEpoch, after: unavailableEpoch, output};
    expectTypeOf(wired).not.toExtend<GPUSplatChangeDetectionProps>();
    expect(() => {
      // @ts-expect-error Exercise the unavailable descriptor at the JavaScript boundary.
      new GPUSplatChangeDetection(wired);
    }).toThrow('before.varianceRaster.variance must be given');

    const omitted = {...props, before: rawEpoch, after: rawEpoch, output};
    expect(() => new GPUSplatChangeDetection(omitted)).not.toThrow();
    const explicit = {...omitted, after: {...rawEpoch, varianceRaster: undefined}};
    expect(() => new GPUSplatChangeDetection(explicit)).toThrow(
      'after.varianceRaster.variance must be given'
    );
    const selfDeleting = {
      ...rawEpoch,
      get varianceRaster(): undefined {
        delete this.varianceRaster;
        return undefined;
      }
    };
    expect(() => new GPUSplatChangeDetection({...omitted, before: selfDeleting})).toThrow(
      'before.varianceRaster.variance must be given'
    );
    expect(
      new GPUSplatChangeDetection({...props, before: matched, output}).getCommandNodes(graph).length
    ).toBeGreaterThan(0);
  } finally {
    device.destroy();
  }
});
