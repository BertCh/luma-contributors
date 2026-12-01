// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, expectTypeOf, it, vi} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatChangeDetection,
  GPUSplatDepthVariance,
  getGPUSplatDepthVarianceParameterValues,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
  GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  type GPUSplatChangeDetectionProps,
  type GPUSplatDepthVarianceOutput,
  type GPUSplatDepthVariancePort,
  type GPUSplatDepthVarianceProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeVariance() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const props = {
    frame: {
      cameraKind: 'perspective',
      width: 3,
      height: 2,
      tileSize: 2,
      rowCount: 2,
      cameraParameters: floatView('camera', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      records: floatView('records', 2 * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: integerView('tile-offsets', 3),
      sceneRows: integerView('scene-rows', 2),
      status: {
        count: integerView('pair-count', 1),
        requiredCount: integerView('required-count', 1),
        precisionCullCount: integerView('frame-precision-culls', 1),
        overflow: integerView('frame-overflow', 1)
      }
    },
    parameters: floatView('parameters', GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    output: {
      variance: floatView('variance', 6),
      standardDeviation: floatView('standard-deviation', 6),
      interval: floatView('interval', 6),
      layerCount: integerView('layer-count', 6),
      ambiguity: integerView('ambiguity', 6),
      validity: integerView('validity', 6),
      status: {
        ambiguousCount: integerView('ambiguity-count', 1),
        candidateOverflow: integerView('candidate-overflow', 1)
      }
    }
  } satisfies GPUSplatDepthVarianceProps;
  return {props, graph, floatView, integerView};
}

it('rejects widths, heights, tile edges and walk capacities above the named caps and slice frames', () => {
  const {props} = makeVariance();
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatDepthVariance({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(new RegExp(`^gpu-splat-depth-variance ${axis} must be an integer in \\[1, 8192\\]`));
  }
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-depth-variance frame\.tileSize must be an integer in \[1, 64\]/);
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1
      })
  ).toThrow(/^gpu-splat-depth-variance maximumTileSplats must be an integer in \[1, 65536\]/);
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        frame: {...props.frame, cameraKind: 'slice'}
      })
  ).toThrow(/^gpu-splat-depth-variance frame\.cameraKind must be perspective or orthographic/);
});

it('checks formats, lengths, status writers and output buffers', () => {
  const {props, floatView, integerView} = makeVariance();
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {
          ...props.output,
          interval: props.output.validity as unknown as typeof props.output.interval
        }
      })
  ).toThrow(/^gpu-splat-depth-variance output\.interval.*float32/);
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {...props.output, variance: floatView('short-variance', 5)}
      })
  ).toThrow(/^gpu-splat-depth-variance output\.variance must have 6 rows/);
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        parameters: floatView('short-parameters', 7)
      })
  ).toThrow(/^gpu-splat-depth-variance parameters must have 8 rows/);
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        frame: {...props.frame, tileOffsets: integerView('short-offsets', 2)}
      })
  ).toThrow(/^gpu-splat-depth-variance frame\.tileOffsets must have 3 rows/);
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, ambiguousCount: integerView('long-count', 2)}
        }
      })
  ).toThrow(/^gpu-splat-depth-variance output\.status\.ambiguousCount must have 1 rows/);
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {
          ...props.output,
          status: Object.assign({complete: props.frame.status.count}, props.output.status)
        }
      })
  ).toThrow(
    /^gpu-splat-depth-variance output\.status\.complete is unsupported; accepted fields are ambiguousCount, candidateOverflow/
  );
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {...props.output, variance: props.frame.records}
      })
  ).toThrow(
    /^gpu-splat-depth-variance outputs must not share buffers with inputs: output\.variance conflicts with frame\.records/
  );
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {...props.output, standardDeviation: props.output.variance}
      })
  ).toThrow(
    /^gpu-splat-depth-variance output\.standardDeviation must use a different buffer from output\.variance/
  );
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {validity: props.output.validity, status: props.output.status}
      })
  ).toThrow(/^gpu-splat-depth-variance output must include at least one/);
});

it('rejects unsupported frame loss evidence before snapshotting the status map', () => {
  const {props, integerView} = makeVariance();
  for (const field of ['unresolvedCount', 'complete', 'candidateOverflow'] as const) {
    const evidence = {[field]: integerView(field, 1)};
    for (const status of [
      {...props.frame.status, ...evidence},
      Object.setPrototypeOf({...props.frame.status}, evidence)
    ]) {
      expect(() => new GPUSplatDepthVariance({...props, frame: {...props.frame, status}})).toThrow(
        `gpu-splat-depth-variance frame.status.${field} is unsupported; use frame.status.overflow for capacity and frame.status.precisionCullCount for projection precision`
      );
    }
  }
});

it('reads each caller-owned frame status view once', () => {
  const {props, graph, integerView} = makeVariance();
  const originalOverflow = props.frame.status.overflow;
  const replacementOverflow = integerView('replacement-overflow', 1);
  let overflowReads = 0;
  const status = {
    ...props.frame.status,
    get overflow() {
      overflowReads++;
      return overflowReads === 1 ? originalOverflow : replacementOverflow;
    }
  };
  const producer = new GPUSplatDepthVariance({...props, frame: {...props.frame, status}});
  expect(overflowReads).toBe(1);
  const reset = producer.getCommandNodes(graph).find(node => node.id.endsWith('-reset-overflow'));
  expect(reset?.resources).toEqual(
    expect.arrayContaining([expect.objectContaining({buffer: originalOverflow})])
  );
});

it('captures inactive frame diagnostics once and rejects their alias with an output', () => {
  const {props} = makeVariance();
  let diagnosticReads = 0;
  const status = Object.defineProperty({...props.frame.status}, 'validCount', {
    get() {
      diagnosticReads++;
      return props.output.status.ambiguousCount;
    }
  });
  expect(() => new GPUSplatDepthVariance({...props, frame: {...props.frame, status}})).toThrow(
    'output.ambiguousCount conflicts with frame.status.validCount'
  );
  expect(diagnosticReads).toBe(1);
});

it('rejects non-enumerable and inherited output completeness certificates', () => {
  const {props, integerView} = makeVariance();
  const complete = integerView('stale-complete', 1);
  for (const status of [
    Object.defineProperty({...props.output.status}, 'complete', {value: complete}),
    Object.assign(Object.create({complete}), props.output.status)
  ]) {
    expect(() => new GPUSplatDepthVariance({...props, output: {...props.output, status}})).toThrow(
      /^gpu-splat-depth-variance output\.status\.complete is unsupported; accepted fields are ambiguousCount, candidateOverflow/
    );
  }
});

it('exposes only writable status fields and rejects the old cardinality shape', () => {
  expectTypeOf<keyof GPUSplatDepthVarianceOutput['status']>().toEqualTypeOf<
    'ambiguousCount' | 'candidateOverflow'
  >();
  const {props, integerView} = makeVariance();
  const status = {count: integerView('old-count', 1), ...props.output.status};
  expect(() => new GPUSplatDepthVariance({...props, output: {...props.output, status}})).toThrow(
    'output.status.count is unsupported; accepted fields are ambiguousCount, candidateOverflow'
  );
  const statusWithRequiredCount = {
    ...props.output.status,
    requiredCount: integerView('unsupported-required-count', 1)
  };
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        output: {...props.output, status: statusWithRequiredCount}
      })
  ).toThrow(
    'output.status.requiredCount is unsupported; accepted fields are ambiguousCount, candidateOverflow'
  );
});

it('bounds declared nodes for empty and nonempty walks with shared literal settings', () => {
  for (const pairCapacity of [0, 1]) {
    for (const measureInterval of [false, true]) {
      const {props, graph, integerView, floatView} = makeVariance();
      const {variance, validity, interval, status} = props.output;
      const producer = new GPUSplatDepthVariance({
        ...props,
        frame: {
          ...props.frame,
          width: 1,
          height: 1,
          rowCount: 1,
          records: floatView('one-record', GPU_SPLAT_FRAME_RECORD_STRIDE),
          tileOffsets: integerView('one-tile', 2),
          sceneRows: integerView('pairs', pairCapacity)
        },
        parameters: undefined,
        output: {
          variance: graph.createDataView(variance.buffer, {format: 'float32', length: 1}),
          validity: graph.createDataView(validity.buffer, {format: 'uint32', length: 1}),
          interval: measureInterval
            ? graph.createDataView(interval.buffer, {format: 'float32', length: 1})
            : undefined,
          status
        }
      });
      const nodes = producer.getCommandNodes(graph);
      expect(nodes.length, `pair capacity ${pairCapacity}, interval ${measureInterval}`).toBe(
        producer.estimatedCommandNodeCount
      );
      expect(nodes.filter(node => node.type === 'copy')).toHaveLength(Number(pairCapacity > 0));
    }
  }
});

it('validates depth sampling and exposes immutable metadata for pairing', () => {
  const {props, graph} = makeVariance();
  const scene = {
    positions: createTransientView(graph, 'positions', 'float32x3', 2),
    scales: createTransientView(graph, 'scales', 'float32x3', 2),
    rotations: createTransientView(graph, 'rotations', 'float32x4', 2),
    opacities: createTransientView(graph, 'opacities', 'float32', 2)
  };
  expect(
    () =>
      new GPUSplatDepthVariance({...props, splatDepth: 'ray-maximum', scene: undefined as never})
  ).toThrow("scene must be supplied exactly when splatDepth is 'ray-maximum'");
  expect(
    () =>
      new GPUSplatDepthVariance({
        ...props,
        depthKind: 'range',
        frame: {...props.frame, cameraKind: 'orthographic'}
      })
  ).toThrow("depthKind 'range' requires a perspective frame");
  const producer = new GPUSplatDepthVariance({
    ...props,
    scene,
    splatDepth: 'ray-maximum',
    depthKind: 'range'
  });
  expectTypeOf(producer.port).toEqualTypeOf<GPUSplatDepthVariancePort>();
  expect(producer.port).toMatchObject({
    width: 3,
    height: 2,
    cameraKind: 'perspective',
    depthKind: 'range',
    splatDepth: 'ray-maximum'
  });
  expect(producer.port.variance).toBe(props.output.variance);
  expect(producer.port.validity).toBe(props.output.validity);
  expect(producer.port.cameraParameters).toBe(props.frame.cameraParameters);
  expect(producer.port.status.ambiguousCount).toBe(props.output.status.ambiguousCount);
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  for (const {id, source, constants} of getParsedKernelSources(nodes).configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('refuses a real deviation-only port without confusing it with an omitted band', () => {
  const {props, floatView, integerView} = makeVariance();
  const deviationOnly = new GPUSplatDepthVariance({
    ...props,
    frame: {
      ...props.frame,
      width: 1,
      height: 1,
      cameraKind: 'orthographic',
      tileOffsets: integerView('one-pixel-offsets', 2)
    },
    output: {
      standardDeviation: floatView('deviation-only', 1),
      validity: integerView('deviation-validity', 1),
      status: props.output.status
    }
  });
  const change = {
    width: 1,
    height: 1,
    surfaceKind: 'elevation',
    before: {surface: floatView('before-surface', 1), validity: integerView('before-validity', 1)},
    after: {surface: floatView('after-surface', 1), validity: integerView('after-validity', 1)},
    parameters: floatView('change-parameters', GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH),
    output: {
      difference: floatView('difference', 1),
      levelOfDetection: floatView('detection-level', 1),
      significance: floatView('significance', 1),
      changeClass: integerView('change-class', 1),
      validity: integerView('change-validity', 1),
      status: {
        changedCount: integerView('changed-count', 1),
        nonfinitePixelCount: integerView('nonfinite-pixels', 1),
        gainCount: integerView('gain-count', 1),
        lossCount: integerView('loss-count', 1),
        candidateOverflow: integerView('change-overflow', 1)
      }
    }
  } satisfies GPUSplatChangeDetectionProps;
  const wired = {
    ...change,
    before: {...change.before, splatDepth: 'center' as const, varianceRaster: deviationOnly.port},
    after: {...change.after, splatDepth: 'center' as const, varianceRaster: deviationOnly.port}
  };
  expectTypeOf(wired).not.toExtend<GPUSplatChangeDetectionProps>();
  expect(() => {
    // @ts-expect-error Test the same unavailable descriptor at the JavaScript boundary.
    new GPUSplatChangeDetection(wired);
  }).toThrow(/before\.varianceRaster/);
  expect(() => new GPUSplatChangeDetection(change)).not.toThrow();
  expect(deviationOnly.port.variance).toBeNull();
});

it('checks inactive-view ownership without imposing a storage binding on an empty walk', () => {
  const {props, graph} = makeVariance();
  const emptyPairs = createTransientView(graph, 'empty-pairs', 'uint32', 0);
  const copyOnlyBuffer = graph.createTransientBuffer({
    id: 'inactive-settings',
    byteLength: GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH * Float32Array.BYTES_PER_ELEMENT,
    usage: Buffer.COPY_DST
  });
  const inactiveParameters = graph.createDataView(copyOnlyBuffer, {
    format: 'float32',
    length: GPU_SPLAT_DEPTH_VARIANCE_PARAMETER_LENGTH
  });
  const empty = {...props, frame: {...props.frame, sceneRows: emptyPairs}};
  const local = new GPUSplatDepthVariance({...empty, parameters: inactiveParameters});
  expect(local.getCommandNodes(graph)).toHaveLength(local.estimatedCommandNodeCount);
  const foreign = new GPUSplatDepthVariance({
    ...empty,
    parameters: makeVariance().props.parameters
  });
  expect(() => foreign.getCommandNodes(graph)).toThrow(
    'gpu-splat-depth-variance views must belong to the target graph'
  );
});

it('packs all thresholds in order and validates the float32 domain', () => {
  expect(getGPUSplatDepthVarianceParameterValues()).toEqual(
    new Float32Array([1 / 255, 1 / 255, 0.25, 1 / 255, 0.1, 0.2, 2, 0.5])
  );
  expect(
    getGPUSplatDepthVarianceParameterValues({
      minimumAlpha: 0.125,
      minimumOpacity: 0.25,
      layerGap: 3,
      layerMinimumWeight: 0.5,
      floaterMaximumWeight: 0.3125,
      surfaceMinimumWeight: 0.75,
      maximumStandardDeviation: 7,
      maximumRelativeStandardDeviation: 1.25
    })
  ).toEqual(new Float32Array([0.125, 0.25, 3, 0.5, 0.3125, 0.75, 7, 1.25]));
  for (const name of [
    'minimumAlpha',
    'minimumOpacity',
    'layerMinimumWeight',
    'floaterMaximumWeight',
    'surfaceMinimumWeight'
  ]) {
    expect(() => getGPUSplatDepthVarianceParameterValues({[name]: 1.01})).toThrow(
      new RegExp(`^gpu-splat-depth-variance ${name} must be a finite number in \\[0, 1\\]`)
    );
  }
  for (const name of ['layerGap', 'maximumStandardDeviation', 'maximumRelativeStandardDeviation']) {
    expect(() => getGPUSplatDepthVarianceParameterValues({[name]: -1})).toThrow(
      new RegExp(`^gpu-splat-depth-variance ${name} must be a finite number in \\[0, Infinity\\]`)
    );
    expect(() => getGPUSplatDepthVarianceParameterValues({[name]: Number.MAX_VALUE})).toThrow(
      new RegExp(`^gpu-splat-depth-variance ${name} must be a finite number`)
    );
  }
});

it('snapshots shapes and view identities and audits all declared kernels', () => {
  const baseline = makeVariance();
  const baselineSources = getParsedKernelSources(
    new GPUSplatDepthVariance(baseline.props).getCommandNodes(baseline.graph)
  );
  const {props, graph, floatView, integerView} = makeVariance();
  const producer = new GPUSplatDepthVariance(props);
  const originalRecords = props.frame.records.buffer;
  const originalFrameOverflow = props.frame.status.overflow.buffer;
  const originalCandidateOverflow = props.output.status.candidateOverflow.buffer;
  const originalInterval = props.output.interval.buffer;
  props.maximumTileSplats = 2;
  props.frame.width = 4;
  props.frame.records = floatView('moved-records', 16);
  props.frame.status.overflow = integerView('moved-frame-overflow', 1);
  props.output.status.candidateOverflow = integerView('moved-candidate-overflow', 1);
  props.output.interval = floatView('moved-interval', 6);

  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(9);
  const sources = getParsedKernelSources(nodes);
  expect(sources.configurations.map(({source}) => source)).toEqual(
    baselineSources.configurations.map(({source}) => source)
  );
  expect(sources.get('gpu-splat-depth-variance-composite')).toContain('min(listedCount, 1u)');
  expect(sources.get('gpu-splat-depth-variance-interval-composite')).toContain(
    'readTransparencyLow(index)'
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
  const resources = nodes
    .flatMap(node => node.resources ?? [])
    .map(resource =>
      'buffer' in resource && 'rowByteLength' in resource.buffer
        ? resource.buffer.buffer
        : undefined
    );
  expect(resources).toEqual(
    expect.arrayContaining([
      originalRecords,
      originalFrameOverflow,
      originalCandidateOverflow,
      originalInterval
    ])
  );
  expect(resources).not.toContain(props.frame.records.buffer);
  expect(resources).not.toContain(props.frame.status.overflow.buffer);
  expect(resources).not.toContain(props.output.status.candidateOverflow.buffer);
  expect(resources).not.toContain(props.output.interval.buffer);
});

it('uses one walk for a standard-deviation-only output and keeps WGSL stable across literals', async () => {
  const sourcesByGap: string[][] = [];
  for (const layerGap of [3, 4]) {
    const {props, graph} = makeVariance();
    const {standardDeviation, validity, status} = props.output;
    const producer = new GPUSplatDepthVariance({
      ...props,
      parameters: undefined,
      layerGap,
      output: {standardDeviation, validity, status}
    });
    const nodes = producer.getCommandNodes(graph);
    expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.endsWith('-composite')).map(node => node.id)).toEqual([
      'gpu-splat-depth-variance-composite'
    ]);
    const sources = getParsedKernelSources(nodes);
    const upload = nodes.find(node => node.id === `${producer.id}-settings-upload`);
    if (upload?.type !== 'copy') throw new Error('Expected a copy node for literal settings');
    const {device} = graph;
    const createBuffer = vi.spyOn(device, 'createBuffer');
    const executable = upload.compile({device});
    try {
      expect(createBuffer).toHaveBeenCalledTimes(1);
      const bytes = await createBuffer.mock.results[0].value.readAsync();
      const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
      expect(values).toEqual(getGPUSplatDepthVarianceParameterValues({layerGap}));
    } finally {
      executable.destroy?.();
      createBuffer.mockRestore();
    }
    expect(sources.get('gpu-splat-depth-variance-composite')).toContain(
      'writePrimaryStatistic(index, select(0.0, pixelStandardDeviation, valid));'
    );
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
    sourcesByGap.push(sources.configurations.map(({source}) => source));
  }
  expect(sourcesByGap[0]).toEqual(sourcesByGap[1]);
});
