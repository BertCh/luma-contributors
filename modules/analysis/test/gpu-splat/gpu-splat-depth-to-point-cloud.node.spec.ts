// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatDepthToPointCloud,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  type GPUSplatDepthToPointCloudProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeFixture(width = 3, height = 2) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const pixelCount = width * height;
  let serial = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `unproject-view-${++serial}`, format, length);
  }
  const props = {
    width,
    height,
    stride: 1,
    cameraKind: 'perspective',
    depthKind: 'z',
    cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    depth: view('float32', pixelCount),
    validity: view('uint32', pixelCount),
    normals: view('float32x3', pixelCount),
    normalSpace: 'camera',
    colors: view('float32x4', pixelCount),
    output: {
      positions: view('float32x3', pixelCount),
      validity: view('uint32', pixelCount),
      normals: view('float32x3', pixelCount),
      colors: view('float32x4', pixelCount),
      status: {invalidDepthCount: view('uint32', 1)}
    }
  } satisfies GPUSplatDepthToPointCloudProps;
  function compact(capacity: number) {
    return {
      ...props,
      compact: true,
      output: {
        positions: view('float32x3', capacity),
        ids: view('uint32', capacity),
        normals: view('float32x3', capacity),
        colors: view('float32x4', capacity),
        status: {
          invalidDepthCount: view('uint32', 1),
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    } satisfies GPUSplatDepthToPointCloudProps;
  }
  return {device, graph, view, props, compact};
}

it('rejects hidden or inherited completeness certificates on a zero-capacity compact result', () => {
  const {device, view, compact} = makeFixture(1, 1);
  try {
    const props = compact(0);
    const complete = view('uint32', 1);
    const hidden = Object.defineProperty({...props.output.status}, 'complete', {value: complete});
    const inherited = Object.setPrototypeOf(
      {...props.output.status},
      {
        get complete() {
          return complete;
        }
      }
    );
    for (const [kind, status] of [
      ['hidden', hidden],
      ['inherited', inherited]
    ] as const) {
      expect(
        () => new GPUSplatDepthToPointCloud({...props, output: {...props.output, status}}),
        kind
      ).toThrow(/^gpu-splat-depth-to-point-cloud output.status.complete is unsupported/);
    }
  } finally {
    device.destroy();
  }
});

it('accepts adjacent status words with separate writers and rejects co-bound ranges', () => {
  const {device, graph, view, compact} = makeFixture(1, 1);
  try {
    const props = compact(1);
    const storage = view('uint32', 2).buffer;
    const invalidDepthCount = graph.createDataView(storage, {format: 'uint32', length: 1});
    const count = graph.createDataView(storage, {format: 'uint32', length: 1, byteOffset: 4});
    const status = {...props.output.status, invalidDepthCount, count};
    const configuration = {
      ...props,
      normals: undefined,
      colors: undefined,
      output: {...props.output, normals: undefined, colors: undefined, status}
    };
    expect(
      () => graph.add(new GPUSplatDepthToPointCloud(configuration)),
      'separate writers'
    ).not.toThrow();
    for (const [statusPorts, message] of [
      [{...status, invalidDepthCount: count}, /logical byte ranges must not overlap/],
      [
        {...props.output.status, count, requiredCount: invalidDepthCount},
        /aligned binding byte ranges must not overlap/
      ]
    ] as const) {
      expect(
        () =>
          new GPUSplatDepthToPointCloud({
            ...configuration,
            output: {...configuration.output, status: statusPorts}
          })
      ).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('rejects unsupported shapes, projections, context and capacities at construction', () => {
  const {device, props, compact} = makeFixture();
  try {
    for (const property of ['width', 'height', 'stride'] as const) {
      const maximum = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
      expect(() => new GPUSplatDepthToPointCloud({...props, [property]: maximum + 1})).toThrow(
        new RegExp(`^gpu-splat-depth-to-point-cloud ${property} .*\\[1, ${maximum}\\]`)
      );
    }
    expect(() => new GPUSplatDepthToPointCloud({...props, stride: 1.5})).toThrow(
      /^gpu-splat-depth-to-point-cloud stride .*integer/
    );
    expect(() => new GPUSplatDepthToPointCloud(compact(7))).toThrow(
      /^gpu-splat-depth-to-point-cloud output.positions.length .*\[0, 6\]/
    );
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          cameraKind: 'slice'
        } as unknown as GPUSplatDepthToPointCloudProps)
    ).toThrow(/^gpu-splat-depth-to-point-cloud cameraKind .*perspective.*orthographic/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud does not support longitude-latitude coordinates/);
  } finally {
    device.destroy();
  }
});

it('validates packed formats, exact view lengths, attribute pairs, and writable aliases', () => {
  const {device, view, props, compact} = makeFixture();
  try {
    const {output} = props;
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          depth: view('uint32', 6)
        } as unknown as GPUSplatDepthToPointCloudProps)
    ).toThrow(/^gpu-splat-depth-to-point-cloud depth .*packed.*float32/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          depth: view('float32', 5)
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud depth must have 6 rows/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          cameraParameters: view('float32', 25)
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud cameraParameters must have 24 rows/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          output: {...output, positions: view('float32x3', 5)}
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud output.positions must have 6 rows/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          output: {...output, status: {invalidDepthCount: view('uint32', 2)}}
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud output.status.invalidDepthCount must have 1 rows/);
    expect(
      () => new GPUSplatDepthToPointCloud({...props, output: {...output, colors: undefined}})
    ).toThrow(/^gpu-splat-depth-to-point-cloud colors.*output.colors.*together/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          output: {...output, validity: props.validity}
        })
    ).toThrow(
      /^gpu-splat-depth-to-point-cloud outputs must not share buffers with inputs: output.validity conflicts with validity/
    );
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          output: {...output, normals: output.positions}
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud .*output\.(normals|positions)/);
    const compactProps = compact(2);
    const depthLoss = view('uint32', 1);
    const depthStatus = {candidateOverflow: depthLoss};
    expect(() => new GPUSplatDepthToPointCloud({...compactProps, depthStatus})).toThrow(
      /^gpu-splat-depth-to-point-cloud output.status.candidateOverflow is required with upstream raster loss evidence/
    );
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...compactProps,
          depthStatus: {candidateOverflow: view('uint32', 2)},
          output: {
            ...compactProps.output,
            status: {...compactProps.output.status, candidateOverflow: view('uint32', 1)}
          }
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud depthStatus\.candidateOverflow must have 1 rows/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...compactProps,
          depthStatus,
          output: {
            ...compactProps.output,
            status: {...compactProps.output.status, candidateOverflow: depthLoss}
          }
        })
    ).toThrow(
      /^gpu-splat-depth-to-point-cloud outputs must not share buffers with inputs: output.status.candidateOverflow conflicts with depthStatus\.candidateOverflow/
    );
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...compactProps,
          output: {...compactProps.output, ids: view('uint32', 1)}
        })
    ).toThrow(/^gpu-splat-depth-to-point-cloud output.ids must have 2 rows/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...compactProps,
          output: {...compactProps.output, status: {invalidDepthCount: view('uint32', 1)}}
        } as unknown as GPUSplatDepthToPointCloudProps)
    ).toThrow(/^gpu-splat-depth-to-point-cloud output.status.count must be one packed view/);
  } finally {
    device.destroy();
  }
});

it('snapshots nested views and shapes and emits bounded WGSL for both layouts', () => {
  const {device, graph, view, props, compact} = makeFixture();
  try {
    const configuration = compact(2);
    const originalOutput = configuration.output;
    const originalIds = originalOutput.ids;
    const originalCount = originalOutput.status.count;
    const contributor = new GPUSplatDepthToPointCloud(configuration);
    Object.assign(configuration, {width: 1, height: 1, stride: 3, cameraKind: 'orthographic'});
    originalOutput.ids = view('uint32', 1);
    originalOutput.status.count = originalOutput.status.overflow;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length, 'compact node count bound').toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
    const resources = nodes.flatMap(node => node.resources ?? []);
    const buffers = resources.flatMap(resource => ('buffer' in resource ? [resource.buffer] : []));
    expect(buffers).toContain(originalIds);
    expect(buffers).toContain(originalCount);
    expect(buffers).not.toContain(originalOutput.ids);
    const sources = getParsedKernelSources(nodes);
    const source = [...sources].find(([id]) => id.endsWith('-unproject'))?.[1];
    expect(source).toContain('let column = index % 3u;');
    expect(source).toContain('unprojectDepth(pixelCentre, cameraDepth, cameraDepth)');
    expect(source).not.toContain('column % 3u');

    // Distinct IDs let the same fixture declare both configurations on one graph.
    const fixed = new GPUSplatDepthToPointCloud({
      ...props,
      id: 'fixed-orthographic',
      cameraKind: 'orthographic'
    });
    const fixedNodes = fixed.getCommandNodes(graph);
    expect(fixedNodes.length, 'fixed node count bound').toBeLessThanOrEqual(
      fixed.estimatedCommandNodeCount
    );
    const zero = new GPUSplatDepthToPointCloud({...compact(0), id: 'compact-zero'});
    const zeroNodes = zero.getCommandNodes(graph);
    expect(zeroNodes.length, 'zero-capacity node count bound').toBeLessThanOrEqual(
      zero.estimatedCommandNodeCount
    );
    expect(zeroNodes.some(node => node.id.endsWith('-scatter-points'))).toBe(false);
    for (const {id, source, constants} of [
      ...sources.configurations,
      ...getParsedKernelSources(fixedNodes).configurations,
      ...getParsedKernelSources(zeroNodes).configurations
    ]) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('requires explicit axial units and validates companion attribute views and loss maps', () => {
  const {device, view, props} = makeFixture();
  try {
    expect(() => new GPUSplatDepthToPointCloud({...props, depthKind: 'range'})).toThrow(
      /^gpu-splat-depth-to-point-cloud depthKind must be 'z'/
    );
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          depthKind: undefined
        } as unknown as GPUSplatDepthToPointCloudProps)
    ).toThrow(/depthKind must be 'z'/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          normalValidity: view('uint32', 6)
        })
    ).toThrow(/output.normalValidity is required with normalValidity/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          colorValidity: view('uint32', 5),
          output: {...props.output, colorValidity: view('uint32', 6)}
        })
    ).toThrow(/colorValidity must have 6 rows/);
    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          normalStatus: {complete: view('uint32', 1)}
        })
    ).toThrow(/output.status.candidateOverflow is required with upstream raster loss evidence/);
  } finally {
    device.destroy();
  }
});

it('checks inactive view ownership and format at zero capacity without requiring storage usage', () => {
  const {device, graph, compact} = makeFixture(1, 1);
  try {
    const props = compact(0);
    function inactiveView<Format extends 'float32x3' | 'uint32'>(
      target: GPUCommandGraph,
      id: string,
      format: Format,
      length: number
    ) {
      const buffer = target.createTransientBuffer({id, byteLength: 12, usage: Buffer.COPY_DST});
      return target.createDataView(buffer, {format, length});
    }
    const output = {
      ...props.output,
      positions: inactiveView(graph, 'inactive-positions', 'float32x3', 0),
      ids: inactiveView(graph, 'inactive-ids', 'uint32', 0)
    };
    const normals = inactiveView(graph, 'inactive-normals', 'float32x3', 1);
    expect(() =>
      graph.add(new GPUSplatDepthToPointCloud({...props, normals, output}))
    ).not.toThrow();

    expect(
      () =>
        new GPUSplatDepthToPointCloud({
          ...props,
          output: {...output, positions: output.ids}
        } as unknown as GPUSplatDepthToPointCloudProps)
    ).toThrow(/output.positions must be packed/);

    const foreign = new GPUCommandGraph(device);
    expect(() =>
      graph.add(
        new GPUSplatDepthToPointCloud({
          ...props,
          normals: inactiveView(foreign, 'foreign-normals', 'float32x3', 1),
          output
        })
      )
    ).toThrow(/views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it.each([
  'depthStatus',
  'normalStatus',
  'colorStatus'
] as const)('captures loss once and validates inactive diagnostics in %s', statusName => {
  const {device, graph, props, view} = makeFixture(1, 1);
  try {
    const overflow = view('uint32', 1);
    const diagnosticBuffer = graph.createTransientBuffer({
      id: 'inactive-invalid-count',
      byteLength: 4,
      usage: Buffer.COPY_DST
    });
    const invalidCount = graph.createDataView(diagnosticBuffer, {format: 'uint32', length: 1});
    const output = {
      ...props.output,
      status: {...props.output.status, candidateOverflow: view('uint32', 1)}
    };
    let overflowReads = 0;
    let diagnosticReads = 0;
    class SourceStatus {
      get overflow() {
        overflowReads++;
        return overflow;
      }
      get invalidCount() {
        diagnosticReads++;
        return invalidCount;
      }
    }
    const contributor = new GPUSplatDepthToPointCloud({
      ...props,
      [statusName]: new SourceStatus(),
      output
    });
    const resources = contributor.getCommandNodes(graph).flatMap(node => node.resources ?? []);
    const boundViews = resources.flatMap(resource =>
      'buffer' in resource ? [resource.buffer] : []
    );
    expect(boundViews).toContain(overflow);
    expect(boundViews).not.toContain(invalidCount);
    expect([overflowReads, diagnosticReads]).toEqual([1, 1]);

    const aliased = {overflow, invalidCount: output.status.invalidDepthCount};
    expect(() => new GPUSplatDepthToPointCloud({...props, [statusName]: aliased, output})).toThrow(
      `output.status.invalidDepthCount conflicts with ${statusName}.invalidCount`
    );

    const hidden = Object.defineProperty({overflow}, 'approximation', {value: undefined});
    expect(() => new GPUSplatDepthToPointCloud({...props, [statusName]: hidden, output})).toThrow(
      `${statusName}.approximation is unsupported`
    );
  } finally {
    device.destroy();
  }
});

it('reuses a shared status snapshot across depth, normals and colours', () => {
  const {device, graph, props, view} = makeFixture(1, 1);
  try {
    const firstOverflow = view('uint32', 1);
    const laterOverflow = view('uint32', 1);
    let overflowReads = 0;
    const sharedStatus = {
      get overflow() {
        overflowReads++;
        return overflowReads === 1 ? firstOverflow : laterOverflow;
      }
    };
    const contributor = new GPUSplatDepthToPointCloud({
      ...props,
      depthStatus: sharedStatus,
      normalStatus: sharedStatus,
      colorStatus: sharedStatus,
      output: {
        ...props.output,
        status: {...props.output.status, candidateOverflow: view('uint32', 1)}
      }
    });
    const nodes = contributor.getCommandNodes(graph);
    const resources = nodes.flatMap(node => node.resources ?? []);
    const boundViews = resources.flatMap(resource =>
      'buffer' in resource ? [resource.buffer] : []
    );
    expect(overflowReads, 'one read of the shared overflow getter').toBe(1);
    expect(boundViews).toContain(firstOverflow);
    expect(boundViews).not.toContain(laterOverflow);
  } finally {
    device.destroy();
  }
});
