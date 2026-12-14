// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  getGPUSplatTSDFFusionParameterValues,
  getSplatNadirCamera,
  getSplatSliceCamera,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatFrame,
  GPUSplatTSDFFusion,
  type GPUSplatCamera,
  type GPUSplatTSDFFusionProps
} from '@luma-contributors/analysis/splat-analysis';
import {expect, expectTypeOf, it} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

type LiteralFusionProps = Extract<GPUSplatTSDFFusionProps, {camera: GPUSplatCamera}>;

function makeFixture(
  construct: (graph: GPUCommandGraph, props: LiteralFusionProps) => void,
  size = 2
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const count = size * size;
    construct(graph, {
      depthKind: 'z',
      width: size,
      height: size,
      camera: getSplatNadirCamera(
        {width: size, height: size, westEdge: 0, northEdge: size, cellSize: 1},
        {topElevation: 5, bottomElevation: -5}
      ),
      grid: {origin: [0, 0, 0], dimensions: [size, size, 1], cellSize: 1},
      truncation: 1.25,
      maximumWeight: 8,
      depth: createTransientView(graph, 'depth', 'float32', count),
      validity: createTransientView(graph, 'validity', 'uint32', count),
      output: {
        distances: createTransientView(graph, 'distances', 'float32', count),
        weights: createTransientView(graph, 'weights', 'float32', count),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          nonfiniteDepthCount: createTransientView(graph, 'nonfinite-depth-count', 'uint32', 1),
          candidateOverflow: createTransientView(graph, 'fusion-overflow', 'uint32', 1),
          invalidParameters: createTransientView(graph, 'fusion-invalid-parameters', 'uint32', 1),
          complete: createTransientView(graph, 'fusion-complete', 'uint32', 1)
        }
      }
    });
  } finally {
    device.destroy();
  }
}

it('packs only fusion settings and the grid affine in float32 order', () => {
  makeFixture((_, props) => {
    const grid = {...props.grid, origin: [-9, 2, 11] as const, cellSize: 0.5};
    const packed = getGPUSplatTSDFFusionParameterValues(props, grid);
    expect(packed.length).toBe(GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH);
    expect(Array.from(packed)).toEqual([1.25, 8, -9, 2, 11, 0.5]);
  });
});

it('refuses oversized images and voxel grids, slice cameras and unusable frame values', () => {
  makeFixture((_, props) => {
    const prefix = 'gpu-splat-tsdf-fusion';
    const construct = (change: Partial<LiteralFusionProps>) => () =>
      new GPUSplatTSDFFusion({...props, ...change});
    expect(construct({width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})).toThrow(
      `${prefix} width must be an integer in [1, 8192]`
    );
    expect(construct({height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})).toThrow(
      `${prefix} height must be an integer in [1, 8192]`
    );
    expect(
      construct({grid: {...props.grid, dimensions: [1, GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 1]}})
    ).toThrow(`${prefix} grid.dimensions[1] must be an integer in [1, 8192]`);
    expect(construct({grid: {...props.grid, dimensions: [3, 2761, 4051]}})).toThrow(
      `${prefix} grid cell count must be an integer in [1, 33554432]`
    );
    const slice = getSplatSliceCamera({
      origin: [0, 0, 0],
      columnDirection: [1, 0, 0],
      rowDirection: [0, 1, 0],
      pixelSize: 1
    });
    expect(construct({camera: slice})).toThrow(
      `${prefix} camera.kind must be 'perspective' or 'orthographic'`
    );
    expect(construct({truncation: 1e-45})).toThrow(
      `${prefix} truncation must be a finite number in`
    );
    expect(construct({maximumWeight: Infinity})).toThrow(
      `${prefix} maximumWeight must be a finite number in`
    );
    expect(construct({depthKind: 'range'})).toThrow(`${prefix} depthKind must be 'z'`);
    expect(construct({depthKind: undefined})).toThrow(`${prefix} depthKind must be 'z'`);
    expect(
      construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
    ).toThrow(/gpu-splat-tsdf-fusion .*longitude-latitude/);
  });
});

it('checks packed formats and exact raster, grid, parameter and scalar lengths', () => {
  makeFixture((graph, props) => {
    const wrongFormat = props.validity as unknown as GraphDataView<'float32'>;
    expect(() => new GPUSplatTSDFFusion({...props, depth: wrongFormat})).toThrow(
      /gpu-splat-tsdf-fusion depth must be packed.*float32/
    );
    const short = createTransientView(graph, 'short-float', 'float32', 3);
    const longScalar = createTransientView(graph, 'long-scalar', 'uint32', 2);
    expect(() => new GPUSplatTSDFFusion({...props, pixelWeights: short})).toThrow(
      'gpu-splat-tsdf-fusion pixelWeights must have 4 rows'
    );
    expect(
      () => new GPUSplatTSDFFusion({...props, output: {...props.output, weights: short}})
    ).toThrow('gpu-splat-tsdf-fusion output.weights must have 4 rows');
    expect(() => new GPUSplatTSDFFusion({...props, parameters: short})).toThrow(
      'gpu-splat-tsdf-fusion parameters must have 6 rows'
    );
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...props,
          camera: undefined,
          cameraKind: 'orthographic',
          cameraParameters: short
        })
    ).toThrow('gpu-splat-tsdf-fusion cameraParameters must have 24 rows');
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...props,
          output: {...props.output, status: {...props.output.status, count: longScalar}}
        })
    ).toThrow('gpu-splat-tsdf-fusion output.status.count must have 1 rows');
  });
});

it('refuses shared input and output buffers and overlapping outputs', () => {
  makeFixture((graph, props) => {
    const common = createTransientView(graph, 'input-output', 'float32', 128);
    const depth = graph.createDataView(common.buffer, {format: 'float32', length: 4});
    const distances = graph.createDataView(common.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...props,
          depth,
          output: {...props.output, distances}
        })
    ).toThrow(
      'gpu-splat-tsdf-fusion outputs must not share buffers with inputs: output.distances conflicts with depth'
    );
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...props,
          output: {...props.output, weights: props.output.distances}
        })
    ).toThrow(/gpu-splat-tsdf-fusion output\.distances.*output\.weights.*must not overlap/);
  });
});

it('snapshots camera kind, dimensions, reset and nested port maps before declaring WGSL', () => {
  makeFixture((graph, props) => {
    const dimensions: [number, number, number] = [2, 2, 1];
    props.grid.dimensions = dimensions;
    props.reset = true;
    const fusion = new GPUSplatTSDFFusion(props);
    (props.camera as {kind: string}).kind = 'perspective';
    props.width = 12;
    dimensions[0] = 12;
    props.reset = false;
    props.output.weights = props.depth;
    props.output.status.nonfiniteDepthCount = props.output.status.count;

    const nodes = fusion.getCommandNodes(graph);
    expect(nodes).toHaveLength(fusion.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(12);
    expect(nodes.map(node => node.id)).toContain('gpu-splat-tsdf-fusion-reset-weights');
    const sources = getParsedKernelSources(nodes);
    const [integration] = sources.getConfigurations('gpu-splat-tsdf-fusion-integrate');
    expect(integration.constants).toMatchObject({
      INVOCATION_COUNT: 4,
      RASTER_WIDTH: 2,
      RASTER_HEIGHT: 2,
      VOXEL_COLUMNS: 2,
      VOXEL_ROWS: 2
    });
    expect(integration.source).toContain(
      'let pixel = fma(cameraCentre.xy, pixelScale, principal);'
    );
    expect(integration.source).not.toContain('if (measured <= 0.0)');
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  });
});

it('estimates the extra reduction levels of a larger grid without reset or a defaults upload', () => {
  makeFixture((graph, props) => {
    const fusion = new GPUSplatTSDFFusion({
      ...props,
      camera: undefined,
      cameraKind: 'orthographic',
      cameraParameters: createTransientView(
        graph,
        'camera',
        'float32',
        GPU_SPLAT_CAMERA_PARAMETER_LENGTH
      ),
      grid: {...props.grid, dimensions: [257, 1, 1]},
      parameters: createTransientView(
        graph,
        'parameters',
        'float32',
        GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH
      ),
      output: {
        ...props.output,
        distances: createTransientView(graph, 'wide-distances', 'float32', 257),
        weights: createTransientView(graph, 'wide-weights', 'float32', 257)
      }
    });
    expect(fusion.estimatedCommandNodeCount).toBe(10);
    expect(fusion.getCommandNodes(graph)).toHaveLength(10);
  });
});

it('preflights the weighted path against the device storage binding limit', () => {
  makeFixture((graph, props) => {
    const fusion = new GPUSplatTSDFFusion({
      ...props,
      pixelWeights: createTransientView(graph, 'confidence', 'float32', 4)
    });
    Object.defineProperty(graph.device, 'limits', {
      value: {...graph.device.limits, maxStorageBuffersPerShaderStage: 7}
    });
    expect(() => fusion.getCommandNodes(graph)).toThrow(
      'gpu-splat-tsdf-fusion integration storage binding count must be at most 7'
    );
  });
});

it('validates independent upstream status maps and stages their combined gate', () => {
  makeFixture((graph, props) => {
    const depthPrecision = createTransientView(graph, 'depth-precision', 'uint32', 1);
    const weightPrecision = createTransientView(graph, 'weight-precision', 'uint32', 1);
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...props,
          depthStatus: {candidateOverflow: props.validity, precisionCullCount: depthPrecision}
        })
    ).toThrow('gpu-splat-tsdf-fusion depthStatus.candidateOverflow must have 1 rows');
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...props,
          depthStatus: {
            candidateOverflow: props.output.status.count,
            precisionCullCount: depthPrecision
          }
        })
    ).toThrow(
      'gpu-splat-tsdf-fusion outputs must not share buffers with inputs: output.status.count conflicts with depthStatus.candidateOverflow'
    );
    const fusion = new GPUSplatTSDFFusion({
      ...props,
      depthStatus: {
        candidateOverflow: createTransientView(graph, 'depth-candidate-overflow', 'uint32', 1),
        precisionCullCount: depthPrecision
      },
      weightStatus: {
        complete: createTransientView(graph, 'weights-complete', 'uint32', 1),
        precisionCullCount: weightPrecision
      },
      pixelWeights: createTransientView(graph, 'pixel-weights', 'float32', 4)
    });
    const nodes = fusion.getCommandNodes(graph);
    expect(fusion.estimatedCommandNodeCount).toBe(11);
    expect(nodes).toHaveLength(11);
    const sources = getParsedKernelSources(nodes);
    const [gate] = sources.getConfigurations('gpu-splat-tsdf-fusion-observation-status');
    expect(gate.source).toContain(
      'let capacityLoss = upstreamStatus0[upstreamStatus0Offset] != 0u;'
    );
    expect(gate.source).toContain('capacityLoss || upstreamStatus1[upstreamStatus1Offset] == 0u');
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  });
});

it('rejects inherited and nonenumerable unwritten status on the original map', () => {
  makeFixture((graph, props) => {
    const converged = createTransientView(graph, 'stale-converged', 'uint32', 1);
    const inherited = Object.assign(Object.create({converged}), props.output.status);
    const nonenumerable = Object.defineProperty({...props.output.status}, 'converged', {
      value: converged
    });
    for (const status of [inherited, nonenumerable]) {
      expect(() => new GPUSplatTSDFFusion({...props, output: {...props.output, status}})).toThrow(
        'gpu-splat-tsdf-fusion output.status.converged is unsupported'
      );
    }
  });
});

it('requires scalar writers for invalid parameters and the submission certificate', () => {
  expectTypeOf<
    Pick<GPUSplatTSDFFusionProps['output']['status'], 'invalidParameters' | 'complete'>
  >().toEqualTypeOf<{
    invalidParameters: GraphDataView<'uint32'>;
    complete: GraphDataView<'uint32'>;
  }>();
  makeFixture((graph, props) => {
    for (const field of ['invalidParameters', 'complete'] as const) {
      const status = {...props.output.status};
      Reflect.deleteProperty(status, field);
      expect(() => new GPUSplatTSDFFusion({...props, output: {...props.output, status}})).toThrow(
        `output.status.${field} must be given`
      );
      status[field] = createTransientView(graph, `wide-${field}`, 'uint32', 2);
      expect(() => new GPUSplatTSDFFusion({...props, output: {...props.output, status}})).toThrow(
        `output.status.${field} must have 1 rows`
      );
    }
  });
});

it('reads upstream loss and inactive tallies once and validates them on the original map', () => {
  makeFixture((graph, props) => {
    const createCopyOnlyStatus = (owner: GPUCommandGraph, id: string) =>
      owner.createDataView(
        owner.createTransientBuffer({id, byteLength: 4, usage: Buffer.COPY_DST}),
        {format: 'uint32', length: 1}
      );
    const inactive = createCopyOnlyStatus(graph, 'inactive');
    const overflow = createTransientView(graph, 'raw-overflow', 'uint32', 1);
    const precisionCullCount = createTransientView(graph, 'raw-precision', 'uint32', 1);
    let lossReads = 0;
    let diagnosticReads = 0;
    const depthStatus = Object.defineProperty(
      {
        precisionCullCount,
        get overflow() {
          lossReads++;
          return overflow;
        }
      },
      'invalidCount',
      {
        get() {
          diagnosticReads++;
          return inactive;
        }
      }
    );
    const fusion = new GPUSplatTSDFFusion({...props, depthStatus});
    const nodes = fusion.getCommandNodes(graph);
    expect([lossReads, diagnosticReads]).toEqual([1, 1]);
    const resources = nodes.flatMap(node => node.resources ?? []);
    expect(resources).toContainEqual({buffer: overflow, usage: 'storage-read'});
    expect(resources).not.toContainEqual({buffer: inactive, usage: 'storage-read'});

    const unsupported = Object.assign(Object.create({approximation: undefined}), {overflow});
    expect(() => new GPUSplatTSDFFusion({...props, depthStatus: unsupported})).toThrow(
      'gpu-splat-tsdf-fusion depthStatus.approximation is unsupported'
    );
    const wrongLength = {overflow, precisionCullCount, invalidCount: props.validity};
    expect(() => new GPUSplatTSDFFusion({...props, depthStatus: wrongLength})).toThrow(
      'gpu-splat-tsdf-fusion depthStatus.invalidCount must have 1 rows'
    );
    const foreignGraph = new GPUCommandGraph(graph.device);
    const foreign = createCopyOnlyStatus(foreignGraph, 'foreign');
    const foreignStatus = {overflow, precisionCullCount, invalidCount: foreign};
    const foreignFusion = new GPUSplatTSDFFusion({
      ...props,
      depthStatus: foreignStatus
    });
    expect(() => foreignFusion.getCommandNodes(graph)).toThrow(
      'views must belong to the target graph'
    );
  });
});

it('refuses to overwrite an upstream Fusion nonfinite-depth tally passed with its weights', () => {
  makeFixture((graph, props) => {
    const status = {
      ...props.output.status,
      precisionCullCount: createTransientView(graph, 'upstream-precision', 'uint32', 1)
    };
    graph.add(
      new GPUSplatTSDFFusion({
        ...props,
        id: 'upstream-fusion',
        output: {...props.output, status}
      })
    );
    const downstream = {
      ...props,
      pixelWeights: props.output.weights,
      weightStatus: status,
      output: {
        distances: createTransientView(graph, 'downstream-distances', 'float32', 1),
        weights: createTransientView(graph, 'downstream-weights', 'float32', 1),
        status: {
          count: props.output.status.nonfiniteDepthCount,
          nonfiniteDepthCount: createTransientView(graph, 'downstream-nonfinite', 'uint32', 1),
          candidateOverflow: createTransientView(graph, 'downstream-overflow', 'uint32', 1),
          invalidParameters: createTransientView(
            graph,
            'downstream-invalid-parameters',
            'uint32',
            1
          ),
          complete: createTransientView(graph, 'downstream-complete', 'uint32', 1)
        }
      }
    };
    expect(() => new GPUSplatTSDFFusion(downstream)).toThrow(
      'output.status.count conflicts with weightStatus.nonfiniteDepthCount'
    );
  }, 1);
});

it('reads a status map shared by depth and weights once and binds the first view', () => {
  makeFixture((graph, props) => {
    const clearOverflow = createTransientView(graph, 'clear-overflow', 'uint32', 1);
    const setOverflow = createTransientView(graph, 'set-overflow', 'uint32', 1);
    let reads = 0;
    const sharedStatus = {
      precisionCullCount: createTransientView(graph, 'shared-precision', 'uint32', 1),
      get overflow() {
        return reads++ === 0 ? clearOverflow : setOverflow;
      }
    };
    const nodes = new GPUSplatTSDFFusion({
      ...props,
      depthStatus: sharedStatus,
      weightStatus: sharedStatus,
      pixelWeights: createTransientView(graph, 'unit-weight', 'float32', 1)
    }).getCommandNodes(graph);
    const gate = nodes.find(node => node.id === 'gpu-splat-tsdf-fusion-observation-status');
    const readsFrom = gate?.resources?.filter(resource => resource.usage === 'storage-read');
    expect(reads).toBe(1);
    expect(readsFrom?.length).toBeGreaterThan(0);
    expect(
      readsFrom?.every(resource => 'buffer' in resource && resource.buffer === clearOverflow)
    ).toBe(true);
  }, 1);
});

it('requires the readable depth and coverage precision counts when given their status maps', () => {
  makeFixture((graph, props) => {
    const frame = new GPUSplatFrame({
      cameraKind: 'orthographic',
      cameraParameters: createTransientView(
        graph,
        'frame-camera',
        'float32',
        GPU_SPLAT_CAMERA_PARAMETER_LENGTH
      ),
      width: 1,
      height: 1,
      tileSize: 1,
      scene: {
        positions: createTransientView(graph, 'scene-positions', 'float32x3', 1),
        scales: createTransientView(graph, 'scene-scales', 'float32x3', 1),
        rotations: createTransientView(graph, 'scene-rotations', 'float32x4', 1),
        opacities: createTransientView(graph, 'scene-opacities', 'float32', 1)
      },
      output: {
        records: createTransientView(
          graph,
          'frame-records',
          'float32',
          GPU_SPLAT_FRAME_RECORD_STRIDE
        ),
        tileOffsets: createTransientView(graph, 'tile-offsets', 'uint32', 2),
        sceneRows: createTransientView(graph, 'scene-rows', 'uint32', 1),
        status: {
          count: createTransientView(graph, 'pair-count', 'uint32', 1),
          requiredCount: createTransientView(graph, 'required-pair-count', 'uint32', 1),
          overflow: createTransientView(graph, 'frame-overflow', 'uint32', 1)
        }
      }
    });
    const depthOutput = {
      expected: {depth: props.depth, validity: props.validity},
      status: {candidateOverflow: createTransientView(graph, 'depth-overflow', 'uint32', 1)}
    };
    const depth = new GPUSplatDepth({frame: frame.port, output: depthOutput});
    const coverageOutput = {
      opacity: createTransientView(graph, 'opacity', 'float32', 1),
      status: {candidateOverflow: createTransientView(graph, 'coverage-overflow', 'uint32', 1)}
    };
    const coverage = new GPUSplatCoverage({frame: frame.port, output: coverageOutput});
    const typed = {
      depthRaster: depth.port.expected,
      grid: props.grid,
      truncation: props.truncation,
      maximumWeight: props.maximumWeight,
      output: props.output
    };
    expect(() => new GPUSplatTSDFFusion(typed)).not.toThrow();
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...typed,
          // @ts-expect-error A typed depth port must carry the readable precision count.
          depthRaster: {...depth.port.expected, status: depthOutput.status}
        })
    ).toThrow('gpu-splat-tsdf-fusion depthRaster.status.precisionCullCount must be given');
    expect(
      () =>
        // @ts-expect-error A supplied raw status map must carry the readable precision count.
        new GPUSplatTSDFFusion({...props, depthStatus: depthOutput.status})
    ).toThrow('gpu-splat-tsdf-fusion depthStatus.precisionCullCount must be given');
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...typed,
          pixelWeights: coverageOutput.opacity,
          // @ts-expect-error Coverage caller destinations can omit the graph-owned precision count.
          weightStatus: coverageOutput.status
        })
    ).toThrow('gpu-splat-tsdf-fusion weightStatus.precisionCullCount must be given');
    const fusion = new GPUSplatTSDFFusion({
      ...typed,
      pixelWeights: coverageOutput.opacity,
      weightStatus: coverage.status
    });
    const gate = fusion
      .getCommandNodes(graph)
      .find(node => node.id === 'gpu-splat-tsdf-fusion-projection-precision');
    expect(gate?.resources).toContainEqual({
      buffer: coverage.status.precisionCullCount,
      usage: 'storage-read'
    });
    const conflicting = {
      ...typed,
      depthStatus: {complete: createTransientView(graph, 'raw-complete', 'uint32', 1)}
    };
    expect(() => new GPUSplatTSDFFusion(conflicting as unknown as GPUSplatTSDFFusionProps)).toThrow(
      'gpu-splat-tsdf-fusion depthStatus cannot be supplied with depthRaster'
    );
  }, 1);
});

it('writes the camera-space origin before the voxel dispatch reads and adds its local offset', () => {
  makeFixture((graph, props) => {
    const parameters = createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH
    );
    const cameraParameters = createTransientView(
      graph,
      'camera',
      'float32',
      GPU_SPLAT_CAMERA_PARAMETER_LENGTH
    );
    const nodes = new GPUSplatTSDFFusion({
      ...props,
      camera: undefined,
      cameraKind: 'orthographic',
      cameraParameters,
      parameters
    }).getCommandNodes(graph);
    const [gate, preparation, integration] = nodes;
    expect(gate.id).toBe('gpu-splat-tsdf-fusion-observation-status');
    expect(preparation.id).toBe('gpu-splat-tsdf-fusion-prepare-parameters');
    expect(integration.id).toBe('gpu-splat-tsdf-fusion-integrate');
    const prepared = preparation.resources?.find(
      resource => resource.usage === 'storage-read-write'
    );
    expect(prepared).toBeDefined();
    expect(integration.resources).toContainEqual({...prepared, usage: 'storage-read'});
    expect(integration.resources).not.toContainEqual({buffer: parameters, usage: 'storage-read'});
    const sources = getParsedKernelSources(nodes);
    const [prepareSource] = sources.getConfigurations(preparation.id);
    const [integrateSource] = sources.getConfigurations(integration.id);
    expect(prepareSource.source).toContain(
      'let cameraOrigin = getSplatCameraSpacePoint(origin, rotation, readFusionVector(12u));'
    );
    expect(prepareSource.source).toContain(
      'preparedParameters[preparedParametersOffset + 30u] = cameraOrigin.x;'
    );
    expect(integrateSource.source).toContain('let cameraOrigin = readFusionVector(30u);');
    expect(integrateSource.source).toContain('var cameraCentre = cameraOrigin + cameraOffset;');
  });
});

it('gates fusion on depth and weight precision without marking capacity loss', () => {
  makeFixture((graph, props) => {
    const scalar = (id: string, length = 1) => createTransientView(graph, id, 'uint32', length);
    const depthPrecision = scalar('depth-precision');
    const weightPrecision = scalar('weight-precision');
    const precision = scalar('fusion-precision');
    const inputs = {
      ...props,
      depthStatus: {precisionCullCount: depthPrecision},
      weightStatus: {precisionCullCount: weightPrecision},
      pixelWeights: createTransientView(
        graph,
        'pixel-weights',
        'float32',
        props.width * props.height
      )
    };
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...inputs,
          depthStatus: {precisionCullCount: scalar('wide-input', 2)}
        })
    ).toThrow(/depthStatus\.precisionCullCount must have 1 rows/);
    expect(
      () =>
        new GPUSplatTSDFFusion({
          ...inputs,
          output: {
            ...props.output,
            status: {...props.output.status, precisionCullCount: scalar('wide-output', 2)}
          }
        })
    ).toThrow(/output\.status\.precisionCullCount must have 1 rows/);
    const fusion = new GPUSplatTSDFFusion({
      ...inputs,
      output: {...props.output, status: {...props.output.status, precisionCullCount: precision}}
    });
    const nodes = fusion.getCommandNodes(graph);
    expect(nodes).toHaveLength(fusion.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes).configurations;
    const capacity = sources.find(({id}) => id.endsWith('-observation-status'));
    expect(capacity?.source).toContain('let capacityLoss = false;');
    const precisionGate = sources.find(({id}) => id.endsWith('-projection-precision'));
    expect(precisionGate?.source).toMatch(
      /if \(total != 0u\) \{ preparedParameters\[.*\] = 1\.0; \}/
    );
    expect(precisionGate?.source).toContain(
      'total += min(upstreamPrecisionCount1[upstreamPrecisionCount1Offset], 0xffffffffu - total);'
    );
    expect(precisionGate?.source).toContain(
      'precisionCullCount[precisionCullCountOffset] = total;'
    );
    for (const {source, constants} of sources)
      expect(auditWGSLModule(source, constants)).toEqual([]);
  });
});
