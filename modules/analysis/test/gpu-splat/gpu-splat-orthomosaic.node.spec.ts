// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatOrthomosaicParameterValues,
  getRasterGridAffineFromSplatGrid,
  getSplatNadirCamera,
  GPUSplatOrthomosaic,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH,
  type GPUSplatOrthomosaicProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeOrthomosaic() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x4' | 'unorm8x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUSplatOrthomosaicProps = {
    frame: {
      cameraKind: 'orthographic',
      width: 2,
      height: 1,
      tileSize: 2,
      rowCount: 2,
      cameraParameters: view('camera', 'float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      records: view('records', 'float32', 2 * GPU_SPLAT_FRAME_RECORD_STRIDE),
      tileOffsets: view('offsets', 'uint32', 2),
      sceneRows: view('pairs', 'uint32', 2),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('required-count', 'uint32', 1),
        overflow: view('overflow', 'uint32', 1),
        precisionCullCount: view('precision-culls', 'uint32', 1)
      }
    },
    scene: {colors: view('base-colors', 'unorm8x4', 2)},
    parameters: view('parameters', 'float32', GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH),
    maximumTileSplats: 1,
    premultiplied: false,
    packedColorTransfer: 'srgb',
    output: {
      colors: view('colors', 'float32x4', 2),
      packedColors: view('packed-colors', 'uint32', 2),
      validity: view('validity', 'uint32', 2),
      status: {candidateOverflow: view('candidate-overflow', 'uint32', 1)}
    }
  };
  return {graph, view, props};
}

it('requires an orthographic frame and enforces its named shape and walk caps', () => {
  const {props} = makeOrthomosaic();
  for (const cameraKind of ['perspective', 'slice'] as const) {
    expect(() => new GPUSplatOrthomosaic({...props, frame: {...props.frame, cameraKind}})).toThrow(
      /^gpu-splat-orthomosaic frame\.cameraKind.*getSplatNadirCamera/
    );
  }
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatOrthomosaic({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(new RegExp(`^gpu-splat-orthomosaic ${axis} must be an integer in \\[1, 8192\\]`));
  }
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-orthomosaic frame\.tileSize must be an integer in \[1, 64\]/);
  for (const maximumTileSplats of [0, GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1]) {
    expect(() => new GPUSplatOrthomosaic({...props, maximumTileSplats})).toThrow(
      /^gpu-splat-orthomosaic maximumTileSplats must be an integer in \[1, 65536\]/
    );
  }
});

it('checks colour and raster formats, lengths, status and buffer separation', () => {
  const {graph, props, view} = makeOrthomosaic();
  expect(() => new GPUSplatOrthomosaic({...props, scene: {}})).toThrow(
    /^gpu-splat-orthomosaic scene\.colors must be given/
  );
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        scene: {
          colors: view('wrong-color-format', 'float32', 2) as unknown as typeof props.scene.colors
        }
      })
  ).toThrow(/^gpu-splat-orthomosaic scene\.colors.*float32x4 or unorm8x4/);
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        scene: {colors: view('short-colors', 'float32x4', 1)}
      })
  ).toThrow(/^gpu-splat-orthomosaic scene\.colors must have 2 rows/);
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        output: {
          ...props.output,
          colors: props.output.validity as unknown as typeof props.output.colors
        }
      })
  ).toThrow(/^gpu-splat-orthomosaic output\.colors.*float32x4/);
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        output: {...props.output, colors: view('short-output', 'float32x4', 1)}
      })
  ).toThrow(/^gpu-splat-orthomosaic output\.colors must have 2 rows/);
  expect(
    () => new GPUSplatOrthomosaic({...props, parameters: view('short-parameters', 'float32', 1)})
  ).toThrow(/^gpu-splat-orthomosaic parameters must have 2 rows/);
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        output: {
          ...props.output,
          status: {candidateOverflow: view('long-status', 'uint32', 2)}
        }
      })
  ).toThrow(/^gpu-splat-orthomosaic output\.status\.candidateOverflow must have 1 rows/);
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, ...{complete: view('unsupported', 'uint32', 1)}}
        }
      })
  ).toThrow(
    /^gpu-splat-orthomosaic output\.status\.complete is unsupported; accepted fields are candidateOverflow$/
  );

  const inputRows = graph.createDataView(props.frame.records.buffer, {
    format: 'float32x4',
    length: 2,
    byteOffset: 32
  });
  expect(() => new GPUSplatOrthomosaic({...props, scene: {colors: props.output.colors}})).toThrow(
    /^gpu-splat-orthomosaic outputs must not share buffers with inputs: output\.colors conflicts with scene\.colors/
  );
  expect(
    () => new GPUSplatOrthomosaic({...props, output: {...props.output, colors: inputRows}})
  ).toThrow(
    /^gpu-splat-orthomosaic outputs must not share buffers with inputs: output\.colors conflicts with frame\.records/
  );
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        output: {...props.output, packedColors: props.output.validity}
      })
  ).toThrow(
    /^gpu-splat-orthomosaic output\.packedColors must use a different buffer from output\.validity/
  );
});

it('packs runtime thresholds and supplies a north-up area-pixel affine', () => {
  expect(getGPUSplatOrthomosaicParameterValues({minimumAlpha: 0.25, minimumOpacity: 0.5})).toEqual(
    new Float32Array([0.25, 0.5])
  );
  expect(getGPUSplatOrthomosaicParameterValues()).toEqual(new Float32Array([1 / 255, 1 / 255]));
  expect(() => getGPUSplatOrthomosaicParameterValues({minimumAlpha: 1.01})).toThrow(
    /^gpu-splat-orthomosaic minimumAlpha must be a finite number in \[0, 1\]/
  );
  expect(() => getGPUSplatOrthomosaicParameterValues({minimumOpacity: Number.NaN})).toThrow(
    /^gpu-splat-orthomosaic minimumOpacity must be a finite number in \[0, 1\]/
  );
  expect(getGPUSplatOrthomosaicParameterValues({minimumOpacity: 0})).toEqual(
    Float32Array.of(1 / 255, 0)
  );
  const {props} = makeOrthomosaic();
  expect(
    () => new GPUSplatOrthomosaic({...props, minimumOpacity: 0, parameters: undefined})
  ).not.toThrow();
  expect(
    () =>
      new GPUSplatOrthomosaic({
        ...props,
        packedColorTransfer: 'gamma' as GPUSplatOrthomosaicProps['packedColorTransfer']
      })
  ).toThrow(/^gpu-splat-orthomosaic packedColorTransfer must be 'linear' or 'srgb'/);
  expect(
    getRasterGridAffineFromSplatGrid({
      westEdge: -6,
      northEdge: 10,
      cellSize: 2,
      width: 3,
      height: 3
    })
  ).toEqual({
    width: 3,
    height: 3,
    affine: [2, 0, -6, 0, -2, 10],
    pixelInterpretation: 'area'
  });
});

it('exports the shared affine helper without an orthomosaic alias', async () => {
  const splatAnalysis = await import('@luma-contributors/analysis/splat-analysis');
  const grid = {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1};
  expect(splatAnalysis.getRasterGridAffineFromSplatGrid(grid)).toEqual({
    width: 1,
    height: 1,
    affine: [1, 0, 0, 0, -1, 1],
    pixelInterpretation: 'area'
  });
  expect(splatAnalysis).not.toHaveProperty('getGPUSplatOrthomosaicGeoreference');
});

it('rejects inherited and non-enumerable completeness outputs before invoking getters', () => {
  const {props} = makeOrthomosaic();
  class SuppliedStatus {
    candidateOverflow = props.output.status.candidateOverflow;

    get complete() {
      throw new Error('must reject before reading complete');
    }
  }
  const hidden = Object.defineProperty({...props.output.status}, 'complete', {value: undefined});
  for (const status of [new SuppliedStatus(), hidden]) {
    expect(() => new GPUSplatOrthomosaic({...props, output: {...props.output, status}})).toThrow(
      /^gpu-splat-orthomosaic output\.status\.complete is unsupported; accepted fields are candidateOverflow$/
    );
  }
});

it('uploads literal cutoffs and reuses the same composite shader for both values', () => {
  const sources = [0.25, 0.75].map(minimumOpacity => {
    const {graph, props} = makeOrthomosaic();
    const producer = new GPUSplatOrthomosaic({...props, minimumOpacity, parameters: undefined});
    const nodes = producer.getCommandNodes(graph);
    expect(producer.estimatedCommandNodeCount).toBe(4);
    expect(nodes.map(({id}) => id)).toEqual([
      'gpu-splat-orthomosaic-settings-upload',
      'gpu-splat-orthomosaic-reset-overflow',
      'gpu-splat-orthomosaic-tile-overflow',
      'gpu-splat-orthomosaic-composite'
    ]);
    const source = getParsedKernelSources(nodes).get('gpu-splat-orthomosaic-composite');
    expect(source).toContain('let minimumOpacity = readParameters(1u);');
    return source;
  });
  expect(sources[0]).toBe(sources[1]);
});

it('preserves the west and north affine edge residuals in the packed camera', () => {
  const edge = 4096 + 2 ** -12;
  const grid = {westEdge: edge, northEdge: edge, cellSize: 0.125, width: 1, height: 1};
  const parameters = getGPUSplatCameraParameterValues(
    getSplatNadirCamera(grid, {topElevation: 8, bottomElevation: 0})
  );
  const {affine} = getRasterGridAffineFromSplatGrid(grid);
  expect(parameters[12]).toBe(-4096);
  expect(parameters[13]).toBe(4096);
  expect(parameters[18]).toBe(-(2 ** -9));
  expect(parameters[19]).toBe(2 ** -9);
  // Invert the packed camera at the only pixel centre and compare the advertised affine.
  expect((0.5 - parameters[18]) / parameters[16] - parameters[12]).toBe(
    affine[2] + 0.5 * affine[0]
  );
  expect(parameters[13] - (0.5 - parameters[19]) / parameters[17]).toBe(
    affine[5] + 0.5 * affine[4]
  );
});

it('snapshots bound views and settings and audits each declared kernel', () => {
  const {graph, props, view} = makeOrthomosaic();
  const producer = new GPUSplatOrthomosaic(props);
  const before = producer.getCommandNodes(graph);
  const sourcesBefore = getParsedKernelSources(before);
  props.frame.width = 3;
  props.frame.status.overflow = view('moved-frame-overflow', 'uint32', 1);
  props.scene.colors = view('moved-colors', 'float32x4', 2);
  props.parameters = view('moved-parameters', 'float32', GPU_SPLAT_ORTHOMOSAIC_PARAMETER_LENGTH);
  props.maximumTileSplats = GPU_SPLAT_MAXIMUM_TILE_SPLATS;
  props.premultiplied = true;
  props.packedColorTransfer = 'linear';
  props.output.packedColors = undefined;
  props.output.status.candidateOverflow = view('moved-status', 'uint32', 1);
  const nodes = producer.getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(3);
  expect(nodes.map(node => node.resources)).toEqual(before.map(node => node.resources));
  expect(sources.configurations.map(kernel => kernel.source)).toEqual(
    sourcesBefore.configurations.map(kernel => kernel.source)
  );
  const composite = sources.get('gpu-splat-orthomosaic-composite');
  expect(composite).toContain('unpack4x8unorm');
  expect(composite).toContain('readParameters(1u)');
  expect(composite).toContain(
    'hasPositiveWeight && splatReachesOpacity(remainingTransparency, minimumOpacity, roundingMask)'
  );
  expect(composite).toContain('min(listedCount, 1u)');
  expect(composite).toContain('encodeOrthomosaicSrgb(linear)');
  expect(composite).toContain('rgbSum / opacity');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('writes every output for an empty frame without binding its empty colour column', () => {
  const {graph, props, view} = makeOrthomosaic();
  const producer = new GPUSplatOrthomosaic({
    ...props,
    frame: {
      ...props.frame,
      rowCount: 0,
      records: view('empty-records', 'float32', 0),
      sceneRows: view('empty-pairs', 'uint32', 0)
    },
    scene: {colors: view('empty-colors', 'float32x4', 0)}
  });
  const nodes = producer.getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(2);
  const composite = sources.get('gpu-splat-orthomosaic-composite');
  expect(composite).not.toContain('readBaseColors');
  for (const writer of ['writeColors(index', 'writePackedColors(index', 'writeValidity(index']) {
    expect(composite).toContain(writer);
  }
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('checks ownership of the inactive colour column without binding it at zero pair capacity', () => {
  const {graph, props, view} = makeOrthomosaic();
  const frame = {...props.frame, sceneRows: view('zero-capacity-pairs', 'uint32', 0)};
  const producer = new GPUSplatOrthomosaic({...props, frame});
  const nodes = producer.getCommandNodes(graph);
  expect(nodes).toHaveLength(2);
  expect(getParsedKernelSources(nodes).get('gpu-splat-orthomosaic-composite')).not.toContain(
    'readBaseColors'
  );

  const foreign = new GPUSplatOrthomosaic({...props, frame, scene: makeOrthomosaic().props.scene});
  expect(() => foreign.getCommandNodes(graph)).toThrow(
    /^gpu-splat-orthomosaic views must belong to the target graph$/
  );
});
