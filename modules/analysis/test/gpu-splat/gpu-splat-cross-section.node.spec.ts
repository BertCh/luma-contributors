// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatCrossSectionParameterValues,
  getGPUSplatCrossSectionPosition,
  getSplatSliceCamera,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPUSplatCrossSection,
  type GPUSplatCrossSectionProps,
  type GPUSplatFramePort
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';
import fieldOracle from './gpu-splat-cross-section-oracle.json';
import {compositeSplatImageOnCPU, computeSplatFrameOnCPU} from './reference/splat-reference';
import {makeSplatTestRandomScene, packSplatTestScene} from './reference/splat-test-scenes';

function makeSection() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const floatView = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const integerView = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const frame: GPUSplatFramePort = {
    cameraKind: 'slice',
    width: 3,
    height: 2,
    tileSize: 2,
    rowCount: 2,
    cameraParameters: floatView('camera', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    records: floatView('records', 2 * GPU_SPLAT_FRAME_RECORD_STRIDE),
    tileOffsets: integerView('tile-offsets', 3),
    sceneRows: integerView('scene-rows', 6),
    status: {
      count: integerView('pair-count', 1),
      requiredCount: integerView('required-count', 1),
      precisionCullCount: integerView('frame-precision-culls', 1),
      overflow: integerView('frame-overflow', 1)
    }
  };
  const props = {
    frame,
    scene: {
      positions: createTransientView(graph, 'positions', 'float32x3', 2),
      scales: createTransientView(graph, 'scales', 'float32x3', 2),
      rotations: createTransientView(graph, 'rotations', 'float32x4', 2),
      opacities: floatView('opacities', 2),
      colors: createTransientView(graph, 'source-colors', 'unorm8x4', 2),
      semanticIds: integerView('source-classes', 2)
    },
    parameters: floatView('parameters', GPU_SPLAT_CROSS_SECTION_PARAMETER_LENGTH),
    maximumTileSplats: 2,
    output: {
      fieldDensity: floatView('fieldDensity', 6),
      occupancy: floatView('occupancy', 6),
      validity: integerView('validity', 6),
      colors: createTransientView(graph, 'colors', 'float32x4', 6),
      dominantFieldRows: integerView('dominant-rows', 6),
      dominantFieldSemanticIds: integerView('dominant-classes', 6),
      contributingCount: integerView('contributing-count', 6),
      status: {candidateOverflow: integerView('candidate-overflow', 1)}
    }
  } satisfies GPUSplatCrossSectionProps;
  return {graph, props, floatView, integerView};
}

it('refuses projected cameras and shapes above all shared image and walk caps', () => {
  const {props} = makeSection();
  for (const cameraKind of ['perspective', 'orthographic'] as const) {
    expect(() => new GPUSplatCrossSection({...props, frame: {...props.frame, cameraKind}})).toThrow(
      /^gpu-splat-cross-section frame\.cameraKind.*getSplatSliceCamera.*getSplatVerticalSectionCamera/
    );
  }
  for (const axis of ['width', 'height'] as const) {
    expect(
      () =>
        new GPUSplatCrossSection({
          ...props,
          frame: {...props.frame, [axis]: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1}
        })
    ).toThrow(new RegExp(`^gpu-splat-cross-section ${axis} must be an integer in \\[1, 8192\\]`));
  }
  expect(
    () =>
      new GPUSplatCrossSection({
        ...props,
        frame: {...props.frame, tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1}
      })
  ).toThrow(/^gpu-splat-cross-section frame\.tileSize must be an integer in \[1, 64\]/);
  expect(
    () =>
      new GPUSplatCrossSection({
        ...props,
        maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1
      })
  ).toThrow(/^gpu-splat-cross-section maximumTileSplats must be an integer in \[1, 65536\]/);
});

it('validates formats, lengths and required attributes and rejects all output aliasing', () => {
  const {graph, props, floatView, integerView} = makeSection();
  const {frame, output, scene} = props;
  function construct(overrides: Partial<GPUSplatCrossSectionProps>) {
    return () => new GPUSplatCrossSection({...props, ...overrides});
  }
  expect(
    construct({
      output: {...output, fieldDensity: output.validity as unknown as typeof output.fieldDensity}
    })
  ).toThrow(/^gpu-splat-cross-section output\.fieldDensity.*float32/);
  expect(
    construct({output: {...output, fieldDensity: floatView('short-fieldDensity', 1)}})
  ).toThrow(/^gpu-splat-cross-section output\.fieldDensity must have 6 rows/);
  expect(construct({parameters: floatView('short-parameters', 1)})).toThrow(
    /^gpu-splat-cross-section parameters must have 2 rows/
  );
  expect(construct({frame: {...frame, tileOffsets: integerView('short-offsets', 2)}})).toThrow(
    /^gpu-splat-cross-section frame\.tileOffsets must have 3 rows/
  );
  expect(construct({scene: {...scene, semanticIds: integerView('short-classes', 1)}})).toThrow(
    /^gpu-splat-cross-section scene\.semanticIds must have 2 rows/
  );
  expect(construct({scene: {...scene, colors: undefined}})).toThrow(
    /^gpu-splat-cross-section scene\.colors must be given/
  );
  expect(construct({scene: {...scene, semanticIds: undefined}})).toThrow(
    /^gpu-splat-cross-section scene\.semanticIds must be given/
  );
  expect(
    construct({output: {...output, status: {candidateOverflow: integerView('long-status', 2)}}})
  ).toThrow(/^gpu-splat-cross-section output\.status\.candidateOverflow must have 1 rows/);
  expect(construct({output: {...output, validity: frame.sceneRows}})).toThrow(
    /^gpu-splat-cross-section outputs must not share buffers with inputs: output\.validity conflicts with frame\.sceneRows/
  );
  expect(
    construct({output: {...output, status: {candidateOverflow: frame.status.overflow}}})
  ).toThrow(
    /^gpu-splat-cross-section outputs must not share buffers with inputs: output\.status\.candidateOverflow conflicts with frame\.status\.overflow/
  );
  expect(
    construct({
      output: {
        ...output,
        status: {
          candidateOverflow: output.status.candidateOverflow,
          overflow: frame.status.overflow
        } as typeof output.status
      }
    })
  ).toThrow(
    /^gpu-splat-cross-section output\.status\.overflow is unsupported; accepted fields are candidateOverflow$/
  );
  expect(construct({output: {...output, contributingCount: output.validity}})).toThrow(
    /^gpu-splat-cross-section output\.contributingCount must use a different buffer from output\.validity/
  );
  const rotationAlias = graph.createDataView(scene.rotations.buffer, {
    format: 'float32',
    length: 6
  });
  expect(construct({output: {...output, fieldDensity: rotationAlias}})).toThrow(
    /^gpu-splat-cross-section outputs must not share buffers with inputs: output\.fieldDensity conflicts with scene\.rotations/
  );
});

it('snapshots nested ports and emits an audited single walk with the exact node estimate', () => {
  const {graph, props, integerView} = makeSection();
  const section = new GPUSplatCrossSection(props);
  // Capture the first declaration from a separate graph with the same names and shapes.
  const before = makeSection();
  const sourcesBefore = getParsedKernelSources(
    new GPUSplatCrossSection(before.props).getCommandNodes(before.graph)
  );
  props.frame.width = 9;
  props.frame.cameraKind = 'perspective';
  props.frame.status.overflow = integerView('changed-overflow', 1);
  props.scene.semanticIds = integerView('changed-classes', 3);
  props.output.contributingCount = integerView('changed-count', 3);
  props.output.status.candidateOverflow = integerView('changed-status', 3);
  props.maximumTileSplats = 0;
  const nodes = section.getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  expect(sources.configurations.map(kernel => kernel.source)).toEqual(
    sourcesBefore.configurations.map(kernel => kernel.source)
  );
  expect(nodes.map(node => node.id)).toEqual([
    'gpu-splat-cross-section-reset-overflow',
    'gpu-splat-cross-section-tile-overflow',
    'gpu-splat-cross-section-composite',
    'gpu-splat-cross-section-publish'
  ]);
  expect(nodes).toHaveLength(section.estimatedCommandNodeCount);
  for (const node of nodes) {
    for (const {source, constants} of sources.getConfigurations(node.id)) {
      expect(auditWGSLModule(source, constants), node.id).toEqual([]);
    }
  }
  const resources = nodes
    .flatMap(node => node.resources ?? [])
    .map(resource =>
      'buffer' in resource && 'rowByteLength' in resource.buffer
        ? resource.buffer.buffer
        : undefined
    );
  expect(resources).not.toContain(props.frame.status.overflow.buffer);
  expect(resources).not.toContain(props.scene.semanticIds.buffer);
  expect(resources).not.toContain(props.output.contributingCount.buffer);
  expect(resources).not.toContain(props.output.status.candidateOverflow.buffer);
});

it.each([
  'complete',
  'candidateOverflow',
  'unresolvedCount'
] as const)('rejects non-enumerable and inherited frame.status.%s before narrowing the status map', name => {
  const {props, integerView} = makeSection();
  const value = integerView(`frame-${name}`, 1);
  const own = Object.defineProperty({...props.frame.status}, name, {value});
  const inherited = Object.assign(Object.create({[name]: value}), props.frame.status) as typeof own;
  for (const status of [own, inherited]) {
    expect(() => new GPUSplatCrossSection({...props, frame: {...props.frame, status}})).toThrow(
      new RegExp(
        `^gpu-splat-cross-section frame\\.status\\.${name} is unsupported; use frame\\.status\\.overflow for capacity and frame\\.status\\.precisionCullCount for projection precision$`
      )
    );
  }
});

it('rejects hidden and inherited writable completion certificates', () => {
  const {props, integerView} = makeSection();
  const complete = integerView('complete', 1);
  const own = Object.defineProperty({...props.output.status}, 'complete', {value: complete});
  const inherited = Object.assign(Object.create({complete}), props.output.status) as typeof own;
  for (const status of [own, inherited]) {
    expect(() => new GPUSplatCrossSection({...props, output: {...props.output, status}})).toThrow(
      /^gpu-splat-cross-section output\.status\.complete is unsupported; accepted fields are candidateOverflow$/
    );
  }
});

it('validates the scene format and ownership even when only scalar section rasters are requested', () => {
  const {graph, props} = makeSection();
  const output = {
    fieldDensity: props.output.fieldDensity,
    occupancy: props.output.occupancy,
    validity: props.output.validity,
    status: props.output.status
  };
  const badScene = {
    ...props.scene,
    opacities: props.scene.positions as unknown as typeof props.scene.opacities
  };
  expect(() => new GPUSplatCrossSection({...props, scene: badScene, output})).toThrow(
    /^gpu-splat-cross-section scene\.opacities.*float32/
  );
  const foreign = new GPUSplatCrossSection({...props, scene: makeSection().props.scene, output});
  expect(() => foreign.getCommandNodes(graph)).toThrow(/views must belong to the target graph/);
});

it('declares an empty walk without binding an end-of-buffer pair view', () => {
  const {graph, props, integerView} = makeSection();
  const backing = integerView('pair-backing', 1);
  const sceneRows = graph.createDataView(backing.buffer, {
    format: 'uint32',
    length: 0,
    byteOffset: 4
  });
  const section = new GPUSplatCrossSection({...props, frame: {...props.frame, sceneRows}});
  expect(section.getCommandNodes(graph)).toHaveLength(3);

  const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const foreignSceneRows = createTransientView(foreignGraph, 'foreign-empty-pairs', 'uint32', 0);
  const foreign = new GPUSplatCrossSection({
    ...props,
    frame: {...props.frame, sceneRows: foreignSceneRows}
  });
  expect(() => foreign.getCommandNodes(graph)).toThrow(/views must belong to the target graph/);
});

it('keeps the walk and publication configurations identical across convenience thresholds', async () => {
  async function record(minimumAlpha: number, minimumOpacity: number) {
    const {graph, props} = makeSection();
    const section = new GPUSplatCrossSection({
      ...props,
      parameters: undefined,
      minimumAlpha,
      minimumOpacity
    });
    const nodes = section.getCommandNodes(graph);
    expect(nodes).toHaveLength(section.estimatedCommandNodeCount);
    const upload = nodes.find(node => node.id.endsWith('-settings-upload'));
    if (upload?.type !== 'copy') throw new Error('Missing section settings upload');
    const createBuffer = vi.spyOn(graph.device, 'createBuffer');
    const executable = upload.compile({device: graph.device});
    try {
      expect(createBuffer).toHaveBeenCalledTimes(1);
      const bytes = await createBuffer.mock.results[0].value.readAsync();
      expect([...new Float32Array(bytes.buffer, bytes.byteOffset, 2)]).toEqual([
        Math.fround(minimumAlpha),
        Math.fround(minimumOpacity)
      ]);
    } finally {
      executable.destroy?.();
      createBuffer.mockRestore();
      graph.device.destroy();
    }
    return getParsedKernelSources(nodes);
  }
  const first = await record(0.2, 0.1);
  const second = await record(0.4, 0.3);
  for (const suffix of ['composite', 'publish']) {
    const name = `gpu-splat-cross-section-${suffix}`;
    expect(first.getConfigurations(name).map(kernel => kernel.configurationKey)).toEqual(
      second.getConfigurations(name).map(kernel => kernel.configurationKey)
    );
  }
});

it('packs settings and decodes the sampled slice pose in float64', () => {
  expect(Array.from(getGPUSplatCrossSectionParameterValues())).toEqual([
    Math.fround(1 / 255),
    Math.fround(1 / 255)
  ]);
  expect(() => getGPUSplatCrossSectionParameterValues({minimumAlpha: NaN})).toThrow(
    /^gpu-splat-cross-section minimumAlpha must be a finite number in \[0, 1\]/
  );
  expect(() => getGPUSplatCrossSectionParameterValues({minimumOpacity: 1.01})).toThrow(
    /^gpu-splat-cross-section minimumOpacity must be a finite number in \[0, 1\]/
  );
  const camera = getSplatSliceCamera({
    origin: [16_777_216.25, 8, 10],
    columnDirection: [0, 1, 0],
    rowDirection: [0, 0, -1],
    pixelSize: 0.5
  });
  expect(
    getGPUSplatCrossSectionPosition(
      {
        ...camera,
        pixelSize: [0.5, 0.25],
        principalPoint: [1, 2]
      },
      2,
      3
    )
  ).toEqual([16_777_216, 8.75, 9.625]);
});

it('round-trips the pixel centre through the packed pose, principal point and reciprocal scale', () => {
  const cosine = Math.fround(Math.SQRT1_2);
  const camera = {
    kind: 'slice',
    viewMatrix: [cosine, cosine, 0, 0, -cosine, cosine, 0, 0, 0, 0, 1, 0, -4096, 0, 0, 1],
    pixelSize: [0.3, 0.7],
    principalPoint: [0.1, 0.2]
  } as const;
  const [east, north, elevation] = getGPUSplatCrossSectionPosition(camera, 0, 0);
  const packed = getGPUSplatCameraParameterValues(camera);
  const column = (packed[0] * east + packed[4] * north + packed[12]) * packed[16] + packed[18];
  const row = (packed[1] * east + packed[5] * north + packed[13]) * packed[17] + packed[19];
  // The float64 transform subtracts a translation of 4096 before the scale of about 3.33.
  expect(Math.abs(column - 0.5), `reprojected column ${column}`).toBeLessThanOrEqual(1e-11);
  expect(Math.abs(row - 0.5), `reprojected row ${row}`).toBeLessThanOrEqual(1e-11);
  expect(elevation).toBe(0);
});

it('matches the generated direct 3D oracle from the seeded slice contribution list', () => {
  const camera = getSplatSliceCamera({
    origin: [-1.85, 3.4, 1.75],
    columnDirection: [0.6, 0.8, 0],
    rowDirection: [0, 0, -1],
    pixelSize: 0.4
  });
  const reference = computeSplatFrameOnCPU(packSplatTestScene(makeSplatTestRandomScene()), camera, {
    width: 13,
    height: 9,
    tileSize: 8,
    supportSigma: 8
  });
  const composites = compositeSplatImageOnCPU(reference, {minimumAlpha: 1e-7});
  expect(fieldOracle.density).toHaveLength(composites.length);
  // Every omitted tail is at most 1e-7 in a 200-row scene.
  for (const [pixel, composite] of composites.entries()) {
    const density = composite.contributions.reduce((sum, {alpha}) => sum + alpha, 0);
    expect(Math.abs(density - fieldOracle.density[pixel]), `pixel ${pixel}`).toBeLessThan(2e-5);
  }
});
