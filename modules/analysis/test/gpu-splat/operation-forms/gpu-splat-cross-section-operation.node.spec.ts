// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  GPUGraph,
  GPUGraphCompiler
} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatCrossSectionOperation,
  type SplatCrossSectionOperationProps
} from '../../../src/splat-analysis/operation-forms/index';
import {
  snapshotSplatFrameStatus,
  snapshotSplatInputStatus
} from '../../../src/splat-analysis/operations/splat-frame-port';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {getSectionOperationProps} from './splat-cross-section-operation-fixture';
import {
  FULL_SECTION_TILES,
  measureSectionOnCPU,
  MISSING_SECTION_ROW,
  projectSectionRecords,
  SECTION_OCCUPANCY_EXACT,
  SECTION_THRESHOLD_GAUSSIANS
} from './splat-cross-section-reference';

it('declares the direct section raster formats, shapes and named frame status', () => {
  const props = getSectionOperationProps();
  const operation = new GPUSplatCrossSectionOperation(props);
  expect(operation.inputs).toEqual({
    cameraParameters: 'camera',
    records: 'projectedGaussians',
    tileOffsets: 'tileOffsets',
    sceneRows: 'tileSceneRows',
    frameCount: 'livePairs',
    frameRequiredCount: 'requiredPairs',
    frameOverflow: 'pairCapacityLoss',
    framePrecisionCullCount: 'precisionCulls',
    frameInvalidCount: 'invalidGaussians',
    parameters: 'sectionThresholds',
    positions: 'positions',
    scales: 'scales',
    rotations: 'rotations',
    opacities: 'opacities',
    sceneColors: 'rgba',
    semanticIds: 'classes',
    mask: 'mask'
  });
  expect(operation.outputs).toEqual({
    fieldDensity: {value: 'sectionDensity', format: 'float32', length: 6},
    occupancy: {value: 'sectionOccupancy', format: 'float32', length: 6},
    validity: {value: 'sectionValidity', format: 'uint32', length: 6},
    colors: {value: 'sectionColors', format: 'float32x4', length: 6},
    dominantFieldRows: {value: 'sectionRows', format: 'uint32', length: 6},
    dominantFieldSemanticIds: {value: 'sectionClasses', format: 'uint32', length: 6},
    contributingCount: {value: 'sectionContributors', format: 'uint32', length: 6},
    candidateOverflow: {value: 'sectionLoss', format: 'uint32', length: 1}
  });
  props.frame.status.count = 'other-count';
  props.frame.width = 42;
  props.scene!.colors = 'other-colors';
  props.output.status.candidateOverflow = 'other-loss';
  expect(operation.inputs['frameCount']).toBe('livePairs');
  expect(operation.inputs['sceneColors']).toBe('rgba');
  expect(operation.getOutput('fieldDensity')?.length).toBe(6);
  expect(operation.getOutput('candidateOverflow')?.value).toBe('sectionLoss');
});

it('permits a frame-only section and sizes departures from the full optional layout', () => {
  const {frame, output} = getSectionOperationProps();
  delete frame.status.invalidCount;
  const operation = new GPUSplatCrossSectionOperation({
    frame: {...frame, rowCount: 0},
    output: {
      fieldDensity: output.fieldDensity,
      occupancy: output.occupancy,
      validity: output.validity,
      status: output.status
    }
  });
  expect(operation.id).toBe('gpu-splat-cross-section');
  expect(Object.keys(operation.inputs)).toEqual([
    'cameraParameters',
    'records',
    'tileOffsets',
    'sceneRows',
    'frameCount',
    'frameRequiredCount',
    'frameOverflow',
    'framePrecisionCullCount'
  ]);
  expect(Object.keys(operation.outputs)).toEqual([
    'fieldDensity',
    'occupancy',
    'validity',
    'candidateOverflow'
  ]);
});

it('reports every construction refusal with the operation ID and the affected setting', () => {
  const props = getSectionOperationProps();
  const {frame, scene, output} = props;
  const construct = (overrides: Partial<SplatCrossSectionOperationProps>) => () =>
    new GPUSplatCrossSectionOperation({...props, ...overrides});
  expect(construct({frame: undefined})).toThrow('section frame must be given');
  expect(construct({output: undefined})).toThrow('section output must be given');
  expect(construct({scene: 'scene' as unknown as typeof scene})).toThrow(
    'section scene must be an object when supplied'
  );
  expect(construct({frame: {...frame, status: undefined!}})).toThrow(
    'section frame.status must be given as an object'
  );
  expect(construct({output: {...output, status: undefined!}})).toThrow(
    'section output.status must be given as an object'
  );
  const frameStatus = {...frame.status, complete: 'frameComplete'};
  expect(construct({frame: {...frame, status: frameStatus}})).toThrow(
    'section frame.status.complete is unsupported'
  );
  const outputStatus = {...output.status, complete: 'sectionComplete'};
  expect(construct({output: {...output, status: outputStatus}})).toThrow(
    'section output.status.complete is unsupported'
  );
  expect(construct({frame: {...frame, cameraKind: 'orthographic'}})).toThrow(
    'section frame.cameraKind must be slice'
  );
  expect(construct({frame: {...frame, width: 8193}})).toThrow(
    'section width must be an integer in [1, 8192]'
  );
  expect(construct({frame: {...frame, height: 0}})).toThrow(
    'section height must be an integer in [1, 8192]'
  );
  expect(construct({frame: {...frame, tileSize: 65}})).toThrow(
    'section frame.tileSize must be an integer in [1, 64]'
  );
  expect(construct({frame: {...frame, rowCount: -1}})).toThrow(
    'section frame.rowCount must be an integer in [0, 4294967295]'
  );
  expect(construct({maximumTileSplats: 65537})).toThrow(
    'section maximumTileSplats must be an integer in [1, 65536]'
  );
  expect(construct({parameters: undefined, minimumAlpha: NaN})).toThrow(
    'section minimumAlpha must be a finite number in [0, 1]'
  );
  expect(construct({parameters: undefined, minimumOpacity: 2})).toThrow(
    'section minimumOpacity must be a finite number in [0, 1]'
  );
  expect(construct({parameters: undefined, minimumAlpha: 0, minimumOpacity: 1})).not.toThrow();
  expect(construct({scene: undefined})).toThrow(
    'section scene must be given for colors or dominantFieldSemanticIds'
  );
  expect(construct({scene: {...scene!, colors: undefined}})).toThrow(
    'section scene.colors must be given for output.colors'
  );
  expect(construct({scene: {...scene!, semanticIds: undefined}})).toThrow(
    'section scene.semanticIds must be given for output.dominantFieldSemanticIds'
  );
  expect(construct({frame: {...frame, status: {...frame.status, precisionCullCount: ''}}})).toThrow(
    'section inputs.framePrecisionCullCount must be a non-empty graph value name'
  );
  expect(construct({output: {...output, fieldDensity: ''}})).toThrow(
    'section outputs.fieldDensity.value must be a non-empty graph value name'
  );
  expect(construct({output: {...output, occupancy: output.fieldDensity}})).toThrow(
    'section outputs.occupancy must name a graph value ("sectionDensity") that no other port uses'
  );
  expect(construct({output: {...output, validity: frame.status.count}})).toThrow(
    'section outputs.validity must name a graph value ("livePairs") that no other port uses'
  );
});

it('retains named producer diagnostics and rejects a hidden completeness certificate', () => {
  const props = getSectionOperationProps();
  const diagnostic = {value: 'flags', format: 'uint32' as const};
  props.frame.status['pixelFlags'] = diagnostic;
  const operation = new GPUSplatCrossSectionOperation(props);
  diagnostic.value = 'changed';
  expect(operation.inputs['frame.status.pixelFlags']).toBe('flags');

  const hideCertificate = <Status extends object>(status: Status) =>
    new Proxy(status, {
      get: (record, field) =>
        field === 'complete' ? 'hidden-certificate' : Reflect.get(record, field)
    });
  props.frame.status = hideCertificate(props.frame.status);
  const message = 'section frame.status.complete must be enumerated; expose the producer keys';
  expect(() => new GPUSplatCrossSectionOperation(props)).toThrow(message);
  expect(() => snapshotSplatFrameStatus('section', hideCertificate({}))).toThrow(message);
});

it('rejects inputIncomplete on both frame routes and probes it for consumers that accept it', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const inputIncomplete = createTransientView(graph, 'input-incomplete', 'uint32', 1);
    const overflow = createTransientView(graph, 'frame-overflow', 'uint32', 1);
    const props = getSectionOperationProps();
    const namedStatus = {...props.frame.status, inputIncomplete: 'incomplete'};
    const directStatus = {overflow, inputIncomplete};
    const unsupported = 'section frame.status.inputIncomplete is unsupported';
    expect(
      () =>
        new GPUSplatCrossSectionOperation({...props, frame: {...props.frame, status: namedStatus}})
    ).toThrow(unsupported);
    expect(() => snapshotSplatFrameStatus('section', directStatus)).toThrow(unsupported);
    expect(
      snapshotSplatInputStatus('consumer', 'input.status', directStatus, [
        'overflow',
        'inputIncomplete'
      ])
    ).toEqual(directStatus);

    const hideLoss = <Status extends object>(status: Status, value: unknown) =>
      new Proxy(status, {
        get: (record, field) => (field === 'inputIncomplete' ? value : Reflect.get(record, field))
      });
    const hiddenNames = hideLoss(props.frame.status, 'incomplete');
    const hiddenViews = hideLoss({}, inputIncomplete);
    expect(
      () =>
        new GPUSplatCrossSectionOperation({...props, frame: {...props.frame, status: hiddenNames}})
    ).toThrow('section frame.status.inputIncomplete must be enumerated');
    expect(() => snapshotSplatFrameStatus('section', hiddenViews)).toThrow(
      'section frame.status.inputIncomplete must be enumerated'
    );
    expect(() =>
      snapshotSplatInputStatus('consumer', 'input.status', hiddenViews, ['inputIncomplete'])
    ).toThrow('consumer input.status.inputIncomplete must be enumerated');
  } finally {
    device.destroy();
  }
});

it('accepts class-backed frame status on both routes and retains actual diagnostics', () => {
  function makeClassStatus<Value>(fields: {
    count: Value;
    requiredCount: Value;
    overflow: Value;
    precisionCullCount: Value;
    pixelFlags: Value;
  }) {
    class FrameStatus {
      [field: string]: Value;

      get count() {
        return fields.count;
      }
      get requiredCount() {
        return fields.requiredCount;
      }
      get overflow() {
        return fields.overflow;
      }
      get precisionCullCount() {
        return fields.precisionCullCount;
      }
      get pixelFlags() {
        return fields.pixelFlags;
      }
    }
    return new FrameStatus();
  }

  const props = getSectionOperationProps();
  const names = makeClassStatus({...props.frame.status, pixelFlags: 'pixelFlags'});
  props.frame.status = names;
  const operation = new GPUSplatCrossSectionOperation(props);
  expect(operation.inputs['frameCount']).toBe('livePairs');
  expect(operation.inputs['frame.status.pixelFlags']).toBe('pixelFlags');
  expect(Object.hasOwn(operation.inputs, 'frame.status.constructor')).toBe(false);
  Object.defineProperty(names, 'constructor', {value: 'constructorFlags'});
  expect(new GPUSplatCrossSectionOperation(props).inputs['frame.status.constructor']).toBe(
    'constructorFlags'
  );

  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const views = {
      count: createTransientView(graph, 'count', 'uint32', 1),
      requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
      overflow: createTransientView(graph, 'overflow', 'uint32', 1),
      precisionCullCount: createTransientView(graph, 'precision-cull-count', 'uint32', 1),
      pixelFlags: createTransientView(graph, 'flags', 'uint32', 2)
    };
    const status = makeClassStatus(views);
    expect(snapshotSplatFrameStatus('section', status)).toEqual(views);
    Object.defineProperty(status, 'constructor', {value: views.pixelFlags});
    expect(snapshotSplatFrameStatus('section', status)['constructor']).toBe(views.pixelFlags);
  } finally {
    device.destroy();
  }
});

it('lowers to the direct section passes with distinct scratch IDs and checked frame layouts', () => {
  const device = createNullWebGPUDevice();
  const compile = (
    recordCount: number,
    countFormat: 'float32' | 'uint32',
    destinations?: {fieldDensity: string; occupancy: string}
  ) => {
    const {frame, output} = getSectionOperationProps();
    delete frame.status.invalidCount;
    frame.status['pixelFlags'] = {value: 'pixelFlags', format: 'float32x2'};
    const operation = new GPUSplatCrossSectionOperation({
      id: 'section',
      frame,
      output: {
        fieldDensity: destinations?.fieldDensity ?? output.fieldDensity,
        occupancy: destinations?.occupancy ?? output.occupancy,
        validity: output.validity,
        status: output.status
      }
    });
    const graph = new GPUGraph();
    graph.vector(frame.cameraParameters, 'float32', 24);
    graph.vector(frame.records, 'float32', recordCount);
    graph.vector(frame.tileOffsets, 'uint32', 3);
    graph.vector(frame.sceneRows, 'uint32', 7);
    graph.vector(frame.status.count, countFormat, 1);
    graph.vector(frame.status.requiredCount, 'uint32', 1);
    graph.vector(frame.status.overflow, 'uint32', 1);
    graph.vector(frame.status.precisionCullCount, 'uint32', 1);
    graph.vector('pixelFlags', 'float32x2', 6);
    graph.add(operation);
    try {
      const {lowering} = new GPUGraphCompiler(device).compile(graph);
      expect(operation.getOutput('fieldDensity')?.value).toBe(
        destinations?.fieldDensity ?? output.fieldDensity
      );
      expect(operation.getOutput('occupancy')?.value).toBe(
        destinations?.occupancy ?? output.occupancy
      );
      return lowering.nodes.map(node => node.nodeId);
    } finally {
      operation.destroy();
    }
  };
  try {
    expect(compile(16, 'uint32')).toEqual(
      expect.arrayContaining([
        'section-settings-upload',
        'section-reset-overflow',
        'section-composite',
        'section-publish'
      ])
    );
    expect(
      compile(16, 'uint32', {
        fieldDensity: 'section-pixel-state',
        occupancy: 'section-settings'
      })
    ).toEqual(
      expect.arrayContaining([
        'section-internal-settings-upload',
        'section-composite',
        'section-publish'
      ])
    );
    expect(() => compile(15, 'uint32')).toThrow('section frame.records must have 16 rows');
    expect(() => compile(16, 'float32')).toThrow(
      'section port "frameCount" (graph value "livePairs") must have format uint32, not float32'
    );
  } finally {
    device.destroy();
  }
});

it('derives the slice records and hand-checks field, occupancy, color and live-prefix semantics', () => {
  const offPlaneWeight = Math.exp(-0.5) / 2;
  expect(Array.from(projectSectionRecords())).toEqual([
    0.5,
    0.5,
    0,
    0.25,
    0,
    1,
    1,
    8,
    0.5,
    0.5,
    -1,
    0.25,
    0,
    1,
    Math.fround(offPlaneWeight),
    8
  ]);
  const full = measureSectionOnCPU(FULL_SECTION_TILES);
  expect(full.validity).toEqual([1, 1, 1, 1, 1, 1]);
  expect(full.contributingCount).toEqual([2, 2, 1, 1, 1, 1]);
  expect(full.dominantFieldRows).toEqual([0, 0, 0, 0, 0, 0]);
  expect(full.dominantFieldSemanticIds).toEqual([17, 17, 17, 17, 17, 17]);
  expect(full.fieldDensity[0]).toBeCloseTo(1 + offPlaneWeight, 12);
  expect(full.occupancy[0]).toBeCloseTo(0.99 + 0.01 * offPlaneWeight, 12);
  expect(full.colors[0]).toBeCloseTo(1 / (1 + offPlaneWeight), 12);
  expect(full.colors[2]).toBeCloseTo(offPlaneWeight / (1 + offPlaneWeight), 12);
  expect(full.fieldDensity[5]).toBeCloseTo(Math.exp(-1), 12);
  const framePrefix = measureSectionOnCPU([[0], []]);
  expect(framePrefix.validity).toEqual([1, 1, 0, 1, 1, 0]);
  expect(framePrefix.dominantFieldRows).toEqual([
    0,
    0,
    MISSING_SECTION_ROW,
    0,
    0,
    MISSING_SECTION_ROW
  ]);
  expect(framePrefix.dominantFieldSemanticIds).toEqual([
    17,
    17,
    MISSING_SECTION_ROW,
    17,
    17,
    MISSING_SECTION_ROW
  ]);
  expect(framePrefix.colors.slice(8, 12)).toEqual([0, 0, 0, 0]);
  const walkPrefix = measureSectionOnCPU(FULL_SECTION_TILES, 1);
  expect(walkPrefix.validity).toEqual([1, 1, 0, 0, 0, 0]);
  expect(walkPrefix.dominantFieldRows).toEqual([1, 1, ...Array(4).fill(MISSING_SECTION_ROW)]);
  expect(walkPrefix.dominantFieldSemanticIds).toEqual([
    92,
    92,
    ...Array(4).fill(MISSING_SECTION_ROW)
  ]);
});

it('separates the alpha threshold from the occupancy threshold', () => {
  const tiles = [
    [0, 1],
    [0, 1]
  ];
  const evaluate = (minimumOpacity: number) =>
    measureSectionOnCPU(tiles, 4096, SECTION_THRESHOLD_GAUSSIANS, {
      minimumAlpha: 0.2,
      minimumOpacity
    });
  const valid = evaluate(0.5);
  expect(valid.validity[0]).toBe(1);
  expect(valid.fieldDensity[0]).toBeCloseTo(0.6, 12);
  expect(valid.occupancy[0]).toBeCloseTo(SECTION_OCCUPANCY_EXACT, 12);
  expect(valid.contributingCount[0]).toBe(2);
  const invalid = evaluate(0.6);
  expect(invalid.validity[0]).toBe(0);
  expect(invalid.fieldDensity[0]).toBe(0);
  expect(invalid.occupancy[0]).toBe(0);
  expect(invalid.contributingCount[0]).toBe(0);
});
