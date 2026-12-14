// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {packGPUPinholeRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import {
  getDepthReprojectionProjectWGSL,
  getDepthReprojectionResolveWGSL
} from '../../../src/raster-analysis/depth-reprojection/depth-reprojection-kernels';
import {
  GPUDepthReprojection,
  GPUDepthReprojectionOperation,
  getGPUDepthReprojectionParameterValues,
  type DepthReprojectionOperationProps,
  type GPUDepthReprojectionProps
} from '../../../src/raster-analysis/depth-reprojection/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {installInterpreterFixes} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  MISSING_AGE,
  REFLECTED_POSE,
  ROW_GRAM_ONLY_POSE,
  SHEARED_POSE,
  UNIT_CAMERAS,
  atPixelBoundary,
  clippedDepthStep,
  depthStep,
  disjointSourceRay,
  equalCollision,
  makeFrameGapScene,
  magnifiedDepthStep,
  independentFocalEdge,
  missingBorder,
  narrowSourceInterval,
  nearCollision,
  nearRigidSourceRay,
  offAxisTie,
  openSourceEdge,
  referenceDepthReprojection,
  rolledPlane,
  seededRollScenes,
  rotatedCollision,
  shiftedPrincipalPoints,
  sparsePlane,
  translatedAxialTie,
  translatedPixelBoundary,
  translatedPlane,
  translation
} from './depth-reprojection-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(maximum = false) {
  const context = createKernelAuditContext('depth-reprojection');
  const {view} = context;
  devices.push(context.device);
  const grid = maximum ? {width: 4096, height: 2048} : {width: 3, height: 2};
  const outputGrid = maximum ? grid : {width: 4, height: 2};
  const sourceLength = grid.width * grid.height;
  const outputLength = outputGrid.width * outputGrid.height;
  const props: GPUDepthReprojectionProps = {
    id: 'reprojection-check',
    grid,
    outputGrid,
    input: {
      id: 'previous',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', sourceLength)},
      validity: view('uint32', sourceLength)
    },
    parameters: view('float32', 9),
    previousToCurrent: view('float32', 12),
    previousToCurrentValidity: view('uint32', 1),
    previousAge: view('uint32', sourceLength),
    frameGap: view('uint32', 1),
    freshDepth: {
      id: 'fresh',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', outputLength)},
      validity: view('uint32', outputLength)
    },
    fillRadius: 4,
    output: {
      depth: view('float32', outputLength),
      validity: view('uint32', outputLength),
      age: view('uint32', outputLength),
      pixelStatus: view('uint32', outputLength),
      propagatedFraction: view('float32', outputLength),
      status: {approximation: view('uint32', 1)}
    }
  };
  return {...context, props};
}

type Fixture = ReturnType<typeof fixture>;
type Refusal = {
  name: string;
  changes: (context: Fixture) => Partial<GPUDepthReprojectionProps>;
  message: RegExp;
};

const refusals: readonly Refusal[] = [
  {
    name: 'missing grid',
    changes: () => ({grid: undefined}),
    message: /grid must declare width and height/
  },
  {
    name: 'zero grid width',
    changes: () => ({grid: {width: 0, height: 2}}),
    message: /grid\.width.*1.*4096/
  },
  {
    name: 'large grid height',
    changes: () => ({grid: {width: 2, height: 4097}}),
    message: /grid\.height.*1.*4096/
  },
  {
    name: 'large grid',
    changes: () => ({grid: {width: 4096, height: 2049}}),
    message: /grid pixel count.*8388608/
  },
  {
    name: 'fractional output width',
    changes: () => ({outputGrid: {width: 1.5, height: 2}}),
    message: /outputGrid\.width.*1.*4096/
  },
  {
    name: 'large output grid',
    changes: () => ({outputGrid: {width: 4096, height: 2049}}),
    message: /outputGrid pixel count.*8388608/
  },
  {name: 'negative fill radius', changes: () => ({fillRadius: -1}), message: /fillRadius.*0.*4/},
  {name: 'large fill radius', changes: () => ({fillRadius: 5}), message: /fillRadius.*0.*4/},
  {
    name: 'geographic coordinates',
    changes: () => ({
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
    }),
    message: /spatialContext.*longitude-latitude/
  },
  {
    name: 'kilometer units',
    changes: () => ({
      spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'kilometers'}
    }),
    message: /spatialContext native metrics must use native or meters units/
  },
  {
    name: 'geodetic datum',
    changes: () => ({
      spatialContext: {coordinateSpace: 'planar', metric: 'native', datum: 'WGS84'}
    }),
    message: /spatialContext.*local camera/
  },
  {
    name: 'missing depth band',
    changes: () => ({input: undefined}),
    message: /input must be a depth band/
  },
  {
    name: 'integer depth format',
    changes: ({props}) => ({
      input: {...props.input, format: 'uint32'} as unknown as GPUDepthReprojectionProps['input']
    }),
    message: /input\.format.*float32/
  },
  {
    name: 'missing depth storage',
    changes: ({props}) => ({input: {...props.input, storage: undefined as never}}),
    message: /input\.storage must be a buffer/
  },
  {
    name: 'nonidentity depth calibration',
    changes: ({props}) => ({input: {...props.input, scale: 2}}),
    message: /input\.scale.*input\.offset.*identity/
  },
  {
    name: 'finite no-data value',
    changes: ({props}) => ({input: {...props.input, noDataValue: 5}}),
    message: /input\.noDataValue.*validity/
  },
  {
    name: 'short depth view',
    changes: ({props, view}) => ({
      input: {...props.input, storage: {kind: 'buffer', values: view('float32', 5)}}
    }),
    message: /input\.storage\.values.*6 rows/
  },
  {
    name: 'short depth validity',
    changes: ({props, view}) => ({input: {...props.input, validity: view('uint32', 5)}}),
    message: /input\.validity.*6 rows/
  },
  {
    name: 'short parameters',
    changes: ({view}) => ({parameters: view('float32', 8)}),
    message: /parameters.*9 rows/
  },
  {
    name: 'integer parameters',
    changes: ({view}) => ({parameters: view('uint32', 9) as unknown as GraphDataView<'float32'>}),
    message: /parameters.*packed.*float32/
  },
  {
    name: 'short pose',
    changes: ({view}) => ({previousToCurrent: view('float32', 11)}),
    message: /previousToCurrent.*12 rows/
  },
  {
    name: 'pose without storage usage',
    changes: ({graph}) => {
      const buffer = graph.importBuffer({
        id: 'without-storage',
        byteLength: 48,
        usage: Buffer.COPY_DST
      });
      return {previousToCurrent: graph.createDataView(buffer, {format: 'float32', length: 12})};
    },
    message: /previousToCurrent.*Buffer\.STORAGE/
  },
  {
    name: 'pose validity array',
    changes: ({view}) => ({previousToCurrentValidity: view('uint32', 2)}),
    message: /previousToCurrentValidity.*1 row/
  },
  {
    name: 'wrong previous age length',
    changes: ({view}) => ({previousAge: view('uint32', 8)}),
    message: /previousAge.*6 rows/
  },
  {
    name: 'missing frame gap',
    changes: () => ({frameGap: undefined as never}),
    message: /frameGap.*packed view/
  },
  {
    name: 'frame gap array',
    changes: ({view}) => ({frameGap: view('uint32', 2)}),
    message: /frameGap.*1 row/
  },
  {
    name: 'floating-point frame gap',
    changes: ({view}) => ({frameGap: view('float32', 1) as unknown as GraphDataView<'uint32'>}),
    message: /frameGap.*packed.*uint32/
  },
  {
    name: 'wrong fresh grid',
    changes: ({props}) => ({freshDepth: props.input}),
    message: /freshDepth\.storage\.values.*8 rows/
  },
  {
    name: 'missing output',
    changes: () => ({output: undefined}),
    message: /output must supply depth, validity, age, pixelStatus and propagatedFraction/
  },
  {
    name: 'short output depth',
    changes: ({props, view}) => ({output: {...props.output, depth: view('float32', 7)}}),
    message: /output\.depth.*8 rows/
  },
  {
    name: 'short output age',
    changes: ({props, view}) => ({output: {...props.output, age: view('uint32', 7)}}),
    message: /output\.age.*8 rows/
  },
  {
    name: 'short output pixel status',
    changes: ({props, view}) => ({output: {...props.output, pixelStatus: view('uint32', 7)}}),
    message: /output\.pixelStatus.*8 rows/
  },
  {
    name: 'short output validity',
    changes: ({props, view}) => ({output: {...props.output, validity: view('uint32', 7)}}),
    message: /output\.validity.*8 rows/
  },
  {
    name: 'short output propagated fraction',
    changes: ({props, view}) => ({
      output: {...props.output, propagatedFraction: view('float32', 7)}
    }),
    message: /output\.propagatedFraction.*8 rows/
  },
  {
    name: 'null status map',
    changes: ({props}) => ({output: {...props.output, status: null as never}}),
    message: /output\.status must map approximation/
  },
  {
    name: 'approximation array',
    changes: ({props, view}) => ({
      output: {...props.output, status: {approximation: view('uint32', 2)}}
    }),
    message: /output\.status\.approximation.*1 row/
  },
  {
    name: 'unsupported status destination',
    changes: ({props, view}) => ({
      output: {...props.output, status: {overflow: view('uint32', 1)} as never}
    }),
    message: /output\.status\.overflow has no writer/
  },
  {
    name: 'overlapping outputs',
    changes: ({props}) => ({output: {...props.output, age: props.output.validity}}),
    message: /output\.validity.*output\.age.*overlap/
  },
  {
    name: 'shared input and output storage',
    changes: ({props}) => ({output: {...props.output, depth: props.freshDepth!.storage.values}}),
    message: /output\.depth conflicts with freshDepth\.storage\.values/
  }
];

it.each(refusals)('refuses $name at construction', ({changes, message}) => {
  const context = fixture();
  const props = {...context.props, ...changes(context)};
  const before = getAuditResourceCounts(context);
  expect(() => new GPUDepthReprojection(props)).toThrow(
    new RegExp(`^reprojection-check .*${message.source}`)
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('refuses missing props', () => {
  expect(() => new GPUDepthReprojection(null as never)).toThrow(
    /^depth-reprojection props must supply grid/
  );
});

it('checks the derived edge binding before declaring scratch or commands', () => {
  const context = fixture();
  const contributor = new GPUDepthReprojection(context.props);
  Object.defineProperty(context.device, 'limits', {
    configurable: true,
    value: {...context.device.limits, maxStorageBufferBindingSize: 64}
  });
  const before = getAuditResourceCounts(context);
  expect(() => contributor.getCommandNodes(context.graph)).toThrow(
    /^reprojection-check rightEdges scratch needs 72 bytes in one binding \(limit 64\)/
  );
  expect(getAuditResourceCounts(context)).toEqual(before);
});

it('packs camera parameters in shader order and checks their float32 ranges', () => {
  const previous = {fx: 2, fy: 3, cx: -0.25, cy: 1};
  const current = {fx: 4, fy: 5, cx: 2, cy: -0.5};
  expect(
    getGPUDepthReprojectionParameterValues({previous, current, depthDiscontinuityThreshold: 0.25})
  ).toEqual(Float32Array.of(2, 3, -0.25, 1, 4, 5, 2, -0.5, 0.25));
  expect(getGPUDepthReprojectionParameterValues(UNIT_CAMERAS)[8]).toBe(Math.fround(0.1));
  expect(() => getGPUDepthReprojectionParameterValues(null as never)).toThrow(
    /^depth-reprojection parameters must supply previous and current/
  );
  expect(() =>
    getGPUDepthReprojectionParameterValues({previous: {...previous, fy: 0}, current})
  ).toThrow(/^depth-reprojection parameters\.previous\.fy.*finite number/);
  expect(() =>
    getGPUDepthReprojectionParameterValues({
      ...UNIT_CAMERAS,
      previous: {...UNIT_CAMERAS.previous, fx: 2 ** -126}
    })
  ).toThrow(/^depth-reprojection parameters\.previous\.fx.*65536/);
  expect(() =>
    getGPUDepthReprojectionParameterValues({previous, current: {...current, cx: 1e40}})
  ).toThrow(/^depth-reprojection parameters\.current\.cx.*finite number/);
  expect(() =>
    getGPUDepthReprojectionParameterValues({...UNIT_CAMERAS, depthDiscontinuityThreshold: -1})
  ).toThrow(/^depth-reprojection parameters\.depthDiscontinuityThreshold.*finite number.*0/);
});

it('packs the shared pinhole ABI and adapts edge-origin principal points before upload', () => {
  const previous = {fx: 2, fy: 3, cx: -0.25, cy: 1};
  const current = {fx: 4, fy: 5, cx: 2, cy: -0.5};
  const expected = Float32Array.of(
    ...packGPUPinholeRecord(previous),
    ...packGPUPinholeRecord(current),
    0.25
  );
  const parameters = {previous, current, depthDiscontinuityThreshold: 0.25};
  expect(getGPUDepthReprojectionParameterValues(parameters)).toEqual(expected);
  expect(
    getGPUDepthReprojectionParameterValues({
      ...parameters,
      previous: {...previous, cx: 0.25, cy: 1.5},
      current: {...current, cx: 2.5, cy: 0},
      pixelOrigin: 'pixel-edge'
    })
  ).toEqual(expected);
  expect(() =>
    getGPUDepthReprojectionParameterValues({...parameters, pixelOrigin: 'unknown' as never})
  ).toThrow(/^depth-reprojection parameters\.pixelOrigin.*pixel-centre.*pixel-edge/);
});

it('declares separated depth and tie atomics with bounded scratch and captures the original ports', () => {
  const {graph, props, view} = fixture();
  const inputDepth = props.input.storage.values;
  const outputAge = props.output.age;
  const previousGrid = props.grid;
  const contributor = new GPUDepthReprojection(props);
  previousGrid.width = 1;
  props.input.storage.values = view('float32', 2);
  props.output.age = view('uint32', 2);
  props.fillRadius = 0;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const localNodes = nodes.filter(node => !node.id.startsWith('reprojection-check-internal-'));
  expect(localNodes.map(node => node.id)).toEqual(
    ['clear', 'project', 'owners', 'edges', 'stamp-edges', 'resolve', 'publish'].map(
      pass => `reprojection-check-${pass}`
    )
  );
  expect(
    nodes[1].resources?.some(resource => 'buffer' in resource && resource.buffer === inputDepth)
  ).toBe(true);
  expect(
    localNodes[6].resources?.some(resource => 'buffer' in resource && resource.buffer === outputAge)
  ).toBe(true);
  const sources = getGPUCommandNodeKernelSources(localNodes);
  expect(sources).toHaveLength(7);
  for (const {id, source} of sources) {
    expect(new WgslReflect(source).entry.compute, id).toHaveLength(1);
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
  }
  expect(sources[0].source).toContain(
    'determinantError = abs(dot(rotation[0], cross(rotation[1], rotation[2])) - 1.0)'
  );
  expect(sources[0].source).toContain(
    'columnError = matrixPoseGramError(rotation[0], rotation[1], rotation[2])'
  );
  expect(sources[0].source).toContain('rowError = matrixPoseGramError(rows[0], rows[1], rows[2])');
  expect(sources[0].source).toContain('return hasValidSharedMappingRotation(rotation)');
  expect(sources[0].source).toContain('return poseConvertIsRigid(rotation)');
  expect(sources[1].source).toContain('atomicMin(&nearestDepth');
  expect(sources[1].source).toContain('numerator >= halfBoundary * point.z');
  expect(sources[1].constants).toMatchObject({WIDTH: 3, OUTPUT_WIDTH: 4, OUTPUT_HEIGHT: 2});
  expect(sources[2].source).toContain('== nearestDepth');
  expect(sources[2].source).toContain('atomicMin(&owner');
  expect(sources[3].source).toContain('projectPoint(camera, ray, firstDepth)');
  expect(sources[4].source).toContain('firstStep + offset <= lastStep');
  expect(sources[5].source).toContain('distance >= bestDistance');
  expect(sources[5].source).toContain('MAXIMUM_AGE - gap');
  expect(sources[5].constants).toMatchObject({FILL_RADIUS: 4});
});

it('declares distinct logical outputs on the current grid in the operation form', () => {
  const props: DepthReprojectionOperationProps = {
    grid: {width: 3, height: 2},
    outputGrid: {width: 4, height: 2},
    input: {values: 'previous', validity: 'previous-valid'},
    frameGap: 'gap',
    previousToCurrent: 'pose',
    parameters: 'intrinsics',
    output: {
      depth: 'current',
      age: 'age',
      validity: 'current-valid',
      pixelStatus: 'coverage',
      propagatedFraction: 'propagated',
      status: {approximation: 'approximation'}
    }
  };
  const operation = new GPUDepthReprojectionOperation(props);
  expect(operation.getOutput('depth')).toEqual({value: 'current', format: 'float32', length: 8});
  expect(operation.getOutput('approximation')).toEqual({
    value: 'approximation',
    format: 'uint32',
    length: 1
  });
  expect(
    () =>
      new GPUDepthReprojectionOperation({...props, output: {...props.output, depth: 'previous'}})
  ).toThrow(/^depth-reprojection outputs\.depth.*no other port uses/);
  const id = 'operation-validation';
  const refuse = (changes: Partial<DepthReprojectionOperationProps>, message: RegExp) =>
    expect(() => new GPUDepthReprojectionOperation({...props, id, ...changes})).toThrow(message);
  refuse({input: null as never}, /^operation-validation input must declare a depth value name/);
  refuse(
    {freshDepth: null as never},
    /^operation-validation freshDepth must declare a depth value name/
  );
  refuse({output: null as never}, /^operation-validation output must declare depth, validity, age/);
  refuse(
    {output: {...props.output, status: null as never}},
    /^operation-validation output\.status must map approximation to a scalar value name/
  );
  refuse({outputGrid: {width: 4097, height: 1}}, /^operation-validation outputGrid\.width.*4096/);
  refuse({fillRadius: 5}, /^operation-validation fillRadius.*0.*4/);
  operation.destroy();
});

it('bounds the node count at maximum compaction depth', () => {
  const {props, graph} = fixture(true);
  const contributor = new GPUDepthReprojection(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(nodes.some(node => node.id.includes('edge-compaction'))).toBe(true);
});

it('matches a translated constant-Z plane with changing focal length and a rolled rectangular plane', () => {
  const scene = translatedPlane();
  const result = referenceDepthReprojection(scene);
  // Current focal/Z is one. The axial motion changes Z to three and the translation adds one column.
  expect(Array.from(result.depth)).toEqual([NaN, 3, NaN, 3, NaN, 3, 3, 3]);
  expect(Array.from(result.pixelStatus)).toEqual([1, 0, 1, 0, 1, 0, 0, 0]);
  expect(Array.from(result.age)).toEqual([
    MISSING_AGE,
    4,
    MISSING_AGE,
    9,
    MISSING_AGE,
    11,
    12,
    0xfffffffe
  ]);
  const filled = referenceDepthReprojection({...scene, fillRadius: 1});
  expect(filled.depth[2]).toBe(3);
  expect(filled.age[2]).toBe(4);
  expect(filled.validity[2]).toBe(1);
  expect(filled.pixelStatus[2]).toBe(1);
  expect(filled.propagatedFraction[2]).toBe(1);
  expect(Array.from(referenceDepthReprojection(rolledPlane()).age)).toEqual([
    31, 1, 41, 11, 51, 21
  ]);
});

it('chooses current Z, then source index, and rounds half-pixel centers upward', () => {
  const differentZ = referenceDepthReprojection(nearCollision());
  expect(Array.from(differentZ.depth)).toEqual([NaN, NaN, 1, 2, NaN]);
  expect(differentZ.age[2]).toBe(20);
  const rotated = referenceDepthReprojection(rotatedCollision());
  expect(Array.from(rotated.depth)).toEqual([1, NaN]);
  expect(rotated.age[0]).toBe(6);
  const tied = referenceDepthReprojection(equalCollision());
  expect(Array.from(tied.depth)).toEqual([4, 4, 4, NaN]);
  expect(Array.from(tied.age)).toEqual([21, 6, 41, MISSING_AGE]);
  const boundary = {
    grid: {width: 2, height: 1},
    parameters: UNIT_CAMERAS,
    transform: translation(-1),
    depth: Float32Array.of(2, 2)
  };
  expect(Array.from(referenceDepthReprojection(boundary).validity)).toEqual([1, 1]);
  expect(
    Array.from(referenceDepthReprojection(atPixelBoundary(0.5 - 2 ** -25)).pixelStatus)
  ).toEqual([0, 3]);
  for (const principal of [0.5, 0.5 - 2 ** -27]) {
    expect(Array.from(referenceDepthReprojection(atPixelBoundary(principal)).depth)).toEqual([
      NaN,
      2
    ]);
    expect(Array.from(referenceDepthReprojection(atPixelBoundary(principal)).pixelStatus)).toEqual([
      1, 0
    ]);
  }
  const shifted = referenceDepthReprojection(shiftedPrincipalPoints());
  expect(Array.from(shifted.depth)).toEqual([5, 6, NaN, NaN, NaN, NaN]);
  expect(Array.from(shifted.pixelStatus)).toEqual([0, 0, 3, 3, 3, 3]);
});

it('preserves full translated disocclusions through clipping and hole fill', () => {
  const scene = depthStep();
  const result = referenceDepthReprojection({...scene, fillRadius: 4});
  // Foreground goes left four columns and background goes left one, exposing columns two to four.
  expect(Array.from(result.depth)).toEqual([1, 1, NaN, NaN, NaN, 4, 4, 4, 4, 4, 4, 4]);
  expect(Array.from(result.pixelStatus)).toEqual([0, 0, 2, 2, 2, 0, 0, 0, 0, 0, 0, 1]);
  const equalThreshold = referenceDepthReprojection({
    ...scene,
    parameters: {...scene.parameters, depthDiscontinuityThreshold: 3}
  });
  expect(Array.from(equalThreshold.pixelStatus.slice(2, 5))).toEqual([1, 1, 1]);
  const wide = referenceDepthReprojection(depthStep(true));
  // The source boundary at x=109.5 spans x=9.5 to x=84.5, beyond one workgroup of samples.
  expect(wide.pixelStatus.slice(10, 85)).toEqual(new Uint32Array(75).fill(2));
  const clipped = referenceDepthReprojection(clippedDepthStep());
  // The boundary at source x=2.5 lands at -1.5 and +1.5. No original surface splats to x=0 or x=1.
  expect(Array.from(clipped.depth)).toEqual([NaN, NaN, 4, 4, 4, 4]);
  expect(Array.from(clipped.pixelStatus)).toEqual([2, 2, 0, 0, 0, 1]);
  const closing = referenceDepthReprojection({...scene, transform: translation(4)});
  expect(closing.pixelStatus).not.toContain(2);
  expect(closing.depth[7]).toBe(1);
  const overlap = {...scene, depth: scene.depth.slice()};
  overlap.depth[7] = 1;
  const overlapped = referenceDepthReprojection(overlap);
  expect(overlapped.depth[3]).toBe(1);
  expect(overlapped.pixelStatus[3]).toBe(0);
});

it('keeps missing border samples and focal-only sampling gaps eligible for fill', () => {
  const border = referenceDepthReprojection(missingBorder());
  expect(Array.from(border.pixelStatus)).toEqual([1, 0, 0]);
  expect(Array.from(border.depth)).toEqual([2, 2, 2]);
  expect(Array.from(border.validity)).toEqual([1, 1, 1]);
  const magnified = referenceDepthReprojection(magnifiedDepthStep());
  expect(Array.from(magnified.pixelStatus)).toEqual([0, 1, 0]);
  expect(Array.from(magnified.depth)).toEqual([1, 1, 4]);
});

it('fills from direct splats in a disk and leaves other holes unresolved', () => {
  const result = referenceDepthReprojection(sparsePlane());
  expect(Array.from(result.validity)).toEqual([
    1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1
  ]);
  expect(result.pixelStatus[1]).toBe(1);
  expect(result.propagatedFraction[1]).toBe(1);
});

it('preserves the translated half-pixel boundary after applying a nonzero principal point', () => {
  const below = referenceDepthReprojection(translatedPixelBoundary(-0.5 - 2 ** -24));
  expect(Array.from(below.depth)).toEqual([NaN, NaN, 1, NaN, NaN]);
  const tie = referenceDepthReprojection(translatedPixelBoundary(-0.5));
  expect(Array.from(tie.depth)).toEqual([NaN, NaN, NaN, 1, NaN]);
});

it('adds the frame-index gap, saturates propagated ages, and preserves the missing and fresh ages', () => {
  const scene = makeFrameGapScene();
  expect(Array.from(referenceDepthReprojection(scene).age)).toEqual([
    11,
    11,
    0xfffffffe,
    11,
    MISSING_AGE,
    0
  ]);
  expect(Array.from(referenceDepthReprojection({...scene, previousAge: undefined}).age)).toEqual([
    4,
    4,
    4,
    4,
    MISSING_AGE,
    0
  ]);
  const maximumGap = referenceDepthReprojection({...scene, frameGap: 0xffffffff});
  expect(maximumGap.age[0]).toBe(0xfffffffe);
  expect(maximumGap.age[4]).toBe(MISSING_AGE);
  expect(maximumGap.age[5]).toBe(0);
});

it('rejects reflections and both row and column rigidity failures while retaining fresh depth', () => {
  const scene = makeFrameGapScene();
  for (const transform of [REFLECTED_POSE, SHEARED_POSE, ROW_GRAM_ONLY_POSE]) {
    const result = referenceDepthReprojection({...scene, transform});
    expect(Array.from(result.depth)).toEqual([NaN, NaN, NaN, NaN, NaN, 9]);
    expect(Array.from(result.age)).toEqual([
      MISSING_AGE,
      MISSING_AGE,
      MISSING_AGE,
      MISSING_AGE,
      MISSING_AGE,
      0
    ]);
  }
});

it('does not fill when even the closed horizontal and vertical depth intervals are disjoint', () => {
  // At (1,1), source X requires z <= 2 and source Y requires z >= 8/3.
  const result = referenceDepthReprojection(disjointSourceRay());
  expect([result.pixelStatus[3], result.validity[3], result.depth[3], result.age[3]]).toEqual([
    3,
    0,
    NaN,
    MISSING_AGE
  ]);
  expect([result.pixelStatus[2], result.validity[2], result.depth[2], result.age[2]]).toEqual([
    0, 1, 4, 1
  ]);
});

it('inverts the actual accepted near-rigid forward pose to classify the outer ray', () => {
  // 513 / (1 + 1/1024) is inside the source, while multiplying puts it outside.
  const result = referenceDepthReprojection(nearRigidSourceRay());
  expect([result.pixelStatus[513], result.validity[513], result.depth[513]]).toEqual([1, 0, NaN]);
});

it('distinguishes an off-axis point below a half-pixel from the exact tie', () => {
  expect(Array.from(referenceDepthReprojection(offAxisTie(0.5 - 2 ** -25)).depth)).toEqual([
    NaN,
    1,
    NaN
  ]);
  expect(Array.from(referenceDepthReprojection(offAxisTie(0.5)).depth)).toEqual([NaN, NaN, 1]);
  expect(Array.from(referenceDepthReprojection(openSourceEdge()).pixelStatus)).toEqual([0, 3]);
});

it('guards the forward and backward calculations against rounded half-pixel ties', () => {
  const {graph, props} = fixture();
  const kernels = getGPUCommandNodeKernelSources(
    new GPUDepthReprojection(props).getCommandNodes(graph)
  );
  // The shader's original arithmetic loses each distinction before the boundary test.
  expect(Math.fround(1 + offAxisTie(0.5 - 2 ** -25).transform[3])).toBe(1.5);
  expect(Math.fround(Math.fround(1 / 82) * 41)).toBe(0.5 - 2 ** -25);
  const forward = kernels.find(kernel => kernel.id === 'reprojection-check-project')!.source;
  const backward = kernels.find(kernel => kernel.id === 'reprojection-check-resolve')!.source;
  expect(forward).toContain('boundaryResidual');
  expect(backward).toContain('homogeneousTargetRay');
  expect(backward).not.toContain('interval.y + 0.000001');
  expect(backward).not.toContain('inverseRotation = transpose(camera.rotation)');
});

it('matches 24 seeded asymmetric lattice rolls against the exact inverse coordinate map', () => {
  for (const {scene, expected} of seededRollScenes()) {
    // A signed permutation of axis-aligned rays leaves each float32 depth word intact.
    expect(referenceDepthReprojection(scene)).toEqual(expected);
  }
});

it('keeps the horizontal frustum edge independent of the other axis', () => {
  for (const focal of [512, 716.8]) {
    const expected = referenceDepthReprojection(independentFocalEdge(focal));
    expect([expected.pixelStatus[3], expected.validity[3], expected.depth[3]]).toEqual([3, 0, NaN]);
  }
  // The stored homogeneous direction uses two differently rounded products.
  const verticalFocal = Math.fround(716.8);
  const directionX = Math.fround(3 * verticalFocal);
  const directionZ = Math.fround(1344 * verticalFocal);
  expect(Math.fround(directionZ / 2 - Math.fround(224 * directionX))).toBe(0.03125);
  const {graph, props} = fixture();
  const resolve = getGPUCommandNodeKernelSources(
    new GPUDepthReprojection(props)
      .getCommandNodes(graph)
      .filter(node => node.id.endsWith('-resolve'))
  )[0].source;
  expect(resolve).toContain('separablePlaneSign');
  const declarations = resolve.slice(
    resolve.indexOf('const ORIENT_MAXIMUM_SPAN:'),
    resolve.indexOf('fn isOutside')
  );
  const source = `
    @group(0) @binding(0) var<storage, read> input: array<f32>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    struct CameraMapping { previousIntrinsics: array<f32, 4> }
    const WIDTH = 1u;
    const HEIGHT = 1u;
    fn focalLengthOf(intrinsics: array<f32, 4>) -> vec2f { return vec2f(intrinsics[0], intrinsics[1]); }
    fn principalPointOf(intrinsics: array<f32, 4>) -> vec2f { return vec2f(intrinsics[2], intrinsics[3]); }
    ${declarations}
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) invocation: vec3u) {
      let caseOffset = 2u * invocation.x;
      let focal = vec2f(input[caseOffset], input[caseOffset + 1u]);
      output[invocation.x] = separablePlaneSign(vec2f(-224.0, 3.0), vec2f(0.0),
        0.5, focal, 0.5 * (focal.x * focal.y) - 224.0 * (3.0 * focal.y));
    }
  `;
  const signs = Float32Array.of(99, 99, 99, 99);
  const restore = installInterpreterFixes();
  try {
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', 4, {
      0: {0: Float32Array.of(1344, 512, 1344, 716.8, 1536, 716.8, 1024, 716.8), 1: signs}
    });
  } finally {
    restore();
  }
  // Signs of current fx / 2 minus 224 * 3. Zero is the excluded edge.
  expect(Array.from(signs)).toEqual([0, 0, 1, -1]);
});

it('keeps a representable witness between two frustum crossings that round to the same depth', () => {
  const scene = narrowSourceInterval();
  const witness = 1 + 2 ** -23;
  expect(witness).toBeGreaterThan(scene.transform[7] / 2.5);
  expect(witness).toBeLessThan(scene.transform[3] / 1.5);
  const expected = referenceDepthReprojection(scene);
  expect([expected.pixelStatus[8], expected.validity[8], expected.depth[8]]).toEqual([1, 1, 2]);

  const {declarations} = getDepthReprojectionResolveWGSL(false, false);
  const clipping = declarations.slice(
    declarations.indexOf('const ORIENT_MAXIMUM_SPAN:'),
    declarations.indexOf('fn sourcePlanes')
  );
  const source = `
    @group(0) @binding(0) var<storage, read> input: array<f32>;
    @group(0) @binding(1) var<storage, read_write> output: array<u32>;
    ${clipping}
    @compute @workgroup_size(1) fn main() {
      let full = DepthInterval(vec3f(0.25, 1.0, 0.0), vec3f(2.0, 1.0, 0.0), 1u);
      let lower = clipHalfSpace(full, -input[1], 2.5, false);
      let interval = clipHalfSpace(lower, input[0], -1.5, true);
      output[0] = interval.valid;
    }
  `;
  const result = Uint32Array.of(99);
  const restore = installInterpreterFixes();
  try {
    const interpreter = new WgslExec(new WgslParser().parse(source));
    for (const [upperNumerator, lowerNumerator, valid] of [
      [scene.transform[3], scene.transform[7], 1],
      [1.5, scene.transform[7], 0],
      [1.5 - 2 ** -23, scene.transform[7], 0],
      [1.5, 2.5, 0]
    ]) {
      interpreter.dispatchWorkgroups('main', 1, {
        0: {0: Float32Array.of(upperNumerator, lowerNumerator), 1: result}
      });
      expect(result[0]).toBe(valid);
    }
  } finally {
    restore();
  }
});

type HorizontalSplat = {
  ray: number;
  translation: number;
  axialTranslation: number;
  depth: number;
  focal: number;
  binBoundary: number;
  principal: number;
};

function probeHorizontalSplat(cases: readonly HorizontalSplat[]): number[] {
  const {declarations, body} = getDepthReprojectionProjectWGSL(false);
  const exactArithmetic = declarations.slice(
    declarations.indexOf('alias VoxelMagnitude'),
    declarations.indexOf('override WIDTH:')
  );
  const tieDecision = declarations.slice(declarations.indexOf('fn projectedTieRoundsUp'));
  // Execute the emitted X-axis branch. The interpreter's select only handles scalar conditions.
  const horizontalDecision = body
    .slice(body.indexOf('let numerator'), body.indexOf('if (numerator.y'))
    .replaceAll('point.xy', 'point.x')
    .replaceAll('numerator.x', 'numerator')
    .replaceAll('boundaryAtDepth.x', 'boundaryAtDepth')
    .replaceAll('roundUp.x', 'roundUp')
    .replaceAll('focal.x', 'focal')
    .replaceAll('binBoundary.x', 'binBoundary')
    .replaceAll('principal.x', 'principal');
  const source = `
    @group(0) @binding(0) var<storage, read> input: array<f32>;
    @group(0) @binding(1) var<storage, read_write> output: array<f32>;
    ${exactArithmetic}
    ${tieDecision}
    struct Translation { translation: vec3f }
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) invocation: vec3u) {
      let base = 7u * invocation.x;
      let camera = Translation(vec3f(input[base + 1u], 0.0, input[base + 2u]));
      let sourceDepth = input[base + 3u];
      let focal = input[base + 4u];
      let binBoundary = input[base + 5u];
      let principal = input[base + 6u];
      let halfBoundary = binBoundary - principal;
      let ray = vec3f(input[base], 0.0, 1.0);
      let point = ray * sourceDepth + camera.translation;
      ${horizontalDecision}
      output[invocation.x] = select(0.0, 1.0, roundUp);
    }
  `;
  const input = Float32Array.from(
    cases.flatMap(sample => [
      sample.ray,
      sample.translation,
      sample.axialTranslation,
      sample.depth,
      sample.focal,
      sample.binBoundary,
      sample.principal
    ])
  );
  const output = new Float32Array(cases.length).fill(99);
  const restore = installInterpreterFixes();
  try {
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', cases.length, {
      0: {0: input, 1: output}
    });
  } finally {
    restore();
  }
  return Array.from(output);
}

it('resolves the axial-translation splat from both sides of its half-pixel boundary', () => {
  const movements = Float32Array.of(-0.25 - 2 ** -25, -0.25, -0.375, 0);
  expect(Array.from(referenceDepthReprojection(translatedAxialTie(movements[0])).depth)).toEqual([
    1,
    NaN
  ]);
  expect(Array.from(referenceDepthReprojection(translatedAxialTie(movements[1])).depth)).toEqual([
    NaN,
    1
  ]);
  const cases = Array.from(movements, translation => ({
    ray: 3,
    translation,
    axialTranslation: 0.75,
    depth: 0.25,
    focal: 1,
    binBoundary: 0.5,
    principal: 0
  }));
  expect(probeHorizontalSplat(cases)).toEqual([0, 1, 0, 1]);
});

it('picks the lower bin for the production ray one depth ULP below the half-pixel tie', () => {
  // The replay's column 4 has ray X=(4-2)/64 and moves by -1/64 m.
  // Its homogeneous residual simplifies exactly to Z/2 - 1.
  const depthBelow = 2 - 2 ** -23;
  const depths = [depthBelow, 2, 2 + 2 ** -22];
  expect(depths.map(depth => depth / 2 - 1)).toEqual([-(2 ** -24), 0, 2 ** -23]);
  const cases = depths.map(depth => ({
    ray: 1 / 32,
    translation: -1 / 64,
    axialTranslation: 0,
    depth,
    focal: 64,
    binBoundary: 3.5,
    principal: 2
  }));
  expect(probeHorizontalSplat(cases)).toEqual([0, 1, 1]);
});

it('preserves the rounded comparison when the rounded products differ', () => {
  const shared = {
    ray: 0.125,
    depth: 0.5 - 2 ** -24,
    focal: 1.25,
    axialTranslation: 0.375,
    binBoundary: 0.5
  };
  const cases = [
    {...shared, principal: 0.125, translation: Math.fround(0.2 - 2 ** -26)},
    {...shared, principal: 0.25, translation: Math.fround(0.1125)}
  ];
  // Here the exact residual would give the opposite answer in both directions.
  // These small dyadic terms give an exact residual even in binary64.
  expect(
    cases.map(
      sample =>
        sample.focal * (sample.ray * sample.depth + sample.translation) -
        (sample.binBoundary - sample.principal) * (sample.depth + sample.axialTranslation)
    )
  ).toEqual([-(2 ** -29), 2 ** -29]);
  expect(probeHorizontalSplat(cases)).toEqual([1, 0]);
});
