// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {afterEach, expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPUObjectPropagation,
  getGPUObjectPropagationParameterValues,
  MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD,
  MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT,
  MAXIMUM_OBJECT_PROPAGATION_PIXELS,
  type GPUObjectPropagationProps
} from '../../../src/raster-analysis/object-propagation/index';
import {getComposeFlowWGSL} from '../../../src/raster-analysis/object-propagation/object-propagation-kernels';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {installInterpreterFixes} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {getGPUCommandNodeKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  competingDisplacementsFrame,
  composeObjectFlowReference,
  float32DriftBoundaryFrame,
  fourTapObjectFlow,
  halfPixelOriginFrame,
  independentlyOrderedAxesFrame,
  integerCentreMembershipFrame,
  manyToOneFrame,
  propagateObjectsReference,
  repeatedMatchesFrame,
  seededObjectFrames,
  translatedObjectsFrame,
  zeroBasedObjectsFrame
} from './object-propagation-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture(width = 4, height = 3, objectCount = 2) {
  const context = createKernelAuditContext('object-propagation');
  devices.push(context.device);
  const {view} = context;
  const pixelCount = width * height;
  const objectTable = () => ({
    boxes: view('float32x4', objectCount),
    objectIds: view('uint32', objectCount),
    age: view('uint32', objectCount)
  });
  const props = {
    grid: {width, height},
    objectCount,
    objects: objectTable(),
    input: {
      id: 'labels',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', pixelCount)},
      validity: view('uint32', pixelCount)
    },
    flow: {u: view('float32', pixelCount), v: view('float32', pixelCount)},
    flowValidity: view('uint32', pixelCount),
    visibility: view('uint32', pixelCount),
    inputComplete: view('uint32', 1),
    flowComplete: view('uint32', 1),
    parameters: view('float32', 1),
    output: {
      ...objectTable(),
      propagatedFraction: view('float32', objectCount),
      validity: view('uint32', objectCount),
      drift: view('uint32', objectCount),
      mask: {
        values: view('uint32', pixelCount),
        validity: view('uint32', pixelCount),
        coverage: view('uint32', pixelCount)
      },
      status: {complete: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  } satisfies GPUObjectPropagationProps;
  return {...context, props};
}

it('translates boxes and mask support, retains IDs, and clips to image edges', () => {
  const result = propagateObjectsReference(translatedObjectsFrame());
  expect(result.boxes).toEqual([1.5, 0.5, 3.5, 2.5, 5.5, 2.5, 6.5, 4.5, 0, 0, 0, 0]);
  expect(result.objectIds).toEqual([7, 0xfffffffe, 0xffffffff]);
  expect(result.age).toEqual([8, 0xffffffff, 0]);
  expect(result.propagatedFraction).toEqual([1, 0.5, 0]);
  expect(result.validity).toEqual([1, 1, 0]);
  expect(result.drift).toEqual([0, 0, 0]);
  expect(result.complete).toBe(0);
  expect(result.unresolvedCount).toBe(0);
  expect([9, 10, 11, 16, 27, 34].map(index => result.labels[index])).toEqual([
    7, 7, 7, 7, 0xfffffffe, 0xfffffffe
  ]);
  expect([0, 8, 23, 25, 29].map(index => result.coverage[index])).toEqual([0, 1, 0, 0, 2]);
  expect(result.labels[8]).toBe(42);
});

it('uses zero-based component IDs and advances ages across dropped frames', () => {
  const frame = zeroBasedObjectsFrame();
  const result = propagateObjectsReference(frame);
  expect(result).toEqual({
    boxes: [-0.5, -0.5, 0.5, 0.5, 0.5, -0.5, 1.5, 0.5, 0, 0, 0, 0],
    objectIds: [0, 1, 0xffffffff],
    age: [11, 0xffffffff, 0],
    propagatedFraction: [1, 1, 0],
    validity: [1, 1, 0],
    drift: [0, 0, 0],
    labels: [0, 1, 0xffffffff, 0xffffffff],
    maskValidity: [1, 1, 0, 0],
    coverage: [1, 1, 0, 0],
    complete: 1,
    unresolvedCount: 0
  });

  const unresolved = propagateObjectsReference({...frame, flowComplete: 0});
  expect(unresolved.age).toEqual([11, 0xffffffff, 0]);
  expect(unresolved.validity).toEqual([0, 0, 0]);
  expect(unresolved.unresolvedCount).toBe(2);
  expect(propagateObjectsReference({...frame, frameGap: 0})).toMatchObject({
    age: [7, 0xfffffffd, 0],
    validity: [0, 0, 0],
    maskValidity: [0, 0, 0, 0],
    propagatedFraction: [0, 0, 0],
    complete: 0,
    unresolvedCount: 2
  });
});

it('uses integer pixel centres and excludes a centre on the open right edge', () => {
  const frame = integerCentreMembershipFrame();
  // [0.5, 1.5) selects column 1 with displacement -0.25.
  expect(propagateObjectsReference(frame).boxes).toEqual([0.25, -0.5, 1.25, 0.5]);
  // [0, 1) selects column 0 with displacement +0.25.
  const openRight = {...frame, boxes: Float32Array.of(0, -0.5, 1, 0.5)};
  expect(propagateObjectsReference(openRight).boxes).toEqual([0.25, -0.5, 1.25, 0.5]);
});

it('keeps competing votes, counts source coverage once, and uses a strict drift threshold', () => {
  const frame = repeatedMatchesFrame();
  const result = propagateObjectsReference(frame);
  // The in-box votes are -2, -1, 0, 1, 2, 4. Four distinct source pixels survive.
  // The same label at source 8 is outside the reference box.
  expect(result.boxes).toEqual([2, -0.5, 7, 0.5]);
  expect(result.propagatedFraction).toEqual([Math.fround(4 / 5)]);
  expect(result.drift).toEqual([0]);
  expect(result.coverage[7]).toBe(0);
  expect(result.labels[11]).toBe(7);
  expect(propagateObjectsReference({...frame, driftThreshold: 5.5}).drift).toEqual([1]);
});

it('flags drift when three destinations recover the only source pixel', () => {
  const result = propagateObjectsReference(competingDisplacementsFrame());
  expect(result).toEqual({
    boxes: [-0.5, -0.5, 2.5, 0.5],
    objectIds: [7],
    age: [1],
    propagatedFraction: [1],
    validity: [1],
    drift: [1],
    labels: [7, 7, 7],
    maskValidity: [1, 1, 1],
    coverage: [1, 1, 1],
    complete: 0,
    unresolvedCount: 0
  });
});

it('compares the rounded float32 spread to the threshold', () => {
  const frame = float32DriftBoundaryFrame();
  expect(frame.horizontal[0] - frame.horizontal[2]).toBeGreaterThan(1);
  const result = propagateObjectsReference(frame);
  expect(result.drift).toEqual([0]);
  expect(result.propagatedFraction).toEqual([1]);
  expect(result.complete).toBe(1);
});

it('handles a dense collision without passing destinations as function arguments', () => {
  const result = propagateObjectsReference(manyToOneFrame());
  expect(result.boxes).toEqual([255, 255, 511.5, 511.5]);
  expect(result.propagatedFraction).toEqual([1]);
  expect(result.drift).toEqual([1]);
  expect(result.complete).toBe(0);
});

it('orders the two axes independently and uses vertical spread when it is larger', () => {
  const result = propagateObjectsReference(independentlyOrderedAxesFrame());
  // Horizontal sorted [-1, 2, 3, 6]; vertical sorted [-8, -4, 0, 2].
  expect(result.boxes).toEqual([3, 11.5, 7, 14.5, 8.5, 2.5, 10.5, 3.5]);
  expect(result.validity).toEqual([1, 1]);
  expect(result.propagatedFraction).toEqual([1, 1]);
  expect(result.drift).toEqual([1, 0]);
  expect(result.complete).toBe(0);
});

it('gathers source index zero at the inclusive half-pixel boundary', () => {
  const result = propagateObjectsReference(halfPixelOriginFrame());
  expect(result.labels).toEqual([37]);
  expect(result.boxes).toEqual([0, -0.5, 0.5, 0.5]);
  expect(result.propagatedFraction).toEqual([1]);
  expect(result.complete).toBe(1);
});

it('withholds stale box updates when coverage or certificates are absent', () => {
  const frame = translatedObjectsFrame();
  const result = propagateObjectsReference({...frame, flowComplete: 0});
  expect(result.boxes).toEqual([0.5, -0.5, 2.5, 1.5, 4.5, 1.5, 6.5, 3.5, 0, 0, 0, 0]);
  expect(result.validity).toEqual([0, 0, 0]);
  expect(result.propagatedFraction).toEqual([0, 0, 0]);
  expect(result.unresolvedCount).toBe(2);
  expect(result.complete).toBe(0);
  expect(result.labels.every(label => label === 0xffffffff)).toBe(true);
  expect(result.coverage[29]).toBe(2);
});

it('rejects malformed construction records, unsupported spaces, and out-of-range shapes', () => {
  const {props} = fixture();
  const reject = (override: Partial<GPUObjectPropagationProps>, message: RegExp) =>
    expect(() => new GPUObjectPropagation({...props, ...override})).toThrow(message);
  expect(() => new GPUObjectPropagation(null as never)).toThrow(
    /^object-propagation props must supply/
  );
  reject({grid: undefined as never}, /^object-propagation grid must declare width and height/);
  reject({grid: {width: 0, height: 3}}, /^object-propagation grid\.width.*\[1, 8388608\]/);
  reject({grid: {width: 4, height: 0.5}}, /^object-propagation grid\.height.*\[1, 8388608\]/);
  reject(
    {grid: {width: MAXIMUM_OBJECT_PROPAGATION_PIXELS + 1, height: 1}},
    /^object-propagation grid pixel count.*2097152/
  );
  reject({objectCount: 0}, /^object-propagation objectCount.*\[1, 4096\]/);
  reject(
    {objectCount: MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT + 1},
    /^object-propagation objectCount.*\[1, 4096\]/
  );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
    /^object-propagation.*does not support longitude-latitude/
  );
  reject(
    {spatialContext: {coordinateSpace: 'planar', metric: 'native', datum: 'EPSG:4326'}},
    /^object-propagation spatialContext must use native planar image pixels/
  );
  reject(
    {objects: null as never},
    /^object-propagation objects must supply boxes, objectIds and age/
  );
  reject({input: null as never}, /^object-propagation input must be a uint32 buffer band/);
  reject(
    {input: {...props.input, format: 'float32' as never}},
    /^object-propagation input\.format must be uint32/
  );
  reject(
    {input: {...props.input, storage: null as never}},
    /^object-propagation input\.storage must be a buffer/
  );
  reject({flow: null as never}, /^object-propagation flow must supply u and v/);
  reject({output: null as never}, /^object-propagation output must supply boxes, objectIds, age/);
  reject(
    {output: {...props.output, mask: null as never}},
    /^object-propagation output\.mask must supply values, validity and coverage/
  );
  reject(
    {output: {...props.output, status: null as never}},
    /^object-propagation output\.status must supply complete and unresolvedCount/
  );
});

it('rejects invalid packed ports and writable aliasing before building the graph', () => {
  const {props, graph, view} = fixture();
  const reject = (override: Partial<GPUObjectPropagationProps>, message: RegExp) =>
    expect(() => new GPUObjectPropagation({...props, ...override})).toThrow(message);
  const nonStorage = graph.createTransientBuffer({
    id: 'non-storage',
    byteLength: 4,
    usage: Buffer.COPY_DST
  });
  reject(
    {parameters: graph.createDataView(nonStorage, {format: 'float32', length: 1})},
    /^object-propagation parameters buffer usage must include Buffer\.STORAGE/
  );
  reject({parameters: view('float32', 2)}, /^object-propagation parameters must have 1 rows/);
  reject({frameGap: view('uint32', 2)}, /^object-propagation frameGap must have 1 rows/);
  reject(
    {frameGap: view('float32', 1) as never},
    /^object-propagation frameGap must be packed, uint32-aligned uint32/
  );
  reject(
    {objects: {...props.objects, boxes: view('float32', 2) as never}},
    /^object-propagation objects\.boxes must be packed, uint32-aligned float32x4/
  );
  reject(
    {output: {...props.output, age: view('uint32', 1)}},
    /^object-propagation output\.age must have 2 rows/
  );
  reject(
    {output: {...props.output, drift: props.output.validity}},
    /^object-propagation.*output\.(validity|drift).*overlap|^object-propagation.*overlap.*output\.(validity|drift)/
  );
  reject(
    {output: {...props.output, age: props.objects.age}},
    /^object-propagation outputs must not share buffers with inputs: output\.age conflicts with objects\.age/
  );
  reject(
    {
      output: {
        ...props.output,
        status: {...props.output.status, overflow: view('uint32', 1)} as never
      }
    },
    /^object-propagation output\.status\.overflow/
  );
  reject(
    {flow: {...props.flow, v: view('float32', 11)}},
    /^object-propagation flow\.v must have 12 rows/
  );
  reject(
    {input: {...props.input, noDataValue: 7}},
    /^object-propagation input\.noDataValue must be undefined or 0xffffffff/
  );
  reject(
    {output: {...props.output, mask: {...props.output.mask, coverage: view('uint32', 11)}}},
    /^object-propagation output\.mask\.coverage must have 12 rows/
  );
  reject(
    {previousToReference: props.flow},
    /^object-propagation output\.currentToReference must supply u and v when previousToReference is present/
  );
  reject(
    {
      output: {...props.output, currentToReference: {u: view('float32', 12), v: undefined as never}}
    },
    /^object-propagation output\.currentToReference\.v must be one packed view/
  );
  reject(
    {previousToReference: props.flow, output: {...props.output, currentToReference: props.flow}},
    /^object-propagation outputs must not share buffers with inputs: output\.currentToReference\.u/
  );
  reject(
    {
      output: {...props.output, mask: {...props.output.mask, status: {complete: view('uint32', 2)}}}
    },
    /^object-propagation output\.mask\.status\.complete must have 1 rows/
  );
  reject(
    {output: {...props.output, mask: {...props.output.mask, association: {}} as never}},
    /^object-propagation output\.mask\.association has no writer/
  );
});

it('packs an editable finite pixel threshold', () => {
  expect(getGPUObjectPropagationParameterValues()).toEqual(Float32Array.of(2));
  expect(getGPUObjectPropagationParameterValues({driftThreshold: 0})).toEqual(Float32Array.of(0));
  expect(
    getGPUObjectPropagationParameterValues({
      driftThreshold: MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD
    })[0]
  ).toBe(MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD);
  for (const driftThreshold of [
    -1,
    NaN,
    Infinity,
    MAXIMUM_OBJECT_PROPAGATION_DRIFT_THRESHOLD + 1
  ]) {
    expect(() => getGPUObjectPropagationParameterValues({driftThreshold})).toThrow(
      /^object-propagation driftThreshold.*0.*4194304/
    );
  }
});

it('captures nested ports and declares bounded grouped motion and shared mask warp', () => {
  const {graph, props, view} = fixture(17, 17);
  const propagation = new GPUObjectPropagation(props);
  props.grid.width = 3;
  props.objectCount = 9;
  props.flow.u = view('float32', 1);
  props.output.mask.values = view('uint32', 1);
  props.output.status.complete = view('uint32', 2);
  const nodes = propagation.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(propagation.estimatedCommandNodeCount);
  const sources = getGPUCommandNodeKernelSources(nodes);
  const boxSource = sources.find(({source}) => source.includes('fn writeBox'));
  expect(boxSource?.constants).toMatchObject({WIDTH: 17, HEIGHT: 17});
  expect(
    sources.some(
      ({operation, source}) =>
        operation === 'GPUGroupStatistics' && source.includes('fn getQuantile')
    )
  ).toBe(true);
  expect(sources.some(({source}) => source.includes('atomicOr(&sourceMatched'))).toBe(true);
  expect(sources.filter(({source}) => source.includes('fn gatherPreviousPixel'))).toHaveLength(2);
  for (const {operation, source} of sources) {
    if (operation === 'GPUObjectPropagation') {
      expect(() => new WgslParser().parse(source)).not.toThrow();
    }
  }
  expect(propagation.getCommandNodes(graph)).toBe(nodes);
});

it.each([
  {steps: [-3 / 8, -3 / 8, 3 / 8], expected: [-3 / 8, NaN, NaN]},
  {steps: [-(2 ** -26), -0.5], expected: [-(2 ** -26), NaN]},
  {steps: [0, -0.5], expected: [0, -0.5]}
])('checks composed reference endpoints for $steps', ({steps, expected}) => {
  const {declarations, body} = getComposeFlowWGSL(true);
  const channels = [
    'eligible',
    'horizontal',
    'vertical',
    'previousHorizontal',
    'previousVertical',
    'nextHorizontal',
    'nextVertical'
  ];
  const bindings = channels.map((channel, index) => {
    const element = index === 0 ? 'u32' : 'f32';
    const access = index < 5 ? 'read' : 'read_write';
    return `@group(0) @binding(${index}) var<storage, ${access}> ${channel}: array<${element}>;
      const ${channel}Offset = 0u;`;
  });
  // wgsl_reflect only implements scalar conditions for select. At a 1x1 border all
  // four taps alias, and the only exact-center axis in this trace is the vertical axis.
  const source = `
    ${bindings.join('\n')}
    ${declarations
      .replace('override WIDTH: u32;', 'const WIDTH: u32 = 1u;')
      .replace('override HEIGHT: u32;', 'const HEIGHT: u32 = 1u;')
      .replace(
        'select(upperOffset - displacement, vec2f(1.0), lowerOffset == upperOffset)',
        'vec2f(upperOffset.x - displacement.x, 1.0)'
      )}
    @compute @workgroup_size(1) fn main() { let index = 0u; ${body} }
  `;
  const restore = installInterpreterFixes();
  try {
    const interpreter = new WgslExec(new WgslParser().parse(source));
    const output = [new Float32Array(1), new Float32Array(1)];
    for (const [index, movement] of steps.entries()) {
      interpreter.dispatchWorkgroups('main', 1, {
        0: [
          Uint32Array.of(1),
          Float32Array.of(movement),
          Float32Array.of(0),
          output[0].slice(),
          output[1].slice(),
          ...output
        ]
      });
      expect(output[0][0]).toBe(expected[index]);
      expect(output[1][0]).toBe(Number.isNaN(expected[index]) ? NaN : 0);
    }
  } finally {
    restore();
  }
});

it('matches 24 seeded subpixel masks against same-cell selection and analytic box clipping', () => {
  for (const {frame, expected} of seededObjectFrames()) {
    // Uniform dyadic steps leave the median and box bounds exact. Only the fraction rounds.
    expect(propagateObjectsReference(frame)).toEqual(expected);
  }
});

it('accepts the exact pixel and object capacities and refuses excess before graph declaration', () => {
  const {graph, device, props, view} = fixture(4096, 512, MAXIMUM_OBJECT_PROPAGATION_OBJECT_COUNT);
  const contributor = new GPUObjectPropagation({...props, frameGap: view('uint32', 1)});
  const original = getAuditResourceCounts({graph, device});
  expect(() => new GPUObjectPropagation({...props, objectCount: props.objectCount + 1})).toThrow(
    /^object-propagation objectCount.*\[1, 4096\]/
  );
  expect(
    () =>
      new GPUObjectPropagation({
        ...props,
        grid: {width: MAXIMUM_OBJECT_PROPAGATION_PIXELS + 1, height: 1}
      })
  ).toThrow(/^object-propagation grid pixel count.*2097152/);
  expect(getAuditResourceCounts({graph, device})).toEqual(original);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const kernels = getGPUCommandNodeKernelSources(
    nodes.filter(
      node =>
        ['-check-frame-gap', '-publish-identities', '-publish-status'].some(suffix =>
          node.id.endsWith(suffix)
        ) && !node.id.includes('-internal-')
    )
  );
  expect(kernels).toHaveLength(3);
  expect(kernels[1].constants).toMatchObject({INVOCATION_COUNT: 4096});
  for (const kernel of kernels) {
    expect(() => new WgslParser().parse(kernel.source), kernel.id).not.toThrow();
    expect(kernel.source).toContain('frameGap[frameGapOffset]');
  }
});

it('uses the closed-form bilinear weights and requires every nonzero tap', () => {
  const {frame, history} = fourTapObjectFlow();
  const result = composeObjectFlowReference(frame, history);
  expect([result.horizontal[0], result.vertical[0]]).toEqual([15 / 64, 19 / 32]);
  history.horizontal[2] = NaN;
  const rejected = composeObjectFlowReference(frame, history);
  expect([rejected.horizontal[0], rejected.vertical[0]]).toEqual([NaN, NaN]);
  frame.horizontal[0] = 0;
  frame.vertical[0] = 0;
  const centered = composeObjectFlowReference(frame, history);
  expect([centered.horizontal[0], centered.vertical[0]]).toEqual([0, 0]);
});

it('names the row limits for object, motion, mask, history and decision ports', () => {
  const {props, view} = fixture();
  const shortInteger = view('uint32', 1);
  const shortFloat = view('float32', 1);
  const longInteger = view('uint32', 2);
  const history = {u: props.flow.u, v: props.flow.v};
  const reject = (changes: Partial<GPUObjectPropagationProps>, suffix: string) =>
    expect(() => new GPUObjectPropagation({...props, ...changes})).toThrow(
      `object-propagation ${suffix}`
    );
  for (const name of ['objectIds', 'age'] as const) {
    reject({objects: {...props.objects, [name]: shortInteger}}, `objects.${name} must have 2 rows`);
  }
  for (const name of [
    'objectIds',
    'age',
    'validity',
    'drift',
    'propagatedFraction',
    'boxes'
  ] as const) {
    const shortView =
      name === 'boxes'
        ? view('float32x4', 1)
        : name === 'propagatedFraction'
          ? shortFloat
          : shortInteger;
    reject({output: {...props.output, [name]: shortView}}, `output.${name} must have 2 rows`);
  }
  for (const name of ['values', 'validity', 'coverage'] as const) {
    reject(
      {output: {...props.output, mask: {...props.output.mask, [name]: shortInteger}}},
      `output.mask.${name} must have 12 rows`
    );
  }
  for (const name of ['complete', 'unresolvedCount'] as const) {
    reject(
      {output: {...props.output, status: {...props.output.status, [name]: longInteger}}},
      `output.status.${name} must have 1 rows`
    );
    reject(
      {output: {...props.output, mask: {...props.output.mask, status: {[name]: longInteger}}}},
      `output.mask.status.${name} must have 1 rows`
    );
  }
  for (const name of ['inputComplete', 'flowComplete', 'frameGap'] as const) {
    reject({[name]: longInteger}, `${name} must have 1 rows`);
  }
  for (const name of ['visibility', 'flowValidity'] as const) {
    reject({[name]: shortInteger}, `${name} must have 12 rows`);
  }
  for (const name of ['u', 'v'] as const) {
    reject({flow: {...props.flow, [name]: shortFloat}}, `flow.${name} must have 12 rows`);
    reject(
      {
        previousToReference: {...history, [name]: shortFloat},
        output: {
          ...props.output,
          currentToReference: {u: view('float32', 12), v: view('float32', 12)}
        }
      },
      `previousToReference.${name} must have 12 rows`
    );
    reject(
      {output: {...props.output, currentToReference: {...history, [name]: shortFloat}}},
      `output.currentToReference.${name} must have 12 rows`
    );
  }
  reject({input: {...props.input, validity: shortInteger}}, 'input.validity must have 12 rows');
  reject(
    {
      input: {...props.input, storage: {kind: 'buffer', values: shortInteger}}
    },
    'input.storage.values must have 12 rows'
  );
  reject(
    {input: {...props.input, noDataValue: 0}},
    'input.noDataValue must be undefined or 0xffffffff'
  );
  reject(
    {input: {...props.input, offset: 1}},
    'input.scale and input.offset must be identity (1 and 0)'
  );
  reject(
    {output: {...props.output, mask: {...props.output.mask, status: null as never}}},
    'output.mask.status must map complete and unresolvedCount to packed uint32 views'
  );
});
