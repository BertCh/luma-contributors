// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUSplatTransform,
  GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  getGPUSplatTransformParameterValues,
  type GPUSplatTransformProps
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS} from '../../src/splat-analysis/operations/gpu-splat-transform-validity';
import {
  auditSplatTransformNodeSources,
  makeSplatTransformNodeFixture,
  packBaselineSplatTransformRotation
} from './gpu-splat-transform-test-utils';

function makeTransformProps(
  fixture: ReturnType<typeof makeSplatTransformNodeFixture>,
  rows = 4
): GPUSplatTransformProps {
  const {scene, view} = fixture;
  return {
    id: 'transform-validation',
    scene: scene(rows),
    parameters: view('float32', GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH),
    output: {
      positions: view('float32x3', rows),
      scales: view('float32x3', rows),
      rotations: view('float32x4', rows),
      status: {invalidCount: view('uint32', 1)}
    }
  };
}

it('validates transform ports, local context, aliasing and the portable row cap', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeTransformProps(fixture);
    const {view} = fixture;
    const {output} = props;
    expect(
      () => new GPUSplatTransform(makeTransformProps(fixture, GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS + 1))
    ).toThrow(
      /^transform-validation scene\.positions\.length must be an integer in \[0, 8388608\]/
    );
    const wrongFormat = view(
      'uint32',
      GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH
    ) as unknown as typeof props.parameters;
    expect(() => new GPUSplatTransform({...props, parameters: wrongFormat})).toThrow(
      /^transform-validation parameters must be packed.*float32/
    );
    expect(() => new GPUSplatTransform({...props, parameters: view('float32', 7)})).toThrow(
      /^transform-validation parameters.*8/
    );
    expect(
      () => new GPUSplatTransform({...props, output: {...output, positions: view('float32x3', 3)}})
    ).toThrow(/^transform-validation output\.positions.*4/);
    expect(
      () => new GPUSplatTransform({...props, output: {...output, positions: props.scene.positions}})
    ).toThrow(/^transform-validation.*output\.positions.*scene\.positions/);
    expect(
      () => new GPUSplatTransform({...props, output: {...output, scales: output.positions}})
    ).toThrow(/^transform-validation.*output\.positions.*output\.scales/);
    expect(
      () =>
        new GPUSplatTransform({
          ...props,
          output: {...output, status: {invalidCount: view('uint32', 2)}}
        })
    ).toThrow(/^transform-validation output\.status\.invalidCount.*1/);
    expect(
      () =>
        new GPUSplatTransform({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^transform-validation.*longitude-latitude coordinates/);
  } finally {
    fixture.destroy();
  }
});

it('rejects inherited and non-enumerable unwritten transform certificates', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeTransformProps(fixture);
    const certificate = fixture.view('uint32', 1);
    let certificateReads = 0;
    class StatusWithCertificate {
      get complete() {
        certificateReads++;
        return certificate;
      }
    }
    const statuses = [
      Object.assign(new StatusWithCertificate(), props.output.status),
      Object.defineProperty({...props.output.status}, 'complete', {value: certificate})
    ];
    for (const status of statuses) {
      expect(() => new GPUSplatTransform({...props, output: {...props.output, status}})).toThrow(
        /^transform-validation output\.status\.complete is unsupported/
      );
    }
    expect(certificateReads).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('snapshots nested transform bindings and declares the estimated nodes on empty and nonempty routes', () => {
  for (const rows of [0, 1, 257]) {
    const fixture = makeSplatTransformNodeFixture();
    try {
      const props = makeTransformProps(fixture, rows);
      const contributor = new GPUSplatTransform(props);
      const originalPositions = props.scene.positions;
      const originalStatus = props.output.status.invalidCount;
      props.scene.positions = fixture.view('float32x3', 2);
      props.scene.mask = undefined;
      props.output.status.invalidCount = fixture.view('uint32', 2);
      props.parameters = fixture.view('float32', 1);
      const nodes = contributor.getCommandNodes(fixture.graph);
      expect(contributor.props.scene.positions).toBe(originalPositions);
      expect(contributor.props.output.status.invalidCount).toBe(originalStatus);
      expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
      const sources = auditSplatTransformNodeSources(nodes);
      if (rows) {
        expect(sources.get('transform-validation-classify')).toContain('sceneMask[');
        // Keep the raw words until the shared helper decodes their significands. Arithmetic
        // before that point can erase a subnormal quaternion on a flush-to-zero device.
        expect(sources.get('transform-validation-apply')).toContain(
          'getSplatUnitQuaternion(bitcast<vec4f>(rotation))'
        );
        expect(sources.get('transform-validation-apply')).toContain(
          'getSplatRotationFromUnitQuaternion(getSplatUnitQuaternion(frameRotation))'
        );
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('binary-scales a cancellation-sensitive rotation and rejects invalid similarity parameters', () => {
  const settings = {rotation: [4, 0, 0, 0], scale: 2, translation: [3, 4, 5]} as const;
  expect(Array.from(getGPUSplatTransformParameterValues(settings))).toEqual([
    1, 0, 0, 0, 2, 3, 4, 5
  ]);
  expect(
    Array.from(getGPUSplatTransformParameterValues({...settings, rotation: [1, 5, 5, 7]}))
  ).toEqual([0.25, 1.25, 1.25, 1.75, 2, 3, 4, 5]);
  expect(() => getGPUSplatTransformParameterValues({...settings, scale: 0})).toThrow(
    /^gpu-splat-transform scale.*positive in float32/
  );
  expect(() => getGPUSplatTransformParameterValues({...settings, scale: Number.MIN_VALUE})).toThrow(
    /^gpu-splat-transform scale.*positive in float32/
  );
  expect(() => getGPUSplatTransformParameterValues({...settings, scale: 1e100})).toThrow(
    /^gpu-splat-transform scale.*finite/
  );
  expect(() => getGPUSplatTransformParameterValues({...settings, rotation: [0, 0, 0, 0]})).toThrow(
    /^gpu-splat-transform rotation.*nonzero/
  );
  expect(() =>
    getGPUSplatTransformParameterValues({...settings, rotation: [Infinity, 0, 0, 0]})
  ).toThrow(/^gpu-splat-transform rotation.*finite/);
  expect(() =>
    getGPUSplatTransformParameterValues({...settings, translation: [0, NaN, 0]})
  ).toThrow(/^gpu-splat-transform translation\[1\].*finite/);
});

it.each([
  {rotation: [1, 2, 3, 5]},
  {rotation: [2, -3, 1, 4]} // SciPy similarity fixture.
] as const)('keeps all eight ordinary parameter words bit for bit for $rotation', ({rotation}) => {
  const scale = 1.625;
  const translation = [-0.5, 2, 3] as const;
  const actual = getGPUSplatTransformParameterValues({rotation, scale, translation});
  const expected = new Float32Array([
    ...packBaselineSplatTransformRotation(rotation),
    scale,
    ...translation
  ]);
  expect(new Uint32Array(actual.buffer)).toEqual(new Uint32Array(expected.buffer));
});

it.each([
  {
    name: 'then a quarter turn and a half turn',
    later: [
      [1, 0, 0, 1],
      [0, 1, 0, 0]
    ]
  },
  {
    name: 'then a repeated quarter turn',
    later: [
      [1, 0, 0, 1],
      [1, 0, 0, 1]
    ]
  }
] as const)('packs the first rotation when a getter returns identity $name', ({later}) => {
  const rotations = [[1, 0, 0, 0], ...later] as const;
  let reads = 0;
  const actual = getGPUSplatTransformParameterValues({
    get rotation() {
      return rotations[reads++];
    },
    scale: 1,
    translation: [0, 0, 0]
  });
  expect({reads, words: Array.from(actual)}).toEqual({reads: 1, words: [1, 0, 0, 0, 1, 0, 0, 0]});
});

it('packs a cancellation-sensitive Float32Array rotation supplied by JavaScript', () => {
  const rotation = Float32Array.of(1, 0, 0, 1) as unknown as readonly [
    number,
    number,
    number,
    number
  ];
  const actual = getGPUSplatTransformParameterValues({rotation, scale: 1, translation: [0, 0, 0]});
  expect(Array.from(actual)).toEqual([1, 0, 0, 1, 1, 0, 0, 0]);
});

it('checks ownership but binds only the status for a zero-row transform', () => {
  const fixture = makeSplatTransformNodeFixture();
  const foreign = makeSplatTransformNodeFixture();
  try {
    const props = makeTransformProps(fixture, 0);
    const storage = fixture.view('float32', 1);
    const opacities = fixture.graph.createDataView(storage.buffer, {
      format: 'float32',
      byteOffset: 4,
      length: 0
    });
    const contributor = new GPUSplatTransform({...props, scene: {...props.scene, opacities}});
    expect(contributor.getCommandNodes(fixture.graph).map(node => node.id)).toEqual([
      'transform-validation-clear-invalid'
    ]);
    const foreignOutput = new GPUSplatTransform({
      ...props,
      output: {...props.output, rotations: foreign.view('float32x4', 0)}
    });
    expect(() => foreignOutput.getCommandNodes(fixture.graph)).toThrow(
      /^transform-validation views must belong to the target graph/
    );
  } finally {
    fixture.destroy();
    foreign.destroy();
  }
});
