// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {
  GPUSplatSelection,
  GPU_SPLAT_SELECTION_MAXIMUM_CLASSES,
  GPU_SPLAT_SELECTION_PARAMETER_LENGTH,
  getGPUSplatSelectionParameterValues,
  type GPUSplatSelectionProps
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS} from '../../src/splat-analysis/operations/gpu-splat-transform-validity';
import {
  auditSplatTransformNodeSources,
  makeSplatTransformNodeFixture
} from './gpu-splat-transform-test-utils';

function makeSelectionProps(
  fixture: ReturnType<typeof makeSplatTransformNodeFixture>,
  rows = 4
): GPUSplatSelectionProps {
  const {scene, view} = fixture;
  return {
    id: 'selection-validation',
    scene: scene(rows),
    criteria: {
      box: true,
      sphere: true,
      opacityRange: true,
      largestScaleRange: true,
      classes: {mode: 'exclude', capacity: GPU_SPLAT_SELECTION_MAXIMUM_CLASSES}
    },
    regionMode: 'extent',
    parameters: view('uint32', GPU_SPLAT_SELECTION_PARAMETER_LENGTH),
    output: {
      mask: view('uint32', rows),
      status: {keptCount: view('uint32', 1), invalidCount: view('uint32', 1)}
    }
  };
}

it('validates selection ports, caps, local context and aliasing', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeSelectionProps(fixture);
    const {view} = fixture;
    const {output} = props;
    expect(
      () => new GPUSplatSelection(makeSelectionProps(fixture, GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS + 1))
    ).toThrow(/^selection-validation scene\.positions\.length.*8388608/);
    expect(
      () => new GPUSplatSelection({...props, criteria: {classes: {mode: 'exclude', capacity: 33}}})
    ).toThrow(/^selection-validation criteria\.classes\.capacity.*32/);
    expect(
      () => new GPUSplatSelection({...props, scene: {...props.scene, semanticIds: undefined}})
    ).toThrow(/^selection-validation scene\.semanticIds must be given/);
    const wrongFormat = view(
      'float32',
      GPU_SPLAT_SELECTION_PARAMETER_LENGTH
    ) as unknown as typeof props.parameters;
    expect(() => new GPUSplatSelection({...props, parameters: wrongFormat})).toThrow(
      /^selection-validation parameters must be packed.*uint32/
    );
    expect(() => new GPUSplatSelection({...props, parameters: view('uint32', 51)})).toThrow(
      /^selection-validation parameters.*52/
    );
    expect(
      () => new GPUSplatSelection({...props, output: {...output, mask: view('uint32', 3)}})
    ).toThrow(/^selection-validation output\.mask.*4/);
    expect(
      () =>
        new GPUSplatSelection({
          ...props,
          output: {...output, status: {...output.status, keptCount: view('uint32', 2)}}
        })
    ).toThrow(/^selection-validation output\.status\.keptCount.*1/);
    expect(
      () => new GPUSplatSelection({...props, output: {...output, mask: props.scene.mask!}})
    ).toThrow(/^selection-validation.*output\.mask.*scene\.mask/);
    expect(
      () =>
        new GPUSplatSelection({
          ...props,
          output: {...output, status: {...output.status, keptCount: output.status.invalidCount}}
        })
    ).toThrow(/^selection-validation.*output\.status\.keptCount.*output\.status\.invalidCount/);
    expect(
      () =>
        new GPUSplatSelection({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^selection-validation.*longitude-latitude coordinates/);
  } finally {
    fixture.destroy();
  }
});

it('rejects inherited and non-enumerable unwritten selection certificates', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeSelectionProps(fixture);
    const certificate = fixture.view('uint32', 1);
    const oldStatus = {...props.output.status, count: certificate};
    expect(
      () => new GPUSplatSelection({...props, output: {...props.output, status: oldStatus}})
    ).toThrow(/^selection-validation output\.status\.count is unsupported/);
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
      expect(() => new GPUSplatSelection({...props, output: {...props.output, status}})).toThrow(
        /^selection-validation output\.status\.complete is unsupported/
      );
    }
    expect(certificateReads).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('snapshots selection criteria and bindings and audits each fixed-shape route', () => {
  for (const rows of [0, 1, 257]) {
    const fixture = makeSplatTransformNodeFixture();
    try {
      const props = makeSelectionProps(fixture, rows);
      const contributor = new GPUSplatSelection(props);
      const originalMask = props.scene.mask;
      const originalKeptCount = props.output.status.keptCount;
      props.criteria.classes!.capacity = 0;
      props.criteria.classes!.mode = 'include';
      props.criteria.box = false;
      props.regionMode = 'centers';
      props.scene.mask = undefined;
      props.output.status.keptCount = fixture.view('uint32', 2);
      const nodes = contributor.getCommandNodes(fixture.graph);
      expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
      expect(contributor.props.scene.mask).toBe(originalMask);
      expect(contributor.props.output.status.keptCount).toBe(originalKeptCount);
      const sources = auditSplatTransformNodeSources(nodes);
      if (rows) {
        const select = sources.get('selection-validation-select');
        expect(select).toContain('], 32u)');
        expect(select).toContain('if (classMatches != bool(0u))');
        expect(select).toContain('let supportScale = largestScale');
        expect(select).toContain('let boxSupport');
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('packs exact uint32 class IDs and validates enabled settings and class-list capacity', () => {
  const classes = {classes: {mode: 'exclude', capacity: 2}} as const;
  expect(
    Array.from(
      getGPUSplatSelectionParameterValues(classes, {classIds: [0xfffffffe, 0xffffffff]}).slice(
        19,
        23
      )
    )
  ).toEqual([2, 0xfffffffe, 0xffffffff, 0]);
  expect(() => getGPUSplatSelectionParameterValues(classes, {classIds: [1, 2, 3]})).toThrow(
    /^gpu-splat-selection classIds\.length.*2/
  );
  expect(() => getGPUSplatSelectionParameterValues(classes, {classIds: [0x100000000]})).toThrow(
    /^gpu-splat-selection classIds\[0\].*4294967295/
  );
  expect(() =>
    getGPUSplatSelectionParameterValues({sphere: true}, {sphere: {center: [0, 0, 0], radius: -1}})
  ).toThrow(/^gpu-splat-selection sphere\.radius.*nonnegative/);
  expect(() =>
    getGPUSplatSelectionParameterValues(
      {box: true},
      {box: {center: [0, 0, 0], halfSizes: [1, -1, 1], rotation: [1, 0, 0, 0]}}
    )
  ).toThrow(/^gpu-splat-selection box\.halfSizes.*nonnegative/);
  expect(() =>
    getGPUSplatSelectionParameterValues({opacityRange: true}, {opacityRange: [0.8, 0.2]})
  ).toThrow(/^gpu-splat-selection opacityRange.*ordered/);
  expect(() =>
    getGPUSplatSelectionParameterValues(
      {largestScaleRange: true},
      {largestScaleRange: [0, Infinity]}
    )
  ).toThrow(/^gpu-splat-selection largestScaleRange\[1\].*finite/);
  expect(() => getGPUSplatSelectionParameterValues({}, {supportSigma: NaN})).toThrow(
    /^gpu-splat-selection supportSigma.*finite/
  );
});

it('declares a selection with no optional criteria or mask', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeSelectionProps(fixture);
    const contributor = new GPUSplatSelection({
      ...props,
      scene: {...props.scene, mask: undefined, semanticIds: undefined},
      criteria: {}
    });
    const sources = auditSplatTransformNodeSources(contributor.getCommandNodes(fixture.graph));
    expect(sources.get('selection-validation-select')).not.toContain(
      'var<storage, read> parameters'
    );
  } finally {
    fixture.destroy();
  }
});

it('checks ownership of inactive parameters and requires storage usage only on the active route', () => {
  const fixture = makeSplatTransformNodeFixture();
  const foreign = makeSplatTransformNodeFixture();
  try {
    const {graph} = fixture;
    const props = makeSelectionProps(fixture);
    const handle = graph.createTransientBuffer({
      id: 'inactive-parameters',
      byteLength: 4 * GPU_SPLAT_SELECTION_PARAMETER_LENGTH,
      usage: Buffer.COPY_DST
    });
    const parameters = graph.createDataView(handle, {
      format: 'uint32',
      length: GPU_SPLAT_SELECTION_PARAMETER_LENGTH
    });
    const inactive = new GPUSplatSelection({...props, criteria: {}, parameters});
    expect(() => inactive.getCommandNodes(graph)).not.toThrow();
    const active = new GPUSplatSelection({...props, parameters});
    expect(() => active.getCommandNodes(graph)).toThrow(/parameters.*STORAGE/);
    const foreignInactive = new GPUSplatSelection({
      ...props,
      criteria: {},
      parameters: foreign.view('uint32', GPU_SPLAT_SELECTION_PARAMETER_LENGTH)
    });
    expect(() => foreignInactive.getCommandNodes(graph)).toThrow(
      /^selection-validation views must belong to the target graph/
    );
  } finally {
    fixture.destroy();
    foreign.destroy();
  }
});
