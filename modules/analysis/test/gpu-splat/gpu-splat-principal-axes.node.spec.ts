// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatPrincipalAxesParameterValues,
  GPUSplatPrincipalAxes,
  GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE,
  GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS,
  GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH,
  type GPUSplatPrincipalAxesProps
} from '@luma-contributors/analysis/splat-analysis';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeFixture(rowCount = 257) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `axes-fixture-${serial++}`, format, length);
  const props = {
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      mask: view('uint32', rowCount)
    },
    output: {
      eigenvalues: view('float32x3', rowCount),
      majorAxes: view('float32x3', rowCount),
      middleAxes: view('float32x3', rowCount),
      minorAxes: view('float32x3', rowCount),
      anisotropy: view('float32x3', rowCount),
      covariances: view('float32', rowCount * GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE),
      rowStatus: view('uint32', rowCount),
      status: {invalidCount: view('uint32', 1)}
    },
    parameters: view('float32', GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH)
  };
  return {device, graph, view, props, rowCount};
}

it('accepts disjoint aligned eigenvalues and rowStatus in one buffer and rejects conflicting bindings', () => {
  const {device, graph, props} = makeFixture(1);
  try {
    const buffer = graph.createTransientBuffer({
      id: 'axes-shared-classification',
      usage: Buffer.STORAGE,
      byteLength: 260
    });
    const eigenvalues = graph.createDataView(buffer, {format: 'float32x3', length: 1});
    const rowStatus = graph.createDataView(buffer, {format: 'uint32', length: 1, byteOffset: 256});
    const contributor = new GPUSplatPrincipalAxes({
      ...props,
      output: {...props.output, eigenvalues, rowStatus}
    });
    expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(2);

    // Different logical rows within one storage alignment window overlap when bound together.
    const unalignedStatus = graph.createDataView(buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 12
    });
    expect(
      () =>
        new GPUSplatPrincipalAxes({
          ...props,
          output: {...props.output, eigenvalues, rowStatus: unalignedStatus}
        })
    ).toThrow(
      /^gpu-splat-principal-axes.*output\.eigenvalues.*output\.rowStatus.*aligned binding.*overlap/
    );

    // Separate passes can share an alignment window when their logical writes are disjoint.
    const nextCovariances = graph.createDataView(buffer, {
      format: 'float32',
      length: 6,
      byteOffset: 12
    });
    expect(
      () =>
        new GPUSplatPrincipalAxes({
          ...props,
          output: {...props.output, eigenvalues, covariances: nextCovariances}
        })
    ).not.toThrow();

    // Covariance and rowStatus have disjoint byte ranges but the describe pass binds opposite access.
    const covariances = graph.createDataView(buffer, {format: 'float32', length: 6});
    expect(
      () => new GPUSplatPrincipalAxes({...props, output: {...props.output, covariances, rowStatus}})
    ).toThrow(/^gpu-splat-principal-axes.*output\.covariances conflicts with output\.rowStatus/);
  } finally {
    device.destroy();
  }
});

it('rejects wrong formats, lengths, coordinates and aliased outputs', () => {
  const {device, view, props, rowCount} = makeFixture();
  try {
    const reject = (changes: Partial<GPUSplatPrincipalAxesProps>, message: RegExp) => {
      expect(() => new GPUSplatPrincipalAxes({...props, ...changes})).toThrow(message);
    };
    reject(
      {scene: {...props.scene, scales: view('float32x3', rowCount - 1)}},
      /^gpu-splat-principal-axes scene\.scales.*257/
    );
    reject(
      {
        scene: {
          ...props.scene,
          positions: view('float32x3', GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS + 1),
          scales: view('float32x3', GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS + 1),
          rotations: view('float32x4', GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS + 1),
          opacities: view('float32', GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS + 1),
          mask: undefined
        }
      },
      /^gpu-splat-principal-axes scene\.positions\.length.*5592405/
    );
    reject(
      {
        output: {
          ...props.output,
          majorAxes: view('uint32', rowCount) as unknown as GraphDataView<'float32x3'>
        }
      },
      /^gpu-splat-principal-axes output\.majorAxes.*float32x3/
    );
    reject(
      {output: {...props.output, covariances: view('float32', rowCount)}},
      /^gpu-splat-principal-axes output\.covariances.*1542/
    );
    reject(
      {output: {...props.output, rowStatus: view('uint32', rowCount - 1)}},
      /^gpu-splat-principal-axes output\.rowStatus.*257/
    );
    reject(
      {output: {...props.output, status: {invalidCount: view('uint32', 2)}}},
      /^gpu-splat-principal-axes output\.status\.invalidCount.*1/
    );
    const status = {...props.output.status, overflow: view('uint32', 1)};
    reject(
      {output: {...props.output, status}},
      /^gpu-splat-principal-axes output\.status\.overflow.*invalidCount/
    );
    reject(
      {parameters: view('float32', GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH + 1)},
      /^gpu-splat-principal-axes parameters.*1/
    );
    reject(
      {output: {...props.output, majorAxes: props.scene.scales}},
      /^gpu-splat-principal-axes.*output\.majorAxes conflicts with scene\.scales/
    );
    reject(
      {output: {...props.output, middleAxes: props.output.majorAxes}},
      /^gpu-splat-principal-axes.*output\.majorAxes.*output\.middleAxes.*overlap/
    );
    reject(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /^gpu-splat-principal-axes.*longitude-latitude/
    );
  } finally {
    device.destroy();
  }
});

it('packs the float32 tolerance and refuses values outside its range', () => {
  expect(Array.from(getGPUSplatPrincipalAxesParameterValues())).toEqual([Math.fround(1e-5)]);
  expect(Array.from(getGPUSplatPrincipalAxesParameterValues({degeneracyTolerance: 0}))).toEqual([
    0
  ]);
  expect(Array.from(getGPUSplatPrincipalAxesParameterValues({degeneracyTolerance: 1}))).toEqual([
    1
  ]);
  for (const degeneracyTolerance of [-1, 2, Infinity, NaN]) {
    expect(() => getGPUSplatPrincipalAxesParameterValues({degeneracyTolerance})).toThrow(
      /^gpu-splat-principal-axes degeneracyTolerance must be a finite number in \[0, 1\]/
    );
  }
});

it('rejects inherited and non-enumerable unsupported scalar status destinations', () => {
  const {device, view, props} = makeFixture(2);
  try {
    const complete = view('uint32', 1);
    let getterCalls = 0;
    const prototype = Object.defineProperty({}, 'complete', {
      get: () => {
        getterCalls++;
        return complete;
      }
    });
    const inherited = Object.assign(Object.create(prototype), props.output.status);
    const nonEnumerable = Object.defineProperty({...props.output.status}, 'complete', {
      value: complete
    });
    for (const status of [inherited, nonEnumerable]) {
      expect(
        () => new GPUSplatPrincipalAxes({...props, output: {...props.output, status}})
      ).toThrow(
        /^gpu-splat-principal-axes output\.status\.complete is unsupported; accepted fields are invalidCount$/
      );
    }
    expect(getterCalls).toBe(0);
  } finally {
    device.destroy();
  }
});

it('snapshots literal settings and nested ports and audits the declared WGSL', () => {
  const {device, graph, view, props} = makeFixture();
  try {
    const literalProps = {...props, parameters: undefined, degeneracyTolerance: 0.1};
    const runtime = new GPUSplatPrincipalAxes({...props, id: 'axes-runtime'});
    const literal = new GPUSplatPrincipalAxes(literalProps);
    const otherLiteral = new GPUSplatPrincipalAxes({
      ...literalProps,
      id: 'axes-other-literal',
      degeneracyTolerance: 0.2
    });
    const retained = [
      props.scene.positions,
      props.output.middleAxes,
      props.output.status.invalidCount
    ];
    const replacements = [view('float32x3', 1), view('float32x3', 1), view('uint32', 1)] as const;
    [props.scene.positions, props.output.middleAxes, props.output.status.invalidCount] =
      replacements;
    literalProps.degeneracyTolerance = 0.75;
    props.parameters = view('float32', 2);

    const classifications = new Set<string>();
    for (const contributor of [literal, otherLiteral, runtime]) {
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeGreaterThan(2);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      const sources = getParsedKernelSources(nodes);
      expect(sources.configurations.length).toBeGreaterThan(0);
      for (const {id, source, constants} of sources.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
      const [classify] = sources.getConfigurations(`${contributor.id}-classify`);
      expect(classify.source).toContain('let tolerance = parameters[parametersOffset];');
      classifications.add(classify.configurationKey);
      expect(nodes.some(node => node.id === `${contributor.id}-parameters-upload`)).toBe(
        contributor !== runtime
      );
      const resources = JSON.stringify(
        nodes.flatMap(node =>
          (node.resources ?? []).flatMap(resource =>
            'buffer' in resource && resource.buffer
              ? ['id' in resource.buffer ? resource.buffer.id : resource.buffer.buffer.id]
              : []
          )
        )
      );
      for (const view of retained) expect(resources).toContain(`"${view.buffer.id}"`);
      for (const view of replacements) expect(resources).not.toContain(`"${view.buffer.id}"`);
      expect(resources).not.toContain(`"${props.parameters.buffer.id}"`);
    }
    expect(classifications.size).toBe(1);
  } finally {
    device.destroy();
  }
});

it('validates ownership but skips storage binding checks on inactive scene and parameter views', () => {
  const {device, graph, props} = makeFixture(0);
  try {
    const makeInactiveSubview = (owner: GPUCommandGraph, id: string, length: number) => {
      const buffer = owner.createTransientBuffer({id, usage: Buffer.COPY_SRC, byteLength: 4});
      return owner.createDataView(buffer, {format: 'float32', length});
    };
    const opacities = makeInactiveSubview(graph, 'inactive-opacity', 0);
    const parameters = makeInactiveSubview(graph, 'inactive-parameters', 1);
    const empty = {...props, scene: {...props.scene, opacities}, parameters};
    expect(new GPUSplatPrincipalAxes(empty).getCommandNodes(graph).map(node => node.id)).toEqual([
      'gpu-splat-principal-axes-clear-invalid-count'
    ]);

    const foreign = new GPUCommandGraph(device);
    const foreignParameters = makeInactiveSubview(foreign, 'foreign-parameters', 1);
    expect(() =>
      new GPUSplatPrincipalAxes({...empty, parameters: foreignParameters}).getCommandNodes(graph)
    ).toThrow(/^gpu-splat-principal-axes views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('declares two passes for the minimum nonempty output layout', () => {
  const {device, graph, props} = makeFixture();
  try {
    const {eigenvalues, covariances, rowStatus} = props.output;
    const contributor = new GPUSplatPrincipalAxes({
      ...props,
      output: {eigenvalues, covariances, rowStatus}
    });
    expect(contributor.estimatedCommandNodeCount).toBe(2);
    expect(contributor.getCommandNodes(graph).map(node => node.id)).toEqual([
      'gpu-splat-principal-axes-classify',
      'gpu-splat-principal-axes-describe'
    ]);
  } finally {
    device.destroy();
  }
});
