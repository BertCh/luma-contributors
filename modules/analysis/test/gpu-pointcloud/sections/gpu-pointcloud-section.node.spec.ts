// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPUPointCloudSectionParameterValues,
  GPU_POINT_CLOUD_SECTION_MAXIMUM_CANDIDATE_CAPACITY,
  GPU_POINT_CLOUD_SECTION_MAXIMUM_HALF_WIDTH,
  GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_SECTION_MAXIMUM_VERTEX_COUNT,
  GPUPointCloudSection,
  type GPUPointCloudSectionProps
} from '../../../src/gpu-spatial-analysis/sections/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  cropBentSectionFixture,
  EXPECTED_PDAL_CROP_ROWS,
  getBentSectionFixture,
  projectSectionOnHost
} from './pointcloud-section-reference';

function makeViews(pointCount = 5, vertexCount = 4, capacity = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const scalar = (name: string) => view(name, 'uint32', 1);
  const props = {
    id: 'fixture-section',
    positions: view('points', 'float32x3', pointCount),
    alignment: view('alignment', 'float32x2', vertexCount),
    mask: view('mask', 'uint32', pointCount),
    parameters: view('parameters', 'float32', 1),
    candidateCapacity: 32,
    output: {
      ids: view('ids', 'uint32', capacity),
      chainage: view('chainage', 'float32', capacity),
      signedOffsets: view('signed-offsets', 'float32', capacity),
      elevations: view('elevations', 'float32', capacity),
      validity: scalar('validity'),
      status: {
        count: scalar('count'),
        requiredCount: scalar('required-count'),
        overflow: scalar('overflow'),
        candidateOverflow: scalar('candidate-overflow'),
        complete: scalar('complete')
      }
    }
  } satisfies GPUPointCloudSectionProps;
  return {graph, props, view};
}

it('validates the section validity output as a separate one-row view', () => {
  const {props, view} = makeViews();
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        output: {...props.output, validity: view('long-validity', 'uint32', 2)}
      })
  ).toThrow('fixture-section output.validity must have 1 rows');
});

it('matches hand-projected rows for an independent two-rectangle, three-circle crop', () => {
  const {positions, alignment, mask} = getBentSectionFixture();
  const cropped = cropBentSectionFixture(positions);
  expect(cropped).toEqual(EXPECTED_PDAL_CROP_ROWS);
  expect(projectSectionOnHost(positions, alignment, 1, mask, cropped)).toEqual([
    {sourceRow: 0, chainage: 7, signedOffset: -0.5, elevation: 90},
    {sourceRow: 1, chainage: 3.25, signedOffset: 0.75, elevation: -3},
    {sourceRow: 2, chainage: 2, signedOffset: -1, elevation: 42},
    {sourceRow: 4, chainage: 0, signedOffset: 0, elevation: 4},
    {sourceRow: 5, chainage: 8, signedOffset: 0, elevation: 5},
    {sourceRow: 6, chainage: 4, signedOffset: -0.625, elevation: 60},
    {sourceRow: 8, chainage: 4, signedOffset: 0, elevation: 3},
    {sourceRow: 12, chainage: 6, signedOffset: 0, elevation: 104}
  ]);
  expect(projectSectionOnHost(positions, alignment, 0, mask).map(row => row.sourceRow)).toEqual([
    8, 12
  ]);
  expect(projectSectionOnHost(positions, alignment, 1, mask, [13])).toEqual([
    {sourceRow: 13, chainage: 0, signedOffset: 0, elevation: 106}
  ]);
});

it('projects an exact oblique endpoint at width zero, and a collinear cap extension', () => {
  const alignment = Float32Array.of(0, 0, 3, 4);
  const positions = Float32Array.of(3, 4, 17, 6, 8, 31);
  const endpoint = {sourceRow: 0, chainage: 5, signedOffset: 0, elevation: 17};
  expect(projectSectionOnHost(positions, alignment, 0)).toEqual([endpoint]);
  expect(projectSectionOnHost(positions, alignment, 5)).toEqual([
    endpoint,
    {sourceRow: 1, chainage: 5, signedOffset: 0, elevation: 31}
  ]);
});

it('packs a finite nonnegative half-width into one float32 word', () => {
  expect(getGPUPointCloudSectionParameterValues({halfWidth: 0})).toEqual(Float32Array.of(0));
  expect(getGPUPointCloudSectionParameterValues({halfWidth: 0.1})).toEqual(Float32Array.of(0.1));
  for (const halfWidth of [-1, Infinity, NaN, 2 * GPU_POINT_CLOUD_SECTION_MAXIMUM_HALF_WIDTH]) {
    expect(() => getGPUPointCloudSectionParameterValues({halfWidth})).toThrow(
      `pointcloud-section halfWidth must be a finite number in [0, ${GPU_POINT_CLOUD_SECTION_MAXIMUM_HALF_WIDTH}]`
    );
  }
  let readCount = 0;
  const settings = {
    get halfWidth() {
      return readCount++ === 0 ? 1 : NaN;
    }
  };
  expect(getGPUPointCloudSectionParameterValues(settings)).toEqual(Float32Array.of(1));
  expect(readCount).toBe(1);
});

it('refuses unsupported coordinate models and out-of-range capacities at construction', () => {
  const {props, view} = makeViews();
  for (const candidateCapacity of [
    0,
    1.5,
    GPU_POINT_CLOUD_SECTION_MAXIMUM_CANDIDATE_CAPACITY + 1
  ]) {
    expect(() => new GPUPointCloudSection({...props, candidateCapacity})).toThrow(
      `fixture-section candidateCapacity must be an integer in [1, ${GPU_POINT_CLOUD_SECTION_MAXIMUM_CANDIDATE_CAPACITY}]`
    );
  }
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        positions: view(
          'too-many-points',
          'float32x3',
          GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT + 1
        )
      })
  ).toThrow(
    `fixture-section positions.length must be an integer in [0, ${GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT}]`
  );
  for (const vertexCount of [1, GPU_POINT_CLOUD_SECTION_MAXIMUM_VERTEX_COUNT + 1]) {
    expect(
      () =>
        new GPUPointCloudSection({
          ...props,
          alignment: view(`vertices-${vertexCount}`, 'float32x2', vertexCount)
        })
    ).toThrow(
      `fixture-section alignment.length must be an integer in [2, ${GPU_POINT_CLOUD_SECTION_MAXIMUM_VERTEX_COUNT}]`
    );
  }
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        output: {
          ...props.output,
          ids: view('large-output', 'uint32', GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT + 1)
        }
      })
  ).toThrow(
    `fixture-section output.ids.length must be an integer in [0, ${GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT}]`
  );
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow('fixture-section does not support longitude-latitude coordinates');
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'none'}
      })
  ).toThrow('fixture-section does not support the none metric');
});

it('checks packed format, column lengths, supported status and buffer aliasing', () => {
  const {props, view} = makeViews();
  for (const name of ['positions', 'alignment', 'mask', 'parameters'] as const) {
    const replacement = view(`wrong-${name}`, 'uint32', 1);
    if (name === 'mask') {
      expect(() => new GPUPointCloudSection({...props, mask: replacement})).toThrow(
        'fixture-section mask must have 5 rows'
      );
    } else {
      expect(() => new GPUPointCloudSection({...props, [name]: replacement})).toThrow(
        new RegExp(`^fixture-section ${name} must be packed`)
      );
    }
  }
  expect(
    () => new GPUPointCloudSection({...props, parameters: view('long-settings', 'float32', 2)})
  ).toThrow('fixture-section parameters must have 1 rows');
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        mask: view('wrong-mask-format', 'float32', props.positions.length) as never
      })
  ).toThrow('fixture-section mask must be packed');
  expect(() => new GPUPointCloudSection({...props, output: undefined as never})).toThrow(
    'fixture-section output must contain packed destinations'
  );
  expect(
    () =>
      new GPUPointCloudSection({...props, output: {...props.output, status: undefined as never}})
  ).toThrow('fixture-section output.status must contain named one-row uint32 views');
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        output: {...props.output, ids: view('wrong-id-format', 'float32', 3) as never}
      })
  ).toThrow('fixture-section output.ids must have format uint32');
  for (const name of ['chainage', 'signedOffsets', 'elevations'] as const) {
    expect(
      () =>
        new GPUPointCloudSection({
          ...props,
          output: {...props.output, [name]: view(`short-${name}`, 'float32', 2)}
        })
    ).toThrow(`fixture-section output.${name} must have 3 rows`);
    expect(
      () =>
        new GPUPointCloudSection({
          ...props,
          output: {...props.output, [name]: view(`wrong-${name}`, 'uint32', 3)}
        })
    ).toThrow(`fixture-section output.${name} must be packed`);
  }
  for (const name of Object.keys(props.output.status) as (keyof typeof props.output.status)[]) {
    expect(
      () =>
        new GPUPointCloudSection({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, [name]: view(`long-${name}`, 'uint32', 2)}
          }
        })
    ).toThrow(
      new RegExp(`^fixture-section output\\.status\\.${name} must (?:have|contain) (?:1|one)`)
    );
    expect(
      () =>
        new GPUPointCloudSection({
          ...props,
          output: {...props.output, status: {...props.output.status, [name]: undefined}}
        })
    ).toThrow(new RegExp(`^fixture-section output\\.status\\.${name}`));
    expect(
      () =>
        new GPUPointCloudSection({
          ...props,
          output: {
            ...props.output,
            status: {...props.output.status, [name]: view(`wrong-${name}`, 'float32', 1)}
          }
        })
    ).toThrow(
      new RegExp(`^fixture-section output\\.status\\.${name} must (?:have format|be packed)`)
    );
  }
  const unsupported = {...props.output.status, approximation: view('extra-status', 'uint32', 1)};
  expect(
    () => new GPUPointCloudSection({...props, output: {...props.output, status: unsupported}})
  ).toThrow('fixture-section output.status.approximation is unsupported');
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        output: {...props.output, signedOffsets: props.output.chainage}
      })
  ).toThrow('output.signedOffsets conflicts with output.chainage');
  expect(
    () =>
      new GPUPointCloudSection({
        ...props,
        output: {...props.output, chainage: props.parameters}
      })
  ).toThrow('fixture-section output.chainage must have 3 rows');
  const alignedMask = makeViews(3);
  expect(
    () =>
      new GPUPointCloudSection({
        ...alignedMask.props,
        output: {...alignedMask.props.output, ids: alignedMask.props.mask}
      })
  ).toThrow('output.ids conflicts with mask');
});

it('refuses an overflow getter that redirects the captured count destination', () => {
  const {props, view} = makeViews();
  const replacementCount = view('replacement-count', 'uint32', 1);
  const originalOverflow = props.output.status.overflow;
  const status: GPUPointCloudSectionProps['output']['status'] = {
    ...props.output.status,
    get overflow() {
      status.count = replacementCount;
      return originalOverflow;
    }
  };
  expect(() => new GPUPointCloudSection({...props, output: {...props.output, status}})).toThrow(
    'fixture-section output.status.count changed while output.status was being read'
  );
});

it('snapshots nested ports and budgets nearest search, scan and guarded gather', () => {
  const {graph, props, view} = makeViews();
  const originalValidity = props.output.validity;
  const section = new GPUPointCloudSection(props);
  props.alignment = view('changed-alignment', 'float32x2', 2);
  props.output.validity = view('changed-validity', 'uint32', 2);
  props.output.ids = view('changed-ids', 'uint32', 0);
  const nodes = section.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(section.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(
    nodes.filter(node => !node.id.startsWith('fixture-section-internal-'))
  );
  expect(sources.get('fixture-section-prepare-alignment')).toContain(
    'lineOffsetsOffset + 1u] = 4u'
  );
  expect(sources.get('fixture-section-scatter')).toContain('OUTPUT_CAPACITY: u32 = 3u');
  expect(sources.get('fixture-section-gather')).toContain('3u * sourceRow + 2u');
  const completeness = nodes.find(node => node.id === 'fixture-section-completeness');
  const writesValidity = (view: typeof originalValidity) =>
    completeness?.resources?.some(
      resource =>
        'buffer' in resource && resource.usage === 'storage-read-write' && resource.buffer === view
    );
  expect(writesValidity(originalValidity)).toBe(true);
  expect(writesValidity(props.output.validity)).toBe(false);
});

it.each([
  0, 5
])('accepts unused views that end at the buffer boundary with %d source rows', pointCount => {
  const {graph, props, view} = makeViews(pointCount);
  const emptyAtEnd = <Format extends 'float32' | 'float32x3' | 'uint32'>(
    name: string,
    format: Format
  ) => {
    const backing = view(name, format, 1);
    return graph.createDataView(backing.buffer, {
      format,
      length: 0,
      byteOffset: backing.buffer.byteLength
    });
  };
  const positions = pointCount === 0 ? emptyAtEnd('empty-points', 'float32x3') : props.positions;
  const mask = pointCount === 0 ? emptyAtEnd('empty-mask', 'uint32') : props.mask;
  const output = {
    ...props.output,
    ids: emptyAtEnd('empty-ids', 'uint32'),
    chainage: emptyAtEnd('empty-chainage', 'float32'),
    signedOffsets: emptyAtEnd('empty-signed-offsets', 'float32'),
    elevations: emptyAtEnd('empty-elevations', 'float32')
  };
  const section = new GPUPointCloudSection({...props, positions, mask, output});
  const nodes = section.getCommandNodes(graph);
  expect(nodes.some(node => node.id === 'fixture-section-cardinality')).toBe(true);
  expect(nodes.some(node => node.id === 'fixture-section-gather')).toBe(false);
  expect(nodes.some(node => node.id === 'fixture-section-query-positions')).toBe(pointCount > 0);
});
