// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {
  GPUDepthOdometry,
  type GPUDepthOdometryFrame,
  type GPUDepthOdometryProps
} from '../../../src/raster-analysis/image-feature-match/depth-odometry/gpu-depth-odometry';
import {getGPUDepthOdometryParameterValues} from '../../../src/raster-analysis/image-feature-match/depth-odometry/depth-odometry-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  composeReferencePoses,
  IDENTITY_CAMERA,
  invertReferencePose,
  makeDepthOdometryScene,
  makeNearestDepthBoundaryScene,
  makeScaledTetrahedronScene,
  makeUnpairedInlierScene,
  referenceDepthOdometry,
  ROTATED_CAMERA,
  TRANSLATED_CAMERA
} from './depth-odometry-reference';

const devices: ReturnType<typeof createKernelAuditContext>['device'][] = [];
afterEach(() => {
  for (const device of devices.splice(0)) device.destroy();
});

function fixture() {
  const context = createKernelAuditContext('depth-odometry');
  const {view} = context;
  devices.push(context.device);
  const frame = (): GPUDepthOdometryFrame => ({
    grid: {width: 64, height: 60},
    coordinates: view('float32', 26),
    depth: {
      id: 'depth',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', 64 * 60)},
      validity: view('uint32', 64 * 60)
    }
  });
  const scalar = () => view('uint32', 1);
  const pose = () => ({transform: view('float32', 12), validity: scalar()});
  const props = {
    id: 'odometry-node',
    first: frame(),
    second: frame(),
    matches: {
      leftRows: view('uint32', 15),
      rightRows: view('uint32', 15),
      status: {
        count: scalar(),
        requiredCount: scalar(),
        overflow: scalar(),
        complete: scalar(),
        candidateOverflow: scalar()
      }
    },
    parameters: view('float32', 9),
    previousPose: pose(),
    knownPose: view('float32', 12),
    output: {
      relativeTransform: view('float32', 12),
      validity: scalar(),
      inlierCount: scalar(),
      path: pose(),
      drift: {values: view('float32', 2), validity: scalar()},
      status: {
        complete: scalar(),
        invalidCount: scalar(),
        inputIncomplete: scalar(),
        approximation: scalar()
      }
    }
  } satisfies GPUDepthOdometryProps;
  return {...context, props};
}

it('validates odometry shapes, coordinate context, optional ports and aliases before declaring work', () => {
  const context = fixture();
  const {props, view} = context;
  const before = getAuditResourceCounts(context);
  const refusals: readonly [Partial<GPUDepthOdometryProps>, RegExp][] = [
    [{first: {...props.first, grid: {width: 0, height: 60}}}, /first\.grid\.width.*1.*4096/],
    [{second: {...props.second, grid: {width: 64, height: 4097}}}, /second\.grid\.height.*1.*4096/],
    [{first: {...props.first, coordinates: view('float32', 25)}}, /first\.coordinates.*1.*4096/],
    [
      {
        first: {
          ...props.first,
          coordinates: view('uint32', 26) as unknown as GraphDataView<'float32'>
        }
      },
      /first\.coordinates.*packed.*float32/
    ],
    [
      {first: {...props.first, depth: {...props.first.depth, scale: 2}}},
      /first\.depth\.scale.*identity/
    ],
    [
      {first: {...props.first, depth: {...props.first.depth, noDataValue: 5}}},
      /first\.depth\.noDataValue.*validity/
    ],
    [
      {
        first: {
          ...props.first,
          depth: {...props.first.depth, storage: {kind: 'buffer', values: view('float32', 9)}}
        }
      },
      /first\.depth\.storage\.values.*3840/
    ],
    [
      {
        second: {...props.second, depth: {...props.second.depth, validity: view('uint32', 3)}}
      },
      /second\.depth\.validity.*3840/
    ],
    [{matches: {...props.matches, leftRows: view('uint32', 4097)}}, /matches\.leftRows.*1.*4096/],
    [{matches: {...props.matches, rightRows: view('uint32', 2)}}, /matches\.rightRows.*15/],
    [
      {
        matches: {...props.matches, status: {...props.matches.status, complete: view('uint32', 2)}}
      },
      /matches\.status\.complete.*1 row/
    ],
    [{parameters: view('float32', 8)}, /parameters.*9 rows/],
    [
      {previousPose: {...props.previousPose, transform: view('float32', 16)}},
      /previousPose\.transform.*12/
    ],
    [{knownPose: view('float32', 16)}, /knownPose.*12/],
    [{knownPose: undefined}, /knownPose and output\.drift.*together/],
    [
      {output: {...props.output, relativeTransform: view('float32', 13)}},
      /output\.relativeTransform.*12/
    ],
    [{output: {...props.output, validity: view('uint32', 2)}}, /output\.validity.*1 row/],
    [
      {output: {...props.output, drift: {...props.output.drift, values: view('float32', 3)}}},
      /output\.drift\.values.*2/
    ],
    [
      {
        output: {...props.output, status: {...props.output.status, overflow: view('uint32', 1)}}
      } as Partial<GPUDepthOdometryProps>,
      /output\.status\.overflow has no writer/
    ],
    [
      {
        output: {...props.output, status: {...props.output.status, invalidCount: view('uint32', 2)}}
      },
      /output\.status\.invalidCount.*1 row/
    ],
    [
      {output: {...props.output, inlierCount: props.matches.status.count}},
      /output\.inlierCount.*matches\.status\.count/
    ],
    [
      {output: {...props.output, inlierCount: props.output.validity}},
      /output\.validity.*output\.inlierCount.*overlap/
    ],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /spatialContext.*longitude-latitude/
    ],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'native', datum: 'WGS84'}},
      /spatialContext.*no projected frame or datum/
    ]
  ];
  // Preparing additional views is fixture work. Each failed construction must declare nothing.
  const afterFixture = getAuditResourceCounts(context);
  expect(afterFixture.nodes).toBe(before.nodes);
  for (const [change, message] of refusals) {
    expect(() => new GPUDepthOdometry({...props, ...change})).toThrow(message);
    expect(() => new GPUDepthOdometry({...props, ...change})).toThrow(/^odometry-node /);
  }
  expect(getAuditResourceCounts(context)).toEqual(afterFixture);
});

it('rejects hidden writable status destinations and accepts ordinary metadata', () => {
  const {props, view} = fixture();
  const {status} = props.output;
  const overflow = view('uint32', 1);
  const inherited = Object.assign(Object.create({overflow}) as typeof status, status);
  const nonEnumerable = Object.defineProperty({...status}, 'overflow', {value: overflow});
  for (const candidate of [inherited, nonEnumerable]) {
    expect(
      () => new GPUDepthOdometry({...props, output: {...props.output, status: candidate}})
    ).toThrow(
      /^odometry-node output\.status\.overflow has no writer; supported fields: complete, invalidCount, inputIncomplete, approximation/
    );
  }
  const metadata = {...status, label: 'pose diagnostics', overflow: 'annotated in the match stage'};
  expect(new GPUDepthOdometry({...props, output: {...props.output, status: metadata}}).id).toBe(
    'odometry-node'
  );
});

it('packs intrinsics and radius and rejects out-of-range float32 parameters', () => {
  const first = {focalLengthX: 9, focalLengthY: 10, principalPointX: 4, principalPointY: 5};
  const second = {focalLengthX: 6, focalLengthY: 7, principalPointX: -3, principalPointY: 2};
  expect(
    Array.from(getGPUDepthOdometryParameterValues({first, second, inlierRadius: 0.25}))
  ).toEqual([9, 10, 4, 5, 6, 7, -3, 2, 0.25]);
  expect(() =>
    getGPUDepthOdometryParameterValues({first: {...first, focalLengthY: 0}, second})
  ).toThrow(/^depth-odometry first\.focalLengthY.*finite number.*100000000/);
  expect(() =>
    getGPUDepthOdometryParameterValues({first, second: {...second, principalPointX: NaN}})
  ).toThrow(/^depth-odometry second\.principalPointX.*-100000000.*100000000/);
  expect(() => getGPUDepthOdometryParameterValues({first, second, inlierRadius: -1})).toThrow(
    /^depth-odometry inlierRadius.*finite number.*100000000/
  );
});

it('keeps validated shapes and status evidence and declares a bounded, parseable moment tree', () => {
  const {props, graph, view} = fixture();
  const evidence = props.matches.status.complete;
  const hiddenStatus = Object.create(props.matches.status) as typeof props.matches.status;
  props.matches.status = hiddenStatus;
  const odometry = new GPUDepthOdometry(props);
  props.first.grid.width = 1;
  props.matches.leftRows = view('uint32', 1);
  props.matches.status.complete = view('uint32', 2);
  props.output.drift.values = view('float32', 3);
  const nodes = odometry.getCommandNodes(graph);
  expect(nodes).toHaveLength(24);
  expect(nodes).toHaveLength(odometry.estimatedCommandNodeCount);
  expect(
    nodes[0].resources?.some(
      resource =>
        'buffer' in resource && resource.buffer === evidence && resource.usage === 'storage-read'
    )
  ).toBe(true);
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources).toHaveLength(nodes.length);
  for (const {id, source} of sources) {
    expect(new WgslReflect(source).entry.compute, id).toHaveLength(1);
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(7);
  }
  expect(sources.find(({id}) => id.endsWith('-lift-first'))?.source).toContain('64.0, 60.0');
  expect(sources.find(({id}) => id.endsWith('-initial-merge-1'))?.source).toContain(
    'index * 2u + 1u < 15u'
  );
  expect(sources.find(({id}) => id.endsWith('-refinement-fit'))?.source).toContain(
    'getSymmetricEigen_4'
  );
});

it('checks independent support, camera direction and a two-step camera path', () => {
  const expected = referenceDepthOdometry(makeDepthOdometryScene(ROTATED_CAMERA, 'contaminated'));
  expect(expected).toMatchObject({
    valid: true,
    invalidCount: 4,
    inlierCount: 8,
    inlierRows: [0, 1, 2, 3, 4, 5, 6, 7]
  });
  const plane = referenceDepthOdometry(makeDepthOdometryScene(ROTATED_CAMERA, 'planar'));
  expect(plane).toMatchObject({
    valid: false,
    invalidCount: 0,
    inlierCount: 0,
    inlierRows: [0, 1, 2, 3]
  });
  const path = composeReferencePoses(
    invertReferencePose(TRANSLATED_CAMERA),
    invertReferencePose(ROTATED_CAMERA)
  );
  expect(path).toEqual([0, 1, 0, -0.25, -1, 0, 0, 0.75, 0, 0, 1, -1]);
});

it('classifies the same tetrahedron at two depth scales', () => {
  for (const scale of [0.01, 1]) {
    expect(referenceDepthOdometry(makeScaledTetrahedronScene(scale))).toMatchObject({
      valid: true,
      invalidCount: 0,
      inlierCount: 4
    });
  }
});

it('checks the independent refit probes, unpaired support and pixel-center boundary fixtures', () => {
  const refit = makeDepthOdometryScene(IDENTITY_CAMERA, 'refit');
  const biasedPose = [...IDENTITY_CAMERA];
  biasedPose[3] = -0.076;
  expect(referenceDepthOdometry({...refit, relative: biasedPose}).inlierRows).toEqual([
    0, 1, 2, 3, 4, 5, 6, 7
  ]);
  expect(referenceDepthOdometry(refit).inlierRows).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8]);
  expect(referenceDepthOdometry(makeUnpairedInlierScene())).toMatchObject({
    valid: true,
    invalidCount: 1,
    inlierCount: 4,
    inlierRows: [0, 1, 2, 4]
  });
  for (const column of [0.5 - 2 ** -25, 0.5, 0.5 + 2 ** -24]) {
    expect(referenceDepthOdometry(makeNearestDepthBoundaryScene(column))).toMatchObject({
      valid: true,
      invalidCount: 0,
      inlierCount: 5
    });
  }
});
