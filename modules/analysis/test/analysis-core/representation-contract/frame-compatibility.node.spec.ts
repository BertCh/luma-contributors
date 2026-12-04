// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {runInNewContext} from 'node:vm';
import {expect, it} from 'vitest';
import type {GPUSpatialFrame} from '../../../src/analysis-core/contracts/spatial-context';
import {createGPULocalSpatialFrame} from '../../../src/analysis-core/contracts/spatial-frame';
import {createGPUSpatialFrameFromCRS} from '../../../src/analysis-core/contracts/spatial-frame-crs';
import {GPURepresentationHandoff} from '../../../src/analysis-core/representation-contract/gpu-representation-handoff';
import {
  validateGPURepresentationDescriptor,
  type GPURepresentationFrame
} from '../../../src/analysis-core/representation-contract/representation-descriptor';
import {validateGPURepresentationFrameCompatibility} from '../../../src/analysis-core/representation-contract/representation-frame';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  getSurveyDistancesOnCPU,
  POINT_CLOUD_FRAME,
  SURVEY_MESH_DESCRIPTOR,
  SURVEY_POINT_XY_DESCRIPTOR,
  VECTOR_FRAME
} from './frame-compatibility-reference';

const ID = 'survey-handoff';

it('validates the frame when handing off borrowed XY views', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device, {id: ID});
    const positions = createTransientView(graph, 'survey-xy', 'float32x2', 2);
    const views = {positions};
    expect(
      () =>
        new GPURepresentationHandoff(
          ID,
          SURVEY_POINT_XY_DESCRIPTOR,
          views,
          {...VECTOR_FRAME, origin: [500_009, 4_100_001]},
          'horizontal'
        )
    ).toThrow(`${ID} frame.origin must match expectedFrame.origin`);
    expect(
      () =>
        new GPURepresentationHandoff(
          ID,
          SURVEY_POINT_XY_DESCRIPTOR,
          views,
          undefined as unknown as GPURepresentationFrame
        )
    ).toThrow(`${ID} expectedFrame must be given for a framed handoff`);
    expect(
      () =>
        new GPURepresentationHandoff(
          ID,
          SURVEY_POINT_XY_DESCRIPTOR,
          {...views, undeclared: positions},
          VECTOR_FRAME,
          'horizontal'
        )
    ).toThrow(`${ID} views must bind only fields declared in descriptor.fields`);
    const handoff = new GPURepresentationHandoff(
      ID,
      SURVEY_POINT_XY_DESCRIPTOR,
      views,
      VECTOR_FRAME,
      'horizontal'
    );
    views.positions = createTransientView(graph, 'other-xy', 'float32x2', 2);
    expect(handoff.views.positions).toBe(positions);
  } finally {
    device.destroy();
  }
});

it('preserves the frameless handoff and accepts normalized identifiers for one CRS', () => {
  validateGPURepresentationFrameCompatibility(ID, undefined, undefined);
  validateGPURepresentationFrameCompatibility(
    ID,
    {...VECTOR_FRAME, id: 'epsg:32633'},
    {
      ...VECTOR_FRAME,
      id: 'http://www.opengis.net/def/crs/EPSG/0/32633',
      coordinateReferenceSystem: undefined,
      spatialContext: {
        coordinateSpace: 'planar',
        metric: 'native',
        frame: createGPUSpatialFrameFromCRS('EPSG:32633')
      }
    }
  );
  // The world-coordinate displacements are (3, 4) and (12, 5). Moving the vector origin by
  // (9, 1) makes the first displacement (12, 5) even though its stored words are unchanged.
  expect(getSurveyDistancesOnCPU()).toEqual([5, 13]);
  expect(getSurveyDistancesOnCPU([500_009, 4_100_001])[0]).toBe(13);
});

it('checks only XY for a consumer that explicitly drops height', () => {
  validateGPURepresentationFrameCompatibility(ID, POINT_CLOUD_FRAME, VECTOR_FRAME, 'horizontal');
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, POINT_CLOUD_FRAME, VECTOR_FRAME)
  ).toThrow(`${ID} frame.axes must match expectedFrame.axes in storage order`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(
      ID,
      POINT_CLOUD_FRAME,
      {...VECTOR_FRAME, epoch: undefined},
      'horizontal'
    )
  ).toThrow(`${ID} frame.epoch must match expectedFrame.epoch`);
});

it('refuses horizontal scope when the second stored lane is height', () => {
  const source = {...POINT_CLOUD_FRAME, axes: ['east', 'up', 'north']} as const;
  const expected = {...source, verticalDatum: 'EPSG:5773'};
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, source, expected, 'horizontal')
  ).toThrow(`${ID} frame.axes and expectedFrame.axes must start with a recognized horizontal pair`);
  expect(() => validateGPURepresentationFrameCompatibility(ID, source, expected)).toThrow(
    `${ID} frame.verticalDatum must match expectedFrame.verticalDatum`
  );
});

const frameMismatches: [string, Partial<GPURepresentationFrame>][] = [
  ['id', {id: 'another-survey'}],
  ['axes', {axes: ['north', 'east', 'up']}],
  ['units', {units: ['meters', 'meters', 'feet']}],
  ['units', {units: ['native', 'meters', 'meters']}],
  ['origin', {origin: [500_001, 4_100_000, 120]}],
  ['origin', {origin: [500_000, 4_100_000, 121]}],
  ['origin', {origin: undefined}],
  ['coordinateReferenceSystem', {coordinateReferenceSystem: {authority: 'EPSG:32632'}}],
  ['coordinateReferenceSystem', {coordinateReferenceSystem: undefined}],
  ['verticalDatum', {verticalDatum: 'EPSG:5773'}],
  ['verticalDatum', {verticalDatum: undefined}],
  ['epoch', {epoch: 2020.5}],
  ['epoch', {epoch: undefined}]
];

it.each(frameMismatches)('refuses mismatched frame.%s in either direction', (field, change) => {
  const changedFrame = {...POINT_CLOUD_FRAME, ...change};
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, changedFrame, POINT_CLOUD_FRAME)
  ).toThrow(`${ID} frame.${field} must`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, POINT_CLOUD_FRAME, changedFrame)
  ).toThrow(`${ID} frame.${field} must`);
});

it('refuses an omitted counterpart and malformed supplied metadata with prop names', () => {
  expect(() => validateGPURepresentationFrameCompatibility(ID, undefined, VECTOR_FRAME)).toThrow(
    `${ID} frame must be given when expectedFrame is given`
  );
  expect(() => validateGPURepresentationFrameCompatibility(ID, VECTOR_FRAME, undefined)).toThrow(
    `${ID} expectedFrame must be given when frame is given`
  );
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, VECTOR_FRAME, {
      ...VECTOR_FRAME,
      epoch: Infinity
    })
  ).toThrow(`${ID} expectedFrame.epoch must be a finite decimal year`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(
      ID,
      {...VECTOR_FRAME, origin: [0, NaN]},
      VECTOR_FRAME
    )
  ).toThrow(`${ID} frame.origin must contain 2 finite coordinates`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(
      ID,
      {...VECTOR_FRAME, coordinateReferenceSystem: {}},
      VECTOR_FRAME
    )
  ).toThrow(
    `${ID} frame.coordinateReferenceSystem must declare an authority, WKT or projection JSON`
  );
  expect(() =>
    validateGPURepresentationFrameCompatibility(
      ID,
      {...VECTOR_FRAME, coordinateReferenceSystem: {authority: ''}},
      VECTOR_FRAME
    )
  ).toThrow(`${ID} frame.coordinateReferenceSystem must contain valid authority`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(
      ID,
      VECTOR_FRAME,
      VECTOR_FRAME,
      'vertical' as unknown as 'all'
    )
  ).toThrow(`${ID} scope must be all or horizontal`);
});

it('ignores projection JSON object member order and retains array order', () => {
  const makeFrame = (axes: string[], reversedKeys = false): GPURepresentationFrame => ({
    ...VECTOR_FRAME,
    coordinateReferenceSystem: {
      projectionJson: reversedKeys
        ? {coordinate_system: {axis: axes, subtype: 'Cartesian'}, type: 'ProjectedCRS'}
        : {type: 'ProjectedCRS', coordinate_system: {subtype: 'Cartesian', axis: axes}}
    }
  });
  const frame = makeFrame(['east', 'north']);
  validateGPURepresentationFrameCompatibility(ID, frame, makeFrame(['east', 'north'], true));
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, frame, makeFrame(['north', 'east']))
  ).toThrow(`${ID} frame.coordinateReferenceSystem must match`);
  const projectionJson: Record<string, unknown> = {};
  projectionJson['self'] = projectionJson;
  expect(() =>
    validateGPURepresentationFrameCompatibility(
      ID,
      {...frame, coordinateReferenceSystem: {projectionJson}},
      frame
    )
  ).toThrow(`${ID} frame.coordinateReferenceSystem.projectionJson must be serializable as JSON`);
});

it('checks nested planar origins and rejects contradictory authorities and origins', () => {
  const makeFrame = (
    origin: readonly [number, number],
    crs = 'EPSG:32633'
  ): GPURepresentationFrame => ({
    ...VECTOR_FRAME,
    origin: undefined,
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: createGPUSpatialFrameFromCRS(crs, {id: crs, anchor: 'relative-origin', origin})
    }
  });
  const original = makeFrame(VECTOR_FRAME.origin);
  validateGPURepresentationFrameCompatibility(ID, original, VECTOR_FRAME);
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, makeFrame([0, 0]), original)
  ).toThrow(`${ID} frame.origin must match expectedFrame.origin`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, {...original, origin: [0, 0]}, original)
  ).toThrow(`${ID} frame.origin must agree with frame.spatialContext.frame.origin`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, makeFrame([0, 0], 'EPSG:3857'), original)
  ).toThrow(
    `${ID} frame.coordinateReferenceSystem.authority must match frame.spatialContext.frame.crs`
  );
});

it('distinguishes a planar projection center from an equal-valued storage origin', () => {
  const makeFrame = (
    origin: readonly [number, number],
    change?: Partial<GPUSpatialFrame>
  ): GPURepresentationFrame => ({
    ...VECTOR_FRAME,
    coordinateReferenceSystem: undefined,
    origin: undefined,
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {
        ...createGPULocalSpatialFrame({id: 'fixed-id', kind: 'azimuthal-equidistant', origin}),
        ...change
      }
    }
  });
  const frame = makeFrame([10, 30]);
  validateGPURepresentationFrameCompatibility(ID, frame, makeFrame([10, 30]));
  const projectionCenterMessage = `${ID} frame.spatialContext.frame.origin must match expectedFrame.spatialContext.frame.origin`;
  expect(() => validateGPURepresentationFrameCompatibility(ID, frame, makeFrame([10, 31]))).toThrow(
    projectionCenterMessage
  );
  expect(() =>
    validateGPURepresentationFrameCompatibility(
      ID,
      frame,
      makeFrame([10, 30], {anchor: 'relative-origin'})
    )
  ).toThrow(projectionCenterMessage);
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, frame, makeFrame([10, 30], {id: 'other'}))
  ).toThrow(`${ID} frame.spatialContext.frame.id must identify the same planar frame`);
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, frame, makeFrame([10, 30], {origin: undefined}))
  ).toThrow(`${ID} expectedFrame.spatialContext.frame.origin must contain two finite coordinates`);
});

it('checks the nested planar interpretation as well as the storage declaration', () => {
  const makeFrame = (change?: Partial<GPUSpatialFrame>): GPURepresentationFrame => ({
    ...VECTOR_FRAME,
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {
        ...createGPUSpatialFrameFromCRS('EPSG:32633'),
        axisOrder: 'enu',
        signature: 'utm',
        ...change
      }
    }
  });
  const frame = makeFrame();
  const changes: [string, Partial<GPUSpatialFrame>][] = [
    ['axisOrder must match', {axisOrder: 'neu'}],
    ['axisOrder must be nonempty', {axisOrder: ''}],
    ['signature must match', {signature: 'other'}],
    ['unit must match', {unit: {name: 'feet', metersPerUnit: 0.3048}}],
    ['origin must contain two finite coordinates', {origin: [NaN, 0]}],
    ['crs must be nonempty', {crs: ''}]
  ];
  for (const [message, change] of changes) {
    expect(() => validateGPURepresentationFrameCompatibility(ID, makeFrame(change), frame)).toThrow(
      `${ID} frame.spatialContext.frame.${message}`
    );
  }
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, makeFrame({anchor: 'relative-origin'}), frame)
  ).toThrow(`${ID} frame.origin must agree with frame.spatialContext.frame.origin`);
});

it('distinguishes relative storage from an absolute frame with the same nested origin', () => {
  const absolute = withPlanarFrame(createGPUSpatialFrameFromCRS('EPSG:32633', {origin: [100, 0]}));
  const relative = withPlanarFrame(
    createGPUSpatialFrameFromCRS('EPSG:32633', {
      id: 'EPSG:32633',
      origin: [100, 0],
      anchor: 'relative-origin'
    })
  );
  expectRefusalEitherOrder(absolute, relative, 'frame.origin must match expectedFrame.origin');
});

it('maps a nested planar origin to the horizontal lanes of reordered XYZ storage', () => {
  const frame: GPURepresentationFrame = {
    ...POINT_CLOUD_FRAME,
    axes: ['east', 'up', 'north'],
    origin: [500_000, 120, 4_100_000],
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: createGPUSpatialFrameFromCRS('EPSG:32633', {
        origin: [500_000, 4_100_000],
        anchor: 'relative-origin'
      })
    }
  };
  validateGPURepresentationDescriptor(ID, {...SURVEY_MESH_DESCRIPTOR, frame});
  validateGPURepresentationFrameCompatibility(ID, frame, frame);
  const northFirstFrame: GPURepresentationFrame = {
    ...frame,
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {
        ...createGPUSpatialFrameFromCRS('EPSG:32633', {
          origin: [4_100_000, 500_000],
          anchor: 'relative-origin'
        }),
        axisOrder: 'neu'
      }
    }
  };
  validateGPURepresentationDescriptor(ID, {...SURVEY_MESH_DESCRIPTOR, frame: northFirstFrame});
  expect(() =>
    validateGPURepresentationDescriptor(ID, {
      ...SURVEY_MESH_DESCRIPTOR,
      frame: {...frame, origin: [500_000, 4_100_000, 120]}
    })
  ).toThrow(`${ID} frame.origin must agree with frame.spatialContext.frame.origin`);
  expectRefusalEitherOrder(
    frame,
    {...frame, origin: [500_000, 121, 4_100_000]},
    'frame.origin must match expectedFrame.origin'
  );
});

it('preserves custom planar frame IDs and normalizes IDs that spell the declared CRS', () => {
  const makeFrame = (frameId: string) =>
    withPlanarFrame(createGPUSpatialFrameFromCRS('EPSG:32633', {id: frameId}));
  expectRefusalEitherOrder(
    makeFrame('site-A'),
    makeFrame('site-B'),
    'frame.spatialContext.frame.id must identify the same planar frame'
  );
  validateGPURepresentationFrameCompatibility(
    ID,
    makeFrame('epsg:32633'),
    makeFrame('urn:ogc:def:crs:EPSG::32633')
  );
});

it('refuses one-sided nested axis order, signature and unresolved scale', () => {
  const base = createGPUSpatialFrameFromCRS('TEST:survey');
  const declarations: [keyof GPUSpatialFrame, Partial<GPUSpatialFrame>][] = [
    ['axisOrder', {axisOrder: 'enu'}],
    ['signature', {signature: 'survey-projection'}],
    ['unit', {unit: {name: 'feet', metersPerUnit: 0.3048}}]
  ];
  const makeFrame = (change?: Partial<GPUSpatialFrame>): GPURepresentationFrame => ({
    ...withPlanarFrame({...base, ...change}),
    coordinateReferenceSystem: undefined,
    units: ['native', 'native']
  });
  for (const [field, declaration] of declarations) {
    expectRefusalEitherOrder(
      makeFrame(),
      makeFrame(declaration),
      `frame.spatialContext.frame.${field} must match`
    );
  }
  const utm = createGPUSpatialFrameFromCRS('EPSG:32633');
  validateGPURepresentationFrameCompatibility(
    ID,
    withPlanarFrame(utm),
    withPlanarFrame({...utm, unit: undefined})
  );
});

function withPlanarFrame(planarFrame: GPUSpatialFrame): GPURepresentationFrame {
  return {
    ...VECTOR_FRAME,
    origin: undefined,
    spatialContext: {coordinateSpace: 'planar', metric: 'native', frame: planarFrame}
  };
}

function expectRefusalEitherOrder(
  source: GPURepresentationFrame,
  expected: GPURepresentationFrame,
  message: string
): void {
  expect(() => validateGPURepresentationFrameCompatibility(ID, source, expected)).toThrow(
    `${ID} ${message}`
  );
  expect(() => validateGPURepresentationFrameCompatibility(ID, expected, source)).toThrow(
    `${ID} ${message}`
  );
}

it('uses shared context and datum compatibility when they are declared', () => {
  const makeFrame = (datum?: string): GPURepresentationFrame => ({
    ...VECTOR_FRAME,
    spatialContext: {coordinateSpace: 'planar', metric: 'none', datum}
  });
  const frame = makeFrame('WGS 84');
  validateGPURepresentationFrameCompatibility(ID, frame, makeFrame('EPSG:4326'));
  expect(() => validateGPURepresentationFrameCompatibility(ID, frame, makeFrame())).toThrow(
    `${ID} frame.spatialContext.datum must match expectedFrame.spatialContext.datum`
  );
  expect(() =>
    validateGPURepresentationFrameCompatibility(ID, frame, {
      ...VECTOR_FRAME,
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none', datum: 'EPSG:4326'}
    })
  ).toThrow(`${ID} frame.spatialContext must be compatible with expectedFrame.spatialContext`);
});

it('validates a mesh descriptor against its expected frame at the descriptor boundary', () => {
  validateGPURepresentationDescriptor(ID, SURVEY_MESH_DESCRIPTOR, undefined, {
    ...POINT_CLOUD_FRAME,
    verticalDatum: ' urn:ogc:def:crs:EPSG::5703 '
  });
  expect(() =>
    validateGPURepresentationDescriptor(ID, SURVEY_MESH_DESCRIPTOR, undefined, {
      ...POINT_CLOUD_FRAME,
      origin: [500_000, 4_100_000, 0]
    })
  ).toThrow(`${ID} frame.origin must match expectedFrame.origin`);
});

it('keeps case-insensitive comparison for free-form vertical datum names', () => {
  validateGPURepresentationFrameCompatibility(
    ID,
    {...POINT_CLOUD_FRAME, verticalDatum: ' City Height Datum '},
    {...POINT_CLOUD_FRAME, verticalDatum: 'city height datum'}
  );
});

it('checks agreement of CRS forms and storage origins during descriptor construction', () => {
  const contradictory: GPURepresentationFrame['coordinateReferenceSystem'][] = [
    {authority: 'EPSG:32633', projectionJson: {id: {authority: 'EPSG', code: 32632}}},
    {authority: 'EPSG:32633', wellKnownText: 'PROJCRS["Synthetic",ID["EPSG",32632]]'},
    {
      projectionJson: {id: {authority: 'EPSG', code: 32633}},
      wellKnownText: 'PROJCRS["Synthetic",ID["EPSG",32632]]'
    }
  ];
  for (const coordinateReferenceSystem of contradictory) {
    const frame = {...POINT_CLOUD_FRAME, coordinateReferenceSystem};
    expect(() =>
      validateGPURepresentationDescriptor(ID, {...SURVEY_MESH_DESCRIPTOR, frame})
    ).toThrow(`${ID} frame.coordinateReferenceSystem authority identifiers must agree`);
    expect(() => validateGPURepresentationFrameCompatibility(ID, frame, frame)).toThrow(
      `${ID} frame.coordinateReferenceSystem authority identifiers must agree`
    );
  }
  const contradictoryOrigin: GPURepresentationFrame = {
    ...POINT_CLOUD_FRAME,
    origin: [0, 0, 0],
    spatialContext: {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: createGPUSpatialFrameFromCRS('EPSG:32633', {
        anchor: 'relative-origin',
        origin: [100, 0]
      })
    }
  };
  expect(() =>
    validateGPURepresentationDescriptor(ID, {
      ...SURVEY_MESH_DESCRIPTOR,
      frame: contradictoryOrigin
    })
  ).toThrow(`${ID} frame.origin must agree with frame.spatialContext.frame.origin`);
  expect(() =>
    validateGPURepresentationDescriptor(ID, {
      ...SURVEY_MESH_DESCRIPTOR,
      frame: {...POINT_CLOUD_FRAME, coordinateReferenceSystem: {wellKnownText: 'PROJCRS['}}
    })
  ).toThrow(`${ID} frame.coordinateReferenceSystem.wellKnownText must contain valid CRS syntax`);
  validateGPURepresentationDescriptor(ID, {
    ...SURVEY_MESH_DESCRIPTOR,
    frame: {
      ...POINT_CLOUD_FRAME,
      coordinateReferenceSystem: {
        authority: 'urn:ogc:def:crs:EPSG::32633',
        wellKnownText: 'PROJCRS["Synthetic",BASEGEOGCRS["Base",ID["EPSG",4326]],ID["EPSG",32633]]',
        projectionJson: {id: {authority: 'epsg', code: 32633}}
      }
    }
  });
});

it('rejects lossy JSON values before they can compare equal to valid metadata', () => {
  const makeFrame = (projectionJson: Record<string, unknown>): GPURepresentationFrame => ({
    ...POINT_CLOUD_FRAME,
    coordinateReferenceSystem: {projectionJson}
  });
  for (const [invalid, valid] of [
    [{offset: NaN}, {offset: null}],
    [{offset: undefined}, {}],
    [{offsets: [Infinity]}, {offsets: [null]}]
  ]) {
    expect(() =>
      validateGPURepresentationFrameCompatibility(ID, makeFrame(invalid), makeFrame(valid))
    ).toThrow(`${ID} frame.coordinateReferenceSystem.projectionJson must be serializable as JSON`);
    expect(() =>
      validateGPURepresentationDescriptor(ID, {
        ...SURVEY_MESH_DESCRIPTOR,
        frame: makeFrame(invalid)
      })
    ).toThrow(`${ID} frame.coordinateReferenceSystem.projectionJson must be serializable as JSON`);
  }
});

it.each([
  'projcs["Synthetic",geogcs["Base",authority["EPSG","4326"]],authority["EPSG","32632"]]',
  'projcrs["Synthetic",basegeogcrs["Base",id["EPSG",4326]],id["EPSG",32632]]'
])('rejects contradictory lowercase root identifiers in %s', wellKnownText => {
  const frame = {
    ...POINT_CLOUD_FRAME,
    coordinateReferenceSystem: {authority: 'EPSG:32633', wellKnownText}
  };
  expect(() => validateGPURepresentationDescriptor(ID, {...SURVEY_MESH_DESCRIPTOR, frame})).toThrow(
    `${ID} frame.coordinateReferenceSystem authority identifiers must agree`
  );
  validateGPURepresentationDescriptor(ID, {
    ...SURVEY_MESH_DESCRIPTOR,
    frame: {
      ...frame,
      coordinateReferenceSystem: {
        ...frame.coordinateReferenceSystem,
        wellKnownText: wellKnownText.replace('32632', '32633')
      }
    }
  });
});

it('accepts a CRS record and nested projection JSON from a second realm', () => {
  const authority: NonNullable<GPURepresentationFrame['coordinateReferenceSystem']> =
    runInNewContext('({authority: "EPSG:3857"})');
  expect(Object.getPrototypeOf(authority)).not.toBe(Object.prototype);
  validateGPURepresentationDescriptor(ID, {
    ...SURVEY_MESH_DESCRIPTOR,
    frame: {...POINT_CLOUD_FRAME, coordinateReferenceSystem: authority}
  });
  const foreignProjectionJson: Record<string, unknown> = runInNewContext(
    '({id: {authority: "EPSG", code: 3857}, coordinate_system: {axis: ["east", "north"]}})'
  );
  const projectionJson = {...foreignProjectionJson};
  expect(Object.getPrototypeOf(projectionJson['id'])).not.toBe(Object.prototype);
  const frame = {
    ...POINT_CLOUD_FRAME,
    coordinateReferenceSystem: {authority: 'EPSG:3857', projectionJson}
  };
  validateGPURepresentationDescriptor(ID, {...SURVEY_MESH_DESCRIPTOR, frame});
  validateGPURepresentationFrameCompatibility(ID, frame, {
    ...frame,
    coordinateReferenceSystem: {
      authority: 'EPSG:3857',
      projectionJson: {
        coordinate_system: {axis: ['east', 'north']},
        id: {code: 3857, authority: 'EPSG'}
      }
    }
  });
});
