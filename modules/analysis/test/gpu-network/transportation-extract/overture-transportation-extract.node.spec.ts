// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {createRequire} from 'node:module';
import {expect, it} from 'vitest';
import {computeNetworkTimeRoutingOnCPU} from '../../../src/gpu-network/network-optimization/cpu-network-time-routing-operation';
import {
  prepareOvertureTransportationExtract,
  prepareOvertureTransportationRouting,
  type OvertureTransportationExtract,
  type OvertureTransportationExtractProps
} from '../../../src/gpu-network/transportation-extract/index';
import {
  CONNECTORS,
  EXPECTED_EDGES,
  EXPECTED_NODES,
  EXPECTED_RESTRICTIONS,
  INTERIOR_CONNECTORS,
  INTERIOR_ROUTES,
  INTERIOR_SEGMENTS,
  ROUTES,
  SEGMENTS,
  fixtureProps,
  type SegmentRow
} from './overture-transportation-reference';
import networkxFixture from './overture-transportation-networkx.json';

const PREFIX = 'prepareOvertureTransportationExtract ';

function sampleCosts(
  extract: OvertureTransportationExtract,
  restricted: boolean,
  routes: readonly {from: string; to: string}[] = ROUTES
) {
  const graph = prepareOvertureTransportationRouting(
    restricted ? extract : {...extract, restrictions: []}
  );
  return routes.map(route => {
    const from = extract.nodeIds.indexOf(route.from);
    const to = extract.nodeIds.indexOf(route.to);
    const result = computeNetworkTimeRoutingOnCPU({
      stateVertices: graph.stateVertices,
      transitions: graph.transitions,
      costs: graph.costs,
      endpoints: new Uint32Array([graph.initialStates[from], to]),
      departure: new Float32Array([0])
    });
    expect(Array.from(result.status.converged)).toEqual([1]);
    const state = result.summary[2];
    if (state === 0xffffffff) {
      expect(result.summary[3], route.from + ' → ' + route.to).toBe(0x7f800000);
      return Infinity;
    }
    expect(state, route.from + ' → ' + route.to).toBeLessThan(graph.stateCount);
    expect(graph.stateVertices[state]).toBe(to);
    expect(Number.isFinite(result.arrivals[state])).toBe(true);
    return result.arrivals[state];
  });
}

function checkExtract(result: OvertureTransportationExtract) {
  expect(result.nodeIds).toEqual(EXPECTED_NODES);
  expect(Array.from(result.topology.offsets)).toEqual([0, 2, 4, 5, 5, 6, 7, 8, 9, 9]);
  expect(Array.from(result.topology.neighbors)).toEqual([1, 1, 2, 4, 5, 3, 3, 7, 6]);
  expect(result.edges).toHaveLength(EXPECTED_EDGES.length);
  for (const [edge, [segment, from, to, heading, seconds]] of EXPECTED_EDGES.entries()) {
    const [lower, upper] = heading === 'forward' ? [from, to] : [to, from];
    expect(result.edges[edge]).toMatchObject({
      id: JSON.stringify([segment, lower, upper, heading]),
      segmentId: segment,
      fromConnectorId: from,
      toConnectorId: to,
      heading,
      segmentVersion: 5
    });
    expect(Math.abs(result.topology.weights[edge] - seconds)).toBeLessThan(0.0001);
  }
  expect(result.restrictions).toEqual(EXPECTED_RESTRICTIONS);
  expect(result.diagnostics).toEqual([]);
  expect(result.status).toEqual({complete: 1, unresolvedCount: 0, approximation: 0});
}

it('builds connector-ID CSR with bounded travel costs and CSR-aligned turn sequences', () => {
  const result = prepareOvertureTransportationExtract(fixtureProps());
  checkExtract(result);
  expect(Array.from(result.connectorSourceFeatureRows)).toEqual([2, 6, 4, 3, 8, 7, 1, 5, 0]);
  expect(result.edges.map(edge => edge.sourceFeatureRow)).toEqual([2, 4, 0, 5, 0, 6, 3, 7, 7]);
  expect(result.edges[2].between[1]).toBeCloseTo(0.5, 12);
  expect(result.edges[0].effectiveSpeedMetersPerSecond).toBeCloseTo(20 / 3, 12);
  expect(result.edges[6].effectiveSpeedMetersPerSecond).toBeCloseTo(4.4704, 12);
  expect(result.topology.nodePositions.slice(2, 4)).toEqual(
    result.topology.nodePositions.slice(12, 14)
  );
  expect(Array.from(result.topology.nodePositions.slice(14, 16))).toEqual([3 / 1024, 2 / 1024]);
  expect(result.nodePositionFrame.localOrigin).toEqual([2 / 1024, 0]);
  for (const restricted of [false, true]) {
    sampleCosts(result, restricted).forEach((actual, index) => {
      const expected = restricted ? ROUTES[index].restricted : ROUTES[index].unrestricted;
      if (expected === Infinity) expect(actual).toBe(Infinity);
      else expect(Math.abs(actual - expected)).toBeLessThan(0.0001);
    });
  }
});

it('decodes null children for a heading-only rule and a reference with no at', () => {
  const {segments} = fixtureProps();
  const rule = segments.getChild('access_restrictions')!.get(0).get(0);
  expect(rule.when.heading).toBe('backward');
  expect(rule.when.mode).toBeNull();
  const reference = segments.getChild('connectors')!.get(0).get(2);
  expect(reference.connector_id).toBe('C');
  expect(reference.at).toBeNull();
});

it('uses the two supplied partitions when physical theme and type columns are absent', () => {
  const props = fixtureProps(SEGMENTS, CONNECTORS, {serialized: true, partitionFile: true});
  expect(props.connectors.schema.fields.map(field => field.name)).toEqual([
    'id',
    'version',
    'geometry'
  ]);
  expect(props.segments.getChild('theme')).toBeNull();
  expect(props.segments.getChild('type')).toBeNull();
  checkExtract(prepareOvertureTransportationExtract(props));
  const mislabelled = CONNECTORS.map((row, index) => (index ? row : {...row, type: 'segment'}));
  expect(() => prepareOvertureTransportationExtract(fixtureProps(SEGMENTS, mislabelled))).toThrow(
    PREFIX + 'connectors[0].type must be connector when present'
  );
});

it('keeps node and edge IDs, direction, costs and restriction slots across Arrow row reorderings', () => {
  for (const serialized of [false, true]) {
    const result = prepareOvertureTransportationExtract(
      fixtureProps([...SEGMENTS].reverse(), [...CONNECTORS].reverse(), {serialized})
    );
    checkExtract(result);
    expect(result.edges[0].sourceFeatureRow).toBe(SEGMENTS.length - 1 - 2);
  }
});

it('reads nested rules and geometry across sliced Arrow batches', () => {
  const props = fixtureProps();
  const segments = props.segments.slice(0, 3).concat(props.segments.slice(3));
  const connectors = props.connectors.slice(0, 4).concat(props.connectors.slice(4));
  checkExtract(prepareOvertureTransportationExtract({...props, segments, connectors}));
});

it('reads Arrow table and list cells from the CommonJS entry in the ESM adapter', () => {
  const require = createRequire(import.meta.url);
  const commonArrow = require('apache-arrow') as typeof arrow;
  expect(commonArrow.Vector).not.toBe(arrow.Vector);
  const props = fixtureProps();
  const segments = commonArrow.tableFromIPC(arrow.tableToIPC(props.segments));
  const connectors = commonArrow.tableFromIPC(arrow.tableToIPC(props.connectors));
  expect(segments.getChild('connectors')!.get(0)).toBeInstanceOf(commonArrow.Vector);
  checkExtract(prepareOvertureTransportationExtract({...props, segments, connectors}));
});

it('propagates coordinate rounding evidence and honors the optional absolute error bound', () => {
  // A non-dyadic origin forces float32 rounding even for the two dyadic vertices of this road.
  const props = {...fixtureProps([SEGMENTS[4]]), localOrigin: [0.0001, 0] as const};
  const result = prepareOvertureTransportationExtract(props);
  expect(result.status).toEqual({complete: 1, unresolvedCount: 0, approximation: 1});
  expect(result.precision.segments.maximumAbsoluteError).toBeGreaterThan(0);
  expect(() => prepareOvertureTransportationExtract({...props, maximumAbsoluteError: 0})).toThrow(
    PREFIX + 'connectors.geometry must be compatible WGS84'
  );
});

it('measures the same translated sub-meter road and missing reference at either display origin', () => {
  const start = 120;
  const middle = start + 0.00000025;
  const end = start + 0.000001;
  const connectors = [
    {id: 'A', geometry: [start, 0] as const},
    {id: 'M', geometry: [middle, 0] as const},
    {id: 'Z', geometry: [end, 0] as const}
  ];
  const road: SegmentRow = {
    id: 'short-road',
    geometry: connectors.map(row => row.geometry),
    connectors: [{connector_id: 'A', at: 0}, {connector_id: 'M'}, {connector_id: 'Z', at: 1}]
  };
  const metresPerDegree = (6378137 * Math.PI) / 180;
  for (const serialized of [false, true]) {
    const props = fixtureProps([road], connectors, {serialized});
    const absolute = prepareOvertureTransportationExtract({...props, localOrigin: undefined});
    const relative = prepareOvertureTransportationExtract({...props, localOrigin: [start, 0]});
    expect(Array.from(absolute.topology.nodePositions)).toEqual([120, 0, 120, 0, 120, 0]);
    expect(relative.topology.nodePositions[4]).toBeGreaterThan(0);
    expect(absolute.topology.weights).toEqual(relative.topology.weights);
    expect(absolute.edges[0].between[1]).toBeCloseTo((middle - start) / (end - start), 10);
    expect(absolute.edges[0].lengthMeters + absolute.edges[2].lengthMeters).toBeCloseTo(
      metresPerDegree * (end - start),
      9
    );
  }
});

it('normalizes a short segment endpoint by coordinate identity while keeping its near-end interior connector', () => {
  const connectors = [
    {id: 'A', geometry: [0, 0] as const},
    {id: 'M', geometry: [0.000000999999995, 0] as const},
    {id: 'Z', geometry: [0.000001, 0] as const}
  ];
  const interior = 0.999999995;
  const road: SegmentRow = {
    id: 'short-road',
    geometry: connectors.map(row => row.geometry),
    connectors: [
      {connector_id: 'A', at: 0},
      {connector_id: 'M', at: interior},
      {connector_id: 'Z', at: 0.999999999}
    ]
  };
  const extract = prepareOvertureTransportationExtract(fixtureProps([road], connectors));
  expect(extract.edges.map(edge => edge.between)).toEqual([
    [0, interior],
    [0, interior],
    [interior, 1],
    [interior, 1]
  ]);
  expect(extract.topology.weights[2]).toBeGreaterThan(0);
});

it('distinguishes unknown GeoParquet CRS from the omitted CRS84 default and resolves native WKT authority', () => {
  const defaulted = fixtureProps(SEGMENTS, CONNECTORS, {serialized: true});
  checkExtract(prepareOvertureTransportationExtract(defaulted));
  const unknown = fixtureProps(SEGMENTS, CONNECTORS, {serialized: true, footerCRS: null});
  expect(() => prepareOvertureTransportationExtract(unknown)).toThrow(
    PREFIX + 'connectors.geometry CRS must be known WGS84'
  );
  const unknownExtension = fixtureProps(SEGMENTS, CONNECTORS, {crs: null});
  expect(() => prepareOvertureTransportationExtract(unknownExtension)).toThrow(
    PREFIX + 'connectors.geometry CRS must be known WGS84'
  );
  const wkt =
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],' +
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]';
  checkExtract(
    prepareOvertureTransportationExtract(fixtureProps(SEGMENTS, CONNECTORS, {crs: wkt}))
  );
});

it('validates every CRS declaration even when the preferred field authority is WGS84', () => {
  const projectedCRS = {
    type: 'ProjectedCRS',
    name: 'WGS 1984 Web Mercator',
    id: {authority: 'ESRI', code: 102100}
  };
  const geographicCRS = {
    type: 'GeographicCRS',
    name: 'WGS 84',
    id: {authority: 'EPSG', code: 4326}
  };
  const accepted = fixtureProps(SEGMENTS, CONNECTORS, {footerCRS: geographicCRS});
  checkExtract(prepareOvertureTransportationExtract(accepted));
  const rejected = fixtureProps(SEGMENTS, CONNECTORS, {footerCRS: projectedCRS});
  for (const [props, source] of [
    [{...accepted, connectors: rejected.connectors}, 'connectors'],
    [{...accepted, segments: rejected.segments}, 'segments']
  ] as const) {
    expect(() => prepareOvertureTransportationExtract(props)).toThrow(
      PREFIX +
        source +
        '.geometry CRS must be known WGS84 longitude/latitude (OGC:CRS84 or EPSG:4326) in the GeoParquet footer'
    );
  }
});

it('refuses projected access conditions and distinguishes an explicit Arrow null', () => {
  const road: SegmentRow = {
    ...SEGMENTS[4],
    access_restrictions: [{access_type: 'allowed', when: {during: 'Mo 07:00-08:00'}}]
  };
  for (const projected of ['when', 'during'] as const) {
    const props = fixtureProps([road], CONNECTORS, {projectAccessCondition: projected});
    expect(() => prepareOvertureTransportationExtract({...props, defaultAccess: 'denied'})).toThrow(
      PREFIX + 'segments.access_restrictions.' + (projected === 'during' ? 'when.during' : 'when')
    );
  }
  const scoped = prepareOvertureTransportationExtract({
    ...fixtureProps([road]),
    defaultAccess: 'denied'
  });
  expect(scoped.edges).toHaveLength(0);
  expect(scoped.status).toMatchObject({complete: 0, unresolvedCount: 1});
  const unconditional = {...road, access_restrictions: [{access_type: 'allowed'}]};
  const unscoped = prepareOvertureTransportationExtract({
    ...fixtureProps([unconditional]),
    defaultAccess: 'denied'
  });
  expect(unscoped.edges).toHaveLength(2);
  expect(unscoped.status.complete).toBe(1);
});

it('applies source heading, arrival-side range and final heading at an interior bidirectional junction', () => {
  const extract = prepareOvertureTransportationExtract(
    fixtureProps(INTERIOR_SEGMENTS, INTERIOR_CONNECTORS)
  );
  expect(Array.from(extract.topology.neighbors)).toEqual([2, 2, 3, 0, 1, 3]);
  expect(extract.restrictions).toEqual([[1, 5]]);
  expect(extract.edges[1]).toMatchObject({
    heading: 'backward',
    fromConnectorId: 'B',
    toConnectorId: 'J'
  });
  expect(extract.edges[5]).toMatchObject({
    heading: 'backward',
    fromConnectorId: 'J',
    toConnectorId: 'K'
  });
  const costs = sampleCosts(extract, true, INTERIOR_ROUTES);
  INTERIOR_ROUTES.forEach((route, index) => {
    expect(Math.abs(costs[index] - route.restricted), route.from + ' → ' + route.to).toBeLessThan(
      0.0001
    );
  });
});

it('bounds restriction prefix allocation under the public routing adapter ID', () => {
  const extract = prepareOvertureTransportationExtract(fixtureProps());
  const longSequence = Array.from({length: 10_000}, (_, index) => 7 + (index % 2));
  expect(() =>
    prepareOvertureTransportationRouting({...extract, restrictions: [longSequence]})
  ).toThrow(/^prepareOvertureTransportationRouting extract.restrictions sequence length/);
  const distinctPrefixes = [0, 1].map(first => [
    first,
    ...Array.from({length: 125}, (_, index) => 7 + (index % 2))
  ]);
  expect(() =>
    prepareOvertureTransportationRouting({...extract, restrictions: distinctPrefixes})
  ).toThrow(/^prepareOvertureTransportationRouting extract.restrictions proper prefix count/);
});

it('publishes countable diagnostics for unresolved conditions and cut-off turn targets', () => {
  const base = SEGMENTS[2];
  const approach: SegmentRow = {
    ...base,
    access_restrictions: [
      ...(base.access_restrictions ?? []),
      {access_type: 'denied', when: {during: 'Mo-Fr 00:00-06:00'}}
    ],
    speed_limits: [
      ...(base.speed_limits ?? []),
      {max_speed: {value: 20, unit: 'km/h'}, is_max_speed_variable: true}
    ],
    prohibited_transitions: [
      ...(base.prohibited_transitions ?? []),
      {sequence: [{connector_id: 'B', segment_id: 'not-in-extract'}], final_heading: 'forward'},
      {sequence: [{connector_id: 'B', segment_id: 'crossing'}], final_heading: 'forward'},
      {
        sequence: [{connector_id: 'B', segment_id: 'detour'}],
        final_heading: 'forward',
        when: {during: 'Su 07:00-09:00'}
      }
    ]
  };
  const result = prepareOvertureTransportationExtract(
    fixtureProps(SEGMENTS.map(segment => (segment.id === 'approach' ? approach : segment)))
  );
  expect(result.restrictions).toEqual(EXPECTED_RESTRICTIONS);
  expect(result.diagnostics.map(({rule, reason, details}) => [rule, reason, details])).toEqual([
    ['access_restrictions', 'unsupported-condition', ['during']],
    ['speed_limits', 'variable-speed', ['is_max_speed_variable']],
    ['prohibited_transitions', 'unsupported-condition', ['during']],
    ['prohibited_transitions', 'missing-segment', ['not-in-extract']],
    ['prohibited_transitions', 'disconnected-sequence', ['approach', 'B', 'crossing']]
  ]);
  expect(result.status).toEqual({complete: 0, unresolvedCount: 5, approximation: 0});
  expect(prepareOvertureTransportationRouting(result).status).toBe(result.status);
});

it('selects the last applicable access and speed rules in the static profile', () => {
  const approach: SegmentRow = {
    ...SEGMENTS[2],
    access_restrictions: [
      {access_type: 'denied'},
      {access_type: 'designated', when: {heading: 'backward', mode: ['bicycle']}}
    ],
    speed_limits: [
      {max_speed: {value: 18, unit: 'km/h'}},
      {min_speed: {value: 54, unit: 'km/h'}, when: {heading: 'backward'}}
    ],
    prohibited_transitions: []
  };
  const result = prepareOvertureTransportationExtract({
    ...fixtureProps([approach]),
    defaultAccess: 'denied',
    travelModes: ['bicycle', 'vehicle']
  });
  expect(result.edges.map(edge => [edge.fromConnectorId, edge.toConnectorId])).toEqual([
    ['B', 'A']
  ]);
  expect(result.edges[0].effectiveSpeedMetersPerSecond).toBeCloseTo(15, 12);
});

it('handles a sized empty extract and refuses its use in the bounded routing solver', () => {
  const result = prepareOvertureTransportationExtract(fixtureProps([], []));
  expect(Array.from(result.topology.offsets)).toEqual([0]);
  expect(result.nodeIds).toEqual([]);
  expect(result.edges).toEqual([]);
  expect(result.restrictions).toEqual([]);
  expect(result.status.complete).toBe(1);
  expect(() => prepareOvertureTransportationRouting(result)).toThrow(
    /^prepareOvertureTransportationRouting extract.nodeIds must contain at least one node/
  );
});

it('refuses malformed options, identifiers, shapes and limits with the adapter ID', () => {
  const props = fixtureProps();
  for (const [input, message] of [
    [{schemaVersion: 'v2.0.0'}, 'schemaVersion must be v1.18.0'],
    [{defaultAccess: true}, 'defaultAccess must be allowed or denied'],
    [{defaultSpeedMetersPerSecond: 0}, 'defaultSpeedMetersPerSecond must be finite and positive'],
    [{travelModes: null}, 'travelModes must be an array'],
    [{travelModes: []}, 'travelModes.length'],
    [{travelModes: ['']}, 'travelModes must be a nonempty trimmed identifier'],
    [
      {travelModes: ['motor_vehcle']},
      'travelModes must be a v1.18.0 travel mode; received "motor_vehcle"'
    ],
    [{travelModes: ['vehicle', 'vehicle']}, 'travelModes must be unique'],
    [{localOrigin: [181, 0]}, 'localOrigin must contain finite longitude/latitude'],
    [{maximumAbsoluteError: -1}, 'maximumAbsoluteError must be finite and nonnegative'],
    [{segments: null}, 'segments must be a decoded Arrow table'],
    [{connectors: null}, 'connectors must be a decoded Arrow table'],
    [{segments: props.connectors}, 'segments.subtype must occur exactly once']
  ] as const) {
    expect(() =>
      prepareOvertureTransportationExtract({
        ...props,
        ...input
      } as OvertureTransportationExtractProps)
    ).toThrow(PREFIX + message);
  }
  const base = SEGMENTS[2];
  for (const [row, message] of [
    [{geometry: null}, 'geometry must be a nonnull LineString'],
    [
      {
        geometry: [
          [0, 0],
          [0, 0]
        ]
      },
      'geometry must have positive finite WGS84 length'
    ],
    [{connectors: [{connector_id: 'A', at: 0}]}, 'connectors.length'],
    [
      {
        connectors: [
          {connector_id: 'A', at: 0},
          {connector_id: 'missing', at: 1}
        ]
      },
      'connector_id must identify a row'
    ],
    [
      {
        connectors: [
          {connector_id: 'A', at: 0},
          {connector_id: 'A', at: 1}
        ]
      },
      'connector_id must be unique'
    ],
    [
      {
        connectors: [
          {connector_id: 'A', at: 0},
          {connector_id: 'B', at: 2}
        ]
      },
      'at must be a finite number in [0, 1]'
    ],
    [
      {
        connectors: [
          {connector_id: 'A', at: 0},
          {connector_id: 'B', at: 0.5}
        ]
      },
      'connectors.at must include both endpoints'
    ],
    [
      {
        connectors: [
          {connector_id: 'A', at: 0},
          {connector_id: 'B', at: 0},
          {connector_id: 'J', at: 1}
        ]
      },
      'connectors.at must contain distinct'
    ],
    [
      {connectors: [{connector_id: 'A', at: 0}, {connector_id: 'J'}]},
      'connectors.at must be explicit'
    ],
    [
      {access_restrictions: [{access_type: 'unknown'}]},
      'access_type must be allowed, denied or designated'
    ],
    [
      {access_restrictions: [{access_type: 'allowed', between: [0.5, 0.25]}]},
      'between must have start < end'
    ],
    [
      {access_restrictions: [{access_type: 'allowed', between: [0.5]}]},
      'between must contain exactly two positions'
    ],
    [{access_restrictions: [{access_type: 'allowed', when: {mode: []}}]}, 'when.mode.length'],
    [
      {access_restrictions: [{access_type: 'denied', when: {mode: ['motor_vehcle']}}]},
      'when.mode must be a v1.18.0 travel mode; received "motor_vehcle"'
    ],
    [{speed_limits: [{max_speed: {value: 0, unit: 'mph'}}]}, 'max_speed.value must be an integer'],
    [{speed_limits: [{max_speed: {value: 10, unit: 'm/s'}}]}, 'max_speed.unit must be mph or km/h'],
    [
      {speed_limits: [{min_speed: {value: 10, unit: 'mph'}, max_speed: {value: 10, unit: 'km/h'}}]},
      'min_speed must not exceed max_speed'
    ],
    [{speed_limits: [{}]}, 'must provide max_speed or min_speed'],
    [{prohibited_transitions: [{final_heading: 'forward', sequence: []}]}, 'sequence.length'],
    [
      {
        prohibited_transitions: [
          {final_heading: 'north', sequence: [{connector_id: 'B', segment_id: 'via'}]}
        ]
      },
      'final_heading must be forward or backward'
    ]
  ] as [Partial<SegmentRow>, string][]) {
    expect(() => prepareOvertureTransportationExtract(fixtureProps([{...base, ...row}]))).toThrow(
      message
    );
  }
  expect(() => prepareOvertureTransportationExtract(fixtureProps([base, base]))).toThrow(
    PREFIX + 'segments[1].id must be unique'
  );
  expect(() =>
    prepareOvertureTransportationExtract(fixtureProps([base], [...CONNECTORS, CONNECTORS[0]]))
  ).toThrow(PREFIX + 'connectors[9].id must be unique');
  expect(() =>
    prepareOvertureTransportationExtract(fixtureProps([base], CONNECTORS, {crs: 'EPSG:3857'}))
  ).toThrow(PREFIX + 'connectors.geometry CRS must be known WGS84');
});

for (const fixture of [
  {case: 'via', segments: SEGMENTS, connectors: CONNECTORS, routes: ROUTES},
  {
    case: 'interior',
    segments: INTERIOR_SEGMENTS,
    connectors: INTERIOR_CONNECTORS,
    routes: INTERIOR_ROUTES
  }
] as const) {
  it(
    'matches saved NetworkX node and edge IDs, headings and routes for the ' +
      fixture.case +
      ' fixture',
    () => {
      const {case: fixtureCase, segments, connectors, routes} = fixture;
      const result = prepareOvertureTransportationExtract(fixtureProps(segments, connectors));
      const oracle = networkxFixture.cases[fixtureCase];
      expect(oracle.nodes).toEqual(result.nodeIds);
      const slots = new Map(result.edges.map((edge, index) => [edge.id, index]));
      expect(oracle.edges.map(({id}) => id).sort()).toEqual([...slots.keys()].sort());
      for (const {id, from, to, heading, seconds} of oracle.edges) {
        const edge = slots.get(id)!;
        expect(result.edges[edge], id).toMatchObject({
          fromConnectorId: from,
          toConnectorId: to,
          heading
        });
        expect(Math.abs(result.topology.weights[edge] - seconds), id).toBeLessThan(0.0001);
      }
      const unrestrictedCosts = sampleCosts(result, false, routes);
      const restrictedCosts = sampleCosts(result, true, routes);
      expect(oracle.routes.map(({from, to}) => [from, to])).toEqual(
        routes.map(route => [route.from, route.to])
      );
      oracle.routes.forEach(({from, to, unrestricted, restricted}, index) => {
        for (const [actual, expected, mode] of [
          [unrestrictedCosts[index], unrestricted, 'unrestricted'],
          [restrictedCosts[index], restricted, 'restricted']
        ] as const) {
          const label = from + ' → ' + to + ' (' + mode + ')';
          if (expected === null) expect(actual, label).toBe(Infinity);
          else expect(Math.abs(actual - expected), label).toBeLessThan(0.0001);
        }
      });
    }
  );
}

it('publishes one physical audit row per routable piece with CSR lineage in each direction', () => {
  const extract = prepareOvertureTransportationExtract(fixtureProps());
  const {network, edgeDirections, csrEdgeRows} = extract.auditInput;
  expect(network.nodeCount).toBe(extract.nodeIds.length);
  expect(csrEdgeRows).toHaveLength(2 * edgeDirections.length);
  const visited = new Set<number>();
  for (let row = 0; row < edgeDirections.length; row++) {
    const source = extract.nodeIds[network.edges.fromNodes[row]];
    const destination = extract.nodeIds[network.edges.toNodes[row]];
    let expectedDirections = 0;
    for (const [direction, heading] of ['forward', 'backward'].entries()) {
      const csrRow = csrEdgeRows[2 * row + direction];
      if (csrRow === 0xffffffff) continue;
      const forward = heading === 'forward';
      expect(visited.has(csrRow)).toBe(false);
      visited.add(csrRow);
      const edge = extract.edges[csrRow];
      expect(edge.heading).toBe(heading);
      expect(edge.fromConnectorId).toBe(forward ? source : destination);
      expect(edge.toConnectorId).toBe(forward ? destination : source);
      expect(network.edges.lengths[row]).toBe(Math.fround(edge.lengthMeters));
      expectedDirections |= 1 << direction;
    }
    expect(edgeDirections[row]).toBe(expectedDirections);
  }
  expect(visited.size).toBe(extract.edges.length);
});
