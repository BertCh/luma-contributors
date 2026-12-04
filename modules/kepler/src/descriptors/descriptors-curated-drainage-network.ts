// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {MAXIMUM_DRAINAGE_CELLS} from '../curated/bindings/curated-drainage-network-binding';
import {DRAINAGE_TOPOLOGY_COLUMNS} from '../curated/bindings/drainage-reachability/drainage-topology-table';
import type {KeplerOperationDescriptor} from './operation-descriptor-types';

export const CURATED_DRAINAGE_NETWORK_DESCRIPTOR: KeplerOperationDescriptor = {
  bindingId: 'curated-drainage-network',
  questions: ['shape-of-the-surface'],
  action: 'Trace drainage and catchments',
  prominence: 1,
  // The raster input already carries one selected numeric band; it is not a feature column.
  inputs: [{name: 'elevation', kind: 'surface', fields: []}],
  parameters: [
    'streamThreshold',
    'fillDepressions',
    'resolveFlats',
    'maximumFillIterations',
    'maximumFlatIterations',
    'maximumAccumulationIterations',
    'maximumSteps',
    'reachCapacity',
    'vertexCapacity'
  ].map((name, index) => ({
    name,
    defaultPolicy: {from: 'constant'},
    apply: 'rebuild',
    level: index < 3 ? 'basic' : 'advanced'
  })),
  requirements: [
    {
      input: 'elevation',
      id: 'planar-coordinates',
      severity: 'block',
      remedy: 'Supply a complete axis-aligned elevation grid in declared planar linear units.'
    },
    {
      input: 'elevation',
      id: 'declared-coordinates',
      severity: 'block',
      remedy: 'Confirm the planar coordinate system and use consistent horizontal linear units.'
    }
  ],
  outputs: [
    {
      tableId: 'streams',
      kind: 'lines',
      presentation: {column: 'stream_order', scale: 'sequential'},
      interpretation: {summary: 'row-count', cautions: []},
      next: ['shape-of-the-surface']
    },
    {
      tableId: 'catchment-cells',
      kind: 'polygons',
      presentation: {column: 'catchment_id', scale: 'categorical'},
      interpretation: {summary: 'row-count', cautions: []},
      next: ['how-much-per-area']
    },
    {tableId: 'catchments', kind: 'summary', interpretation: {summary: 'row-count', cautions: []}}
  ],
  notes: [
    'Contributing area is counted in cells. Stream threshold defaults to three cells, a display choice rather than a hydrologically calibrated threshold.',
    'Only the supplied complete planar D8 domain contributes flow. Distances use its linear coordinate units. Elevations are evaluated in float32.',
    'Catchment IDs are terminal outlet or pit cell indices. The map shows cell footprints, not dissolved catchment boundaries or a separate catchment per stream reach.',
    'Filling and flat routing default on. Nonconvergence, unresolved paths or output overflow rejects publication with named stage status. Capacity and path settings of zero derive from the grid cell count.'
  ]
};

export const CURATED_DRAINAGE_TOPOLOGY_DESCRIPTOR: KeplerOperationDescriptor = {
  ...CURATED_DRAINAGE_NETWORK_DESCRIPTOR,
  bindingId: 'curated-drainage-topology',
  action: 'Extract drainage reach topology',
  outputs: [
    {
      tableId: 'reach-topology',
      kind: 'summary',
      next: ['what-is-near-or-reachable']
    }
  ],
  notes: [
    'Each reach runs from an upstream endpoint to the next junction or outlet on the complete planar D8 grid.',
    'The table retains source identity, extraction completeness and original reach count even when no reaches are found.'
  ]
};

export const CURATED_DRAINAGE_REACHABILITY_DESCRIPTOR: KeplerOperationDescriptor = {
  bindingId: 'curated-drainage-reachability',
  questions: ['what-is-near-or-reachable'],
  action: 'Trace downstream stream reaches',
  prominence: 3,
  inputs: [
    {
      name: 'reaches',
      kind: 'attributes',
      requiredNumericColumns: Object.entries(DRAINAGE_TOPOLOGY_COLUMNS)
        .filter(([, type]) => type === 'int32' || type === 'float64')
        .map(([name]) => name),
      fields: []
    }
  ],
  parameters: [
    {name: 'startCell', level: 'basic', apply: 'rebuild', defaultPolicy: {from: 'constant'}},
    {name: 'nodeCapacity', level: 'advanced', apply: 'rebuild', defaultPolicy: {from: 'constant'}},
    {name: 'edgeCapacity', level: 'advanced', apply: 'rebuild', defaultPolicy: {from: 'constant'}},
    {
      name: 'maximumIterations',
      level: 'advanced',
      apply: 'rebuild',
      defaultPolicy: {from: 'constant'}
    }
  ],
  requirements: [
    {
      input: 'reaches',
      id: 'minimum-rows',
      severity: 'block',
      limit: 1,
      remedy: 'Connect the reach-topology output with its extraction header.'
    },
    {
      input: 'reaches',
      id: 'maximum-rows',
      severity: 'block',
      limit: MAXIMUM_DRAINAGE_CELLS + 1,
      remedy: 'Extract reach topology from a drainage grid with at most 65,536 cells.'
    }
  ],
  outputs: [
    {
      tableId: 'reachable-reaches',
      kind: 'summary',
      interpretation: {summary: 'row-count', cautions: []}
    },
    {tableId: 'reachability-status', kind: 'summary'}
  ],
  notes: [
    'Keep the complete reach-topology table, including the header. The search verifies its reach count and content identity.',
    'Enter the zero-based row-major cell index of a headwater, junction or outlet. An outlet can have zero outgoing reaches.',
    'Zero node and edge capacities use the input-derived bounds. Check the status table for an incomplete topology, a missing start cell or an iteration limit; each withholds reach rows.'
  ]
};
