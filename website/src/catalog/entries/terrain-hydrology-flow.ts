// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group: terrain, hydrology and flow. Flow routing, watersheds, streams, depressions, cost
// distance, isolines, streamlines and particle advection.

import type {CatalogEntry, OutputDoc, ParamDoc} from '../schema';

const RASTER = '@luma-contributors/analysis/raster-analysis';
const TERRAIN = '@luma-contributors/analysis/gpu-terrain';
const RASTER_REFERENCE = 'api/gpu-raster/operations-analysis';
const TERRAIN_OPERATORS = 'api/gpu-terrain/operators';
const TERRAIN_PROCESSING = 'api/gpu-terrain/terrain-processing';

const gridParameter: ParamDoc = {
  name: 'grid',
  type: 'GPURasterMetadata',
  required: true,
  description: 'Raster grid: width, height, cell size and extent.'
};
const flowDirectionsParameter: ParamDoc = {
  name: 'flowDirections',
  type: 'GraphDataView<"uint32">',
  required: true,
  description: 'ESRI D8 codes per cell, from GPUTerrainFlow.'
};
const streamsParameter: ParamDoc = {
  name: 'streams',
  type: 'GraphDataView<"uint32">',
  required: true,
  description: 'Stream mask per cell; nonzero marks a stream cell.'
};
const parametersParameter: ParamDoc = {
  name: 'parameters',
  type: 'GraphDataView<"float32">',
  required: true,
  description: 'Per-frame float32 settings from the matching packer.'
};
const maximumIterationsParameter: ParamDoc = {
  name: 'maximumIterations',
  type: 'number | undefined',
  description: 'Cap on gated pointer-jumping rounds, 1 to 1024.'
};
const velocitiesParameter: ParamDoc = {
  name: 'velocities',
  type: 'GraphDataView<"float32x2">',
  required: true,
  description: 'Row-major (u, v) vector field, fieldWidth x fieldHeight rows.'
};
const fieldWidthParameter: ParamDoc = {
  name: 'fieldWidth',
  type: 'number',
  required: true,
  description: 'Vector field width in cells.'
};
const fieldHeightParameter: ParamDoc = {
  name: 'fieldHeight',
  type: 'number',
  required: true,
  description: 'Vector field height in cells.'
};
const valuesParameter: ParamDoc = {
  name: 'values',
  type: 'GraphDataView<"float32">',
  required: true,
  description: 'Row-major float32 raster, at least width x height values.'
};

const convergedOutput: OutputDoc = {
  name: 'status.converged',
  type: 'GraphDataView<"uint32">',
  description: 'Optional one-row flag: 1 when the GPU loop reached its fixpoint.'
};

export const entries: CatalogEntry[] = [
  {
    id: 'terrain-flow',
    symbol: 'GPUTerrainFlow',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain flow routing',
    summary:
      'Fills depressions, routes D8 flow and accumulates upslope area from a DEM, then marks streams.',
    explanation:
      'Start here for any drainage analysis. Optional depression filling feeds steepest-descent directions, an exact accumulation count and a threshold stream mask. Set `flowRouting` to `d-infinity` or an MFD scheme to split flow.',
    dataTypes: {input: ['terrain'], output: ['terrain', 'raster']},
    useCases: ['simulate', 'measure'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'Elevation band; invalid cells are skipped.'
      },
      {
        ...parametersParameter,
        description: 'Packed fillEpsilon, streamThreshold and flowExponent.'
      },
      {
        name: 'fillDepressions',
        type: 'boolean | undefined',
        default: 'false',
        description: 'Fill sinks before routing flow.'
      },
      {
        name: 'resolveFlats',
        type: 'boolean | undefined',
        default: 'false',
        description: 'Route flow across flats without editing elevations.'
      },
      {
        name: 'flowRouting',
        type: 'GPUTerrainFlowRouting | undefined',
        default: "'d8'",
        description: "'d8', 'd-infinity', 'mfd-freeman' or 'mfd-quinn'."
      },
      {
        name: 'runoff',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Optional per-cell weight for weighted accumulation.'
      },
      {
        name: 'accumulationUnits',
        type: 'GPUTerrainFlowAccumulationUnits | undefined',
        default: "'cells'",
        description: "Count 'cells' or sum ground 'area'."
      }
    ],
    outputs: [
      {
        name: 'filledElevation',
        type: 'GraphDataView<"float32">',
        description: 'Depression-filled DEM; needs fillDepressions.'
      },
      {
        name: 'flowDirections',
        type: 'GraphDataView<"uint32">',
        description: 'ESRI D8 code toward the receiver; 0 for outlets.'
      },
      {
        name: 'cellClasses',
        type: 'GraphDataView<"uint32">',
        description: 'Flat, pit and outlet class per cell.'
      },
      {
        name: 'accumulation',
        type: 'GraphDataView<"float32">',
        description: 'Upstream weight including the cell itself.'
      },
      {
        name: 'streams',
        type: 'GraphDataView<"uint32">',
        description: '1 where accumulation reaches streamThreshold.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainFlow, getGPUTerrainFlowParameterValues} from '@luma-contributors/analysis/gpu-terrain';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {makeGPURasterBand, makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';

const grid = makeGPURasterMetadata({width, height, cellSize: 30});
const graph = new GPUCommandGraph(device, {id: 'flow'});
const parameters = new GPUParameterBuffer(device, {id: 'flow-parameters', format: 'float32', length: 8});

// elevation: float32 GraphDataView on graph; the outputs are views you own
graph.add(new GPUTerrainFlow({
  grid, elevation: makeGPURasterBand(elevation, grid, {id: 'dem'}),
  parameters: parameters.importToGraph(graph), fillDepressions: true,
  output: {flowDirections, accumulation, streams}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUTerrainFlowParameterValues({fillEpsilon: 0.01, streamThreshold: 500}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'flow-accumulation',
      seed: 301,
      caption: 'Upslope area gathers into a stream network.'
    },
    related: [
      'terrain-watersheds',
      'terrain-stream-order',
      'terrain-height-above-drainage',
      'terrain-hydrologic-indices',
      'terrain-stream-network'
    ],
    lensScenario: 'gpu-terrain.terrain-flow',
    reference: TERRAIN_OPERATORS,
    maturity: 'stable'
  },
  {
    id: 'terrain-surface-runoff',
    symbol: 'GPUTerrainSurfaceRunoff',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain surface runoff',
    summary: 'Simulates shallow runoff and inundation over an elevation raster.',
    explanation:
      'Use this for shallow floodplain flow driven by rain and differences in water level. The solver accounts for friction, infiltration and water leaving the grid. The live example shows changing water depth in a synthetic channel.',
    dataTypes: {input: ['terrain'], output: ['raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'DEM elevations in meters. No-data cells act as impermeable walls.'
      },
      {
        ...parametersParameter,
        description: 'Packed controls including timeStep, rainfallRate, roughness and infiltration.'
      },
      {
        name: 'state',
        type: 'GPUTerrainSurfaceRunoffState',
        required: true,
        description: 'Persistent depth, depth remainder, face discharge and maximum depth.'
      },
      {
        name: 'stepCount',
        type: 'number',
        required: true,
        description: 'Steps per run, from 0 to 256.'
      },
      {
        name: 'boundary',
        type: 'GPUTerrainSurfaceRunoffBoundary',
        default: 'closed',
        description: 'Closed walls or outward-only drainage at the grid perimeter.'
      },
      {
        name: 'timeStepping',
        type: 'GPUTerrainSurfaceRunoffTimeStepping',
        default: 'adaptive',
        description: 'Cap each step at the CFL bound or refuse an oversized fixed step.'
      },
      {
        name: 'output',
        type: 'GPUTerrainSurfaceRunoffOutput',
        required: true,
        description: 'Caller-owned views for speed, cell validity and run diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'state.depth',
        type: 'GraphDataView<"float32">',
        description: 'Updated water depth in meters. Keep the remainder for continuation.'
      },
      {
        name: 'state.maximumDepth',
        type: 'GraphDataView<"float32">',
        description: 'Highest depth reached at each cell since initialization.'
      },
      {
        name: 'velocityMagnitude',
        type: 'GraphDataView<"float32">',
        description: 'Cell-centered speed in m/s.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'Nonzero for DEM cells with usable depth and speed.'
      },
      {
        name: 'status',
        type: 'GPUTerrainSurfaceRunoffStatus',
        description: 'Accepted steps, CFL refusal, elapsed time and a water-volume ledger.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTerrainSurfaceRunoff, getGPUTerrainSurfaceRunoffParameterValues,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';

const parameters = new GPUParameterBuffer(device, {
  id: 'runoff-parameters', format: 'float32',
  length: GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  values: getGPUTerrainSurfaceRunoffParameterValues({rainfallRate: 0.00001}, grid)
});

// elevation is a DEM band. state and output contain caller-owned graph views.
// Initialize the four persistent state buffers before the first encoding.
graph.add(new GPUTerrainSurfaceRunoff({
  grid, elevation, parameters: parameters.importToGraph(graph),
  state, output, stepCount: 20, boundary: 'open'
}));`,
    preview: {kind: 'terrain', caption: 'Water depth after 20 steps in a synthetic channel.'},
    related: ['terrain-flow', 'terrain-watersheds', 'terrain-height-above-drainage'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'raster-tracer-transport',
    symbol: 'GPURasterTracerTransport',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Raster tracer transport',
    summary: 'Moves a tracer through shallow flow with advection, diffusion, decay and settling.',
    explanation:
      'Use signed face discharges to track dissolved or settling material and account for its mass. In the preview, a pulse drifts downstream as time increases and spreads as diffusivity increases.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'depth',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Water depth in meters at the start of the interval.'
      },
      {
        name: 'mass',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Initial tracer mass per unit ground area.'
      },
      {
        name: 'faceDischargeX',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Discharge in m³/s toward increasing columns, (width + 1) × height.'
      },
      {
        name: 'faceDischargeY',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Discharge in m³/s toward increasing rows, width × (height + 1).'
      },
      {
        ...parametersParameter,
        description: 'Packed grid geometry, timeStep, diffusivity and reaction settings.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Budget of 0–256 stable substeps. Zero publishes a checkpoint.'
      },
      {
        name: 'output',
        type: 'GPURasterTracerTransportOutput',
        required: true,
        description: 'Distinct caller-owned raster and diagnostic views.'
      }
    ],
    outputs: [
      {name: 'mass', type: 'GraphDataView<"float32">', description: 'Tracer mass per ground area.'},
      {
        name: 'concentration',
        type: 'GraphDataView<"float32">',
        description: 'Tracer mass per water volume. Undefined cells contain NaN.'
      },
      {name: 'validity', type: 'GraphDataView<"uint32">', description: 'One per valid wet cell.'},
      {
        name: 'status',
        type: 'GPURasterTracerTransportStatus',
        description: 'Completeness, elapsed time, bounds and the domain mass ledger.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterTracerTransport, getGPURasterTracerTransportParameterValues,
  GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';

const settings = new GPUParameterBuffer(device, {
  id: 'tracer-settings', format: 'float32',
  length: GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
  values: getGPURasterTracerTransportParameterValues({timeStep: 3, diffusivity: 0.2}, grid)
});
graph.add(new GPURasterTracerTransport({
  grid, depth, mass, faceDischargeX, faceDischargeY,
  parameters: settings.importToGraph(graph),
  boundary: 'open', scheme: 'muscl', maximumIterations: 48, output
}));`,
    preview: {
      kind: 'raster',
      caption: 'Concentration after a pulse drifts and spreads in uniform flow.'
    },
    related: ['terrain-surface-runoff', 'raster-diffusion', 'raster-inundation-record'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'raster-inundation-record',
    symbol: 'GPURasterInundationRecord',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Raster inundation record',
    summary: 'Tracks flood depth, arrival, duration, flow peaks and hazard at each raster cell.',
    explanation:
      'Use aligned water-depth and speed samples from successive accepted flow steps. The live example replays a synthetic flood front and maps time above the chosen depth threshold.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'depth',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Calibrated sample of water depth in meters.'
      },
      {
        name: 'velocityMagnitude',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Calibrated sample of cell-centered speed in m/s.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Packed stepIndex, timeStepSeconds, depth thresholds and debrisFactor.'
      },
      {
        name: 'output',
        type: 'GPURasterInundationRecordOutput',
        required: true,
        description: 'Distinct persistent views for statistics, steps and validity.'
      }
    ],
    outputs: [
      {
        name: 'statistics',
        type: 'GraphDataView<"float32">',
        description: 'Maximum depth, duration, three flow peaks and the duration remainder.'
      },
      {
        name: 'steps',
        type: 'GraphDataView<"uint32">',
        description: 'First arrival step and count of samples above the duration threshold.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'Latest-step bitmask for depth, duration, speed, momentum and hazard.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterInundationRecord, getGPURasterInundationRecordParameterValues,
  GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';

const parameters = new GPUParameterBuffer(device, {
  id: 'inundation-settings', format: 'uint32',
  length: GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH,
  values: getGPURasterInundationRecordParameterValues({
    stepIndex: 0, timeStepSeconds: 1, durationDepthThreshold: 0.5
  })
});
// This graph initializes the record and adds its first sample.
// For later samples, encode update nodes without the reset.
graph.add(GPURasterInundationRecord.getResetCommandNodes(graph, output));
const record = new GPURasterInundationRecord({
  grid, depth, velocityMagnitude, parameters: parameters.importToGraph(graph), output
});
graph.add(record);
const {durationSeconds} = record.getOutputViews(graph);`,
    preview: {
      kind: 'raster',
      caption: 'Time above a depth threshold along a synthetic flood front.'
    },
    related: ['terrain-surface-runoff', 'terrain-height-above-drainage', 'raster-infiltration'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'raster-infiltration',
    symbol: 'GPURasterInfiltration',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Raster infiltration',
    summary:
      'Splits raster rainfall into water retained by the soil and excess available for runoff.',
    explanation:
      'Choose Green–Ampt or SCS curve number and carry event depths across intervals. The preview uses Green–Ampt over synthetic soils. Longer rain and weaker suction can leave more water available for runoff.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      {...gridParameter, description: 'Shared affine grid for rainfall, soils and outputs.'},
      {
        name: 'rainfall',
        type: 'GPURasterBand',
        required: true,
        description: 'Aligned rainfall rate band in m/s after calibration.'
      },
      {
        name: 'model',
        type: 'GPURasterInfiltrationModel',
        required: true,
        description: 'Green–Ampt or SCS curve number, with optional aligned soil bands.'
      },
      {
        ...parametersParameter,
        description: 'Packed timeStep and soil controls from the infiltration settings packer.'
      },
      {
        name: 'state',
        type: 'GPURasterInfiltrationState',
        required: true,
        description: 'Persistent float32x4 event depth rows, cleared at the start of an event.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        default: '32',
        description: 'Green–Ampt bisection budget per cell, from 0 to 64.'
      },
      {
        name: 'output',
        type: 'GPURasterInfiltrationOutput',
        required: true,
        description: 'Distinct writable views for raster values, validity and solve status.'
      }
    ],
    outputs: [
      {
        name: 'infiltrationRate',
        type: 'GraphDataView<"float32">',
        description: 'Interval-average infiltration or retained rainfall in m/s.'
      },
      {
        name: 'cumulativeInfiltration',
        type: 'GraphDataView<"float32">',
        description: 'Total infiltrated or retained rainfall this event, in meters.'
      },
      {
        name: 'rainfallExcessRate',
        type: 'GraphDataView<"float32">',
        description: 'Interval-average rainfall excess in m/s, usable as runoff forcing.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'Zero for cells that lack usable data or state.'
      },
      {
        name: 'status',
        type: 'GPURasterInfiltrationStatus',
        description: 'Maximum iteration count, convergence and iteration limit flags.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPURasterInfiltration, getGPURasterInfiltrationParameterValues,
  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH
} from '${TERRAIN}';

const parameters = new GPUParameterBuffer(device, {
  id: 'infiltration-settings', format: 'float32',
  length: GPU_RASTER_INFILTRATION_PARAMETER_LENGTH,
  values: getGPURasterInfiltrationParameterValues({
    timeStep: 300, hydraulicConductivity: 2e-6,
    wettingFrontSuctionHead: 0.12, moistureDeficit: 0.25
  })
});

// eventDepths is a persistent graph view. Clear it at the start of an event.
const infiltration = new GPURasterInfiltration({
  grid, rainfall, parameters: parameters.importToGraph(graph), output,
  state: {eventDepths}, model: {method: 'green-ampt'}
});
graph.add(infiltration);
const rainfallExcess = infiltration.raster.getBand('rainfallExcessRate');`,
    preview: {kind: 'raster', caption: 'Rainfall excess over a synthetic soil map.'},
    related: ['terrain-surface-runoff', 'terrain-flow', 'terrain-hydraulic-erosion'],
    reference: TERRAIN_OPERATORS,
    maturity: 'experimental'
  },
  {
    id: 'terrain-hydraulic-erosion',
    symbol: 'GPUTerrainHydraulicErosion',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain hydraulic erosion',
    summary:
      'Simulates rainfall-driven erosion, deposition and sediment transport on an elevation raster.',
    explanation:
      'Steer rainfall and dissolution over a synthetic valley. Blue marks bed loss and red marks deposition. Four pipe discharges per cell follow the world directions given by the grid affine.',
    dataTypes: {input: ['terrain'], output: ['terrain', 'raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        ...parametersParameter,
        description: 'Packed affine and controls including rainfallRate and dissolutionRate.'
      },
      {
        name: 'stepCount',
        type: 'number',
        required: true,
        description: 'Time steps per run, from 0 to 128.'
      },
      {
        name: 'output',
        type: 'GPUTerrainHydraulicErosionOutput',
        required: true,
        description: 'Caller-owned elevation, water, sediment, flux, velocity and status views.'
      },
      {
        name: 'boundary',
        type: 'GPUTerrainHydraulicErosionBoundary',
        default: 'closed',
        description: 'Closed walls or outward-only drainage at the grid perimeter.'
      },
      {
        name: 'thermalErosion',
        type: 'boolean',
        default: 'false',
        description: 'Enable downhill bed relaxation above the talus angle.'
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode',
        default: 'uniform',
        description: 'Use metric affine axes or latitude-dependent ground distances.'
      }
    ],
    outputs: [
      {
        name: 'elevation',
        type: 'GPURasterBufferBand<"float32">',
        description: 'Bed elevation in meters, updated in place.'
      },
      {
        name: 'waterDepth',
        type: 'GraphDataView<"float32">',
        description: 'Water depth in meters per cell.'
      },
      {
        name: 'sediment',
        type: 'GraphDataView<"float32">',
        description: 'Suspended sediment as equivalent bed depth in meters per cell.'
      },
      {
        name: 'outflowFlux',
        type: 'GraphDataView<"float32">',
        description:
          'm³/s in increasing column, increasing row, decreasing column, and decreasing row'
      },
      {
        name: 'velocity',
        type: 'GraphDataView<"float32">',
        description: 'Two velocity components per cell along increasing columns and rows.'
      },
      {
        name: 'status',
        type: 'GPUTerrainHydraulicErosionStatus',
        description: 'Accepted steps, validity, completeness and the material volume ledger.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTerrainHydraulicErosion, getGPUTerrainHydraulicErosionParameterValues,
  GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';

const parameters = new GPUParameterBuffer(device, {
  id: 'erosion-parameters', format: 'float32',
  length: GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
  values: getGPUTerrainHydraulicErosionParameterValues({rainfallRate: 0.01}, grid)
});

// output contains writable graph views. Initialize the DEM and state before encoding.
graph.add(new GPUTerrainHydraulicErosion({
  grid, parameters: parameters.importToGraph(graph), output,
  stepCount: 16, boundary: 'open'
}));`,
    preview: {
      kind: 'terrain',
      caption: 'Bed elevation change after 16 time steps in a synthetic valley.'
    },
    related: ['terrain-surface-runoff', 'terrain-flow', 'terrain-watersheds'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'terrain-sediment-transport',
    symbol: 'GPUTerrainSedimentTransport',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain sediment transport',
    summary:
      'Moves suspended sediment through prescribed runoff and models erosion and deposition.',
    explanation:
      'Supply depth and velocity or face discharge for each step in a closed domain. Direct runoff handoff uses one accepted, source-free step with zero starting depth remainder. Adjust capacity and deposition in the synthetic channel to map where the bed loses or gains material.',
    interpretation: {
      summary: 'Negative bed change is erosion and positive bed change is deposition.',
      cautions: [
        {text: 'Each step caps the stored elevation change at maximumBedChange.'},
        {text: 'Positive sediment transfers below 2^-126 m³ reject the step.'}
      ]
    },
    dataTypes: {input: ['terrain', 'raster'], output: ['terrain', 'raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      {...gridParameter, description: 'Orthogonal raster grid with an authoritative affine.'},
      {
        name: 'elevation',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Initial unscaled bed elevation in meters.'
      },
      {
        name: 'sediment',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Initial suspended material as equivalent bed thickness in meters.'
      },
      {
        name: 'flowSteps',
        type: 'readonly GPUTerrainSedimentTransportFlow[]',
        required: true,
        description: 'Up to 128 ordered depth and flow fields. Donor Courant limit is one.'
      },
      {
        ...parametersParameter,
        description: 'Packed affine and controls including sedimentCapacity and depositionRate.'
      },
      {
        name: 'output',
        type: 'GPUTerrainSedimentTransportOutput',
        required: true,
        description: 'Separate writable bed, sediment, validity and status buffers.'
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode',
        default: 'uniform',
        description: 'Metric affine axes or latitude-dependent ground sizes.'
      }
    ],
    outputs: [
      {
        name: 'elevation',
        type: 'GraphDataView<"float32">',
        description: 'Final bed elevation in meters, in input affine order.'
      },
      {
        name: 'sediment',
        type: 'GraphDataView<"float32">',
        description: 'Final suspended material as equivalent bed thickness in meters.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One per usable cell. Missing cells publish NaN in both result bands.'
      },
      {
        name: 'status',
        type: 'GPUTerrainSedimentTransportStatus',
        description: 'Accepted steps, Courant and completeness flags, and the material ledger.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTerrainSedimentTransport, getGPUTerrainSedimentTransportParameterValues,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';

const parameters = new GPUParameterBuffer(device, {
  id: 'sediment-parameters', format: 'float32',
  length: GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  values: getGPUTerrainSedimentTransportParameterValues({timeStep: 0.25}, grid)
});

graph.add(new GPUTerrainSedimentTransport({
  grid, elevation, sediment,
  flowSteps: [{depth, velocity}],
  parameters: parameters.importToGraph(graph),
  output
}));`,
    preview: {
      kind: 'terrain',
      caption: 'Erosion and deposition after 2 s of prescribed flow in a synthetic channel.'
    },
    related: ['terrain-surface-runoff', 'terrain-hydraulic-erosion', 'raster-tracer-transport'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'terrain-stream-power-erosion',
    symbol: 'GPUTerrainStreamPowerErosion',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain stream-power erosion',
    summary:
      'Lowers a terrain along D8 drainage and optionally relaxes slopes above a talus angle.',
    explanation:
      'Advance one implicit incision timestep over fixed flow directions and contributing area. Compare stronger incision along the channel with thermal redistribution on the valley slopes. The mass residual measures thermal volume closure.',
    dataTypes: {input: ['terrain'], output: ['terrain', 'raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Uncalibrated elevation in meters with optional validity.'
      },
      flowDirectionsParameter,
      {
        name: 'drainageArea',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'D8 contributing area in square meters, including the cell itself.'
      },
      {
        ...parametersParameter,
        description: 'Packed grid and model settings including erodibility and thermalRelaxation.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Drainage level budget, from 0 to 512, including outlet levels.'
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode',
        default: 'uniform',
        description: 'Metric affine spacing or latitude-dependent ground spacing.'
      },
      {
        name: 'output',
        type: 'GPUTerrainStreamPowerErosionOutput',
        required: true,
        description: 'Separate writable elevation, validity and one-row status views.'
      }
    ],
    outputs: [
      {
        name: 'elevation',
        type: 'GraphDataView<"float32">',
        description: 'Updated elevation in meters. Missing cells are NaN.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One validity word per cell.'
      },
      {
        name: 'status',
        type: 'GPUTerrainStreamPowerErosionStatus',
        description: 'Level count, convergence, budget exhaustion, validity and thermal residual.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTerrainStreamPowerErosion, getGPUTerrainStreamPowerErosionParameterValues,
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';

const parameters = new GPUParameterBuffer(device, {
  id: 'stream-power-parameters', format: 'float32',
  length: GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
  values: getGPUTerrainStreamPowerErosionParameterValues({erodibility: 0.2}, grid)
});
// Use flowDirections and accumulation from D8 flow with accumulationUnits: 'area'.
graph.add(new GPUTerrainStreamPowerErosion({
  grid, elevation, flowDirections, drainageArea,
  parameters: parameters.importToGraph(graph),
  output: {elevation: erodedElevation, validity, status}
}));`,
    preview: {
      kind: 'terrain',
      caption: 'Elevation change after one timestep in a synthetic D8 valley.'
    },
    related: ['terrain-hydraulic-erosion', 'terrain-flow', 'terrain-stream-network'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'terrain-rockfall-ensemble',
    symbol: 'GPUTerrainRockfallEnsemble',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain rockfall ensemble',
    summary:
      'Maps reach, peak kinetic energy and passage counts for simulated rockfall over a DEM.',
    explanation:
      'Explore how releases and launch spread affect runout. Seeded spheres move independently over the same triangulated terrain.',
    interpretation: {
      summary: 'Reach probability is the fraction of all launched spheres observed in a cell.',
      cautions: [
        {text: 'Discrete contact and centre segments can miss grazing contact or peak energy.'},
        {text: 'A gap in the interior terrain or an exhausted walk leaves the path unresolved.'},
        {text: 'Use the status views to check whether the step budget left paths active.'}
      ]
    },
    dataTypes: {input: ['terrain', 'table'], output: ['raster', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      {
        ...gridParameter,
        description: 'Metric DEM grid with the input affine and pixel convention.'
      },
      {
        name: 'elevation',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Populated metric DEM in a COPY_SRC buffer with identity calibration.'
      },
      {
        name: 'releaseZones',
        type: 'readonly GPUTerrainRockfallEnsembleReleaseZone[]',
        required: true,
        description: 'Disjoint release cell lists with a realization count per zone.'
      },
      {
        name: 'settings',
        type: 'GPUTerrainRockfallEnsembleSettings',
        required: true,
        description: 'Sphere mass, radius, launch jitter, seed and contact settings.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Fixed-step budget. Zero publishes the seeded releases.'
      },
      {
        name: 'maximumResidentBytes',
        type: 'number',
        default: '256 MiB',
        description: 'Memory budget for solver, reset checkpoint and analysis scratch.'
      },
      {
        name: 'output',
        type: 'GPUTerrainRockfallEnsembleOutput',
        required: true,
        description: 'Caller-owned raster and scalar views.'
      }
    ],
    outputs: [
      {
        name: 'reachProbability',
        type: 'GraphDataView<"float32">',
        description: 'Distinct visitors per cell divided by launches.'
      },
      {
        name: 'maximumKineticEnergy',
        type: 'GraphDataView<"float32">',
        description: 'Peak interpolated kinetic energy per cell in joules.'
      },
      {
        name: 'passageCounts',
        type: 'GraphDataView<"uint32">',
        description: 'Launches and cell entries, including re-entries.'
      },
      {
        name: 'stoppingCounts',
        type: 'GraphDataView<"uint32">',
        description: 'Spheres that reached supported rest in each cell.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One for each usable DEM sample.'
      },
      {
        name: 'status',
        type: 'GPUTerrainRockfallEnsembleStatus',
        description: 'Completion, iteration budget, unresolved and invalid counts.'
      }
    ],
    example: `import {GPUTerrainRockfallEnsemble} from '@luma-contributors/analysis/gpu-terrain';

// Populate the DEM first. Allocate the raster and scalar views on this graph.
const ensemble = await GPUTerrainRockfallEnsemble.create(graph, {
  grid, elevation,
  releaseZones: [{cells: releaseCells, realizationCount: 32}],
  settings: {radius: 0.1, mass: 2, velocityJitter: 0.5, seed: 7},
  maximumIterations: 48,
  output: {reachProbability, maximumKineticEnergy, passageCounts, stoppingCounts, validity,
    status: {complete, converged, iterationCount, iterationLimitReached,
      unresolvedCount, invalidCount, approximation}}
});
let compiled: Awaited<ReturnType<typeof graph.compileAsync>> | undefined;
try {
  graph.add(ensemble);
  compiled = await graph.compileAsync();
  const encoder = device.createCommandEncoder();
  compiled.encode(encoder, {parameters: undefined});
  device.submit(encoder.finish());
  await ensemble.readSolverStatus();
} finally {
  compiled?.destroy();
  ensemble.destroy();
}`,
    preview: {
      kind: 'terrain',
      seed: 325,
      caption: 'Reach probability for seeded spheres sliding and bouncing on a synthetic slope.'
    },
    related: ['slope-aspect-hillshade', 'terrain-traversability-cost', 'terrain-hydraulic-erosion'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'vegetation-stand-model',
    symbol: 'GPUVegetationStandModel',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Vegetation stand model',
    summary: 'Simulates the canopy cover and biomass of competing species on a terrain grid.',
    explanation:
      'Use aligned elevation, insolation and moisture to model where each species can establish. Growth, shade and crowding change cover from year to year. Each run starts from bare ground with fixed predictors and closed tile boundaries.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain']},
    useCases: ['simulate'],
    domains: ['ecology', 'hydrology'],
    params: [
      {
        ...gridParameter,
        description: 'Shared affine grid, up to 1,048,576 cells.'
      },
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'Calibrated elevation in meters.'
      },
      {
        name: 'insolation',
        type: 'GPURasterBand',
        required: true,
        description: 'Nonnegative energy in Wh/m².'
      },
      {
        name: 'moisture',
        type: 'GPURasterBand',
        required: true,
        description: 'Moisture in the calibrated units of the species niches.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Packed yearCount, seed and scenario.'
      },
      {
        name: 'speciesParameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: '15 words per species, including crowdingMortalityRate (one to eight species).'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '32',
        description: 'Construction-time cap on annual rounds, from 0 to 128.'
      },
      {
        name: 'output',
        type: 'GPUVegetationStandModelOutput',
        required: true,
        description: 'Separate writable species, cell validity and one-row status views.'
      }
    ],
    outputs: [
      {
        name: 'species',
        type: 'readonly GPUVegetationStandSpeciesOutput[]',
        description: 'Biomass density and cover bands per species in input-affine row order.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One validity word per cell. Invalid cells write NaN in every species band.'
      },
      {
        name: 'status',
        type: 'GPUVegetationStandModelStatus',
        description: 'Table validity, years completed, horizon completion and cap exhaustion.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUVegetationStandModel, getGPUVegetationStandModelParameterValues,
  getGPUVegetationStandSpeciesParameterValues
} from '@luma-contributors/analysis/gpu-terrain';

// Aligned predictor bands, species settings and distinct output views are supplied.
const controls = getGPUVegetationStandModelParameterValues({yearCount: 12, seed: 1});
const settings = getGPUVegetationStandSpeciesParameterValues(speciesSettings);
const parameters = new GPUParameterBuffer(device, {
  id: 'stand-controls', format: 'uint32', length: controls.length, values: controls
});
const speciesParameters = new GPUParameterBuffer(device, {
  id: 'stand-species', format: 'float32', length: settings.length, values: settings
});
graph.add(new GPUVegetationStandModel({
  grid, elevation, insolation, moisture,
  parameters: parameters.importToGraph(graph),
  speciesParameters: speciesParameters.importToGraph(graph),
  output: {species, validity, status}
}));`,
    preview: {
      kind: 'terrain',
      caption: 'Cover of two illustrative species on a synthetic valley.'
    },
    related: ['solar-irradiance', 'terrain-hydrologic-indices'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'terrain-watersheds',
    symbol: 'GPUTerrainWatersheds',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Watershed delineation',
    summary: 'Labels every cell with the outlet or pour point its D8 flow path drains to.',
    explanation:
      'Carves a DEM into catchments, either by natural outlets or by your own pour points.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['summarize', 'simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      flowDirectionsParameter,
      {
        name: 'pourPoints',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Pour point cell indices (row * width + column).'
      },
      maximumIterationsParameter
    ],
    outputs: [
      {
        name: 'labels',
        type: 'GraphDataView<"uint32">',
        description: 'Pour point index or terminal cell id; 0xffffffff for none.'
      },
      convergedOutput
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainWatersheds} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'watersheds'});

// flowDirections: GPUTerrainFlow output; pourPoints: uint32 cell indices
graph.add(new GPUTerrainWatersheds({
  grid, flowDirections, pourPoints,
  output: {labels, status: {converged}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'flow-accumulation',
      seed: 302,
      caption: 'Each color is the area draining to one outlet.'
    },
    related: ['terrain-flow', 'terrain-catchment-summary', 'terrain-stream-order'],
    lensScenario: 'gpu-terrain.terrain-watersheds',
    reference: TERRAIN_OPERATORS,
    maturity: 'stable'
  },
  {
    id: 'terrain-stream-order',
    symbol: 'GPUTerrainStreamOrder',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Strahler stream order',
    summary:
      'Assigns Strahler order to every stream cell: headwaters are 1, equal tributaries raise the order.',
    explanation:
      'Ranks rivers by branching hierarchy. It reads D8 directions and a stream mask, then ranks the receiver forest on the GPU with an Euler tour.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['classify', 'measure'],
    domains: ['hydrology'],
    params: [gridParameter, flowDirectionsParameter, streamsParameter, maximumIterationsParameter],
    outputs: [
      {
        name: 'streamOrder',
        type: 'GraphDataView<"uint32">',
        description: '0 for non-stream cells, at least 1 on streams.'
      },
      convergedOutput
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainStreamOrder} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'stream-order'});

// flowDirections and streams come from GPUTerrainFlow
graph.add(new GPUTerrainStreamOrder({
  grid, flowDirections, streams,
  output: {streamOrder, status: {converged}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'network', seed: 303, caption: 'Line weight grows with Strahler order.'},
    related: ['terrain-flow', 'terrain-stream-network', 'terrain-watersheds'],
    lensScenario: 'gpu-terrain.terrain-stream-order',
    reference: TERRAIN_OPERATORS,
    maturity: 'stable'
  },
  {
    id: 'terrain-height-above-drainage',
    symbol: 'GPUTerrainHeightAboveDrainage',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Height above nearest drainage',
    summary:
      "Computes HAND: each cell's elevation above the stream cell its D8 path reaches first.",
    explanation:
      'Best for flood-inundation screening and wetland mapping, where relative height beats absolute elevation. Feed it the filled elevation, D8 directions and a stream mask.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['measure', 'simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'Routing surface, normally the filled DEM.'
      },
      flowDirectionsParameter,
      streamsParameter,
      {
        name: 'output',
        type: 'GPUTerrainHeightAboveDrainageOutput',
        required: true,
        description: 'Caller-owned output views.'
      },
      maximumIterationsParameter
    ],
    outputs: [
      {
        name: 'heightAboveDrainage',
        type: 'GraphDataView<"float32">',
        description: 'Elevation minus drainage elevation; 0 on streams.'
      },
      {
        name: 'drainageCells',
        type: 'GraphDataView<"uint32">',
        description: 'Stream cell index each cell drains to.'
      },
      convergedOutput
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainHeightAboveDrainage} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'hand'});

// filledElevation, flowDirections, streams: GPUTerrainFlow outputs
graph.add(new GPUTerrainHeightAboveDrainage({
  grid,
  elevation: makeGPURasterBand(filledElevation, grid, {id: 'filled'}),
  flowDirections, streams,
  output: {heightAboveDrainage}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'terrain', seed: 304, caption: 'Low-lying cells near streams stand out.'},
    related: ['terrain-flow', 'terrain-hydrologic-indices', 'terrain-flow-distance'],
    lensScenario: 'gpu-terrain.terrain-height-above-drainage',
    reference: TERRAIN_OPERATORS,
    maturity: 'stable'
  },
  {
    id: 'terrain-hydrologic-indices',
    symbol: 'GPUTerrainHydrologicIndices',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Wetness and stream power indices',
    summary:
      'Derives the descent tangent, specific catchment area, the topographic wetness index and stream power from accumulation.',
    explanation:
      'Finds where soil stays wet or where flow can erode. It combines upslope area with local slope: wetness is `ln(a / tan(beta))`, stream power is `a * tan(beta)`.',
    dataTypes: {input: ['terrain', 'raster'], output: ['raster']},
    useCases: ['measure', 'model'],
    domains: ['hydrology', 'ecology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'Routing surface the descent tangent is measured on.'
      },
      {
        name: 'accumulation',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Upslope area in m^2, including the cell itself.'
      },
      {...parametersParameter, description: 'Packed minimumSlope from the packer.'},
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode | undefined',
        default: "'uniform'",
        description: 'Cell size: uniform, web-mercator or geographic.'
      },
      {
        name: 'output',
        type: 'GPUTerrainHydrologicIndicesOutput',
        required: true,
        description: 'Pick any of the four index views.'
      }
    ],
    outputs: [
      {
        name: 'descentTangent',
        type: 'GraphDataView<"float32">',
        description: 'Steepest D8 descent tangent (unitless rise/run), clamped to minimumSlope.'
      },
      {
        name: 'specificCatchmentArea',
        type: 'GraphDataView<"float32">',
        description: 'Contributing area per unit contour width, in meters.'
      },
      {
        name: 'wetnessIndex',
        type: 'GraphDataView<"float32">',
        description: 'Topographic wetness index.'
      },
      {
        name: 'streamPowerIndex',
        type: 'GraphDataView<"float32">',
        description: 'Stream power index in meters.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainHydrologicIndices, getGPUTerrainHydrologicIndicesParameterValues} from '@luma-contributors/analysis/gpu-terrain';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'indices'});
const parameters = new GPUParameterBuffer(device, {id: 'index-parameters', format: 'float32', length: 8});

// accumulation: GPUTerrainFlow output with accumulationUnits: 'area'
graph.add(new GPUTerrainHydrologicIndices({
  grid, accumulation, parameters: parameters.importToGraph(graph),
  elevation: makeGPURasterBand(filledElevation, grid, {id: 'filled'}),
  output: {wetnessIndex, streamPowerIndex}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUTerrainHydrologicIndicesParameterValues({minimumSlope: 0.001}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'raster',
      seed: 305,
      caption: 'Wetness peaks in flat, high-accumulation valleys.'
    },
    related: ['terrain-flow', 'terrain-height-above-drainage'],
    lensScenario: 'gpu-terrain.terrain-hydrologic-indices',
    reference: TERRAIN_OPERATORS,
    maturity: 'stable'
  },
  {
    id: 'terrain-flow-distance',
    symbol: 'GPUTerrainFlowDistance',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Downstream flow distance',
    summary: 'Measures the D8 path length from each cell downstream to a stream or outlet.',
    explanation:
      'Best for travel time to the channel, or flow-path length weighted by your own edge costs. Invalid directions and bounded-search failures are preserved, never guessed.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['measure', 'route'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      flowDirectionsParameter,
      {
        name: 'streams',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero cells stop tracing before their outgoing edge.'
      },
      {
        name: 'transitionCosts',
        type: 'GraphDataView<"float32"> | undefined',
        description: "Cost of each cell's outgoing edge, in your units."
      },
      {name: 'maximumSteps', type: 'number | undefined', description: 'Bound on each path walk.'}
    ],
    outputs: [
      {
        name: 'distance',
        type: 'GraphDataView<"float32">',
        description: 'Accumulated path length or cost to the end cell.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: '1 where the distance is resolved.'
      },
      {
        name: 'terminalCells',
        type: 'GraphDataView<"uint32">',
        description: 'Cell where each path ends.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainFlowDistance} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'flow-distance'});

// stop each path at the first stream cell
graph.add(new GPUTerrainFlowDistance({
  grid, flowDirections, streams, maximumSteps: 4096,
  output: {distance, validity, terminalCells}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'isochrones',
      seed: 306,
      caption: 'Distance to the channel grows up the hillslopes.'
    },
    related: ['terrain-flow', 'terrain-height-above-drainage', 'terrain-branching-flow'],
    lensScenario: 'gpu-terrain.terrain-flow-distance',
    reference: 'api/gpu-raster/expansion',
    maturity: 'stable'
  },
  {
    id: 'terrain-stream-network',
    symbol: 'GPUTerrainStreamNetwork',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Stream network reaches',
    summary:
      'Extracts directed stream reaches between headwaters, confluences and terminals as compact polylines.',
    explanation:
      'Turns a stream mask into vector lines you can draw or analyze as a network. Each reach keeps its source and target cell ids so attributes can be joined back to the raster.',
    dataTypes: {input: ['terrain'], output: ['lines', 'network']},
    useCases: ['transform', 'measure'],
    domains: ['hydrology', 'cartography'],
    params: [
      gridParameter,
      flowDirectionsParameter,
      streamsParameter,
      {
        name: 'maximumSteps',
        type: 'number | undefined',
        description: 'Bound on each downstream traversal.'
      },
      {
        name: 'output',
        type: '{sourceCells, targetCells}',
        required: true,
        description: 'Reach, vertex and count views you own.'
      }
    ],
    outputs: [
      {
        name: 'sourceCells',
        type: 'GraphDataView<"uint32">',
        description: 'Raster cell where each reach starts.'
      },
      {
        name: 'targetCells',
        type: 'GraphDataView<"uint32">',
        description: 'Raster cell where each reach ends.'
      },
      {
        name: 'vertexOffsets',
        type: 'GraphDataView<"uint32">',
        description: 'CSR offsets into positions, one line per reach.'
      },
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        description: 'Reach polyline vertices.'
      },
      {name: 'lengths', type: 'GraphDataView<"float32">', description: 'Length of each reach.'},
      {name: 'reachCount', type: 'GraphDataView<"uint32">', description: 'Number of reaches.'},
      {
        name: 'vertexCount',
        type: 'GraphDataView<"uint32">',
        description: 'Number of polyline vertices.'
      },
      {
        name: 'status, unresolvedCount',
        type: 'mixed views',
        description: 'Further result fields; see the reference.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainStreamNetwork} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'stream-network'});

// capacities of the output views bound how many reaches and vertices are kept
graph.add(new GPUTerrainStreamNetwork({
  grid, flowDirections, streams,
  output: {
    sourceCells, targetCells, vertexOffsets, positions, lengths,
    reachCount, vertexCount, status: {overflow}, unresolvedCount
  }
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'network', seed: 307, caption: 'Reaches split at every confluence.'},
    related: ['terrain-stream-order', 'terrain-flow', 'terrain-watersheds'],
    lensScenario: 'gpu-terrain.terrain-stream-network',
    reference: 'api/gpu-raster/expansion',
    maturity: 'stable'
  },
  {
    id: 'terrain-flow-field',
    symbol: 'GPUTerrainFlowField',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain-following wind field',
    summary: 'Deflects a uniform horizontal wind over a DEM so it flows around and over relief.',
    explanation:
      'Makes a plausible vector field from elevation alone. The output (u, v) rows plug straight into particle advection, streamlines or line integral convolution.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['simulate'],
    domains: ['hydrology', 'cartography'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'Elevation band, buffer or texture.'
      },
      {
        ...parametersParameter,
        description: 'Packed wind and verticalExaggeration from the packer.'
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode | undefined',
        default: "'uniform'",
        description: 'Cell size: uniform, web-mercator or geographic.'
      },
      {
        name: 'output',
        type: 'GPUTerrainFlowFieldOutput',
        required: true,
        description: 'Holds the velocities view.'
      }
    ],
    outputs: [
      {
        name: 'velocities',
        type: 'GraphDataView<"float32x2">',
        description: '(u, v) per cell; NaN where the DEM is invalid.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainFlowField, getGPUTerrainFlowFieldParameterValues} from '@luma-contributors/analysis/gpu-terrain';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'wind'});
const parameters = new GPUParameterBuffer(device, {id: 'wind-parameters', format: 'float32', length: 8});

graph.add(new GPUTerrainFlowField({
  grid, parameters: parameters.importToGraph(graph),
  elevation: makeGPURasterBand(elevation, grid, {id: 'dem'}),
  output: {velocities}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUTerrainFlowFieldParameterValues({wind: [8, 0], verticalExaggeration: 2}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'flows',
      seed: 308,
      caption: 'Wind bends around ridges and speeds over summits.'
    },
    related: ['particle-advection', 'streamlines', 'line-integral-convolution'],
    lensScenario: 'gpu-terrain.terrain-flow-field',
    reference: TERRAIN_OPERATORS,
    maturity: 'stable'
  },
  {
    id: 'terrain-flow-fractions',
    symbol: 'GPUTerrainFlowFractions',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Branching flow fractions',
    summary:
      'Writes the eight per-neighbor flow fractions of D-infinity or MFD routing for branching consumers.',
    explanation:
      'Best when downstream steps need explicit splits instead of one receiver. It reuses the exact routing kernel of `GPUTerrainFlow`, so the fractions match its accumulation.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Same routing surface as GPUTerrainFlow.'
      },
      flowDirectionsParameter,
      {
        ...parametersParameter,
        description: 'Same parameters as GPUTerrainFlow, incl. MFD exponent.'
      },
      {
        name: 'routing',
        type: 'TerrainFlowMultipleRouting',
        required: true,
        description: "'d-infinity', 'mfd-freeman' or 'mfd-quinn'."
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode | undefined',
        default: "'uniform'",
        description: 'Cell size: uniform, web-mercator or geographic.'
      }
    ],
    outputs: [
      {
        name: 'fractions',
        type: 'GraphDataView<"float32">',
        description: 'Eight fractions per cell, east first, clockwise.'
      },
      {
        name: 'edgeLengths',
        type: 'GraphDataView<"float32">',
        description: 'Ground length of each of the eight edges.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainFlowFractions} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'fractions'});

// elevation, flowDirections and parameters are the ones given to GPUTerrainFlow
graph.add(new GPUTerrainFlowFractions({
  grid, elevation: filledElevation, flowDirections,
  parameters: flowParameters, routing: 'd-infinity',
  output: {fractions, edgeLengths}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'flow-accumulation',
      seed: 309,
      caption: 'Flow splits across neighbors on divergent slopes.'
    },
    related: ['terrain-branching-flow', 'terrain-flow', 'terrain-tiled-flow'],
    lensScenario: 'gpu-terrain.terrain-flow-fractions',
    reference: TERRAIN_PROCESSING,
    maturity: 'stable'
  },
  {
    id: 'terrain-branching-flow',
    symbol: 'GPUTerrainBranchingFlow',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Branching flow transport',
    summary:
      'Propagates mass, flow distance or outlet probability through a DAG of eight-neighbor flow fractions.',
    explanation:
      'Pick a `mode`: `transport` accumulates injected mass, the distance modes give expected, minimum or maximum path length, and `fractional-catchment` gives the chance each cell drains to an outlet. Results are deterministic.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['simulate', 'measure'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'fractions',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Eight fractions per cell, east first, clockwise.'
      },
      {
        name: 'values',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Injection, or outlet membership (0 or 1) for catchments.'
      },
      {
        name: 'mode',
        type: '"transport" | "expected-distance" | "minimum-distance" | "maximum-distance" | "fractional-catchment"',
        required: true,
        description: 'Recurrence applied along the DAG.'
      },
      {
        name: 'edgeLengths',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Eight edge lengths per cell, for the distance modes.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        description: 'GPU sweep budget, 1 to 1024.'
      },
      {
        name: 'maximumWalkLength',
        type: 'number | undefined',
        default: '32',
        description: 'Bounded successor walk after each publication.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: 'GraphDataView<"float32">',
        description: 'Result per cell; NaN when unresolved.'
      },
      {
        name: 'status',
        type: 'GraphDataView<"uint32">',
        description: '0 invalid, 1 resolved, 2 cycle or budget exhausted.'
      },
      {
        name: 'unresolvedCount',
        type: 'GraphDataView<"uint32">',
        description: 'One-row count of unresolved cells.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainBranchingFlow} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'branching'});

// fractions from GPUTerrainFlowFractions; rainfall: one injected value per cell
graph.add(new GPUTerrainBranchingFlow({
  grid, fractions, values: rainfall, mode: 'transport',
  output: {values: transported, status, unresolvedCount}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'flow-accumulation',
      seed: 310,
      caption: 'Mass fans out and rejoins along multiple paths.'
    },
    related: ['terrain-flow-fractions', 'terrain-tiled-flow', 'terrain-flow-distance'],
    lensScenario: 'gpu-terrain.terrain-branching-flow',
    reference: TERRAIN_PROCESSING,
    maturity: 'stable'
  },
  {
    id: 'terrain-tiled-flow',
    symbol: 'GPUTerrainTiledFlow',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Tiled flow accumulation',
    summary:
      'Accumulates flow across tiles of a large DEM by exchanging owned cells in one resident global graph.',
    explanation:
      'Best when the DEM arrives as tiles with halos and flow must cross tile seams. Owned rectangles keep accumulation and reach ids exact across seams.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['simulate', 'summarize'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'tiles',
        type: 'readonly GPUTerrainFlowTile[]',
        required: true,
        description: 'Disjoint owned rectangles with their views; must cover the grid.'
      },
      {
        name: 'routing',
        type: '"d8" | "branching" | undefined',
        default: "'d8'",
        description: 'D8, or branching with prepared fractions.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        description: 'GPU DAG sweep budget, 1 to 1024.'
      }
    ],
    outputs: [
      {
        name: 'tiles[].output.accumulation',
        type: 'GraphDataView<"float32">',
        description: 'Global upstream weight for each tile.'
      },
      {
        name: 'tiles[].output.status',
        type: 'GraphDataView<"uint32">',
        description: '0 halo, 1 resolved, 2 cycle or budget exhausted.'
      },
      {
        name: 'tiles[].output.reachIds',
        type: 'GraphDataView<"uint32">',
        description: 'Source cell of each stream chain; 0xffffffff otherwise.'
      },
      {
        name: 'status',
        type: '{invalidCount?, converged?, iterationLimitReached?}',
        description: 'Optional aggregate diagnostics over global owned cells, excluding halos.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainTiledFlow} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'tiled-flow'});

// one entry per tile: its buffer origin and size, owned rectangle and views
const tiles = tileViews.map(tile => ({
  column: tile.column, row: tile.row, width: tile.width, height: tile.height,
  owned: tile.owned, flowDirections: tile.flowDirections, runoff: tile.runoff,
  streams: tile.streams,
  output: {accumulation: tile.accumulation, status: tile.status, reachIds: tile.reachIds}
}));
graph.add(new GPUTerrainTiledFlow({grid, routing: 'd8', tiles}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'flow-accumulation',
      seed: 311,
      caption: 'Streams stay continuous across tile seams.'
    },
    related: ['terrain-flow', 'terrain-branching-flow', 'terrain-flow-fractions'],
    lensScenario: 'gpu-terrain.terrain-tiled-flow',
    reference: TERRAIN_PROCESSING,
    maturity: 'stable'
  },
  {
    id: 'terrain-paged-depression-fill',
    symbol: 'TerrainPagedDepressionFill',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Paged depression filling',
    summary: 'Fills depressions across tile seams in a DEM supplied as host pages.',
    explanation:
      'Use this when the DEM arrives in pages. Host priority floods and a boundary spill graph find the exact zero-epsilon fill across eight-connected cells. WebGPU can apply the final per-page correction.',
    dataTypes: {input: ['raster', 'terrain'], output: ['raster', 'terrain', 'table']},
    useCases: ['transform'],
    domains: ['hydrology'],
    params: [
      {
        name: 'grid',
        type: 'GPURasterMetadata',
        required: true,
        description: 'Full DEM grid and affine, in input row order.'
      },
      {
        name: 'readTile',
        type: 'TerrainPagedDepressionFillProps["readTile"]',
        required: true,
        description: 'Supplies float32 elevations and optional validity from one snapshot.'
      },
      {
        name: 'tileSize',
        type: 'number | undefined',
        default: '256',
        description: 'Tile side in cells, 1 to 1,024, clipped at the right and bottom edges.'
      },
      {
        name: 'device',
        type: 'Device | undefined',
        description: 'WebGPU device for applying and reading back the final page correction.'
      },
      {
        name: 'output',
        type: 'TerrainPagedDepressionFillOutput',
        required: true,
        description: 'Sink for owned output pages. Each call may return a promise.'
      }
    ],
    outputs: [
      {
        name: 'writeTile',
        type: 'TerrainPagedDepressionFillOutput["writeTile"]',
        description: 'Receives each clipped page with filledElevation and validity.'
      }
    ],
    interpretation: {
      summary: 'Raised cells show the lowest surface that can drain to an outlet.',
      cautions: [
        {text: 'Both passes need the same source snapshot.'},
        {
          text: 'The grid, tile perimeters and spill graph are capped at 4,294,967,295 cells, 1,048,576 perimeter positions and 2,097,152 unique spill edges.'
        },
        {text: 'WebGPU correction needs six storage bindings and per-page readback.'},
        {text: 'A successful run returns complete = 1 and the total invalidCount.'}
      ]
    },
    example: `import {
  TerrainPagedDepressionFill,
  type TerrainPagedDepressionFillProps
} from '@luma-contributors/analysis/gpu-terrain';

async function fillDEM({grid, readTile, output, device}: TerrainPagedDepressionFillProps) {
  const pager = new TerrainPagedDepressionFill({grid, readTile, output, device, tileSize: 256});
  return await pager.run();
}`,
    preview: {
      kind: 'terrain',
      seed: 312,
      caption: 'A depression fills to its outlet across tile seams.'
    },
    related: ['terrain-flow', 'terrain-tiled-flow', 'terrain-breach'],
    reference: TERRAIN_PROCESSING,
    maturity: 'experimental'
  },
  {
    id: 'terrain-breach',
    symbol: 'GPUTerrainBreach',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Depression breaching',
    summary:
      'Cuts the cheapest bounded channel from each pit to an outlet, with optional explicit stream burning.',
    explanation:
      'Best instead of filling when you want to preserve terrain: it minimizes total excavation depth for the pits you name. Simultaneous edits take the minimum elevation, so results do not depend on thread order.',
    dataTypes: {input: ['terrain'], output: ['terrain']},
    useCases: ['transform', 'simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Canonical float32 elevation surface.'
      },
      {
        name: 'pitCells',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Explicit pit cell indices; nothing is filled or burned implicitly.'
      },
      {
        name: 'maximumSteps',
        type: 'number',
        required: true,
        description: 'Longest D8 breach path per pit.'
      },
      {
        name: 'maximumCutDepth',
        type: 'number',
        required: true,
        description: 'Deepest excavation allowed along a path.'
      },
      {
        name: 'elevationDecrement',
        type: 'number',
        required: true,
        description: 'Positive drop per path step, in elevation units.'
      },
      {
        name: 'burnDepth',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Explicit burn depth per cell, applied after breaching.'
      }
    ],
    outputs: [
      {
        name: 'elevation',
        type: 'GraphDataView<"float32">',
        description: 'Edited elevation surface.'
      },
      {
        name: 'cutDepth',
        type: 'GraphDataView<"float32">',
        description: 'Depth removed from each cell.'
      },
      {
        name: 'modificationMask',
        type: 'GraphDataView<"uint32">',
        description: 'Bit 1 breach, 2 burn, 4 invalid burn depth.'
      },
      {
        name: 'pathCells',
        type: 'GraphDataView<"uint32">',
        description: 'Breach path cells per pit, pit first.'
      },
      {name: 'pathLengths', type: 'GraphDataView<"uint32">', description: 'Path length per pit.'},
      {
        name: 'pitStatus',
        type: 'GraphDataView<"uint32">',
        description: '0 invalid, 1 breached, 2 no outlet within bounds.'
      },
      {
        name: 'unresolvedCount',
        type: 'GraphDataView<"uint32">',
        description: 'Pits left unresolved.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainBreach} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'breach'});

// pitCells: uint32 cell indices of the depressions to open
graph.add(new GPUTerrainBreach({
  grid, elevation, pitCells,
  maximumSteps: 32, maximumCutDepth: 5, elevationDecrement: 0.001,
  output: {
    elevation: breached, cutDepth, modificationMask,
    pathCells, pathLengths, pitStatus, unresolvedCount
  }
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'terrain', seed: 312, caption: 'A narrow cut opens the pit to its outlet.'},
    related: ['terrain-depression-hierarchy', 'terrain-flow'],
    lensScenario: 'gpu-terrain.terrain-breach',
    reference: TERRAIN_PROCESSING,
    maturity: 'stable'
  },
  {
    id: 'terrain-depression-hierarchy',
    symbol: 'GPUTerrainDepressionHierarchy',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Depression hierarchy',
    summary:
      'Builds the merge tree of nested depressions with area and volume curves at chosen elevation stages.',
    explanation:
      'Shows which sinks fill first, where they spill and how much water they hold. The build is serial on the GPU, so keep grids moderate.',
    dataTypes: {input: ['terrain'], output: ['table', 'raster']},
    useCases: ['measure', 'simulate'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Float32 elevation per cell.'
      },
      {
        name: 'outlets',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Explicit ocean or drain cells.'
      },
      {
        name: 'stages',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Query elevations for area and volume curves.'
      },
      {
        name: 'nodeCapacity',
        type: 'number',
        required: true,
        description: 'Maximum merge-tree nodes stored.'
      }
    ],
    outputs: [
      {
        name: 'nodes',
        type: 'GraphDataView<"uint32">',
        description: 'Parent, minimum cell, outlet and validity per node.'
      },
      {
        name: 'levels',
        type: 'GraphDataView<"float32">',
        description: 'Birth and merge elevation per node.'
      },
      {
        name: 'cellNodes',
        type: 'GraphDataView<"uint32">',
        description: 'Activation node that owns each cell.'
      },
      {
        name: 'curves',
        type: 'GraphDataView<"float32">',
        description: 'Inundated area and volume per node and stage.'
      },
      {
        name: 'status.count',
        type: 'GraphDataView<"uint32">',
        description: 'One-row stored count bounding the readable node prefix when overflow is zero.'
      },
      {
        name: 'status.requiredCount',
        type: 'GraphDataView<"uint32">',
        description: 'One-row exact node count the merge tree needs.'
      },
      {
        name: 'status.overflow',
        type: 'GraphDataView<"uint32">',
        description: 'One-row flag. 1 means nodeCapacity is too small and the hierarchy is invalid.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainDepressionHierarchy} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'depressions'});

// outlets: boundary or ocean cells; stages: e.g. 10 m steps above the minimum
// count, requiredCount and overflow: separate one-row uint32 views
graph.add(new GPUTerrainDepressionHierarchy({
  grid, elevation, outlets, stages,
  nodeCapacity: grid.width * grid.height,
  output: {nodes, levels, cellNodes, curves, status: {count, requiredCount, overflow}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'terrain',
      seed: 313,
      caption: 'Basins merge into one as the water level rises.'
    },
    related: ['terrain-breach', 'terrain-flow', 'terrain-catchment-summary'],
    lensScenario: 'gpu-terrain.terrain-depression-hierarchy',
    reference: TERRAIN_PROCESSING,
    maturity: 'stable'
  },
  {
    id: 'terrain-catchment-summary',
    symbol: 'GPUTerrainCatchmentSummary',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Catchment summary',
    summary:
      'Summarizes each basin: area, elevation statistics, drainage density, hypsometry and stream profiles.',
    explanation:
      'Describes watersheds after delineation. It reduces elevation per basin and measures downstream stream profiles by pointer jumping.',
    dataTypes: {input: ['terrain', 'raster'], output: ['table']},
    useCases: ['summarize', 'measure'],
    domains: ['hydrology'],
    params: [
      gridParameter,
      {
        name: 'elevation',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Float32 elevation per cell.'
      },
      {
        name: 'basinIds',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Dense zero-based basin ids; 0xffffffff excludes.'
      },
      {name: 'basinCount', type: 'number', required: true, description: 'Number of basins.'},
      {
        name: 'streams',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Resolved 0/1 stream mask.'
      },
      flowDirectionsParameter,
      {
        name: 'histogramBins',
        type: 'number',
        required: true,
        description: 'Hypsometric curve bins per basin.'
      },
      {name: 'maximumSteps', type: 'number | undefined', description: 'Bound on profile walks.'}
    ],
    outputs: [
      {
        name: 'statistics',
        type: 'GraphDataView<"float32">',
        description: 'Per basin: area, mean, min, max, stream length, density.'
      },
      {
        name: 'hypsometry',
        type: 'GraphDataView<"float32">',
        description: 'Cumulative area by normalized elevation bin.'
      },
      {
        name: 'profiles',
        type: 'GraphDataView<"float32">',
        description: 'Per cell: stream distance, elevation, gradient.'
      },
      {
        name: 'profileStatus',
        type: 'GraphDataView<"uint32">',
        description: '0 excluded, 1 complete, 2 cycle or exhausted walk.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainCatchmentSummary} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'catchments'});

// basinIds: dense watershed labels, e.g. remapped from GPUTerrainWatersheds
graph.add(new GPUTerrainCatchmentSummary({
  grid, elevation, basinIds, basinCount, streams, flowDirections,
  histogramBins: 20,
  output: {statistics, hypsometry, profiles, profileStatus}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'histogram', seed: 314, caption: 'Hypsometric curve per catchment.'},
    related: ['terrain-watersheds', 'terrain-stream-network', 'terrain-depression-hierarchy'],
    lensScenario: 'gpu-terrain.terrain-catchment-summary',
    reference: TERRAIN_PROCESSING,
    maturity: 'stable'
  },
  {
    id: 'terrain-dem-coregistration',
    symbol: 'GPUTerrainDEMCoregistration',
    kind: 'class',
    importPath: TERRAIN,
    title: 'DEM coregistration',
    summary: 'Aligns two DEMs on stable ground and estimates elevation change and uncertainty.',
    explanation:
      'Fit a vertical bias before measuring elevation change. Optional models estimate a horizontal translation or correct tilt, with uncertainty conditional on the fitted transform.',
    dataTypes: {input: ['terrain'], output: ['raster']},
    useCases: ['detect-change'],
    domains: ['hydrology', 'remote-sensing'],
    params: [
      gridParameter,
      {
        name: 'reference',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Reference DEM.'
      },
      {
        name: 'moving',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'DEM to align to the reference.'
      },
      {
        name: 'stableMask',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Nonzero where terrain is assumed unchanged.'
      },
      {
        name: 'differenceVariance',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Known variance of the raw difference per cell.'
      },
      {
        name: 'correlationLength',
        type: 'number | undefined',
        default: '0',
        description: 'Exponential e-folding length. Zero means independent errors.'
      },
      {
        name: 'registration',
        type: 'GPUTerrainDEMRegistrationOptions',
        default: 'vertical shift when omitted',
        description: 'Optional horizontal search, Nuth–Kääb refinement or a tilt fit.'
      }
    ],
    outputs: [
      {
        name: 'fit',
        type: 'GraphDataView<"float32">',
        description: 'Median shift, residual NMAD, stable count, bias error.'
      },
      {
        name: 'differences',
        type: 'GraphDataView<"float32">',
        description: 'Corrected difference and standard deviation per cell.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: '1 where the difference is valid.'
      },
      {
        name: 'volume',
        type: 'GraphDataView<"float32">',
        description: 'Integrated change, its deviation and valid area.'
      },
      {
        name: 'transform',
        type: 'GraphDataView<"float32">',
        description: 'World shift X and Y, vertical correction, tilt X and Y. Registration only.'
      },
      {
        name: 'status',
        type: 'GPUTerrainDEMRegistrationStatus',
        description: 'Optional one-row uint32 diagnostics for the selected registration model.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUTerrainDEMCoregistration} from '@luma-contributors/analysis/gpu-terrain';

const graph = new GPUCommandGraph(device, {id: 'coregistration'});

// stableMask: 1 on bedrock or roads, 0 on glaciers, slides and vegetation
graph.add(new GPUTerrainDEMCoregistration({
  grid, reference, moving, stableMask, differenceVariance,
  correlationLength: 200,
  output: {fit, differences, validity, volume}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'raster',
      seed: 315,
      caption: 'Elevation change after removing the vertical bias.'
    },
    related: ['terrain-flow', 'terrain-breach'],
    lensScenario: 'gpu-terrain.terrain-dem-coregistration',
    reference: TERRAIN_PROCESSING,
    maturity: 'stable'
  },
  {
    id: 'cost-distance',
    symbol: 'GPUCostDistance',
    kind: 'class',
    importPath: RASTER,
    title: 'Cost distance',
    summary:
      'Computes least accumulated travel cost from source cells across a friction raster, with back-links and bands.',
    explanation:
      'Best for accessibility, habitat connectivity and least-cost corridors. Eight-connected moves cost distance times mean friction; invalid or negative friction is a barrier.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['route', 'measure'],
    domains: ['ecology', 'transport', 'hydrology'],
    params: [
      gridParameter,
      {
        name: 'friction',
        type: 'GPURasterBand',
        required: true,
        description: 'Cost per ground meter; invalid or negative is a barrier.'
      },
      {
        ...parametersParameter,
        description: 'Packed costLimit from getGPUCostDistanceParameterValues.'
      },
      {
        name: 'sources',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Source cell indices (row * width + column).'
      },
      {
        name: 'sourceMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Per-cell mask; nonzero cells are sources at cost 0.'
      },
      {
        name: 'costBreaks',
        type: 'GraphDataView<"float32"> | undefined',
        description: 'Ascending isochrone breaks for the bands output.'
      },
      {
        name: 'maximumIterations',
        type: 'number | undefined',
        description: 'Gated relaxation rounds before giving up.'
      },
      {
        name: 'output',
        type: 'GPUCostDistanceOutput',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'costs',
        type: 'GraphDataView<"float32">',
        description: 'Accumulated cost; Infinity when unreached.'
      },
      {
        name: 'backLinks',
        type: 'GraphDataView<"uint32">',
        description: 'D8 code toward the next cell on the least-cost path.'
      },
      {
        name: 'bands',
        type: 'GraphDataView<"uint32">',
        description: 'Isochrone band per cell, from costBreaks.'
      },
      {name: 'bandCounts', type: 'GraphDataView<"uint32">', description: 'Cell count per band.'},
      convergedOutput
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUCostDistance, getGPUCostDistanceParameterValues, makeGPURasterMetadata}
  from '@luma-contributors/analysis/raster-analysis';

const grid = makeGPURasterMetadata({width, height, cellSize: 10});
const graph = new GPUCommandGraph(device, {id: 'cost'});
const parameters = new GPUParameterBuffer(device, {id: 'cost-parameters', format: 'float32', length: 8});

// friction: GPURasterBand; sources: uint32 cell indices; the outputs are views you own
graph.add(new GPUCostDistance({
  grid, friction, parameters: parameters.importToGraph(graph), sources,
  maximumIterations: 512, output: {costs, backLinks, status: {converged}}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUCostDistanceParameterValues({costLimit: 5000}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'isochrones',
      seed: 316,
      caption: 'Cost rings bend around high-friction terrain.'
    },
    related: ['cost-distance-path', 'distance-field', 'isolines'],
    lensScenario: 'gpu-raster.cost-distance',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'terrain-traversability-cost',
    symbol: 'GPUTerrainTraversabilityCost',
    kind: 'class',
    importPath: TERRAIN,
    title: 'Terrain traversability cost',
    summary:
      'Builds travel costs and barriers from elevation, an agent profile and surface classes.',
    explanation:
      'Compare pedestrian, wheelchair, vehicle, robot or custom movement over a DEM. A surface class table can slow or close terrain.',
    interpretation: {
      summary:
        'Use scalar friction with its validity for approximate cost distance. The eight outgoing cost planes can enforce hard move limits.',
      cautions: [
        {text: 'Float32 DEM differences must fit before nonzero scaling.'},
        {
          text: 'Overflow in the sum of squared roughness residuals makes a cell unusable, even when the weighted RMS would fit.'
        }
      ]
    },
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['route', 'measure'],
    domains: ['transport', 'ecology'],
    params: [
      {
        name: 'grid',
        type: 'GPURasterMetadata',
        required: true,
        description: 'Orthogonal raster grid with authoritative affine.'
      },
      {
        name: 'elevation',
        type: 'GPURasterBand',
        required: true,
        description: 'Buffer or texture DEM calibrated to metres.'
      },
      {
        name: 'surfaceClasses',
        type: 'GPURasterBand<"uint32">',
        description: 'Co-registered class band with identity calibration.'
      },
      {
        ...parametersParameter,
        description: 'Packed grid, profile and class multipliers.'
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode',
        default: 'uniform',
        description: 'Uniform, geographic or Web Mercator ground spacing.'
      },
      {
        name: 'window',
        type: 'GPUTerrainTraversabilityWindow',
        default: '3x3',
        description: 'Centered roughness and step window, up to 7x7.'
      },
      {
        name: 'output',
        type: 'GPUTerrainTraversabilityCostOutput',
        required: true,
        description: 'Caller-owned scalar friction, move costs, validity and barrier views.'
      }
    ],
    outputs: [
      {
        name: 'isotropicCost',
        type: 'GraphDataView<"float32">',
        description: 'Approximate friction in seconds per ground metre, or NaN.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One where isotropic friction is usable.'
      },
      {
        name: 'directionalCosts',
        type: 'GraphDataView<"float32">',
        description: 'Eight outgoing costs in seconds per move. Blocked moves are Infinity.'
      },
      {
        name: 'impassableMask',
        type: 'GraphDataView<"uint32">',
        description: 'One for a physical barrier or unusable input.'
      },
      {
        name: 'status',
        type: 'GPUInvalidStatusPort & GPUApproximationStatusPort',
        description: 'Optional one-row invalidCount and approximation words.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUTerrainTraversabilityCost, getGPUTerrainTraversabilityCostParameterValues,
  GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-terrain';

const settings = {profile: 'pedestrian', classMultipliers: [1, 2, null]} as const;
const parameters = new GPUParameterBuffer(device, {
  id: 'traversability-settings', format: 'float32',
  length: GPU_TERRAIN_TRAVERSABILITY_COST_PARAMETER_LENGTH,
  values: getGPUTerrainTraversabilityCostParameterValues(settings, grid)
});

// elevation and surfaceClasses are co-registered bands. Outputs are views on graph.
graph.add(new GPUTerrainTraversabilityCost({
  grid, elevation, surfaceClasses, parameters: parameters.importToGraph(graph),
  output: {isotropicCost, validity, directionalCosts, impassableMask}
}));`,
    preview: {
      kind: 'terrain',
      seed: 319,
      caption: 'Agent profiles change friction and barriers on a synthetic slope.'
    },
    related: ['cost-distance', 'walking-cost', 'terrain-ruggedness'],
    reference: TERRAIN_OPERATORS,
    maturity: 'experimental'
  },
  {
    id: 'cost-distance-path',
    symbol: 'GPUCostDistancePath',
    kind: 'class',
    importPath: RASTER,
    title: 'Least-cost path',
    summary:
      'Traces the least-cost path from a target cell back to its source by following cost-distance back-links.',
    explanation:
      'Best after `GPUCostDistance` to pull out one route: a corridor, a pipeline or an evacuation path. The target is a per-frame value, so you can move it without recompiling.',
    dataTypes: {input: ['raster'], output: ['lines']},
    useCases: ['route'],
    domains: ['ecology', 'transport'],
    params: [
      gridParameter,
      {
        name: 'backLinks',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Back-link raster from GPUCostDistance.'
      },
      {
        name: 'target',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'One-row target cell index (row * width + column).'
      },
      {
        name: 'output',
        type: 'GPUCostDistancePathOutput',
        required: true,
        description: 'Compact path output with optional status.'
      }
    ],
    outputs: [
      {
        name: 'path',
        type: 'GPUCompactOutput',
        description: 'Cell indices from target to source, with a count.'
      },
      {
        name: 'status',
        type: 'GPUCostDistancePathStatus',
        description: 'Optional one-row status words.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUCostDistancePath} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'path'});

// backLinks: GPUCostDistance output; target: one uint32 row, e.g. an imported GPUParameterBuffer
graph.add(new GPUCostDistancePath({
  grid, backLinks, target,
  output: {path}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'shortest-path', seed: 317, caption: 'The route follows the cheapest valley.'},
    related: ['cost-distance', 'distance-field'],
    lensScenario: 'gpu-raster.cost-distance-path',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'raster-travel-time',
    symbol: 'GPURasterTravelTime',
    kind: 'class',
    importPath: RASTER,
    title: 'Raster travel time',
    summary:
      'Estimates the earliest arrival at each raster cell from seeds across a speed or slowness field.',
    explanation:
      'Use this for arrival fronts in a medium with direction-independent speed. The Eikonal solver approximates continuous travel across the grid. The live example shows how fronts bend at a boundary between two media.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['measure', 'simulate'],
    domains: ['transport', 'ecology'],
    params: [
      gridParameter,
      {
        name: 'medium',
        type: 'GPURasterBand',
        required: true,
        description: 'Calibrated speed or slowness band. Invalid or nonpositive cells are barriers.'
      },
      {
        name: 'mediumKind',
        type: "'speed' | 'slowness'",
        default: 'speed',
        description: 'Distance per time (speed) or time per distance (slowness).'
      },
      {
        name: 'seedMask',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'One word per cell. Nonzero usable cells start at time zero.'
      },
      {
        ...parametersParameter,
        description: 'Grid spacing and tolerance from getGPURasterTravelTimeParameterValues.'
      },
      {
        name: 'cellSizeMode',
        type: 'GPURasterCellSizeMode',
        default: 'uniform',
        description: 'Uniform grid spacing, or row-wise ground spacing in meters.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '128',
        description: 'Maximum full sweeps, from 0 to 1024.'
      },
      {
        name: 'output',
        type: 'GPURasterTravelTimeOutput',
        required: true,
        description: 'Caller-owned travel times, validity and status views.'
      }
    ],
    outputs: [
      {
        name: 'travelTimes',
        type: 'GraphDataView<"float32">',
        description: 'Time from the earliest seed. NaN at barriers and unreached cells.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: '1 for finite travel times, including tentative times.'
      },
      {
        name: 'status.converged',
        type: 'GraphDataView<"uint32">',
        description: '1 after a sweep with no new cells and no decrease above tolerance.'
      },
      {
        name: 'status.iterationLimitReached',
        type: 'GraphDataView<"uint32">',
        description: '1 when the sweep budget runs out before convergence.'
      },
      {
        name: 'status.iterationCount',
        type: 'GraphDataView<"uint32">',
        description: 'Optional count of full sweeps, including the convergence check.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURasterTravelTime, getGPURasterTravelTimeParameterValues, GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH}
  from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'travel-time'});
const parameters = new GPUParameterBuffer(device, {
  id: 'travel-parameters', format: 'float32', length: GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH,
  values: getGPURasterTravelTimeParameterValues({}, grid)
});

// medium: speed band; seedMask and the output fields: caller-owned graph views
graph.add(new GPURasterTravelTime({
  grid, medium, seedMask, parameters: parameters.importToGraph(graph),
  output: {travelTimes, validity, status: {converged, iterationLimitReached}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'isochrones', caption: 'Arrival bands bend where the medium changes.'},
    related: ['cost-distance', 'distance-field', 'walking-cost'],
    reference: RASTER_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'crowd-simulation',
    symbol: 'GPUCrowdSimulation',
    kind: 'class',
    importPath: RASTER,
    title: 'Crowd simulation',
    summary: 'Simulates pedestrians moving toward goals through a passability raster.',
    explanation:
      'A shared navigation field steers pedestrians, and local density and repulsion affect their speed. In the synthetic doorway, the halos show where agents are still clustered. Flat fields can stall agents, and local repulsion can leave overlaps.',
    dataTypes: {input: ['raster', 'points', 'table'], output: ['points', 'raster', 'table']},
    useCases: ['simulate'],
    domains: ['urban', 'transport'],
    params: [
      {...gridParameter, description: 'Planar axis-aligned grid with square cells.'},
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Initial planar position per agent.'
      },
      {
        name: 'velocities',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Initial velocity per agent in native units per second.'
      },
      {
        name: 'goals',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'Planar goal per agent.'
      },
      {
        name: 'navigation',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Nonnegative cost or travel time. Agents steer downhill.'
      },
      {
        name: 'passability',
        type: 'GPURasterBufferBand<"uint32">',
        required: true,
        description: 'Nonzero for open cells. Invalid cells are closed.'
      },
      {
        ...parametersParameter,
        description: 'Eleven packed floats for grid affine and walking controls.'
      },
      {
        name: 'maximumSteps',
        type: 'number',
        required: true,
        description: 'Time step budget from zero to 16.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        description: 'Final planar positions in input row order.'
      },
      {
        name: 'velocities',
        type: 'GraphDataView<"float32x2">',
        description: 'Final velocities in input row order.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One for a valid agent row.'
      },
      {
        name: 'arrived',
        type: 'GraphDataView<"uint32">',
        description: 'One for an agent that reached its goal.'
      },
      {
        name: 'arrivalCount',
        type: 'GraphDataView<"uint32">',
        description: 'One scalar counting all arrivals.'
      },
      {
        name: 'density',
        type: 'GPUCrowdSimulationOutput["density"]',
        description: 'Live-agent density and validity in affine cell order.'
      },
      {
        name: 'status',
        type: 'GPUCrowdSimulationStatus',
        description: 'Executed steps, validity, remaining agents and force budget flags.'
      }
    ],
    example: [
      "import type {Device} from '@luma.gl/core';",
      "import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';",
      "import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';",
      `import {GPUCrowdSimulation, getGPUCrowdSimulationParameterValues, GPU_CROWD_SIMULATION_PARAMETER_LENGTH, type GPUCrowdSimulationProps} from '${RASTER}';`,
      '',
      'declare const device: Device;',
      'declare const graph: GPUCommandGraph;',
      'declare const inputs: Omit<GPUCrowdSimulationProps, "parameters" | "maximumSteps">;',
      '',
      'const parameters = new GPUParameterBuffer(device, {',
      '  id: "crowd-controls", format: "float32", length: GPU_CROWD_SIMULATION_PARAMETER_LENGTH,',
      '  values: getGPUCrowdSimulationParameterValues({timeStep: 1, freeSpeed: Math.abs(inputs.grid.affine[0]) * 0.4}, inputs.grid)',
      '});',
      'graph.add(new GPUCrowdSimulation({...inputs, maximumSteps: 16, parameters: parameters.importToGraph(graph)}));'
    ].join('\n'),
    preview: {kind: 'points', caption: 'Pedestrians converge at a synthetic doorway.', seed: 17},
    related: ['raster-travel-time', 'cost-distance', 'particle-advection'],
    reference: RASTER_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'raster-fire-spread',
    symbol: 'GPURasterFireSpread',
    kind: 'class',
    importPath: RASTER,
    title: 'Raster wildfire spread',
    summary: 'Estimates wildfire arrival times and spread directions from ignition cells.',
    explanation:
      'Supply head-fire rates and directional spread shapes for a static scenario. The live example shows a front crossing a gap in a barrier on a synthetic raster. Arrival times approximate a continuous front, with larger directional errors for narrow ellipses.',
    dataTypes: {input: ['raster'], output: ['raster', 'table']},
    useCases: ['simulate', 'measure'],
    domains: ['ecology'],
    params: [
      {...gridParameter, description: 'Orthogonal affine raster grid.'},
      {
        name: 'headRate',
        type: 'GPURasterBand',
        required: true,
        description: 'Calibrated head-fire spread rate in ground meters per second.'
      },
      {
        name: 'ignitionMask',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'One word per cell. Nonzero passable cells ignite at time zero.'
      },
      {
        name: 'barrierMask',
        type: 'GraphDataView<"uint32">',
        description: 'A nonzero word makes a cell impassable.'
      },
      {
        ...parametersParameter,
        description: 'Packed ground scale, lengthToBreadth and headDirectionRadians.'
      },
      {
        name: 'stencil',
        type: '8 | 16',
        default: '16',
        description: 'Cardinal and diagonal moves, plus knight moves in 16-neighbor mode.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '128',
        description: 'Maximum number of relaxation rounds, from 0 to 1024.'
      },
      {
        name: 'output',
        type: 'GPURasterFireSpreadOutput',
        required: true,
        description: 'Caller-owned arrival times, incoming spread vectors and status views.'
      }
    ],
    outputs: [
      {
        name: 'arrivalTime',
        type: 'GraphDataView<"float32">',
        description: 'Elapsed seconds. Positive infinity at blocked or unreached cells.'
      },
      {
        name: 'spreadDirection',
        type: 'GraphDataView<"float32x2">',
        description: 'Ground-unit column and row vector of the last incoming move.'
      },
      {
        name: 'status.iterationCount',
        type: 'GraphDataView<"uint32">',
        description: 'Rounds executed, including the first unchanged round.'
      },
      {
        name: 'status.converged',
        type: 'GraphDataView<"uint32">',
        description: '1 when arrival times reach a fixed point on the stencil.'
      },
      {
        name: 'status.iterationLimitReached',
        type: 'GraphDataView<"uint32">',
        description: '1 if the budget ends before an unchanged round.'
      },
      {
        name: 'status.approximation',
        type: 'GraphDataView<"uint32">',
        description: 'Optional flag set to 1 because the stencil samples a continuous front.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPURasterFireSpread, getGPURasterFireSpreadParameterValues, GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH}
  from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'wildfire'});
const parameters = new GPUParameterBuffer(device, {
  id: 'fire-parameters', format: 'float32', length: GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH,
  values: getGPURasterFireSpreadParameterValues({lengthToBreadth: 1.5, headDirectionRadians: 0.5}, grid)
});

// headRate is a raster band. Masks, arrivalTime, spreadDirection and status are graph views.
graph.add(new GPURasterFireSpread({
  grid, headRate, ignitionMask, barrierMask, parameters: parameters.importToGraph(graph),
  output: {arrivalTime, spreadDirection, status: {iterationCount, converged, iterationLimitReached}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'isochrones', caption: 'Arrival times across a synthetic barrier with a gap.'},
    related: ['raster-travel-time', 'cost-distance'],
    reference: RASTER_REFERENCE,
    maturity: 'experimental'
  },
  {
    id: 'distance-field',
    symbol: 'GPUDistanceField',
    kind: 'class',
    importPath: RASTER,
    title: 'Distance field',
    summary:
      'Computes Euclidean distance and nearest-seed allocation (Voronoi zones) on a raster from seed points or a mask.',
    explanation:
      'Best for proximity surfaces, buffers-as-rasters and straight-line catchments. `exact` mode is an exact distance transform; `jump-flood` trades exactness for speed.',
    dataTypes: {input: ['points', 'raster'], output: ['raster']},
    useCases: ['measure', 'route'],
    domains: ['urban', 'ecology'],
    params: [
      gridParameter,
      {
        ...parametersParameter,
        description: 'Packed maximumDistance and localOrigin from the packer.'
      },
      {
        name: 'seedPositions',
        type: 'GraphDataView<"float32x2"> | undefined',
        description: 'Seed points in ground coordinates, snapped to cells.'
      },
      {
        name: 'seedIds',
        type: 'GraphDataView<"uint32"> | undefined',
        default: 'row index',
        description: 'Seed id per point.'
      },
      {
        name: 'seedMask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Per-cell seed raster; nonzero cells are seeds.'
      },
      {
        name: 'mode',
        type: 'GPUDistanceFieldMode | undefined',
        description: "'exact' or 'jump-flood'."
      },
      {
        name: 'output',
        type: 'GPUDistanceFieldOutput',
        required: true,
        description: 'Caller-owned output views.'
      }
    ],
    outputs: [
      {
        name: 'distances',
        type: 'GraphDataView<"float32">',
        description: 'Ground distance to the nearest seed; Infinity if none.'
      },
      {
        name: 'allocation',
        type: 'GraphDataView<"uint32">',
        description: 'Id of the nearest seed (Voronoi zones).'
      },
      {
        name: 'nearestCells',
        type: 'GraphDataView<"uint32">',
        description: 'Cell index of the nearest seed.'
      },
      {
        name: 'withinDistance',
        type: 'GraphDataView<"uint32">',
        description: '1 when a seed lies within maximumDistance.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUDistanceField, getGPUDistanceFieldParameterValues} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'distance'});
const parameters = new GPUParameterBuffer(device, {id: 'df-parameters', format: 'float32', length: 8});

// seedPositions: float32x2 view of stations in ground coordinates
graph.add(new GPUDistanceField({
  grid, parameters: parameters.importToGraph(graph), seedPositions, seedCount,
  output: {distances, allocation, withinDistance}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUDistanceFieldParameterValues({maximumDistance: 500}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'cells',
      seed: 318,
      caption: 'Voronoi zones and distance rings from seed points.'
    },
    related: ['cost-distance', 'isolines', 'isobands'],
    lensScenario: 'gpu-raster.distance-field',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'isolines',
    symbol: 'GPUIsolines',
    kind: 'class',
    importPath: RASTER,
    title: 'Isolines',
    summary:
      'Extracts marching-squares contour lines of a raster at several levels, as segments and stitched polylines.',
    explanation:
      'Best for elevation contours, isochrone edges or any threshold line on a surface. Levels and grid placement are per-frame buffer writes, so sliding a level never recompiles.',
    dataTypes: {input: ['raster', 'terrain'], output: ['lines']},
    useCases: ['transform', 'classify'],
    domains: ['cartography', 'hydrology'],
    params: [
      gridParameter,
      valuesParameter,
      {
        name: 'levels',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Level values; the first levelCount rows are active.'
      },
      {
        ...parametersParameter,
        description: 'Packed level count, grid affine and optional local origin.'
      },
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero-is-valid mask over the raster.'
      },
      {
        name: 'noDataValue',
        type: 'number | undefined',
        description: 'Finite sentinel treated as nodata.'
      },
      {
        name: 'output',
        type: 'GPUIsolinesOutput',
        required: true,
        description: 'Segments, optional polylines and status.'
      }
    ],
    outputs: [
      {
        name: 'segments',
        type: 'GraphDataView<"float32x4">',
        description: 'Segment endpoints (x0, y0, x1, y1), ordered by level.'
      },
      {
        name: 'segmentLevels',
        type: 'GraphDataView<"uint32">',
        description: 'Level index of each segment.'
      },
      {
        name: 'polylines',
        type: 'GPUIsolinesPolylineOutput',
        description: 'Optional stitched vertices, offsets, levels and closed flags.'
      },
      {
        name: 'status.overflow',
        type: 'GraphDataView<"uint32">',
        description: '1 when the segment capacity was exceeded.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUIsolines, getGPUIsolinesParameterValues, GPU_ISOLINES_PARAMETER_LENGTH} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'isolines'});
const parameters = new GPUParameterBuffer(device, {id: 'iso-parameters', format: 'float32', length: GPU_ISOLINES_PARAMETER_LENGTH});

// grid: raster metadata with the affine of the native rows
// values: row-major float32; levels: float32 view holding e.g. [100, 200, 300]
graph.add(new GPUIsolines({
  grid, values, levels, parameters: parameters.importToGraph(graph),
  output: {segments, segmentLevels, status: {count, overflow}}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUIsolinesParameterValues({levelCount: 3}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'contours',
      seed: 319,
      caption: 'Contour lines at fixed levels over a surface.'
    },
    related: ['isobands', 'isoband-rings', 'cost-distance'],
    lensScenario: 'gpu-raster.isolines',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'isobands',
    symbol: 'GPUIsobands',
    kind: 'class',
    importPath: RASTER,
    title: 'Isobands',
    summary:
      'Builds filled contour bands of a float32 raster as triangles, with band classes per sample and boundary edges.',
    explanation:
      'Best for filled contour maps and isochrone polygons. Breaks are a per-frame buffer; each triangle carries its band index, ready to draw with a color ramp.',
    dataTypes: {input: ['raster', 'terrain'], output: ['polygons']},
    useCases: ['classify', 'transform'],
    domains: ['cartography', 'transport'],
    params: [
      gridParameter,
      valuesParameter,
      {
        name: 'breaks',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Ascending break values.'
      },
      {...parametersParameter, description: 'Packed break count, band window and grid affine.'},
      {
        name: 'mask',
        type: 'GraphDataView<"uint32"> | undefined',
        description: 'Nonzero-is-valid mask over the raster.'
      },
      {
        name: 'noDataValue',
        type: 'number | undefined',
        description: 'Finite sentinel treated as nodata.'
      },
      {
        name: 'output',
        type: 'GPUIsobandsOutput',
        required: true,
        description: 'Pick any of classes, triangles and edges.'
      }
    ],
    outputs: [
      {
        name: 'bandClasses',
        type: 'GraphDataView<"uint32">',
        description: 'Band class per sample; 0xffffffff for nodata.'
      },
      {
        name: 'triangles',
        type: 'GraphDataView<"float32x2">',
        description: 'Triangle vertices, three rows per triangle.'
      },
      {
        name: 'triangleBands',
        type: 'GraphDataView<"uint32">',
        description: 'Band index per triangle.'
      },
      {
        name: 'edges',
        type: 'GraphDataView<"float32x4">',
        description: 'Counter-clockwise band boundary edges.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUIsobands, getGPUIsobandsParameterValues, GPU_ISOBANDS_PARAMETER_LENGTH} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'isobands'});
const parameters = new GPUParameterBuffer(device, {id: 'band-parameters', format: 'float32', length: GPU_ISOBANDS_PARAMETER_LENGTH});

// breaks: float32 view such as [0, 5, 10, 20] minutes of travel time
// grid carries the native raster affine
graph.add(new GPUIsobands({
  grid, values, breaks, parameters: parameters.importToGraph(graph),
  output: {triangles, triangleBands, status: {count, overflow}}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUIsobandsParameterValues({breakCount: 4}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'contours', seed: 320, caption: 'Filled bands between breaks, one color each.'},
    related: ['isoband-rings', 'isolines', 'cost-distance'],
    lensScenario: 'gpu-raster.isobands',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'isoband-rings',
    symbol: 'GPUIsobandRings',
    kind: 'class',
    importPath: RASTER,
    title: 'Isoband polygon rings',
    summary:
      'Assembles every isoband into closed polygon rings, shells and holes, in GeoArrow layout.',
    explanation:
      'Best when you need vector polygons, not triangles: export, overlay or style by band. Boundary edges are chained into band-pure rings and holes attach to shells of their own band.',
    dataTypes: {input: ['raster', 'terrain'], output: ['polygons']},
    useCases: ['transform', 'classify'],
    domains: ['cartography'],
    params: [
      gridParameter,
      valuesParameter,
      {
        name: 'breaks',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Ascending break values.'
      },
      {...parametersParameter, description: 'Packed break count, band window and grid affine.'},
      {
        name: 'edgeCapacity',
        type: 'number',
        required: true,
        description: 'Capacity of the intermediate boundary edge list.'
      },
      {
        name: 'vertexTolerance',
        type: 'number | undefined',
        description: 'Vertex matching distance in world units.'
      },
      {
        name: 'splitTouchingRings',
        type: 'boolean | undefined',
        description: 'Split rings that touch themselves at a vertex.'
      },
      {
        name: 'output',
        type: 'GPUIsobandRingsOutput',
        required: true,
        description: 'Ring offsets, positions and status views.'
      }
    ],
    outputs: [
      {
        name: 'ringOffsets',
        type: 'GraphDataView<"uint32">',
        description: 'CSR offsets of each ring into positions.'
      },
      {name: 'positions', type: 'GraphDataView<"float32x2">', description: 'Ring vertices.'},
      {
        name: 'ringIsHole',
        type: 'GraphDataView<"uint32">',
        description: 'Optional: 1 for hole rings.'
      },
      {
        name: 'status',
        type: 'GPUCardinalityPort & GPUOverflowStatusPort & GPUIsobandRingsStatus',
        description: 'Ring count; check final overflow and intermediate edgeOverflow before use.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUIsobandRings, getGPUIsobandsParameterValues, GPU_ISOBANDS_PARAMETER_LENGTH} from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'rings'});
const parameters = new GPUParameterBuffer(device, {id: 'ring-parameters', format: 'float32', length: GPU_ISOBANDS_PARAMETER_LENGTH});

// status holds one-row scalars: ring count, overflow and edge overflow
// grid carries the native raster affine
graph.add(new GPUIsobandRings({
  grid, values, breaks, parameters: parameters.importToGraph(graph),
  edgeCapacity: 100000,
  output: {ringOffsets, positions, ringIsHole, status: {count, overflow, edgeOverflow}}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUIsobandsParameterValues({breakCount: 4}, grid));
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'polygons',
      seed: 321,
      caption: 'Nested shells and holes, one ring set per band.'
    },
    related: ['isobands', 'isolines'],
    lensScenario: 'gpu-raster.isoband-rings',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'streamlines',
    symbol: 'GPUStreamlines',
    kind: 'class',
    importPath: RASTER,
    title: 'Evenly spaced streamlines',
    summary:
      'Draws evenly spaced streamlines through a 2D vector field, independent of GPU thread order.',
    explanation:
      'Shows wind, currents or flow direction as a clean line map. Jobard-Lefer seeding prunes crowded lines, so the same field always gives the same lines.',
    dataTypes: {input: ['raster'], output: ['lines']},
    useCases: ['simulate', 'classify'],
    domains: ['cartography', 'hydrology'],
    params: [
      velocitiesParameter,
      {
        ...fieldWidthParameter,
        description: 'Vector field width in cells; fieldHeight is the height.'
      },
      {
        name: 'gridWidth',
        type: 'number',
        required: true,
        description: 'Output grid width; gridHeight is the height.'
      },
      {
        name: 'seedColumns',
        type: 'number',
        required: true,
        description: 'Seed lattice columns; seedRows is the row count.'
      },
      {
        name: 'stepsPerDirection',
        type: 'number',
        required: true,
        description: 'Integration steps each way from a seed.'
      },
      {
        name: 'parameters',
        type: 'GraphDataView<"float32">',
        required: true,
        description: 'Extents and step length from getGPUStreamlinesParameterValues.'
      },
      {
        name: 'uint32Parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Per-frame counts from getGPUStreamlinesUint32ParameterValues.'
      },
      {
        name: 'output',
        type: 'GPUStreamlinesOutput',
        required: true,
        description: 'Caller-owned line and position views.'
      }
    ],
    moreRequired: ['fieldHeight', 'gridHeight', 'seedRows'],
    outputs: [
      {
        name: 'lines',
        type: 'GPUCompactOutput',
        description: 'Seed index of each published line, with a count.'
      },
      {
        name: 'lineOffsets',
        type: 'GraphDataView<"uint32">',
        description: 'CSR offsets of each line into positions.'
      },
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2">',
        description: 'Polyline points, backward end to forward end.'
      },
      {
        name: 'positionCount',
        type: 'GraphDataView<"uint32">',
        description: 'One-row count of published positions.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUStreamlines, getGPUStreamlinesParameterValues, getGPUStreamlinesUint32ParameterValues}
  from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'streamlines'});
// parameters and uint32Parameters: GPUParameterBuffer views imported into graph
graph.add(new GPUStreamlines({
  velocities, fieldWidth: 128, fieldHeight: 128, gridWidth: 256, gridHeight: 256,
  seedColumns: 32, seedRows: 32, stepsPerDirection: 64,
  parameters, uint32Parameters,
  output: {lines, lineOffsets, positions, positionCount}
}));
const compiled = await graph.compileAsync();
// then write both packers with fieldPlacement, gridPlacement and stepLength, and encode
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {kind: 'flows', seed: 322, caption: 'Evenly spaced lines follow the vector field.'},
    related: ['line-integral-convolution', 'particle-advection', 'terrain-flow-field'],
    lensScenario: 'gpu-raster.streamlines',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'line-integral-convolution',
    symbol: 'GPULineIntegralConvolution',
    kind: 'class',
    importPath: RASTER,
    title: 'Line integral convolution',
    summary:
      'Renders a texture that smears white noise along the streamlines of a vector field, optionally animated.',
    explanation:
      'Shows the whole field at once, down to eddies and saddles. Each pixel averages noise along its streamline for `stepCount` steps each way (Cabral and Leedom 1993); advance the phase each frame to animate.',
    dataTypes: {input: ['raster'], output: ['raster']},
    useCases: ['simulate', 'classify'],
    domains: ['cartography', 'hydrology'],
    params: [
      velocitiesParameter,
      fieldWidthParameter,
      fieldHeightParameter,
      gridParameter,
      {
        name: 'stepCount',
        type: 'number | undefined',
        description: 'Streamline steps in each direction, at most 256.'
      },
      {
        ...parametersParameter,
        description: 'Output grid affine and float32 settings from the LIC packer.'
      },
      {
        name: 'uint32Parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Uint32 settings from the LIC packer.'
      },
      {
        name: 'output',
        type: 'GPULineIntegralConvolutionOutput',
        required: true,
        description: 'Values, optional speeds and texture.'
      }
    ],
    outputs: [
      {
        name: 'values',
        type: 'GraphDataView<"float32">',
        description: 'LIC value in [0, 1] per pixel; NaN outside the field.'
      },
      {
        name: 'speeds',
        type: 'GraphDataView<"float32">',
        description: 'Optional field speed per pixel, for color.'
      },
      {
        name: 'texture',
        type: 'GraphTextureView<"r32float">',
        description: 'Optional r32float texture copy of values.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineIntegralConvolution, getGPULineIntegralConvolutionParameterValues}
  from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'lic'});

// parameters and uint32Parameters: GPUParameterBuffer views imported into graph
graph.add(new GPULineIntegralConvolution({
  velocities, fieldWidth: 128, fieldHeight: 128, grid: outputGrid,
  stepCount: 24, parameters, uint32Parameters,
  output: {values, speeds}
}));
const compiled = await graph.compileAsync();
// Pack the signed source field placement and output grid affine; advance phase per frame.
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'flows',
      seed: 323,
      caption: 'Noise stretched along the flow reveals its structure.'
    },
    related: ['streamlines', 'particle-advection', 'terrain-flow-field'],
    lensScenario: 'gpu-raster.line-integral-convolution',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  },
  {
    id: 'flow-pathlines',
    symbol: 'GPUFlowPathlines',
    kind: 'class',
    importPath: RASTER,
    title: 'Pathlines, streaklines and ribbons',
    summary: 'Traces seeded trajectories through time-varying raster velocities.',
    explanation:
      'A pathline follows one particle while a streakline joins the positions of successive releases at one time. A ribbon follows a pair of seeds and measures the width and twist between their tracks.',
    interpretation: {
      summary:
        'Compare the history of a single release with the shape formed by repeated releases at the observation time.',
      cautions: [
        {
          text: 'Integration is forward on a planar grid. Each sampled spatial stencil needs valid velocity data.'
        },
        {
          text: 'A coarse step can skip an exit or a no-data gap between samples. Unfinished streakline releases leave gaps.'
        }
      ]
    },
    dataTypes: {input: ['raster', 'terrain', 'points'], output: ['trajectories', 'lines', 'table']},
    useCases: ['simulate'],
    domains: ['hydrology', 'cartography'],
    params: [
      {...gridParameter, description: 'Shared planar area-pixel grid and affine.'},
      {
        name: 'velocityX',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'X velocity, in snapshot order then raster row order.'
      },
      {
        name: 'velocityY',
        type: 'GPURasterBufferBand<"float32">',
        required: true,
        description: 'Y velocity with the same layout and grid.'
      },
      {
        name: 'seeds',
        type: 'GraphDataView<"float32x2">',
        required: true,
        description: 'One XY position per seed, in the declared planar frame.'
      },
      {
        name: 'mode',
        type: 'GPUFlowPathlinesMode',
        required: true,
        description: 'Pathline, common-time streakline or paired planar ribbon.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        required: true,
        description: 'Maximum accepted midpoint advances per trace, from 0 to 2,048.'
      },
      {
        ...parametersParameter,
        description: 'Start, end, step, release end and the packed snapshot times.'
      },
      {
        name: 'releaseCount',
        type: 'number | undefined',
        description: 'Number of distinct release times per streakline, from 2 to 2,048.'
      }
    ],
    moreRequired: ['temporalContext', 'snapshotCount', 'output'],
    outputs: [
      {
        name: 'positions',
        type: 'GraphDataView<"float32x2"> | GraphDataView<"float32x4">',
        description: 'Seed-major XY vertices, with both edges packed in ribbon mode.'
      },
      {
        name: 'times',
        type: 'GraphDataView<"float32x2">',
        description: 'Sample time and release time per vertex, in relative ticks.'
      },
      {
        name: 'validity',
        type: 'GraphDataView<"uint32">',
        description: 'One for a published vertex and zero for an unused slot or gap.'
      },
      {
        name: 'traceDiagnostics',
        type: 'GraphDataView<"uint32x4">',
        description: 'Termination, iteration count, limit reached and convergence per trace.'
      },
      {
        name: 'lastAcceptedState',
        type: 'GraphDataView<"float32x4">',
        description: 'Streakline XY, last accepted time and release time, even before a gap.'
      },
      {
        name: 'ribbonGeometry',
        type: 'GraphDataView<"float32x2">',
        description: 'Ribbon width and signed planar twist in radians per vertex.'
      },
      {
        name: 'status',
        type: 'Required<Pick<GPUApproximationStatusPort, "approximation">>',
        description: 'The scalar approximation flag identifies a valid fixed-step timing plan.'
      }
    ],
    example: `import {GPUFlowPathlines, getGPUFlowPathlinesParameterValues}
  from '@luma-contributors/analysis/raster-analysis';

const snapshotTimes = [0, 1, 3];
const maximumIterations = 64;
// timing is a caller-owned float32 GPUParameterBuffer with 4 + snapshotTimes.length rows.
timing.write(getGPUFlowPathlinesParameterValues({
  snapshotTimes, startTime: 0, endTime: 3, timeStep: 0.1
}));

// Allocate maximumIterations + 1 vertex rows per seed and one diagnostic row per seed.
graph.add(new GPUFlowPathlines({
  mode: 'pathline', grid, velocityX, velocityY, seeds, maximumIterations,
  temporalContext: {axis: {kind: 'irregular'}, encoding: 'float32-relative', epoch: 0n, unit: 'second'},
  snapshotCount: snapshotTimes.length,
  parameters: timing.importToGraph(graph),
  output: {positions, times, validity, traceDiagnostics, status: {approximation}}
}));`,
    preview: {
      kind: 'trajectories',
      seed: 325,
      caption: 'Particles trace paths through a synthetic time-varying vortex.'
    },
    related: ['particle-advection', 'streamlines', 'lagrangian-flow-map'],
    reference: 'api/gpu-raster/flow-map-and-particle-diagnostics',
    maturity: 'experimental'
  },
  {
    id: 'particle-advection',
    symbol: 'GPUParticleAdvection',
    kind: 'class',
    importPath: RASTER,
    title: 'Particle advection',
    summary:
      'Moves particles through a 2D vector field one frame per encoding, with exact, replayable randomness.',
    explanation:
      'Best for animated wind, current or flow maps. Respawns are counter-based, so the same parameters replay the same frames.',
    dataTypes: {input: ['raster'], output: ['points', 'trajectories']},
    useCases: ['simulate'],
    domains: ['hydrology', 'cartography'],
    params: [
      velocitiesParameter,
      fieldWidthParameter,
      fieldHeightParameter,
      {...parametersParameter, description: 'Float32 settings: extent, time step, drop rate.'},
      {
        name: 'uint32Parameters',
        type: 'GraphDataView<"uint32">',
        required: true,
        description: 'Seed, frame, maximum age and reset flag.'
      },
      {
        name: 'state',
        type: '{ positions: GraphDataView<"float32x2">; ages: GraphDataView<"uint32">; generations: GraphDataView<"uint32"> }',
        required: true,
        description: 'Particle state, updated in place.'
      },
      {
        name: 'output',
        type: 'GPUParticleAdvectionOutput | undefined',
        description: 'Optional previous positions, speeds and trails.'
      }
    ],
    outputs: [
      {
        name: 'previousPositions',
        type: 'GraphDataView<"float32x2">',
        description: "Optional position before this frame's step."
      },
      {
        name: 'speeds',
        type: 'GraphDataView<"float32">',
        description: 'Optional speed at the new position, for color.'
      },
      {
        name: 'trails',
        type: 'GPUParticleAdvectionTrails',
        description: 'Optional trail ring buffer.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParticleAdvection, getGPUParticleAdvectionParameterValues, getGPUParticleAdvectionUint32ParameterValues}
  from '@luma-contributors/analysis/raster-analysis';

const graph = new GPUCommandGraph(device, {id: 'particles'});

// state: positions, ages, generations views with one row per particle
graph.add(new GPUParticleAdvection({
  velocities, fieldWidth: 128, fieldHeight: 128,
  parameters, uint32Parameters, state,
  output: {previousPositions, speeds}
}));
const compiled = await graph.compileAsync();
// each frame: write {fieldPlacement, timeStep, dropRate} and {seed, frame, maximumAge}, then encode
compiled.encode(device.commandEncoder, {parameters: undefined});
device.submit();`,
    preview: {
      kind: 'trajectories',
      seed: 324,
      caption: 'Particles drift along the field and respawn.'
    },
    related: ['terrain-flow-field', 'streamlines', 'line-integral-convolution'],
    lensScenario: 'gpu-raster.particle-advection',
    reference: RASTER_REFERENCE,
    maturity: 'stable'
  }
];
