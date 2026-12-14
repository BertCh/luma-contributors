// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {clusterPoints} from './points-clusters';
import {comparePointSets, pointDensity} from './points-distribution';
import {checkInterpolation, interpolatePoints} from './points-interpolation';
import type {ProcessingTool, ToolField} from './types';

function resolution(defaultValue: number, maximum = 96): ToolField {
  return {
    key: 'resolution',
    label: 'Cells along longest side',
    type: 'number',
    min: 4,
    max: maximum,
    step: 1,
    default: defaultValue,
    hint: 'The grid fits the selected locations in longitude and latitude.'
  };
}

const weight: ToolField = {
  key: 'weight',
  label: 'Weight to sum',
  type: 'numeric',
  optional: true,
  hint: 'Leave blank to count each location.'
};
const time: ToolField = {key: 'time', type: 'date', label: 'Date or numeric time'};
const criterion: ToolField = {
  key: 'criterion',
  label: 'Neighboring cells',
  type: 'select',
  options: [
    {value: 'queen', label: 'Edges and corners'},
    {value: 'rook', label: 'Edges only'}
  ]
};
const interpolation: ToolField[] = [
  {key: 'field', label: 'Observation', type: 'numeric'},
  resolution(48),
  {key: 'radius', label: 'Search radius (km)', type: 'number', min: 0.02, max: 20016, default: 75},
  {
    key: 'minimum',
    label: 'Minimum neighbors',
    type: 'number',
    min: 1,
    max: 16,
    step: 1,
    default: 3,
    hint: 'Exact hits bypass this minimum.'
  }
];
const clustering: ToolField[] = [
  {
    key: 'radius',
    label: 'Cluster radius (km)',
    type: 'number',
    default: 10,
    min: 0.0001,
    max: 20016
  },
  {
    key: 'minimum',
    label: 'Minimum points including self',
    type: 'number',
    min: 1,
    max: 100000,
    step: 1,
    default: 5
  }
];
const manual = {key: 'manual', value: true};

export const pointTools: ProcessingTool[] = [
  {
    id: 'density-surface',
    name: 'Kernel density',
    group: 'Point patterns',
    engine: 'CPU',
    kinds: ['point'],
    question: 'Where are events concentrated?',
    description:
      'Smooth point counts or nonnegative weights with a Gaussian kernel. Regional approximation with great-circle distances and no edge correction.',
    output: 'Intensity per km² on a regular grid.',
    contributors: ['GPUKernelDensity'],
    templates: ['density-surface'],
    fields: [
      weight,
      {
        key: 'bandwidth',
        label: 'Bandwidth (km)',
        type: 'number',
        default: 25,
        min: 0.001,
        max: 20016
      },
      resolution(40)
    ],
    run: pointDensity
  },
  {
    id: 'dbscan',
    name: 'DBSCAN clusters',
    group: 'Point patterns',
    engine: 'CPU',
    kinds: ['point'],
    question: 'Which observations form distinct groups?',
    description:
      'Connect dense groups by great-circle distance. Shared border points join the first reachable cluster. The CPU engine allows up to one million directed neighbor links.',
    output: 'One point per location with cluster ID, size and core, border or noise label.',
    contributors: ['GPUDBSCAN'],
    templates: ['clusters-and-footprints'],
    fields: clustering,
    run: run => clusterPoints(run, false)
  },
  {
    id: 'cluster-footprints',
    name: 'Cluster footprints',
    group: 'Point patterns',
    engine: 'CPU',
    kinds: ['point'],
    question: 'How much area does each cluster cover?',
    description:
      'Outline DBSCAN groups with a convex hull in longitude and latitude. Collinear and date-line groups appear only in the summary table.',
    output: 'Polygons with member counts, spherical area and perimeter.',
    contributors: ['addClusterAndOutlineRecipe', 'GPUDBSCAN'],
    templates: ['clusters-and-footprints'],
    fields: clustering,
    run: run => clusterPoints(run, true)
  },
  {
    id: 'hot-spot-map',
    name: 'Point hot spots',
    group: 'Point patterns',
    engine: 'CPU',
    kinds: ['point'],
    question: 'Where are unusually high and low concentrations?',
    description:
      'Compute Getis–Ord Gi* across the observed extent, including empty cells. Each cell uses itself and its touching neighbors. Check sensitivity to grid size and study extent.',
    output:
      'Counts, z-scores, two-sided normal p-values and Benjamini–Hochberg adjusted confidence.',
    contributors: ['addHotSpotAnalysisRecipe'],
    templates: ['hot-spot-map'],
    fields: [weight, resolution(20), criterion],
    run: async run => (await import('./points-hotspots')).analyzePointHotspots(run)
  },
  {
    id: 'emerging-hot-spots',
    name: 'Emerging hot spots',
    group: 'Point patterns',
    engine: 'CPU',
    kinds: ['point'],
    question: 'Which hot and cold spots persist, intensify or fade?',
    description:
      'Compare counts in equal time slices over ever-occupied cells. Gi* uses touching neighbors and self. The CPU standardizes scores and applies Benjamini–Hochberg correction separately for each slice. WebGPU uses the whole space-time cube for both. Consecutive patterns use testable slices and require a testable final slice. Trend tests need eight valid slices and assume temporal independence.',
    output: 'Hot minus cold periods, pattern class, Mann–Kendall trend and period totals.',
    contributors: ['GPUEmergingHotSpots', 'addSpaceTimeHotSpotsRecipe'],
    templates: ['emerging-hot-spots'],
    fields: [
      time,
      {key: 'periods', type: 'number', label: 'Time slices', min: 8, max: 36, default: 12, step: 1},
      resolution(16, 48),
      criterion
    ],
    run: async run => (await import('./points-hotspots')).emergingHotspots(run)
  },
  {
    id: 'period-comparison',
    name: 'Compare point periods',
    group: 'Point patterns',
    engine: 'CPU',
    kinds: ['point'],
    question: 'What changed between two sets of observations?',
    description:
      'Compare equal time halves or use all rows of another point layer for the later period. Match field units and reporting effort. Missing values are excluded.',
    output: 'Aligned grid with totals, differences, percent change and coverage.',
    contributors: ['addPeriodComparisonRecipe'],
    templates: ['period-comparison'],
    fields: [
      {
        key: 'source',
        label: 'Compare',
        type: 'select',
        options: [
          {value: 'time', label: 'Two halves of the time range'},
          {value: 'layers', label: 'Two layers'}
        ]
      },
      {
        ...time,
        default: 'time',
        optional: true,
        hint: 'Leave blank for the first date field.',
        when: {key: 'source', value: 'time'}
      },
      {
        key: 'target',
        type: 'layer',
        label: 'Later observations',
        kinds: ['point'],
        when: {key: 'source', value: 'layers'}
      },
      {
        key: 'statistic',
        type: 'select',
        label: 'Cell statistic',
        options: [
          {value: 'count', label: 'Count'},
          {value: 'sum', label: 'Sum'},
          {value: 'mean', label: 'Mean'}
        ]
      },
      {key: 'field', label: 'Field for sum or mean', type: 'numeric', optional: true},
      {
        key: 'other',
        label: 'Later field for sum or mean',
        type: 'numeric',
        optional: true,
        from: 'target',
        when: {key: 'source', value: 'layers'}
      },
      resolution(20)
    ],
    validate: ({layer}, values) =>
      values['source'] === 'time' && !values['time'] && !layer.dates.length
        ? 'Choose a numeric time or compare two point layers.'
        : values['statistic'] !== 'count' &&
            (!values['field'] || (values['source'] === 'layers' && !values['other']))
          ? 'Choose a field for each period.'
          : undefined,
    run: comparePointSets
  },
  {
    id: 'idw-surface',
    name: 'Inverse distance weighting',
    group: 'Interpolation',
    engine: 'WebGPU',
    kinds: ['point'],
    question: 'What values are likely between sample locations?',
    description:
      'Estimate from nearby measurements using inverse distance weighting (IDW). Regional float32 coordinates, up to 25,000 samples. Reads two 32-bit values per cell.',
    output:
      'North-up grid with estimates and sample counts. Unsupported cells have null estimates.',
    contributors: ['GPUInverseDistanceWeighting'],
    templates: ['idw-surface'],
    fields: [
      ...interpolation,
      {key: 'power', type: 'number', label: 'Distance power', min: 0, max: 8, default: 2},
      {key: 'fade', label: 'Fade at search radius', type: 'boolean'}
    ],
    validate: checkInterpolation,
    run: run => interpolatePoints(run, false)
  },
  {
    id: 'kriging-with-diagnostics',
    name: 'Ordinary kriging',
    group: 'Interpolation',
    engine: 'WebGPU',
    kinds: ['point'],
    question: 'How uncertain are the predictions between measurements?',
    description:
      'Fit spherical, Gaussian and exponential variograms on up to 512 evenly indexed locations and keep the best pair-weighted fit. Predict with float32 samples and validate every sample. The grid and validation share a worst-case limit of 100 million candidate visits.',
    output:
      'Predictions, variance, standard error and leave-one-out validation with the same variogram.',
    contributors: ['GPUKriging', 'addInterpolationDiagnosticsRecipe'],
    templates: ['kriging-with-diagnostics'],
    fields: [
      ...interpolation,
      {
        key: 'neighbors',
        label: 'Nearest samples',
        type: 'number',
        min: 1,
        max: 16,
        step: 1,
        default: 12
      },
      {key: 'manual', label: 'Supply a variogram', type: 'boolean'},
      {
        key: 'model',
        label: 'Variogram',
        type: 'select',
        when: manual,
        options: [
          {value: 'exponential', label: 'Exponential'},
          {value: 'spherical', label: 'Spherical'},
          {value: 'gaussian', label: 'Gaussian'}
        ]
      },
      {
        key: 'range',
        label: 'Effective range (km)',
        type: 'number',
        default: 50,
        min: 0.02,
        max: 20016,
        when: manual
      },
      {key: 'sill', label: 'Partial sill', type: 'number', default: 1, min: 0, when: manual},
      {key: 'nugget', label: 'Nugget', type: 'number', default: 0.1, min: 0, when: manual}
    ],
    validate: (input, values) =>
      Number(values['minimum']) > Number(values['neighbors'])
        ? 'The minimum exceeds the nearest sample limit.'
        : values['manual'] && !(Number(values['sill']) + Number(values['nugget']) > 0)
          ? 'Use a positive combined sill and nugget.'
          : checkInterpolation(input, values, true),
    run: run => interpolatePoints(run, true)
  }
];
