// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer as DeviceBuffer} from '@luma.gl/core/api';
import {destroyResources, rollbackResources, type OwnedResource} from '../../core/resources';
import {readNumericAttribute, type MapFeature} from '../../map/features';
import {EARTH_CIRCUMFERENCE_METERS, MAX_LATITUDE, type Bounds} from '../../map/projection';
import type {MapDataset} from '../session';
import {acquireSharedDevice} from './gpu/device';
import {publishGridPrecision} from './gpu/gr-1-precision';
import {getPreservedFieldSummary} from './gpu/gv-7-precision';
import {reportProgress} from './motion-progress';
import {gridPolygon} from './raster-grid';
import type {ProcessingTool, ToolField, ToolInput, ToolRun, ToolValues} from './types';
import {preserveVectorSummary} from './vector-common';
import {createWorkflowBudget} from './workflow-model';

const MAXIMUM_POINTS = 250000;
const MAXIMUM_CELLS = 65536;
const HEIGHT_FIELDS = ['heightMeters', 'heightStatus'];

type PreparedReturns = {positions: Float32Array; classifications: Uint32Array};
type ReturnSelection = {
  features: readonly MapFeature[];
  coordinates: number[][];
  bounds: Bounds;
  hasAltitude: boolean;
  issue?: string;
  prepared?: {settings: string; result: PreparedReturns | {issue: string}};
};

// Both tools inspect the same immutable row selection while the user edits cell dimensions.
const extents = new WeakMap<readonly number[], ReturnSelection>();

function inspectReturns({rows, layer}: ToolInput): ReturnSelection {
  const saved = extents.get(rows);
  if (saved?.features === layer.features) return saved;
  const bounds: Bounds = [Infinity, Infinity, -Infinity, -Infinity];
  const coordinates: number[][] = [];
  let hasAltitude = true;
  let issue: string | undefined;
  for (const row of rows) {
    const {geometry} = layer.features[row];
    if (geometry.type !== 'Point') {
      issue = 'Use individual points with one elevation per return.';
      break;
    }
    const [longitude, latitude, altitude] = geometry.coordinates;
    coordinates.push(geometry.coordinates);
    if (!Number.isFinite(altitude)) hasAltitude = false;
    bounds[0] = Math.min(bounds[0], longitude);
    bounds[1] = Math.min(bounds[1], latitude);
    bounds[2] = Math.max(bounds[2], longitude);
    bounds[3] = Math.max(bounds[3], latitude);
  }
  const [west, south, east, north] = bounds;
  if (
    !issue &&
    (north - south > 2 || east - west > 2 || south < -MAX_LATITUDE || north > MAX_LATITUDE)
  )
    issue = 'Select a local area spanning at most 2° in both directions inside Web Mercator.';
  const result = {features: layer.features, coordinates, bounds, hasAltitude, issue};
  extents.set(rows, result);
  return result;
}

function cloudIssue(input: ToolInput) {
  if (input.rows.length > MAXIMUM_POINTS) return 'Filter to at most 250,000 points.';
  const {issue, hasAltitude} = inspectReturns(input);
  if (issue) return issue;
  if (!input.layer.columns.length && !hasAltitude)
    return 'Choose XYZ points or include an elevation field.';
  return undefined;
}

function cloudLayout(input: ToolInput, values: ToolValues) {
  const cellSize = Math.fround(Number(values['meters']));
  if (!(cellSize > 0 && Number.isFinite(cellSize))) throw new Error('Enter a positive cell size.');
  const [west, south, east, north] = inspectReturns(input).bounds;
  const northScale = EARTH_CIRCUMFERENCE_METERS / 360;
  const eastScale = northScale * Math.cos(((north + south) * Math.PI) / 360);
  // Cover both extrema after single-precision conversion. The east and north edges are open.
  const width = Math.floor(Math.fround(Math.fround((east - west) * eastScale) / cellSize)) + 1;
  const height = Math.floor(Math.fround(Math.fround((north - south) * northScale) / cellSize)) + 1;
  if (width * height > MAXIMUM_CELLS)
    throw new Error('Increase the cell size or narrow the area to at most 65,536 cells.');
  const bounds: Bounds = [
    west,
    south,
    west + (width * cellSize) / eastScale,
    south + (height * cellSize) / northScale
  ];
  if (bounds[2] > 180 || bounds[3] > MAX_LATITUDE)
    throw new Error(
      'The grid extends beyond the map edge. Choose a smaller cell or filter the area.'
    );
  return {bounds, eastScale, northScale, grid: {origin: [0, 0] as const, width, height, cellSize}};
}

function prepareReturns(
  {rows, layer}: ToolInput,
  {coordinates, bounds}: ReturnSelection,
  {eastScale, northScale}: Pick<ReturnType<typeof cloudLayout>, 'eastScale' | 'northScale'>,
  {
    elevation,
    classification,
    groundClass,
    metersPerUnit
  }: {
    elevation?: string;
    classification?: string;
    groundClass: number;
    metersPerUnit: number;
  }
): PreparedReturns | {issue: string} {
  const positions = new Float32Array(rows.length * 3);
  const classifications = new Uint32Array(rows.length);
  let grounded = 0;
  for (const [index, row] of rows.entries()) {
    const {properties} = layer.features[row];
    const [longitude, latitude, altitude] = coordinates[index];
    const height =
      (elevation ? readNumericAttribute(properties[elevation]) : altitude) * metersPerUnit;
    const code = classification ? readNumericAttribute(properties[classification]) : groundClass;
    if (!Number.isFinite(Math.fround(height)))
      return {
        issue:
          'Missing or invalid elevation at row ' +
          (row + 1) +
          '. Pick a numeric height field or supply XYZ points.'
      };
    if (!Number.isInteger(code) || code < 0 || code > 255)
      return {issue: 'Expected a classification code from 0 to 255 at row ' + (row + 1) + '.'};
    positions[index * 3] = (longitude - bounds[0]) * eastScale;
    positions[index * 3 + 1] = (latitude - bounds[1]) * northScale;
    positions[index * 3 + 2] = height;
    classifications[index] = code;
    if (code === groundClass) grounded++;
  }
  if (!grounded)
    return {
      issue:
        'No ground returns. Check the classification field and ground class or omit classification for cell minima.'
    };
  return {positions, classifications};
}

export function packReturns(input: ToolInput, values: ToolValues) {
  const issue = cloudIssue(input);
  if (issue) throw new Error(issue);
  const selection = inspectReturns(input);
  const layout = cloudLayout(input, values);
  const elevation = values['elevation'] ? String(values['elevation']) : undefined;
  const classification = values['classification'] ? String(values['classification']) : undefined;
  const groundClass = classification ? Number(values['groundClass']) : 2;
  const units = values['units'] ?? 'meters';
  const settings = JSON.stringify([elevation, classification, groundClass, units]);
  if (selection.prepared?.settings !== settings) {
    const metersPerUnit = units === 'feet' ? 0.3048 : units === 'survey-feet' ? 1200 / 3937 : 1;
    selection.prepared = {
      settings,
      result: prepareReturns(input, selection, layout, {
        elevation,
        classification,
        groundClass,
        metersPerUnit
      })
    };
  }
  const prepared = selection.prepared.result;
  if ('issue' in prepared) throw new Error(prepared.issue);
  return {...prepared, grid: layout.grid, bounds: layout.bounds, groundClass, units};
}

export function getCloudHeightPrecision(layer: ToolInput['layer']) {
  const {summary} = preserveVectorSummary(
    layer,
    {name: layer.name, features: layer.features},
    HEIGHT_FIELDS
  );
  return getPreservedFieldSummary({...layer, summary}, ['heightMeters']);
}

function countCells(band: Iterable<number>) {
  let count = 0;
  for (const value of band) if (Number.isFinite(value)) count++;
  return count;
}

async function readBand(buffer: DeviceBuffer, signal: AbortSignal, integer = false) {
  signal.throwIfAborted();
  const bytes = await buffer.readAsync();
  signal.throwIfAborted();
  return integer
    ? new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)
    : new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
}

async function mapCloud(input: ToolRun, sampleHeights: boolean): Promise<MapDataset> {
  const {layer, rows, signal, values, outputLimits} = input;
  await reportProgress(input, 0.05, 'Checking elevations and local cell size');
  const packed = packReturns(input, values);
  const {grid, bounds, groundClass} = packed;
  const {width, height, cellSize} = grid;
  if (outputLimits) {
    const budget = createWorkflowBudget(outputLimits);
    if (sampleHeights) {
      const maximumFields = layer.keys.length + HEIGHT_FIELDS.length;
      budget.check(rows.length, rows.length * (1 + 2 * maximumFields), () => {
        const selectedFields = new Set(HEIGHT_FIELDS);
        for (const row of rows)
          for (const key of Object.keys(layer.features[row].properties)) selectedFields.add(key);
        return rows.length * (1 + 2 * selectedFields.size);
      });
    } else {
      // Each cell has three elevation bands and one coverage field.
      budget.check(width * height, width * height * (1 + 2 * 4));
    }
  }
  const source =
    layer.name +
    ' · ' +
    rows.length +
    ' returns · local equirectangular grid · ' +
    cellSize +
    ' m · input ' +
    packed.units +
    ' · ' +
    (values['classification'] ? 'ground class ' + groundClass : 'all-return minimum as ground');
  const [{createPointCloudSurfacesSession}, {Buffer}] = await Promise.all([
    import('../../pointcloud'),
    import('@luma.gl/core/api')
  ]);
  signal.throwIfAborted();
  const lease = input.device
    ? {device: input.device, release() {}}
    : await acquireSharedDevice(signal);
  const {device} = lease;
  const owned: OwnedResource[] = [{destroy: () => lease.release()}];
  try {
    await reportProgress(input, 0.25, 'Preparing ' + width + ' × ' + height + ' WebGPU grid');
    const usage = Buffer.STORAGE | Buffer.COPY_DST;
    const positions = device.createBuffer({data: packed.positions, usage});
    owned.push(positions);
    const classifications = device.createBuffer({data: packed.classifications, usage});
    owned.push(classifications);
    const session = await createPointCloudSurfacesSession(device, {
      pointCount: rows.length,
      grid,
      sampleHeights,
      surfaceNoData: sampleHeights ? 'coverage' : 'nan'
    });
    owned.push(session);
    signal.throwIfAborted();
    const result = session.run({positions, classifications, groundClass});
    const features: MapFeature[] = [];
    if (result.samples) {
      const heights = await readBand(result.samples.heights, signal);
      const status = await readBand(result.samples.status, signal, true);
      for (const [index, row] of rows.entries()) {
        if (!(index % 8192))
          await reportProgress(
            input,
            0.6 + (0.4 * index) / rows.length,
            'Mapping relative heights'
          );
        const feature = layer.features[row];
        features.push({
          ...feature,
          properties: {
            ...feature.properties,
            heightMeters:
              status[index] === 0 && Number.isFinite(heights[index]) ? heights[index] : null,
            heightStatus: status[index]
          }
        });
      }
      return {
        name: 'Relative heights · ' + layer.name,
        source,
        features,
        summary: [
          {label: 'Returns', value: rows.length},
          {
            label: 'Heights available',
            value: features.reduce(
              (count, feature) => count + Number(feature.properties['heightMeters'] !== null),
              0
            )
          },
          ...(getCloudHeightPrecision(layer) ?? [])
        ],
        style: {field: 'heightMeters', palette: 'Viridis'}
      };
    }
    const terrain = await readBand(result.terrain, signal);
    const surface = await readBand(result.surface, signal);
    const canopy = await readBand(result.canopy, signal);
    const coverage = await readBand(result.coverage, signal, true);
    for (let index = 0; index < width * height; index++) {
      if (!(index % 4096))
        await reportProgress(
          input,
          0.6 + (0.4 * index) / (width * height),
          'Mapping elevation and canopy'
        );
      features.push({
        type: 'Feature',
        geometry: gridPolygon(bounds, width, height, index),
        properties: {
          terrain: Number.isFinite(terrain[index]) ? terrain[index] : null,
          surface: Number.isFinite(surface[index]) ? surface[index] : null,
          canopy: Number.isFinite(canopy[index]) ? canopy[index] : null,
          coverage: coverage[index]
        }
      });
    }
    const [west, south, east, north] = bounds;
    const spacing: [number, number] = [(east - west) / width, (north - south) / height];
    return publishGridPrecision(
      {
        name: 'Cloud surfaces · ' + layer.name,
        source,
        features,
        summary: [
          {label: 'Grid', value: width + ' × ' + height},
          {label: 'Occupied cells', value: countCells(surface)},
          {label: 'Ground cells', value: countCells(terrain)}
        ],
        style: {field: String(values['band']), palette: 'Viridis', outline: false}
      },
      {
        width,
        height,
        spacing,
        firstCenter: [west + spacing[0] / 2, north - spacing[1] / 2],
        float32Bands: []
      },
      [],
      ['canopy', 'surface', 'terrain']
    );
  } catch (error) {
    rollbackResources('Point-cloud processing', owned.splice(0), error, 'execution');
  } finally {
    destroyResources('Point-cloud processing', owned);
  }
}

const cloudFields: ToolField[] = [
  {
    key: 'elevation',
    type: 'numeric',
    label: 'Elevation field',
    default: 'Elevation',
    optional: true,
    hint: 'Leave blank to use the third coordinate of each point.'
  },
  {
    key: 'units',
    type: 'select',
    label: 'Input elevation units',
    default: 'meters',
    options: [
      {label: 'Meters', value: 'meters'},
      {label: 'International feet', value: 'feet'},
      {label: 'US survey feet', value: 'survey-feet'}
    ]
  },
  {
    key: 'classification',
    type: 'numeric',
    label: 'Classification',
    optional: true,
    default: 'Classification',
    hint: 'Without classes, ground is the lowest return in each cell.'
  },
  {
    key: 'groundClass',
    type: 'number',
    label: 'Ground class',
    default: 2,
    min: 0,
    max: 255,
    step: 1
  },
  {
    key: 'meters',
    type: 'number',
    label: 'Cell width (m)',
    default: 20,
    min: 0.01,
    max: 10000,
    step: 0.01,
    hint: 'Approximate local meters at the midpoint latitude. Up to 2° and 65,536 cells.'
  }
];

const cloudSettings = {
  group: 'Point clouds',
  engine: 'WebGPU',
  kinds: ['point'],
  check: cloudIssue,
  validate(input: ToolInput, values: ToolValues) {
    if (!values['elevation'] && !inspectReturns(input).hasAltitude)
      return 'Select an elevation field or use points with three coordinates.';
    if (values['classification'] && values['classification'] === values['elevation'])
      return 'Select a different field for elevation and classification.';
    try {
      cloudLayout(input, values);
      return undefined;
    } catch (error) {
      return error instanceof Error ? error.message : String(error);
    }
  }
} as const;

export const cloudTools: ProcessingTool[] = [
  {
    ...cloudSettings,
    id: 'cloud-surfaces',
    name: 'Terrain, surface and canopy',
    question: 'How high is the canopy above the local terrain?',
    description:
      'Rasterize ground minima, all-return maxima and their difference. Buildings can contribute to canopy height. Missing cells stay null. Reads 16 bytes per cell.',
    output: 'Regular grid with all three bands in meters and coverage flags',
    contributors: ['GPUPointCloudSurfaces'],
    fields: [
      ...cloudFields,
      {
        key: 'band',
        type: 'select',
        label: 'Display band',
        default: 'canopy',
        options: [
          {label: 'Canopy height', value: 'canopy'},
          {label: 'Terrain minimum', value: 'terrain'},
          {label: 'Surface maximum', value: 'surface'}
        ]
      }
    ],
    run: input => mapCloud(input, false)
  },
  {
    ...cloudSettings,
    id: 'cloud-heights',
    name: 'Height above ground',
    question: 'How far above the ground is each return?',
    description:
      'Subtract the ground minimum in the same cell. Unsupported heights stay null with a nonzero status. Reads 8 bytes per return.',
    output: 'Original points with relative height in meters and sampling status',
    contributors: ['GPUPointCloudHeight', 'GPUPointCloudSurfaces'],
    fields: cloudFields,
    run: input => mapCloud(input, true)
  }
];
