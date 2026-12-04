// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Catalog group: build and combine geometry (buffers, hulls, overlay, tessellation, Voronoi, line
// operations, shape generators and urban-form recipes).

import type {CatalogEntry} from '../schema';

const IMPORT_PATH = '@luma-contributors/analysis/gpu-spatial-analysis';

export const entries: CatalogEntry[] = [
  // ---------------------------------------------------------------------------------------------
  // Buffers, offsets and overlay
  // ---------------------------------------------------------------------------------------------
  {
    id: 'buffer-surface',
    symbol: 'GPUBufferSurface',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Buffer surface',
    summary: 'Grows a polygon buffer of a given distance around lines and polygons.',
    explanation:
      'Best for proximity zones, setbacks and exclusion areas. Offset curves are generated per side, then merged by a nonzero polygon overlay into one clean surface. Distance is a per-frame parameter, so the buffer can animate without recompiling.',
    dataTypes: {input: ['lines', 'polygons'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography', 'urban'],
    params: [
      {
        name: 'geometry',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort | GPULineGeometryPort>',
        required: true,
        description: 'Lines or polygons to buffer.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed distance and mitre limit, rewritten per frame.'
      },
      {
        name: 'joinStyle',
        type: 'GPUOffsetCurveJoinStyle',
        default: "'round'",
        description: "Corner join: 'round', 'mitre' or 'bevel'."
      },
      {
        name: 'capStyle',
        type: 'GPUBufferCapStyle',
        default: "'round'",
        description: "Line end cap: 'round', 'flat' or 'square'."
      },
      {
        name: 'quadSegments',
        type: 'number',
        default: '8',
        description: 'Arc segments per quarter circle on round joins.'
      },
      {
        name: 'vertexTolerance',
        type: 'number',
        required: true,
        description: 'Snap tolerance for the overlay, in position units.'
      },
      {
        name: 'capacity',
        type: 'GPUPolygonOverlayCapacity',
        required: true,
        description: 'Upper bounds for intersections and noded segments.'
      },
      {
        name: 'output',
        type: 'GPUPolygonOverlayOutput',
        required: true,
        description: 'Caller-owned views that receive the buffer polygons.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort>',
        description: 'Packed polygon rings of the buffer surface.'
      },
      {
        name: 'status',
        type: "GPUPolygonOverlayOutput['status']",
        description: 'count is polygons; requiredRingCount sizes the ring capacity; overflow flags.'
      },
      {
        name: 'boundary',
        type: 'GPUPolygonOverlayBoundaryPort',
        description: 'Boundary rings of the buffer, for downstream assembly.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUBufferSurface, getGPUOffsetCurveParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'buffer'});
const parameters = new GPUParameterBuffer(device, {id: 'buffer-parameters', format: 'float32', length: 4});
// \`roads\` (packed lines) and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUBufferSurface({
  geometry: roads,
  parameters: parameters.importToGraph(graph),
  joinStyle: 'round',
  vertexTolerance: 1e-3,
  capacity: {intersections: 20000, nodedSegments: 40000},
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUOffsetCurveParameterValues({distance: 50}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'buffers',
      seed: 4101,
      caption: 'Buffers around river centerlines and shoreline profiles.'
    },
    related: ['offset-curve', 'polygon-overlay', 'outline-geometry'],
    lensScenario: 'gpu-spatial-analysis.buffer-surface',
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'stable'
  },
  {
    id: 'buffer-surface-with-membership',
    symbol: 'GPUBufferSurfaceWithMembership',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Buffer surface with source membership',
    summary:
      'Buffers planar lines or polygons by shared or per-feature distances and links results to intersecting source features.',
    explanation:
      'Keep overlaps or dissolve buffers, then use the pairs to find original features that share interior area or length. Snap rounding can change membership near a touch, and candidate and pair limits keep whole output-polygon groups. Independent buffers use the output ring and vertex limits for each source, with a 32,768-command estimate cap and device binding limits on the grouped dissolve workspace.',
    dataTypes: {input: ['lines', 'polygons'], output: ['polygons', 'table']},
    useCases: ['transform', 'relate'],
    domains: ['cartography', 'urban'],
    params: [
      {
        name: 'geometry',
        type: "GPUBufferSurfaceWithMembershipProps['geometry']",
        required: true,
        description: 'Valid packed planar lines or polygons.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Four words holding the shared distance and mitre limit.'
      },
      {
        name: 'distances',
        type: "GraphDataView<'float32'>",
        description: 'One signed distance per logical feature, in planar position units.'
      },
      {
        name: 'dissolve',
        type: 'boolean',
        default: 'true',
        description: 'Merge the buffers. Set false to retain overlaps in input order.'
      },
      {
        name: 'vertexTolerance',
        type: 'number',
        required: true,
        description: 'Snap-rounding tolerance in position units.'
      },
      {
        name: 'capacity',
        type: 'GPUPolygonOverlayCapacity',
        required: true,
        description: 'Upper bounds for intersections and noded segments.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        description: 'Optional upper bound on bounding-box candidates for source membership.'
      },
      {
        name: 'output',
        type: 'GPUBufferSurfaceWithMembershipOutput',
        required: true,
        description: 'Caller-owned geometry, boundary, membership and status views.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: "GPUBufferSurfaceWithMembershipOutput['geometry']",
        description: 'Packed polygon buffers.'
      },
      {
        name: 'boundary',
        type: "GPUBufferSurfaceWithMembershipOutput['boundary']",
        description: 'Selected boundary edges with source identities.'
      },
      {
        name: 'featureSources',
        type: "GPUBufferSurfaceWithMembershipOutput['featureSources']",
        description: 'Optional representative source rows and mixed flags for retained edges.'
      },
      {
        name: 'status',
        type: "GPUBufferSurfaceWithMembershipOutput['status']",
        description: 'Polygon count and geometry loss diagnostics.'
      },
      {
        name: 'membership',
        type: "GPUBufferSurfaceWithMembershipOutput['membership']",
        description: 'Sorted output polygon and original feature row pairs with completeness.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUBufferSurfaceWithMembership} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'buffer-with-membership'});
// geometry, parameters, distances and output are caller-owned views on graph.
graph.add(new GPUBufferSurfaceWithMembership({
  geometry, parameters, distances, dissolve: false, joinStyle: 'mitre',
  vertexTolerance: 1 / 64, capacity: {intersections: 256, nodedSegments: 512},
  output
}));
// Check output.membership.status.complete before using the full source relation.`,
    preview: {
      kind: 'buffers',
      seed: 4262,
      caption: 'Vary the first rectangle’s distance and follow the source links.'
    },
    related: ['buffer-surface', 'polygon-overlay-with-membership', 'spatial-predicate-join'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'offset-curve',
    symbol: 'GPUOffsetCurve',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Offset curve',
    summary: 'Shifts lines or rings sideways by a signed distance, keeping them one-sided.',
    explanation:
      'Best for parallel lanes, lane edges and inset rings (Shapely `offset_curve`). Positive distances go left of the line direction, negative go right. Joins are round, mitre or bevel, and inside turns are resolved per vertex.',
    dataTypes: {input: ['lines', 'polygons'], output: ['lines']},
    useCases: ['transform'],
    domains: ['cartography', 'transport'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed vertices, sorted by line.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Start row of every line plus a terminal row.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed signed distance and mitre limit.'
      },
      {
        name: 'joinStyle',
        type: 'GPUOffsetCurveJoinStyle',
        default: "'round'",
        description: "Corner join: 'round', 'mitre' or 'bevel'."
      },
      {
        name: 'quadSegments',
        type: 'number',
        description: 'Arc segments per quarter circle on round joins.'
      },
      {
        name: 'insideTurns',
        type: 'GPUOffsetCurveInsideTurns',
        description: "Inside-turn policy: 'intersection' or 'buffer'."
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar by default; longitude-latitude is supported.'
      },
      {
        name: 'output',
        type: 'GPUOffsetCurveOutput',
        required: true,
        description: 'Caller-owned views for offset lines.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Offset points, a fixed number of rows per input vertex.'
      },
      {
        name: 'counts',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Optional distinct offset points per input vertex.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Compact: terminal offset is vertices written; status.count counts lines.'
      },
      {
        name: 'status',
        type: '{count, requiredCount?, overflow} | undefined',
        description: 'Compact layout: written lines, required lines and capacity loss.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUOffsetCurve, getGPUOffsetCurveParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'offset'});
const parameters = new GPUParameterBuffer(device, {id: 'offset-parameters', format: 'float32', length: 4});
// \`positions\`, \`lineOffsets\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUOffsetCurve({
  positions,
  lineOffsets,
  joinStyle: 'mitre',
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUOffsetCurveParameterValues({distance: -12, mitreLimit: 5}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'buffers',
      seed: 4102,
      caption: 'Signed offsets around meanders of the Missouri and Ohio.'
    },
    related: ['buffer-surface', 'outline-geometry', 'line-smooth'],
    lensScenario: 'gpu-spatial-analysis.offset-curve',
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'stable'
  },
  {
    id: 'outline-geometry',
    symbol: 'GPUOutlineGeometry',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Outline geometry',
    summary:
      'Builds render-only buffer outlines for points, lines and rings, one round join per vertex.',
    explanation:
      'Draws halos and buffer-like glows fast, without computing a true dissolved buffer. Each vertex gets a join disc and each segment a stroke, ready for instanced drawing. For analysis-grade buffers use the buffer surface.',
    dataTypes: {input: ['points', 'lines', 'polygons'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography'],
    params: [
      {
        name: 'geometryType',
        type: '"points" | "lines" | "polygons"',
        required: true,
        description: 'Input kind; lines need lineOffsets, polygons need ringOffsets.'
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed vertices.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Line start rows; lines only.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Ring start rows; polygons only.'
      },
      {name: 'joinSegments', type: 'number', description: 'Segments per round join disc.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed distance, rewritten per frame.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar by default.'},
      {
        name: 'output',
        type: 'GPUOutlineGeometryOutput',
        required: true,
        description: 'Caller-owned views for outline vertices.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Outline triangle vertices, render only.'
      },
      {
        name: 'vertexOffsets',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Compact layout: clamped starts per input vertex and terminal total.'
      },
      {
        name: 'status',
        type: '{count, requiredCount?, overflow} | undefined',
        description: 'Compact layout: written vertices, required vertices and capacity loss.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUOutlineGeometry, getGPUOutlineGeometryParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'outline'});
const parameters = new GPUParameterBuffer(device, {id: 'outline-parameters', format: 'float32', length: 4});
// \`positions\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUOutlineGeometry({
  geometryType: 'points',
  positions,
  joinSegments: 16,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUOutlineGeometryParameterValues({distance: 30}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'buffers',
      seed: 4103,
      caption: 'Round halos around points, drawn as triangles.'
    },
    related: ['buffer-surface', 'offset-curve'],
    lensScenario: 'gpu-spatial-analysis.outline-geometry',
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'stable'
  },
  {
    id: 'polygon-overlay',
    symbol: 'GPUPolygonOverlay',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Polygon overlay',
    summary:
      'Intersects, unions, subtracts or dissolves polygon sets over a snap-rounded planar arrangement.',
    explanation:
      'Best for clip, merge and erase workflows on parcels, zones and footprints. Edges are noded and snapped, then faces are kept by a winding rule per operand. Require both overflow and candidateOverflow to be zero before accepting geometry or provenance; candidateOverflow includes uncertifiable noding predicates.',
    dataTypes: {input: ['polygons'], output: ['polygons']},
    useCases: ['relate', 'transform'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'left',
        type: 'PackedPolygons',
        required: true,
        description: 'First operand, packed polygons.'
      },
      {name: 'right', type: 'PackedPolygons', description: 'Second operand; omit for dissolve.'},
      {
        name: 'operation',
        type: 'GPUPolygonOverlayOperation',
        required: true,
        description: "'intersection', 'union', 'difference', 'symmetric-difference' or 'dissolve'."
      },
      {
        name: 'fillRule',
        type: 'GPUPolygonOverlayFillRule',
        default: "'even-odd'",
        description: "Inside test: 'even-odd', 'positive', 'negative' or 'nonzero'."
      },
      {
        name: 'vertexTolerance',
        type: 'number',
        required: true,
        description: 'Snap-rounding tolerance in position units.'
      },
      {
        name: 'capacity',
        type: 'GPUPolygonOverlayCapacity',
        required: true,
        description: 'Upper bounds for intersections and noded segments.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar or spherical frame of the left operand.'
      },
      {
        name: 'output',
        type: 'GPUPolygonOverlayOutput',
        required: true,
        description: 'Caller-owned views for result polygons and status.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort>',
        description: 'Polygons without source IDs; complete only when both status flags are zero.'
      },
      {
        name: 'status',
        type: "GPUPolygonOverlayOutput['status']",
        description: 'Polygon count, requiredRingCount; final overflow and candidate noding loss.'
      },
      {
        name: 'boundary',
        type: 'GPUPolygonOverlayBoundaryPort',
        description: 'Result boundary segments with operand ids.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUPolygonOverlay} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'overlay'});
// \`parcels\`, \`floodZone\` (packed polygons) and \`output\` are graph views on \`graph\`.
graph.add(new GPUPolygonOverlay({
  left: parcels,
  right: floodZone,
  operation: 'intersection',
  vertexTolerance: 1e-4,
  capacity: {intersections: 50000, nodedSegments: 100000},
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// then read \`output.status.count\` and check \`output.status.overflow\` before using the rings`,
    preview: {
      kind: 'polygon-overlay',
      seed: 4104,
      caption: 'Shifted shoreline profiles intersect in a modeled overlay.'
    },
    related: ['buffer-surface', 'coverage-dissolve', 'segment-ring-assembly'],
    lensScenario: 'gpu-spatial-analysis.polygon-overlay',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  {
    id: 'polygon-overlay-with-membership',
    symbol: 'GPUPolygonOverlayWithMembership',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Polygon overlay with source membership',
    summary:
      'Overlays planar polygons and links each result polygon to source features that share interior area.',
    explanation:
      'Use the source row pairs to look up attributes at the assembled polygon grain. Membership compares snapped results with the original polygons, so snap-induced slivers can change the pairs. The predicate join requires supported simple polygons and reports completeness per operand.',
    dataTypes: {input: ['polygons'], output: ['polygons', 'table']},
    useCases: ['relate', 'transform'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'left',
        type: "GPUPolygonOverlayWithMembershipProps['left']",
        required: true,
        description: 'First operand as packed planar polygons.'
      },
      {
        name: 'right',
        type: "GPUPolygonOverlayWithMembershipProps['right']",
        description: 'Second packed operand. Omit for dissolve.'
      },
      {
        name: 'operation',
        type: 'GPUPolygonOverlayOperation',
        required: true,
        description: 'Intersection, union, difference, symmetric difference or dissolve.'
      },
      {
        name: 'vertexTolerance',
        type: 'number',
        required: true,
        description: 'Snap-rounding tolerance in position units.'
      },
      {
        name: 'capacity',
        type: 'GPUPolygonOverlayCapacity',
        required: true,
        description: 'Upper bounds for intersections and noded segments.'
      },
      {
        name: 'candidateCapacity',
        type: '{left?: number; right?: number}',
        description: 'Optional upper bound on candidate pairs for each operand.'
      },
      {
        name: 'output',
        type: 'GPUPolygonOverlayWithMembershipOutput',
        required: true,
        description: 'Caller-owned geometry, boundary, status and operand membership views.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: "GPUPolygonOverlayWithMembershipOutput['geometry']",
        description: 'Packed overlay polygons.'
      },
      {
        name: 'status',
        type: "GPUPolygonOverlayWithMembershipOutput['status']",
        description: 'Overlay polygon count and geometry loss diagnostics.'
      },
      {
        name: 'boundary',
        type: 'GPUPolygonOverlayBoundaryPort',
        description: 'Selected boundary segments with source information.'
      },
      {
        name: 'membership',
        type: "GPUPolygonOverlayWithMembershipOutput['membership']",
        description: 'Output polygon and input feature row pairs with per-operand diagnostics.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUPolygonOverlayWithMembership} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'overlay-membership'});
// left, right and output are caller-owned views on graph.
graph.add(new GPUPolygonOverlayWithMembership({
  left, right, operation: 'intersection', vertexTolerance: 1 / 64,
  capacity: {intersections: 128, nodedSegments: 256}, output
}));
// Check each membership status.complete before joining its source rows.`,
    preview: {
      kind: 'polygon-overlay',
      seed: 4261,
      caption: 'Links connect overlap polygons to their source features.'
    },
    related: ['polygon-overlay', 'coverage-dissolve', 'spatial-predicate-join'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'prediction-reconciliation',
    symbol: 'GPUPredictionReconciliation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Prediction reconciliation',
    summary:
      'Finds missing, extra, shifted and reshaped polygon footprints and measures agreement.',
    explanation:
      'Compare predicted footprints with mapped references using mutual-best matches. Feature scores measure overlap, while global and optional zone scores count objects. Smaller-footprint coverage can be undefined at extreme area ratios, and ambiguous zoning withholds zone summaries.',
    dataTypes: {input: ['polygons', 'raster', 'terrain'], output: ['table']},
    useCases: ['relate', 'detect-change', 'summarize'],
    domains: ['remote-sensing', 'urban'],
    params: [
      {
        name: 'prediction',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort>',
        required: true,
        description: 'Predicted Polygon or MultiPolygon rows in a common planar frame.'
      },
      {
        name: 'reference',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort>',
        required: true,
        description: 'Reference rows in the same planar frame.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Live conflation settings and shift and shape thresholds.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        required: true,
        description: 'Candidate pair slots, from 1 to 262,144.'
      },
      {
        name: 'maximumVerticesPerFeature',
        type: 'number',
        default: '64',
        description: 'Stored vertex bound per feature across all rings.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '32',
        description: 'Maximum overlap component labelling rounds.'
      },
      {
        name: 'zones',
        type: 'GPUPredictionReconciliationZones',
        description: 'Optional polygon geometry or packed uint32 raster zone labels.'
      },
      {
        name: 'output',
        type: 'GPUPredictionReconciliationOutput',
        required: true,
        description: 'Caller-owned output views and status scalars.'
      }
    ],
    outputs: [
      {
        name: 'prediction',
        type: 'GPUPredictionReconciliationFeatureOutput',
        description: 'Prediction-side matches, flags, scores, distances, zones and validity.'
      },
      {
        name: 'reference',
        type: 'GPUPredictionReconciliationFeatureOutput',
        description: 'Reference-side matches, flags, scores, distances, zones and validity.'
      },
      {
        name: 'summary',
        type: 'GPUPredictionReconciliationSummaryOutput',
        description: 'Global object counts, change counts, scores and validity.'
      },
      {
        name: 'zones',
        type: 'GPUPredictionReconciliationSummaryOutput',
        description: 'One object summary per raster label or polygon zone row.'
      },
      {
        name: 'status',
        type: 'GPUPredictionReconciliationStatus',
        description: 'Completeness, loss, approximation and labelling iteration diagnostics.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUPredictionReconciliation,
  GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH,
  getGPUPredictionReconciliationParameterValues
} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'footprint-comparison'});
const parameters = new GPUParameterBuffer(device, {
  id: 'comparison-settings', format: 'float32', length: GPU_PREDICTION_RECONCILIATION_PARAMETER_LENGTH
});
// Both packed inputs and the output views are on this graph.
graph.add(new GPUPredictionReconciliation({
  prediction, reference, output, candidateCapacity: 4096,
  parameters: parameters.importToGraph(graph)
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUPredictionReconciliationParameterValues({
  maximumUnshiftedDistance: 0.5, maximumUnreshapedDistance: 0.25
}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygon-overlay',
      caption: 'Synthetic reference and predicted footprints colored by change flags.'
    },
    related: ['polygon-overlay', 'coverage-validity'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'object-agreement',
    symbol: 'GPUObjectAgreement',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Object agreement',
    summary: 'Scores supplied object matches at an IoU threshold to report panoptic quality.',
    explanation:
      'Score one class from certified one-to-one pairs whose IoU exceeds the threshold. Upstream matching controls pair eligibility, and an empty class has undefined panoptic quality. The scorer handles up to 16,384 objects per side in at most eleven command nodes and sums IoUs in float32.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['remote-sensing', 'urban'],
    params: [
      {
        name: 'reconciliation',
        type: "GPUObjectAgreementProps['reconciliation']",
        required: true,
        description: 'Live match rows, IoUs, validity, global counts and source certificate.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One float32 word with the exclusive IoU threshold in [0, 1].'
      },
      {
        name: 'output',
        type: 'GPUObjectAgreementOutput',
        required: true,
        description: 'Caller-owned count, metric and certificate views.'
      }
    ],
    outputs: [
      {
        name: 'counts',
        type: "GraphDataView<'uint32x3'>",
        description: 'One row with true positives, false positives and false negatives.'
      },
      {
        name: 'metrics',
        type: "GraphDataView<'float32x2'>",
        description: 'One row with summed accepted IoU and panoptic quality.'
      },
      {
        name: 'status',
        type: "GPUObjectAgreementOutput['status']",
        description: 'A complete word of 0 withholds scores and publishes NaN metrics.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUObjectAgreement,
  GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH,
  getGPUObjectAgreementParameterValues
} from '${IMPORT_PATH}';

// The graph already contains the reconciliation producer and the output views.
const parameters = new GPUParameterBuffer(device, {
  id: 'object-agreement-settings',
  format: 'float32',
  length: GPU_OBJECT_AGREEMENT_PARAMETER_LENGTH
});
graph.add(new GPUObjectAgreement({
  reconciliation: reconciliation.output,
  parameters: parameters.importToGraph(graph),
  output
}));
parameters.write(getGPUObjectAgreementParameterValues({intersectionOverUnionThreshold: 0.5}));`,
    preview: {
      kind: 'histogram',
      caption: 'Panoptic quality and object counts for split, merged and unmatched footprints.'
    },
    related: ['prediction-reconciliation', 'binary-extent-agreement'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'binary-extent-agreement',
    symbol: 'GPUBinaryExtentAgreement',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Binary extent agreement',
    summary:
      'Measures critical success index and frequency bias for an event in a binary confusion table.',
    explanation:
      'Select class index 0 or 1 in a certified two-class table with reference rows and prediction columns. One work item scores four finite float32 cells with mass from 0 to 2⁵⁶ each. A zero event denominator or bias outside the float32 range produces NaN for the affected ratio.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure', 'summarize'],
    domains: ['remote-sensing'],
    params: [
      {
        name: 'uint32Parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One uint32 word giving the live event class index, 0 or 1.'
      },
      {
        name: 'agreement',
        type: "GPUBinaryExtentAgreementProps['agreement']",
        required: true,
        description: 'Four packed confusion cells and a one-row source certificate.'
      },
      {
        name: 'output',
        type: 'GPUBinaryExtentAgreementOutput',
        required: true,
        description: 'Caller-owned metric and certificate views.'
      }
    ],
    outputs: [
      {
        name: 'metrics',
        type: "GraphDataView<'float32x2'>",
        description: 'One row with critical success index and frequency bias.'
      },
      {
        name: 'status',
        type: "GPUBinaryExtentAgreementOutput['status']",
        description: 'A complete word of 0 withholds the result and publishes two NaNs.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUBinaryExtentAgreement,
  GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH,
  getGPUBinaryExtentAgreementParameterValues
} from '${IMPORT_PATH}';

// The graph already contains a certified two-class table and the output views.
const parameters = new GPUParameterBuffer(device, {
  id: 'binary-extent-settings',
  format: 'uint32',
  length: GPU_BINARY_EXTENT_AGREEMENT_PARAMETER_LENGTH
});
graph.add(new GPUBinaryExtentAgreement({
  agreement,
  uint32Parameters: parameters.importToGraph(graph),
  output
}));
parameters.write(getGPUBinaryExtentAgreementParameterValues({positiveClassIndex: 0}));`,
    preview: {
      kind: 'histogram',
      caption: 'Two event scores from a synthetic weighted two-class confusion table.'
    },
    related: ['object-agreement'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'feature-conflation',
    symbol: 'GPUFeatureConflation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Polygon feature conflation',
    summary:
      'Matches features across two polygon datasets and classifies changes to their footprints.',
    explanation:
      'Use it to compare two surveys of building footprints or parcels in the same planar frame. Indexed pairs are scored by overlap, boundary and centroid distance, orientation and area ratio, then matched in one mutual-best pass. The boundary distance is discrete, and a limited component budget can leave provisional split and merge labels.',
    interpretation: {
      summary:
        'Each footprint has a change class and optional matched row and overlap component. Pair scores describe similarity, while positive IoU edges determine the groups behind splits and merges.',
      cautions: [
        {
          text: 'Require complete before accepting the full result. Pair overflow or unresolved pair metrics invalidate the per-feature results.'
        },
        {
          text: 'Use valid planar polygons with normal float32 areas and coordinates that are zero or normal float32 values within ±10¹².'
        }
      ]
    },
    dataTypes: {input: ['polygons'], output: ['table']},
    useCases: ['relate'],
    domains: ['cartography', 'urban', 'data-engineering'],
    params: [
      {
        name: 'left',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort>',
        required: true,
        description: 'Baseline polygons or multipolygons.'
      },
      {
        name: 'right',
        type: 'GPUPackedGeometryPort<GPUPolygonGeometryPort>',
        required: true,
        description: 'Revised polygons or multipolygons in the same planar frame.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Live search, match, overlap group and change thresholds.'
      },
      {
        name: 'maximumVerticesPerFeature',
        type: 'number',
        default: '64',
        description: 'Budget of 3 to 64 stored vertices per feature, including holes.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '32',
        description: 'Budget of 0 to 256 overlap component rounds.'
      },
      {
        name: 'output',
        type: 'GPUFeatureConflationOutput',
        required: true,
        description: 'Caller-owned views. Four pair columns have the same capacity.'
      }
    ],
    outputs: [
      {
        name: 'leftRows',
        type: "GraphDataView<'uint32'>",
        description: 'Baseline row per candidate.'
      },
      {
        name: 'rightRows',
        type: "GraphDataView<'uint32'>",
        description: 'Revised row per candidate.'
      },
      {
        name: 'distances',
        type: "GraphDataView<'float32x4'>",
        description: 'Boundary Hausdorff, centroid, axial angle, aligned Hausdorff.'
      },
      {
        name: 'scores',
        type: "GraphDataView<'float32x3'>",
        description: 'IoU, smaller-to-larger area ratio, combined similarity.'
      },
      {
        name: 'left',
        type: 'GPUFeatureConflationFeatureOutput',
        description: 'Match row, component row, change class and validity per baseline feature.'
      },
      {
        name: 'right',
        type: 'GPUFeatureConflationFeatureOutput',
        description: 'Match row, component row, change class and validity per revised feature.'
      },
      {
        name: 'status',
        type: 'GPUFeatureConflationStatus',
        description: 'Pair counts, validity diagnostics and overlap convergence.'
      }
    ],
    example: `import {GPUFeatureConflation, getGPUFeatureConflationParameterValues} from '${IMPORT_PATH}';

// Import baseline and revised polygons and the caller-owned output views into graph.
parameterBuffer.write(getGPUFeatureConflationParameterValues({
  searchDistance: 1,
  minimumMatchScore: 0.35,
  minimumGroupIoU: 0.15
}));
graph.add(new GPUFeatureConflation({
  left: baseline,
  right: revised,
  parameters: parameterBuffer.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// Check output.status.complete before using the two change class columns.`,
    preview: {
      kind: 'polygons',
      seed: 4140,
      caption: 'Drag a revised building. Fill color shows the GPU change class.'
    },
    related: ['polygon-overlay', 'geometry-measures', 'spatial-join-candidates'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'footprint-regularization',
    symbol: 'GPUFootprintRegularization',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Footprint regularization',
    summary:
      'Squares near-orthogonal building footprints within angle, displacement and area tolerances.',
    explanation:
      'Use this before comparing extracted buildings with reference footprints. The GPU fits one common orthogonal frame to each shell and its holes. Accepted fits retain ring winding and source IDs.',
    interpretation: {
      summary:
        'Each regularized word identifies a footprint that moved. A rejected fit keeps the original geometry. A certified fallback from mask simplification remains eligible for fitting.',
      cautions: [
        {
          text: 'Planar footprints need closed rings and at most 64 stored vertices including holes and closing rows for fitting. Nonzero coordinate magnitudes must be in [2⁻³², 2³⁰]. Shared walls across buildings are fitted independently.'
        },
        {
          text: 'Zero or invalid packed tolerances, excessive movement, area error and failed topology checks select the original. Inspect complete and inputIncomplete for upstream loss or unusable live ranges.'
        },
        {
          text: 'The packer accepts angle from zero to π/4 radians, displacement from zero to 2³¹ planar units, and relative area error from zero to one, defaulting to 0.001. Float32 error bounds can cause tight fits to pass through.'
        },
        {
          text: 'Views support up to 1,310,720 positions, 262,144 rings and 262,144 polygons within device limits. The graph uses seven storage bindings per shader stage and at most 12 command nodes. The live reconciliation adapter accepts up to 16,384 polygon slots.'
        }
      ]
    },
    dataTypes: {input: ['polygons', 'table'], output: ['polygons', 'table']},
    useCases: ['transform'],
    domains: ['cartography', 'urban', 'data-engineering'],
    params: [
      {
        name: 'input',
        type: 'GPUFootprintRegularizationInput',
        required: true,
        description: 'Live planar shells and holes, topology, provenance and upstream status.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar frame and distance units for the input coordinates.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Live angle in radians, planar displacement and relative area tolerance.'
      },
      {
        name: 'output',
        type: 'GPUFootprintRegularizationOutput',
        required: true,
        description: 'Separate positions, polygon change words and writable status views.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Live ring positions, including pass-through footprints.'
      },
      {
        name: 'regularized',
        type: "GraphDataView<'uint32'>",
        description: 'One word per live polygon, set when coordinate words changed.'
      },
      {
        name: 'status',
        type: 'GPUFootprintRegularizationStatus',
        description: 'Live counts, completeness, input loss and whether any footprint changed.'
      }
    ],
    example: `import {
  addGPUPredictionReconciliationPolygonInput,
  getGPUFootprintRegularizationParameterValues,
  GPUFootprintRegularization
} from '${IMPORT_PATH}';

parameterBuffer.write(getGPUFootprintRegularizationParameterValues({
  angleTolerance: 0.18,
  maximumDisplacement: 0.35,
  areaTolerance: 0.001
}));
const regularizer = new GPUFootprintRegularization({
  input: simplifiedPolygons,
  parameters: parameterBuffer.importToGraph(graph),
  output
});
graph.add(regularizer);
const prediction = addGPUPredictionReconciliationPolygonInput(
  graph, 'regularized-prediction', regularizer.polygons.status.count, regularizer.polygons
);`,
    preview: {
      kind: 'polygons',
      seed: 4141,
      caption: 'Muted outlines show the synthetic inputs. Solid outlines show the GPU result.'
    },
    related: [
      'raster-mask-polygon-simplification',
      'prediction-reconciliation',
      'feature-conflation'
    ],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'object-lineage',
    symbol: 'GPUObjectLineage',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Object lineage',
    summary:
      'Tracks polygon identities, change events and geometry histories across successive surveys.',
    explanation:
      'Chain adjacent polygon conflation results to track footprints or parcels across surveys. IDs follow a deterministic branch rule, and the event table records appearances, disappearances, splits, merges, moves and modifications.',
    interpretation: {
      summary:
        'The same ID denotes a continued object. Event edges connect observation rows, and the history groups area and perimeter by ID and epoch.',
      cautions: [
        {
          text: 'Require complete for the full history and event table. Uncertified or conflicting transitions withhold the lineage.'
        },
        {
          text: 'A gap starts a new ID. In many-to-many components, the lowest-child rule can start extra IDs.'
        }
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['relate'],
    domains: ['cartography', 'urban', 'data-engineering'],
    params: [
      {
        name: 'epochs',
        type: 'readonly GPUObjectLineageEpoch[]',
        required: true,
        description: 'One packed area and perimeter column pair per ordered epoch.'
      },
      {
        name: 'transitions',
        type: 'readonly GPUObjectLineageTransition[]',
        required: true,
        description: 'Conflation result and its original settings view for each adjacent pair.'
      },
      {
        name: 'output',
        type: 'GPUObjectLineageOutput',
        required: true,
        description: 'Caller-owned views for IDs, history, events and status.'
      }
    ],
    outputs: [
      {
        name: 'objectIds',
        type: "GraphDataView<'uint32'>",
        description: 'Stable identity per observation in epoch and feature order.'
      },
      {
        name: 'history',
        type: "GPUObjectLineageOutput['history']",
        description: 'Area, perimeter and validity grouped by object and epoch.'
      },
      {
        name: 'events',
        type: "GPUObjectLineageOutput['events']",
        description: 'Bounded event table with epochs, types, endpoint rows and confidence.'
      },
      {
        name: 'status',
        type: 'GPUObjectLineageStatus',
        description: 'Event counts and diagnostics for completeness, inputs and metrics.'
      }
    ],
    example: `import {GPUFeatureConflation, GPUObjectLineage} from '${IMPORT_PATH}';

// Supply one GPUFeatureConflationProps for each adjacent pair.
const transitions = adjacentPairs.map(props => {
  graph.add(new GPUFeatureConflation(props));
  return {conflation: props.output, parameters: props.parameters};
});
// epochs contains the area and perimeter views in conflation feature order.
graph.add(new GPUObjectLineage({epochs, transitions, output}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// Read events through output.status.count and check output.status.complete.`,
    preview: {
      kind: 'polygons',
      caption: 'Follow object IDs through three synthetic footprint surveys.'
    },
    related: ['feature-conflation', 'geometry-measures'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'coverage-dissolve',
    symbol: 'GPUCoverageDissolve',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Coverage dissolve',
    summary: 'Merges the polygons of a gap-free coverage by label, dropping shared interior edges.',
    explanation:
      'Rolls tracts up into districts or counties (GeoPandas `dissolve`). Shared edges cancel, and the remaining boundary segments are chained into rings. It assumes a clean coverage; validate first if unsure.',
    dataTypes: {input: ['polygons', 'table'], output: ['polygons']},
    useCases: ['summarize', 'transform'],
    domains: ['cartography', 'demographics'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed ring vertices.'
      },
      {
        name: 'featureOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Polygon range of every feature.'
      },
      {
        name: 'polygonOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Ring range of every polygon.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Vertex range of every ring.'
      },
      {
        name: 'labels',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Dissolve label of every feature.'
      },
      {
        name: 'snapGridSize',
        type: 'number',
        description: 'Vertex matching tolerance in position units.'
      },
      {
        name: 'splitTouchingRings',
        type: 'boolean',
        description: 'Split rings that touch at a single vertex.'
      },
      {
        name: 'output',
        type: 'GPUCoverageDissolveOutput',
        required: true,
        description: 'Caller-owned ring views and status.'
      }
    ],
    outputs: [
      {name: 'positions', type: "GraphDataView<'float32x2'>", description: 'Closed ring vertices.'},
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Vertex range of every merged ring.'
      },
      {
        name: 'ringIsHole',
        type: "GraphDataView<'uint32'>",
        description: 'Optional hole flag per ring.'
      },
      {
        name: 'status',
        type: 'GPUCardinalityPort & GPUOverflowStatusPort & {openSegmentCount?}',
        description: 'Ring count, overflow and boundary segments left open.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUCoverageDissolve} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'dissolve'});
// Tract rings and a district \`labels\` column are graph views imported on \`graph\`.
graph.add(new GPUCoverageDissolve({
  positions,
  featureOffsets,
  polygonOffsets,
  ringOffsets,
  labels: districtIds,
  snapGridSize: 1e-5,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'polygons', seed: 4105, caption: 'Tracts dissolved into districts.'},
    related: [
      'coverage-validity',
      'coverage-simplification',
      'segment-ring-assembly',
      'polygon-overlay'
    ],
    lensScenario: 'gpu-spatial-analysis.coverage-dissolve',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  {
    id: 'coverage-simplification',
    symbol: 'GPUCoverageSimplification',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Coverage simplification',
    summary: 'Simplifies a polygon coverage without opening gaps or overlaps between neighbors.',
    explanation:
      'Generalizes administrative boundaries for small scales (Shapely `simplify_coverage`). Shared edges are simplified once, so both neighbors move together. Tolerance is a per-frame parameter.',
    dataTypes: {input: ['polygons'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed ring vertices.'
      },
      {
        name: 'featureOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Polygon range of every feature.'
      },
      {
        name: 'polygonOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Ring range of every polygon.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Vertex range of every ring.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed tolerance, rewritten per frame.'
      },
      {
        name: 'simplifyBoundary',
        type: 'boolean',
        description: 'Also simplify the outer coverage boundary.'
      },
      {
        name: 'snapGridSize',
        type: 'number',
        description: 'Vertex matching tolerance in position units.'
      },
      {
        name: 'output',
        type: 'GPUCoverageSimplificationOutput',
        required: true,
        description: 'Caller-owned simplified rings.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Simplified ring vertices.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Vertex range of every simplified ring.'
      },
      {
        name: 'outputMask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional kept-vertex flag per source row.'
      },
      {
        name: 'status',
        type: '{converged?, overflow?}',
        description: 'Convergence and overflow scalars.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUCoverageSimplification, getGPULineSimplificationParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'simplify-coverage'});
const parameters = new GPUParameterBuffer(device, {id: 'tolerance', format: 'float32', length: 4});
// Packed polygon views and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUCoverageSimplification({
  positions, featureOffsets, polygonOffsets, ringOffsets,
  parameters: parameters.importToGraph(graph),
  simplifyBoundary: true,
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPULineSimplificationParameterValues({tolerance: 250}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 4106,
      caption: 'Chicago tracts retain their shared borders during simplification.'
    },
    related: ['line-simplification', 'coverage-dissolve', 'coverage-validity'],
    lensScenario: 'gpu-spatial-analysis.coverage-simplification',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'coverage-validity',
    symbol: 'GPUCoverageValidity',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Coverage validity',
    summary: 'Flags overlaps, gaps and mismatched edges in a polygon coverage, segment by segment.',
    explanation:
      'Checks that a boundary dataset is a clean coverage before dissolving or simplifying (Shapely `coverage_is_valid`). Each segment gets a bit mask of problems and each feature a count. A gap wider than `gapWidth` is an error.',
    dataTypes: {input: ['polygons'], output: ['lines', 'table']},
    useCases: ['transform', 'measure'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed ring vertices.'
      },
      {
        name: 'featureOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Polygon range of every feature.'
      },
      {
        name: 'polygonOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Ring range of every polygon.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Vertex range of every ring.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed gap width, rewritten per frame.'
      },
      {
        name: 'spatialSort',
        type: 'boolean',
        description: 'Sort segments spatially; defaults on for large inputs.'
      },
      {name: 'leafCapacity', type: 'number', description: 'Segments per BVH leaf.'},
      {
        name: 'output',
        type: 'GPUCoverageValidityOutput',
        required: true,
        description: 'Caller-owned flag views.'
      }
    ],
    outputs: [
      {
        name: 'segmentFlags',
        type: "GraphDataView<'uint32'>",
        description: 'Problem bit mask per segment; 0 is valid.'
      },
      {
        name: 'featureInvalidCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Optional invalid segment count per feature.'
      },
      {
        name: 'isValid',
        type: "GraphDataView<'uint32'>",
        description: 'Optional one-row flag: 1 when the coverage is valid.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUCoverageValidity, getGPUCoverageValidityParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'coverage-check'});
const parameters = new GPUParameterBuffer(device, {id: 'gap-width', format: 'float32', length: 4});
// Packed polygon views and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUCoverageValidity({
  positions, featureOffsets, polygonOffsets, ringOffsets,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUCoverageValidityParameterValues({gapWidth: 0.5}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 4107,
      caption: 'Gaps and overlaps between edited Chicago tract boundaries.'
    },
    related: ['coverage-dissolve', 'coverage-simplification', 'shared-paths'],
    lensScenario: 'gpu-spatial-analysis.coverage-validity',
    reference: 'api/gpu-spatial-analysis/operators-validity',
    maturity: 'stable'
  },
  {
    id: 'segment-ring-assembly',
    symbol: 'GPUSegmentRingAssembly',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Segment ring assembly',
    summary: 'Chains loose directed boundary segments into closed rings, with hole and area flags.',
    explanation:
      'The last step of overlays, dissolves and cell outlines, where you end up with unordered edges. Endpoints are matched within a tolerance and walked into rings. Optional outputs give winding, area and hole ownership.',
    dataTypes: {input: ['lines'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'endpoints',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Directed segments as (x0, y0, x1, y1).'
      },
      {
        name: 'count',
        type: "GraphDataView<'uint32'>",
        description: 'One-row count of live segments.'
      },
      {
        name: 'groups',
        type: "GraphDataView<'uint32'>",
        description: 'Group id per segment; rings never cross groups.'
      },
      {name: 'vertexTolerance', type: 'number', description: 'Endpoint matching tolerance.'},
      {
        name: 'cancelOpposingSegments',
        type: 'boolean',
        description: 'Drop segment pairs that run in opposite directions.'
      },
      {
        name: 'normalizeWinding',
        type: 'boolean',
        description: 'Rewind rings to a canonical orientation.'
      },
      {
        name: 'splitTouchingRings',
        type: 'boolean',
        description: 'Split rings that touch at a single vertex.'
      },
      {
        name: 'output',
        type: 'GPUSegmentRingAssemblyOutput',
        required: true,
        description: 'Caller-owned ring views and status.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Ring vertices; each ring repeats its first vertex.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Vertex range of every ring.'
      },
      {
        name: 'ringIsHole',
        type: "GraphDataView<'uint32'>",
        description: 'Optional hole flag per ring.'
      },
      {
        name: 'status',
        type: 'GPUCardinalityPort & GPUOverflowStatusPort & {openSegmentCount?}',
        description: 'Ring count, overflow and open segment count.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUSegmentRingAssembly} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'rings'});
// \`edges\` (float32x4 segments), \`segmentCount\` and \`output\` are graph views on \`graph\`.
graph.add(new GPUSegmentRingAssembly({
  endpoints: edges,
  count: segmentCount,
  vertexTolerance: 1e-6,
  cancelOpposingSegments: true,
  normalizeWinding: true,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 4108,
      caption: 'Jittered Chicago tract edges are assembled into rings.'
    },
    related: ['polygon-overlay', 'coverage-dissolve', 'concave-hull'],
    lensScenario: 'gpu-spatial-analysis.segment-ring-assembly',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },

  // ---------------------------------------------------------------------------------------------
  // Hulls and group geometry
  // ---------------------------------------------------------------------------------------------
  {
    id: 'concave-hull',
    symbol: 'GPUConcaveHull',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Concave hull',
    summary:
      'Wraps a point set in an alpha-shape footprint that follows its real outline, holes included.',
    explanation:
      'Best for building footprints from points, habitat extents and service areas. Delaunay triangles with a circumradius above `maximumCircumradius` are dropped, and the oriented boundary of the rest is returned. It is radius-based alpha-shape, not the ratio-based GEOS hull.',
    dataTypes: {input: ['points'], output: ['polygons']},
    useCases: ['transform', 'measure'],
    domains: ['cartography', 'ecology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Input points.'
      },
      {
        name: 'maximumCircumradius',
        type: 'number',
        required: true,
        description: 'Largest kept triangle circumradius, in position units.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar coordinates only.'},
      {
        name: 'output',
        type: 'GPUConcaveHull output',
        required: true,
        description: 'Boundary edges, triangles, their validity masks, and status.'
      }
    ],
    outputs: [
      {
        name: 'boundaryEdges',
        type: "GraphDataView<'uint32x2'>",
        description: 'Oriented hull edges as point index pairs.'
      },
      {
        name: 'edgeValidity',
        type: "GraphDataView<'uint32'>",
        description: 'Mask for real edges versus padding.'
      },
      {
        name: 'triangles',
        type: "GraphDataView<'uint32x3'>",
        description: 'Retained Delaunay triangles.'
      },
      {
        name: 'status',
        type: "{converged: GraphDataView<'uint32'>}",
        description: 'Zero if tessellation did not finish.'
      },
      {
        name: 'triangleValidity',
        type: "GraphDataView<'uint32'>",
        description: '1 for each triangle kept in the hull.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUConcaveHull} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'concave-hull'});
// \`positions\` and the four output views are graph views imported on \`graph\`.
graph.add(new GPUConcaveHull({
  positions,
  maximumCircumradius: 150,
  output: {boundaryEdges, edgeValidity, triangles, triangleValidity, status: {converged}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// feed \`boundaryEdges\` to GPUSegmentRingAssembly for polygon rings`,
    preview: {
      kind: 'point-clusters',
      seed: 4109,
      caption: 'A concave footprint around scattered points.'
    },
    related: ['group-concave-hull', 'group-convex-hull', 'delaunay-tessellation'],
    lensScenario: 'gpu-spatial-analysis.concave-hull',
    reference: 'api/gpu-spatial-analysis/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'group-concave-hull',
    symbol: 'GPUGroupConcaveHull',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Group concave hull',
    summary: 'Builds independent alpha-shape hulls for GPU-resident group labels.',
    explanation:
      'Outlines clusters from DBSCAN-style labels or any group ID column with one group-aware Delaunay build. Fixed layout reserves T=max(0,2*n-5) triangles and 3*T edges per group; packed layout reserves those totals across all groups. Both layouts publish groupCount convergence rows and preserve oriented boundaries for ring assembly.',
    dataTypes: {input: ['points', 'table'], output: ['polygons']},
    useCases: ['find-patterns', 'transform'],
    domains: ['spatial-statistics', 'cartography'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Input points.'
      },
      {
        name: 'groupIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Group id of every point.'
      },
      {name: 'groupCount', type: 'number', required: true, description: 'Number of groups.'},
      {
        name: 'layout',
        type: "'fixed' | 'packed'",
        default: "'fixed'",
        description: 'Fixed group slots, or compact group-major triangle and edge lists.'
      },
      {
        name: 'maximumCircumradius',
        type: 'number',
        required: true,
        description: 'Largest kept triangle circumradius, in position units.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar coordinates only.'},
      {
        name: 'output',
        type: 'GPUGroupConcaveHull output',
        required: true,
        description: 'Geometry, validity, convergence and packed ranges/status when selected.'
      }
    ],
    outputs: [
      {
        name: 'boundaryEdges',
        type: "GraphDataView<'uint32x2'>",
        description: 'Oriented hull edges across all groups.'
      },
      {
        name: 'edgeValidity',
        type: "GraphDataView<'uint32'>",
        description: 'Mask for real edges versus padding.'
      },
      {
        name: 'triangles',
        type: "GraphDataView<'uint32x3'>",
        description: 'Retained triangles across groups.'
      },
      {
        name: 'triangleValidity',
        type: "GraphDataView<'uint32'>",
        description: '1 for each triangle kept in the hull.'
      },
      {
        name: 'status.converged',
        type: "GraphDataView<'uint32'>",
        description: 'groupCount rows in both layouts; 0 suppresses that group’s geometry.'
      },
      {
        name: 'groups',
        type: '{triangleOffsets, triangleCounts, edgeOffsets, edgeCounts} | undefined',
        description: 'Packed only: per-group starts and counts in triangle and boundary lists.'
      },
      {
        name: 'status.count, status.requiredCount, status.overflow',
        type: "GraphDataView<'uint32'>",
        description:
          'Packed only: written/required edge counts; overflow zero with full reservation.'
      }
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUGroupConcaveHull, getDelaunayMaximumTriangleCount} from '${IMPORT_PATH}';
// positions and labels are already imported on graph; allocate for two groups.
const groupCount = 2;
const triangleCapacity = getDelaunayMaximumTriangleCount(positions.length);
const scalar = (name: string, length = 1) => createTransientView(graph, name, 'uint32', length);
graph.add(new GPUGroupConcaveHull({
  positions, groupIds: labels, groupCount, layout: 'packed',
  maximumCircumradius: 80,
  output: {
    triangles: createTransientView(graph, 'triangles', 'uint32x3', triangleCapacity),
    triangleValidity: scalar('triangle-validity', triangleCapacity),
    boundaryEdges: createTransientView(graph, 'edges', 'uint32x2', 3 * triangleCapacity),
    edgeValidity: scalar('edge-validity', 3 * triangleCapacity),
    status: {converged: scalar('converged', groupCount), count: scalar('count'),
      requiredCount: scalar('required'), overflow: scalar('overflow')},
    groups: {triangleOffsets: scalar('triangle-offsets', groupCount),
      triangleCounts: scalar('triangle-counts', groupCount),
      edgeOffsets: scalar('edge-offsets', groupCount), edgeCounts: scalar('edge-counts', groupCount)}
  }
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'point-clusters', seed: 4110, caption: 'One concave hull per cluster.'},
    related: ['concave-hull', 'group-convex-hull', 'group-geometry'],
    lensScenario: 'gpu-spatial-analysis.group-concave-hull',
    reference: 'api/gpu-raster/expansion',
    maturity: 'stable'
  },
  {
    id: 'group-convex-hull',
    symbol: 'GPUGroupConvexHull',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Group convex hull',
    summary:
      'Finds the convex hull of every labeled group of points, with exact orientation tests.',
    explanation:
      "Best for quick cluster outlines, extents and minimum bounds. It runs Andrew's monotone chain per label after an optional extreme-point prefilter. Noise labels can be skipped.",
    dataTypes: {input: ['points', 'table'], output: ['polygons']},
    useCases: ['find-patterns', 'measure'],
    domains: ['spatial-statistics', 'cartography'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Input points.'
      },
      {
        name: 'labels',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Group label of every point.'
      },
      {name: 'groupCount', type: 'number', required: true, description: 'Number of groups.'},
      {name: 'noiseLabel', type: 'number', description: 'Label to skip, such as DBSCAN noise.'},
      {
        name: 'maximumVerticesPerGroup',
        type: 'number',
        required: true,
        description: 'Hull vertex cap per group.'
      },
      {
        name: 'vertexCapacity',
        type: 'number',
        required: true,
        description: 'Total hull vertex capacity.'
      },
      {name: 'prefilterLevels', type: 'number', description: 'Extreme-point prefilter depth.'},
      {
        name: 'output',
        type: 'GPUGroupConvexHullOutput',
        required: true,
        description: 'Caller-owned hull views.'
      }
    ],
    outputs: [
      {
        name: 'vertexIndices',
        type: "GraphDataView<'uint32'>",
        description: 'Hull vertices as source point indices.'
      },
      {
        name: 'vertexPositions',
        type: "GraphDataView<'float32x2'>",
        description: 'Optional hull vertex coordinates.'
      },
      {name: 'offsets', type: "GraphDataView<'uint32'>", description: 'Start of every group hull.'},
      {
        name: 'counts',
        type: "GraphDataView<'uint32'>",
        description: 'Vertex count per group hull.'
      },
      {
        name: 'status',
        type: '{overflow}',
        description: 'Nonzero when the output capacity was too small.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUGroupConvexHull} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'convex-hulls'});
// \`positions\`, \`labels\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUGroupConvexHull({
  positions,
  labels,
  groupCount: 12,
  noiseLabel: 0xffffffff,
  maximumVerticesPerGroup: 64,
  vertexCapacity: 12 * 64,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'point-clusters', seed: 4111, caption: 'Convex hulls of labeled clusters.'},
    related: ['group-concave-hull', 'group-geometry', 'concave-hull'],
    lensScenario: 'gpu-spatial-analysis.group-convex-hull',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  {
    id: 'group-geometry',
    symbol: 'GPUGroupGeometry',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Group geometry',
    summary:
      'Summarizes each labeled point group: bounds, centers, medoid and standard-distance ellipse.',
    explanation:
      'Describes clusters: where they are, how big and which way they lean. All requested summaries come from one pass over the label column. Weights give weighted centers.',
    dataTypes: {input: ['points', 'table'], output: ['table', 'points']},
    useCases: ['measure', 'summarize'],
    domains: ['spatial-statistics'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Input points.'
      },
      {
        name: 'labels',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Group label of every point.'
      },
      {name: 'groupCount', type: 'number', required: true, description: 'Number of groups.'},
      {
        name: 'weights',
        type: "GraphDataView<'float32'>",
        description: 'Point weights for weighted centers.'
      },
      {name: 'noiseLabel', type: 'number', description: 'Label to skip, such as DBSCAN noise.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed per-frame settings.'
      },
      {
        name: 'medoidMaximumGroupSize',
        type: 'number',
        description: 'Largest group for exact medoids.'
      },
      {
        name: 'output',
        type: 'GPUGroupGeometryOutput',
        required: true,
        description: 'Choose the summaries to compute.'
      }
    ],
    outputs: [
      {name: 'counts', type: "GraphDataView<'uint32'>", description: 'Points per group.'},
      {name: 'bounds', type: "GraphDataView<'float32x4'>", description: 'Bounding box per group.'},
      {
        name: 'meanCenters',
        type: "GraphDataView<'float32x2'>",
        description: 'Mean center per group.'
      },
      {
        name: 'medoidIndices',
        type: "GraphDataView<'uint32'>",
        description: 'Point index of each group medoid.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUGroupGeometry} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'group-geometry'});
const parameters = new GPUParameterBuffer(device, {id: 'group-parameters', format: 'float32', length: 4});
// \`positions\`, \`labels\` and the output views are graph views imported on \`graph\`.
graph.add(new GPUGroupGeometry({
  positions,
  labels,
  groupCount: 12,
  parameters: parameters.importToGraph(graph),
  output: {counts, bounds, meanCenters, medoidIndices}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'point-clusters',
      seed: 4112,
      caption: 'Bounds, centers and medoids of three groups.'
    },
    related: ['group-convex-hull', 'group-concave-hull', 'dorling-cartogram'],
    lensScenario: 'gpu-spatial-analysis.group-geometry',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },

  // ---------------------------------------------------------------------------------------------
  // Tessellation, triangulation and Voronoi
  // ---------------------------------------------------------------------------------------------
  {
    id: 'delaunay-tessellation',
    symbol: 'GPUDelaunayTessellation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Delaunay tessellation',
    summary: 'Triangulates a point set into a Delaunay mesh on the GPU, optionally per group.',
    explanation:
      'Best for neighbor graphs, surface meshes and as the base of Voronoi and alpha hulls. Triangles are built by parallel insertion and flipping, with exact predicates. Groups triangulate independently in one pass.',
    dataTypes: {input: ['points'], output: ['polygons', 'spatial-weights']},
    useCases: ['transform', 'relate'],
    domains: ['cartography', 'spatial-statistics'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Input sites.'
      },
      {
        name: 'groups',
        type: '{ids: GraphDataView<"uint32">; count: number}',
        description: 'Triangulate each group independently.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar by default.'},
      {
        name: 'output',
        type: 'GPUDelaunayTessellationOutput',
        required: true,
        description: 'Caller-owned triangle views and status.'
      }
    ],
    outputs: [
      {
        name: 'triangles',
        type: "GraphDataView<'uint32x3'>",
        description: 'Triangle corners as site indices.'
      },
      {
        name: 'status',
        type: 'GPUBoundedResultStatusPort',
        description: 'Triangle count, overflow and required count.'
      },
      {
        name: 'groups',
        type: '{triangleCounts, triangleOffsets?} | undefined',
        description: 'Per-group triangle counts, when grouped.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUDelaunayTessellation} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'delaunay'});
// \`sites\` and \`output\` (triangles, status) are graph views imported on \`graph\`.
graph.add(new GPUDelaunayTessellation({
  positions: sites,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// \`output.triangles\` is a uint32x3 index buffer, ready for a mesh or Voronoi`,
    preview: {
      kind: 'tessellation',
      seed: 4113,
      caption: 'Delaunay triangles between observed rain gauges.'
    },
    related: ['voronoi-diagram', 'constrained-delaunay-triangulation', 'concave-hull'],
    lensScenario: 'gpu-spatial-analysis.delaunay-tessellation',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  {
    id: 'voronoi-diagram',
    symbol: 'GPUVoronoiDiagram',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Voronoi diagram',
    summary:
      'Derives clipped Voronoi cell edges from a Delaunay triangulation, entirely on the GPU.',
    explanation:
      'Best for service areas, nearest-site regions and proximity partitions. Circumcenters of adjacent triangles become edges, clipped to `clipBounds`. Each edge reports the pair of sites it separates.',
    dataTypes: {input: ['points'], output: ['lines', 'polygons']},
    useCases: ['transform', 'route'],
    domains: ['cartography', 'urban'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'The sites.'
      },
      {
        name: 'triangles',
        type: "GraphDataView<'uint32x3'>",
        required: true,
        description: 'Delaunay triangles over the sites.'
      },
      {
        name: 'triangleCount',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'One-row count of live triangles.'
      },
      {
        name: 'clipBounds',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Clip rectangle as (minX, minY, maxX, maxY).'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar by default.'},
      {
        name: 'output',
        type: 'GPUVoronoiDiagramOutput',
        required: true,
        description: 'Caller-owned edge views and status.'
      }
    ],
    outputs: [
      {
        name: 'segments',
        type: "GraphDataView<'float32x4'>",
        description: 'Voronoi edges as (x0, y0, x1, y1).'
      },
      {
        name: 'siteIds',
        type: "GraphDataView<'uint32x2'>",
        description: 'The two sites each edge separates.'
      },
      {
        name: 'status',
        type: 'GPUBoundedResultStatusPort',
        description: 'Edge count, overflow and required count.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUDelaunayTessellation, GPUVoronoiDiagram} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'voronoi'});
// \`sites\`, \`clipBounds\`, \`delaunay\` and \`voronoi\` output views live on \`graph\`.
graph.add(new GPUDelaunayTessellation({positions: sites, output: delaunay}));
graph.add(new GPUVoronoiDiagram({
  positions: sites,
  triangles: delaunay.triangles,
  triangleCount: delaunay.status.count,
  clipBounds,
  output: voronoi
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'tessellation',
      seed: 4114,
      caption: 'Voronoi cells around Carolinas rain gauges.'
    },
    related: ['delaunay-tessellation', 'building-tessellation-recipe', 'dorling-cartogram'],
    lensScenario: 'gpu-spatial-analysis.voronoi-diagram',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  {
    id: 'polygon-triangulation',
    symbol: 'GPUPolygonTriangulation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Polygon triangulation',
    summary: 'Triangulates polygons with holes into index buffers on the GPU, the Earcut way.',
    explanation:
      'Renders large polygon sets without CPU tessellation. Every polygon gets its own triangle slice, with a validity flag. Large polygons can use a monotone method to bound the work.',
    dataTypes: {input: ['polygons'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography', 'three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed ring vertices.'
      },
      {
        name: 'featureOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Polygon range of every feature.'
      },
      {
        name: 'polygonOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Ring range of every polygon.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Vertex range of every ring.'
      },
      {
        name: 'maximumWork',
        type: 'number',
        description: 'Per-polygon work cap before it is flagged invalid.'
      },
      {
        name: 'useZOrderHash',
        type: 'boolean',
        description: 'Speed up ear tests on big rings with a z-order hash.'
      },
      {
        name: 'largePolygonMethod',
        type: '"none" | "monotone"',
        description: 'Strategy for very large polygons.'
      },
      {
        name: 'output',
        type: 'GPUPolygonTriangulationOutput',
        required: true,
        description: 'Caller-owned index views.'
      }
    ],
    outputs: [
      {
        name: 'indices',
        type: "GraphDataView<'uint32'>",
        description: 'Triangle indices into positions, per polygon slice.'
      },
      {
        name: 'valid',
        type: "GraphDataView<'uint32'>",
        description: 'Per polygon: 1 when triangulation completed.'
      },
      {
        name: 'triangleOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Optional triangle slice offsets per polygon.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUPolygonTriangulation} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'triangulate'});
// Packed polygon views and \`output\` (indices, valid) are graph views on \`graph\`.
graph.add(new GPUPolygonTriangulation({
  positions,
  featureOffsets,
  polygonOffsets,
  ringOffsets,
  largePolygonMethod: 'monotone',
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// draw \`output.indices\` with the same \`positions\` as vertex buffer`,
    preview: {
      kind: 'tessellation',
      seed: 4115,
      caption: 'Polygons with holes, split into triangles.'
    },
    related: ['constrained-delaunay-triangulation', 'delaunay-tessellation'],
    lensScenario: 'gpu-spatial-analysis.polygon-triangulation',
    reference: 'api/gpu-spatial-analysis/operators-density',
    maturity: 'stable'
  },
  {
    id: 'constrained-delaunay-triangulation',
    symbol: 'GPUConstrainedDelaunayTriangulation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Constrained Delaunay triangulation',
    summary: 'Triangulates polygons, then flips shared edges toward the Delaunay criterion.',
    explanation:
      'Best when triangle quality matters: meshes for simulation, interpolation or smooth shading. Shell and hole edges are never flipped, so they stay in the mesh. Flips are bounded by `maximumFlips`.',
    dataTypes: {input: ['polygons'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography', 'three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed ring vertices.'
      },
      {
        name: 'featureOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Polygon range of every feature.'
      },
      {
        name: 'polygonOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Ring range of every polygon.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Vertex range of every ring.'
      },
      {name: 'maximumFlips', type: 'number', description: 'Upper bound on Lawson flip rounds.'},
      {
        name: 'maximumWork',
        type: 'number',
        description: 'Per-polygon work cap before it is flagged invalid.'
      },
      {
        name: 'largePolygonMethod',
        type: '"none" | "monotone"',
        description: 'Strategy for very large polygons.'
      },
      {
        name: 'output',
        type: 'GPUPolygonTriangulationOutput & {status}',
        required: true,
        description: 'Triangle views plus a converged flag.'
      }
    ],
    outputs: [
      {
        name: 'indices',
        type: "GraphDataView<'uint32'>",
        description: 'Triangle indices into positions, per polygon slice.'
      },
      {
        name: 'valid',
        type: "GraphDataView<'uint32'>",
        description: 'Per polygon: 1 when triangulation completed.'
      },
      {
        name: 'status',
        type: "{converged: GraphDataView<'uint32'>}",
        description: 'Whether flipping converged within maximumFlips.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUConstrainedDelaunayTriangulation} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'cdt'});
// Packed polygon views and \`output\` (indices, valid, status) are graph views on \`graph\`.
graph.add(new GPUConstrainedDelaunayTriangulation({
  positions,
  featureOffsets,
  polygonOffsets,
  ringOffsets,
  maximumFlips: 64,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'tessellation', seed: 4116, caption: 'A polygon mesh after Delaunay flips.'},
    related: ['polygon-triangulation', 'delaunay-tessellation'],
    lensScenario: 'gpu-spatial-analysis.constrained-delaunay-triangulation',
    reference: 'api/gpu-spatial-analysis/expansion-lenses',
    maturity: 'stable'
  },
  {
    id: 'mesh-differential-operators',
    symbol: 'GPUMeshDifferentialOperators',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Mesh differential operators',
    summary: 'Assembles cotangent stiffness and mass and estimates distance along a triangle mesh.',
    explanation:
      'Use a Cartesian XYZ mesh to measure distance along a piecewise-flat surface or to compute gradient and divergence. Heat-method distances are approximate and cover the source component. Omitted faces, unsupported stiffness, unresolved heat directions, undershoot or an exhausted iteration budget can clear completeness.',
    dataTypes: {input: ['table'], output: ['spatial-weights', 'table']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'cartography'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed Cartesian XYZ vertices in a common linear unit.'
      },
      {
        name: 'triangles',
        type: "GraphDataView<'uint32x3'>",
        required: true,
        description: 'Indexed triangle corners. Either winding is accepted.'
      },
      {
        name: 'vertexValues',
        type: "GraphDataView<'float32'>",
        description: 'One scalar per vertex when requesting gradient.'
      },
      {
        name: 'faceVectors',
        type: "GraphDataView<'float32x3'>",
        description: 'One ambient vector per triangle when requesting divergence.'
      },
      {
        name: 'geodesic',
        type: 'GPUMeshHeatGeodesicOptions',
        description: 'Packed sourceVertex and timeStep, PCG maximumIterations and toleranceSquared.'
      },
      {
        name: 'output',
        type: 'GPUMeshDifferentialOperatorsOutput',
        required: true,
        description: 'Caller-owned CSR, mass, status and optional field views.'
      }
    ],
    outputs: [
      {
        name: 'laplacian',
        type: '{rowOffsets, columnIndices, values}',
        description: 'Signed cotangent stiffness in CSR. The final offset gives the live size.'
      },
      {
        name: 'mass',
        type: "GraphDataView<'float32'>",
        description: 'Lumped area mass per vertex.'
      },
      {
        name: 'gradient',
        type: "GraphDataView<'float32x3'>",
        description: 'Optional tangential gradient per triangle.'
      },
      {
        name: 'divergence',
        type: "GraphDataView<'float32'>",
        description: 'Optional mass-normalized divergence per vertex.'
      },
      {
        name: 'geodesic',
        type: 'GPUMeshHeatGeodesicOutput',
        description: 'Optional per-vertex distance, validity and solve status.'
      },
      {
        name: 'status',
        type: 'GPUMeshDifferentialStatus',
        description: 'Assembly code, invalid triangle count and completeness.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUMeshDifferentialOperators, getGPUMeshDifferentialParameterValues,
  MESH_DIFFERENTIAL_PARAMETER_LENGTH
} from '${IMPORT_PATH}';

// positions, triangles and output contain packed views on graph.
// Supply output.geodesic for the optional distance pass.
const parameters = new GPUParameterBuffer(device, {
  id: 'mesh-heat-parameters', format: 'float32', length: MESH_DIFFERENTIAL_PARAMETER_LENGTH
});
parameters.write(getGPUMeshDifferentialParameterValues({sourceVertex: 0, timeStep: 1.25}));
graph.add(new GPUMeshDifferentialOperators({
  positions, triangles, output,
  geodesic: {parameters: parameters.importToGraph(graph), maximumIterations: 64}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'tessellation',
      caption: 'Estimated distance along a folded mesh from the selected vertex.'
    },
    related: ['constrained-delaunay-triangulation', 'terrain-adaptive-mesh', 'splat-to-mesh'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'mesh-arrow-ingress',
    symbol: 'MeshArrowIngress',
    kind: 'class',
    importPath: '@luma-contributors/analysis/geospatial-analysis',
    title: 'Mesh Arrow ingress and OBJ export',
    summary:
      'Upload one indexed mesh per glTF primitive and export an individual placement as OBJ.',
    explanation:
      'Upload static Mesh Arrow triangle lists with finite Float32 XYZ and optional normals into caller-owned local mesh ports. Placements share the same geometry. Export reads one submitted live mesh and can bake a single affine placement.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['transform'],
    domains: ['three-d'],
    interpretation: {
      summary:
        'The preview writes two OBJs from one uploaded quad, with a separate worldMatrix for each copy.',
      cautions: [
        {
          text: 'Vertex rows use uint32 counts and the scalar index list is bounded by the signed 32-bit Arrow offset range.'
        },
        {
          text: 'Export needs complete live geometry, no overflow or smoothing budget exit, and indices in the live vertex domain.'
        },
        {
          text: 'Baking requires a finite determinant with abs(det(A)) / maxAbsCoefficient³ ≥ 16 × Number.EPSILON. Reflections preserve the front side by swapping two indices.'
        },
        {
          text: 'OBJ carries positions, optional normals and faces. Scene materials, coordinate metadata and reusable placements stay with the caller.'
        }
      ]
    },
    params: [],
    outputs: [
      {
        name: 'geometries',
        type: 'readonly MeshArrowPrimitive[]',
        description: 'Local primitive identity, counts and normal presence.'
      },
      {
        name: 'placements',
        type: 'readonly MeshArrowPlacement[]',
        description: 'World matrices and node paths keyed by geometryIndex.'
      },
      {
        name: 'upload',
        type: 'readonly GPUIndexedMesh[]',
        description: 'Borrowed indexed ports with six scalar geometry status words.'
      }
    ],
    example: `import {convertGLTFToMeshArrow} from '@loaders.gl/scene/gltf/mesh-arrow';
import {MeshArrowIngress, exportGPUIndexedMeshToOBJ} from '@luma-contributors/analysis/geospatial-analysis';

const ingress = new MeshArrowIngress(convertGLTFToMeshArrow(parsedScene));
// outputs are imported mesh ports sized from ingress.geometries.
const meshes = ingress.upload(graph, outputs, resolveBuffer);
const {geometryIndex, worldMatrix} = ingress.placements[0];
const obj = await exportGPUIndexedMeshToOBJ(graph, meshes[geometryIndex], {resolveBuffer, worldMatrix});`,
    preview: {kind: 'tessellation', caption: 'One uploaded triangle mesh, two OBJ placements.'},
    related: ['mesh-differential-operators', 'terrain-adaptive-mesh'],
    reference: 'api/geospatial',
    maturity: 'experimental'
  },
  {
    id: 'mesh-helmholtz-hodge',
    symbol: 'GPUMeshHelmholtzHodge',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Surface Helmholtz–Hodge projection',
    summary: 'Splits a triangle-mesh flow into a potential gradient and a residual field.',
    explanation:
      'Use 3–65,535 Cartesian XYZ vertices and 1–131,072 triangles, with at most 128 faces per vertex and packed views that fit the device. The solve matches weak boundary flux and pins the lowest vertex in each component, with 32 rounds for labeling and 1–128 PCG rounds. A finite PCG budget exit leaves a provisional split, while incomplete mesh assembly, uncertified components and solver failure publish NaNs and a status code.',
    interpretation: {
      summary:
        'A complete result meets the absolute squared weak residual tolerance across all vertices. The residual retains any ambient-normal flow.',
      cautions: [
        {text: 'The mesh must pass all face scale, degeneracy and stiffness checks.'},
        {text: 'Each free-vertex load is bounded by `2 ** 63 / sqrt(vertexCount)` in float32.'},
        {text: 'The device must support eight storage bindings per shader stage.'}
      ]
    },
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['measure', 'transform'],
    domains: ['three-d', 'cartography'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'Packed Cartesian XYZ vertices in one linear unit.'
      },
      {
        name: 'triangles',
        type: "GraphDataView<'uint32x3'>",
        required: true,
        description: 'Three vertex indices per triangle, in either winding.'
      },
      {
        name: 'faceVectors',
        type: "GraphDataView<'float32x3'>",
        required: true,
        description: 'One ambient Cartesian flow vector per triangle.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '64',
        description: 'Graph-fixed PCG round budget from 1 to 128.'
      },
      {
        name: 'toleranceSquared',
        type: 'number',
        default: '1e-12',
        description: 'Graph-fixed absolute tolerance from float32 1e-20 to max finite float32.'
      },
      {
        name: 'output',
        type: 'GPUMeshHelmholtzHodgeOutput',
        required: true,
        description: 'Caller-owned potential, projected fields and solve diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'potential',
        type: "GraphDataView<'float32'>",
        description: 'Potential at each vertex with one zero gauge per component.'
      },
      {
        name: 'gradient',
        type: "GraphDataView<'float32x3'>",
        description: 'Tangential potential gradient per triangle.'
      },
      {
        name: 'residual',
        type: "GraphDataView<'float32x3'>",
        description: 'Input minus gradient per triangle, retaining any normal component.'
      },
      {
        name: 'residualSquared',
        type: "GraphDataView<'float32'>",
        description: 'Squared norm of the integrated weak residual over all vertices.'
      },
      {
        name: 'status',
        type: 'GPUMeshHelmholtzHodgeStatus',
        description: 'One-row code, complete, converged and iterationLimitReached views.'
      }
    ],
    example: `import {GPUMeshHelmholtzHodge} from '${IMPORT_PATH}';

// These are packed input and caller-owned output views already imported on graph.
graph.add(new GPUMeshHelmholtzHodge({
  positions,
  triangles,
  faceVectors,
  maximumIterations: 64,
  toleranceSquared: 1e-12,
  output: {potential, gradient, residual, residualSquared, status}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'tessellation',
      caption: 'The gradient and residual of a synthetic flow on an unequal-area triangle fan.'
    },
    related: [
      'mesh-differential-operators',
      'constrained-delaunay-triangulation',
      'terrain-adaptive-mesh'
    ],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'mesh-measures',
    symbol: 'GPUMeshMeasures',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Indexed mesh measures',
    summary: 'Measures mesh area, referenced bounds, signed volume and indexed edge incidence.',
    explanation:
      'Supply a packed indexed mesh with GPU live counts in a right-handed Cartesian frame with one linear scale. Area, bounds and edge counts cover usable live faces. Volume requires complete input, consistent edge winding, component convergence and usable face terms.',
    interpretation: {
      summary:
        'An inward shell contributes negative volume. Open meshes can have complete area and edge measurements while signed volume is unavailable.',
      cautions: [
        {
          text: 'Capacity is 8,388,608 positions and 1,048,576 triangles, subject to device bindings and packed, aligned views. Scratch and work grow with capacity. The smoothing status path can use eight storage bindings.'
        },
        {
          text: 'Coordinates must be finite within ±2^30. The largest absolute face-normal component must reach 2^-120. Collinear faces and unsupported exact fallback terms are excluded.'
        },
        {
          text: 'Component labeling has 32 GPU-gated rounds. Subnormal factors or product or determinant exponents below -123 can withhold face-volume terms and clear validity.'
        },
        {
          text: 'Float32 precision can fall for wide components or opposing terms. Indexed edge incidence leaves self-intersections, vertex manifoldness, nesting and outwardness to separate checks.'
        }
      ]
    },
    dataTypes: {input: [], output: ['table']},
    useCases: ['measure'],
    domains: ['three-d'],
    params: [
      {
        name: 'mesh',
        type: 'GPUIndexedMeshPort',
        required: true,
        description: 'Packed positions and triangles, Cartesian frame and GPU live-count status.'
      },
      {
        name: 'output',
        type: 'GPUMeshMeasuresOutput',
        required: true,
        description: 'Caller-owned one-row views with disjoint aligned ranges in separate buffers.'
      }
    ],
    outputs: [
      {name: 'area', type: 'float32', description: 'Usable surface area in squared storage units.'},
      {
        name: 'minimum, maximum',
        type: 'float32x3 each',
        description: 'Referenced bounds by storage axis. NaNs for an empty usable prefix.'
      },
      {
        name: 'signedVolume',
        type: 'float32',
        description: 'Algebraic volume in cubed storage units. NaN when invalid.'
      },
      {
        name: 'boundaryEdgeCount',
        type: 'uint32',
        description: 'Unique indexed edges with one usable incident face.'
      },
      {
        name: 'nonManifoldEdgeCount',
        type: 'uint32',
        description: 'Unique indexed edges with more than two usable incident faces.'
      },
      {
        name: 'inconsistentWindingEdgeCount',
        type: 'uint32',
        description: 'Unique indexed edges with two usable incidents in the same direction.'
      },
      {
        name: 'validity',
        type: 'uint32',
        description: 'One when the algebraic volume meets the input and numerical contract.'
      },
      {
        name: 'status',
        type: 'GPUMeshMeasuresStatus',
        description: 'Measurement completeness, input loss, excluded faces and volume diagnostics.'
      }
    ],
    example: `import {GPUMeshMeasures} from '${IMPORT_PATH}';

// mesh is the producer's GPUIndexedMeshPort. All output views are one row.
graph.add(new GPUMeshMeasures({
  mesh,
  output: {
    area, minimum, maximum, signedVolume, validity,
    boundaryEdgeCount, nonManifoldEdgeCount, inconsistentWindingEdgeCount,
    status: {complete, inputIncomplete, invalidCount}
  }
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'tessellation',
      caption: 'Area, signed volume and boundary edges of a synthetic tetrahedron.'
    },
    related: ['mesh-differential-operators', 'mesh-signed-distance-field', 'terrain-adaptive-mesh'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'mesh-sampling',
    symbol: 'GPUMeshSampling',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Mesh surface sampling',
    summary:
      'Samples live triangles by 3D surface area and writes a point cloud with source face IDs.',
    explanation:
      'Use an indexed Cartesian XYZ mesh with one linear scale on all axes. A seeded counter stream draws with replacement and makes each absolute sample ID reproducible across output slices on the same device. Vertex, triangle, sample and output row counts are each limited to 8,388,608, subject to GPU storage limits.',
    interpretation: {
      summary:
        'Use the live prefix for analysis. The source triangle indexes the input mesh, and barycentrics follow that triangle’s vertex order. A well-formed zero-area mesh yields a certified empty result.',
      cautions: [
        {
          text: 'Referenced coordinates must be finite and within ±2^60. The fixed-point CDF and 32-bit area draw can omit extremely small faces.'
        },
        {
          text: 'Invalid or unresolved faces, upstream mesh loss, a smoothing budget exit or a short output clear completeness. Usable faces can still yield samples.'
        },
        {text: 'A request that reaches the reserved sample ID 0xffffffff yields no samples.'}
      ]
    },
    dataTypes: {input: [], output: ['point-cloud', 'table']},
    useCases: ['transform'],
    domains: ['three-d'],
    params: [
      {
        name: 'mesh',
        type: 'GPUIndexedMeshPort',
        required: true,
        description: 'Cartesian XYZ, packed triangle indices, frame and live status.'
      },
      {
        name: 'sampleCount',
        type: 'number',
        required: true,
        description: 'Requested draws. Fixed at construction.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Replayable seed, scenario and absolute starting sample ID.'
      },
      {
        name: 'output',
        type: 'GPUMeshSamplingOutput',
        required: true,
        description: 'Caller-owned sample columns with matching capacity and status words.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x3'>",
        description: 'Packed XYZ in the mesh frame.'
      },
      {name: 'ids', type: "GraphDataView<'uint32'>", description: 'Absolute sample IDs.'},
      {
        name: 'sourceTriangleRows',
        type: "GraphDataView<'uint32'>",
        description: 'Rows of the sampled faces in the mesh triangle view.'
      },
      {
        name: 'barycentricCoordinates',
        type: "GraphDataView<'float32x3'>",
        description: 'Three weights in source triangle index order.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One in the live prefix and zero elsewhere.'
      },
      {
        name: 'status',
        type: 'GPUMeshSamplingStatus',
        description: 'One-row counts, completeness and loss diagnostics.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUMeshSampling,
  getGPUMeshSamplingParameterValues,
  GPU_MESH_SAMPLING_PARAMETER_LENGTH
} from '${IMPORT_PATH}';

// mesh and output contain packed views already imported on graph.
const parameters = new GPUParameterBuffer(device, {
  id: 'surface-sample-parameters', format: 'uint32', length: GPU_MESH_SAMPLING_PARAMETER_LENGTH
});
parameters.write(getGPUMeshSamplingParameterValues(113, 0, 128));
graph.add(new GPUMeshSampling({
  mesh, sampleCount: 256, parameters: parameters.importToGraph(graph), output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'point-cloud',
      caption: 'Synthetic triangles with a 1:4 surface-area ratio. Color shows the source face.'
    },
    related: ['mesh-differential-operators', 'pointcloud-features', 'pointcloud-rasterize'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'mesh-simplification',
    symbol: 'GPUMeshSimplification',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Bounded quadric mesh simplification',
    summary: 'Simplifies an indexed triangle mesh with one round of bounded edge collapses.',
    explanation:
      'Apply one round to an oriented Cartesian mesh with up to 131,072 position rows, 262,144 triangle rows and 32 incident faces per vertex. Face-plane quadrics rank candidate placements, with link and orientation checks and a conservative displacement cutoff. Raise the packed maximumError to allow more movement in stored coordinate units.',
    interpretation: {
      summary:
        'The compact mesh retains immediate input source rows and an old-to-new vertex remap. The reported bound covers surface displacement in both directions for this round.',
      cautions: [
        {
          text: 'Use one linear scale across all axes, with zero or normal float32 coordinates within ±2²⁰.'
        },
        {
          text: 'Pack maximumError in [0, 2²⁴]. Destination capacities must cover the input capacities.'
        },
        {
          text: 'Borrowed buffers must be separate from writable views. Use disjoint writable ranges and eight storage bindings per shader stage.'
        },
        {
          text: 'An incomplete upstream mesh, a smoothing budget exit, invalid geometry or excess incidence can withhold output. Invalid vertex links clear complete and preserve affected neighborhoods.'
        },
        {
          text: 'Global self-intersection checks, attribute simplification and multi-round scheduling are outside this operation’s scope.'
        }
      ]
    },
    dataTypes: {input: [], output: ['table']},
    useCases: ['transform'],
    domains: ['three-d', 'cartography'],
    params: [
      {
        name: 'input',
        type: 'GPUIndexedMeshPort',
        required: true,
        description: 'Cartesian mesh with packed positions, indices and live status words.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One packed maximumError in stored coordinate units.'
      },
      {
        name: 'output',
        type: 'GPUMeshSimplificationOutput',
        required: true,
        description: 'Caller-owned compact geometry, source rows, remap, bound and status.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Optional explicit context compatible with the input frame.'
      }
    ],
    outputs: [
      {
        name: 'positions / triangles',
        type: 'float32x3 / uint32x3',
        description: 'Compact geometry in source order, exposed together through mesh.'
      },
      {
        name: 'vertexSourceRows / triangleSourceRows',
        type: 'uint32',
        description: 'Immediate input source rows for the compact geometry.'
      },
      {
        name: 'remap',
        type: 'uint32',
        description: 'Old vertex to compact vertex, with 0xffffffff for missing rows.'
      },
      {
        name: 'maximumDisplacement',
        type: 'float32',
        description: 'One outward-rounded displacement bound in stored units.'
      },
      {
        name: 'status',
        type: 'GPUMeshSimplificationStatus',
        description: 'Live counts, completion, collapse count, cutoff and refusal flags.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUMeshSimplificationParameterValues,
  GPUMeshSimplification,
  GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH
} from '${IMPORT_PATH}';

// input is a mesh port on graph. output contains disjoint caller-owned views.
const parameters = new GPUParameterBuffer(device, {
  id: 'mesh-parameters', format: 'float32', length: GPU_MESH_SIMPLIFICATION_PARAMETER_LENGTH
});
parameters.write(getGPUMeshSimplificationParameterValues(1.1));
const simplification = new GPUMeshSimplification({
  input, output, parameters: parameters.importToGraph(graph)
});
graph.add(simplification);
// Pass simplification.mesh to a downstream mesh-port consumer.
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'tessellation',
      caption: 'One round on planar and folded patches. Faint edges show the input.'
    },
    related: ['volume-isosurface', 'mesh-differential-operators', 'splat-to-mesh'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },

  // ---------------------------------------------------------------------------------------------
  // Line operations
  // ---------------------------------------------------------------------------------------------
  {
    id: 'line-segmentize',
    symbol: 'GPULineSegmentize',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line segmentize',
    summary: 'Densifies lines so no segment is longer than a maximum length.',
    explanation:
      'Best before reprojecting, snapping or sampling along lines (PostGIS `ST_Segmentize`). Original vertices are kept and long segments are cut into equal pieces. In a longitude-latitude context, new points follow the great circle.',
    dataTypes: {input: ['lines'], output: ['lines']},
    useCases: ['transform'],
    domains: ['cartography', 'transport'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed vertices, sorted by line.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every line plus a terminal row.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed maximum segment length.'
      },
      {
        name: 'closedLines',
        type: 'boolean',
        default: 'false',
        description: 'Treat lines as rings; densify the closing edge.'
      },
      {name: 'maximumPieceCount', type: 'number', description: 'Cap on pieces per input segment.'},
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar by default; great-circle for lon/lat.'
      },
      {
        name: 'output',
        type: 'GPULineGeometryOutput',
        required: true,
        description: 'Caller-owned line views.'
      }
    ],
    outputs: [
      {name: 'positions', type: "GraphDataView<'float32x2'>", description: 'Densified vertices.'},
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Row range of every output line.'
      },
      {
        name: 'measures',
        type: "GraphDataView<'float32'>",
        description: 'Optional distance along the source line per vertex.'
      },
      {
        name: 'status',
        type: "GPULineGeometryOutput['status']",
        description: 'count is lines; vertexCount (optional) is vertices; overflow flag.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineSegmentize, getGPULineSegmentizeParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'segmentize'});
const parameters = new GPUParameterBuffer(device, {id: 'segmentize-parameters', format: 'float32', length: 4});
// \`positions\`, \`lineOffsets\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPULineSegmentize({
  positions,
  lineOffsets,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPULineSegmentizeParameterValues({maximumSegmentLength: 25}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      seed: 4117,
      caption: 'River reaches densified to a chosen segment length.'
    },
    related: ['line-chunk', 'line-smooth', 'great-circle-arcs'],
    lensScenario: 'gpu-spatial-analysis.line-segmentize',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'great-circle-arcs',
    symbol: 'GPUGreatCircleArcs',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Great-circle arcs',
    summary: 'Tessellates a great-circle arc for every origin and destination pair.',
    explanation:
      'Best for flight paths and flow maps on a globe (turf `greatCircle`). Each pair becomes one line with equal-angle vertices and exact endpoints. Longitudes are unwrapped, never split at the antimeridian.',
    dataTypes: {input: ['points'], output: ['lines', 'network']},
    useCases: ['transform'],
    domains: ['transport', 'cartography'],
    params: [
      {
        name: 'sources',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Origin longitude and latitude per arc.'
      },
      {
        name: 'targets',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Destination longitude and latitude per arc.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed segment length and minimum segments.'
      },
      {name: 'maximumSegmentCount', type: 'number', description: 'Cap on segments per arc.'},
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Great-circle by default; planar throws.'
      },
      {
        name: 'output',
        type: 'GPULineGeometryOutput',
        required: true,
        description: 'Caller-owned line views.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Arc vertices, segments + 1 per pair.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Row range of every arc.'
      },
      {name: 'status', type: 'GPUBoundedResultStatusPort', description: 'Count and overflow.'}
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUGreatCircleArcs, getGPUGreatCircleArcsParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'arcs'});
const parameters = new GPUParameterBuffer(device, {id: 'arc-parameters', format: 'float32', length: 4});
// \`origins\`, \`destinations\` (lon/lat) and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUGreatCircleArcs({
  sources: origins,
  targets: destinations,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUGreatCircleArcsParameterValues({maximumSegmentLength: 0, minimumSegments: 32}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'flows',
      seed: 4118,
      caption: 'Great-circle arcs between seven pairs of mapped cities.'
    },
    related: ['line-segmentize', 'line-chunk'],
    lensScenario: 'gpu-spatial-analysis.great-circle-arcs',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'antimeridian-line-cut',
    symbol: 'GPUAntimeridianLineCut',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Antimeridian line cut',
    summary:
      'Splits longitude/latitude lines at the antimeridian and keeps the input row of every piece.',
    explanation:
      'Use before drawing or processing wrapped lines in a degree plane. Edges take the shorter longitude interval and use straight interpolation in degrees. Capacity loss retains only whole pieces.',
    dataTypes: {input: ['lines'], output: ['lines', 'table']},
    useCases: ['transform'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed longitude and latitude degrees. Longitude is normal or zero.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Zero-based offsets with the live vertex count at the end.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Longitude/latitude with linear edges and metric none.'
      },
      {
        name: 'output',
        type: 'GPUAntimeridianLineCutOutput',
        required: true,
        description: 'Caller-owned geometry, source rows and scalar diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'geometry',
        type: "GPUAntimeridianLineCutOutput['geometry']",
        description: 'Packed line pieces in input line and travel order.'
      },
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Original line row for each piece. Spare rows hold 0xffffffff.'
      },
      {
        name: 'status',
        type: "GPUAntimeridianLineCutOutput['status']",
        description: 'Live and required piece and vertex counts, loss and completion.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUAntimeridianLineCut} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'antimeridian-cut'});
// positions, lineOffsets and output are caller-owned views on graph.
graph.add(new GPUAntimeridianLineCut({positions, lineOffsets, output}));
// Read the live prefixes using output.status.count and output.status.vertexCount.`,
    preview: {
      kind: 'lines',
      seed: 4262,
      caption: 'Two synthetic routes are cut at ±180 degrees.'
    },
    related: ['great-circle-arcs', 'line-segmentize', 'line-split'],
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'experimental'
  },
  {
    id: 'line-smooth',
    symbol: 'GPULineSmooth',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line smooth',
    summary: 'Rounds the corners of lines or rings by Chaikin corner cutting.',
    explanation:
      'Softens digitized tracks, contours and generalized boundaries (turf `polygonSmooth`). Each pass replaces every edge with two points at the cut ratio, so vertex counts double. Planar only.',
    dataTypes: {input: ['lines', 'polygons'], output: ['lines']},
    useCases: ['transform'],
    domains: ['cartography'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed vertices, sorted by line.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every line plus a terminal row.'
      },
      {
        name: 'iterationCount',
        type: 'number',
        required: true,
        description: 'Cutting passes, 1 to 10.'
      },
      {name: 'closed', type: 'boolean', description: 'Treat lines as rings.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed cut ratio, rewritten per frame.'
      },
      {
        name: 'output',
        type: 'GPULineGeometryOutput',
        required: true,
        description: 'Caller-owned line views.'
      }
    ],
    outputs: [
      {name: 'positions', type: "GraphDataView<'float32x2'>", description: 'Smoothed vertices.'},
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Row range of every smoothed line.'
      },
      {
        name: 'status',
        type: "GPULineGeometryOutput['status']",
        description: 'count is lines; vertexCount (optional) is vertices; overflow flag.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineSmooth, getGPULineSmoothParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'smooth'});
const parameters = new GPUParameterBuffer(device, {id: 'smooth-parameters', format: 'float32', length: 4});
// \`positions\`, \`lineOffsets\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPULineSmooth({
  positions,
  lineOffsets,
  iterationCount: 2,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPULineSmoothParameterValues({ratio: 0.25}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      seed: 4119,
      caption: 'Chaikin smoothing rounds the bends of sampled river reaches.'
    },
    related: ['line-simplification', 'line-segmentize', 'offset-curve'],
    lensScenario: 'gpu-spatial-analysis.line-smooth',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'line-chunk',
    symbol: 'GPULineChunk',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line chunk',
    summary: 'Splits lines into equal-length pieces, or cuts a measure range from every line.',
    explanation:
      'Best for fixed-length road segments, stationing and extracting sub-lines (turf `lineChunk`, PostGIS `ST_LineSubstring`). Mode `chunk` yields pieces of `chunkLength`; `substring` keeps the range between a start and end measure.',
    dataTypes: {input: ['lines'], output: ['lines']},
    useCases: ['transform', 'measure'],
    domains: ['transport', 'cartography'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed vertices, sorted by line.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every line plus a terminal row.'
      },
      {name: 'mode', type: 'LinePieceMode', required: true, description: "'chunk' or 'substring'."},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed chunk length or measure range.'
      },
      {
        name: 'spatialContext',
        type: 'GPUSpatialContext',
        description: 'Planar by default; great-circle for lon/lat.'
      },
      {
        name: 'output',
        type: 'GPULineGeometryOutput',
        required: true,
        description: 'Line views, status and source line indices.'
      }
    ],
    outputs: [
      {name: 'positions', type: "GraphDataView<'float32x2'>", description: 'Piece vertices.'},
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Row range of every piece.'
      },
      {
        name: 'sourceLineIndices',
        type: "GraphDataView<'uint32'>",
        description: 'Input line of every piece.'
      },
      {
        name: 'status',
        type: "GPULineGeometryOutput['status']",
        description: 'count is lines; vertexCount (optional) is vertices; overflow flag.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineChunk, getGPULineChunkParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'chunk'});
const parameters = new GPUParameterBuffer(device, {id: 'chunk-parameters', format: 'float32', length: 4});
// \`positions\`, \`lineOffsets\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPULineChunk({
  positions,
  lineOffsets,
  mode: 'chunk',
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPULineChunkParameterValues({chunkLength: 100}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'lines', seed: 4120, caption: 'River reaches cut into equal-length chunks.'},
    related: ['line-segmentize', 'line-locate', 'linear-referencing'],
    lensScenario: 'gpu-spatial-analysis.line-chunk',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'line-split',
    symbol: 'GPULineSplit',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line split',
    summary: 'Splits lines at every crossing, touch or overlap with each other or themselves.',
    explanation:
      'Nodes a street layer so each piece runs between intersections (turf `lineSplit`, PostGIS `ST_Node`). It is the first step of building a routable network from raw centerlines. Capacity must cover the intersection count.',
    dataTypes: {input: ['lines'], output: ['lines', 'network']},
    useCases: ['transform', 'relate'],
    domains: ['transport', 'data-engineering'],
    params: [
      {
        name: 'lines',
        type: 'GPULineGeometryPort',
        required: true,
        description: 'Packed positions, line offsets and ids.'
      },
      {
        name: 'intersectionCapacity',
        type: 'number',
        required: true,
        description: 'Upper bound on found intersections.'
      },
      {
        name: 'spatialSort',
        type: 'boolean',
        description: 'Sort segments spatially; speeds large inputs.'
      },
      {name: 'leafCapacity', type: 'number', description: 'Segments per BVH leaf.'},
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar by default.'},
      {
        name: 'output',
        type: 'GPULineSplitOutput',
        required: true,
        description: 'Caller-owned piece views and status.'
      }
    ],
    outputs: [
      {
        name: 'pieces',
        type: 'GPULineSplitPieces',
        description: 'Input feature row per piece, optional caller ID, and bounded-result status.'
      },
      {
        name: 'status',
        type: 'GPUBoundedResultStatusPort',
        description: 'Optional counts, overflow and uncertain pairs.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineSplit} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'split'});
// \`streets\` (a packed line port) and \`output\` are graph views imported on \`graph\`.
graph.add(new GPULineSplit({
  lines: streets,
  intersectionCapacity: 50000,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// \`output.pieces.geometry\` holds the noded lines, \`pieces.sourceFeatureRows\` the origin line`,
    preview: {
      kind: 'lines',
      seed: 4121,
      caption: 'Reaches are turned across each other and split at intersections.'
    },
    related: ['line-merge', 'shared-paths', 'line-clip-by-polygon'],
    lensScenario: 'gpu-spatial-analysis.line-split',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'line-merge',
    symbol: 'GPULineMerge',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line merge',
    summary: 'Joins lines that share endpoints into maximal chains.',
    explanation:
      'Reassembles a road or river from segments (Shapely `linemerge`, turf `lineMerge`). Chains stop at junctions where three or more lines meet. Set `directed` to respect line direction.',
    dataTypes: {input: ['lines'], output: ['lines']},
    useCases: ['transform'],
    domains: ['transport', 'hydrology'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed vertices, sorted by line.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every line plus a terminal row.'
      },
      {
        name: 'directed',
        type: 'boolean',
        description: 'Only join head to tail along line direction.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar by default.'},
      {
        name: 'output',
        type: 'GPULineMergeOutput',
        required: true,
        description: 'Caller-owned chain views and status.'
      }
    ],
    outputs: [
      {name: 'positions', type: "GraphDataView<'float32x2'>", description: 'Chain vertices.'},
      {
        name: 'chainOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Vertex range of every chain.'
      },
      {
        name: 'lineChains',
        type: "GraphDataView<'uint32'>",
        description: 'Optional chain index of every input line.'
      },
      {
        name: 'status',
        type: 'GPUCardinalityPort',
        description: '`count` is the number of merged chains.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineMerge} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'merge'});
// \`positions\`, \`lineOffsets\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPULineMerge({
  positions,
  lineOffsets,
  directed: false,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      seed: 4122,
      caption: 'Shuffled river fragments join back into continuous chains.'
    },
    related: ['line-split', 'line-simplification', 'shared-paths'],
    lensScenario: 'gpu-spatial-analysis.line-merge',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'line-simplification',
    symbol: 'GPULineSimplification',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line simplification',
    summary: 'Simplifies many polylines or tracks with Douglas-Peucker, TD-TR or Visvalingam.',
    explanation:
      'Scores vertices once, then keeps those above a live tolerance. The `time-ratio` metric runs TD-TR with relative float32 or signed Int64 word timestamps. Word times are rebased per line, then converted to float32, so long spans can lose spacing between nearby times.',
    dataTypes: {input: ['lines', 'trajectories'], output: ['lines']},
    useCases: ['transform'],
    domains: ['cartography', 'transport'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed vertices, sorted by line.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every line plus a terminal row.'
      },
      {
        name: 'importance',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Per-vertex importance, filled by the operator.'
      },
      {
        name: 'method',
        type: 'GPULineSimplificationMethod',
        default: "'douglas-peucker'",
        description: "'douglas-peucker' or 'visvalingam'."
      },
      {
        name: 'metric',
        type: 'GPULineSimplificationMetric',
        default: "'segment'",
        description: "'segment' or 'time-ratio' (TD-TR)."
      },
      {
        name: 'timestamps',
        type: "GraphDataView<'float32' | 'uint32x2'>",
        description: 'Relative float32 times or signed Int64 (low, high) words for TD-TR.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Packed tolerance, rewritten per frame.'
      },
      {
        name: 'output',
        type: 'GPULineSimplificationOutput',
        description: 'Kept vertex ids, mask and per-line counts.'
      }
    ],
    outputs: [
      {
        name: 'ids',
        type: "GraphDataView<'uint32'>",
        description: 'Kept vertex rows in line order.'
      },
      {
        name: 'outputMask',
        type: "GraphDataView<'uint32'>",
        description: 'Optional 1/0 kept flag per vertex.'
      },
      {
        name: 'lineCounts',
        type: "GraphDataView<'uint32'>",
        description: 'Optional kept vertices per line.'
      },
      {
        name: 'status',
        type: 'GPULineSimplificationStatus & GPUCardinalityPort & GPUOverflowStatusPort',
        description: 'Kept-row count, overflow and convergence diagnostics.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineSimplification, getGPULineSimplificationParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'simplify'});
const parameters = new GPUParameterBuffer(device, {id: 'tolerance', format: 'float32', length: 4});
// \`positions\`, \`lineOffsets\`, \`importance\` and \`output\` are graph views on \`graph\`.
graph.add(new GPULineSimplification({
  positions, lineOffsets, importance,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPULineSimplificationParameterValues({tolerance: 15}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      seed: 4123,
      caption: 'River centerlines simplified at the selected tolerance.'
    },
    related: ['coverage-simplification', 'line-smooth', 'line-segmentize'],
    lensScenario: 'gpu-spatial-analysis.line-simplification',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'geometry-quantization',
    symbol: 'GPUGeometryQuantization',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Geometry quantization',
    summary:
      'Compresses planar geometry at several levels and measures the error after GPU decoding.',
    explanation:
      'Simplify and snap a planar feature to a grid, then store its vertex deltas as varints. Each level reports continuous boundary Hausdorff distance and signed area and length changes. Use on tile-local geometry with at most 32 vertices per feature, where topology changes are acceptable.',
    interpretation: {
      summary:
        'Compare each level’s byte counts with its boundary distance and decoded-minus-source changes in area and length.',
      cautions: [
        {text: 'Use only valid rows. Snapping and simplification can change topology.'},
        {text: 'Boundary distances use float32 event calculations and can round or flush.'}
      ]
    },
    dataTypes: {
      input: ['points', 'lines', 'polygons', 'table'],
      output: ['points', 'lines', 'polygons', 'table']
    },
    useCases: ['transform'],
    domains: ['cartography'],
    params: [
      {
        name: 'mode',
        type: "'round-trip' | 'decode'",
        default: "'round-trip'",
        description: 'Encode and decode source geometry, or decode a saved level.'
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Required for round-trip. Tile-local vertices in feature and part order.'
      },
      {
        name: 'featureOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'First part of each feature plus the terminal part offset.'
      },
      {
        name: 'partOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'First vertex of each part plus the terminal vertex offset.'
      },
      {
        name: 'partKinds',
        type: "GraphDataView<'uint32'>",
        description: 'Required for round-trip. One point, line, shell or hole code per part.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Tile extent followed by one planar simplification tolerance per level.'
      },
      {
        name: 'bits',
        type: 'number',
        description: 'Bits per axis for decode. Round-trip sets bits in each level descriptor.'
      },
      {
        name: 'output',
        type: 'GPUGeometryQuantizationOutput | GPUGeometryQuantizationDecodeOutput',
        required: true,
        description: 'Caller-owned destinations for the selected mode.'
      }
    ],
    outputs: [
      {
        name: 'levels',
        type: 'readonly GPUGeometryQuantizationLevelOutput[]',
        description: 'Round-trip payloads, byte counts, decoded geometry and error rows.'
      },
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'For decode mode, reconstructed vertices of the saved level.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One flag per feature indicating successful processing.'
      },
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'Source row for every feature, including rejected rows.'
      },
      {
        name: 'status',
        type: 'GPUGeometryQuantizationStatus | GPUGeometryQuantizationDecodeStatus',
        description: 'Rejection count and completion. Round-trip also reports simplifier status.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUGeometryQuantization, getGPUGeometryQuantizationParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'geometry-codec'});
const parameters = new GPUParameterBuffer(device, {id: 'codec-settings', format: 'float32', length: 5});
// Source views and output (one level with bits: 8) are on this graph.
graph.add(new GPUGeometryQuantization({
  positions, featureOffsets, partOffsets, partKinds,
  parameters: parameters.importToGraph(graph), output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUGeometryQuantizationParameterValues({
  extent: [0, 0, 256, 256], tolerances: [1]
}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      seed: 3811,
      caption: 'A synthetic line and polygon, before and after GPU decoding.'
    },
    related: ['line-simplification', 'coverage-simplification'],
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'experimental'
  },
  {
    id: 'line-clip-by-polygon',
    symbol: 'GPULineClipByPolygon',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line clip by polygon',
    summary: 'Clips lines to the inside or outside of polygons.',
    explanation:
      'Cuts roads by a district, or remove stretches inside water (GeoPandas `clip`). Lines are split at polygon edges and each piece is kept by its side. Pieces keep their source line id.',
    dataTypes: {input: ['lines', 'polygons'], output: ['lines']},
    useCases: ['transform', 'relate'],
    domains: ['cartography', 'transport'],
    params: [
      {
        name: 'lines',
        type: 'GPULineGeometryPort',
        required: true,
        description: 'Packed lines to clip.'
      },
      {
        name: 'polygons',
        type: 'GPUPolygonGeometryPort',
        required: true,
        description: 'Packed clip polygons.'
      },
      {
        name: 'mode',
        type: '"inside" | "outside"',
        default: "'inside'",
        description: 'Which side to keep.'
      },
      {
        name: 'intersectionCapacity',
        type: 'number',
        required: true,
        description: 'Upper bound on found intersections.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        required: true,
        description: 'Upper bound on candidate segment pairs.'
      },
      {
        name: 'spatialSort',
        type: 'boolean',
        description: 'Sort segments spatially; speeds large inputs.'
      },
      {
        name: 'output',
        type: 'GPULineClipByPolygonOutput',
        required: true,
        description: 'Caller-owned piece views and status.'
      }
    ],
    outputs: [
      {
        name: 'pieces',
        type: 'GPULineSplitPieces',
        description: 'Clipped lines with source feature rows and optional application identities.'
      },
      {
        name: 'status',
        type: 'GPUBoundedResultStatusPort',
        description: 'Optional counts, overflow and uncertain pairs.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineClipByPolygon} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'clip-lines'});
// \`roads\`, \`district\` (packed ports) and \`output\` are graph views imported on \`graph\`.
graph.add(new GPULineClipByPolygon({
  lines: roads,
  polygons: district,
  mode: 'inside',
  intersectionCapacity: 20000,
  candidateCapacity: 200000,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      seed: 4124,
      caption: 'River segments clipped to modeled shoreline outlines.'
    },
    related: ['line-split', 'polygon-overlay', 'shared-paths'],
    lensScenario: 'gpu-spatial-analysis.line-clip-by-polygon',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'shared-paths',
    symbol: 'GPUSharedPaths',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Shared paths',
    summary: 'Finds the stretches that two sets of lines have in common.',
    explanation:
      'Finds shared walls between buildings, duplicate road geometry or overlapping routes (Shapely `shared_paths`). Each run reports both source lines and its direction on each. Results feed adjacency analyses.',
    dataTypes: {input: ['lines'], output: ['lines', 'table']},
    useCases: ['relate'],
    domains: ['urban', 'data-engineering'],
    params: [
      {
        name: 'left',
        type: 'GPULineGeometryPort',
        required: true,
        description: 'First packed line set.'
      },
      {
        name: 'right',
        type: 'GPULineGeometryPort',
        required: true,
        description: 'Second packed line set.'
      },
      {
        name: 'intersectionCapacity',
        type: 'number',
        required: true,
        description: 'Upper bound on found intersections.'
      },
      {
        name: 'spatialSort',
        type: 'boolean',
        description: 'Sort segments spatially; speeds large inputs.'
      },
      {name: 'leafCapacity', type: 'number', description: 'Segments per BVH leaf.'},
      {
        name: 'output',
        type: 'GPUSharedPathsOutput',
        required: true,
        description: 'Caller-owned run views and status.'
      }
    ],
    outputs: [
      {
        name: 'runs',
        type: 'GPUSharedPathsRuns',
        description: 'Shared runs with source lines on both sides.'
      },
      {
        name: 'status',
        type: '{count}',
        description: 'Run count, overflow and required counts.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUSharedPaths} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'shared-paths'});
// \`wallsA\`, \`wallsB\` (packed line ports) and \`output\` are graph views on \`graph\`.
graph.add(new GPUSharedPaths({
  left: wallsA,
  right: wallsB,
  intersectionCapacity: 20000,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// \`output.runs\` lists each shared stretch; \`output.status.count\` says how many`,
    preview: {
      kind: 'lines',
      seed: 4125,
      caption: 'A copied river path shares part of its course before a modeled detour.'
    },
    related: ['building-adjacency-recipe', 'line-split', 'coverage-validity'],
    lensScenario: 'gpu-spatial-analysis.shared-paths',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'linear-referencing',
    symbol: 'GPULinearReferencing',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Linear referencing',
    summary: 'Snaps points to the nearest line and reports line, measure, offset and side.',
    explanation:
      'Places crashes, sensors or addresses along a road network (PostGIS `ST_LineLocatePoint`). Each query finds the nearest line within its radius using a BVH. Outputs include the foot point and signed offset.',
    dataTypes: {input: ['points', 'lines'], output: ['table', 'points']},
    useCases: ['relate', 'measure'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed line vertices.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every line plus a terminal row.'
      },
      {
        name: 'queryPositions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Points to snap.'
      },
      {
        name: 'radius',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Search radius per query point.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        description: 'Candidate segments kept per query.'
      },
      {
        name: 'spatialSort',
        type: 'boolean',
        description: 'Sort segments spatially; speeds large inputs.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar by default.'},
      {
        name: 'output',
        type: 'GPULinearReferencingOutput',
        required: true,
        description: 'Choose the columns to compute.'
      }
    ],
    outputs: [
      {
        name: 'lineIndices',
        type: "GraphDataView<'uint32'>",
        description: 'Nearest line per query.'
      },
      {
        name: 'measures',
        type: "GraphDataView<'float32'>",
        description: 'Distance along the line to the foot point.'
      },
      {
        name: 'footPoints',
        type: "GraphDataView<'float32x2'>",
        description: 'Snapped point on the line.'
      },
      {
        name: 'signedOffsets',
        type: "GraphDataView<'float32'>",
        description: 'Signed distance from the line; left is positive.'
      },
      {
        name: 'status',
        type: '{candidateOverflow, requiredCandidateCount?}',
        description:
          'candidateOverflow is 1 when a capacity was too small; optional required count.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULinearReferencing} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'snap'});
// Road views, \`crashes\`, \`radii\` and the output columns are graph views on \`graph\`.
graph.add(new GPULinearReferencing({
  positions,
  lineOffsets,
  queryPositions: crashes,
  radius: radii,
  output: {lineIndices, measures, footPoints, signedOffsets, status}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      seed: 4126,
      caption: 'Query points snapped to sampled river centerlines.'
    },
    related: ['line-locate', 'line-chunk'],
    lensScenario: 'gpu-spatial-analysis.linear-referencing',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },
  {
    id: 'shoreline-change',
    symbol: 'addShorelineChangeRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Shoreline transect change rates',
    summary: 'Casts transects and estimates signed shoreline change from dated crossings.',
    explanation:
      'Snap stations to a directed planar baseline and cast toward land and sea. The most seaward crossing wins for each acquisition. Endpoint and ordinary regression rates describe change per Julian year.',
    interpretation: {
      summary:
        'Positive rates indicate seaward movement. Inspect crossing completeness before interpreting rates.',
      cautions: [
        {
          text: 'Use up to 64 dates in rebased float32 seconds and packed geometry in a common planar frame.'
        },
        {
          text: 'The shoreline BVH covers the full shoreline geometry. Baseline candidates, segment pairs and GPU bindings have explicit limits.'
        },
        {
          text: 'Capacity loss or unresolved retained crossings, including ill-conditioned proper-hit coordinates, withhold crossing and rate rows.'
        },
        {
          text: 'Endpoint uncertainty propagates the two positional uncertainties. A Student t slope interval needs at least three usable observations, temporal spread and a finite float32 residual sum of squares.'
        }
      ]
    },
    dataTypes: {input: ['lines', 'points', 'time-series'], output: ['lines', 'table']},
    useCases: ['measure', 'detect-change'],
    domains: ['ecology', 'cartography'],
    params: [
      {
        name: 'baseline',
        type: 'GPULineGeometryFields',
        required: true,
        description: 'Directed planar baseline lines.'
      },
      {
        name: 'queryPositions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Station positions to snap to the baseline.'
      },
      {
        name: 'shorelines',
        type: 'GPULineGeometryFields & {featureOffsets?}',
        required: true,
        description: 'One feature per date, with offsets for multipart lines.'
      },
      {
        name: 'dates',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Up to 64 relative-second acquisition dates in feature order.'
      },
      {
        name: 'baselineCandidateCapacity',
        type: 'number',
        required: true,
        description: 'Shared baseline candidate list capacity for all stations.'
      },
      {
        name: 'pairCapacity',
        type: 'number',
        required: true,
        description: 'Maximum retained transect and shoreline segment pairs.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed reaches, seaward side and Student t critical values.'
      },
      {
        name: 'output',
        type: 'GPUShorelineChangeOutput',
        required: true,
        description: 'Disjoint caller-owned transect, crossing, rate and status views.'
      }
    ],
    moreRequired: ['transectIds', 'radius', 'positionalUncertainty', 'temporalContext'],
    outputs: [
      {
        name: 'contributors, intermediates',
        type: "GPUShorelineChangeRecipeResult['contributors' | 'intermediates']",
        description: 'Ordered contributors and the baseline snap positions, line and segment rows.'
      },
      {
        name: 'outputs.transects',
        type: 'Packed line geometry',
        description: 'Land-to-sea transects with station IDs and per-station validity.'
      },
      {
        name: 'outputs.distances, outputs.validity',
        type: 'float32, uint32',
        description: 'Signed crossings and flags in transect-major date order.'
      },
      {
        name: 'outputs.endpointRate, outputs.regressionRate',
        type: 'float32x4',
        description: 'Per station, estimate, half-width, lower and upper bounds.'
      },
      {
        name: 'outputs.validCount',
        type: 'uint32',
        description: 'Number of usable dated crossings per station.'
      },
      {
        name: 'outputs.transectIds, outputs.dates',
        type: 'uint32, float32',
        description: 'Original station and acquisition axes.'
      },
      {
        name: 'outputs.status',
        type: '{complete, requiredCandidateCount}',
        description: 'Crossing completeness and retry size for baseline candidates.'
      },
      {
        name: 'status',
        type: 'GPURecipeStatusPort',
        description: 'Baseline, intersection and crossing selection status.'
      }
    ],
    example: `import {addShorelineChangeRecipe, getGPUShorelineChangeParameterValues} from '${IMPORT_PATH}';

// The input, parameter and output views are already bound to the caller's graph.
parameterBuffer.write(getGPUShorelineChangeParameterValues({
  landwardDistance: 40,
  seawardDistance: 80,
  seawardSide: 'left'
}));
const {outputs, status} = addShorelineChangeRecipe(graph, {
  baseline, queryPositions, transectIds, radius, shorelines, dates,
  positionalUncertainty, parameters: parameterBuffer.importToGraph(graph), output,
  temporalContext: {unit: 'second', encoding: 'float32-relative', epoch: 0n, axis: {kind: 'irregular'}},
  baselineCandidateCapacity: 4096,
  pairCapacity: 16384
});
// After graph execution, inspect outputs.status.complete and status.stages.`,
    preview: {
      kind: 'lines',
      seed: 4537,
      caption: 'Synthetic dated shorelines with GPU-selected crossings along each transect.'
    },
    related: ['linear-referencing', 'segment-intersection', 'line-locate'],
    reference: 'api/gpu-spatial-analysis/recipes',
    maturity: 'experimental'
  },
  {
    id: 'linear-network-conflation',
    symbol: 'GPULinearNetworkConflation',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Linear network conflation',
    summary:
      'Matches target roads to source roads by covered length and transfers one source attribute.',
    explanation:
      'Compare planar road layers in one coordinate frame using direction-compatible flat-ended strips. Nonzero segments with both axis deltas below 2^-63 invalidate the frame. A local overlap window above 32 intervals leaves deviation unresolved, and candidate overflow makes assignments provisional.',
    dataTypes: {input: ['lines', 'table'], output: ['table']},
    useCases: ['relate', 'measure'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'source',
        type: 'GPULinearNetworkConflationGeometry',
        required: true,
        description: 'Packed source road positions and feature offsets.'
      },
      {
        name: 'target',
        type: 'GPULinearNetworkConflationGeometry',
        required: true,
        description: 'Packed target road positions and feature offsets.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packs bufferDistance, maximumDirectionAngle and ignoreDirection.'
      },
      {
        name: 'candidateCapacity',
        type: 'number',
        required: true,
        description: 'Maximum broad-phase candidate pairs retained.'
      },
      {
        name: 'sourceAttribute',
        type: "GraphDataView<'float32' | 'uint32'>",
        description: 'Optional scalar column to transfer with output.attribute.'
      },
      {
        name: 'output',
        type: 'GPULinearNetworkConflationOutput',
        required: true,
        description: 'One assignment row per target and optional compact segment pairs.'
      }
    ],
    outputs: [
      {
        name: 'matchedSourceRows',
        type: "GraphDataView<'uint32'>",
        description: 'Winning source row or 0xffffffff.'
      },
      {
        name: 'matchedLength',
        type: "GraphDataView<'float32'>",
        description: 'Union length covered by the winning source.'
      },
      {
        name: 'coveredFraction',
        type: "GraphDataView<'float32'>",
        description: 'Matched length divided by full target length.'
      },
      {
        name: 'matchedSourceInterval',
        type: "GraphDataView<'float32x2'>",
        description: 'Envelope of projected source measures from 0 to 1. May span gaps.'
      },
      {
        name: 'maximumDeviation',
        type: "GraphDataView<'float32'>",
        description: 'Worst nearest projection distance over the covered intervals.'
      },
      {
        name: 'attribute',
        type: "GraphDataView<'float32' | 'uint32'>",
        description: 'Optional transferred source value per target.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One for a positive-length match. Check status.complete before using it.'
      },
      {
        name: 'status',
        type: '{candidateOverflow, requiredCandidateCount, invalidCount, complete, unresolvedCount?}',
        description: 'Completeness, invalid inputs and candidate loss for the frame.'
      }
    ],
    example: `import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPULinearNetworkConflation, getGPULinearNetworkConflationParameterValues} from '${IMPORT_PATH}';

// source, target and output contain packed views on graph.
const parameters = new GPUParameterBuffer(device, {
  id: 'road-conflation-parameters', format: 'float32', length: 3
});
parameters.write(getGPULinearNetworkConflationParameterValues({
  bufferDistance: 5, maximumDirectionAngle: Math.PI / 4, ignoreDirection: true
}));
graph.add(new GPULinearNetworkConflation({
  source, target, parameters: parameters.importToGraph(graph), candidateCapacity: 65536, output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'lines',
      caption: 'Synthetic road surveys with offsets, reversed direction and a gap.'
    },
    related: ['linear-referencing', 'shared-paths', 'track-similarity'],
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'experimental'
  },
  {
    id: 'line-locate',
    symbol: 'GPULineLocate',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Line locate',
    summary: 'Places events at a measure along their line and returns position and heading.',
    explanation:
      'Animates vehicles or place markers by distance or fraction along a route (turf `along`, PostGIS `ST_LineInterpolatePoint`). Measure scale and offset are per-frame parameters, so playback never recompiles. Tangent and angle help orient icons.',
    dataTypes: {input: ['lines', 'table'], output: ['points']},
    useCases: ['relate', 'simulate'],
    domains: ['transport', 'urban'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed line vertices.'
      },
      {
        name: 'lineOffsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every line plus a terminal row.'
      },
      {
        name: 'eventLineIndices',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Line of every event.'
      },
      {
        name: 'eventMeasures',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Measure of every event along its line.'
      },
      {
        name: 'eventOffsets',
        type: "GraphDataView<'float32'>",
        description: 'Sideways offset of every event.'
      },
      {
        name: 'measureMode',
        type: '"distance" | "fraction"',
        description: 'Measures are distances or 0 to 1 fractions.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        description: 'Packed measure scale and offset.'
      },
      {
        name: 'output',
        type: 'GPULineLocateOutput',
        required: true,
        description: 'Caller-owned event views.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Located point of every event.'
      },
      {
        name: 'tangents',
        type: "GraphDataView<'float32x2'>",
        description: 'Optional unit direction at the point.'
      },
      {
        name: 'angles',
        type: "GraphDataView<'float32'>",
        description: 'Optional heading angle at the point.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineLocate, getGPULineLocateParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'locate'});
const parameters = new GPUParameterBuffer(device, {id: 'locate-parameters', format: 'float32', length: 4});
// Route views, event columns and \`output\` are graph views imported on \`graph\`.
graph.add(new GPULineLocate({
  positions, lineOffsets, eventLineIndices, eventMeasures,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
// every frame: advance the vehicles by 12 m
parameters.write(getGPULineLocateParameterValues({measureOffset: frame * 12}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'trajectories', seed: 4127, caption: 'Markers located along river reaches.'},
    related: ['linear-referencing', 'line-chunk'],
    lensScenario: 'gpu-spatial-analysis.line-locate',
    reference: 'api/gpu-spatial-analysis/operators-lines',
    maturity: 'stable'
  },

  // ---------------------------------------------------------------------------------------------
  // Generators, cartograms and coloring
  // ---------------------------------------------------------------------------------------------
  {
    id: 'grid-generator',
    symbol: 'GPUGridGenerator',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Grid generator',
    summary: 'Generates square, hexagon, triangle or point grids from an origin and cell size.',
    explanation:
      'Best for fishnets, hex bins and sampling lattices (turf `squareGrid`, GeoPandas `make_grid`). Origin and cell size are per-frame parameters, so a grid can pan and zoom without recompiling. Optionally clip to an extent.',
    dataTypes: {input: ['table'], output: ['polygons', 'points']},
    useCases: ['index', 'summarize'],
    domains: ['cartography', 'data-engineering'],
    params: [
      {
        name: 'gridType',
        type: 'GPUGridType',
        required: true,
        description: "'square', 'hex', 'triangle' or 'point'."
      },
      {name: 'columns', type: 'number', required: true, description: 'Cells across.'},
      {name: 'rows', type: 'number', required: true, description: 'Cells down.'},
      {name: 'hexOrientation', type: '"pointy" | "flat"', description: 'Hexagon orientation.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed origin and cell size.'
      },
      {
        name: 'extent',
        type: 'GPUPolygonGeometryPort',
        description: 'Clip cells to this polygon extent.'
      },
      {name: 'spatialContext', type: 'GPUSpatialContext', description: 'Planar by default.'},
      {
        name: 'output',
        type: 'GPUGridGeneratorOutput',
        required: true,
        description: 'Choose centers, corners or positions.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Optional grid polygon vertices.'
      },
      {name: 'centers', type: "GraphDataView<'float32x2'>", description: 'Optional cell centers.'},
      {
        name: 'corners',
        type: "GraphDataView<'float32x2'>",
        description: 'Optional cell corner positions.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUGridGenerator, getGPUGridGeneratorParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'grid'});
const parameters = new GPUParameterBuffer(device, {id: 'grid-parameters', format: 'float32', length: 4});
// \`centers\`, \`positions\` and the output views are graph views imported on \`graph\`.
graph.add(new GPUGridGenerator({
  gridType: 'hex',
  columns: 64,
  rows: 48,
  parameters: parameters.importToGraph(graph),
  output: {centers, positions}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUGridGeneratorParameterValues({minX: -122.5, minY: 37.7, cellWidth: 0.01, cellHeight: 0.01}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'cells', seed: 4128, caption: 'A hexagon grid generated on the GPU.'},
    related: ['shape-generator', 'delaunay-tessellation'],
    lensScenario: 'gpu-spatial-analysis.grid-generator',
    reference: 'api/gpu-spatial-analysis',
    maturity: 'stable'
  },
  {
    id: 'shape-generator',
    symbol: 'GPUShapeGenerator',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Shape generator',
    summary: 'Generates circle, sector or ellipse rings around per-feature centers.',
    explanation:
      'Best for radius rings, coverage wedges and error ellipses (turf `circle`, `sector`, `ellipse`). Each feature has its own radius, bearings and rotation. Segment count and radius scale are per-frame parameters.',
    dataTypes: {input: ['points', 'table'], output: ['polygons']},
    useCases: ['transform'],
    domains: ['cartography', 'urban'],
    params: [
      {
        name: 'shape',
        type: 'GPUShapeType',
        required: true,
        description: "'circle', 'sector' or 'ellipse'."
      },
      {
        name: 'centers',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Center of every shape.'
      },
      {
        name: 'radii',
        type: "GraphDataView<'float32'> | GraphDataView<'float32x2'>",
        required: true,
        description: 'Radius, or x and y radii for ellipses.'
      },
      {
        name: 'bearings',
        type: "GraphDataView<'float32x2'>",
        description: 'Start and end bearing for sectors.'
      },
      {
        name: 'rotations',
        type: "GraphDataView<'float32'>",
        description: 'Ellipse rotation per feature.'
      },
      {name: 'maximumSegments', type: 'number', description: 'Cap on segments per shape.'},
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed segment count and radius scale.'
      },
      {
        name: 'output',
        type: 'GPUShapeGeneratorOutput',
        required: true,
        description: 'Caller-owned ring views.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Ring vertices of every shape.'
      },
      {
        name: 'offsets',
        type: "GraphDataView<'uint32'>",
        description: 'Vertex range of every shape.'
      },
      {
        name: 'vertexCount',
        type: "GraphDataView<'uint32'> | undefined",
        description: 'Optional one-row total vertex count.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUShapeGenerator, getGPUShapeGeneratorParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'shapes'});
const parameters = new GPUParameterBuffer(device, {id: 'shape-parameters', format: 'float32', length: 2});
// \`centers\`, \`radii\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUShapeGenerator({
  shape: 'circle',
  centers,
  radii,
  maximumSegments: 64,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUShapeGeneratorParameterValues({segmentCount: 48}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {kind: 'buffers', seed: 4129, caption: 'Circles and sectors around towers.'},
    related: ['grid-generator', 'buffer-surface', 'outline-geometry'],
    lensScenario: 'gpu-spatial-analysis.shape-generator',
    reference: 'api/gpu-spatial-analysis/operators-geometry',
    maturity: 'stable'
  },
  {
    id: 'dorling-cartogram',
    symbol: 'GPUDorlingCartogram',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Dorling cartogram',
    summary:
      'Turns areas into circles sized by value and relaxes them until they stop overlapping.',
    explanation:
      'Shows a count or rate without large empty regions dominating the map. Circle area follows the value, and circles are pushed apart while a weak pull keeps them near their true location. Iterations are bounded and reported.',
    dataTypes: {input: ['points', 'table'], output: ['points']},
    useCases: ['classify', 'summarize'],
    domains: ['cartography', 'demographics'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'True location of every area.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Value that sets circle area.'
      },
      {name: 'areaScale', type: 'number', description: 'Scale from value to circle area.'},
      {
        name: 'maximumIterations',
        type: 'number',
        description: 'Relaxation rounds before stopping.'
      },
      {name: 'overlapTolerance', type: 'number', description: 'Overlap accepted as converged.'},
      {name: 'attraction', type: 'number', description: 'Pull back toward the true location.'},
      {
        name: 'neighborGrid',
        type: 'boolean | "auto"',
        description: 'Use a grid for neighbor search on large inputs.'
      },
      {
        name: 'output',
        type: 'GPUDorlingCartogramOutput',
        required: true,
        description: 'Caller-owned circle views.'
      }
    ],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Circle centers after relaxation.'
      },
      {name: 'radii', type: "GraphDataView<'float32'>", description: 'Circle radius per area.'},
      {
        name: 'metrics',
        type: "GraphDataView<'float32x2'>",
        description: 'Overlap and displacement diagnostics.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32'>",
        description: 'Converged flag and iteration count.'
      },
      {
        name: 'sourceIds',
        type: "GraphDataView<'uint32'>",
        description: 'Source feature id of each circle.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUDorlingCartogram} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'dorling'});
// \`centroids\`, \`population\` and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUDorlingCartogram({
  positions: centroids,
  values: population,
  areaScale: 0.5,
  maximumIterations: 200,
  attraction: 0.05,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'point-clusters',
      seed: 4130,
      caption: 'Chicago tracts represented by non-overlapping circles.'
    },
    related: ['group-geometry', 'map-coloring', 'voronoi-diagram'],
    lensScenario: 'gpu-spatial-analysis.dorling-cartogram',
    reference: 'api/gpu-spatial-analysis/gpu-dorling-cartogram',
    maturity: 'stable'
  },
  {
    id: 'flow-cartogram',
    symbol: 'GPUFlowCartogram',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Flow cartogram',
    summary: 'Resizes neighboring polygons toward weighted target areas with a shared flow.',
    explanation:
      'Use a flow cartogram to map a count such as population while keeping shared boundary vertices together. A padded planar raster guides the deformation. Check the maximum area error and convergence status before using the result.',
    dataTypes: {input: ['polygons', 'table', 'raster'], output: ['polygons', 'raster', 'table']},
    useCases: ['transform'],
    domains: ['cartography', 'demographics'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Packed planar vertices. Include matching samples along shared edges.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One positive target weight per feature.'
      },
      {
        name: 'grid',
        type: 'GPURasterMetadata',
        required: true,
        description: 'Padded, axis-aligned planar raster with power-of-two dimensions.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed placement, density floor, smoothing and other flow controls.'
      },
      {
        name: 'densityRaster',
        type: "GPURasterBufferBand<'float32'>",
        description: 'Optional caller density band for a single flow.'
      },
      {
        name: 'maximumIterations',
        type: 'number',
        default: '96',
        description: 'Adaptive time-step attempts per flow.'
      },
      {
        name: 'maximumCorrections',
        type: 'number',
        default: '5 for polygon density, 0 for densityRaster',
        description: 'Additional polygon flows after the first solve.'
      },
      {
        name: 'edgeSubdivisionCount',
        type: 'number',
        default: '4',
        description: 'Samples per input edge, including its start. Accepts 1, 2 or 4.'
      }
    ],
    moreRequired: ['featureOffsets', 'polygonOffsets', 'ringOffsets', 'output'],
    outputs: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        description: 'Moved vertices, positions.length * edgeSubdivisionCount rows.'
      },
      {
        name: 'ringOffsets',
        type: "GraphDataView<'uint32'>",
        description: 'Offsets into moved vertices, with the same length as input ringOffsets.'
      },
      {
        name: 'displacement',
        type: "GraphDataView<'float32x2'>",
        description: 'World-space motion of each raster cell center in stored row order.'
      },
      {
        name: 'sourceFeatureRows',
        type: "GraphDataView<'uint32'>",
        description: 'One source row per feature, in the original feature order.'
      },
      {
        name: 'maxAreaError',
        type: "GraphDataView<'float32'>",
        description: 'Largest absolute relative error against a target feature area.'
      },
      {
        name: 'status',
        type: 'GPUFlowCartogramStatus',
        description:
          'Validity, convergence, iteration, crossing and unresolved-feature diagnostics.'
      }
    ],
    example: `import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUFlowCartogram, getGPUFlowCartogramParameterValues} from '${IMPORT_PATH}';

// Import polygon inputs and the other output views into graph.
const edgeSubdivisionCount = 4;
const movedPositions = createTransientView(graph, 'moved', 'float32x2', positions.length * edgeSubdivisionCount);
const movedRingOffsets = createTransientView(graph, 'moved-rings', 'uint32', ringOffsets.length);
const crossingDetected = createTransientView(graph, 'crossing-detected', 'uint32', 1);
parameterBuffer.write(getGPUFlowCartogramParameterValues(grid, {smoothing: 0.25}));
graph.add(new GPUFlowCartogram({
  grid, parameters: parameterBuffer.importToGraph(graph), positions,
  featureOffsets, polygonOffsets, ringOffsets, edgeSubdivisionCount, values: targetWeights,
  output: {positions: movedPositions, ringOffsets: movedRingOffsets, displacement,
    sourceFeatureRows, maxAreaError, status: {...status, crossingDetected}}
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      seed: 4131,
      caption: 'Two regions deform toward a 3:1 area ratio. Faint outlines show the input.'
    },
    related: ['dorling-cartogram', 'geometry-measures'],
    reference: 'api/gpu-spatial-analysis/gpu-flow-cartogram',
    maturity: 'experimental'
  },
  {
    id: 'cartogram-quality-report',
    symbol: 'GPUCartogramQualityReport',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Cartogram quality report',
    summary:
      'Measures area, shape and position error and detects crossings in moved cartogram boundaries.',
    explanation:
      'Compare original and moved planar regions in the same feature order. Against the requested weights, check which regions miss their target areas. Use the crossing count and completeness status to audit moved boundaries.',
    dataTypes: {input: ['polygons', 'table'], output: ['table']},
    useCases: ['measure'],
    domains: ['cartography'],
    params: [
      {
        name: 'before',
        type: 'GPUCartogramQualityGeometry',
        required: true,
        description: 'Original polygon or multipolygon hierarchy with packed offsets.'
      },
      {
        name: 'after',
        type: 'GPUCartogramQualityGeometry',
        required: true,
        description: 'Moved polygons in the same feature order, with independent offsets.'
      },
      {
        name: 'values',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'One positive area weight per feature. The run varies the first weight.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Packed positionScale distance in polygon coordinate units.'
      },
      {
        name: 'shapeGridSize',
        type: 'number',
        default: '32',
        description: 'Side of the cell-center sampling grid for each region.'
      },
      {
        name: 'topologyGridSize',
        type: 'number',
        default: '32',
        description: 'Maximum side of the adaptive midpoint grid used to find crossings.'
      },
      {
        name: 'maximumCrossingPairs',
        type: 'number',
        default: 'output capacity',
        description: 'Retained pairs. Zero counts crossings without storing pairs.'
      },
      {
        name: 'output',
        type: 'GPUCartogramQualityReportOutput',
        required: true,
        description: 'Caller-owned views for error, status and crossing results.'
      }
    ],
    outputs: [
      {
        name: 'relativeAreaError',
        type: "GraphDataView<'float32'>",
        description: 'Absolute relative error against each target area.'
      },
      {
        name: 'shapeError',
        type: "GraphDataView<'float32'>",
        description:
          'Sampled footprint difference after aligning centroids and scaling to unit area.'
      },
      {
        name: 'positionError',
        type: "GraphDataView<'float32'>",
        description: 'Centroid displacement divided by positionScale.'
      },
      {
        name: 'meanAreaError',
        type: "GraphDataView<'float32'>",
        description: 'Mean over finite relative area errors.'
      },
      {
        name: 'maximumAreaError',
        type: "GraphDataView<'float32'>",
        description: 'Maximum over finite relative area errors.'
      },
      {
        name: 'validity',
        type: "GraphDataView<'uint32'>",
        description: 'One when all three regional metrics are available.'
      },
      {
        name: 'crossings',
        type: 'GPUCartogramQualityCrossings',
        description: 'Sorted edge pairs with retained and required counts and loss status.'
      },
      {
        name: 'status',
        type: 'Required<GPUInvalidStatusPort & GPUApproximationStatusPort>',
        description: 'Invalid region count and a grid-sampling approximation flag.'
      }
    ],
    example: `import {GPUCartogramQualityReport, getGPUCartogramQualityReportParameterValues} from '${IMPORT_PATH}';

// Import both polygon hierarchies, the weights and output views into graph.
parameterBuffer.write(getGPUCartogramQualityReportParameterValues(100));
graph.add(new GPUCartogramQualityReport({
  before, after, values: targetWeights, parameters: parameterBuffer.importToGraph(graph),
  shapeGridSize: 32, maximumCrossingPairs: 256, output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'polygons',
      caption: 'Drag to move. Fill shows area error, dots show shift, red marks crossings.',
      seed: 4132
    },
    related: ['flow-cartogram', 'dorling-cartogram', 'geometry-measures'],
    reference: 'api/gpu-spatial-analysis/gpu-cartogram-quality-report',
    maturity: 'experimental'
  },
  {
    id: 'map-coloring',
    symbol: 'GPUMapColoring',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Map coloring',
    summary: 'Assigns each polygon a class so that no two neighbors share one.',
    explanation:
      'Colors a categorical map with few distinct colors. A parallel greedy method (Jones-Plassmann) colors rows from contiguity weights, largest degree first. A seed picks among valid colorings.',
    dataTypes: {input: ['spatial-weights', 'polygons'], output: ['table']},
    useCases: ['classify'],
    domains: ['cartography'],
    params: [
      {
        name: 'weights',
        type: 'GPUSpatialWeights | GPUChunkedSpatialWeights',
        required: true,
        description: 'Contiguity weights between polygons.'
      },
      {
        name: 'parameters',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Packed seed.'
      },
      {
        name: 'priority',
        type: 'GPUMapColoringPriority',
        default: "'largest-degree-first'",
        description: "'largest-degree-first' or 'random'."
      },
      {
        name: 'maximumIterations',
        type: 'number',
        description: 'Rounds before rows stay uncolored.'
      },
      {
        name: 'output',
        type: 'GPUMapColoringOutput',
        required: true,
        description: 'Color indices and diagnostics.'
      }
    ],
    outputs: [
      {
        name: 'colors',
        type: "GraphDataView<'uint32'>",
        description: 'Color index per polygon, from 0.'
      },
      {
        name: 'colorCount',
        type: "GraphDataView<'uint32'>",
        description: 'Optional number of colors used.'
      },
      {
        name: 'conflictCount',
        type: "GraphDataView<'uint32'>",
        description: 'Optional neighbor pairs with equal color.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUMapColoring, getGPUMapColoringParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'map-coloring'});
const parameters = new GPUParameterBuffer(device, {id: 'seed', format: 'uint32', length: 1});
// \`contiguity\` (spatial weights) and \`output\` are graph views imported on \`graph\`.
graph.add(new GPUMapColoring({
  weights: contiguity,
  parameters: parameters.importToGraph(graph),
  output: {colors, colorCount}
}));
const compiled = await graph.compileAsync();
parameters.write(getGPUMapColoringParameterValues({seed: 4131}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'classification',
      seed: 4132,
      caption: 'Chicago tracts colored by shared-edge adjacency.'
    },
    related: ['dorling-cartogram', 'coverage-dissolve'],
    lensScenario: 'gpu-spatial-analysis.map-coloring',
    reference: 'api/gpu-spatial-analysis/operators-weights',
    maturity: 'stable'
  },
  {
    id: 'offset-expansion',
    symbol: 'GPUOffsetExpansion',
    kind: 'class',
    importPath: IMPORT_PATH,
    title: 'Offset expansion',
    summary: 'Expands an offsets array into an owner index per child row.',
    explanation:
      'Turns ragged layouts (lines of vertices, polygons of rings) into flat per-child columns. It is the GPU form of `repeat` with counts. Joins and gathers build on it.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['index', 'relate'],
    domains: ['data-engineering'],
    params: [
      {
        name: 'offsets',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Start row of every parent plus a terminal row.'
      },
      {
        name: 'ownerMap',
        type: "GraphDataView<'uint32'>",
        description: 'Optional mapping from parent slot to owner id.'
      },
      {
        name: 'output',
        type: 'GPUOffsetExpansionOutput',
        required: true,
        description: 'Caller-owned owner views and status.'
      }
    ],
    outputs: [
      {
        name: 'owners',
        type: "GraphDataView<'uint32'>",
        description: 'Owner index of every child row.'
      },
      {
        name: 'localIndex',
        type: "GraphDataView<'uint32'>",
        description: 'Optional child index within its owner.'
      },
      {
        name: 'status',
        type: 'GPUCardinalityPort & GPUOverflowStatusPort',
        description: 'Row count and overflow.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUOffsetExpansion} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'expand'});
// \`lineOffsets\` and \`output\` (owners, localIndex, status) are graph views on \`graph\`.
graph.add(new GPUOffsetExpansion({
  offsets: lineOffsets,
  output
}));
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// offsets [0, 3, 5] expand to owners [0, 0, 0, 1, 1]`,
    preview: {kind: 'pipeline', seed: 4133, caption: 'Offsets expanded to one owner per row.'},
    related: ['parameter-buffer', 'line-split'],
    lensScenario: 'gpu-spatial-analysis.offset-expansion',
    reference: 'api/gpu-spatial-analysis/operators-joins',
    maturity: 'stable'
  },
  {
    id: 'parameter-buffer',
    symbol: 'GPUParameterBuffer',
    kind: 'class',
    importPath: '@luma-contributors/analysis/analysis-core',
    title: 'Parameter buffer',
    summary:
      'A small buffer for per-frame values, so tolerances and distances change without recompiling.',
    explanation:
      'Best for any setting you want to animate or tweak: distances, tolerances, seeds. Import it into the graph once, compile once, then write new values before each encode. Values can be float32, uint32 or sint32.',
    dataTypes: {input: ['table'], output: ['table']},
    useCases: ['index'],
    domains: ['data-engineering'],
    params: [
      {name: 'id', type: 'string', required: true, description: 'Buffer and graph resource name.'},
      {
        name: 'format',
        type: 'Format',
        required: true,
        description: "'float32', 'uint32' or 'sint32'."
      },
      {name: 'length', type: 'number', required: true, description: 'Number of values.'},
      {
        name: 'values',
        type: 'Float32Array | Uint32Array | Int32Array',
        description: 'Initial contents.'
      }
    ],
    outputs: [
      {
        name: 'importToGraph(graph)',
        type: 'GraphDataView',
        description: 'A graph view to pass as a parameters prop.'
      },
      {name: 'write(values)', type: 'void', description: 'Updates the buffer between encodings.'}
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPULineSimplification, getGPULineSimplificationParameterValues} from '${IMPORT_PATH}';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';

const graph = new GPUCommandGraph(device, {id: 'tolerance-slider'});
const parameters = new GPUParameterBuffer(device, {id: 'tolerance', format: 'float32', length: 4});
graph.add(new GPULineSimplification({
  positions, lineOffsets, importance,
  parameters: parameters.importToGraph(graph),
  output
}));
const compiled = await graph.compileAsync(); // once

// on every slider change: write, encode, no recompile
parameters.write(getGPULineSimplificationParameterValues({tolerance}));
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'pipeline',
      seed: 4134,
      caption: 'A live tolerance controls simplification of the Lake Superior shore.'
    },
    related: ['offset-expansion', 'line-simplification', 'buffer-surface'],
    reference: 'api/gpu-raster/operations-analysis',
    maturity: 'stable'
  },

  // ---------------------------------------------------------------------------------------------
  // Urban-form recipes
  // ---------------------------------------------------------------------------------------------
  {
    id: 'building-adjacency-recipe',
    symbol: 'addBuildingAdjacencyRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Building adjacency',
    summary: 'Finds shared walls between buildings and summarizes adjacency and axial alignment.',
    explanation:
      'Best for urban-form studies of terraces, blocks and contiguity. It consumes shared-path runs, pairs buildings, and measures the wall lengths and orientation agreement. Components group connected buildings.',
    dataTypes: {input: ['lines', 'polygons'], output: ['table', 'network']},
    useCases: ['relate', 'measure'],
    domains: ['urban'],
    params: [
      {
        name: 'sharedPaths',
        type: 'GPUSharedPathsOutput',
        required: true,
        description: 'Shared-wall runs from GPUSharedPaths.'
      },
      {
        name: 'lineBuildingIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Building id of every wall line.'
      },
      {
        name: 'orientations',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Axial orientation per building, radians.'
      },
      {
        name: 'contiguity',
        type: "GraphDataView<'uint32x2'>",
        description: 'Optional precomputed building pairs.'
      },
      {
        name: 'structures',
        type: 'GPUBuildingStructureGeometry',
        description: 'Optional structure geometry for extra measures.'
      },
      {
        name: 'id',
        type: 'string',
        default: "'building-adjacency'",
        description: 'Prefix for graph resources.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: '{pairs, lengths, morphology, components}',
        description: 'Adjacent building pairs, shared wall lengths, morphology and components.'
      },
      {
        name: 'structures',
        type: '{perimeters, overlays}',
        description: 'Intermediate perimeters and overlay results.'
      },
      {
        name: 'status',
        type: '{complete}',
        description: '1 when every stage finished within capacity.'
      },
      {
        name: 'provenance',
        type: '{sharedPaths, lineBuildingIds}',
        description: 'Source ids tying outputs back to buildings.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addBuildingAdjacencyRecipe} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'adjacency'});
// \`sharedPaths\` comes from a GPUSharedPaths node added to the same graph; the
// other inputs are graph views imported on \`graph\`.
const {outputs, status} = addBuildingAdjacencyRecipe(graph, {
  sharedPaths,
  lineBuildingIds,
  orientations
});
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// read outputs.pairs, outputs.morphology and outputs.components`,
    preview: {kind: 'polygons', seed: 4135, caption: 'Buildings linked across shared walls.'},
    related: ['shared-paths', 'building-tessellation-recipe', 'street-profiles-recipe'],
    lensScenario: 'gpu-spatial-analysis.building-adjacency-recipe',
    reference: 'api/gpu-spatial-analysis/urban-ecology-lenses',
    maturity: 'stable'
  },
  {
    id: 'building-tessellation-recipe',
    symbol: 'addBuildingTessellationRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Building tessellation',
    summary:
      'Divides the space around buildings into one cell per building, clipped to an enclosure.',
    explanation:
      'Best for morphological tessellation: the plot of land each building would claim. Building boundaries are sampled, Voronoi fragments are clipped to the enclosure, then dissolved by owner. Sample and fragment capacities are explicit.',
    dataTypes: {input: ['polygons', 'lines'], output: ['polygons']},
    useCases: ['transform', 'measure'],
    domains: ['urban'],
    params: [
      {
        name: 'segments',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Building wall segments as (x0, y0, x1, y1).'
      },
      {
        name: 'segmentBuildingIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Building id of every wall segment.'
      },
      {name: 'buildingCount', type: 'number', required: true, description: 'Number of buildings.'},
      {
        name: 'enclosure',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Outer boundary vertices.'
      },
      {
        name: 'enclosureMode',
        type: '"convex" | "simple"',
        default: "'convex'",
        description: 'How the enclosure is clipped.'
      },
      {
        name: 'sampleSpacing',
        type: 'number',
        required: true,
        description: 'Distance between sampled wall points.'
      },
      {
        name: 'sampleCapacity',
        type: 'number',
        required: true,
        description: 'Upper bound on sampled points.'
      },
      {
        name: 'vertexTolerance',
        type: 'number',
        required: true,
        description: 'Snap tolerance in position units.'
      }
    ],
    moreRequired: ['capacity'],
    outputs: [
      {
        name: 'outputs',
        type: 'GPUPolygonOverlayOutput-like polygons',
        description: 'One tessellation polygon per building.'
      },
      {
        name: 'intermediates',
        type: '{samples, owners, fragments, fragmentCounts}',
        description: 'Sampled points and Voronoi fragments.'
      },
      {
        name: 'status',
        type: '{sampling, complete}',
        description: 'Sampling status and a completion flag.'
      },
      {
        name: 'provenance',
        type: '{segments, segmentBuildingIds}',
        description: 'Boundary segments and their owning buildings.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addBuildingTessellationRecipe} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'tessellation'});
// Wall \`segments\`, \`segmentBuildingIds\` and \`enclosure\` are graph views on \`graph\`.
const {outputs, status} = addBuildingTessellationRecipe(graph, {
  segments,
  segmentBuildingIds,
  buildingCount: 480,
  enclosure,
  sampleSpacing: 2,
  sampleCapacity: 100000,
  vertexTolerance: 1e-3,
  capacity: {intersections: 200000, nodedSegments: 400000, vertices: 400000, rings: 200000}
});
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});`,
    preview: {
      kind: 'tessellation',
      seed: 4136,
      caption: 'One cell per building, clipped to the block.'
    },
    related: ['voronoi-diagram', 'building-adjacency-recipe', 'polygon-overlay'],
    lensScenario: 'gpu-spatial-analysis.building-tessellation-recipe',
    reference: 'api/gpu-spatial-analysis/urban-ecology-lenses',
    maturity: 'stable'
  },
  {
    id: 'isovists-recipe',
    symbol: 'addIsovistsRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Isovists',
    summary:
      'Computes the visible area from each viewpoint among obstacles, as a polygon fan of rays.',
    explanation:
      'Best for visibility, openness and sightline studies in streets and plazas. Rays are cast counterclockwise from +X to the nearest obstacle within `maximumDistance`. Vertex sampling adds rays at obstacle corners.',
    dataTypes: {input: ['points', 'lines'], output: ['polygons', 'table']},
    useCases: ['measure', 'relate'],
    domains: ['urban', 'three-d'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Viewpoints.'
      },
      {
        name: 'segments',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Obstacle walls as (x0, y0, x1, y1).'
      },
      {name: 'rayCount', type: 'number', required: true, description: 'Rays per viewpoint.'},
      {
        name: 'maximumDistance',
        type: 'number',
        required: true,
        description: 'Longest visible distance.'
      },
      {
        name: 'sampling',
        type: '"vertices" | "uniform"',
        default: "'uniform'",
        description: 'Even angles, or add rays toward obstacle corners.'
      },
      {name: 'angularEpsilon', type: 'number', description: 'Angle nudge around corner rays.'},
      {name: 'tolerance', type: 'number', description: 'Geometric tolerance.'},
      {
        name: 'region',
        type: 'UrbanFreeSpaceRegion',
        description: 'Restrict viewpoints to free space.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: '{endpoints, distances, localMeasures, validity}',
        description: 'Ray hits, ray lengths, isovist measures and viewpoint validity.'
      },
      {
        name: 'provenance',
        type: '{positions, obstacles}',
        description: 'Resolved viewpoints and obstacle inputs.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addIsovistsRecipe} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'isovists'});
// \`viewpoints\` (float32x2) and wall \`segments\` (float32x4) are graph views on \`graph\`.
const {outputs} = addIsovistsRecipe(graph, {
  positions: viewpoints,
  segments,
  rayCount: 360,
  maximumDistance: 200,
  sampling: 'uniform'
});
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// outputs.endpoints are ray hits; outputs.localMeasures hold area and perimeter`,
    preview: {kind: 'polygons', seed: 4137, caption: 'What is visible from one street corner.'},
    related: ['visibility-graph-recipe', 'street-profiles-recipe'],
    lensScenario: 'gpu-spatial-analysis.isovists-recipe',
    reference: 'api/gpu-spatial-analysis/urban-ecology-lenses',
    maturity: 'stable'
  },
  {
    id: 'street-profiles-recipe',
    symbol: 'addStreetProfilesRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Street profiles',
    summary:
      'Measures distance and height of the first building on each side of every street sample.',
    explanation:
      'Best for canyon width, height-to-width ratio and frontage studies. Rays cast left and right of each sample along its normal. A side with no building stays range-censored and is never reported as open space.',
    dataTypes: {input: ['points', 'lines', 'table'], output: ['table']},
    useCases: ['measure'],
    domains: ['urban'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Street sample points.'
      },
      {
        name: 'normals',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Unit normal at every sample.'
      },
      {
        name: 'segments',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Facade segments as (x0, y0, x1, y1).'
      },
      {
        name: 'segmentBuildingIds',
        type: "GraphDataView<'uint32'>",
        required: true,
        description: 'Building id of every facade segment.'
      },
      {
        name: 'buildingHeights',
        type: "GraphDataView<'float32'>",
        required: true,
        description: 'Height of every building.'
      },
      {name: 'maximumDistance', type: 'number', required: true, description: 'Longest ray length.'},
      {
        name: 'sampleSpacing',
        type: 'number',
        required: true,
        description: 'Spacing used for frontage sampling.'
      },
      {
        name: 'streetSegment',
        type: "GraphDataView<'float32x4'>",
        description: 'Optional street segment per sample.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: '{profiles, buildings, canyon, validity}',
        description: 'Side distances, building ids, canyon measures and validity.'
      },
      {
        name: 'facades',
        type: '{lengths, frontage}',
        description: 'Facade lengths and frontage per sample.'
      },
      {
        name: 'provenance',
        type: '{positions, normals}',
        description: 'Sample positions and normals along each street.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addStreetProfilesRecipe} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'street-profiles'});
// Samples, facade \`segments\` and building columns are graph views on \`graph\`.
const {outputs} = addStreetProfilesRecipe(graph, {
  positions: samples,
  normals,
  segments,
  segmentBuildingIds,
  buildingHeights,
  maximumDistance: 60,
  sampleSpacing: 5
});
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// outputs.profiles: distance to the building on each side`,
    preview: {
      kind: 'lines',
      seed: 4138,
      caption: 'Perpendicular rays from a street to its facades.'
    },
    related: ['isovists-recipe', 'building-adjacency-recipe', 'visibility-graph-recipe'],
    lensScenario: 'gpu-spatial-analysis.street-profiles-recipe',
    reference: 'api/gpu-spatial-analysis/urban-ecology-lenses',
    maturity: 'stable'
  },
  {
    id: 'visibility-graph-recipe',
    symbol: 'addVisibilityGraphRecipe',
    kind: 'recipe',
    importPath: IMPORT_PATH,
    title: 'Visibility graph',
    summary:
      'Links every pair of mutually visible points among obstacles and derives graph metrics.',
    explanation:
      'Best for space syntax: integration, choice and depth over a plaza or building plan. Closed obstacles block sightlines, and visible pairs become edges within `maximumDistance`. Edge capacity bounds the result.',
    dataTypes: {input: ['points', 'lines'], output: ['network', 'table']},
    useCases: ['relate', 'measure'],
    domains: ['urban', 'transport'],
    params: [
      {
        name: 'positions',
        type: "GraphDataView<'float32x2'>",
        required: true,
        description: 'Candidate viewpoints.'
      },
      {
        name: 'segments',
        type: "GraphDataView<'float32x4'>",
        required: true,
        description: 'Obstacle walls as (x0, y0, x1, y1).'
      },
      {name: 'maximumDistance', type: 'number', required: true, description: 'Longest sightline.'},
      {
        name: 'edgeCapacity',
        type: 'number',
        required: true,
        description: 'Upper bound on visible pairs.'
      },
      {name: 'tolerance', type: 'number', description: 'Geometric tolerance.'},
      {
        name: 'region',
        type: 'UrbanFreeSpaceRegion',
        description: 'Restrict viewpoints to free space.'
      },
      {
        name: 'id',
        type: 'string',
        default: "'visibility-graph'",
        description: 'Prefix for graph resources.'
      }
    ],
    outputs: [
      {
        name: 'outputs',
        type: '{edges, adjacency, metrics, integration, choice}',
        description: 'Visible pairs, adjacency lists and per-viewpoint graph measures.'
      },
      {
        name: 'status',
        type: "GraphDataView<'uint32x4'>",
        description: 'Completeness and overflow words.'
      },
      {
        name: 'provenance',
        type: '{positions, obstacles}',
        description: 'Resolved viewpoints and obstacle inputs.'
      }
    ],
    example: `import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {addVisibilityGraphRecipe} from '${IMPORT_PATH}';

const graph = new GPUCommandGraph(device, {id: 'visibility'});
// \`grid\` (float32x2 points) and wall \`segments\` (float32x4) are graph views on \`graph\`.
const {outputs, status} = addVisibilityGraphRecipe(graph, {
  positions: grid,
  segments,
  maximumDistance: 120,
  edgeCapacity: 500000
});
const compiled = await graph.compileAsync();
compiled.encode(device.commandEncoder, {parameters: undefined});
// outputs.edges lists visible pairs; outputs.integration scores each point`,
    preview: {kind: 'network', seed: 4139, caption: 'Sightlines between points on a plaza.'},
    related: ['isovists-recipe', 'street-profiles-recipe'],
    lensScenario: 'gpu-spatial-analysis.visibility-graph-recipe',
    reference: 'api/gpu-spatial-analysis/urban-ecology-lenses',
    maturity: 'stable'
  }
];
