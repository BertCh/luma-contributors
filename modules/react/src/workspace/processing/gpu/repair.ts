// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {coordEach} from '@turf/meta';
import {
  GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK,
  GPUMakeValid
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapFeature} from '../../../map/features';
import type {Coordinate} from '../../../map/projection';
import type {ToolImplementation, ToolInput, ToolRun} from '../types';
import {
  packTopologyGeometry,
  planRepair,
  planValidity,
  readGeometryIssues,
  readTopologyStatus,
  requireTopologyDevice,
  runTopologyGraph,
  splitGeometryRows,
  supportsTopology,
  type TopologyAdmissionInput,
  topologyResult,
  uploadTopologyGeometry
} from './gv-3-geometry';
import {getFloat32Summary} from './gv-7-precision';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTORS = ['GPUMakeValid', 'GPUGeometryValidity'] as const;
const VERTEX_TOLERANCE = Math.fround(1e-9);
const ELEVATION_REPAIR_ISSUE =
  'WebGPU repair accepts two-dimensional coordinates. Choose CPU to retain extra ordinates.';

function hasExtraOrdinates({layer, rows}: Pick<ToolInput, 'layer' | 'rows'>) {
  return rows.some(row => {
    const feature = layer.features[row];
    if (!feature) return false;
    let extraOrdinates = false;
    coordEach(feature, position => {
      if (position.length > 2) {
        extraOrdinates = true;
        return false;
      }
      return undefined;
    });
    return extraOrdinates;
  });
}

function planPolygonRepair(input: TopologyAdmissionInput) {
  const {batches, origin} = splitGeometryRows(input);
  const batch = batches[0];
  if (batches.length !== 1 || batch.kind !== 'polygon' || !batch.rings || !origin)
    throw new RangeError(
      'WebGPU repair requires polygons with rings. Choose CPU for other geometry.'
    );
  if (hasExtraOrdinates(input)) throw new RangeError(ELEVATION_REPAIR_ISSUE);
  return {batch, origin, plan: planRepair(input.device, batch.vertices, batch.rings)};
}

type RepairedFaces = {
  sourceIds: Uint32Array;
  polygonOffsets: Uint32Array;
  ringOffsets: Uint32Array;
  vertices: Float32Array;
};

export function assembleRepairedFeatures(
  input: Pick<ToolRun, 'layer' | 'rows'>,
  origin: Coordinate,
  {sourceIds, polygonOffsets, ringOffsets, vertices}: RepairedFaces
) {
  const polygons = input.rows.map(() => [] as number[][][][]);
  for (const [face, source] of sourceIds.entries()) {
    if (source >= polygons.length) throw new Error('GPUMakeValid returned an unknown source row.');
    const firstRing = polygonOffsets[face];
    const lastRing = polygonOffsets[face + 1];
    if (!(firstRing < lastRing && lastRing < ringOffsets.length))
      throw new Error('GPUMakeValid returned incomplete polygon offsets.');
    const rings = [];
    for (let ring = firstRing; ring < lastRing; ring++) {
      const start = ringOffsets[ring];
      const end = ringOffsets[ring + 1];
      if (!(start + 3 <= end && end <= vertices.length / 2))
        throw new Error('GPUMakeValid returned incomplete ring offsets.');
      const positions = [];
      for (let vertex = start; vertex < end; vertex++) {
        const longitude = vertices[2 * vertex] + origin[0];
        const latitude = vertices[2 * vertex + 1] + origin[1];
        if (!Number.isFinite(longitude) || !Number.isFinite(latitude))
          throw new Error('GPUMakeValid returned a non-finite vertex.');
        // The translated float32 frame can round the WGS84 extrema slightly out of range.
        positions.push([
          Math.max(-180, Math.min(180, longitude)),
          Math.max(-90, Math.min(90, latitude))
        ]);
      }
      const first = positions[0];
      const last = positions[positions.length - 1];
      if (first[0] !== last[0] || first[1] !== last[1]) positions.push([...first]);
      if (positions.length < 4) throw new Error('GPUMakeValid returned a short ring.');
      rings.push(positions);
    }
    polygons[source].push(rings);
  }
  return input.rows.map((row, index): MapFeature => {
    const parts = polygons[index];
    if (!parts.length)
      throw new Error(
        `Unable to produce valid geometry at row ${row + 1}. Check the source geometry or choose CPU.`
      );
    const feature = input.layer.features[row];
    return {
      ...feature,
      bbox: undefined,
      geometry:
        parts.length === 1 && feature.geometry.type !== 'MultiPolygon'
          ? {type: 'Polygon', coordinates: parts[0]}
          : {type: 'MultiPolygon', coordinates: parts}
    };
  });
}

function runRepairPass(
  device: Device,
  signal: AbortSignal,
  packed: Extract<ReturnType<typeof packTopologyGeometry>, {kind: 'polygons'}>,
  {intersectionCapacity, segments, directedEdges, outputVertices}: ReturnType<typeof planRepair>
): Promise<RepairedFaces | undefined> {
  return runTopologyGraph(
    device,
    signal,
    'atlas-make-valid',
    storage => {
      const {graph, output} = storage;
      const scratch = (name: string, length = 1) =>
        createTransientView(graph, name, 'uint32', length);
      function stageStatus(name: string) {
        const overflow = output(name + '-overflow', 'uint32');
        const candidateOverflow = output(name + '-candidate-overflow', 'uint32');
        return {
          overflow,
          candidateOverflow,
          views: {
            count: scratch(name + '-count'),
            requiredCount: scratch(name + '-required'),
            overflow: overflow.view,
            candidateOverflow: candidateOverflow.view
          }
        };
      }
      const noding = stageStatus('noding');
      const edges = stageStatus('directed');
      const count = output('face-count', 'uint32');
      const overflow = output('face-overflow', 'uint32');
      const candidateOverflow = output('face-candidate-overflow', 'uint32');
      const uncertainCount = output('uncertain-count', 'uint32');
      const polygonOffsets = output('result-polygons', 'uint32', directedEdges + 1);
      const ringOffsets = output('result-rings', 'uint32', directedEdges + 1);
      const sourceIds = output('result-sources', 'uint32', directedEdges);
      const vertices = output('result-vertices', 'float32x2', outputVertices);
      graph.add(
        new GPUMakeValid({
          polygons: uploadTopologyGeometry(storage, 'input', packed),
          intersectionCapacity,
          precision: {
            vertexTolerance: VERTEX_TOLERANCE,
            predicates: 'exact-or-uncertain',
            storage: 'float32'
          },
          output: {
            nodedSegments: {
              endpoints: createTransientView(graph, 'segments', 'float32x4', segments),
              sourceFeatureIds: scratch('segment-features', segments),
              sourceRingIds: scratch('segment-rings', segments),
              sourceEdgeIds: scratch('segment-edges', segments),
              sourceStartParameters: createTransientView(
                graph,
                'segment-starts',
                'float32',
                segments
              ),
              sourceEndParameters: createTransientView(graph, 'segment-ends', 'float32', segments),
              status: noding.views
            },
            directedEdges: {
              endpoints: createTransientView(graph, 'directed-edges', 'float32x4', directedEdges),
              sourceSegmentIds: scratch('directed-segments', directedEdges),
              sourceFeatureIds: scratch('directed-features', directedEdges),
              twinIds: scratch('directed-twins', directedEdges),
              ringIds: scratch('directed-rings', directedEdges),
              flags: scratch('directed-flags', directedEdges),
              status: edges.views
            },
            polygons: {
              kind: 'polygons',
              featureOffsets: scratch('result-features', directedEdges + 1),
              polygonOffsets: polygonOffsets.view,
              ringOffsets: ringOffsets.view,
              sourceIds: sourceIds.view,
              positions: vertices.view
            },
            diagnostics: {
              edgeClasses: scratch('edge-classes', segments),
              closedRingCount: scratch('closed-rings'),
              openChainCount: scratch('open-chains'),
              cutEdgeCount: scratch('cut-edges'),
              dangleCount: scratch('dangles'),
              unusedEdgeCount: scratch('unused-edges')
            },
            status: {
              count: count.view,
              requiredRingCount: scratch('required-rings'),
              overflow: overflow.view,
              candidateOverflow: candidateOverflow.view,
              uncertainCount: uncertainCount.view
            }
          }
        })
      );
      return {
        statusBuffers: [
          count.buffer,
          uncertainCount.buffer,
          noding.candidateOverflow.buffer,
          noding.overflow.buffer,
          edges.candidateOverflow.buffer,
          edges.overflow.buffer,
          candidateOverflow.buffer,
          overflow.buffer
        ],
        polygonOffsets,
        ringOffsets,
        sourceIds,
        vertices
      };
    },
    async outputs => {
      const status = await readTopologyStatus(device, signal, outputs.statusBuffers);
      const faceCount = status.getUint32(0, true);
      checkStatusWord(status.getUint32(4, true), 'GPUMakeValid uncertain predicates (choose CPU)');
      // Noding may exhaust the intersections table on shared edges between source polygons.
      // The delegated overflow flags can also be set in this pass. Discard every output and retry.
      if (status.getUint32(8, true) === 1) return undefined;
      checkStatusWord(status.getUint32(8, true), 'GPUMakeValid noding candidates (choose CPU)');
      const labels = [
        `noded segment capacity (${segments} segments)`,
        'directed edge candidates',
        `directed edge capacity (${directedEdges} edges)`,
        'polygon candidates',
        `polygon capacity (${directedEdges} rings and ${outputVertices} vertices)`
      ];
      labels.forEach((label, index) =>
        checkStatusWord(
          status.getUint32((index + 3) * 4, true),
          `GPUMakeValid ${label} (choose CPU)`
        )
      );
      if (faceCount > directedEdges) throw new Error('GPUMakeValid returned too many faces.');
      const polygonOffsets = await readUint32Buffer(
        outputs.polygonOffsets.buffer,
        signal,
        faceCount + 1
      );
      const ringCount = polygonOffsets[faceCount];
      if (ringCount > directedEdges) throw new Error('GPUMakeValid returned too many rings.');
      const ringOffsets = await readUint32Buffer(outputs.ringOffsets.buffer, signal, ringCount + 1);
      const vertexCount = ringOffsets[ringCount];
      if (vertexCount > outputVertices) throw new Error('GPUMakeValid returned too many vertices.');
      const vertices = await readFloat32Buffer(outputs.vertices.buffer, signal, vertexCount * 2);
      const sourceIds = await readUint32Buffer(outputs.sourceIds.buffer, signal, faceCount);
      return {polygonOffsets, ringOffsets, sourceIds, vertices};
    }
  );
}

export default {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU rebuilds faces using even–odd fill, which can keep both lobes of a self-crossing ring. It stores repaired coordinates in float32 and matches vertices within one billionth of a degree.',
  supports(input: TopologyAdmissionInput) {
    return supportsTopology(input, () => planPolygonRepair(input));
  },
  async run(input) {
    const device = requireTopologyDevice(input);
    const {signal, progress} = input;
    progress?.(0, 'Packing polygons for WebGPU repair');
    const {batch, origin, plan: initialPlan} = planPolygonRepair(input);
    let plan = initialPlan;
    const packed = packTopologyGeometry(batch, origin);
    if (packed.kind !== 'polygons') throw new Error('Choose polygons to repair.');

    progress?.(0.3, 'Rebuilding polygon faces on WebGPU');
    let faces = await runRepairPass(device, signal, packed, plan);
    while (!faces) {
      signal.throwIfAborted();
      const {intersectionCapacity, maximumIntersectionCapacity} = plan;
      if (intersectionCapacity >= maximumIntersectionCapacity)
        throw new RangeError(
          `GPUMakeValid exceeds the ${maximumIntersectionCapacity.toLocaleString()} intersection limit. Filter or choose CPU.`
        );
      progress?.(0.5, 'Retrying polygon repair with more intersection capacity');
      plan = planRepair(
        device,
        batch.vertices,
        batch.rings,
        Math.min(intersectionCapacity * 2, maximumIntersectionCapacity)
      );
      faces = await runRepairPass(device, signal, packed, plan);
    }
    const features = assembleRepairedFeatures(input, origin, faces);
    signal.throwIfAborted();
    progress?.(0.85, 'Checking the repaired polygon parts on WebGPU');
    // The contributor emits independently valid faces. Faces from one source row can still
    // share an edge, which would make their assembled MultiPolygon invalid.
    const repairedInput = {
      ...input,
      layer: {...input.layer, features},
      rows: features.map((_, row) => row)
    };
    const [repairedBatch] = splitGeometryRows(repairedInput).batches;
    const validityCapacity = planValidity(device, repairedBatch);
    const repairedGeometry = packTopologyGeometry(repairedBatch, origin);
    const codes = await readGeometryIssues(device, signal, repairedGeometry, validityCapacity);
    const invalid = codes.findIndex(code => (code & GPU_GEOMETRY_VALIDITY_STRUCTURAL_MASK) !== 0);
    if (invalid >= 0)
      throw new Error(
        `Unable to produce valid geometry at row ${input.rows[invalid] + 1}. Choose CPU for this repair.`
      );
    progress?.(1, 'Repaired polygon geometry');
    return {
      ...topologyResult(input, 'Repair polygons', CONTRIBUTORS, features),
      summary: getFloat32Summary(input.layer)
    };
  }
} satisfies ToolImplementation;
