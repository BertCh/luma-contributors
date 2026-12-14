// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validatePositiveParameter} from '../modal-sampling';

// Seven sectors keep the rings quasi-uniform and preserve each of the first
// three angular doublets under the discrete rotation by 2π/7.
const DISK_SECTOR_COUNT = 7;

/** Conforming planar mesh with packed xy positions in metres and zero-based node indices. */
export interface TriangleMesh2D {
  nodePositions: Float64Array;
  nodeCount: number;
  elementNodeCount: 3 | 6;
  /** Counter-clockwise corners followed, for P2, by edge nodes 01, 12, 20. */
  elements: Uint32Array;
  elementCount: number;
  /** All nodes on exterior edges, including P2 edge nodes. */
  boundaryNodes: Uint32Array;
}

/** Creates a quasi-uniform P1 disk with concentric rings and radius and centre in metres. */
export function createDiskTriangleMesh(options: {
  radius: number;
  ringCount: number;
  center?: readonly [number, number];
}): TriangleMesh2D {
  const {radius, ringCount, center = [0, 0]} = options;
  validatePositiveParameter(radius, 'Disk triangle mesh radius');
  if (!center.every(Number.isFinite)) {
    throw new RangeError('Disk triangle mesh center must be finite.');
  }
  const elementCount = DISK_SECTOR_COUNT * ringCount ** 2;
  if (!Number.isSafeInteger(ringCount) || ringCount < 1 || 3 * elementCount > 0xffffffff) {
    throw new RangeError(
      'Disk triangle mesh ringCount must be a positive integer fitting the connectivity array.'
    );
  }
  const nodeCount = 1 + (DISK_SECTOR_COUNT * ringCount * (ringCount + 1)) / 2;
  const nodePositions = new Float64Array(2 * nodeCount);
  const elements = new Uint32Array(3 * elementCount);
  nodePositions.set(center);
  let elementOffset = 0;
  for (let ring = 1; ring <= ringCount; ring++) {
    const innerCount = DISK_SECTOR_COUNT * (ring - 1);
    const outerStart = 1 + (innerCount * ring) / 2;
    const outerCount = DISK_SECTOR_COUNT * ring;
    const ringRadius = radius * (ring / ringCount);
    for (let angleIndex = 0; angleIndex < outerCount; angleIndex++) {
      const angle = 2 * Math.PI * (angleIndex / outerCount);
      const offset = 2 * (outerStart + angleIndex);
      nodePositions[offset] = center[0] + ringRadius * Math.cos(angle);
      nodePositions[offset + 1] = center[1] + ringRadius * Math.sin(angle);
    }

    // Each sector has one more outer edge than inner edge. Join the radial
    // endpoints and alternate advances along the two rings within each sector.
    const innerStart = outerStart - innerCount;
    for (let sector = 0; sector < DISK_SECTOR_COUNT; sector++) {
      for (let edge = 0; edge < ring; edge++) {
        const outerIndex = sector * ring + edge;
        const innerIndex = sector * (ring - 1) + edge;
        const outer = outerStart + outerIndex;
        const outerNext = outerStart + ((outerIndex + 1) % outerCount);
        const inner = ring === 1 ? 0 : innerStart + (innerIndex % innerCount);
        elements[elementOffset++] = inner;
        elements[elementOffset++] = outer;
        elements[elementOffset++] = outerNext;
        if (edge < ring - 1) {
          elements[elementOffset++] = inner;
          elements[elementOffset++] = outerNext;
          elements[elementOffset++] = innerStart + ((innerIndex + 1) % innerCount);
        }
      }
    }
  }
  const boundaryCount = DISK_SECTOR_COUNT * ringCount;
  const boundaryNodes = Uint32Array.from(
    {length: boundaryCount},
    (_, index) => nodeCount - boundaryCount + index
  );
  return {nodePositions, nodeCount, elementNodeCount: 3, elements, elementCount, boundaryNodes};
}

/** Adds shared P2 edge nodes, preserving input indices. An optional radius in metres projects
 * exterior edge midpoints onto a circle. The centre defaults to the mean of the boundary nodes,
 * which is the circle centre for an evenly spaced rim. An existing P2 mesh is returned as supplied. */
export function convertToQuadraticTriangleMesh(
  mesh: TriangleMesh2D,
  options: {curvedBoundaryRadius?: number; center?: readonly [number, number]} = {}
): TriangleMesh2D {
  validateTriangleMesh(mesh);
  if (mesh.elementNodeCount === 6) {
    return mesh;
  }
  const positions = Array.from(mesh.nodePositions);
  const elements = new Uint32Array(6 * mesh.elementCount);
  const edges = new Map<string, {node: number; uses: number; first: number; second: number}>();
  for (let element = 0; element < mesh.elementCount; element++) {
    const source = 3 * element;
    const target = 6 * element;
    elements.set(mesh.elements.subarray(source, source + 3), target);
    for (let corner = 0; corner < 3; corner++) {
      const first = mesh.elements[source + corner];
      const second = mesh.elements[source + ((corner + 1) % 3)];
      const key = first < second ? `${first}:${second}` : `${second}:${first}`;
      let edge = edges.get(key);
      if (edge) {
        if (++edge.uses > 2) {
          throw new RangeError('A triangle edge is shared by more than two elements.');
        }
      } else {
        edge = {node: positions.length / 2, uses: 1, first, second};
        edges.set(key, edge);
        positions.push(
          positions[2 * first] / 2 + positions[2 * second] / 2,
          positions[2 * first + 1] / 2 + positions[2 * second + 1] / 2
        );
      }
      elements[target + 3 + corner] = edge.node;
    }
  }
  const boundaryNodes = new Set(mesh.boundaryNodes);
  if (options.curvedBoundaryRadius !== undefined) {
    validatePositiveParameter(options.curvedBoundaryRadius, 'curvedBoundaryRadius');
  }
  const center = options.center ?? computeBoundaryCenter(mesh);
  if (!center.every(Number.isFinite)) {
    throw new RangeError('Triangle mesh circle center must be finite.');
  }
  for (const {node, uses, first, second} of edges.values()) {
    if (uses === 1) {
      boundaryNodes.add(first);
      boundaryNodes.add(second);
      boundaryNodes.add(node);
      if (options.curvedBoundaryRadius !== undefined) {
        const offset = 2 * node;
        const x = positions[offset] - center[0];
        const y = positions[offset + 1] - center[1];
        const distance = Math.hypot(x, y);
        validatePositiveParameter(distance, 'Boundary midpoint distance from circle center');
        positions[offset] = center[0] + options.curvedBoundaryRadius * (x / distance);
        positions[offset + 1] = center[1] + options.curvedBoundaryRadius * (y / distance);
      }
    }
  }
  return {
    nodePositions: Float64Array.from(positions),
    nodeCount: positions.length / 2,
    elements,
    elementNodeCount: 6,
    elementCount: mesh.elementCount,
    boundaryNodes: Uint32Array.from(boundaryNodes)
  };
}

function computeBoundaryCenter(mesh: TriangleMesh2D): readonly [number, number] {
  let x = 0;
  let y = 0;
  const count = mesh.boundaryNodes.length;
  for (const node of mesh.boundaryNodes) {
    x += mesh.nodePositions[2 * node] / count;
    y += mesh.nodePositions[2 * node + 1] / count;
  }
  return [x, y];
}

/** Validates finite planar coordinates in metres and the packed connectivity and index ranges. @internal */
export function validateTriangleMesh(mesh: TriangleMesh2D): void {
  const {nodeCount, nodePositions, elementCount, elementNodeCount, elements, boundaryNodes} = mesh;
  if (
    !Number.isSafeInteger(nodeCount) ||
    nodeCount < 0 ||
    nodePositions.length !== 2 * nodeCount ||
    !nodePositions.every(Number.isFinite) ||
    !Number.isSafeInteger(elementCount) ||
    elementCount < 0 ||
    (elementNodeCount !== 3 && elementNodeCount !== 6) ||
    elements.length !== elementCount * elementNodeCount ||
    elements.some(node => node >= nodeCount) ||
    boundaryNodes.some(node => node >= nodeCount)
  ) {
    throw new RangeError(
      'Triangle mesh needs finite xy positions and matching, in-range connectivity.'
    );
  }
}
