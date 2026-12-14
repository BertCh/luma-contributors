// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createUnitQuadrature} from '../modal-sampling';
import {
  computeRadiationDampingRatios,
  computeRadiationWeightsFromMoments,
  type RadiationOptions
} from '../radiation';
import {computeBesselJ} from '../special-functions';
import {createAxisymmetricElementSample, evaluateQuadraticBasis} from './axisymmetric-element';
import type {AxisymmetricMeridianMode} from './axisymmetric-order';
import type {AxisymmetricSectionMesh} from './axisymmetric-section-mesh';
import {createAxisymmetricSectionSearch} from './axisymmetric-section-search';

/** One angular orientation, its frequency in Hz and its kg⁻¹ᐟ² displacement coefficients. @internal */
export interface AxisymmetricSurfaceMode extends AxisymmetricMeridianMode {
  circumferentialOrder: number;
  orientation: 'cosine' | 'sine';
}

interface BoundarySample {
  radius: number;
  height: number;
  radialTangent: number;
  axialTangent: number;
  basis: Float64Array;
}

const QUADRATURE = createUnitQuadrature(4);
const AIR = {airDensity: 1.204, speedOfSound: 343, listenerDistance: 1} satisfies RadiationOptions;

function evaluateBoundary(
  section: AxisymmetricSectionMesh,
  edgeOffset: number,
  coordinate: number,
  sample: BoundarySample
): void {
  const {boundaryEdges, nodePositions} = section;
  const start = 2 * boundaryEdges[edgeOffset];
  const middle = 2 * boundaryEdges[edgeOffset + 1];
  const end = 2 * boundaryEdges[edgeOffset + 2];
  const middleRadius = nodePositions[middle] - nodePositions[start];
  const middleHeight = nodePositions[middle + 1] - nodePositions[start + 1];
  const endRadius = nodePositions[end] - nodePositions[start];
  const endHeight = nodePositions[end + 1] - nodePositions[start + 1];
  const {basis} = sample;
  evaluateQuadraticBasis(coordinate, basis);
  sample.radius = nodePositions[start] + basis[1] * middleRadius + basis[2] * endRadius;
  sample.height = nodePositions[start + 1] + basis[1] * middleHeight + basis[2] * endHeight;
  sample.radialTangent = basis[4] * middleRadius + basis[5] * endRadius;
  sample.axialTangent = basis[4] * middleHeight + basis[5] * endHeight;
}

function createBoundarySample(): BoundarySample {
  return {radius: 0, height: 0, radialTangent: 0, axialTangent: 0, basis: new Float64Array(6)};
}

function computeBoundaryNodeNormals(section: AxisymmetricSectionMesh): Float64Array {
  const normals = new Float64Array(section.nodePositions.length);
  const sample = createBoundarySample();
  for (let edgeOffset = 0; edgeOffset < section.boundaryEdges.length; edgeOffset += 3) {
    for (let localNode = 0; localNode < 3; localNode++) {
      evaluateBoundary(section, edgeOffset, localNode / 2, sample);
      const length = Math.hypot(sample.radialTangent, sample.axialTangent);
      const nodeOffset = 2 * section.boundaryEdges[edgeOffset + localNode];
      normals[nodeOffset] += sample.axialTangent / length;
      normals[nodeOffset + 1] -= sample.radialTangent / length;
    }
  }
  for (let offset = 0; offset < normals.length; offset += 2) {
    const length = Math.hypot(normals[offset], normals[offset + 1]);
    if (length > 0) {
      normals[offset] /= length;
      normals[offset + 1] /= length;
    }
  }
  return normals;
}

function findNearestBoundary(
  section: AxisymmetricSectionMesh,
  radius: number,
  height: number,
  sample: BoundarySample,
  normal: Float64Array
): void {
  const {boundaryEdges, nodePositions} = section;
  let bestDistance = Infinity;
  for (let edgeOffset = 0; edgeOffset < boundaryEdges.length; edgeOffset += 3) {
    const start = 2 * boundaryEdges[edgeOffset];
    const middle = 2 * boundaryEdges[edgeOffset + 1];
    const end = 2 * boundaryEdges[edgeOffset + 2];
    const radialStart = nodePositions[start];
    const axialStart = nodePositions[start + 1];
    const radialSpan = nodePositions[end] - radialStart;
    const axialSpan = nodePositions[end + 1] - axialStart;
    const radialCurvature = 4 * (radialSpan - 2 * (nodePositions[middle] - radialStart));
    const axialCurvature = 4 * (axialSpan - 2 * (nodePositions[middle + 1] - axialStart));
    let coordinate = Math.max(
      0,
      Math.min(
        1,
        ((radius - radialStart) * radialSpan + (height - axialStart) * axialSpan) /
          (radialSpan ** 2 + axialSpan ** 2)
      )
    );
    for (let iteration = 0; iteration < 8; iteration++) {
      evaluateBoundary(section, edgeOffset, coordinate, sample);
      const radialError = sample.radius - radius;
      const axialError = sample.height - height;
      const curvature =
        sample.radialTangent ** 2 +
        sample.axialTangent ** 2 +
        radialError * radialCurvature +
        axialError * axialCurvature;
      if (!(curvature > 0)) {
        break;
      }
      const next = Math.max(
        0,
        Math.min(
          1,
          coordinate -
            (sample.radialTangent * radialError + sample.axialTangent * axialError) / curvature
        )
      );
      const change = Math.abs(next - coordinate);
      coordinate = next;
      if (change < 1e-10) {
        break;
      }
    }
    for (let candidateIndex = 0; candidateIndex < 3; candidateIndex++) {
      evaluateBoundary(
        section,
        edgeOffset,
        candidateIndex === 2 ? coordinate : candidateIndex,
        sample
      );
      const distance = (sample.radius - radius) ** 2 + (sample.height - height) ** 2;
      if (distance < bestDistance) {
        bestDistance = distance;
        const length = Math.hypot(sample.radialTangent, sample.axialTangent);
        normal[0] = sample.axialTangent / length;
        normal[1] = -sample.radialTangent / length;
      }
    }
  }
}

/** Samples kg⁻¹ᐟ² Cartesian displacements and outward normal projections at vertices in metres. @internal */
export function sampleAxisymmetricVertices(
  section: AxisymmetricSectionMesh,
  modes: AxisymmetricSurfaceMode[],
  angularDivisions: number,
  vertexPositions?: Float32Array
): {
  vertexPositions: Float32Array;
  modeShapes: Float32Array;
  modeShapeVectors: Float32Array;
  displacementDirections: Float32Array;
} {
  const normals = computeBoundaryNodeNormals(section);
  const nodeSamples: number[] = [];
  const positions =
    vertexPositions ?? createRevolvedPositions(section, normals, angularDivisions, nodeSamples);
  if (positions.length % 3 !== 0) {
    throw new RangeError('vertexPositions must contain complete xyz triples.');
  }
  const modeShapes = new Float32Array((positions.length / 3) * modes.length);
  const modeShapeVectors = new Float32Array(positions.length * modes.length);
  const displacementDirections = new Float32Array(positions.length);
  const sample = createAxisymmetricElementSample();
  const boundary = createBoundarySample();
  const nearestNormal = new Float64Array(2);
  let coordinateScale = 0;
  for (const coordinate of section.nodePositions) {
    coordinateScale = Math.max(coordinateScale, Math.abs(coordinate));
  }
  const tolerance = 2e-7 * coordinateScale;
  const search = vertexPositions ? createAxisymmetricSectionSearch(section, tolerance) : undefined;

  for (let vertexIndex = 0; vertexIndex < positions.length / 3; vertexIndex++) {
    const offset = 3 * vertexIndex;
    const x = positions[offset];
    const y = positions[offset + 1];
    const height = positions[offset + 2];
    const radius = Math.hypot(x, y);
    const angle = Math.atan2(y, x);
    const angleCosine = radius ? x / radius : 1;
    const angleSine = radius ? y / radius : 0;
    const node = nodeSamples[vertexIndex];
    let elementOffset = 0;
    let normalRadius = normals[2 * node];
    let normalHeight = normals[2 * node + 1];
    if (search) {
      if (!Number.isFinite(radius) || !Number.isFinite(height)) {
        throw new RangeError(
          `vertexPositions contains a non-finite vertex at index ${vertexIndex}.`
        );
      }
      elementOffset = search(radius, height, sample);
      if (elementOffset < 0) {
        throw new RangeError(`vertexPositions vertex ${vertexIndex} is outside the meridian mesh.`);
      }
      findNearestBoundary(section, radius, height, boundary, nearestNormal);
      normalRadius = nearestNormal[0];
      normalHeight = nearestNormal[1];
    }
    if (radius === 0 && Math.abs(normalHeight) > Math.abs(normalRadius)) {
      normalRadius = 0;
      normalHeight = Math.sign(normalHeight);
    }
    displacementDirections[offset] = normalRadius * angleCosine;
    displacementDirections[offset + 1] = normalRadius * angleSine;
    displacementDirections[offset + 2] = normalHeight;
    for (let modeIndex = 0; modeIndex < modes.length; modeIndex++) {
      const mode = modes[modeIndex];
      const {displacements, circumferentialOrder, orientation} = mode;
      let radial = 0;
      let tangential = 0;
      let axial = 0;
      if (search) {
        for (let localNode = 0; localNode < 9; localNode++) {
          const component = 3 * section.elements[elementOffset + localNode];
          const weight = sample.shape[localNode];
          radial += weight * displacements[component];
          tangential += weight * displacements[component + 1];
          axial += weight * displacements[component + 2];
        }
      } else {
        radial = displacements[3 * node];
        tangential = displacements[3 * node + 1];
        axial = displacements[3 * node + 2];
      }
      const harmonicCosine = Math.cos(circumferentialOrder * angle);
      const harmonicSine = Math.sin(circumferentialOrder * angle);
      const axialFactor = orientation === 'cosine' ? harmonicCosine : harmonicSine;
      const tangentialFactor =
        circumferentialOrder === 0 ? 1 : orientation === 'cosine' ? harmonicSine : -harmonicCosine;
      radial *= axialFactor;
      tangential *= tangentialFactor;
      axial *= axialFactor;
      const shapeIndex = vertexIndex * modes.length + modeIndex;
      modeShapes[shapeIndex] = normalRadius * radial + normalHeight * axial;
      modeShapeVectors[3 * shapeIndex] = angleCosine * radial - angleSine * tangential;
      modeShapeVectors[3 * shapeIndex + 1] = angleSine * radial + angleCosine * tangential;
      modeShapeVectors[3 * shapeIndex + 2] = axial;
    }
  }
  return {vertexPositions: positions, modeShapes, modeShapeVectors, displacementDirections};
}

function createRevolvedPositions(
  section: AxisymmetricSectionMesh,
  normals: Float64Array,
  angularDivisions: number,
  nodeSamples: number[]
): Float32Array {
  const positions: number[] = [];
  for (let nodeIndex = 0; nodeIndex < section.nodePositions.length / 2; nodeIndex++) {
    if (normals[2 * nodeIndex] === 0 && normals[2 * nodeIndex + 1] === 0) {
      continue;
    }
    const radius = section.nodePositions[2 * nodeIndex];
    const height = section.nodePositions[2 * nodeIndex + 1];
    const count = radius === 0 ? 1 : angularDivisions;
    for (let angleIndex = 0; angleIndex < count; angleIndex++) {
      const angle = (2 * Math.PI * angleIndex) / count;
      positions.push(radius * Math.cos(angle), radius * Math.sin(angle), height);
      nodeSamples.push(nodeIndex);
    }
  }
  return Float32Array.from(positions);
}

/**
 * Approximates free-field radiation with a simple-source layer driven by the outward
 * normal displacement. Orders 0 and 1 use the compact monopole and dipole moments.
 * Higher orders use the finite-wavelength far-field integral and average squared
 * pressure over the sphere. Weights are pressure amplitude at 1 m per modal velocity.
 * Radiation damping follows from the same source power, capped at a damping ratio of 0.05.
 * This approximation omits scattering and the surface pressure layer.
 * @internal
 */
export function computeAxisymmetricRadiation(
  section: AxisymmetricSectionMesh,
  modes: AxisymmetricSurfaceMode[],
  frequencies: Float64Array
): {radiationWeights: Float64Array; radiationDamping: Float64Array} {
  const modeCount = modes.length;
  if (modeCount === 0) {
    return {radiationWeights: new Float64Array(0), radiationDamping: new Float64Array(0)};
  }
  const ringCount = (section.boundaryEdges.length / 3) * QUADRATURE.nodes.length;
  const ringRadii = new Float64Array(ringCount);
  const ringHeights = new Float64Array(ringCount);
  const ringVolumes = new Float64Array(ringCount * modeCount);
  const heightOrigin = section.nodePositions[1] ?? 0;
  const sample = createBoundarySample();
  let totalArea = 0;
  let heightMoment = 0;
  let radialExtent = 0;
  let axialExtent = 0;
  let ringIndex = 0;
  for (let edgeOffset = 0; edgeOffset < section.boundaryEdges.length; edgeOffset += 3) {
    for (let quadratureIndex = 0; quadratureIndex < QUADRATURE.nodes.length; quadratureIndex++) {
      evaluateBoundary(section, edgeOffset, QUADRATURE.nodes[quadratureIndex], sample);
      const length = Math.hypot(sample.radialTangent, sample.axialTangent);
      const area = 2 * Math.PI * sample.radius * length * QUADRATURE.weights[quadratureIndex];
      const normalRadius = sample.axialTangent / length;
      const normalHeight = -sample.radialTangent / length;
      const height = sample.height - heightOrigin;
      ringRadii[ringIndex] = sample.radius;
      ringHeights[ringIndex] = height;
      totalArea += area;
      heightMoment += area * height;
      radialExtent = Math.max(radialExtent, sample.radius);
      axialExtent = Math.max(axialExtent, Math.abs(height));
      for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
        const {displacements} = modes[modeIndex];
        let shape = 0;
        for (let localNode = 0; localNode < 3; localNode++) {
          const offset = 3 * section.boundaryEdges[edgeOffset + localNode];
          shape +=
            sample.basis[localNode] *
            (normalRadius * displacements[offset] + normalHeight * displacements[offset + 2]);
        }
        ringVolumes[ringIndex * modeCount + modeIndex] = area * shape;
      }
      ringIndex++;
    }
  }

  const volumeDisplacements = new Float64Array(modeCount);
  const dipoleMoments = new Float64Array(modeCount);
  const centroidHeight = totalArea > 0 ? heightMoment / totalArea : 0;
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const {circumferentialOrder, orientation} = modes[modeIndex];
    let dipole = 0;
    if (circumferentialOrder === 0 && orientation === 'cosine') {
      for (let ring = 0; ring < ringCount; ring++) {
        const volume = ringVolumes[ring * modeCount + modeIndex];
        volumeDisplacements[modeIndex] += volume;
        dipole += volume * (ringHeights[ring] - centroidHeight);
      }
    } else if (circumferentialOrder === 1) {
      for (let ring = 0; ring < ringCount; ring++) {
        // The azimuthal mean of cos² or sin² is 1/2.
        dipole += (ringVolumes[ring * modeCount + modeIndex] * ringRadii[ring]) / 2;
      }
    }
    dipoleMoments[modeIndex] = Math.abs(dipole);
  }

  const moments = {volumeDisplacements, dipoleMoments};
  const radiationWeights = computeRadiationWeightsFromMoments(frequencies, moments, AIR);
  const radiationDamping = computeRadiationDampingRatios({...moments, frequencies}, AIR);
  const extent = Math.hypot(radialExtent, axialExtent);
  for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
    const {circumferentialOrder} = modes[modeIndex];
    if (circumferentialOrder < 2 || totalArea === 0) {
      continue;
    }
    const angularFrequency = 2 * Math.PI * frequencies[modeIndex];
    const wavenumber = angularFrequency / AIR.speedOfSound;
    const directions = createUnitQuadrature(
      Math.max(12, circumferentialOrder + 4, Math.ceil(wavenumber * extent) + 8)
    );
    let meanSquare = 0;
    for (let directionIndex = 0; directionIndex < directions.nodes.length; directionIndex++) {
      const axialWavenumber = wavenumber * directions.nodes[directionIndex];
      const radialWavenumber = wavenumber * Math.sqrt(1 - directions.nodes[directionIndex] ** 2);
      let real = 0;
      let imaginary = 0;
      for (let ring = 0; ring < ringCount; ring++) {
        // The azimuth integral of cos(mθ) exp(−ikᵣr cos(θ−ψ)) is
        // 2π(−i)^m J_m(kᵣr) cos(mψ), with sin(mψ) for the sine partner.
        // The common phase drops from the squared magnitude; 2π is in the ring area.
        const volume =
          ringVolumes[ring * modeCount + modeIndex] *
          computeBesselJ(circumferentialOrder, radialWavenumber * ringRadii[ring]);
        const phase = axialWavenumber * ringHeights[ring];
        real += volume * Math.cos(phase);
        imaginary += volume * Math.sin(phase);
      }
      // The squared polar pattern is even in cos(inclination). The azimuthal mean is 1/2.
      meanSquare += (directions.weights[directionIndex] * (real ** 2 + imaginary ** 2)) / 2;
    }
    radiationWeights[modeIndex] =
      (AIR.airDensity * angularFrequency * Math.sqrt(meanSquare)) /
      (4 * Math.PI * AIR.listenerDistance);
    radiationDamping[modeIndex] = Math.min(
      0.05,
      (AIR.airDensity * wavenumber * meanSquare) / (8 * Math.PI)
    );
  }
  return {radiationWeights, radiationDamping};
}
