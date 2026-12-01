// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {
  getGPUAnalysisPortSuccessors,
  type GPUAnalysisOperatorIdentity,
  type GPUAnalysisPortSuccessorFacts
} from '../../../../src/gpu-spatial-analysis/ontology/index';

function getSplatIdentity(exportName: string): GPUAnalysisOperatorIdentity {
  return {package: '@luma-contributors/analysis/splat-analysis', exportName};
}

function getAuditedCandidates(exportName: string, facts?: GPUAnalysisPortSuccessorFacts) {
  const result = getGPUAnalysisPortSuccessors(getSplatIdentity(exportName), facts);
  expect(result.status).toBe('audited');
  if (result.status === 'audited') return result.candidates;
  throw new Error(`Expected audited successors of ${exportName}`);
}

describe('getGPUAnalysisPortSuccessors', () => {
  it('matches both fusion outputs to mesh with the submission status and TSDF orientation', () => {
    const candidates = getAuditedCandidates('GPUSplatTSDFFusion');
    const fieldStatus = {
      name: 'fieldStatus',
      quantity:
        'fusion capacity loss, projection precision and completeness for the current submission',
      producerPortName: 'output.status'
    };
    const conditions = [
      'Allocate fusion output.status.precisionCullCount.',
      'Forward fusion output.status.candidateOverflow, output.status.precisionCullCount and ' +
        'output.status.complete to the matching mesh fieldStatus fields.',
      'Allocate mesh output.status.candidateOverflow, output.status.precisionCullCount and output.status.complete.',
      "Set mesh orientation to 'increasing' for TSDF winding and normals.",
      'Check each fusion submission separately when accumulating a volume.'
    ];
    expect(candidates).toMatchObject([
      {
        consumer: getSplatIdentity('GPUSplatToMesh'),
        producerPort: {name: 'output.distances'},
        consumerPort: {name: 'field'},
        requiredCompanions: [
          {name: 'grid'},
          {name: 'weights', producerPortName: 'output.weights'},
          fieldStatus
        ],
        unresolvedConditions: [
          'Use the voxel grid dimensions and affine of the field.',
          ...conditions
        ]
      },
      {
        consumer: getSplatIdentity('GPUSplatToMesh'),
        producerPort: {name: 'output.weights'},
        consumerPort: {name: 'weights'},
        requiredCompanions: [{name: 'field'}, {name: 'grid'}, fieldStatus],
        unresolvedConditions: ['Use weights on the same voxel grid as field.', ...conditions]
      }
    ]);
  });

  it('offers coverage opacity only as pixelWeights, with camera-z depth and coverage status', () => {
    expect(getAuditedCandidates('GPUSplatCoverage')).toMatchObject([
      {
        consumer: getSplatIdentity('GPUSplatTSDFFusion'),
        producerPort: {name: 'output.opacity', quantity: 'accumulated opacity per pixel'},
        consumerPort: {name: 'pixelWeights'},
        requiredCompanions: [
          {name: 'depthRaster', quantity: 'camera-z depth raster in scene units'},
          {name: 'grid'},
          {name: 'truncation'},
          {name: 'maximumWeight'},
          {name: 'weightStatus', producerPortName: 'status'}
        ],
        unresolvedConditions: [
          'Align the opacity raster with the depthRaster camera and pixel grid.'
        ]
      }
    ]);
  });

  it('reports conversion for range depth and clears the depth-kind condition for camera-z', () => {
    const range = getAuditedCandidates('GPUSplatDepth', {depthKind: 'range'});
    expect(range.map(({producerPort}) => producerPort.name)).toEqual([
      'port.expected',
      'port.median',
      'port.firstSurface',
      'port.maximumWeight'
    ]);
    for (const candidate of range) {
      expect(candidate.consumer).toEqual(getSplatIdentity('GPUSplatTSDFFusion'));
      expect(candidate.consumerPort.name).toBe('depthRaster');
      expect(candidate.unresolvedConditions).toContain(
        "Convert range to camera-z depth so depthRaster.depthKind is 'z'."
      );
    }
    const [unknown] = getAuditedCandidates('GPUSplatDepth');
    expect(unknown.unresolvedConditions).toContain("Confirm depthRaster.depthKind is 'z'.");
    const [cameraDepth] = getAuditedCandidates('GPUSplatDepth', {depthKind: 'z'});
    expect(cameraDepth.consumerPort.name).toBe('depthRaster');
    expect(cameraDepth.unresolvedConditions).toEqual([
      'Request output.expected to produce port.expected.'
    ]);
  });

  it('names the frame connection and the scene required in ray-maximum mode', () => {
    const candidates = getAuditedCandidates('GPUSplatFrame', {cameraKind: 'slice'});
    expect(candidates).toMatchObject([
      {
        consumer: getSplatIdentity('GPUSplatDepth'),
        producerPort: {name: 'port'},
        consumerPort: {name: 'frame'},
        requiredCompanions: [{name: 'scene', appliesWhen: "splatDepth === 'ray-maximum'"}],
        unresolvedConditions: ["frame.cameraKind must be 'perspective' or 'orthographic'."]
      },
      {
        consumer: getSplatIdentity('GPUSplatCoverage'),
        producerPort: {name: 'port'},
        consumerPort: {name: 'frame'},
        requiredCompanions: [],
        unresolvedConditions: []
      }
    ]);
    const [depth] = getAuditedCandidates('GPUSplatFrame', {cameraKind: 'orthographic'});
    expect(depth.unresolvedConditions).toEqual([]);
  });

  it('distinguishes an audited terminal operator from unaudited identities', () => {
    expect(getAuditedCandidates('GPUSplatToMesh')).toEqual([]);
    expect(getGPUAnalysisPortSuccessors(getSplatIdentity('GPUSplatDepthVariance'))).toEqual({
      status: 'not-audited'
    });
    expect(
      getGPUAnalysisPortSuccessors({
        package: '@luma-contributors/analysis/gpu-spatial-analysis',
        exportName: 'GPUSplatDepth'
      })
    ).toEqual({status: 'not-audited'});
  });
});
