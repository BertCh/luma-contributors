// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {SplatCrossSectionOperationProps} from '../../../src/splat-analysis/operation-forms/index';
import {SECTION, SECTION_GAUSSIANS} from './splat-cross-section-reference';

export function getSectionOperationProps(): SplatCrossSectionOperationProps {
  return {
    id: 'section',
    frame: {
      cameraKind: 'slice',
      width: SECTION.width,
      height: SECTION.height,
      tileSize: SECTION.tileSize,
      rowCount: SECTION_GAUSSIANS.length,
      cameraParameters: 'camera',
      records: 'projectedGaussians',
      tileOffsets: 'tileOffsets',
      sceneRows: 'tileSceneRows',
      status: {
        count: 'livePairs',
        requiredCount: 'requiredPairs',
        overflow: 'pairCapacityLoss',
        precisionCullCount: 'precisionCulls',
        invalidCount: 'invalidGaussians'
      }
    },
    scene: {
      positions: 'positions',
      scales: 'scales',
      rotations: 'rotations',
      opacities: 'opacities',
      colors: 'rgba',
      semanticIds: 'classes',
      mask: 'mask'
    },
    parameters: 'sectionThresholds',
    output: {
      fieldDensity: 'sectionDensity',
      occupancy: 'sectionOccupancy',
      validity: 'sectionValidity',
      colors: 'sectionColors',
      dominantFieldRows: 'sectionRows',
      dominantFieldSemanticIds: 'sectionClasses',
      contributingCount: 'sectionContributors',
      status: {candidateOverflow: 'sectionLoss'}
    }
  };
}
