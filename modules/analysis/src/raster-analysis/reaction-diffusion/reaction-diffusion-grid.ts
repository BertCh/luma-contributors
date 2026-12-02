// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  linearUnits,
  normalizeCRSIdentifier,
  parseWKTCRS,
  type WKTCRSNode
} from '@math.gl/geospatial/crs';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';

export function validateReactionDiffusionGridUnits(
  id: string,
  metadata: GPURasterMetadata['coordinateReferenceSystem'],
  spatialContext?: GPUSpatialContext
): void {
  const {frame, units} = resolveGPUSpatialContext(id, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native', 'meters'],
    measure: 'distance'
  });
  const frameAuthority = frame?.crs === undefined ? undefined : normalizeCRSIdentifier(frame.crs);
  const frameAuthorityUnit = frameAuthority
    ? getKnownGPUSpatialFrameUnit(frameAuthority)
    : undefined;
  validateRequirement(
    id,
    frameAuthorityUnit?.degreesPerUnit === undefined,
    'spatialContext.frame.crs must identify planar linear coordinates'
  );
  if (!metadata) return;

  const name = 'grid.coordinateReferenceSystem';
  const {authority, wellKnownText, projectionJson} = metadata;
  const jsonIdentifier = projectionJson?.['id'] as
    | {authority?: unknown; code?: unknown}
    | undefined;
  const jsonAuthority = getAuthority(jsonIdentifier?.authority, jsonIdentifier?.code);
  const root = wellKnownText === undefined ? undefined : parseGridWkt(id, name, wellKnownText);
  const wktIdentifier = root?.values.find(
    value => value.type === 'node' && ['AUTHORITY', 'ID'].includes(value.keyword)
  );
  const [wktAuthorityName, wktCode] = wktIdentifier?.type === 'node' ? wktIdentifier.values : [];
  const wktAuthority = getAuthority(
    wktAuthorityName?.type === 'string' ? wktAuthorityName.value : undefined,
    wktCode?.type === 'number' || wktCode?.type === 'string' ? wktCode.value : undefined
  );
  const identifiers = [
    authority === undefined ? undefined : normalizeCRSIdentifier(authority),
    jsonAuthority,
    wktAuthority
  ].filter(identifier => identifier !== undefined);
  const [gridAuthority] = identifiers;
  validateRequirement(
    id,
    identifiers.every(identifier => identifier === gridAuthority),
    `${name} authority identifiers must agree`
  );
  validateRequirement(
    id,
    !gridAuthority ||
      !frame ||
      (frame.kind === 'crs' && (!frameAuthority || gridAuthority === frameAuthority)),
    `${name} authority must match spatialContext.frame.crs`
  );
  const authorityUnit = gridAuthority ? getKnownGPUSpatialFrameUnit(gridAuthority) : undefined;
  validateRequirement(
    id,
    authorityUnit?.degreesPerUnit === undefined &&
      (!root ||
        ['PROJCS', 'PROJCRS', 'PROJECTEDCRS', 'LOCAL_CS', 'ENGCRS', 'ENGINEERINGCRS'].includes(
          root.keyword
        )) &&
      (!projectionJson ||
        ['ProjectedCRS', 'EngineeringCRS'].includes(String(projectionJson['type']))),
    `${name} must identify planar linear coordinates; project geographic rasters first`
  );

  const frameScale = frame?.unit?.metersPerUnit ?? frameAuthorityUnit?.metersPerUnit;
  const scales = [
    ...(authorityUnit?.metersPerUnit === undefined ? [] : [authorityUnit.metersPerUnit]),
    ...(root ? getWktScales(root) : []),
    ...(projectionJson ? getProjectionJsonScales(projectionJson) : [])
  ];
  if (
    scales.length === 0 &&
    gridAuthority &&
    gridAuthority === frameAuthority &&
    frameScale !== undefined
  ) {
    scales.push(frameScale);
  }
  const gridScale = scales[0];
  validateRequirement(
    id,
    gridScale !== undefined &&
      Number.isFinite(gridScale) &&
      gridScale > 0 &&
      scales.every(scale => scale === gridScale),
    `${name} must establish the same linear unit scale for both horizontal axes`
  );
  validateRequirement(
    id,
    (units !== 'meters' || gridScale === 1) &&
      (frameScale === undefined || gridScale === frameScale),
    `${name} horizontal units must agree with spatialContext`
  );
}

function getAuthority(authority: unknown, code: unknown): string | undefined {
  return typeof authority === 'string' && (typeof code === 'string' || typeof code === 'number')
    ? normalizeCRSIdentifier(`${authority}:${code}`)
    : undefined;
}

function parseGridWkt(id: string, name: string, text: string): WKTCRSNode {
  try {
    return parseWKTCRS(text).root;
  } catch {
    validateRequirement(id, false, `${name}.wellKnownText must contain valid CRS syntax`);
  }
}

function getWktScales(root: WKTCRSNode): (number | undefined)[] {
  const children = root.values.filter(value => value.type === 'node');
  const isUnit = (value: WKTCRSNode) => ['UNIT', 'LENGTHUNIT', 'ANGLEUNIT'].includes(value.keyword);
  const commonUnit = children.find(isUnit);
  const axes = children.filter(value => value.keyword === 'AXIS');
  return [axes[0], axes[1]].map(axis => {
    const unit = axis?.values.find(value => value.type === 'node' && isUnit(value)) ?? commonUnit;
    const scale =
      unit?.type === 'node' && unit.keyword !== 'ANGLEUNIT' ? unit.values[1] : undefined;
    return scale?.type === 'number' ? scale.value : undefined;
  });
}

function getProjectionJsonScales(json: Readonly<Record<string, unknown>>): (number | undefined)[] {
  const system = json['coordinate_system'] as {axis?: unknown} | undefined;
  const axes = Array.isArray(system?.axis) ? system.axis : [];
  return [axes[0], axes[1]].map(axis => {
    const unit: unknown = axis?.unit;
    if (typeof unit === 'string') {
      const name = unit
        .toLowerCase()
        .replace(/\bfoot\b/, 'feet')
        .replaceAll(' ', '-');
      if (name === 'metre' || name === 'meter') return 1;
      return (
        linearUnits[name] ?? Object.values(linearUnits).find(candidate => candidate.name === name)
      )?.metersPerUnit;
    }
    if (
      unit &&
      typeof unit === 'object' &&
      'type' in unit &&
      unit.type === 'LinearUnit' &&
      'conversion_factor' in unit &&
      typeof unit.conversion_factor === 'number'
    ) {
      return unit.conversion_factor;
    }
    return undefined;
  });
}
