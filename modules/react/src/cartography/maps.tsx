// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {LayerExtension} from '@deck.gl/core';
import {LineLayer, PolygonLayer, SolidPolygonLayer} from '@deck.gl/react/layers';
import type {Buffer} from '@luma.gl/core/api';
import * as React from 'react';
import {getMoranBrushBounds, type MoranBrush} from '../charts/brush';
import type {HotSpotResult} from '../statistics/gpu';
import type {MoranResult, MoranViewProps, PolygonDataset} from '../statistics/types';
import {
  CHOROPLETH_EXTENSIONS,
  CLUSTER_EXTENSIONS,
  getMoranObservations,
  HOT_SPOT_EXTENSIONS,
  LINK_EXTENSIONS,
  packDisplayDomain,
  packDisplaySignificance,
  type SurfaceProps
} from './extension';
import {
  getLinkSegments,
  getLinkTargets,
  getPolygonParts,
  type LinkSegment,
  type PolygonPart
} from './geometry';
import {getAnalysisLayerId, useRetainedAnalysis} from './retained';

type MapProps = Pick<MoranViewProps, 'selected' | 'onSelect'> & {
  id?: string;
  data: PolygonDataset;
};

export type ClusterMapProps = MapProps &
  MoranViewProps & {
    brush?: MoranBrush | null;
    /** Supply a domain to preview the input column without rebuilding geometry. */
    valueDomain?: readonly [number, number];
  };

export type HotSpotMapProps = Omit<ClusterMapProps, 'result' | 'brush'> & {result: HotSpotResult};
export type NeighborLinksProps = MapProps & {
  result: Pick<MoranResult, 'values' | 'offsets' | 'neighbors' | 'retain' | 'count'>;
  /** Supply cartesian for projected coordinates. The default dataset coordinates are geographic. */
  coordinateSystem?: 'cartesian' | 'WGS84';
};

export type ChoroplethProps = MapProps & {
  /** Supply result.retain when drawing a Local Moran output. */
  retainAnalysis?: () => () => void;
  /** Defaults to float32. Use uint32 to draw resident count columns directly. */
  valueFormat?: 'float32' | 'uint32';
  /** Borrowed storage buffer of one value per feature, in dataset order. */
  values: Buffer;
  /** Values at the two ends of the color scale. Reverse to invert the scale. */
  domain: readonly [number, number];
};

function getPolygon(part: PolygonPart) {
  return part.polygon;
}

function PolygonSurface({
  id,
  data,
  selected,
  onSelect,
  retainAnalysis,
  analysisStyle,
  extensions
}: MapProps & Omit<SurfaceProps, 'analysisRowCount'> & {extensions: LayerExtension[]}) {
  const generatedId = React.useId();
  const layerId = id ?? generatedId;
  const {parts, offsets} = getPolygonParts(data);
  const retainForLayer = useRetainedAnalysis(parts.length ? retainAnalysis : undefined);
  const selection = React.useMemo(
    () =>
      selected == null ||
      !Number.isInteger(selected) ||
      selected < 0 ||
      selected >= offsets.length - 1
        ? []
        : parts.slice(offsets[selected], offsets[selected + 1]),
    [parts, offsets, selected]
  );
  return (
    <>
      {parts.length > 0 && (
        <SolidPolygonLayer<PolygonPart, SurfaceProps>
          id={getAnalysisLayerId(layerId, 'polygon')}
          data={parts}
          getPolygon={getPolygon}
          positionFormat="XY"
          extensions={extensions}
          retainAnalysis={retainForLayer}
          analysisRowCount={data.count}
          analysisStyle={analysisStyle}
          pickable={Boolean(onSelect)}
          onClick={({index}) => {
            const row = parts[index]?.row;
            if (row !== undefined) onSelect?.(row === selected ? null : row);
          }}
        />
      )}
      <PolygonLayer<PolygonPart>
        id={`${layerId}-borders`}
        data={parts}
        getPolygon={getPolygon}
        positionFormat="XY"
        filled={false}
        getLineColor={[255, 255, 255, 170]}
        lineWidthUnits="pixels"
        getLineWidth={0.65}
      />
      {selection.length > 0 && (
        <PolygonLayer<PolygonPart>
          id={`${layerId}-selected`}
          data={selection}
          getPolygon={getPolygon}
          positionFormat="XY"
          filled={false}
          getLineColor={[26, 29, 40]}
          lineWidthUnits="pixels"
          getLineWidth={2.5}
        />
      )}
    </>
  );
}

function checkFeatureCount({data, result}: NeighborLinksProps): void {
  if (result.count !== data.count) {
    throw new Error('Map result must have one row per feature');
  }
}

/** Render ungated Local Moran quadrants with an interactive, GPU-side significance threshold. */
export function ClusterMap(props: ClusterMapProps) {
  checkFeatureCount(props);
  const {
    data,
    id,
    result,
    valueDomain,
    significance = 0.05,
    correction = 'benjamini-hochberg',
    selected,
    onSelect
  } = props;
  const observations = getMoranObservations(result);
  return (
    <PolygonSurface
      id={id}
      data={data}
      selected={selected}
      onSelect={onSelect}
      retainAnalysis={result.retain}
      extensions={CLUSTER_EXTENSIONS}
      analysisStyle={{
        selected: selected ?? 0xffffffff,
        significance: packDisplaySignificance(significance, 'ClusterMap'),
        domain: valueDomain ? packDisplayDomain(valueDomain, 'ClusterMap') : [0, 0],
        surfaceValues: result.values,
        clusterObservations: observations.buffer,
        centered: observations.centered,
        clusterLag: result.spatialLag,
        clusterStatistics: result.globalStatistics,
        brushBounds: getMoranBrushBounds(props.brush),
        brushing: props.brush ? 1 : 0,
        clusterQuadrants: result.quadrants,
        clusterProbabilities: correction === 'none' ? result.pValues : result.adjustedPValues
      }}
    />
  );
}

/** Show hot and cold spots by the sign of Gi* and the selected probability buffer. */
export function HotSpotMap(props: HotSpotMapProps) {
  checkFeatureCount(props);
  const {
    data,
    id,
    result,
    valueDomain,
    significance = 0.05,
    correction = 'benjamini-hochberg',
    selected,
    onSelect
  } = props;
  return (
    <PolygonSurface
      id={id}
      data={data}
      selected={selected}
      onSelect={onSelect}
      retainAnalysis={result.retain}
      extensions={HOT_SPOT_EXTENSIONS}
      analysisStyle={{
        selected: selected ?? 0xffffffff,
        significance: packDisplaySignificance(significance, 'HotSpotMap'),
        domain: valueDomain ? packDisplayDomain(valueDomain, 'HotSpotMap') : [0, 0],
        surfaceValues: result.values,
        hotSpotScores: result.zScores,
        clusterProbabilities: correction === 'none' ? result.pValues : result.adjustedPValues
      }}
    />
  );
}

/** Map any resident float32 column on a clamped sequential scale. Nonfinite rows render gray. */
export function Choropleth({values, domain, valueFormat, ...props}: ChoroplethProps) {
  const packedDomain = packDisplayDomain(domain, 'Choropleth');
  if (values.byteLength < props.data.count * Float32Array.BYTES_PER_ELEMENT) {
    throw new Error('Choropleth values must contain a 32-bit value per feature');
  }
  return (
    <PolygonSurface
      {...props}
      extensions={CHOROPLETH_EXTENSIONS}
      analysisStyle={{
        selected: props.selected ?? 0xffffffff,
        unsignedValues: Number(valueFormat === 'uint32'),
        domain: packedDomain,
        surfaceValues: values
      }}
    />
  );
}

/** Draw the selected feature's links to valid observations using the resident contiguity weights. */
export function NeighborLinks(props: NeighborLinksProps) {
  const {data, result, id, selected, coordinateSystem} = props;
  checkFeatureCount(props);
  const generatedId = React.useId();
  const geographic = coordinateSystem !== 'cartesian';
  const targets = selected == null ? null : getLinkTargets(data, geographic);
  const source = selected == null ? undefined : targets?.[selected];
  const segments = React.useMemo(
    () => (source && targets ? getLinkSegments(source, targets, geographic) : []),
    [source, targets, geographic]
  );
  const retainForLayer = useRetainedAnalysis(source ? result.retain : undefined);
  if (!source) return null;
  return (
    <LineLayer<LinkSegment, SurfaceProps>
      id={getAnalysisLayerId(id ?? generatedId, 'links')}
      data={segments}
      getSourcePosition={segment => segment.source}
      getTargetPosition={segment => segment.target}
      coordinateSystem={coordinateSystem}
      wrapLongitude={false}
      getColor={[22, 28, 47, 210]}
      getWidth={1.6}
      widthUnits="pixels"
      retainAnalysis={retainForLayer}
      extensions={LINK_EXTENSIONS}
      analysisRowCount={data.count}
      analysisStyle={{
        selected: source.row,
        neighborOffsets: result.offsets,
        neighborIndices: result.neighbors,
        surfaceValues: result.values
      }}
    />
  );
}
