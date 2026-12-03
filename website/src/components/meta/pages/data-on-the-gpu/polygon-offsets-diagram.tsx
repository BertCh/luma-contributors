// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TOY_FEATURES, TOY_POLYGON_LAYER} from './toy-data';
import './data-on-the-gpu.css';

export const INITIAL_POLYGON_FEATURE = 1;

export function getPolygonFeatureSlice(selected: number) {
  const layer = TOY_POLYGON_LAYER;
  const firstPolygon = layer.featureOffsets[selected] ?? 0;
  const endPolygon = layer.featureOffsets[selected + 1] ?? 0;
  const firstRing = layer.polygonOffsets[firstPolygon] ?? 0;
  const endRing = layer.polygonOffsets[endPolygon] ?? 0;
  const firstVertex = layer.ringOffsets[firstRing] ?? 0;
  const endVertex = layer.ringOffsets[endRing] ?? 0;
  return {layer, firstPolygon, endPolygon, firstRing, endRing, firstVertex, endVertex};
}

const MAP_SCALE_X = 13;
const MAP_SCALE_Y = 15;
const MAP_LEFT = 12;
const MAP_BOTTOM = 160;

function toMapX(x: number): number {
  return MAP_LEFT + x * MAP_SCALE_X;
}
function toMapY(y: number): number {
  return MAP_BOTTOM - y * MAP_SCALE_Y;
}

export function PolygonOffsetsDiagram({selected = INITIAL_POLYGON_FEATURE}: {selected?: number}) {
  const {layer, firstPolygon, endPolygon, firstRing, endRing, firstVertex, endVertex} =
    getPolygonFeatureSlice(selected);
  const polygonRings = new Map<number, number[]>();
  for (const ring of layer.rings) {
    polygonRings.set(ring.polygon, [...(polygonRings.get(ring.polygon) ?? []), ring.ring]);
  }
  return (
    <svg
      className="dotg-map"
      viewBox="0 0 520 190"
      role="img"
      aria-label={`Three toy features: a simple polygon, a polygon with a hole and a multipolygon of two triangles. Feature ${selected} is selected: ${endPolygon - firstPolygon} polygon${endPolygon - firstPolygon === 1 ? '' : 's'}, ${endRing - firstRing} ring${endRing - firstRing === 1 ? '' : 's'}, ${endVertex - firstVertex} vertices.`}
      style={{minWidth: 460}}
    >
      {TOY_FEATURES.map((feature, featureIndex) => {
        const isSelected = featureIndex === selected;
        const firstFeaturePolygon = layer.featureOffsets[featureIndex] ?? 0;
        const centerX =
          feature.polygons.flat(2).reduce((sum, point) => sum + point[0], 0) /
          feature.polygons.flat(2).length;
        return (
          <g key={feature.label} className="dotg-feature" data-selected={isSelected}>
            {feature.polygons.map((polygon, polygonIndex) => {
              const fillPath = polygon
                .map(
                  ring =>
                    `${ring.map((point, i) => `${i === 0 ? 'M' : 'L'}${toMapX(point[0])} ${toMapY(point[1])}`).join(' ')} Z`
                )
                .join(' ');
              return (
                <g key={polygonIndex}>
                  <path d={fillPath} fillRule="evenodd" className="dotg-feature__fill" />
                  {(polygonRings.get(firstFeaturePolygon + polygonIndex) ?? []).map(
                    (ringIndex, ringPosition) => {
                      const ring = polygon[ringPosition];
                      if (!ring) return null;
                      return (
                        <path
                          key={ringIndex}
                          d={`${ring.map((point, i) => `${i === 0 ? 'M' : 'L'}${toMapX(point[0])} ${toMapY(point[1])}`).join(' ')} Z`}
                          className="dotg-feature__ring"
                          data-hole={ringPosition > 0}
                        />
                      );
                    }
                  )}
                </g>
              );
            })}
            <text
              x={toMapX(centerX)}
              y={182}
              textAnchor="middle"
              className="dotg-feature__label"
            >
              feature {featureIndex}
            </text>
          </g>
        );
      })}
      {layer.rings.map(ring => {
        if (ring.feature !== selected) return null;
        const points = layer.positions.slice(ring.start, ring.end);
        const centerX = points.reduce((sum, point) => sum + point[0], 0) / points.length;
        const centerY = points.reduce((sum, point) => sum + point[1], 0) / points.length;
        return points.map((point, offset) => {
          const dx = point[0] - centerX;
          const dy = point[1] - centerY;
          const length = Math.hypot(dx, dy) || 1;
          const x = toMapX(point[0]);
          const y = toMapY(point[1]);
          return (
            <g key={ring.start + offset}>
              <circle cx={x} cy={y} r={3.5} className="dotg-vertex" />
              <text
                x={x + (dx / length) * 13}
                y={y - (dy / length) * 13 + 4}
                textAnchor="middle"
                className="dotg-vertex__label"
              >
                {ring.start + offset}
              </text>
            </g>
          );
        });
      })}
    </svg>
  );
}
