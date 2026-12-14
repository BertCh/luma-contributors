// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import type {MapStyle} from '../../map/layers';
import type {MapContext} from '../../map/render';
import {MapIcon} from '../../map/toolbar';
import {MapViewport} from '../../map/viewport';
import type {MapLayer} from '../session';
import {formatValue} from './result-data';

export function ResultLegend({
  classes,
  active,
  baselineCounts,
  onChange
}: {
  classes: MapLayer['encoding']['classes'];
  active: number | null;
  baselineCounts?: readonly number[];
  onChange?: (index: number | null) => void;
}) {
  const [hovered, setHovered] = React.useState<number | null>(null);
  const preview = hovered ?? active;
  const peak = Math.max(1, ...classes.map(item => item.count), ...(baselineCounts ?? []));
  function describeClass(index: number) {
    const item = classes[index];
    const prefix = baselineCounts ? baselineCounts[index].toLocaleString() + ' → ' : '';
    return item.label + ' · ' + prefix + item.count.toLocaleString();
  }
  function barHeight(count: number) {
    return Math.max(count ? 3 : 0, (count / peak) * 100) + '%';
  }
  return (
    <div className="result-legend">
      <div className="result-caption">
        <strong>{onChange ? 'Features by class' : 'Baseline → result'}</strong>
        <span aria-live="polite">
          {preview !== null && classes[preview]
            ? describeClass(preview)
            : onChange
              ? 'Select a class to highlight it'
              : 'Shared scale · select for counts'}
        </span>
      </div>
      <div className="result-bars" onMouseLeave={() => setHovered(null)}>
        {classes.map(({count, color}, index) => (
          <button
            key={index}
            type="button"
            aria-label={describeClass(index) + ' features'}
            aria-pressed={onChange ? active === index : undefined}
            onMouseEnter={() => setHovered(index)}
            onFocus={() => setHovered(index)}
            onBlur={() => setHovered(null)}
            onClick={() => {
              if (onChange) onChange(index === active ? null : index);
              else setHovered(index);
            }}
            style={{opacity: active !== null && active !== index ? 0.4 : 1}}
          >
            <span>
              {baselineCounts && (
                <i
                  style={{
                    background: color,
                    opacity: 0.45,
                    height: barHeight(baselineCounts[index])
                  }}
                />
              )}
              <i style={{background: color, height: barHeight(count)}} />
            </span>
            <i style={{background: color}} />
          </button>
        ))}
      </div>
      <div className="result-caption">
        <span>{classes[0]?.label}</span>
        {classes.length > 1 && <span>{classes.at(-1)?.label}</span>}
      </div>
    </div>
  );
}

export function ResultMap({
  layer,
  style,
  context,
  encoding,
  activeClass,
  selected,
  onSelect,
  before
}: {
  layer: MapLayer;
  style: MapStyle;
  context?: MapContext;
  encoding: MapLayer['encoding'] & {comparison?: string[]};
  activeClass: number | null;
  selected: number | null;
  onSelect: (row: number | null) => void;
  before?: readonly number[];
}) {
  const [split, setSplit] = React.useState(0.5);
  const layers = React.useMemo(() => {
    const included = activeClass === null ? undefined : new Set<number>();
    if (included) {
      encoding.categories.forEach((category, index) => {
        if (category === activeClass) included.add(index);
      });
    }
    return [
      {
        id: layer.id,
        features: layer.features,
        style,
        fills: encoding.fills,
        comparison: encoding.comparison,
        included
      }
    ];
  }, [layer, style, encoding, activeClass]);
  const labels = React.useMemo(() => {
    const column = style.field && layer.columns.find(item => item.key === style.field);
    if (!column) return layer.labels;
    return layer.labels.map(
      (label, index) =>
        label +
        ' · ' +
        (before ? formatValue(before[index]) + ' → ' : '') +
        formatValue(column.values[index])
    );
  }, [layer, style.field, before]);
  return (
    <div className="result-map">
      <MapViewport
        initialBounds={layer.bounds}
        layers={layers}
        context={context}
        active={layer.id}
        selected={selected}
        highlighted={null}
        labels={labels}
        onSelect={onSelect}
        onDraw={() => {}}
        onFilter={() => {}}
        showGrid={!context}
        showLabels
        basemap="Light"
        split={before ? split : undefined}
        onSplit={setSplit}
      >
        {selected !== null && (
          <button className="result-selection" type="button" onClick={() => onSelect(null)}>
            {labels[selected]} <MapIcon name="close" size={14} />
          </button>
        )}
      </MapViewport>
    </div>
  );
}
