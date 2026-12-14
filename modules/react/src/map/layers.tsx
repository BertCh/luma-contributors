// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {
  CLASS_COUNTS,
  COMPACT_COUNT,
  PALETTES,
  getColors,
  getPaletteName,
  validateMapStyle,
  type MapStyle
} from './style';
import './layers.css';

export {createMapStyle, getMapEncoding, type MapStyle, validateMapStyle} from './style';

type LayerKind = 'point' | 'line' | 'polygon' | 'mixed';

export type LayerManagerProps = {
  /** Display order, topmost first. */
  layers: readonly {
    id: string;
    name: string;
    visible: boolean;
    style: MapStyle;
    count: number;
    kind: LayerKind;
  }[];
  active: string;
  onSelect: (id: string) => void;
  onToggle: (id: string) => void;
  onMove: (id: string, direction: -1 | 1) => void;
  onRemove: (id: string) => void;
  onFit: (id: string) => void;
};

export type StyleEditorProps = {
  style: MapStyle;
  onChange: (style: MapStyle) => void;
  fields: readonly string[];
  kind: LayerKind;
};

const ICONS = {
  visible: 'M2 12Q12 -3 22 12Q12 27 2 12Z M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  hidden: 'M3 3l18 18M9 5q7-2 13 7l-3 4M5 8l-3 4q6 9 13 7',
  fit: 'M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  up: 'M6 15l6-6 6 6',
  down: 'M6 9l6 6 6-6',
  remove: 'M4 6h16M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
  reverse: 'M3 8h17l-4-4m5 12H4l4 4',
  point: 'M10 15a3 3 0 1 1-6 0 3 3 0 1 1 6 0M20 8a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  line: 'M2 18l6-9 7 5 7-10',
  polygon: 'M3 8l10-5 8 8-4 9-12-2Z',
  mixed: 'M3 18l5-10 5 10ZM21 8a4 4 0 1 1-8 0 4 4 0 1 1 8 0'
};

function Icon({name}: {name: keyof typeof ICONS}) {
  return (
    <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24">
      <path d={ICONS[name]} />
    </svg>
  );
}

function Ramp({style}: {style: MapStyle}) {
  const colors = getColors(style, style.classes);
  return (
    <span className="layer-ramp" aria-hidden="true">
      {colors.map((color, index) => (
        <span key={index} style={{backgroundColor: color}} />
      ))}
    </span>
  );
}

export function LayerManager({
  layers,
  active,
  onSelect,
  onToggle,
  onMove,
  onRemove,
  onFit
}: LayerManagerProps): React.ReactElement {
  return (
    <ol className="luma-map-layers" aria-label="Map layers">
      {layers.map(({id, visible, kind, name, style, count}, index) => {
        validateMapStyle(style);
        const visibility = `${visible ? 'Hide' : 'Show'} ${name}`;
        const feature = (kind === 'mixed' ? 'feature' : kind) + (count === 1 ? '' : 's');
        const fullCount = count.toLocaleString('en-US');
        return (
          <li key={id} data-active={active === id} data-visible={visible}>
            <button
              type="button"
              title={visibility}
              aria-label={visibility}
              onClick={() => onToggle(id)}
            >
              <Icon name={visible ? 'visible' : 'hidden'} />
            </button>
            <button
              type="button"
              className="layer-select"
              title={name}
              aria-pressed={active === id}
              onClick={() => onSelect(id)}
            >
              <span className="layer-name">{name}</span>
              <span className="layer-info">
                <span style={{color: style.field ? undefined : style.color}}>
                  <Icon name={kind} />
                </span>
                <span className="layer-count" title={`${fullCount} ${feature}`}>
                  {count >= 100000 ? COMPACT_COUNT.format(count) : fullCount}
                  <span className="layer-kind"> {feature}</span>
                </span>
                {style.field && <Ramp style={style} />}
              </span>
            </button>
            <button
              type="button"
              title="Zoom to layer"
              aria-label={`Zoom to ${name}`}
              onClick={() => onFit(id)}
            >
              <Icon name="fit" />
            </button>
            <span className="layer-order">
              <button
                type="button"
                title="Move up"
                aria-label={`Move ${name} up`}
                disabled={index === 0}
                onClick={() => onMove(id, -1)}
              >
                <Icon name="up" />
              </button>
              <button
                type="button"
                title="Move down"
                aria-label={`Move ${name} down`}
                disabled={index === layers.length - 1}
                onClick={() => onMove(id, 1)}
              >
                <Icon name="down" />
              </button>
            </span>
            <button
              type="button"
              title="Remove layer"
              aria-label={`Remove ${name}`}
              onClick={() => onRemove(id)}
            >
              <Icon name="remove" />
            </button>
          </li>
        );
      })}
    </ol>
  );
}

export function StyleEditor({style, onChange, fields, kind}: StyleEditorProps): React.ReactElement {
  validateMapStyle(style);
  function update(patch: Partial<MapStyle>) {
    onChange({...style, ...patch});
  }
  const opacity = `${Math.round(style.opacity * 100)}%`;
  const sizeLabel =
    kind === 'point' ? 'Point radius' : kind === 'line' ? 'Line width' : 'Radius / width';
  return (
    <div className="luma-map-style">
      <label>
        Color by
        <select value={style.field} onChange={event => update({field: event.currentTarget.value})}>
          <option value="">Solid color</option>
          {fields
            .filter(field => field !== '')
            .map(field => (
              <option key={field} value={field}>
                {field}
              </option>
            ))}
        </select>
      </label>
      {fields.includes('') && <p>Unnamed attributes are unavailable for map colors.</p>}
      {style.field ? (
        <>
          <div className="layer-classification">
            <label>
              Classification
              <select
                value={style.method}
                onChange={event =>
                  update({method: event.currentTarget.value as MapStyle['method']})
                }
              >
                <option value="equal">Equal interval</option>
                <option value="natural">Natural breaks</option>
                <option value="quantile">Quantile</option>
                <option value="symmetric">Zero-centered</option>
              </select>
            </label>
            <label>
              Classes
              <select
                value={style.classes}
                onChange={event => update({classes: Number(event.currentTarget.value)})}
              >
                {CLASS_COUNTS.map(count => (
                  <option key={count}>{count}</option>
                ))}
              </select>
            </label>
          </div>
          <div className="layer-palette">
            <label>
              Color palette
              <select
                value={getPaletteName(style.palette)}
                onChange={event => update({palette: event.currentTarget.value})}
              >
                {Object.keys(PALETTES).map(name => (
                  <option key={name}>{name}</option>
                ))}
              </select>
              <Ramp style={style} />
            </label>
            <button
              type="button"
              title="Reverse colors"
              aria-label="Reverse colors"
              aria-pressed={style.reversed}
              onClick={() => update({reversed: !style.reversed})}
            >
              <Icon name="reverse" />
            </button>
          </div>
        </>
      ) : (
        <label className="layer-solid">
          Color
          <input
            type="color"
            value={style.color}
            onChange={event => update({color: event.currentTarget.value})}
          />
          <span>{style.color}</span>
        </label>
      )}
      <label className="layer-slider">
        Opacity
        <input
          type="range"
          min={0}
          max={1}
          step={0.01}
          value={style.opacity}
          aria-valuetext={opacity}
          onChange={event => update({opacity: event.currentTarget.valueAsNumber})}
        />
        <span aria-hidden="true">{opacity}</span>
      </label>
      {kind !== 'polygon' && (
        <label className="layer-slider">
          {sizeLabel}
          <input
            type="range"
            min={0.5}
            max={kind === 'line' ? 12 : 24}
            step={0.5}
            value={style.size}
            aria-valuetext={`${style.size} px`}
            onChange={event => update({size: event.currentTarget.valueAsNumber})}
          />
          <span aria-hidden="true">{style.size} px</span>
        </label>
      )}
      {(kind === 'polygon' || kind === 'mixed') && (
        <label className="layer-outline">
          <input
            type="checkbox"
            checked={style.outline}
            onChange={event => update({outline: event.currentTarget.checked})}
          />
          Polygon outline
        </label>
      )}
    </div>
  );
}
