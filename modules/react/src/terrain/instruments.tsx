// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import {Buffer} from '@luma.gl/core/api';
import * as React from 'react';
import './instruments.css';

export type SunDirection = {azimuthDegrees: number; altitudeDegrees: number};
export type SunDirectionDialProps = SunDirection & {
  disabled?: boolean;
  onChange: (direction: SunDirection) => void;
};

// Screen offsets measured in dial radii. At the zenith the bearing is indeterminate.
export function getSunDirection(
  right: number,
  down: number,
  previousBearing: number
): SunDirection {
  const altitudeDegrees = Math.max(5, 90 - 5 * Math.round(17 * Math.hypot(right, down)));
  return {
    azimuthDegrees:
      altitudeDegrees === 90
        ? previousBearing
        : (360 + 5 * Math.round((Math.atan2(right, -down) * 36) / Math.PI)) % 360,
    altitudeDegrees
  };
}

/** North is up. Drag toward the centre to raise the sun, or use the native sliders. */
export function SunDirectionDial({
  azimuthDegrees,
  altitudeDegrees,
  onChange,
  disabled
}: SunDirectionDialProps) {
  const identifier = React.useId();
  const radians = (azimuthDegrees * Math.PI) / 180;
  const radius = (40 * (90 - altitudeDegrees)) / 85;
  const horizontal = 56 + radius * Math.sin(radians);
  const vertical = 56 - radius * Math.cos(radians);
  function moveSun(event: React.PointerEvent<SVGSVGElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const direction = getSunDirection(
      ((event.clientX - bounds.left) / bounds.width - 0.5) * 2.8,
      ((event.clientY - bounds.top) / bounds.height - 0.5) * 2.8,
      azimuthDegrees
    );
    if (
      direction.azimuthDegrees !== azimuthDegrees ||
      direction.altitudeDegrees !== altitudeDegrees
    ) {
      onChange(direction);
    }
  }
  return (
    <div className="terrain-sun" aria-disabled={disabled}>
      <svg
        viewBox="0 0 112 112"
        aria-hidden="true"
        onPointerDown={event => {
          if (disabled || !event.isPrimary || event.button !== 0) return;
          event.currentTarget.setPointerCapture(event.pointerId);
          moveSun(event);
        }}
        onPointerMove={event => {
          if (!disabled && event.currentTarget.hasPointerCapture(event.pointerId)) moveSun(event);
        }}
      >
        <circle cx="56" cy="56" r="40" fill="#f4f7ff" stroke="#b5c3ea" />
        <circle cx="56" cy="56" r="20" fill="none" stroke="#ccd6ee" />
        <path d="M16 56H96 M56 16V96" stroke="#ccd6ee" />
        <text x="56" y="12">
          N
        </text>
        <text x="105" y="60">
          E
        </text>
        <text x="56" y="110">
          S
        </text>
        <text x="7" y="60">
          W
        </text>
        <line x1="56" y1="56" x2={horizontal} y2={vertical} stroke="#3455dc" strokeWidth="2" />
        <circle cx={horizontal} cy={vertical} r="7" fill="#ffbe44" stroke="#855311" />
      </svg>
      <div>
        {(['azimuthDegrees', 'altitudeDegrees'] as const).map(key => {
          const bearing = key === 'azimuthDegrees';
          const value = bearing ? azimuthDegrees : altitudeDegrees;
          const inputId = identifier + key;
          return (
            <div key={key}>
              <label htmlFor={inputId}>{bearing ? 'Sun bearing' : 'Sun altitude'}</label>
              <output htmlFor={inputId}>{value}°</output>
              <input
                id={inputId}
                type="range"
                min={bearing ? 0 : 5}
                max={bearing ? 355 : 90}
                step={5}
                value={value}
                aria-valuetext={value + '°'}
                disabled={disabled}
                onChange={event =>
                  onChange({azimuthDegrees, altitudeDegrees, [key]: event.target.valueAsNumber})
                }
              />
            </div>
          );
        })}
      </div>
    </div>
  );
}

export type RasterCell = {column: number; row: number};
export type RasterProfileSample = RasterCell & {distance: number; value: number | null};
export type RasterProfileRequest = {
  /** Row-major float32 band with COPY_SRC usage. Coordinates are storage indices. */
  values: Buffer;
  width: number;
  height: number;
  /** Side length of one square cell in projected units. */
  cellSize: number;
  start: RasterCell;
  end: RasterCell;
  noDataValue?: number;
  /** Optional result currency check for bands whose buffers a later run can overwrite. */
  isCurrent?: () => boolean;
};

/** Gather nearest cells along a segment into one mapping of at most 256 bytes. */
export async function readRasterProfile({
  values,
  width,
  height,
  cellSize,
  start,
  end,
  noDataValue,
  isCurrent
}: RasterProfileRequest): Promise<RasterProfileSample[]> {
  if (isCurrent && !isCurrent()) throw new Error('Raster profile result is stale');
  const {device} = values;
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width < 1 ||
    height < 1 ||
    !(cellSize > 0 && Number.isFinite(cellSize)) ||
    values.byteLength !== width * height * 4 ||
    values.destroyed ||
    !(values.usage & Buffer.COPY_SRC)
  )
    throw new RangeError('Profile requires a readable float32 grid and positive cell size');
  for (const {column, row} of [start, end]) {
    if (
      !Number.isInteger(column) ||
      !Number.isInteger(row) ||
      column < 0 ||
      row < 0 ||
      column >= width ||
      row >= height
    ) {
      throw new RangeError('Profile endpoints must be cells inside the raster');
    }
  }
  const columns = end.column - start.column;
  const rows = end.row - start.row;
  const intervals = Math.min(63, Math.max(Math.abs(columns), Math.abs(rows)));
  if (!intervals) throw new RangeError('Choose two different cells');
  const length = cellSize * Math.hypot(columns, rows);
  const samples = Array.from({length: intervals + 1}, (_, index) => ({
    column: Math.round(start.column + (columns * index) / intervals),
    row: Math.round(start.row + (rows * index) / intervals),
    distance: (length * index) / intervals
  }));
  const staging = device.createBuffer({
    byteLength: samples.length * 4,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  try {
    const encoder = device.createCommandEncoder();
    try {
      samples.forEach(({column, row}, index) => {
        encoder.copyBufferToBuffer({
          sourceBuffer: values,
          sourceOffset: (row * width + column) * 4,
          destinationBuffer: staging,
          destinationOffset: index * 4,
          size: 4
        });
      });
      device.submit(encoder.finish());
    } catch (error) {
      encoder.destroy();
      throw error;
    }
    const bytes = await staging.readAsync();
    if (isCurrent && !isCurrent()) throw new Error('Raster profile result is stale');
    const data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const missing = noDataValue === undefined ? undefined : Math.fround(noDataValue);
    return samples.map((sample, index) => {
      const value = data.getFloat32(index * 4, true);
      return {...sample, value: Number.isFinite(value) && value !== missing ? value : null};
    });
  } finally {
    staging.destroy();
  }
}

export type RasterProfileProps = {
  samples: readonly RasterProfileSample[];
  label: string;
  unit: string;
  distanceUnit: string;
  selected: number;
  onSelect: (index: number) => void;
  /** Break the line across the north seam for aspect in degrees. */
  circular?: boolean;
};

/** Inspect a sampled transect without touching the source buffer. */
export function RasterProfile({
  samples,
  label,
  unit,
  distanceUnit,
  selected,
  onSelect,
  circular
}: RasterProfileProps) {
  const sample = samples[selected];
  const length = samples.at(-1)?.distance;
  if (!sample || !length) return null;
  const values = samples.flatMap(point => (point.value === null ? [] : [point.value]));
  if (!values.length) return <div role="status">No data along this line</div>;
  const minimum = Math.min(...values);
  const maximum = Math.max(...values);
  const horizontal = (distance: number) => (100 * distance) / length;
  const vertical = (value: number) =>
    maximum === minimum ? 50 : 94 - (88 * (value - minimum)) / (maximum - minimum);
  const path = samples
    .map(({distance, value}, index) => {
      if (value === null) return '';
      const previous = samples[index - 1]?.value;
      const gap = previous == null || (circular && Math.abs(value - previous) > 180);
      return (gap ? 'M' : 'L') + horizontal(distance) + ' ' + vertical(value);
    })
    .join(' ');
  const format = (value: number) => Number(value.toFixed(2)) + unit;
  const spacing = length / Math.max(1, samples.length - 1);
  const distanceDecimals = Math.max(0, Math.ceil(-Math.log10(spacing)));
  const formatDistance = (distance: number) =>
    (distanceDecimals <= 100
      ? Number(distance.toFixed(distanceDecimals))
      : distance.toExponential(2)) +
    ' ' +
    distanceUnit;
  const readout =
    formatDistance(sample.distance) +
    ' · ' +
    (sample.value === null ? 'No data' : format(sample.value));
  function inspect(event: React.PointerEvent<HTMLDivElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const fraction = Math.max(0, Math.min(1, (event.clientX - bounds.left) / bounds.width));
    onSelect(Math.round(fraction * (samples.length - 1)));
  }
  return (
    <div className="terrain-profile">
      <div>
        <strong>{label}</strong>
        <output>{readout}</output>
      </div>
      <div
        className="terrain-profile-plot"
        role="slider"
        tabIndex={0}
        aria-label={label + ' profile distance'}
        aria-valuemin={0}
        aria-valuemax={length}
        aria-valuenow={sample.distance}
        aria-valuetext={readout}
        onPointerDown={event => {
          event.currentTarget.setPointerCapture(event.pointerId);
          inspect(event);
        }}
        onPointerMove={inspect}
        onKeyDown={event => {
          const last = samples.length - 1;
          const next = new Map([
            ['Home', 0],
            ['End', last],
            ['ArrowRight', selected + 1],
            ['ArrowUp', selected + 1],
            ['ArrowLeft', selected - 1],
            ['ArrowDown', selected - 1]
          ]).get(event.key);
          if (next === undefined) return;
          event.preventDefault();
          onSelect(Math.max(0, Math.min(last, next)));
        }}
      >
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <path
            d={path}
            fill="none"
            stroke="#3455dc"
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        {samples.map(
          ({distance, value}, index) =>
            value !== null && (
              <span
                key={index}
                data-selected={index === selected}
                style={{left: horizontal(distance) + '%', top: vertical(value) + '%'}}
              />
            )
        )}
        <div style={{left: horizontal(sample.distance) + '%'}} />
      </div>
      <div>
        <span>A · 0 {distanceUnit}</span>
        <span>
          {format(minimum)} – {format(maximum)}
        </span>
        <span>B · {formatDistance(length)}</span>
      </div>
    </div>
  );
}
