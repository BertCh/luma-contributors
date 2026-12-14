// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';

export type ClassLegendProps = {
  label: string;
  classes: readonly {label: string; color: string; count: number}[];
  selected: number | null;
  onSelect: (index: number | null) => void;
  onPreview?: (index: number | null) => void;
};

export function ClassLegend({
  label,
  classes,
  selected,
  onSelect,
  onPreview
}: ClassLegendProps): React.ReactElement {
  return (
    <div
      role="group"
      aria-label={label}
      style={{display: 'grid', gap: 1}}
      onMouseLeave={() => onPreview?.(null)}
    >
      {classes.map((item, index) => (
        <button
          key={index}
          type="button"
          aria-pressed={selected === index}
          onMouseEnter={() => onPreview?.(index)}
          onFocus={() => onPreview?.(index)}
          onBlur={() => onPreview?.(null)}
          onClick={() => {
            onPreview?.(null);
            onSelect(selected === index ? null : index);
          }}
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 9,
            border: 0,
            borderRadius: 4,
            cursor: 'pointer',
            font: 'inherit',
            padding: '4px 5px',
            color: 'inherit',
            background: selected === index ? '#e8efff' : 'transparent'
          }}
        >
          <span style={{background: item.color, width: 18, height: 12, borderRadius: 2}} />
          {item.label}
          <span style={{marginLeft: 'auto', paddingLeft: 10, color: '#606e83'}}>
            {item.count.toLocaleString()}
          </span>
        </button>
      ))}
    </div>
  );
}
