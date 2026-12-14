// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import type {BoxPlotSummary} from '../statistics/descriptive';
import {getFraction} from '../statistics/numeric';
import {equalsThreshold} from '../workspace/threshold';
import type {DistributionRange} from './distribution';
import {formatRelationshipValue} from './relationship';

export type BoxPlotProps = {
  label: string;
  summary: BoxPlotSummary;
  range: DistributionRange | null;
  onRangeChange: (range: DistributionRange | null) => void;
  /** Compare filter controls using the source observations' threshold precision. */
  isRangeSelected?: (bounds: DistributionRange) => boolean;
  /** Format descriptive values. Filter buttons display their exact inclusive bounds. */
  formatTick?: (value: number) => string;
};

/** A single summary drives the plot, its accessible description and the inclusive filters. */
export function BoxPlot({
  label,
  summary,
  range,
  onRangeChange,
  isRangeSelected,
  formatTick = formatRelationshipValue
}: BoxPlotProps): React.ReactElement {
  if (!summary.count) return <p>No finite values</p>;
  const {min, firstQuartile, median, thirdQuartile, max, lowerWhisker, upperWhisker} = summary;
  const endpoints = [min, firstQuartile, median, thirdQuartile, max];
  const cuts = [...endpoints, lowerWhisker, upperWhisker];
  const tick =
    new Set(cuts.map(value => formatTick(value))).size < new Set(cuts).size ? String : formatTick;
  const position = (value: number) => 8 + 244 * getFraction(value, min, max);
  const description = [
    label,
    `Lower whisker ${tick(lowerWhisker)}`,
    `First quartile ${tick(firstQuartile)}`,
    `Median ${tick(median)}`,
    `Third quartile ${tick(thirdQuartile)}`,
    `Upper whisker ${tick(upperWhisker)}`,
    `${summary.lowerOutlierCount + summary.upperOutlierCount} outliers`
  ].join('. ');

  function filter(name: string, bounds: DistributionRange) {
    const [lower, upper] = bounds;
    const pressed =
      isRangeSelected?.(bounds) ??
      Boolean(range && equalsThreshold(lower, range[0]) && equalsThreshold(upper, range[1]));
    return (
      <button
        key={name}
        type="button"
        aria-pressed={pressed}
        onClick={() => onRangeChange(pressed ? null : bounds)}
        style={{display: 'flex', justifyContent: 'space-between', gap: 8, width: '100%'}}
      >
        <span>{name}</span>
        <strong>
          {String(lower)} – {String(upper)}
        </strong>
      </button>
    );
  }

  return (
    <div role="group" aria-label={`${label} range filters`}>
      <svg role="img" aria-label={description} viewBox="0 0 260 48" width="100%">
        <g stroke="#475569" strokeWidth="1.5">
          <line x1={position(lowerWhisker)} x2={position(upperWhisker)} y1="24" y2="24" />
          {[lowerWhisker, upperWhisker].map((value, index) => (
            <line key={index} x1={position(value)} x2={position(value)} y1="16" y2="32" />
          ))}
          <rect
            x={position(firstQuartile)}
            width={position(thirdQuartile) - position(firstQuartile)}
            y="10"
            height="28"
            fill="#dbeafe"
          />
          <line x1={position(median)} x2={position(median)} y1="8" y2="40" strokeWidth="3" />
          {summary.lowerOutliers && <circle cx={position(min)} cy="24" r="3" fill="white" />}
          {summary.upperOutliers && <circle cx={position(max)} cy="24" r="3" fill="white" />}
        </g>
      </svg>
      <p>Filter by percentile range. Both ends are included.</p>
      {endpoints
        .slice(1)
        .map((upper, index) =>
          filter(`${index * 25}–${(index + 1) * 25}%`, [endpoints[index], upper])
        )}
      {summary.lowerOutliers &&
        filter(`Low outliers (${summary.lowerOutlierCount})`, summary.lowerOutliers)}
      {summary.upperOutliers &&
        filter(`High outliers (${summary.upperOutlierCount})`, summary.upperOutliers)}
      <p>
        Whiskers span {tick(lowerWhisker)} to {tick(upperWhisker)} within 1.5 × IQR of the box.
        Circles mark tail extremes.
      </p>
    </div>
  );
}
