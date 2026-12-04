// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FIRST_EMPTY_ROUND, PEAK_ROUND, PEAK_SIZE, SEARCH} from './search-data';
import './iteration.css';

const BAR_WIDTH = 420;
const BAR_HEIGHT = 132;

export function FrontierBars({
  round = PEAK_ROUND,
  onRound
}: {
  round?: number;
  onRound?: (round: number) => void;
}) {
  const top = 22;
  const bottom = BAR_HEIGHT - 24;
  const left = 30;
  const step = (BAR_WIDTH - left - 4) / SEARCH.frontier.length;
  const scale = (bottom - top) / PEAK_SIZE;
  return (
    <svg
      className="iteration-bars"
      viewBox={`0 0 ${BAR_WIDTH} ${BAR_HEIGHT}`}
      role="img"
      aria-label={`Nodes in each round's queue: rising to ${PEAK_SIZE} at round ${PEAK_ROUND} and falling to 0 at round ${FIRST_EMPTY_ROUND}. Round ${round} has ${SEARCH.frontier[round]}.`}
    >
      <line className="iteration-bars__axis" x1={left} x2={BAR_WIDTH} y1={bottom} y2={bottom} />
      <text className="iteration-bars__tick" x={left - 6} y={top + 4} textAnchor="end">
        {PEAK_SIZE}
      </text>
      <text className="iteration-bars__tick" x={left - 6} y={bottom} textAnchor="end">
        0
      </text>
      {SEARCH.frontier.map((size, index) => {
        const x = left + index * step;
        const height = Math.max(size * scale, 0);
        return (
          <g
            key={index}
            className="iteration-bars__bar"
            onClick={onRound && (() => onRound(index))}
          >
            <rect x={x} y={top} width={step} height={bottom - top} fill="transparent" />
            {size > 0 ? (
              <rect
                data-current={index === round ? 'true' : undefined}
                x={x + 1}
                y={bottom - height}
                width={step - 2}
                height={height}
              />
            ) : (
              <rect data-empty="true" x={x + 1} y={bottom - 3} width={step - 2} height={3} />
            )}
          </g>
        );
      })}
      <text
        className="iteration-bars__value"
        x={left + (round + 0.5) * step}
        y={bottom - SEARCH.frontier[round] * scale - 5}
        textAnchor="middle"
      >
        {SEARCH.frontier[round]}
      </text>
      {[0, 10, 20, 30, FIRST_EMPTY_ROUND].map(index => (
        <text
          key={index}
          className="iteration-bars__tick"
          x={left + (index + 0.5) * step}
          y={bottom + 16}
          textAnchor="middle"
        >
          {index}
        </text>
      ))}
    </svg>
  );
}
