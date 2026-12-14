// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import './parameter-controls.css';

export type ContributorParameter = {
  id: string;
  label: string;
  min: number;
  max: number;
  /** Increment used when editing the control. */
  step: number;
  default: number;
  /** Numeric values may be continuous, whole, or restricted to slider ticks. */
  valueDomain?: 'continuous' | 'integer' | 'grid';
  /** The value of an enumerated parameter is the zero-based option index. */
  options?: readonly string[];
  unit?: string;
};

export type ParameterControlsProps = {
  parameters: readonly ContributorParameter[];
  values: Readonly<Record<string, number>>;
  onChange: (patch: Record<string, number>) => void;
  disabled?: boolean;
};

export function readParameterValue(
  parameter: ContributorParameter,
  values: Readonly<Record<string, number>>
) {
  const value = values[parameter.id];
  return Number.isFinite(value) ? value : parameter.default;
}

export function getParameterValueDomain(parameter: ContributorParameter) {
  const {min, max, step, valueDomain} = parameter;
  // Older scene descriptors encode integer controls through their bounds and step.
  return (
    valueDomain ??
    (step > 0 && [min, max, step, parameter.default].every(Number.isSafeInteger)
      ? 'integer'
      : 'continuous')
  );
}

export function acceptsParameterValue(parameter: ContributorParameter, value: unknown) {
  const {min, max, step, options} = parameter;
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max)
    return false;
  if (options?.length) return Number.isInteger(value) && value >= 0 && value < options.length;
  const domain = getParameterValueDomain(parameter);
  if (domain === 'integer') return Number.isSafeInteger(value);
  if (domain === 'continuous') return true;
  if (step <= 0) return false;
  const nearest = min + Math.round((value - min) / step) * step;
  return Math.abs(value - nearest) <= Math.min(step * 1e-6, Math.max(1, Math.abs(value)) * 1e-11);
}

function decimalPlaces(value: number): number {
  const [coefficient, exponent = '0'] = String(value).split('e');
  return Math.max(0, (coefficient.split('.')[1]?.length ?? 0) - Number(exponent));
}

function snapValue({min, max, step}: ContributorParameter, value: number): number {
  const bounded = Math.max(min, Math.min(max, value));
  if (step <= 0 || min === max) return bounded;

  // Compare against a decimal midpoint so ties round up even when subtracting
  // the minimum loses precision (e.g. 1.005 on a 0.01 grid starting at 1).
  const precision = Math.min(99, Math.max(decimalPlaces(min), decimalPlaces(step)));
  const index = Math.floor((bounded - min) / step);
  const midpoint = Number((min + (index + 0.5) * step).toFixed(precision + 1));
  const upper = Number((min + (index + 1) * step).toFixed(precision));
  // Like the native slider, stop at the last whole step if max is off the grid.
  if (bounded >= midpoint && upper <= max) return upper;
  return Number((min + index * step).toFixed(precision));
}

function getOnIndex(options: readonly string[]): number | undefined {
  if (options.length !== 2) return undefined;
  const [first, second] = options.map(option => option.trim().toLowerCase());
  if ((first === 'off' && second === 'on') || (first === 'false' && second === 'true')) {
    return 1;
  }
  if ((first === 'on' && second === 'off') || (first === 'true' && second === 'false')) {
    return 0;
  }
  return undefined;
}

type ControlProps = {
  parameter: ContributorParameter;
  value: number;
  onChange: (value: number) => void;
  disabled: boolean;
};

function NumericControl({parameter, value: reportedValue, onChange, disabled}: ControlProps) {
  const {label, unit} = parameter;
  const editParameter =
    getParameterValueDomain(parameter) === 'integer'
      ? {
          ...parameter,
          min: Math.ceil(parameter.min),
          max: Math.floor(parameter.max),
          step: Math.max(1, Math.round(parameter.step))
        }
      : parameter;
  const {min, max, step} = editParameter;
  const value = acceptsParameterValue(parameter, reportedValue)
    ? reportedValue
    : snapValue(editParameter, reportedValue);
  const inputId = React.useId();
  const [draft, setDraft] = React.useState<string | null>(null);
  const progress = max > min ? (value - min) / (max - min) : 0;
  const inputStep = snapValue(editParameter, value) === value ? step : 'any';

  function commit(input: HTMLInputElement) {
    setDraft(null);
    if (
      disabled ||
      draft === null ||
      !Number.isFinite(input.valueAsNumber) ||
      input.valueAsNumber === value
    )
      return;
    const next =
      input.valueAsNumber === parameter.default
        ? parameter.default
        : snapValue(editParameter, input.valueAsNumber);
    if (next !== value && acceptsParameterValue(parameter, next)) onChange(next);
  }

  return (
    <div className="parameter-row">
      <label htmlFor={inputId}>{label}</label>
      <div className="parameter-entry">
        <input
          type="number"
          aria-label={unit ? `${label} value (${unit.trim()})` : `${label} value`}
          min={min}
          max={max}
          step={inputStep}
          value={draft ?? value}
          disabled={disabled}
          onChange={event => setDraft(event.currentTarget.value)}
          onBlur={event => commit(event.currentTarget)}
          onKeyDown={event => {
            if (event.key === 'Enter' || event.key === 'Escape') {
              event.preventDefault();
              if (event.key === 'Enter') commit(event.currentTarget);
              else setDraft(null);
            }
          }}
        />
        {unit && <span>{unit}</span>}
      </div>
      <input
        id={inputId}
        type="range"
        min={min}
        max={max}
        step={inputStep}
        value={value}
        aria-valuetext={unit ? `${value} ${unit.trim()}` : undefined}
        disabled={disabled}
        style={{backgroundSize: `${progress * 100}% 4px, 100% 4px`}}
        onChange={event => {
          const next = snapValue(editParameter, event.currentTarget.valueAsNumber);
          if (acceptsParameterValue(parameter, next)) onChange(next);
        }}
      />
    </div>
  );
}

function OptionControl({
  parameter,
  options,
  value,
  onChange,
  disabled
}: ControlProps & {options: readonly string[]}) {
  const inputId = React.useId();
  const onIndex = getOnIndex(options);
  const checked = value === onIndex;
  return (
    <div className="parameter-row">
      <label htmlFor={inputId}>{parameter.label}</label>
      {onIndex === undefined ? (
        <select
          id={inputId}
          value={value}
          disabled={disabled}
          title={options[value]}
          onChange={event => onChange(Number(event.currentTarget.value))}
        >
          {options.map((option, index) => (
            <option key={index} value={index}>
              {option}
            </option>
          ))}
        </select>
      ) : (
        <button
          id={inputId}
          type="button"
          role="switch"
          aria-checked={checked}
          disabled={disabled}
          onClick={() => onChange(checked ? 1 - onIndex : onIndex)}
        >
          {checked ? 'On' : 'Off'}
        </button>
      )}
    </div>
  );
}

/** Controlled inspector. Edits patch one id, while Reset sends all declared defaults together. */
export function ParameterControls({
  parameters,
  values,
  onChange,
  disabled = false
}: ParameterControlsProps) {
  const headingId = React.useId();
  const changed = parameters.some(
    parameter => readParameterValue(parameter, values) !== parameter.default
  );
  return (
    <section className="luma-parameter-controls" aria-labelledby={headingId}>
      <div className="parameter-heading">
        <h3 id={headingId}>Parameters</h3>
        <button
          type="button"
          aria-label="Reset parameters"
          disabled={disabled || !changed}
          onClick={() =>
            onChange(Object.fromEntries(parameters.map(item => [item.id, item.default])))
          }
        >
          <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true">
            <path d="M2 2.5v4h4 M2.3 6.5a6 6 0 1 1 .5 4.5" />
          </svg>
          Reset
        </button>
      </div>
      {parameters.map(parameter => {
        const {id, options} = parameter;
        const value = readParameterValue(parameter, values);
        const props = {
          parameter,
          disabled,
          onChange: (next: number) => onChange({[id]: next})
        };
        return options?.length ? (
          <OptionControl
            key={id}
            {...props}
            options={options}
            value={Math.max(0, Math.min(options.length - 1, Math.round(value)))}
          />
        ) : (
          <NumericControl key={id} {...props} value={value} />
        );
      })}
    </section>
  );
}
