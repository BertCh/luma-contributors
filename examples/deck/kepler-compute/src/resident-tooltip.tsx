// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import React, {useCallback} from 'react';
export {ResidentHoverIdentity, getResidentHoverIdentity} from './resident-hover-identity';
import {ResidentSelectGeometryControl} from './resident-select-geometry-control';
import {getConsumerStateMessage, makeConsumerState} from './resident-consumer-state';
import {
  formatTooltipValue,
  getTooltipComputedProvider,
  getTooltipComputedRevision,
  readTooltipValues,
  resolveTooltipFields,
  subscribeTooltipComputedProvider,
  type ResidentTooltipFieldConfig
} from './resident-tooltip-fields';
import {
  compareTooltipValues,
  formatTooltipDifference,
  type ResidentTooltipCompareType
} from './resident-tooltip-compare';
import {useResidentPanelRequest} from './resident-panel-request';
import type {ResidentTooltipPin} from './resident-tooltip-pin';
export type {ResidentTooltipPin} from './resident-tooltip-pin';

export type ResidentTooltipReader = (
  datasetId: string,
  layerId: string,
  sourceRowIndex: number,
  fieldNames: readonly string[],
  isCurrent?: () => boolean
) => Promise<Record<string, string | number | boolean | null> | null>;

export function ResidentTooltip({
  datasetId,
  layerId,
  sourceRowIndex,
  readTooltip,
  fieldNames,
  fields,
  revisionKey = '',
  getRevision = () => revisionKey,
  subscribe,
  compare,
  geometrySelectionUnavailable
}: {
  datasetId: string;
  layerId: string;
  sourceRowIndex: number;
  readTooltip: ResidentTooltipReader;
  fieldNames: readonly string[];
  /** Native fieldsToShow entries with formats; takes precedence over fieldNames. */
  fields?: readonly ResidentTooltipFieldConfig[];
  /** Changes whenever the displayed dataset/selection revision changes. */
  revisionKey?: string;
  getRevision?: () => string;
  subscribe?: (listener: () => void) => () => void;
  /** Native compare mode: the click-pinned row to compare the hovered row against. */
  compare?: {type: ResidentTooltipCompareType; pin: ResidentTooltipPin};
  geometrySelectionUnavailable?: boolean;
}): React.JSX.Element {
  const resolved = resolveTooltipFields(fields ?? fieldNames.map(name => ({name})));
  const requestKey = JSON.stringify([datasetId, layerId, sourceRowIndex, resolved.fields]);
  const names = resolved.fields.map(field => field.name);
  const getTooltipRevision = () =>
    JSON.stringify([getRevision(), getTooltipComputedRevision(datasetId)]);
  const subscribeTooltip = useCallback(
    (listener: () => void) => {
      const unsubscribeSource = subscribe?.(listener);
      const unsubscribeComputed = subscribeTooltipComputedProvider(datasetId, listener);
      return () => {
        unsubscribeSource?.();
        unsubscribeComputed();
      };
    },
    [datasetId, subscribe]
  );
  const {response, viewAvailable} = useResidentPanelRequest({
    source: readTooltip,
    subscribe: subscribeTooltip,
    getRevision: getTooltipRevision,
    requestKey,
    read: () => {
      const computedProvider = getTooltipComputedProvider(datasetId);
      return readTooltipValues({
        getRevision: getTooltipRevision,
        readOriginal: () => readTooltip(datasetId, layerId, sourceRowIndex, names),
        readComputed: computedProvider
          ? () => computedProvider(datasetId, layerId, sourceRowIndex)
          : undefined
      });
    }
  });
  const pin = compare?.pin;
  const subscribePin = useCallback(
    (listener: () => void) => {
      const unsubscribeSource = subscribe?.(listener);
      const unsubscribeView = pin?.view.subscribe(listener);
      return () => {
        unsubscribeSource?.();
        unsubscribeView?.();
      };
    },
    [pin, subscribe]
  );
  const {response: comparison} = useResidentPanelRequest({
    source: pin,
    subscribe: subscribePin,
    getRevision: () => JSON.stringify([getRevision(), pin?.datasetRevision, pin?.getRevision()]),
    requestKey,
    read: () => {
      const revision = pin?.getRevision();
      if (!pin || revision == null) return Promise.resolve(null);
      return readTooltip(
        pin.datasetId,
        pin.layerId,
        pin.sourceRowIndex,
        names,
        () => pin.getRevision() === revision
      );
    }
  });
  const state = !viewAvailable
    ? makeConsumerState('stale', 'tooltip', 'This map view is unavailable.')
    : response?.error !== undefined
      ? makeConsumerState('error', 'tooltip', response.error)
      : (response?.value ?? null);
  const pinned = comparison?.value ?? null;
  const formats = new Map(resolved.fields.map(field => [field.name, field.format]));
  const comparisons =
    state?.status === 'ready' && compare && pinned
      ? new Map(
          // Identity entries such as Row are not configured fields, so they never get a delta.
          compareTooltipValues(pinned, state.value, compare.type)
            .filter(entry => formats.has(entry.name))
            .map(entry => [entry.name, entry])
        )
      : null;
  return (
    <section
      aria-label="Data inspection"
      data-resident-tooltip
      data-resident-tooltip-row={sourceRowIndex}
      data-resident-tooltip-compare-row={pin?.sourceRowIndex}
    >
      {state === null ? (
        <p role="status" data-resident-consumer-state="pending">
          Reading selected row…
        </p>
      ) : state.status === 'ready' ? (
        <dl>
          {Object.entries(state.value).map(([name, value]) => {
            const comparison = comparisons?.get(name);
            return (
              <div key={name}>
                <dt>{name}</dt>
                <dd>
                  {formatTooltipValue(value, formats.get(name))}
                  {comparison && compare && typeof value === 'number' && (
                    <span data-resident-tooltip-difference>
                      {' '}
                      (
                      {formatTooltipDifference(
                        comparison.difference,
                        compare.type,
                        formats.get(name)
                      )}
                      )
                    </span>
                  )}
                </dd>
              </div>
            );
          })}
        </dl>
      ) : (
        <p
          role={state.status === 'error' ? 'alert' : 'status'}
          data-resident-consumer-state={state.status}
        >
          {getConsumerStateMessage(state)}
        </p>
      )}
      {resolved.truncated && <p>Showing the first 8 selected fields.</p>}
      {geometrySelectionUnavailable && <ResidentSelectGeometryControl />}
    </section>
  );
}
