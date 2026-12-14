// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';

type Field = {key: string; issue: string};

/** Pick a usable initial field, then keep the choice explicit across filter changes. */
export function useGPUField<Choice extends Field>(
  fields: readonly Choice[],
  preferred: string,
  label: string,
  pending: boolean
) {
  const available = fields.filter(item => !item.issue);
  const [field, setField] = React.useState(() => {
    const choices = available.length ? available : fields;
    return choices.find(item => item.key === preferred)?.key ?? choices[0]?.key ?? '';
  });
  const selected = fields.find(item => item.key === field);
  const issueId = React.useId();
  const issue = selected?.issue || (!selected ? 'Choose a numeric field.' : '');
  const picker = (
    <>
      <label>
        {label}
        <select
          value={field}
          disabled={pending || !available.length}
          aria-invalid={Boolean(issue)}
          aria-describedby={issue ? issueId : undefined}
          onChange={event => setField(event.target.value)}
        >
          {issue && (
            <option value={field} disabled>
              Unavailable · {field || 'No numeric fields'}
            </option>
          )}
          {available.map(item => (
            <option key={item.key} value={item.key}>
              {item.key}
            </option>
          ))}
        </select>
      </label>
      {issue && (
        <small id={issueId} role="status">
          {issue} {available.length > 0 && 'You can also choose another field.'}
        </small>
      )}
    </>
  );
  return {picker, selected: selected?.issue ? undefined : selected};
}

export function WebGPUNotice({title}: {title: string}) {
  return (
    <div className="gis-form gis-statistics">
      <strong>{title}</strong>
      <small role="status">Open this map in a WebGPU browser on HTTPS or localhost.</small>
    </div>
  );
}
