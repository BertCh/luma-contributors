// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis/catalog';

export type ContributorField = {name: string; type: string; optional: boolean; jsdoc?: string};
export type ContributorContract = {
  props: readonly ContributorField[];
  outputs: readonly ContributorField[];
  mode?: {values: readonly string[]; optional: boolean};
};
export type ContributorDraft = {
  operator: GPUAnalysisOperatorIdentity;
  overload: number;
  values: Record<string, number | string | boolean>;
  bindings: Record<string, string>;
  missing: string[];
};

type Scalar = ContributorDraft['values'][string];
type ScalarType = 'number' | 'string' | 'boolean';
export type ContributorInputEdit =
  | {value: Scalar}
  | {kind: 'number' | 'string' | 'binding'; text: string};
type InputEdits = Readonly<Record<string, string | ContributorInputEdit>>;

function resolveConcreteContract(
  selected: ContributorContract,
  contracts: readonly ContributorContract[],
  mode: {value?: Scalar; binding?: string}
) {
  const selectedMode = selected.mode;
  if (!selectedMode || selectedMode.values.length < 2) return selected;
  if (mode.binding !== undefined) return undefined;
  const matches = contracts.flatMap(contract => {
    const candidate = contract.mode;
    if (
      !candidate ||
      !contract.props.length ||
      candidate.values.length >= selectedMode.values.length ||
      !candidate.values.every(value => selectedMode.values.includes(value)) ||
      !(mode.value === undefined
        ? candidate.optional
        : typeof mode.value === 'string' && candidate.values.includes(mode.value))
    )
      return [];
    return [{contract, breadth: candidate.values.length + Number(candidate.optional)}];
  });
  const narrowest = Math.min(...matches.map(match => match.breadth));
  const closest = matches.filter(match => match.breadth === narrowest);
  return closest.length === 1 ? closest[0].contract : undefined;
}

const FLATTENED_SIGNATURES = new Map([
  [
    '@luma-contributors/analysis/raster-analysis:GPUTensorFieldEigen',
    {
      fields: ['tensors', 'tensorCount', 'gradient'],
      message: 'Check the packed-tensor or raster-gradient input requirements.'
    }
  ],
  [
    '@luma-contributors/analysis/gpu-network:GPUNetworkTraversalAdapter',
    {
      fields: ['topology', 'nodeCount', 'adjacency', 'output'],
      message: 'Check the CSR or dense adjacency input requirements.'
    }
  ],
  [
    '@luma-contributors/analysis/dataframe-analysis:GPUSensitivityIndices',
    {
      fields: ['baseSampleCount', 'resampleCount', 'trajectoryCount', 'steps'],
      message: 'Check the Sobol or Morris input requirements.'
    }
  ],
  [
    '@luma-contributors/analysis/raster-analysis:GPUFlorence2',
    {
      fields: ['imageSize', 'image', 'promptTokens', 'crossAttention', 'token'],
      message: 'Check the encoder or decoder input requirements.'
    }
  ]
]);

/** Resolve the effective contract while keeping the original signature's saved index. */
export function getContributorSignature(
  operator: GPUAnalysisOperatorIdentity,
  contracts: readonly ContributorContract[],
  draft?: ContributorDraft
) {
  const signature = contracts[draft?.overload ?? 0];
  if (!signature?.props.length) return undefined;
  const concrete = resolveConcreteContract(signature, contracts, {
    value: draft && Object.hasOwn(draft.values, 'mode') ? draft.values['mode'] : undefined,
    binding: draft && Object.hasOwn(draft.bindings, 'mode') ? draft.bindings['mode'] : undefined
  });
  const contract = concrete ?? signature;
  const unchecked: string[] = [];
  if (!concrete) unchecked.push('Choose a concrete signature to check route-specific inputs.');
  const flattened = FLATTENED_SIGNATURES.get(`${operator.package}:${operator.exportName}`);
  if (
    flattened?.fields.every(name =>
      contract.props.some(field => field.name === name && field.optional)
    )
  ) {
    unchecked.push(flattened.message);
  }
  for (const {name, type, optional} of contract.props) {
    if (
      getContributorInputAlternatives(type).unchecked &&
      (!optional ||
        (draft && (Object.hasOwn(draft.values, name) || Object.hasOwn(draft.bindings, name))))
    ) {
      unchecked.push(`${name} has an incomplete input type.`);
    }
  }
  return {signature, contract, unchecked};
}

export function fieldKind(type: string) {
  const {choices, types, allowsBinding, unchecked} = getContributorInputAlternatives(type);
  if (!allowsBinding && !unchecked) {
    if (types.length === 1 && !choices.length) return types[0];
    if (!types.length && choices.length && choices.every(choice => typeof choice === 'string'))
      return choices;
  }
  return 'binding';
}

function splitInputAlternatives(type: string) {
  const alternatives: string[] = [];
  const delimiters = new Map([
    ['<', '>'],
    ['[', ']'],
    ['(', ')'],
    ['{', '}']
  ]);
  const stack: string[] = [];
  let quote = '';
  let start = 0;
  for (let index = 0; index < type.length; index++) {
    const character = type[index];
    if (quote) {
      if (character === '\\') index++;
      else if (character === quote) quote = '';
    } else if (character === '"' || character === "'" || character === '`') {
      quote = character;
    } else if (delimiters.has(character)) {
      stack.push(delimiters.get(character)!);
    } else if (character === '>' && type[index - 1] === '=') {
      continue;
    } else if (character === '>' || character === ']' || character === ')' || character === '}') {
      if (character !== stack.pop()) return undefined;
    } else if (character === '|' && !stack.length) {
      alternatives.push(type.slice(start, index).trim());
      start = index + 1;
    }
  }
  return !quote && !stack.length ? [...alternatives, type.slice(start).trim()] : undefined;
}

/** Read the display types used by the current inventory, including top-level literal unions. */
export function getContributorInputAlternatives(type: string) {
  const choices: Scalar[] = [];
  const types: ScalarType[] = [];
  let allowsBinding = false;
  const alternatives = /(?:…|\.\.\.)$/.test(type) ? undefined : splitInputAlternatives(type);
  let unchecked = !alternatives;
  for (const part of alternatives ?? []) {
    if (part === 'undefined') continue;
    if (part === 'true' || part === 'false') choices.push(part === 'true');
    else if (
      /^-?(?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?$/i.test(part) &&
      Number.isFinite(Number(part))
    ) {
      choices.push(Number(part));
    } else if (/^"(?:[^"\\]|\\.)*"$/.test(part)) {
      try {
        choices.push(JSON.parse(part));
      } catch {
        unchecked = true;
      }
    } else if (part === 'number' || part === 'string' || part === 'boolean') {
      types.push(part);
    } else if (/^(?:readonly\s+)?(?:[A-Z]\w*\b|\[|\{)/.test(part) || /\[\]$/.test(part)) {
      allowsBinding = true;
    } else {
      unchecked = true;
    }
  }
  return {
    choices,
    types,
    allowsBinding: allowsBinding || (unchecked && !choices.length && !types.length),
    unchecked
  };
}

type InputAlternatives = ReturnType<typeof getContributorInputAlternatives>;

function acceptsScalar({choices, types, unchecked}: InputAlternatives, value: Scalar) {
  return (
    choices.includes(value) ||
    ((unchecked || types.some(type => type === typeof value)) &&
      (typeof value === 'boolean' ||
        (typeof value === 'number' && Number.isFinite(value)) ||
        (typeof value === 'string' && value.trim().length > 0)))
  );
}

function acceptsBinding(alternatives: InputAlternatives, value: string) {
  return (
    (alternatives.allowsBinding || alternatives.unchecked) &&
    value.length > 0 &&
    value.trim() === value
  );
}

function readEdit(alternatives: InputAlternatives, edit: string | ContributorInputEdit) {
  if (typeof edit !== 'string') {
    if ('value' in edit) return {value: edit.value};
    if (!edit.text.trim()) return {};
    if (edit.kind === 'binding') return {binding: edit.text.trim()};
    return {value: edit.kind === 'number' ? Number(edit.text) : edit.text};
  }
  if (!edit.trim()) return {};
  const {choices, types} = alternatives;
  if (choices.includes(edit)) return {value: edit};
  const literal = choices.find(value => String(value) === edit);
  if (literal !== undefined) return {value: literal};
  if (types.includes('string')) return {value: edit};
  if (types.includes('boolean') && (edit === 'true' || edit === 'false'))
    return {value: edit === 'true'};
  if (types.includes('number') && Number.isFinite(Number(edit))) return {value: Number(edit)};
  return {binding: edit.trim()};
}

/** Use the complete signature collection to resolve merged contracts by mode. */
export function makeContributorDraft(
  operator: GPUAnalysisOperatorIdentity,
  contracts: readonly ContributorContract[],
  overload: number,
  edits: InputEdits
): ContributorDraft;
/** A single contract can be supplied for a concrete signature. */
export function makeContributorDraft(
  operator: GPUAnalysisOperatorIdentity,
  contract: ContributorContract,
  overload: number,
  edits: InputEdits,
  contracts?: readonly ContributorContract[]
): ContributorDraft;
export function makeContributorDraft(
  operator: GPUAnalysisOperatorIdentity,
  source: ContributorContract | readonly ContributorContract[],
  overload: number,
  edits: InputEdits,
  siblings?: readonly ContributorContract[]
): ContributorDraft {
  const contracts = 'props' in source ? siblings : source;
  const selected = contracts ? contracts[overload] : 'props' in source ? source : undefined;
  if (!selected) throw new Error(`Signature ${overload + 1} is unavailable.`);
  const concrete = getDraftContract(selected, contracts ?? [], edits);
  if (!concrete) {
    if (!contracts) {
      throw new Error(
        `Signature ${overload + 1} is merged. Pass the complete signature collection.`
      );
    }
    throw new Error(
      `Signature ${overload + 1} is unresolved. Choose a mode with a concrete signature.`
    );
  }
  return readContributorDraft(operator, concrete, overload, edits);
}

/** Keep a draft editable while the user is still choosing a mode. */
export function makeEditableContributorDraft(
  operator: GPUAnalysisOperatorIdentity,
  contracts: readonly ContributorContract[],
  overload: number,
  edits: InputEdits
): ContributorDraft {
  const selected = contracts[overload];
  if (!selected) throw new Error(`Signature ${overload + 1} is unavailable.`);
  return readContributorDraft(
    operator,
    getDraftContract(selected, contracts, edits) ?? selected,
    overload,
    edits
  );
}

function getDraftContract(
  selected: ContributorContract,
  contracts: readonly ContributorContract[],
  edits: InputEdits
) {
  const modeField = selected.mode && selected.props.find(field => field.name === 'mode');
  const mode =
    modeField && Object.hasOwn(edits, 'mode')
      ? readEdit(getContributorInputAlternatives(modeField.type), edits['mode'])
      : {};
  return resolveConcreteContract(selected, contracts, mode);
}

function readContributorDraft(
  operator: GPUAnalysisOperatorIdentity,
  contract: ContributorContract,
  overload: number,
  edits: InputEdits
): ContributorDraft {
  const values: ContributorDraft['values'] = Object.create(null);
  const bindings: ContributorDraft['bindings'] = Object.create(null);
  const missing: string[] = [];
  for (const field of contract.props) {
    const alternatives = getContributorInputAlternatives(field.type);
    const {value, binding} = readEdit(
      alternatives,
      Object.hasOwn(edits, field.name) ? edits[field.name] : ''
    );
    if (value !== undefined && acceptsScalar(alternatives, value)) values[field.name] = value;
    else if (binding !== undefined && acceptsBinding(alternatives, binding))
      bindings[field.name] = binding;
    else if (!field.optional) missing.push(field.name);
  }
  return {
    operator: {package: operator.package, exportName: operator.exportName},
    overload,
    values,
    bindings,
    missing
  };
}

/** Recheck saved values against the current signature. Never coerce a binding to a literal. */
export function checkContributorDraft(
  draft: ContributorDraft,
  contracts: readonly ContributorContract[]
) {
  const signature = contracts[draft.overload];
  if (!signature) {
    return {errors: ['Signature ' + (draft.overload + 1) + ' is unavailable.'], missing: []};
  }
  const contract = getContributorSignature(draft.operator, contracts, draft)?.contract ?? signature;
  return checkContributorContract(draft, contract);
}

/** Validate values and bindings against a resolved contract. */
export function checkContributorContract(draft: ContributorDraft, contract: ContributorContract) {
  const fields = new Map(contract.props.map(field => [field.name, field]));
  const alternativesByField = new Map(
    contract.props.map(field => [field.name, getContributorInputAlternatives(field.type)])
  );
  const valid = new Set<string>();
  const errors: string[] = [];
  for (const group of ['values', 'bindings'] as const) {
    for (const [name, value] of Object.entries(draft[group])) {
      const field = fields.get(name);
      const alternatives = alternativesByField.get(name);
      if (
        field &&
        alternatives &&
        (group === 'values'
          ? acceptsScalar(alternatives, value)
          : typeof value === 'string' &&
            acceptsBinding(alternatives, value) &&
            !Object.hasOwn(draft.values, name))
      ) {
        valid.add(name);
      } else {
        errors.push(field ? name + ' requires ' + field.type + '.' : 'Unknown input ' + name + '.');
      }
    }
  }
  return {
    errors,
    missing: contract.props
      .filter(field => !field.optional && !valid.has(field.name))
      .map(field => field.name)
  };
}
