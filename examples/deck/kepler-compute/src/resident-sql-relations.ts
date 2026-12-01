// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  KeplerArrowDataset,
  KeplerComputeSession,
  KeplerDatasetReference,
  KeplerDatasetSnapshot
} from '@luma-contributors/kepler';

type ResidentSqlRelation = {
  readonly name: string;
  readonly dataset: KeplerDatasetSnapshot<KeplerArrowDataset>;
};

const ACTIVE_SOURCES = new WeakMap<KeplerComputeSession, Set<KeplerDatasetReference>>();

/** DuckDB folds ASCII letters in identifiers, including quoted ones. */
export function foldResidentSqlIdentifier(name: string): string {
  return name.replace(/[A-Z]/g, letter => letter.toLowerCase());
}

/** Binds a SQL column to one physical name, declining ambiguous schemas. */
export function resolveResidentSqlColumnName(
  names: readonly string[],
  requested: string
): string | undefined {
  const folded = foldResidentSqlIdentifier(requested);
  const matches = names.filter(name => foldResidentSqlIdentifier(name) === folded);
  return matches.length === 1 ? matches[0] : undefined;
}

/** The SQL explorer's active source can provide the default observations alias. */
export function registerResidentSqlActiveSource(
  session: KeplerComputeSession,
  source: KeplerDatasetReference
): () => void {
  let sources = ACTIVE_SOURCES.get(session);
  if (!sources) {
    sources = new Set();
    ACTIVE_SOURCES.set(session, sources);
  }
  sources.add(source);
  return () => sources.delete(source);
}

/** One relation namespace for both planners, including datasets with no GPU-readable columns. */
export function getResidentSqlRelations(
  session: KeplerComputeSession
): Map<string, ResidentSqlRelation> {
  const snapshots = session.registry.getDatasetFootprints().flatMap(({id}) => {
    const dataset = session.registry.getDataset<KeplerArrowDataset>(id);
    return dataset ? [dataset] : [];
  });
  const relations = new Map<string, ResidentSqlRelation>();
  const physicalNames = new Set<string>();
  const ambiguousAliases = new Set<string>();
  for (const dataset of snapshots) {
    const name = foldResidentSqlIdentifier(dataset.id);
    if (physicalNames.has(name)) relations.delete(name);
    else relations.set(name, {name: dataset.id, dataset});
    physicalNames.add(name);
  }
  for (const dataset of snapshots) {
    const bare = dataset.id.replace(/[^A-Za-z0-9_]/g, '_');
    const name = bare.toLowerCase();
    if (physicalNames.has(name) || ambiguousAliases.has(name)) continue;
    if (relations.has(name)) {
      relations.delete(name);
      ambiguousAliases.add(name);
    } else {
      relations.set(name, {name: bare, dataset});
    }
  }
  const alias = 'observations';
  if (!physicalNames.has(alias) && !relations.has(alias) && !ambiguousAliases.has(alias)) {
    const active = new Set<KeplerDatasetSnapshot<KeplerArrowDataset>>();
    for (const {datasetId, revision} of ACTIVE_SOURCES.get(session) ?? []) {
      const dataset = snapshots.find(
        candidate => candidate.id === datasetId && candidate.revision === revision
      );
      if (dataset) active.add(dataset);
    }
    if (active.size === 1) {
      const [dataset] = active;
      relations.set(alias, {name: alias, dataset});
    }
  }
  return relations;
}
