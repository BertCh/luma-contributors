// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const offset = {type: 'integer', minimum: 0, description: 'Zero-based start of page.'};
const toolId = {type: 'string', description: 'ID from list_analysis_tools'};
const layerId = {
  type: 'string',
  description:
    'Optional primary layer ID from list_analysis_layers. Defaults to the Toolbox input. Switching to the active map layer keeps its filters. Other layers use all rows.'
};
const values = {
  type: 'object',
  description:
    'Parameter keys and primitive values from describe_analysis_tool. Omit inactive settings.'
};
const engine = {
  type: 'string',
  enum: ['WebGPU', 'CPU'],
  description:
    'Optional engine from describe_analysis_tool engines. Omit to use the preferred engine, with a CPU fallback when WebGPU is unavailable.'
};
export const definitions = [
  {
    name: 'list_analysis_tools',
    description:
      'Find compatible tools by GIS term, 12 per page. Check describe_analysis_tool for required settings.',
    properties: {
      layerId,
      offset,
      query: {
        type: 'string',
        description: 'Optional tool name or question, e.g. spatial join or heatmap.'
      }
    }
  },
  {
    name: 'describe_analysis_tool',
    description:
      'Inspect a Luma Atlas tool without changing the form. Supply partial values to refresh dependent choices, active defaults and validation.',
    properties: {toolId, layerId, values}
  },
  {
    name: 'prepare_analysis_tool',
    description:
      'Fill the Luma Atlas Toolbox form for review. Omitted settings use defaults. Use run_analysis_tool for direct execution.',
    properties: {toolId, layerId, values}
  },
  {
    name: 'read_analysis_findings',
    description:
      'Read the summary and aggregate tests for one run when row access is enabled. Defaults to the selected result. Use runId for earlier or intermediate steps.',
    properties: {layerId, runId: {type: 'string'}}
  },
  {
    name: 'list_analysis_layers',
    description:
      'List map layer IDs, geometry types, row counts and recent run IDs with source and output links. Optionally filter layers by name without returning filenames.',
    properties: {offset, query: {type: 'string'}}
  },
  {
    name: 'read_analysis_schema',
    description: 'Read field names and color field for one layer, 40 per page.',
    properties: {layerId, offset}
  },
  {
    name: 'summarize_analysis_field',
    description:
      'Get a distribution for one numeric field over selected rows when row access is enabled. Defaults to the color field.',
    properties: {layerId, field: {type: 'string'}}
  },
  {
    name: 'read_analysis_rows',
    description:
      'Read up to 10 rows and 8 named fields from features or a result table when row access is enabled. Optional exact filter and numeric ordering.',
    properties: {
      layerId,
      fields: {type: 'array', items: {type: 'string'}, minItems: 1, maxItems: 8},
      table: {type: 'boolean'},
      offset: {type: 'integer', minimum: 0},
      limit: {type: 'integer', minimum: 1, maximum: 10},
      sortBy: {
        type: 'string',
        description:
          'Order finite decimal values. Exclude nonnumeric or missing cells. Ties keep source order.'
      },
      descending: {type: 'boolean'},
      filterField: {type: 'string'},
      equals: {
        type: 'string',
        description: 'Match the exact text representation of a non-null cell in filterField.'
      }
    }
  },
  {
    name: 'show_analysis_layer',
    description:
      'Bring a source or result layer to the front of the map. Switching layers clears the current filters.',
    properties: {layerId}
  },
  {
    name: 'run_analysis_tool',
    description:
      'Run one local analysis on the chosen input and display its result on the map. Returns IDs and the engine used. Filter by attribute requires row access. Read findings separately.',
    properties: {toolId, layerId, values, engine}
  },
  {
    name: 'run_analysis_pipeline',
    description:
      'Run ordered local tools as a custom workflow. Each step reads the previous output by default. Use active for the original selection or step-1, step-2 etc. for an earlier output. Only the final step is kept by default. Returns IDs and the engine used for each step. Filter by attribute requires row access.',
    properties: {
      layerId,
      name: {type: 'string'},
      save: {
        type: 'boolean',
        description: 'Ask the user to save or replace the Model builder workflow after the run.'
      },
      steps: {
        type: 'array',
        minItems: 1,
        maxItems: 32,
        items: {
          type: 'object',
          additionalProperties: false,
          required: ['toolId'],
          properties: {
            toolId,
            values,
            engine,
            source: {type: 'string'},
            name: {type: 'string'},
            keep: {type: 'boolean'}
          }
        }
      }
    }
  }
] as const;

export function toolSchema(name: string, properties: object) {
  return {
    type: 'object',
    properties,
    required:
      'toolId' in properties
        ? ['toolId']
        : 'steps' in properties
          ? ['steps']
          : 'fields' in properties
            ? ['fields']
            : name === 'show_analysis_layer'
              ? ['layerId']
              : [],
    additionalProperties: false
  };
}
export function isReadOnly(name: string) {
  return (
    name.startsWith('list_') ||
    name.startsWith('read_') ||
    name.startsWith('describe_') ||
    name.startsWith('summarize_')
  );
}
