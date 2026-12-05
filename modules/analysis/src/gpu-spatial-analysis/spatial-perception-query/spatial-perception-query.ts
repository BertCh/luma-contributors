// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {formatSpatialPerceptionGrounding} from './spatial-query-grounding';
import {writeMolmoGrounding} from './molmo-grounding';
import {
  readSpatialPerceptionToolCall,
  type SpatialPerceptionToolCall
} from './spatial-perception-tools';
import type {
  SpatialPerceptionAnswer,
  SpatialPerceptionQueryStages,
  SpatialPerceptionToolValues,
  SpatialQueryEvidence,
  SpatialQueryLabelMask,
  SpatialQueryObjectSelection,
  SpatialQueryPublication
} from './spatial-query-stages';

export type SpatialPerceptionQueryProps<PointRows, ObjectRows> = {
  readonly id?: string;
  /** Open a query-local scope against a single scene snapshot. Called once per valid tool call. */
  readonly openQuery: () => SpatialPerceptionQueryStages<PointRows, ObjectRows>;
};

type QueryPlan = {
  readAnswer(): Promise<SpatialPerceptionAnswer>;
  masks?: SpatialQueryPublication<readonly SpatialQueryLabelMask[]>;
};

const DEFAULT_ID = 'spatial-perception-query';

function publishAnswer<Name extends keyof SpatialPerceptionToolValues>(
  name: Name,
  result: SpatialQueryPublication<SpatialPerceptionToolValues[Name]>
): () => Promise<{name: Name} & SpatialQueryEvidence<SpatialPerceptionToolValues[Name]>> {
  return async () => {
    const {value, status} = await result.read();
    return {name, value, status};
  };
}

/**
 * Route typed tool calls through a caller's perception graph, then materialize the answer.
 * Requests never supply WGSL, graph IDs, dispatch sizes or arbitrary function names.
 */
export class SpatialPerceptionQuery<PointRows = unknown, ObjectRows = unknown> {
  readonly id: string;
  private readonly openQuery: SpatialPerceptionQueryProps<PointRows, ObjectRows>['openQuery'];

  constructor(props: SpatialPerceptionQueryProps<PointRows, ObjectRows>) {
    const {id = DEFAULT_ID, openQuery} = props;
    validateRequirement(
      DEFAULT_ID,
      typeof id === 'string' && id.length > 0,
      'id must be a nonempty string'
    );
    validateRequirement(
      id,
      typeof openQuery === 'function',
      'openQuery must be a query scope factory'
    );
    this.id = id;
    this.openQuery = openQuery;
  }

  /** Read only the sparse or scalar answer required by this tool call. */
  dispatch<Call extends SpatialPerceptionToolCall>(
    request: Call
  ): Promise<Extract<SpatialPerceptionAnswer, {name: Call['name']}>>;
  dispatch(request: unknown): Promise<SpatialPerceptionAnswer>;
  async dispatch(request: unknown): Promise<SpatialPerceptionAnswer> {
    return this.execute(request, false, answer => answer);
  }

  /** Export Molmo JSON. Only findObjects and describeScene support explicit dense mask publication. */
  async dispatchGrounding(
    request: unknown,
    {includeMasks = false}: {readonly includeMasks?: boolean} = {}
  ): Promise<string> {
    return this.execute(request, includeMasks, (answer, masks) =>
      writeMolmoGrounding(formatSpatialPerceptionGrounding(answer, masks))
    );
  }

  private async execute<Result>(
    request: unknown,
    includeMasks: boolean,
    finish: (
      answer: SpatialPerceptionAnswer,
      masks?: SpatialQueryEvidence<readonly SpatialQueryLabelMask[]>
    ) => Result
  ): Promise<Result> {
    const call = readSpatialPerceptionToolCall(request);
    validateRequirement(
      this.id,
      !includeMasks || call.name === 'findObjects' || call.name === 'describeScene',
      'includeMasks requires findObjects or describeScene'
    );
    const stages = this.openQuery();
    try {
      const plan = this.plan(call, stages, includeMasks);
      await stages.submit();
      const answer = await plan.readAnswer();
      const masks = await plan.masks?.read();
      return finish(answer, masks);
    } finally {
      await stages.close();
    }
  }

  private plan(
    call: SpatialPerceptionToolCall,
    stages: SpatialPerceptionQueryStages<PointRows, ObjectRows>,
    includeMasks: boolean
  ): QueryPlan {
    switch (call.name) {
      case 'findObjects': {
        const selection =
          'class' in call.arguments
            ? this.requireStage(stages, 'selectObjects').selectObjects(call.arguments.class)
            : this.requireStage(stages, 'pointByText').pointByText(call.arguments.text);
        return this.planSelection(call.name, stages, selection, includeMasks);
      }
      case 'describeScene':
        return this.planSelection(
          call.name,
          stages,
          this.requireStage(stages, 'selectObjects').selectObjects(),
          includeMasks
        );
      case 'count':
        return {
          readAnswer: publishAnswer(
            call.name,
            this.requireStage(stages, 'countObjects').countObjects(call.arguments.class)
          )
        };
      case 'relate':
        return {
          readAnswer: publishAnswer(
            call.name,
            this.requireStage(stages, 'objectRelations').objectRelations(
              call.arguments.a,
              call.arguments.b
            )
          )
        };
      case 'locateInView':
        return {
          readAnswer: publishAnswer(
            call.name,
            this.requireStage(stages, 'crossView').crossView(
              call.arguments.point,
              call.arguments.viewB
            )
          )
        };
      case 'track':
        return {
          readAnswer: publishAnswer(
            call.name,
            this.requireStage(stages, 'objectTrack').objectTrack(call.arguments.object)
          )
        };
      case 'measure': {
        const {a: first, b: second} = call.arguments;
        if (first.kind === 'object' && second.kind === 'object') {
          const publication =
            first.objectId === second.objectId
              ? this.requireStage(stages, 'selfDistance').selfDistance(first.objectId)
              : (stages.objectDistance?.(first.objectId, second.objectId) ??
                this.requireStage(stages, 'objectRelations').objectRelations(
                  first.objectId,
                  second.objectId
                ));
          return {
            readAnswer: async () => {
              const {value, status} = await publication.read();
              return {
                name: 'measure',
                value: {kind: 'box-to-box', distanceMeters: value.distanceMeters},
                status
              };
            }
          };
        }
        const distanceStages = this.requireStage(stages, 'pointDistance');
        const firstPoint =
          first.kind === 'point'
            ? this.requireStage(stages, 'samplePoint').samplePoint(first.point)
            : this.requireStage(stages, 'objectCenter').objectCenter(first.objectId);
        const secondPoint =
          second.kind === 'point'
            ? this.requireStage(stages, 'samplePoint').samplePoint(second.point)
            : this.requireStage(stages, 'objectCenter').objectCenter(second.objectId);
        const publication = distanceStages.pointDistance(firstPoint, secondPoint);
        const kind = first.kind === second.kind ? 'point-to-point' : 'center-to-point';
        return {
          readAnswer: async () => {
            const {value, status} = await publication.read();
            return {name: 'measure', value: {...value, kind}, status};
          }
        };
      }
    }
  }

  private planSelection(
    name: 'findObjects' | 'describeScene',
    stages: SpatialPerceptionQueryStages<PointRows, ObjectRows>,
    selection: SpatialQueryObjectSelection<ObjectRows>,
    includeMasks: boolean
  ): QueryPlan {
    const masks = includeMasks
      ? this.requireStage(stages, 'selectMasks').selectMasks(selection.rows)
      : undefined;
    const readAnswer =
      name === 'findObjects'
        ? publishAnswer('findObjects', selection)
        : publishAnswer('describeScene', selection);
    return {readAnswer, masks};
  }

  private requireStage<Name extends keyof SpatialPerceptionQueryStages<PointRows, ObjectRows>>(
    stages: SpatialPerceptionQueryStages<PointRows, ObjectRows>,
    name: Name
  ): SpatialPerceptionQueryStages<PointRows, ObjectRows> &
    Required<Pick<SpatialPerceptionQueryStages<PointRows, ObjectRows>, Name>> {
    validateRequirement(
      this.id,
      typeof stages[name] === 'function',
      `stages.${name} must be configured for this query`
    );
    return stages as SpatialPerceptionQueryStages<PointRows, ObjectRows> &
      Required<Pick<SpatialPerceptionQueryStages<PointRows, ObjectRows>, Name>>;
  }
}
