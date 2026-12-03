// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// The shape of a contributor: a recorded construction of GPUNetworkServiceAreas (the code that
// produced the recorded run) beside a diagram of what each part of it does.

import {useState} from 'react';
import {CodeWalk, type CodeWalkStep} from '../../page-kit';
import {findExampleLines} from '../../examples';
import type {TopicExample} from '../../topic-types';
import {
  ContributorAnatomyDiagram,
  INITIAL_CONTRIBUTOR_PART,
  type PartId
} from './contributor-anatomy-diagram';

export function AnatomyFigure({example}: {example: TopicExample}) {
  const [active, setActive] = useState<PartId>(INITIAL_CONTRIBUTOR_PART);
  const code = example.code;
  const steps: (CodeWalkStep & {id: PartId})[] = [
    {
      id: 'props',
      title: 'Props in',
      text: 'The caller hands over views and options. A prop that sets a bound, here the rounds, is fixed at construction.',
      lines: findExampleLines(code, 'topology:', 'maximumIterations')
    },
    {
      id: 'construct',
      title: 'Constructor checks',
      text: 'Every prop is validated once, here, with no GPU involved. A bad value throws before anything is built.',
      lines: findExampleLines(code, 'new GPUNetworkServiceAreas(')
    },
    {
      id: 'outputs',
      title: 'Outputs and status',
      text: 'The caller owns the output buffers and the named status ports the kernels will write.',
      lines: findExampleLines(code, 'output: {', 'status:')
    },
    {
      id: 'nodes',
      title: 'Nodes out',
      text: 'The graph calls getCommandNodes and gets kernels back. It does not change the graph itself.',
      lines: findExampleLines(code, 'graph.add(')
    }
  ];
  return (
    <>
      <CodeWalk
        example={example}
        steps={steps}
        active={active}
        onActive={id => setActive(id as PartId)}
        label="GPUNetworkServiceAreas, as constructed for the recorded run"
      />
      <div className="meta-panel meta-scroll contract-anatomy">
        <ContributorAnatomyDiagram active={active} />
      </div>
    </>
  );
}
