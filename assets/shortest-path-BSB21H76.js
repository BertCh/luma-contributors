import{n as e,o as t}from"./network-view-utils-Byx8CXxa.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{r as a,s as o,t as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{N as c,_ as l,j as u,y as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as f,t as p}from"./network-topology-D81-sX4w.js";import{t as m}from"./gpu-network-reachability-CAm06lux.js";import{A as h,C as g,E as _,M as v,N as y,S as b,T as x,_ as S,h as C,m as w,p as T,w as E,y as ee}from"./pointer-overlay-BrluZLp7.js";import{t as te}from"./pointer-driver-CjmdXmUy.js";import{d as ne,l as D}from"./parameters-CuJ8ejtu.js";import{t as re}from"./street-network-DNqX5OPC.js";var O=`GPUNetworkPathExtraction`,k=`
const INFINITY_BITS: u32 = 0x7f800000u;
const NONE: u32 = 0xffffffffu;`;function A(e,t){let n=[{name:`status`,view:t.status,type:`u32`,access:`read_write`}];return t.converged&&n.push({name:`converged`,view:t.converged,type:`u32`,access:`read`}),o(e,{id:t.id,operation:O,variant:`status`,bindings:n,invocationCount:3,body:`let isConverged = ${t.converged?`converged[convergedOffset] != 0u`:`true`};
  status[statusOffset + index] = select(0u, select(0u, 1u, isConverged), index == 1u);`})}function j(e,t){let n=[{name:`predecessors`,view:t.predecessors,type:`u32`,access:`read`},{name:`costs`,view:t.costs,type:`f32`,access:`read`},{name:`targets`,view:t.targets,type:`u32`,access:`read`},{name:`nodeLengths`,view:t.nodeLengths,type:`u32`,access:`read_write`},{name:`status`,view:t.status,type:`atomic<u32>`,access:`read_write`}];return typeof t.targetCount==`object`&&n.push({name:`targetCount`,view:t.targetCount,type:`u32`,access:`read`}),t.pathFound&&n.push({name:`pathFound`,view:t.pathFound,type:`u32`,access:`read_write`}),t.pathCosts&&n.push({name:`pathCosts`,view:t.pathCosts,type:`u32`,access:`read_write`}),o(e,{id:t.id,operation:O,variant:`measure`,bindings:n,invocationCount:t.targets.length,declarations:`${k}
const NODE_COUNT: u32 = ${t.nodeCount}u;
const MAXIMUM_PATH_LENGTH: u32 = ${t.maxPathLength}u;`,body:`var length = 0u;
  var found = false;
  var costBits = INFINITY_BITS;
  let isActive = ${typeof t.targetCount==`number`?`index < ${t.targetCount}u`:t.targetCount?`index < targetCount[targetCountOffset]`:`true`};
  let targetNode = targets[targetsOffset + index];
  if (isActive && targetNode < NODE_COUNT) {
    let targetCost = costs[costsOffset + targetNode];
    if ((bitcast<u32>(targetCost) & 0x7fffffffu) < INFINITY_BITS) {
      var node = targetNode;
      var walked = 1u;
      // 0 walking, 1 root reached, 2 broken chain, 3 too long.
      var state = 0u;
      for (var step = 0u; step <= MAXIMUM_PATH_LENGTH; step++) {
        let predecessor = predecessors[predecessorsOffset + node];
        if (predecessor == NONE) {
          state = 1u;
          break;
        }
        if (predecessor >= NODE_COUNT) {
          state = 2u;
          break;
        }
        if (walked >= MAXIMUM_PATH_LENGTH) {
          state = 3u;
          break;
        }
        node = predecessor;
        walked++;
      }
      // A NONE predecessor is a source only when the search converged (status word 1).
      if (state == 1u && atomicLoad(&status[statusOffset + 1u]) != 0u) {
        found = true;
        length = walked;
        costBits = bitcast<u32>(targetCost);
      }
      if (state == 3u) {
        atomicOr(&status[statusOffset], 1u);
      }
    }
  }
  nodeLengths[nodeLengthsOffset + index] = length;
  ${t.pathFound?`pathFound[pathFoundOffset + index] = select(0u, 1u, found);`:``}
  ${t.pathCosts?`pathCosts[pathCostsOffset + index] = costBits;`:``}`})}function M(e,t){return o(e,{id:t.id,operation:O,variant:`edge-lengths`,bindings:[{name:`nodeLengths`,view:t.nodeLengths,type:`u32`,access:`read`},{name:`edgeLengths`,view:t.edgeLengths,type:`u32`,access:`read_write`}],invocationCount:t.nodeLengths.length,body:`let length = nodeLengths[nodeLengthsOffset + index];
  edgeLengths[edgeLengthsOffset + index] = select(0u, length - 1u, length > 0u);`})}function N(e,t){let n=[],r=[],i=t.targetCapacity;for(let[e,a]of[[`node`,t.nodes],[`edge`,t.edges]]){if(!a)continue;a.lengths&&a.starts&&n.push({name:`${e}Lengths`,view:a.lengths,type:`u32`,access:`read`},{name:`${e}Starts`,view:a.starts,type:`u32`,access:`read`}),n.push({name:`${e}Total`,view:a.total,type:`u32`,access:`read_write`}),a.pathOffsets&&n.push({name:`${e}PathOffsets`,view:a.pathOffsets,type:`u32`,access:`read_write`});let t=i>0?`${e}Starts[${e}StartsOffset + ${i-1}u] + ${e}Lengths[${e}LengthsOffset + ${i-1}u]`:`0u`;r.push(`if (index == ${i}u) {
    let total = ${t};
    ${e}Total[${e}TotalOffset] = total;
    ${a.pathOffsets?`${e}PathOffsets[${e}PathOffsetsOffset + ${i}u] = total;`:``}
  }
  ${a.pathOffsets&&i>0?`if (index < ${i}u) { ${e}PathOffsets[${e}PathOffsetsOffset + index] = ${e}Starts[${e}StartsOffset + index]; }`:``}`)}return o(e,{id:t.id,operation:O,variant:`totals`,bindings:n,invocationCount:i+1,body:r.join(`
  `)})}function P(e,t){let n=[{name:`predecessors`,view:t.predecessors,type:`u32`,access:`read`},{name:`targets`,view:t.targets,type:`u32`,access:`read`},{name:`nodeLengths`,view:t.nodeLengths,type:`u32`,access:`read`},{name:`nodeStarts`,view:t.nodeStarts,type:`u32`,access:`read`},{name:`ids`,view:t.ids,type:`u32`,access:`read_write`}];return t.nodeIds&&n.push({name:`nodeIds`,view:t.nodeIds,type:`u32`,access:`read`}),t.nodeRows&&n.push({name:`nodeRows`,view:t.nodeRows,type:`u32`,access:`read_write`}),o(e,{id:t.id,operation:O,variant:`write-nodes`,bindings:n,invocationCount:t.targets.length,declarations:`const CAPACITY: u32 = ${t.capacity}u;`,body:`let length = nodeLengths[nodeLengthsOffset + index];
  if (length == 0u) { return; }
  let start = nodeStarts[nodeStartsOffset + index];
  var node = targets[targetsOffset + index];
  for (var step = 0u; step < length; step++) {
    let position = start + length - 1u - step;
    if (position < CAPACITY) {
      ids[idsOffset + position] = ${t.nodeIds?`nodeIds[nodeIdsOffset + node]`:`node`};
      ${t.nodeRows?`nodeRows[nodeRowsOffset + position] = node;`:``}
    }
    node = predecessors[predecessorsOffset + node];
  }`})}function F(e,t){return o(e,{id:t.id,operation:O,variant:`map-edge-ids`,invocationCount:t.ids.length,bindings:[{name:`rows`,view:t.rows,type:`u32`,access:`read`},{name:`ids`,view:t.ids,type:`u32`,access:`read_write`},...t.edgeIds?[{name:`edgeIds`,view:t.edgeIds,type:`u32`,access:`read`}]:[]],body:`let row = rows[rowsOffset + index];
      var identity = row;
      ${t.edgeIds?`if (row != 0xffffffffu) { identity = edgeIds[edgeIdsOffset + row]; }`:``}
      ids[idsOffset + index] = identity;`})}function I(e,t){return o(e,{id:t.id,operation:O,variant:`write-links`,bindings:[{name:`predecessors`,view:t.predecessors,type:`u32`,access:`read`},{name:`targets`,view:t.targets,type:`u32`,access:`read`},{name:`nodeLengths`,view:t.nodeLengths,type:`u32`,access:`read`},{name:`edgeStarts`,view:t.edgeStarts,type:`u32`,access:`read`},{name:`linkTails`,view:t.linkTails,type:`u32`,access:`read_write`},{name:`linkHeads`,view:t.linkHeads,type:`u32`,access:`read_write`}],invocationCount:t.targets.length,declarations:`const CAPACITY: u32 = ${t.capacity}u;`,body:`let length = nodeLengths[nodeLengthsOffset + index];
  if (length < 2u) { return; }
  let start = edgeStarts[edgeStartsOffset + index];
  var head = targets[targetsOffset + index];
  for (var step = 0u; step + 1u < length; step++) {
    let tail = predecessors[predecessorsOffset + head];
    let position = start + length - 2u - step;
    if (position < CAPACITY) {
      linkTails[linkTailsOffset + position] = tail;
      linkHeads[linkHeadsOffset + position] = head;
    }
    head = tail;
  }`})}function L(e,t){let n=[{name:`linkTails`,view:t.linkTails,type:`u32`,access:`read`},{name:`linkHeads`,view:t.linkHeads,type:`u32`,access:`read`},...t.predecessorEdges?[{name:`predecessorEdges`,view:t.predecessorEdges,type:`u32`,access:`read`}]:[{name:`costs`,view:t.costs,type:`f32`,access:`read`}],{name:`offsets`,view:t.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.weights,type:`f32`,access:`read`},{name:`ids`,view:t.ids,type:`u32`,access:`read_write`}];return t.edgeIds&&n.push({name:`edgeIds`,view:t.edgeIds,type:`u32`,access:`read`}),o(e,{id:t.id,operation:O,variant:`resolve-edges`,bindings:n,invocationCount:t.ids.length,declarations:`${k}
const NODE_COUNT: u32 = ${t.nodeCount}u;
const EDGE_COUNT: u32 = ${t.edgeCount}u;`,body:`let tail = linkTails[linkTailsOffset + index];
  var result = NONE;
  if (tail < NODE_COUNT) {
    let head = linkHeads[linkHeadsOffset + index];

    let rangeStart = min(offsets[offsetsOffset + tail], EDGE_COUNT);
    let rangeEnd = min(offsets[offsetsOffset + tail + 1u], EDGE_COUNT);
    ${t.predecessorEdges?`let edge = predecessorEdges[predecessorEdgesOffset + head];
    if (edge >= rangeStart && edge < rangeEnd && neighbors[neighborsOffset + edge] == head) {
      let weightBits = bitcast<u32>(weights[weightsOffset + edge]);
      if (weightBits < INFINITY_BITS || (weightBits & 0x7fffffffu) == 0u) { result = edge; }
    }`:`let tailCost = costs[costsOffset + tail];
    let headCost = costs[costsOffset + head];
    var exact = NONE;
    var fallback = NONE;
    for (var edge = rangeStart; edge < rangeEnd; edge++) {
      if (neighbors[neighborsOffset + edge] != head) { continue; }
      if (fallback == NONE) { fallback = edge; }
      let weight = weights[weightsOffset + edge];
      if (weight >= 0.0 && tailCost + weight == headCost) {
        exact = edge;
        break;
      }
    }
    result = select(exact, fallback, exact == NONE);`}
    ${t.edgeIds?`if (result != NONE) { result = edgeIds[edgeIdsOffset + result]; }`:``}
  }
  ids[idsOffset + index] = result;`})}function R(e,t){return o(e,{id:t.id,operation:O,variant:`check-totals`,invocationCount:t.starts.length,bindings:[{name:`starts`,view:t.starts,type:`u32`,access:`read`},{name:`lengths`,view:t.lengths,type:`u32`,access:`read`},{name:`status`,view:t.status,type:`atomic<u32>`,access:`read_write`}],body:`if (starts[startsOffset + index] > 0xffffffffu - lengths[lengthsOffset + index]) {
      atomicOr(&status[statusOffset + 2u], 1u);
    }`})}function z(e,t){let n=[{name:`status`,view:t.status,type:`u32`,access:`read`}],r=[];for(let[e,i]of Object.entries({starts:t.starts,lengths:t.lengths,edgeStarts:t.edgeStarts,edgeLengths:t.edgeLengths,pathFound:t.pathFound,pathCosts:t.pathCosts}))i&&(n.push({name:e,view:i,type:`u32`,access:`read_write`}),r.push(`${e}[${e}Offset + index] = ${e===`pathCosts`?`0x7f800000u`:`0u`};`));return o(e,{id:t.id,operation:O,variant:`suppress-unrepresentable`,bindings:n,invocationCount:t.starts.length,body:`if (status[statusOffset + 2u] != 0u) { ${r.join(`
`)} }`})}var B=65536,V=1024,H=`GPUNetworkPathExtraction`;function U(e){let t=r(e,[`id`,`predecessors`,`predecessorEdges`,`costs`,`targets`,`targetCount`,`predecessorsComplete`,`maximumPathLength`,`nodeIds`,`output`,`edges`]),n=r(t.output,[`ids`,`nodeRows`,`status`,`lineOffsets`,`pathCosts`,`pathFound`]),i=t.edges&&r(t.edges,[`topology`,`edgeIds`,`output`]),a=i&&r(i.output,[`ids`,`edgeRows`,`status`,`lineOffsets`]),o=[`count`,`overflow`,`requiredCount`,`candidateOverflow`,`unrepresentable`];return Object.freeze({...t,output:Object.freeze({...n,status:r(n.status,o)}),edges:i&&a?Object.freeze({...i,topology:r(i.topology,[`offsets`,`neighbors`,`weights`,`nodePositions`]),output:Object.freeze({...a,status:r(a.status,o)})}):void 0})}var W=class{id;props;maximumPathLength;constructor(t){let n=U(t);this.id=n.id??`network-path-extraction`,this.props=n,this.maximumPathLength=n.maximumPathLength??V;let{id:r}=this,{edges:i,output:a}=n;for(let[e,t]of[[`predecessors`,n.predecessors],[`predecessorEdges`,n.predecessorEdges],[`targets`,n.targets],[`targetCount`,typeof n.targetCount==`object`?n.targetCount:void 0],[`predecessorsComplete`,n.predecessorsComplete],[`nodeIds`,n.nodeIds],[`output.lineOffsets`,a.lineOffsets],[`output.nodeRows`,a.nodeRows],[`output.pathFound`,a.pathFound],[`edges.edgeIds`,i?.edgeIds],[`edges.output.lineOffsets`,i?.output.lineOffsets],[`edges.output.edgeRows`,i?.output.edgeRows],[`output.status.unrepresentable`,a.status.unrepresentable],[`edges.output.status.unrepresentable`,i?.output.status.unrepresentable]])t&&u(t,[`uint32`],`${r} ${e}`);for(let[e,t]of[[`costs`,n.costs],[`output.pathCosts`,a.pathCosts]])t&&u(t,[`float32`],`${r} ${e}`);let o=n.predecessors.length,s=n.targets.length;if(n.predecessorEdges&&c(r,`predecessorEdges`,n.predecessorEdges,o),o<1)throw Error(`${r} predecessors must contain at least one node`);if(n.costs.length!==o)throw Error(`${r} costs length must equal predecessors length`);if(n.nodeIds&&n.nodeIds.length!==o)throw Error(`${r} nodeIds length must equal the node count`);if(typeof n.targetCount==`number`)l(r,`targetCount`,n.targetCount,0,s);else if(n.targetCount&&n.targetCount.length!==1)throw Error(`${r} targetCount must contain exactly one row`);if(n.predecessorsComplete&&n.predecessorsComplete.length!==1)throw Error(`${r} predecessorsComplete must contain exactly one row`);for(let[e,t]of[[`output.pathCosts`,a.pathCosts],[`output.pathFound`,a.pathFound]])if(t&&t.length!==s)throw Error(`${r} ${e} length must equal targets length`);for(let[e,t]of[[`output.lineOffsets`,a.lineOffsets],[`edges.output.lineOffsets`,i?.output.lineOffsets]])if(t&&t.length!==s+1)throw Error(`${r} ${e} must contain one more row than targets`);if(i){let e=f(`${r} edges`,i.topology,{weights:!0});if(e.nodeCount!==o)throw Error(`${r} edges.topology must contain one node per predecessors row`);if(i.edgeIds&&i.edgeIds.length!==e.edgeCount)throw Error(`${r} edges.edgeIds length must equal topology.neighbors length`);d(`${r} edges`,i.output)}l(r,`maximumPathLength`,this.maximumPathLength,1,B),d(r,a);for(let e of[a.status.unrepresentable,i?.output.status.unrepresentable])e&&c(r,`status.unrepresentable`,e,1);a.nodeRows&&c(r,`output.nodeRows`,a.nodeRows,a.ids.length),i?.output.edgeRows&&c(r,`edges.output.edgeRows`,i.output.edgeRows,i.output.ids.length);let m=[a.ids,a.nodeRows,a.status.count,a.status.overflow,a.status.candidateOverflow,a.status.unrepresentable,a.status.requiredCount,a.lineOffsets,a.pathCosts,a.pathFound,i?.output.ids,i?.output.edgeRows,i?.output.status.count,i?.output.status.overflow,i?.output.status.candidateOverflow,i?.output.status.unrepresentable,i?.output.status.requiredCount,i?.output.lineOffsets].filter(e=>e!==void 0).map(e),h=[n.predecessors,n.predecessorEdges,n.costs,n.targets,typeof n.targetCount==`object`?n.targetCount:void 0,n.predecessorsComplete,n.nodeIds,...i?p(i.topology):[],i?.edgeIds].filter(e=>e!==void 0).map(e);if(new Set(m).size!==m.length||m.some(e=>h.includes(e)))throw Error(`${r} outputs must use separate buffers from each other and from inputs`)}getCommandNodes(e){let{id:r,props:c,maximumPathLength:l}=this,{edges:u,output:d}=c;t(r,e,G(c),{totals:4,status:c.targets.length>0?12:0,targetColumns:c.targets.length*4,linkColumns:u&&c.targets.length>0?u.output.ids.length*4:0});let f=c.predecessors.length,p=c.targets.length,m=n(e,`${r}-node-total`,`uint32`,1),h=u?n(e,`${r}-edge-total`,`uint32`,1):void 0,g=[];if(p===0){for(let t of[d.status.unrepresentable,u?.output.status.unrepresentable])t&&g.push(s(e,{id:`${r}-empty-representability-${g.length}`,operation:H,view:t,type:`u32`,value:`0u`}));return g.push(N(e,{id:`${r}-totals`,targetCapacity:p,nodes:{total:m,pathOffsets:d.lineOffsets},edges:u&&h?{total:h,pathOffsets:u.output.lineOffsets}:void 0}),a(e,{id:`${r}-publish`,operation:H,requiredCount:m,output:d})),u&&h&&g.push(a(e,{id:`${r}-edge-publish`,operation:H,requiredCount:h,output:u.output})),g}let _=n(e,`${r}-status`,`uint32`,3),v=e.createDataView(_.buffer,{format:`uint32`,length:1,byteOffset:_.byteOffset+8}),y=n(e,`${r}-node-lengths`,`uint32`,p),b=n(e,`${r}-node-starts`,`uint32`,p);g.push(A(e,{id:`${r}-clear`,status:_,converged:c.predecessorsComplete}),j(e,{id:`${r}-measure`,nodeCount:f,maxPathLength:l,predecessors:c.predecessors,costs:c.costs,targets:c.targets,targetCount:c.targetCount,nodeLengths:y,status:_,pathFound:d.pathFound,pathCosts:d.pathCosts}),...new i({id:`${r}-node-scan`,input:y,output:b}).getCommandNodes(e));let x,S;u&&(x=n(e,`${r}-edge-lengths`,`uint32`,p),S=n(e,`${r}-edge-starts`,`uint32`,p),g.push(M(e,{id:`${r}-edge-lengths`,nodeLengths:y,edgeLengths:x}),...new i({id:`${r}-edge-scan`,input:x,output:S}).getCommandNodes(e)));let C=(typeof c.targetCount==`number`?c.targetCount:p)*Math.min(f,l)>4294967295;C&&(g.push(R(e,{id:`${r}-check-totals`,starts:b,lengths:y,status:_})),g.push(z(e,{id:`${r}-suppress-unrepresentable`,starts:b,lengths:y,edgeStarts:S,edgeLengths:x,status:_,pathFound:d.pathFound,pathCosts:d.pathCosts})));for(let t of[d.status.unrepresentable,u?.output.status.unrepresentable])t&&g.push(o(e,{id:`${r}-representability-${g.length}`,operation:H,variant:`representability`,bindings:[{name:`status`,view:_,type:`u32`,access:`read`},{name:`output`,view:t,type:`u32`,access:`read_write`}],invocationCount:1,body:`output[outputOffset] = status[statusOffset + 2u];`}));if(g.push(N(e,{id:`${r}-totals`,targetCapacity:p,nodes:{lengths:y,starts:b,total:m,pathOffsets:d.lineOffsets},edges:u&&h?{lengths:x,starts:S,total:h,pathOffsets:u.output.lineOffsets}:void 0})),d.ids.length>0&&g.push(P(e,{id:`${r}-write-nodes`,capacity:d.ids.length,predecessors:c.predecessors,targets:c.targets,nodeLengths:y,nodeStarts:b,nodeIds:c.nodeIds,ids:d.ids,nodeRows:d.nodeRows})),g.push(a(e,{id:`${r}-publish`,operation:H,requiredCount:m,output:d,overflowSources:C?[v]:[],candidateOverflowSources:d.status.candidateOverflow?[_]:[]})),u&&h&&S){let t=u.output.ids.length;if(t>0){let i=n(e,`${r}-link-tails`,`uint32`,t),a=n(e,`${r}-link-heads`,`uint32`,t);g.push(s(e,{id:`${r}-link-clear`,operation:H,view:i,type:`u32`,value:`0xffffffffu`}),I(e,{id:`${r}-write-links`,capacity:t,predecessors:c.predecessors,targets:c.targets,nodeLengths:y,edgeStarts:S,linkTails:i,linkHeads:a}),L(e,{id:`${r}-write-edges`,nodeCount:f,edgeCount:u.topology.neighbors.length,linkTails:i,linkHeads:a,costs:c.costs,predecessorEdges:c.predecessorEdges,offsets:u.topology.offsets,neighbors:u.topology.neighbors,weights:u.topology.weights,edgeIds:u.output.edgeRows?void 0:u.edgeIds,ids:u.output.edgeRows??u.output.ids})),u.output.edgeRows&&g.push(F(e,{id:`${r}-map-edge-ids`,rows:u.output.edgeRows,edgeIds:u.edgeIds,ids:u.output.ids}))}g.push(a(e,{id:`${r}-edge-publish`,operation:H,requiredCount:h,output:u.output,overflowSources:C?[v]:[],candidateOverflowSources:u.output.status.candidateOverflow?[_]:[]}))}return g}};function G(e){let{edges:t,output:n}=e;return[e.predecessors,e.predecessorEdges,e.costs,e.targets,typeof e.targetCount==`object`?e.targetCount:void 0,e.predecessorsComplete,e.nodeIds,n.ids,n.nodeRows,n.status.count,n.status.overflow,n.status.candidateOverflow,n.status.unrepresentable,n.status.requiredCount,n.lineOffsets,n.pathCosts,n.pathFound,...t?p(t.topology):[],t?.edgeIds,t?.output.ids,t?.output.edgeRows,t?.output.status.count,t?.output.status.overflow,t?.output.status.candidateOverflow,t?.output.status.unrepresentable,t?.output.status.requiredCount,t?.output.lineOffsets]}var K=D,ie=640,q=256,J=async e=>{let{device:t}=e;b(t);let r=_(e.theme),i=ne(K,e.parameters),a=e.width/e.height,o={worldWidth:a,worldHeight:1,width:e.width,height:e.height},s=re(a,ie),{nodes:c,nodeCount:l,edgeCount:u,slotCount:d}=s,f=new Float32Array(d);s.fillWeights(f,i.congestion);let p=E(t,c),D=E(t,s.edgePairs),O=E(t,s.offsets),k=E(t,s.neighbors),A=E(t,f),j=E(t,Uint32Array.of(0)),M=E(t,Uint32Array.of(0)),N=g(t,l),P=g(t,l),F=g(t,1),I=g(t,q),L=g(t,1),R=g(t,1),z=E(t,new Float32Array(4)),B=g(t,2),V=await C.create(t,`demo-shortest-path`,e=>{let t=h(e,`costs`,N,`float32`,l),r=h(e,`predecessors`,P,`uint32`,l),i=h(e,`converged`,F,`uint32`,1);e.add(new m({topology:{offsets:h(e,`offsets`,O,`uint32`,l+1),neighbors:h(e,`neighbors`,k,`uint32`,d),weights:h(e,`weights`,A,`float32`,d)},startNodes:h(e,`start-nodes`,j,`uint32`,1),maximumIterations:24,localIterations:16,output:{costs:t,predecessors:r,status:{converged:i}}})),e.add(new W({predecessors:r,costs:t,targets:h(e,`targets`,M,`uint32`,1),predecessorsComplete:i,maximumPathLength:q,output:{ids:n(e,`path-identities`,`uint32`,q),nodeRows:h(e,`path-rows`,I,`uint32`,q),status:{count:h(e,`path-count`,L,`uint32`,1),overflow:h(e,`path-overflow`,R,`uint32`,1)}}}))}),H=new ee(t,p,D,N,u),U=new S(t,p,I,L,q),G=new T(t,z,B,2),J=0,Y=s.findNearestNode(a*.85,.7),X=!0,Z=r.categories[1],Q=new w(()=>{X&&(X=!1,J=s.findNearestNode(a*(i.originPosition/100),.5),s.fillWeights(f,i.congestion),A.write(f),j.write(Uint32Array.of(J)),M.write(Uint32Array.of(Y)),z.write(Float32Array.of(c[J*2],c[J*2+1],c[Y*2],c[Y*2+1])),V.run());let e=r.muted;H.update(o,r,{range:[0,3],radius:1.2,alpha:.5,solid:[e[0],e[1],e[2],.3]}),U.update(o,r,{radius:3.2,solid:[Z[0],Z[1],Z[2],1]}),G.update(o,r,{mode:-1,radius:7,solid:[...r.ink,1],hillshade:1}),x(t,r,[H,U,G,...$.getLayers()])}),ae=y(c,l),$=te({device:t,view:o,theme:r,reducedMotion:e.reducedMotion,kind:`place`,hint:`move the destination`,rest:e=>e.toUnit([c[Y*2],c[Y*2+1]]),pointerState:e.pointerState,reportReadout:e.reportReadout,requestDraw:()=>Q.request(),resolve(e){let t=v(ae,e.x,e.y,Y);t!==Y&&(Y=t,X=!0,Q.request());let n=[c[Y*2],c[Y*2+1]];return{glyphs:[{shape:`line`,from:[e.x,e.y],to:n,dashed:!0},{shape:`crosshair`,at:n,size:12},{shape:`dot`,at:n}],readout:`destination node ${Y}`}}});return{gesture:$.gesture,render(e){$.advance(e),Q.flush()},resize(e,t){o.width=e,o.height=t,$.refresh(),Q.request()},setPointer:$.setPointer,resetPointer:$.resetPointer,setParameters(e){Object.assign(i,e),X=!0,Q.request()},destroy(){Q.cancel(),$.destroy(),H.destroy(),U.destroy(),G.destroy(),V.destroy();for(let e of[p,D,O,k,A,j,M,N,P,F,I,L,R,z,B])e.destroy()}}};export{J as default,K as parameters};