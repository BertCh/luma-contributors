import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./network-topology-D81-sX4w.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,D as o,N as s,_ as c,j as l,v as u,y as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as f,r as p}from"./weak-component-forest-DgpVziQK.js";import{d as m,m as h,s as g,t as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as v,i as y,o as b,s as x}from"./network-view-utils-Byx8CXxa.js";import{t as S}from"./gpu-reduction-3lRYdrui.js";import{t as C}from"./gpu-scan-DYqXBYCv.js";import{t as w}from"./gpu-sort-DJW-ayr2.js";import{t as T}from"./sorted-segment-offsets-CEdZBaHs.js";import{t as E}from"./binary-search-wgsl-KqEjkes6.js";import{n as D}from"./define-run-CmSjKmXo.js";import{M as O,N as k}from"./pointer-overlay-BrluZLp7.js";import{td as A}from"./entry-preview-BpX85BBF.js";var j=2**20,M=2**20,N=`GPUNetworkAudit`,P=4294967295,F=Object.freeze({zeroLengthEdge:1,duplicateEdge:2,parallelEdge:4,invalidEdge:8,dangle:16,pseudoNode:32,oneWayDeadEnd:64,oneWaySource:128,island:256,legalTerminus:512,unresolvedEdgeMatch:1024}),I=F,L=`const NONE: u32 = 0xffffffffu;`,R=`
const CLOSED_INCIDENCE: u32 = 0x20000000u;
const NON_LOOP_INCOMING: u32 = 0x40000000u;
const NON_LOOP_OUTGOING: u32 = 0x80000000u;
const NEIGHBOR_XOR_MASK: u32 = 0x1fffffffu;`,z=`
${L}
const DIRECTION_MASK: u32 = 3u;
const ZERO_LENGTH: u32 = 4u;
const INVALID_EDGE: u32 = 8u;
fn readEdgeRecord(sourceRow: u32) -> vec4<u32> {
  let start = recordsOffset + sourceRow * 4u;
  return vec4<u32>(records[start], records[start + 1u], records[start + 2u], records[start + 3u]);
}`;function B(e,t){return`
  let recordStart = recordsOffset + index * 4u;
  records[recordStart] = NONE;
  records[recordStart + 1u] = NONE;
  records[recordStart + 2u] = 0u;
  records[recordStart + 3u] = NONE;
  invalidFlags[invalidFlagsOffset + index] = 0u;
  if (index >= frame[frameOffset + 1u]) { return; }

  let firstNode = fromNodes[fromNodesOffset + index];
  let secondNode = toNodes[toNodesOffset + index];
  let liveNodes = frame[frameOffset];
  let directionBits = ${e?`edgeDirections[edgeDirectionsOffset + index]`:`3u`};
  let lengthBits = edgeLengths[edgeLengthsOffset + index];
  let magnitude = lengthBits & 0x7fffffffu;
  let zeroLength = select(0u, ZERO_LENGTH, magnitude == 0u);
  let invalidLength = magnitude >= 0x7f800000u || ((lengthBits >> 31u) != 0u && magnitude != 0u);
  if (firstNode >= liveNodes || secondNode >= liveNodes || directionBits > DIRECTION_MASK || invalidLength) {
    records[recordStart + 2u] = INVALID_EDGE | zeroLength;
    invalidFlags[invalidFlagsOffset + index] = 1u;
    return;
  }

  let reversed = ((directionBits & 1u) << 1u) | (directionBits >> 1u);
  let directions = select(directionBits, reversed, firstNode > secondNode);
  records[recordStart] = min(firstNode, secondNode);
  records[recordStart + 1u] = max(firstNode, secondNode);
  records[recordStart + 2u] = directions | zeroLength;
  records[recordStart + 3u] = ${t?`edgeGroups[edgeGroupsOffset + index]`:`NONE`};`}var V=`
  let edge = readEdgeRecord(sortedRows[sortedRowsOffset + index]);
  let pairStart = pairKeysOffset + index * 2u;
  pairKeys[pairStart] = edge.y;
  pairKeys[pairStart + 1u] = edge.x;
  let equivalenceStart = equivalenceKeysOffset + index * 2u;
  equivalenceKeys[equivalenceStart] = edge.w;
  equivalenceKeys[equivalenceStart + 1u] = edge.z & DIRECTION_MASK;`,H=`
${z}
${E(`pairKeys`,`u64`)}
${E(`equivalenceKeys`,`u64`)}
fn readEquivalenceKey(sortedRow: u32) -> vec2<u32> {
  let start = equivalenceKeysOffset + sortedRow * 2u;
  return vec2<u32>(equivalenceKeys[start + 1u], equivalenceKeys[start]);
}`,ee=`
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let edge = readEdgeRecord(sourceRow);
  let evidenceStart = candidatesOffset + (NODE_COUNT + sourceRow) * 2u;
  var issues = select(0u, ${I.zeroLengthEdge}u, (edge.z & ZERO_LENGTH) != 0u);
  var related = NONE;
  var adjacent = NONE;
  if (edge.x == NONE) {
    issues |= select(0u, ${I.invalidEdge}u, (edge.z & INVALID_EDGE) != 0u);
  } else {
    let endpoints = edge.xy;
    let first = lowerBoundPairKeys(0u, EDGE_COUNT, endpoints);
    let after = upperBoundPairKeys(first, EDGE_COUNT, endpoints);
    let equivalence = readEquivalenceKey(index);
    let representative = lowerBoundEquivalenceKeys(first, after, equivalence);
    let known = edge.w != NONE;
    let duplicate = known && representative < index;
    if (duplicate) {
      issues |= ${I.duplicateEdge}u;
      related = sortedRows[sortedRowsOffset + representative];
    } else {
      let directions = equivalence.x;
      let firstDirection = lowerBoundEquivalenceKeys(first, after, vec2<u32>(directions, 0u));
      let afterDirection = upperBoundEquivalenceKeys(firstDirection, after, vec2<u32>(directions, NONE));
      let firstUnknown = lowerBoundEquivalenceKeys(firstDirection, afterDirection, vec2<u32>(directions, NONE));
      var distinct = firstDirection > first || afterDirection < after;
      var unresolved = afterDirection - firstDirection > 1u;
      if (known) {
        // Known keys precede unknown keys, so this representative is inside the known prefix.
        let distinctGroups = readEquivalenceKey(firstDirection).y != equivalence.y ||
          readEquivalenceKey(firstUnknown - 1u).y != equivalence.y;
        distinct = distinct || distinctGroups;
        unresolved = firstUnknown < afterDirection;
        if (edge.x == edge.y) {
          // A mask on an unknown ring has no common orientation with this ring.
          distinct = distinctGroups;
          for (var otherDirection = 0u; otherDirection <= DIRECTION_MASK; otherDirection++) {
            if (otherDirection == directions) { continue; }
            let otherFirst = lowerBoundEquivalenceKeys(first, after, vec2<u32>(otherDirection, 0u));
            let otherUnknown = lowerBoundEquivalenceKeys(otherFirst, after, vec2<u32>(otherDirection, NONE));
            distinct = distinct || otherFirst < otherUnknown;
            unresolved = unresolved ||
              (otherUnknown < after && readEquivalenceKey(otherUnknown).x == otherDirection);
          }
        }
      } else if (edge.x == edge.y) {
        distinct = false;
        unresolved = after - first > 1u;
      }
      if (distinct) { issues |= ${I.parallelEdge}u; }
      if (unresolved) { issues |= ${I.unresolvedEdgeMatch}u; }
      if (directions != 0u) { adjacent = edge.y; }
    }
  }
  candidates[evidenceStart] = issues;
  candidates[evidenceStart + 1u] = related;
  unresolvedFlags[unresolvedFlagsOffset + index] = u32((issues & ${I.unresolvedEdgeMatch}u) != 0u);
  neighbors[neighborsOffset + index] = adjacent;`;function te(e){return`
  let edge = readEdgeRecord(index);
  let directionBits = edge.z & DIRECTION_MASK;
  let issues = candidates[candidatesOffset + (NODE_COUNT + index) * 2u];
  if (edge.x == NONE || (issues & ${I.duplicateEdge}u) != 0u) { return; }
  let first = degreeDataOffset + edge.x * 4u;
  let second = degreeDataOffset + edge.y * 4u;
  // Both physical incidences count, even on a closed link or a self-loop.
  atomicAdd(&degreeData[first], 1u);
  atomicAdd(&degreeData[second], 1u);
  if (directionBits == 0u) {
    atomicOr(&degreeData[first + 3u], CLOSED_INCIDENCE);
    atomicOr(&degreeData[second + 3u], CLOSED_INCIDENCE);
    return;
  }
  let forward = directionBits & 1u;
  let reverse = directionBits >> 1u;
  atomicAdd(&degreeData[first + 1u], reverse);
  atomicAdd(&degreeData[second + 1u], forward);
  atomicAdd(&degreeData[first + 2u], forward);
  atomicAdd(&degreeData[second + 2u], reverse);
  if (edge.x != edge.y) {
    // The node cap keeps neighbor XOR disjoint from the three high evidence bits.
    atomicXor(&degreeData[first + 3u], edge.y);
    atomicXor(&degreeData[second + 3u], edge.x);
    atomicOr(&degreeData[first + 3u], (reverse * NON_LOOP_INCOMING) | (forward * NON_LOOP_OUTGOING));
    atomicOr(&degreeData[second + 3u], (forward * NON_LOOP_INCOMING) | (reverse * NON_LOOP_OUTGOING));
    ${e?`atomicStore(&frame[frameOffset + 3u], 1u);`:``}
  }`}function ne(e){return`
  let evidenceStart = candidatesOffset + index * 2u;
  candidates[evidenceStart] = 0u;
  candidates[evidenceStart + 1u] = NONE;
  if (index >= frame[frameOffset]) { return; }

  let degreeStart = degreeDataOffset + index * 4u;
  let physicalDegree = degreeData[degreeStart];
  let incomingDegree = degreeData[degreeStart + 1u];
  let outgoingDegree = degreeData[degreeStart + 2u];
  let neighborEvidence = degreeData[degreeStart + 3u];
  let neighborXor = neighborEvidence & NEIGHBOR_XOR_MASK;
  let hasExternalArrival = (neighborEvidence & NON_LOOP_INCOMING) != 0u;
  let hasExternalDeparture = (neighborEvidence & NON_LOOP_OUTGOING) != 0u;
  let preserved = ${e?`preservedNodes[preservedNodesOffset + index] != 0u`:`false`};
  let legalTerminus = preserved && physicalDegree == 1u;
  var issues = 0u;
  if (physicalDegree == 1u) {
    issues |= select(${I.dangle}u, ${I.legalTerminus}u, legalTerminus);
  }
  // With exactly two incidences, XOR is nonzero iff the two opposite endpoints differ.
  if (!preserved && physicalDegree == 2u && (neighborEvidence & CLOSED_INCIDENCE) == 0u && neighborXor != 0u &&
      incomingDegree == outgoingDegree && incomingDegree != 0u) {
    issues |= ${I.pseudoNode}u;
  }
  if (!legalTerminus && hasExternalArrival && !hasExternalDeparture) {
    issues |= ${I.oneWayDeadEnd}u;
  }
  if (!legalTerminus && hasExternalDeparture && !hasExternalArrival) {
    issues |= ${I.oneWaySource}u;
  }

  let component = parents[parentsOffset + index];
  if (incomingDegree == 0u && outgoingDegree == 0u) {
    issues |= ${I.island}u;
    candidates[evidenceStart + 1u] = index;
  } else if (convergence[convergenceOffset] != 0u && component != mainRoot[mainRootOffset]) {
    issues |= ${I.island}u;
    candidates[evidenceStart + 1u] = component;
  }
  candidates[evidenceStart] = issues;`}function U(e,t,r){let{id:i,edges:a,edgeDirections:o,edgeGroups:s,edgeCount:c,nodeCount:l,noding:u,output:d}=t,{status:f}=d,h=N,v=`${i}-internal`,y=(t,r)=>n(e,`${v}-${t}`,`uint32`,r),b=[],x=(t,n)=>{b.push(g(e,{...n,id:`${i}-${t}`,operation:h,variant:t}))},E=(t,n)=>{b.push(_(e,{id:`${i}-clear-${t}`,operation:h,view:n,type:`u32`,value:`0u`}))},D=m,O=(e,t)=>m(e,t,`read_write`),k=(e,t)=>m(e,t,`atomic`),A=(t,n,r,i)=>{b.push(...new S({id:`${v}-${t}`,input:n,output:r,operation:i}).getCommandNodes(e))},j=y(`frame`,4);if(x(`initialize-frame`,{bindings:[...u?[D(`liveNodes`,u.nodeCount),D(`liveEdges`,u.edgeCount),...u.requiredNodeCount?[D(`requiredNodes`,u.requiredNodeCount)]:[],...u.requiredEdgeCount?[D(`requiredEdges`,u.requiredEdgeCount)]:[],...u.nodesComplete?[D(`nodesComplete`,u.nodesComplete)]:[],...u.piecesComplete?[D(`piecesComplete`,u.piecesComplete)]:[]]:[],O(`frame`,j)],invocationCount:1,body:`
  let sourceNodes = ${u?`liveNodes[liveNodesOffset]`:`${l}u`};
  let sourceEdges = ${u?`liveEdges[liveEdgesOffset]`:`${c}u`};
  frame[frameOffset] = min(sourceNodes, ${l}u);
  frame[frameOffset + 1u] = min(sourceEdges, ${c}u);
  frame[frameOffset + 2u] = u32(sourceNodes > ${l}u || sourceEdges > ${c}u
    ${u?.requiredNodeCount?`|| requiredNodes[requiredNodesOffset] != sourceNodes`:``}
    ${u?.requiredEdgeCount?`|| requiredEdges[requiredEdgesOffset] != sourceEdges`:``}
    ${u?.nodesComplete?`|| nodesComplete[nodesCompleteOffset] != 1u`:``}
    ${u?.piecesComplete?`|| piecesComplete[piecesCompleteOffset] != 1u`:``});
  frame[frameOffset + 3u] = 0u;`}),u){let e=[[`pieceOverflow`,u.edgeOverflow],[`candidateOverflow`,u.candidateOverflow],[`buildOverflow`,u.overflow],[`uncertainPairs`,u.uncertainCount]].flatMap(([e,t])=>t?[{name:e,view:t}]:[]),t=u.vertexCount&&u.requiredVertexCount?[D(`vertexCount`,u.vertexCount),D(`requiredVertexCount`,u.requiredVertexCount)]:[],n=u.complete?[D(`buildComplete`,u.complete)]:[],r=[u.complete?`buildComplete[buildCompleteOffset] != 1u`:String(!u.overflow||!u.uncertainCount),...e.map(({name:e})=>`${e}[${e}Offset] != 0u`),...t.length?[`vertexCount[vertexCountOffset] != requiredVertexCount[requiredVertexCountOffset]`]:[]];x(`inherit-noding-loss`,{bindings:[O(`frame`,j),...e.map(({name:e,view:t})=>D(e,t)),...t,...n],invocationCount:1,body:`frame[frameOffset + 2u] |= u32(${r.join(` || `)});`})}let M=l+c,P=n(e,`${v}-candidates`,`uint32x2`,Math.max(1,M)),F=n(e,`${v}-degrees`,`uint32x4`,Math.max(1,l)),I=y(`converged`,1),U=y(`iteration-count`,1),W=y(`parents`,Math.max(1,l)),G=y(`main-root`,1),K=y(`invalid-count`,1),q=y(`unresolved-count`,1),J=y(`output-overflow`,1),Y=c>0&&t.maximumIterations>0,X,Z;if(E(`degree-data`,F),c>0){let t=n(e,`${v}-edge-records`,`uint32x4`,c),r=y(`invalid-flags`,c);x(`prepare-edges`,{bindings:[D(`frame`,j),D(`fromNodes`,a.fromNodes),D(`toNodes`,a.toNodes),{name:`edgeLengths`,view:a.lengths,type:`u32`,access:`read`},...o?[D(`edgeDirections`,o)]:[],...s?[D(`edgeGroups`,s)]:[],O(`records`,t),O(`invalidFlags`,r)],invocationCount:c,declarations:z,body:B(!!o,!!s)}),A(`reduce-invalid-count`,r,K,`sum`);let u=y(`keys`,c),d=y(`sorted-keys`,c),f=y(`rows`,c),p=y(`sorted-rows`,c),m=[...s?[{name:`equivalence`,word:`edge.w`,bits:32}]:[],{name:`direction`,word:`edge.z & DIRECTION_MASK`,bits:2},{name:`high-node`,word:`edge.y`,bits:32},{name:`low-node`,word:`edge.x`,bits:32}];for(let[n,r]of m.entries()){let i=n===0;x(`keys-${r.name}`,{bindings:[D(`records`,t),O(`sortKeys`,u),i?O(`sortRows`,f):D(`sortRows`,f)],invocationCount:c,declarations:z,body:`
  ${i?`sortRows[sortRowsOffset + index] = index;`:``}
  let edge = readEdgeRecord(${i?`index`:`sortRows[sortRowsOffset + index]`});
  sortKeys[sortKeysOffset + index] = ${r.word};`}),b.push(...new w({id:`${v}-sort-${r.name}`,keys:u,values:f,outputKeys:d,outputValues:p,direction:`ascending`,algorithm:`radix`,keyBits:r.bits}).getCommandNodes(e)),n+1<m.length&&([f,p]=[p,f])}let g=n(e,`${v}-pair-keys`,`uint32x2`,c),_=n(e,`${v}-equivalence-keys`,`uint32x2`,c);x(`index-edge-pairs`,{bindings:[D(`records`,t),D(`sortedRows`,p),O(`pairKeys`,g),O(`equivalenceKeys`,_)],invocationCount:c,declarations:z,body:V}),Z=y(`neighbors`,c);let S=y(`unresolved-flags`,c),C=`const NODE_COUNT: u32 = ${l}u;\nconst EDGE_COUNT: u32 = ${c}u;`;x(`classify-edges`,{bindings:[D(`records`,t),D(`sortedRows`,p),D(`pairKeys`,g),D(`equivalenceKeys`,_),O(`candidates`,P),O(`neighbors`,Z),O(`unresolvedFlags`,S)],invocationCount:c,declarations:`${C}\n${H}`,body:ee}),A(`reduce-unresolved-count`,S,q,`sum`),x(`register-degrees`,{bindings:[D(`records`,t),D(`candidates`,P),k(`degreeData`,F),...Y?[]:[k(`frame`,j)]],invocationCount:c,declarations:`${C}\n${z}\n${R}`,body:te(!Y)}),Y&&(X=y(`offsets`,l+1),b.push(T(e,{id:`${i}-adjacency-offsets`,operation:h,segmentCount:l,sortedKeys:d,segmentOffsets:X})))}else E(`invalid-count`,K),E(`unresolved-count`,q);if(X&&Z){let n=y(`live-node-mask`,l);x(`mask-live-nodes`,{bindings:[D(`frame`,j),O(`vertexMask`,n)],invocationCount:l,body:`vertexMask[vertexMaskOffset + index] = u32(index < frame[frameOffset]);`}),b.push(...p(e,{id:v,operation:h,offsets:X,neighbors:Z,vertexMask:n,parents:W,converged:I,iterationCount:U,maximumIterations:t.maximumIterations,solverWorkgroupCount:r}))}else x(`initialize-component-identities`,{bindings:[D(`frame`,j),O(`parents`,W),O(`convergence`,I),O(`iterations`,U)],invocationCount:Math.max(1,l),declarations:L,body:`
  parents[parentsOffset + index] = select(NONE, index, index < frame[frameOffset]);
  if (index == 0u) {
    convergence[convergenceOffset] = u32(frame[frameOffset + 3u] == 0u);
    iterations[iterationsOffset] = 0u;
  }`});if(l>0){let e=y(`component-sizes`,l),n=y(`maximum-size`,1),r=y(`main-root-candidates`,l);E(`component-sizes`,e),x(`count-component-nodes`,{bindings:[D(`parents`,W),D(`convergence`,I),k(`componentSizes`,e)],invocationCount:l,declarations:`const NODE_COUNT: u32 = ${l}u;`,body:`
  let root = parents[parentsOffset + index];
  if (convergence[convergenceOffset] != 0u && root < NODE_COUNT) {
    atomicAdd(&componentSizes[componentSizesOffset + root], 1u);
  }`}),A(`maximum-component-size`,e,n,`max`),x(`select-main-root-candidates`,{bindings:[D(`componentSizes`,e),D(`maximumSize`,n),O(`mainCandidates`,r)],invocationCount:l,declarations:L,body:`
  let size = componentSizes[componentSizesOffset + index];
  mainCandidates[mainCandidatesOffset + index] =
    select(NONE, index, size != 0u && size == maximumSize[maximumSizeOffset]);`}),A(`main-root`,r,G,`min`),x(`classify-nodes`,{bindings:[D(`frame`,j),D(`degreeData`,F),D(`parents`,W),D(`convergence`,I),D(`mainRoot`,G),...t.preservedNodes?[D(`preservedNodes`,t.preservedNodes)]:[],O(`candidates`,P)],invocationCount:l,declarations:`${L}\n${R}`,body:ne(!!t.preservedNodes)})}let Q=y(`issue-starts`,Math.max(1,M));if(M>0){let t=y(`issue-counts`,M);x(`count-issue-rows`,{bindings:[D(`candidates`,P),O(`issueCounts`,t)],invocationCount:M,body:`issueCounts[issueCountsOffset + index] = u32(candidates[candidatesOffset + index * 2u] != 0u);`}),b.push(...new C({id:`${v}-issue-prefix`,input:t,output:Q}).getCommandNodes(e)),d.ids.length>0&&x(`scatter-issue-rows`,{bindings:[D(`issueStarts`,Q),D(`candidates`,P),D(`degreeData`,F),O(`ids`,d.ids),O(`issueFlags`,d.issueFlags),O(`relatedRows`,d.relatedRows),O(`degrees`,d.degrees)],invocationCount:M,declarations:`const NODE_COUNT: u32 = ${l}u;\nconst CAPACITY: u32 = ${d.ids.length}u;`,body:`
  let sourceStart = candidatesOffset + index * 2u;
  let issues = candidates[sourceStart];
  let outputRow = issueStarts[issueStartsOffset + index];
  if (issues == 0u || outputRow >= CAPACITY) { return; }
  let isNode = index < NODE_COUNT;
  var sourceRow = index;
  var counts = vec3<u32>(0u);
  if (isNode) {
    let degreeStart = degreeDataOffset + index * 4u;
    counts = vec3<u32>(degreeData[degreeStart], degreeData[degreeStart + 1u], degreeData[degreeStart + 2u]);
  } else {
    sourceRow -= NODE_COUNT;
  }
  ids[idsOffset + outputRow] = sourceRow;
  issueFlags[issueFlagsOffset + outputRow] = issues;
  relatedRows[relatedRowsOffset + outputRow] = candidates[sourceStart + 1u];
  let outputStart = degreesOffset + outputRow * 3u;
  degrees[outputStart] = counts.x;
  degrees[outputStart + 1u] = counts.y;
  degrees[outputStart + 2u] = counts.z;`})}let $=Math.max(0,M-1);return x(`publish-counts`,{bindings:[...M?[D(`issueStarts`,Q),D(`candidates`,P)]:[],O(`count`,f.count),O(`requiredCount`,f.requiredCount),O(`overflow`,f.overflow),O(`overflowScratch`,J),...f.unresolvedCount?[D(`unresolvedCount`,q),O(`unresolvedOutput`,f.unresolvedCount)]:[]],invocationCount:1,body:`
  let required = ${M?`issueStarts[issueStartsOffset + ${$}u] +
    u32(candidates[candidatesOffset + ${$*2}u] != 0u)`:`0u`};
  count[countOffset] = min(required, ${d.ids.length}u);
  requiredCount[requiredCountOffset] = required;
  let overflowValue = u32(required > ${d.ids.length}u);
  overflow[overflowOffset] = overflowValue;
  overflowScratch[overflowScratchOffset] = overflowValue;
  ${f.unresolvedCount?`unresolvedOutput[unresolvedOutputOffset] = unresolvedCount[unresolvedCountOffset];`:``}`}),x(`publish-iterations`,{bindings:[D(`convergence`,I),D(`iterations`,U),O(`converged`,f.converged),O(`iterationCount`,f.iterationCount),O(`iterationLimitReached`,f.iterationLimitReached)],invocationCount:1,body:`
  let fixedPoint = convergence[convergenceOffset];
  converged[convergedOffset] = fixedPoint;
  iterationCount[iterationCountOffset] = iterations[iterationsOffset];
  iterationLimitReached[iterationLimitReachedOffset] = u32(fixedPoint == 0u);`}),x(`publish-completeness`,{bindings:[D(`frame`,j),D(`convergence`,I),D(`invalidCount`,K),D(`overflow`,J),D(`unresolvedCount`,q),O(`invalidOutput`,f.invalidCount),O(`inputIncomplete`,f.inputIncomplete),O(`complete`,f.complete)],invocationCount:1,body:`
  let inputLoss = frame[frameOffset + 2u];
  invalidOutput[invalidOutputOffset] = invalidCount[invalidCountOffset];
  inputIncomplete[inputIncompleteOffset] = inputLoss;
  complete[completeOffset] = u32(inputLoss == 0u && convergence[convergenceOffset] != 0u &&
    invalidCount[invalidCountOffset] == 0u && overflow[overflowOffset] == 0u &&
    unresolvedCount[unresolvedCountOffset] == 0u);`}),b}var W=[`count`,`requiredCount`,`overflow`,`complete`,`converged`,`iterationCount`,`iterationLimitReached`,`invalidCount`,`inputIncomplete`,`unresolvedCount`],G=[[`nodeCount`,`network.nodes.status.count`],[`requiredNodeCount`,`network.nodes.status.requiredCount`],[`nodesComplete`,`network.nodes.status.complete`],[`edgeCount`,`network.pieces.status.count`],[`requiredEdgeCount`,`network.pieces.status.requiredCount`],[`piecesComplete`,`network.pieces.status.complete`],[`edgeOverflow`,`network.pieces.status.overflow`],[`candidateOverflow`,`network.pieces.status.candidateOverflow`],[`vertexCount`,`network.pieces.status.vertexCount`],[`requiredVertexCount`,`network.pieces.status.requiredVertexCount`],[`overflow`,`network.status.overflow`],[`uncertainCount`,`network.status.uncertainCount`],[`complete`,`network.status.complete`]],K=class{id;maximumIterations;estimatedCommandNodeCount;plan;views;constructor(n){let{network:a,output:o,...p}=r(n,[`id`,`network`,`edgeDirections`,`edgeGroups`,`preservedNodes`,`maximumIterations`,`output`]),m=p.id??`network-audit`,h={id:m,contributor:N};this.id=m,e(m,!!a,`network is required`),e(m,!!o,`output is required`);let{status:g,..._}=r(o,[`ids`,`issueFlags`,`relatedRows`,`degrees`,`status`]);e(m,!!g,`output.status is required`);let y={..._,status:i(m,g,W)},b=`topology`in a?r(a,[`edges`,`topology`,`nodes`,`pieces`,`status`]):r(a,[`edges`,`nodeCount`]);e(m,!!b.edges,`network.edges is required`);let S=r(b.edges,[`fromNodes`,`toNodes`,`lengths`]),C=`topology`in b&&b.topology?r(b.topology,[`offsets`,`neighbors`,`weights`,`nodePositions`,`edgeIds`]):void 0,w=`topology`in b?t(m,C??b.topology).nodeCount:b.nodeCount,T=`topology`in b?q(m,b):void 0,E=T?.status;l(S.fromNodes,[`uint32`],h,`network.edges.fromNodes`);let D=S.fromNodes.length;c(m,`network.edges.fromNodes rows`,D,0,M),c(m,`network.nodeCount`,w,D===0?0:1,j),l(S.toNodes,[`uint32`],h,`network.edges.toNodes`),l(S.lengths,[`float32`],h,`network.edges.lengths`),s(m,`network.edges.toNodes`,S.toNodes,D),s(m,`network.edges.lengths`,S.lengths,D);for(let[e,t,n]of[[`edgeDirections`,p.edgeDirections,D],[`edgeGroups`,p.edgeGroups,D],[`preservedNodes`,p.preservedNodes,w]])t!==void 0&&(l(t,[`uint32`],h,e),s(m,e,t,n));for(let[t,n]of G){let r=E?.[t];r!==void 0&&(l(r,[`uint32`],h,n),t===`complete`||t===`nodesComplete`||t===`piecesComplete`?s(m,n,r,1):e(m,r.length>0,`${n} must contain at least one uint32 row`))}d(h,y);let O=_.ids.length;c(m,`output.ids rows`,O,0,j+M),l(_.issueFlags,[`uint32`],h,`output.issueFlags`),l(_.relatedRows,[`uint32`],h,`output.relatedRows`),l(_.degrees,[`uint32x3`],h,`output.degrees`),s(m,`output.issueFlags`,_.issueFlags,O),s(m,`output.relatedRows`,_.relatedRows,O),s(m,`output.degrees`,_.degrees,O);for(let t of W){let n=y.status[t];(t!==`unresolvedCount`||n!==void 0)&&(e(m,n!==void 0,`output.status.${t} must contain one uint32 row`),l(n,[`uint32`],h,`output.status.${t}`),s(m,`output.status.${t}`,n,1))}let k=[...Object.values(S),p.edgeDirections,p.edgeGroups,p.preservedNodes],A=[C?.offsets,C?.neighbors,C?.weights,C?.nodePositions,C?.edgeIds,...T?.sourceViews??[]],P=[...Object.values(_),...Object.values(y.status).filter(e=>e!==void 0)];x(m,y),v(m,P,[...k,...Object.values(E??{}),...A]);let F=p.maximumIterations??32;c(m,`maximumIterations`,F,0,256),this.maximumIterations=F,this.estimatedCommandNodeCount=64+(D>0?(p.edgeGroups?4:3)*128:0)+(D>0&&F>0?f(w,F):0),u(m,this.estimatedCommandNodeCount),this.plan={...p,id:m,nodeCount:w,edgeCount:D,maximumIterations:F,edges:S,noding:E,output:y},this.views=[...k.filter(e=>e!==void 0),...P]}getCommandNodes(e){let{nodeCount:t,edgeCount:n,maximumIterations:r}=this.plan,i=this.plan.noding&&{...this.plan.noding};o(this.id,e,[...this.views,...Object.values(i??{})]);for(let[r,i]of[[`edge records scratch`,Math.max(1,n)*16],[`node degree scratch`,Math.max(1,t)*16],[`issue records scratch`,Math.max(1,t+n)*8],[`adjacency offsets scratch`,(t+1)*4]])a(e.device,this.id,r,i,`reduce batch size or output capacity`);if(i)for(let[t]of G){let n=i[t];n&&n.length>1&&(i[t]=y(e,n,0,1))}let s=[...this.views,...Object.values(i??{})];b(this.id,e,s.filter(e=>e&&e.length>0));let c=0;if(n>0&&r>0){let{layout:n}=h(e,{id:this.id,operation:N,workgroupSize:256,invocationCount:t,bindings:[]});c=n.x*n.y*n.z}return U(e,{...this.plan,noding:i},c)}};function q(t,n){e(t,!!n.nodes,`network.nodes is required`),e(t,!!n.pieces,`network.pieces is required`);let i=r(n.nodes,[`positions`,`status`]),a=r(n.pieces,[`geometry`,`sourceFeatureRows`,`sourceFeatureIds`,`sourcePartRows`,`vertexSourceEdges`,`status`]),o=i.status,s=a.status,c=n.status;e(t,!!o,`network.nodes.status is required`),e(t,!!s,`network.pieces.status is required`);let l=r(o,[`count`,`requiredCount`,`complete`]),u=r(s,[`count`,`requiredCount`,`complete`,`overflow`,`candidateOverflow`,`vertexCount`,`requiredVertexCount`]),d=c&&r(c,[`overflow`,`uncertainCount`,`complete`]);e(t,!!l.count,`network.nodes.status.count must contain one uint32 row`),e(t,!!u.count,`network.pieces.status.count must contain one uint32 row`),e(t,!!u.overflow,`network.pieces.status.overflow must contain one uint32 row`);let f={nodeCount:l.count,requiredNodeCount:l.requiredCount,nodesComplete:l.complete,edgeCount:u.count,requiredEdgeCount:u.requiredCount,piecesComplete:u.complete,edgeOverflow:u.overflow,candidateOverflow:u.candidateOverflow,vertexCount:u.vertexCount,requiredVertexCount:u.requiredVertexCount,overflow:d?.overflow,uncertainCount:d?.uncertainCount,complete:d?.complete},p=a.geometry&&r(a.geometry,[`positions`,`lineOffsets`,`featureOffsets`]);return{status:f,sourceViews:[i.positions,a.sourceFeatureRows,a.sourceFeatureIds,a.sourcePartRows,a.vertexSourceEdges,p?.positions,p?.lineOffsets,p?.featureOffsets]}}var J=F,Y=J.zeroLengthEdge|J.duplicateEdge|J.parallelEdge|J.invalidEdge|J.unresolvedEdgeMatch,X=Object.entries(J).map(([e,t])=>({name:e.replace(/[A-Z]/g,e=>` ${e.toLowerCase()}`),bit:t})),Z=D({parameters:A,caption:`Inspect source node and edge issues on a synthetic street network.`,createInputs:({world:e})=>({positions:Float32Array.of(.12,.52,.34,.71,.47,.69,.61,.55,.81,.62,.91,.81,.75,.29,.18,.27,.36,.2,.53,.13,.55,.86,.14,.82).map((t,n)=>n%2==0?t*e.width:t),edges:Uint32Array.of(0,1,1,0,1,0,1,2,2,3,3,4,5,4,3,6,7,8,10,10,4,4,0,11),lengths:Float32Array.of(4,4,6,1,2,1,1,1,1,2,0,1),directions:Uint32Array.of(3,3,3,3,3,1,1,1,1,3,3,0),groups:Uint32Array.of(41,41,42,80,81,...new Uint32Array(7).fill(P)),preserved:Uint32Array.of(0,0,0,0,0,1,0,0,0,0,0,0),selected:-1}),build(e,t,n){let{allocate:r,upload:i}=e,a=n.outputCapacity,o=r(`issue-ids`,`uint32`,a),s=r(`issue-flags`,`uint32`,a),c=r(`issue-count`,`uint32`,1),l=r(`required-count`,`uint32`,1),u=r(`complete`,`uint32`,1),d=e=>r(e,`uint32`,1).view,f=t.edges.filter((e,t)=>t%2==0),p=t.edges.filter((e,t)=>t%2==1);return e.graph.add(new K({network:{nodeCount:t.preserved.length,edges:{fromNodes:i(`from-nodes`,`uint32`,f).view,toNodes:i(`to-nodes`,`uint32`,p).view,lengths:i(`edge-lengths`,`float32`,t.lengths).view}},edgeDirections:i(`edge-directions`,`uint32`,t.directions).view,edgeGroups:i(`edge-groups`,`uint32`,t.groups).view,preservedNodes:i(`preserved-nodes`,`uint32`,t.preserved).view,maximumIterations:n.maximumIterations,output:{ids:o.view,issueFlags:s.view,relatedRows:r(`related-rows`,`uint32`,a).view,degrees:r(`degrees`,`uint32x3`,a).view,status:{count:c.view,requiredCount:l.view,overflow:d(`overflow`),complete:u.view,converged:d(`converged`),iterationCount:d(`iteration-count`),iterationLimitReached:d(`iteration-limit-reached`),invalidCount:d(`invalid-count`),inputIncomplete:d(`input-incomplete`)}}})),{outputs:{nodes:i(`nodes`,`float32x2`,t.positions),edges:i(`physical-edges`,`uint32x2`,t.edges),ids:o,flags:s,count:c,requiredCount:l,complete:u}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let i=async e=>{let t=await n(e);return new Uint32Array(t.buffer,t.byteOffset,e.length)},[a,o,[s],[c],[l]]=await Promise.all([i(t.ids),i(t.flags),i(t.count),i(t.requiredCount),i(t.complete)]),u=new Float32Array(s*2),d=new Uint32Array(s),f=[];for(let t=0;t<s;t++){let n=a[t],r=o[t],i=!!(r&Y),s=i?e.edges[n*2]:n,c=i?e.edges[n*2+1]:n,l=i&&n<3?[.25,.5,.25][n]:.5;for(let n=0;n<2;n++)u[t*2+n]=e.positions[s*2+n]*(1-l)+e.positions[c*2+n]*l;i&&s===c&&(u[t*2+1]+=.055);let p=(r&(J.island|J.duplicateEdge|J.zeroLengthEdge))!==0;d[t]=p?0:i?1:2;let m=X.filter(e=>(r&e.bit)!==0).map(e=>e.name);f.push(`${i?`Edge`:`Node`} ${n} · ${m.join(`, `)}`)}return{positions:u,labels:f,index:s>0?k(u):null,marks:s>0?r(`issue-positions`,`float32x2`,u):void 0,categories:s>0?r(`issue-categories`,`uint32`,d):void 0,summary:l?`${s} rows`:`${s}/${c} rows · partial`}},interaction:{kind:`probe`,hint:`probe an issue`,rest:[.47,.31],resolveAfterRun:!0,resolve(e,{inputs:t,extra:n}){if(!n?.index)return{readout:n?.summary??`Reading audit`};t.selected=O(n.index,e.x,e.y,t.selected);let r=t.selected;return r<0?{readout:n.summary}:{readout:`${n.labels[r]} · ${n.summary}`,glyphs:[{shape:`ring`,at:[n.positions[r*2],n.positions[r*2+1]],radius:.026}]}}},draw:({outputs:e,extra:t})=>[{layer:`segments`,context:!0,nodes:e.nodes,edges:e.edges},{layer:`dots`,context:!0,positions:e.nodes,radius:2},...t?.marks?[{layer:`dots`,positions:t.marks,values:t.categories,radius:5}]:[]]});export{Z as default};