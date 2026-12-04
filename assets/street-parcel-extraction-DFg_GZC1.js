import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,s as n}from"./spatial-context-DmS4L1rK.js";import{c as r,d as i,n as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{a as s,i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,D as u,N as d,_ as f,j as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as g}from"./gpu-scan-DYqXBYCv.js";import{t as _}from"./gpu-sort-DJW-ayr2.js";import{t as v}from"./binary-search-wgsl-KqEjkes6.js";import{s as y,t as b}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as x,t as S}from"./gpu-segment-ring-assembly-BxzljRMn.js";import{t as ee}from"./polygonize-dangle-pruning-CILED7Bq.js";import{_ as C,c as w,d as T,f as E,g as D,h as O,i as k,l as A,m as j,n as M,o as N,p as P,r as F,s as I,t as L,u as R,v as z,y as B}from"./gpu-street-parcel-subdivision-Bzf9scal.js";import{n as V}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as H}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as U,t as W}from"./exact-geometry-wgsl-CRlROAfp.js";import{n as G}from"./define-run-CmSjKmXo.js";import{I as K}from"./pointer-overlay-BrluZLp7.js";import{t as te}from"./triangulation-Cp24omeT.js";import{Su as ne}from"./entry-preview-BpX85BBF.js";var q=`
fn ringPosition(row: u32) -> vec2f {
  let address = positionsOffset + 2u * row;
  return vec2f(positions[address], positions[address + 1u]);
}
`,re=`
  if (index >= walkCount[walkCountOffset]) { return; }
  let first = walkOffsets[walkOffsetsOffset + index];
  let terminal = walkOffsets[walkOffsetsOffset + index + 1u];
  var top = first;
  var destination = first;
  for (var row = first; row < terminal; row++) {
    let vertex = vertexIds[vertexIdsOffset + row];
    let repeated = stackSlots[stackSlotsOffset + vertex];
    if (repeated != NONE) {
      // A repeated vertex closes the simple cycle on the stack suffix. Include all
      // outgoing darts in that suffix; the new occurrence takes over the next dart.
      let leader = stack[stackOffset + repeated];
      let ringAddress = ringSpansOffset + 2u * leader;
      ringSpans[ringAddress] = destination;
      for (var slot = repeated; slot < top; slot++) {
        let sourceRow = stack[stackOffset + slot];
        orderedRows[orderedRowsOffset + destination] = sourceRow;
        destination++;
        let poppedVertex = vertexIds[vertexIdsOffset + sourceRow];
        stackSlots[stackSlotsOffset + poppedVertex] = NONE;
      }
      ringSpans[ringAddress + 1u] = destination;
      top = repeated;
    }
    // The duplicate closing vertex has no outgoing dart.
    if (row + 1u < terminal) {
      stack[stackOffset + top] = row;
      stackSlots[stackSlotsOffset + vertex] = top;
      top++;
    }
  }
  if (top != first || destination + 1u != terminal) {
    atomicAdd(&unresolved[unresolvedOffset], 1u);
  }
`,J=`
  let span = ringSpansOffset + 2u * index;
  let first = ringSpans[span];
  let terminal = ringSpans[span + 1u];
  isHole[isHoleOffset + index] = 2u;
  let boundsAddress = boundsOffset + 4u * index;
  bounds[boundsAddress] = 0.0;
  bounds[boundsAddress + 1u] = 0.0;
  bounds[boundsAddress + 2u] = 0.0;
  bounds[boundsAddress + 3u] = 0.0;
  if (terminal == first) { return; }
  if (terminal - first < 3u) {
    atomicAdd(&unresolved[unresolvedOffset], terminal - first);
    return;
  }

  var lowestRow = first;
  var lowest = ringPosition(first);
  var minimum = lowest;
  var maximum = lowest;
  for (var row = first + 1u; row < terminal; row++) {
    let point = ringPosition(row);
    minimum = min(minimum, point);
    maximum = max(maximum, point);
    if (point.y < lowest.y || (point.y == lowest.y && point.x < lowest.x)) {
      lowest = point;
      lowestRow = row;
    }
  }
  let previous = select(lowestRow - 1u, terminal - 1u, lowestRow == first);
  let next = select(lowestRow + 1u, first, lowestRow + 1u == terminal);
  let signOfTurn = orientSign(ringPosition(previous), lowest, ringPosition(next));
  if (signOfTurn == 0 || signOfTurn == 2) {
    atomicAdd(&unresolved[unresolvedOffset], terminal - first);
    return;
  }
  isHole[isHoleOffset + index] = u32(signOfTurn < 0);
  bounds[boundsAddress] = minimum.x;
  bounds[boundsAddress + 1u] = minimum.y;
  bounds[boundsAddress + 2u] = maximum.x;
  bounds[boundsAddress + 3u] = maximum.y;
`,ie=`
${V}
${W}
${q}
${U(`getParcelWinding`,`ringPosition`)}
fn boxForRing(ring: u32) -> vec4f {
  let address = boundsOffset + 4u * ring;
  return vec4f(bounds[address], bounds[address + 1u], bounds[address + 2u], bounds[address + 3u]);
}
fn parcelProbe(ring: u32, side: i32) -> ExactProbe {
  let first = ringSpans[ringSpansOffset + 2u * ring];
  let start = ringPosition(first);
  let end = ringPosition(first + 1u);
  return ExactProbe(0.5 * (start + end), start, end, side);
}
`,ae=`
  shells[shellsOffset + index] = NONE;
  let kind = isHole[isHoleOffset + index];
  if (kind == 2u) { return; }
  if (kind == 0u) {
    shells[shellsOffset + index] = index;
    return;
  }
  let holeBounds = boxForRing(index);
  let holeProbe = parcelProbe(index, 1);
  var best = NONE;
  var bestBounds = vec4f(0.0);
  var cursor = 0u;
  loop {
    let candidate = findShell(cursor, holeBounds);
    let shell = candidate.x;
    if (shell == NONE) { break; }
    cursor = candidate.y;
    let shellBounds = boxForRing(shell);
    let hasBest = best != NONE;
    let insideBest = hasBest && boundsContain(bestBounds, shellBounds);
    let aroundBest = hasBest && boundsContain(shellBounds, bestBounds);
    if (aroundBest && !insideBest) { continue; }

    // Shells containing the same probe are nested in planar linework. When their boxes
    // coincide, test immediately outside the candidate shell to order them by containment.
    let compareShells = insideBest && aroundBest;
    var accepted = true;
    for (var phase = 0u; phase < select(1u, 2u, compareShells); phase++) {
      var probe = holeProbe;
      var testedRing = shell;
      if (phase == 1u) {
        probe = parcelProbe(shell, -1);
        testedRing = best;
      }
      let address = ringSpansOffset + 2u * testedRing;
      let result = getParcelWinding(probe, ringSpans[address], ringSpans[address + 1u]);
      if ((result.y & i32(EXACT_FLAG_UNCERTAIN)) != 0) {
        // Carry an internal sentinel so a separate dispatch can count unresolved vertices.
        shells[shellsOffset + index] = UNCERTAIN_SHELL;
        return;
      }
      if ((result.x & 1) == 0) { accepted = false; break; }
    }
    if (accepted) {
      best = shell;
      bestBounds = shellBounds;
    }
  }
  shells[shellsOffset + index] = best;
`,oe=R+`const UNCERTAIN_SHELL: u32 = 0xfffffffeu;`;function se(e,t,n){let r=n.positions.length,a=(n,r,a)=>i(e,`${t}-scratch-${n}`,r,a),o=(e,t=r)=>a(e,`uint32`,t),s=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),c=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),l=(n,r)=>y(e,{id:`${t}-${n}`,operation:z,variant:n,...r}),u=(n,r,i)=>b(e,{id:`${t}-${n}`,operation:z,view:r,type:`u32`,value:i}),d=o(`walk-keys`),f=o(`x-keys`),p=o(`y-keys`),m=o(`indices`),h=o(`group-starts`),_=o(`vertex-ranks`),S=o(`vertex-ids`),ee=o(`stack`),C=o(`stack-slots`),w=o(`ordered-rows`),T=o(`ring-spans`,2*r),E=a(`positions`,`float32x2`,r),D=o(`provenance`),O=o(`is-hole`),k=a(`bounds`,`float32`,4*r),A=o(`shells`),j=a(`area-placeholder`,`float32`,r),M=o(`sparse-ring-count`,1),N=s(`walkCount`,n.count),P=s(`walkOffsets`,n.offsets),F=s(`positions`,n.positions,`f32`),I=s(`ringSpans`,T),L=s(`positions`,E,`f32`),B=c(`unresolved`,n.unresolved,`atomic<u32>`),U=H(e,{id:`${t}-sort-vertices`,operation:z,indices:m,indicesAreIdentity:!0,keys:[{view:d},{view:f},{view:p}]}),W=x(e,{id:`${t}-shell-index`,operation:z,bounds:k,areas:j,isHole:O,count:M}),G=s(`ordered`,U.sortedIndices);return{nodes:[l(`vertex-keys`,{invocationCount:r,bindings:[N,P,F,c(`ringKeys`,d),c(`xKeys`,f),c(`yKeys`,p),c(`indices`,m)],declarations:R+q+v(`walkOffsets`),body:`
  let liveCount = walkCount[walkCountOffset];
  indices[indicesOffset + index] = index;
  var ring = NONE;
  var point = vec2f(0.0);
  if (index < walkOffsets[walkOffsetsOffset + liveCount]) {
    ring = upperBoundWalkOffsets(0u, liveCount, index) - 1u;
    point = ringPosition(index);
  }
  ringKeys[ringKeysOffset + index] = ring;
  xKeys[xKeysOffset + index] = select(bitcast<u32>(point.x), 0u, point.x == 0.0);
  yKeys[yKeysOffset + index] = select(bitcast<u32>(point.y), 0u, point.y == 0.0);`}),...U.nodes,l(`vertex-group-starts`,{invocationCount:r,bindings:[s(`ringKeys`,d),s(`xKeys`,f),s(`yKeys`,p),G,c(`groupStarts`,h)],body:`
  var isStart = true;
  if (index != 0u) {
    let previous = ordered[orderedOffset + index - 1u];
    let current = ordered[orderedOffset + index];
    isStart = ringKeys[ringKeysOffset + previous] != ringKeys[ringKeysOffset + current] ||
      xKeys[xKeysOffset + previous] != xKeys[xKeysOffset + current] ||
      yKeys[yKeysOffset + previous] != yKeys[yKeysOffset + current];
  }
  groupStarts[groupStartsOffset + index] = u32(isStart);`}),...new g({id:`${t}-vertex-ranks`,input:h,output:_,mode:`inclusive`}).getCommandNodes(e),l(`index-vertices`,{invocationCount:r,bindings:[G,s(`ranks`,_),c(`vertexIds`,S)],body:`vertexIds[vertexIdsOffset + ordered[orderedOffset + index]] = ranks[ranksOffset + index] - 1u;`}),u(`clear-stack-slots`,C,`0xffffffffu`),u(`clear-ring-spans`,T,`0u`),u(`clear-ordered-rows`,w,`0xffffffffu`),l(`split-walks`,{invocationCount:n.offsets.length-1,bindings:[N,P,s(`vertexIds`,S),c(`stack`,ee),c(`stackSlots`,C),c(`orderedRows`,w),c(`ringSpans`,T),B],declarations:R,body:re}),l(`gather-ring-positions`,{invocationCount:r,bindings:[s(`orderedRows`,w),F,s(`rawProvenance`,n.provenance),c(`positionsOut`,E,`f32`),c(`provenance`,D)],declarations:R+q,body:`
  let row = orderedRows[orderedRowsOffset + index];
  if (row == NONE) { return; }
  let point = ringPosition(row);
  positionsOut[positionsOutOffset + 2u * index] = point.x;
  positionsOut[positionsOutOffset + 2u * index + 1u] = point.y;
  provenance[provenanceOffset + index] = rawProvenance[rawProvenanceOffset + row];`}),l(`classify-rings`,{invocationCount:r,bindings:[I,L,c(`bounds`,k,`f32`),c(`isHole`,O),B],declarations:V+q,body:J}),u(`set-sparse-ring-count`,M,`${r}u`),b(e,{id:`${t}-initialize-index-areas`,operation:z,view:j,type:`f32`,value:`0.0`}),...W.nodes,l(`assign-holes`,{invocationCount:r,bindings:[I,L,s(`bounds`,k,`f32`),s(`nodeMinima`,W.bvh.nodeMinima,`f32`),s(`nodeMaxima`,W.bvh.nodeMaxima,`f32`),s(`leafIds`,W.bvh.leafIds),s(`isHole`,O),c(`shells`,A)],declarations:oe+W.candidateTraversalWGSL+ie,body:ae}),l(`count-unresolved-holes`,{invocationCount:r,bindings:[I,s(`shells`,A),B],declarations:oe,body:`
  if (shells[shellsOffset + index] == UNCERTAIN_SHELL) {
    let address = ringSpansOffset + 2u * index;
    atomicAdd(&unresolved[unresolvedOffset], ringSpans[address + 1u] - ringSpans[address]);
  }`})],ringSpans:T,positions:E,provenance:D,isHole:O,shells:A}}function ce(e,t,n){let{network:r,output:a,spatialContext:o}=n,{pieces:s,nodes:c,edges:u}=r,{geometry:d,status:p}=a,m=s.geometry.positions.length,h=u.fromNodes.length,x=2*m,C=x,D=2*x,k=D,j=a.sourceFeatureRows.length,M=d.ringOffsets.length-1,P=32*2**Math.ceil(Math.log2(x));l(e.device,t,`face walk scratch`,P,`reduce network piece position capacity`),f(t,`face walk scratch byteLength`,P,0,e.device.limits.maxBufferSize);let F=(n,r,a)=>i(e,`${t}-scratch-${n}`,r,a),L=(e,t=1)=>F(e,`uint32`,t),B=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read`}),V=(e,t,n=`u32`)=>({name:e,view:t,type:n,access:`read_write`}),H=(n,r)=>y(e,{id:`${t}-${n}`,operation:z,variant:n,...r}),U=(n,r,i)=>b(e,{id:`${t}-${n}`,operation:z,view:r,type:`u32`,value:i}),W=L(`source`,6),G=L(`invalid`),K=L(`half-edge-count`),te=F(`endpoints`,`float32x4`,x),ne=L(`groups`,x),q=L(`edge-rows`,m),re=L(`edge-nodes`,2*h),J=B(`source`,W),ie=B(`pieceOffsets`,s.geometry.lineOffsets),ae=B(`fromNodes`,u.fromNodes),oe=B(`toNodes`,u.toNodes),ce=B(`nodePositions`,c.positions,`f32`),le=[{name:`requiredPieces`,view:s.status.requiredCount,sourceWord:0},{name:`requiredNodes`,view:c.status.requiredCount,sourceWord:1},{name:`requiredPositions`,view:s.status.requiredVertexCount,sourceWord:2}],ue=e=>le.filter(({view:e})=>e!==void 0).map(({name:t,sourceWord:n})=>`|| ${t}[${t}Offset] ${e} source[sourceOffset + ${n}u]`).join(`
    `),Y=[H(`check-source`,{invocationCount:1,bindings:[B(`pieceCount`,s.status.count),B(`nodeCount`,c.status.count),ie,B(`pieceLoss`,s.status.overflow),B(`networkLoss`,r.status.overflow),B(`uncertain`,r.status.uncertainCount),V(`source`,W),V(`invalid`,G)],body:`
  let count = pieceCount[pieceCountOffset];
  let nodeRows = nodeCount[nodeCountOffset];
  let terminal = pieceOffsets[pieceOffsetsOffset + min(count, ${h}u)];
  let malformed = count > ${h}u || nodeRows > ${c.positions.length}u ||
    terminal > ${m}u || pieceOffsets[pieceOffsetsOffset] != 0u;
  invalid[invalidOffset] = u32(malformed);
  source[sourceOffset] = count;
  source[sourceOffset + 1u] = nodeRows;
  source[sourceOffset + 2u] = terminal;
  source[sourceOffset + 3u] = u32(pieceLoss[pieceLossOffset] != 0u ||
    networkLoss[networkLossOffset] != 0u || uncertain[uncertainOffset] != 0u);
  source[sourceOffset + 4u] = 0u;
  source[sourceOffset + 5u] = u32(malformed);`}),H(`check-source-diagnostics`,{invocationCount:1,bindings:[B(`candidateLoss`,s.status.candidateOverflow),...le.flatMap(({name:e,view:t})=>t?[B(e,t)]:[]),...s.status.vertexCount?[B(`writtenPositions`,s.status.vertexCount)]:[],...s.status.complete?[B(`sourceComplete`,s.status.complete)]:[],V(`source`,W),V(`invalid`,G)],body:`
  let candidateOverflow = u32(candidateLoss[candidateLossOffset] != 0u);
  source[sourceOffset + 4u] = candidateOverflow;
  if (candidateOverflow != 0u
    ${ue(`>`)}
    ${s.status.complete?`|| sourceComplete[sourceCompleteOffset] != 1u`:``}
  ) { source[sourceOffset + 3u] = 1u; }
  if (invalid[invalidOffset] != 0u
    ${ue(`<`)}
    ${s.status.vertexCount?`|| writtenPositions[writtenPositionsOffset] != source[sourceOffset + 2u]`:``}
  ) {
    invalid[invalidOffset] = 1u;
    source[sourceOffset + 5u] = 1u;
  }`}),H(`check-piece-layout`,{invocationCount:h,bindings:[J,ie,ae,oe,ce,V(`invalid`,G,`atomic<u32>`),V(`edgeNodes`,re)],declarations:I+A,body:`
  if (index >= source[sourceOffset] || source[sourceOffset + 3u] != 0u ||
      source[sourceOffset + 5u] != 0u) { return; }
  let first = pieceOffsets[pieceOffsetsOffset + index];
  let last = pieceOffsets[pieceOffsetsOffset + index + 1u];
  let startNode = fromNodes[fromNodesOffset + index];
  let endNode = toNodes[toNodesOffset + index];
  let nodeCount = source[sourceOffset + 1u];
  if (last <= first || last - first < 2u || last > source[sourceOffset + 2u] ||
      startNode >= nodeCount || endNode >= nodeCount) {
    atomicAdd(&invalid[invalidOffset], 1u);
    return;
  }
  if (!supportedPoint(nodePosition(startNode)) || !supportedPoint(nodePosition(endNode))) {
    atomicAdd(&invalid[invalidOffset], 1u);
    return;
  }
  edgeNodes[edgeNodesOffset + 2u * index] = startNode;
  edgeNodes[edgeNodesOffset + 2u * index + 1u] = endNode;`}),H(`check-piece-positions`,{invocationCount:m,bindings:[J,B(`positions`,s.geometry.positions,`f32`),V(`invalid`,G,`atomic<u32>`)],declarations:I,body:`
  if (index >= source[sourceOffset + 2u] || source[sourceOffset + 3u] != 0u ||
      source[sourceOffset + 5u] != 0u) { return; }
  let address = positionsOffset + 2u * index;
  if (!supportedPoint(vec2f(positions[address], positions[address + 1u]))) {
    atomicAdd(&invalid[invalidOffset], 1u);
  }`}),H(`half-edge-count`,{invocationCount:1,bindings:[J,B(`invalid`,G),V(`halfEdgeCount`,K)],body:`halfEdgeCount[halfEdgeCountOffset] = select(0u, 2u * source[sourceOffset + 2u],
        invalid[invalidOffset] == 0u && source[sourceOffset + 3u] == 0u);`}),H(`street-half-edges`,{invocationCount:m,bindings:[B(`halfEdgeCount`,K),J,ie,B(`positions`,s.geometry.positions,`f32`),ce,V(`endpoints`,te,`f32`),V(`edgeRows`,q),B(`edgeNodes`,re)],declarations:R+A+E+v(`pieceOffsets`),body:N}),H(`group-padding`,{invocationCount:m,bindings:[B(`edgeRows`,q),V(`groups`,ne)],declarations:R,body:`
  // Give non-segments private groups so their zero positions do not form a dense contact bucket.
  let group = select(0u, index + 1u, edgeRows[edgeRowsOffset + index] == NONE);
  groups[groupsOffset + 2u * index] = group;
  groups[groupsOffset + 2u * index + 1u] = group;`})],X=ee(e,{id:`${t}-prune`,endpoints:te,groups:ne,count:K,vertexTolerance:0}),de=L(`walk-ring-offsets`,C+1),fe=F(`walk-ring-positions`,`float32x2`,D),pe=L(`walk-ring-count`),me=L(`walk-ring-overflow`),he=L(`walk-rings`,x),ge=F(`bridge-free`,`float32x4`,x),_e=L(`boundary-rings`,x),ve=L(`boundary-vertices`,x),ye={count:K,spatialContext:o,groups:ne,vertexTolerance:O,pairedOpposites:!0,interiorSide:`left`},be={ringOffsets:de,positions:fe,status:{count:pe,overflow:me}};Y.push(...X.nodes,...new S({...ye,id:`${t}-walk`,endpoints:X.endpoints,splitTouchingRings:!1,output:{...be,segmentRings:he}}).getCommandNodes(e),H(`remove-bridges`,{invocationCount:x,bindings:[B(`endpoints`,X.endpoints,`f32`),B(`walkedRings`,he),V(`bridgeFree`,ge,`f32`)],declarations:R+T,body:`
  let face = walkedRings[walkedRingsOffset + index];
  // In a planar embedding a bridge has the same face on both sides.
  let bridge = face != NONE && face == walkedRings[walkedRingsOffset + (index ^ 1u)];
  let start = firstPoint(index);
  let end = select(lastPoint(index), start, bridge);
  let address = bridgeFreeOffset + 4u * index;
  bridgeFree[address] = start.x;
  bridgeFree[address + 1u] = start.y;
  bridgeFree[address + 2u] = end.x;
  bridgeFree[address + 3u] = end.y;`}),...new S({...ye,id:`${t}-boundaries`,endpoints:ge,splitTouchingRings:!1,output:{...be,segmentRings:_e,segmentVertices:ve}}).getCommandNodes(e));let xe=L(`vertex-provenance`,D),Z=L(`unresolved`);Y.push(U(`clear-provenance`,xe,`0xffffffffu`),U(`clear-unresolved`,Z,`0u`),H(`boundary-provenance`,{invocationCount:x,bindings:[B(`halfEdgeCount`,K),B(`endpoints`,ge,`f32`),B(`boundaryRings`,_e),B(`boundaryVertices`,ve),B(`edgeRows`,q),V(`unresolved`,Z,`atomic<u32>`),V(`provenance`,xe,`atomic<u32>`)],declarations:R+T,body:`
  if (index >= halfEdgeCount[halfEdgeCountOffset] || all(firstPoint(index) == lastPoint(index))) { return; }
  let face = boundaryRings[boundaryRingsOffset + index];
  let vertex = boundaryVertices[boundaryVerticesOffset + index];
  if (vertex == NONE || face == NONE || face == boundaryRings[boundaryRingsOffset + (index ^ 1u)]) {
    atomicAdd(&unresolved[unresolvedOffset], 1u);
    return;
  }
  let streetHalfEdge = 2u * edgeRows[edgeRowsOffset + index / 2u] + (index & 1u);
  // Exact coincident directions share a vertex slot after assembly.
  atomicMin(&provenance[provenanceOffset + vertex], streetHalfEdge);`}));let Q=se(e,`${t}-simple`,{count:pe,offsets:de,positions:fe,provenance:xe,unresolved:Z});Y.push(...Q.nodes);let Se=L(`ring-keys`,k),Ce=L(`ring-ids`,k),we=L(`sorted-ring-keys`,k),Te=L(`sorted-ring-ids`,k),Ee=L(`ring-sizes`,k),De=L(`shell-flags`,k),Oe=L(`vertex-scan`,k),ke=L(`shell-scan`,k),Ae=L(`polygon-starts`,k),je=L(`publication`,4),$=B(`publication`,je),Me=(n,r,i)=>new g({id:`${t}-${n}`,input:r,output:i,mode:`inclusive`}).getCommandNodes(e),Ne=B(`sortedKeys`,we),Pe=B(`sortedIds`,Te),Fe=B(`ringSpans`,Q.ringSpans),Ie=B(`vertexScan`,Oe),Le=B(`polygonStarts`,Ae);return Y.push(H(`parcel-ring-keys`,{invocationCount:k,bindings:[B(`shells`,Q.shells),B(`isHole`,Q.isHole),V(`ringKeys`,Se),V(`ringIds`,Ce),B(`unresolved`,Z)],declarations:R,body:`
  ringIds[ringIdsOffset + index] = index;
  var key = NONE;
  if (unresolved[unresolvedOffset] == 0u) {
    let shell = shells[shellsOffset + index];
    if (shell != NONE) {
      key = 2u * shell + isHole[isHoleOffset + index];
    }
  }
  ringKeys[ringKeysOffset + index] = key;`}),...new _({id:`${t}-ring-sort`,keys:Se,values:Ce,outputKeys:we,outputValues:Te}).getCommandNodes(e),H(`parcel-ring-sizes`,{invocationCount:k,bindings:[Ne,Pe,Fe,V(`ringSizes`,Ee),V(`shellFlags`,De)],declarations:R,body:`
  let key = sortedKeys[sortedKeysOffset + index];
  var size = 0u;
  if (key != NONE) {
    let row = sortedIds[sortedIdsOffset + index];
    let address = ringSpansOffset + 2u * row;
    size = ringSpans[address + 1u] - ringSpans[address];
  }
  ringSizes[ringSizesOffset + index] = size;
  shellFlags[shellFlagsOffset + index] = u32(key != NONE && (key & 1u) == 0u);`}),...Me(`vertex-scan`,Ee,Oe),...Me(`shell-scan`,De,ke),H(`parcel-starts`,{invocationCount:k,bindings:[B(`shellFlags`,De),B(`shellScan`,ke),V(`polygonStarts`,Ae)],body:`
  if (shellFlags[shellFlagsOffset + index] != 0u) {
    let rank = shellScan[shellScanOffset + index] - 1u;
    polygonStarts[polygonStartsOffset + rank] = index;
  }`}),H(`fit-whole-parcels`,{invocationCount:1,bindings:[Ne,B(`shellScan`,ke),Le,Ie,V(`publication`,je)],declarations:R+w+v(`sortedKeys`),body:`
  let requiredCount = shellScan[shellScanOffset + ${k-1}u];
  let validRingCount = lowerBoundSortedKeys(0u, ${k}u, NONE);
  var low = 0u;
  var high = min(requiredCount, ${j}u);
  while (low < high) {
    let middle = low + (high - low + 1u) / 2u;
    let ringEnd = ringEndForParcelCount(middle, requiredCount, validRingCount);
    let vertexEnd = vertexEndForRingCount(ringEnd);
    if (ringEnd <= ${M}u && vertexEnd <= ${d.positions.length}u) { low = middle; }
    else { high = middle - 1u; }
  }
  let writtenRings = ringEndForParcelCount(low, requiredCount, validRingCount);
  publication[publicationOffset] = low;
  publication[publicationOffset + 1u] = requiredCount;
  publication[publicationOffset + 2u] = writtenRings;
  publication[publicationOffset + 3u] = vertexEndForRingCount(writtenRings);`}),H(`publish-parcel-offsets`,{invocationCount:j+1,bindings:[$,Le,Pe,Fe,B(`provenance`,Q.provenance),V(`featureOffsets`,d.featureOffsets),V(`polygonOffsets`,d.polygonOffsets),V(`sourceRows`,a.sourceFeatureRows)],body:`
  let count = publication[publicationOffset];
  featureOffsets[featureOffsetsOffset + index] = min(index, count);
  var ring = publication[publicationOffset + 2u];
  if (index < count) {
    ring = polygonStarts[polygonStartsOffset + index];
    let oldRing = sortedIds[sortedIdsOffset + ring];
    let first = ringSpans[ringSpansOffset + 2u * oldRing];
    sourceRows[sourceRowsOffset + index] = provenance[provenanceOffset + first] / 2u;
  }
  polygonOffsets[polygonOffsetsOffset + index] = ring;`}),H(`publish-ring-offsets`,{invocationCount:d.ringOffsets.length,bindings:[$,Ie,V(`outputOffsets`,d.ringOffsets)],body:`
  let row = min(index, publication[publicationOffset + 2u]);
  var offset = 0u;
  if (row != 0u) { offset = vertexScan[vertexScanOffset + row - 1u]; }
  outputOffsets[outputOffsetsOffset + index] = offset;`}),H(`publish-boundary`,{invocationCount:d.positions.length,bindings:[$,Ie,Pe,Fe,B(`positions`,Q.positions,`f32`),B(`provenance`,Q.provenance),V(`outputPositions`,d.positions,`f32`),V(`outputHalfEdges`,a.boundaryHalfEdges)],declarations:v(`vertexScan`),body:`
  if (index >= publication[publicationOffset + 3u]) { return; }
  let ring = upperBoundVertexScan(0u, publication[publicationOffset + 2u], index);
  var start = 0u;
  if (ring != 0u) { start = vertexScan[vertexScanOffset + ring - 1u]; }
  let oldRing = sortedIds[sortedIdsOffset + ring];
  let sourceVertex = ringSpans[ringSpansOffset + 2u * oldRing] + index - start;
  let address = outputPositionsOffset + 2u * index;
  outputPositions[address] = positions[positionsOffset + 2u * sourceVertex];
  outputPositions[address + 1u] = positions[positionsOffset + 2u * sourceVertex + 1u];
  outputHalfEdges[outputHalfEdgesOffset + index] = provenance[provenanceOffset + sourceVertex];`}),H(`publish-counts`,{invocationCount:1,bindings:[$,J,V(`countOut`,p.count),V(`requiredOut`,p.requiredCount),V(`overflowOut`,p.overflow),V(`inputIncompleteOut`,p.inputIncomplete),V(`candidateOverflowOut`,p.candidateOverflow)],body:`
  let count = publication[publicationOffset];
  let required = publication[publicationOffset + 1u];
  countOut[countOutOffset] = count;
  requiredOut[requiredOutOffset] = required;
  overflowOut[overflowOutOffset] = u32(count < required);
  inputIncompleteOut[inputIncompleteOutOffset] = source[sourceOffset + 3u];
  candidateOverflowOut[candidateOverflowOutOffset] = source[sourceOffset + 4u];`}),H(`publish-completeness`,{invocationCount:1,bindings:[$,J,B(`invalid`,G),B(`unresolved`,Z),V(`invalidOut`,p.invalidCount),V(`unresolvedOut`,p.unresolvedCount),V(`completeOut`,p.complete)],body:`
  let malformed = invalid[invalidOffset];
  let unfinished = unresolved[unresolvedOffset];
  invalidOut[invalidOutOffset] = malformed;
  unresolvedOut[unresolvedOutOffset] = unfinished;
  completeOut[completeOutOffset] = u32(malformed == 0u && unfinished == 0u &&
    source[sourceOffset + 3u] == 0u && publication[publicationOffset] == publication[publicationOffset + 1u]);`})),Y}var le=class{id;props;spatialContext;estimatedCommandNodeCount;views;boundViews;subdivision;constructor(i){let s=a(i,[`id`,`network`,`spatialContext`,`output`,`subdivision`]),l=s.id??`street-parcel-extraction`;this.id=l,this.spatialContext=t(l,s.spatialContext&&r(s.spatialContext),n),e(l,!!s.network,`network is required`),e(l,!!s.output,`output is required`);let u=ue(l,s.network),g=a(s.output,[`geometry`,`sourceFeatureRows`,`boundaryHalfEdges`,`status`]);e(l,!!g.geometry,`output.geometry is required`),e(l,!!g.status,`output.status is required`);let _=a(g.geometry,[`kind`,`positions`,`featureOffsets`,`polygonOffsets`,`ringOffsets`]),v=o(l,g.status,B),y=Object.freeze({...g,geometry:_,status:v});e(l,_.kind===`polygons`,`output.geometry.kind must be polygons`),e(l,u.pieces.geometry.kind===`lines`,`network.pieces.geometry.kind must be lines`);let b={"network.pieces.geometry.positions":u.pieces.geometry.positions,"network.pieces.geometry.lineOffsets":u.pieces.geometry.lineOffsets,"network.nodes.positions":u.nodes.positions,"network.edges.fromNodes":u.edges.fromNodes,"network.edges.toNodes":u.edges.toNodes},x={"output.geometry.positions":_.positions,"output.geometry.featureOffsets":_.featureOffsets,"output.geometry.polygonOffsets":_.polygonOffsets,"output.geometry.ringOffsets":_.ringOffsets,"output.sourceFeatureRows":y.sourceFeatureRows,"output.boundaryHalfEdges":y.boundaryHalfEdges};for(let[e,t]of Object.entries({...b,...x})){let n=e.endsWith(`.positions`)?`float32x2`:`uint32`;p(t,[n],{id:l,contributor:j},e)}let S={"network.pieces.status.count":u.pieces.status.count,"network.pieces.status.overflow":u.pieces.status.overflow,"network.pieces.status.candidateOverflow":u.pieces.status.candidateOverflow,"network.nodes.status.count":u.nodes.status.count,"network.status.overflow":u.status.overflow,"network.status.uncertainCount":u.status.uncertainCount},ee={"network.pieces.status.complete":u.pieces.status.complete,"network.pieces.status.requiredCount":u.pieces.status.requiredCount,"network.pieces.status.vertexCount":u.pieces.status.vertexCount,"network.pieces.status.requiredVertexCount":u.pieces.status.requiredVertexCount,"network.nodes.status.requiredCount":u.nodes.status.requiredCount},w=Object.fromEntries(B.map(e=>[`output.status.${e}`,v[e]]));for(let[e,t]of[...Object.entries({...S,...w}),...Object.entries(ee).filter(([,e])=>e!==void 0)])p(t,[`uint32`],{id:l,contributor:j},e),d(l,e,t,1);let T=u.pieces.geometry.positions.length,E=u.edges.fromNodes.length,O=2*T,k=y.sourceFeatureRows.length;f(l,`network.pieces.geometry.positions length`,T,1,C),f(l,`network.edges.fromNodes length`,E,1,C),d(l,`network.edges.toNodes`,u.edges.toNodes,E),d(l,`network.pieces.geometry.lineOffsets`,u.pieces.geometry.lineOffsets,E+1),f(l,`network.nodes.positions length`,u.nodes.positions.length,1,D),f(l,`output.sourceFeatureRows length`,k,1,O),d(l,`output.geometry.featureOffsets`,_.featureOffsets,k+1),d(l,`output.geometry.polygonOffsets`,_.polygonOffsets,k+1),f(l,`output.geometry.ringOffsets length`,_.ringOffsets.length,2,O+1),f(l,`output.geometry.positions length`,_.positions.length,1,O),d(l,`output.boundaryHalfEdges`,y.boundaryHalfEdges,_.positions.length);let A={...b,...S,...ee},N={...A,"network.pieces.geometry.featureOffsets":u.pieces.geometry.featureOffsets,"network.pieces.sourceFeatureRows":u.pieces.sourceFeatureRows,"network.pieces.sourceFeatureIds":u.pieces.sourceFeatureIds,"network.pieces.sourcePartRows":u.pieces.sourcePartRows,"network.pieces.vertexSourceEdges":u.pieces.vertexSourceEdges,"network.edges.lengths":u.edges.lengths,"network.topology.offsets":u.topology.offsets,"network.topology.neighbors":u.topology.neighbors,"network.topology.weights":u.topology.weights,"network.topology.edgeIds":u.topology.edgeIds},F={...x,...w};h(l,F,N),c(l,F),this.views={...N,...F},this.boundViews={...A,...F};let I;if(s.subdivision!==void 0){e(l,!!s.subdivision,`subdivision must be a parameter and output port`);let t=a(s.subdivision,[`parameters`,`output`]),n=`${l}-subdivision`;this.subdivision=new L({id:n,blocks:y,spatialContext:this.spatialContext,...t}),I=a(this.subdivision.props,[`parameters`,`output`]),h(n,M(I.output),N),h(n,F,{"subdivision.parameters":I.parameters})}this.estimatedCommandNodeCount=P+(this.subdivision?.estimatedCommandNodeCount??0),m(l,this.estimatedCommandNodeCount),this.props=Object.freeze({...s,network:u,spatialContext:this.spatialContext,output:y,...I?{subdivision:I}:{}})}getCommandNodes(e){u(this.id,e,Object.values(this.views)),s(e,this.id,this.boundViews);let t=this.subdivision;t&&F(e,t.id,t.props);let n=ce(e,this.id,this.props);return t?[...n,...k(e,t.id,t.props)]:n}};function ue(t,n){let r=a(n,[`pieces`,`nodes`,`edges`,`topology`,`status`]);for(let[n,i]of[[`pieces`,r.pieces],[`nodes`,r.nodes],[`edges`,r.edges],[`topology`,r.topology],[`status`,r.status]])e(t,!!i,`network.${n} is required`);let i=a(r.pieces,[`geometry`,`sourceFeatureRows`,`sourceFeatureIds`,`sourcePartRows`,`vertexSourceEdges`,`status`]),o=a(r.nodes,[`positions`,`status`]);return e(t,!!i.geometry,`network.pieces.geometry is required`),e(t,!!i.status,`network.pieces.status is required`),e(t,!!o.status,`network.nodes.status is required`),Object.freeze({pieces:Object.freeze({...i,geometry:a(i.geometry,[`kind`,`positions`,`lineOffsets`,`featureOffsets`]),status:a(i.status,[`count`,`requiredCount`,`overflow`,`candidateOverflow`,`vertexCount`,`requiredVertexCount`,`complete`])}),nodes:Object.freeze({...o,status:a(o.status,[`count`,`requiredCount`])}),edges:a(r.edges,[`fromNodes`,`toNodes`,`lengths`]),topology:a(r.topology,[`offsets`,`neighbors`,`weights`,`edgeIds`]),status:a(r.status,[`overflow`,`uncertainCount`])})}var Y=[[.1,.25],[.29,.25],[.49,.25],[.49,.82],[.29,.82],[.1,.82],[.19,.64],[.19,.47],[.62,.19],[.9,.19],[.9,.66],[.62,.66]],X=[[0,1],[2,1],[2,3],[3,4],[4,5],[5,0],[1,4],[4,6],[6,7],[1,0],[0,1],[8,9],[9,10],[10,11],[11,8]],de=G({parameters:ne,caption:`A synthetic noded network with three blocks, a dead end and duplicate edges.`,createInputs({world:e}){let t=Y.map(([t,n])=>[Math.fround(t*e.width),Math.fround(n)]),n=Float32Array.from(X.flatMap(([e,n])=>[...t[e],...t[n]])),r=Float32Array.from(X,([e,n])=>Math.hypot(t[n][0]-t[e][0],t[n][1]-t[e][1])),i=t.map(()=>[]);X.forEach(([e,t],n)=>{i[e].push({neighbor:t,street:n}),i[t].push({neighbor:e,street:n})});let a=[0];for(let e of i)a.push(a[a.length-1]+e.length);return{nodes:t,segments:n,lengths:r,offsets:a,slots:i.flat()}},build(e,{nodes:t,segments:n,lengths:r,offsets:i,slots:a},o){let s=o[`output.sourceFeatureRows.length`],c=o[`output.geometry.positions.length`],l=(t,n)=>e.upload(t,`uint32`,Uint32Array.of(n)).view,u=(t,n)=>e.upload(t,`uint32`,Uint32Array.from(n)).view,d=e.allocate(`parcel-positions`,`float32x2`,c),f=e.allocate(`parcel-polygon-offsets`,`uint32`,s+1),p=e.allocate(`parcel-ring-offsets`,`uint32`,4),m=e.allocate(`parcel-half-edges`,`uint32`,c),h=e.allocate(`parcel-count`,`uint32`,1),g=e.allocate(`parcel-required-count`,`uint32`,1),_=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new le({network:{pieces:{geometry:{kind:`lines`,positions:e.upload(`piece-positions`,`float32x2`,n).view,lineOffsets:u(`piece-offsets`,Array.from({length:X.length+1},(e,t)=>2*t))},sourceFeatureRows:u(`piece-source-rows`,X.map((e,t)=>t)),status:{count:l(`piece-count`,X.length),overflow:l(`piece-overflow`,0),candidateOverflow:l(`piece-candidate-overflow`,0),complete:l(`piece-complete`,1)}},nodes:{positions:e.upload(`node-positions`,`float32x2`,Float32Array.from(t.flat())).view,status:{count:l(`node-count`,t.length)}},edges:{fromNodes:u(`edge-from`,X.map(([e])=>e)),toNodes:u(`edge-to`,X.map(([,e])=>e)),lengths:e.upload(`edge-lengths`,`float32`,r).view},topology:{offsets:u(`csr-offsets`,i),neighbors:u(`csr-neighbors`,a.map(({neighbor:e})=>e)),edgeIds:u(`csr-edge-ids`,a.map(({street:e})=>e)),weights:e.upload(`csr-weights`,`float32`,Float32Array.from(a,({street:e})=>r[e])).view},status:{overflow:l(`network-overflow`,0),uncertainCount:l(`network-uncertain-count`,0)}},output:{geometry:{kind:`polygons`,positions:d.view,featureOffsets:e.allocate(`parcel-feature-offsets`,`uint32`,s+1).view,polygonOffsets:f.view,ringOffsets:p.view},sourceFeatureRows:e.allocate(`parcel-source-rows`,`uint32`,s).view,boundaryHalfEdges:m.view,status:{count:h.view,requiredCount:g.view,overflow:_(`parcel-overflow`),inputIncomplete:_(`parcel-input-incomplete`),candidateOverflow:_(`parcel-candidate-overflow`),invalidCount:_(`parcel-invalid-count`),unresolvedCount:_(`parcel-unresolved-count`),complete:_(`parcel-complete`)}}})),{outputs:{streets:e.upload(`street-context`,`float32x4`,n),parcelPositions:d,polygonOffsets:f,ringOffsets:p,boundaryHalfEdges:m,count:h,requiredCount:g}}},async afterRun({outputs:e,read:t,upload:n}){let r=async e=>{let n=await t(e);return new Uint32Array(n.buffer,n.byteOffset,n.byteLength/4)},[i,a,o,s,[c],[l]]=await Promise.all([t(e.parcelPositions),r(e.polygonOffsets),r(e.ringOffsets),r(e.boundaryHalfEdges),r(e.count),r(e.requiredCount)]),u=new Float32Array(i.buffer,i.byteOffset,i.byteLength/4),d=e=>[u[2*e],u[2*e+1]],f=[],p=[],m=new Float32Array(4*o[a[c]]);for(let e=0;e<c;e++){let t=[];for(let n=a[e];n<a[e+1];n++){let e=o[n],r=o[n+1],i=Array.from({length:r-e},(t,n)=>d(e+n));i.forEach((t,n)=>{m.set([...t,...i[(n+1)%i.length]],4*(e+n))}),t.push(i)}let n=te(t[0],t.slice(1)),r=o[a[e]];f.push(...n.map(e=>r+e));for(let t=0;t<n.length;t+=3)p.push(e)}return{fill:p.length?{positions:n(`display-positions`,`float32x2`,u),indices:n(`display-indices`,`uint32`,Uint32Array.from(f)),owners:n(`display-owners`,`uint32`,Uint32Array.from(p)),values:n(`display-values`,`uint32`,Uint32Array.from({length:c},(e,t)=>t)),triangleCount:p.length}:void 0,outline:m.length?n(`display-boundary`,`float32x4`,m):void 0,boundary:m,halfEdges:s,count:c,requiredCount:l}},interaction:{kind:`probe`,hint:`trace parcel edges`,rest:[.2,.18],resolveAfterRun:!0,resolve(e,{extra:t}){if(!t)return{};let n=`${t.count}/${t.requiredCount} parcels`,r=K(t.boundary,e.x,e.y);if(!r)return{readout:n};let i=4*r.index,a=t.halfEdges[r.index];return{glyphs:[{shape:`arrow`,from:[t.boundary[i],t.boundary[i+1]],to:[t.boundary[i+2],t.boundary[i+3]]}],spotlight:null,readout:`Edge ${a>>>1} ${a&1?`rev.`:`fwd.`} · ${n}`}}},draw:({outputs:e,extra:t,theme:n})=>[{layer:`lines`,segments:e.streets,context:!0,radius:1.5},...t?.fill?[{layer:`polygons`,...t.fill,alpha:.55}]:[],...t?.outline?[{layer:`lines`,segments:t.outline,color:[...n.categories[0],1],radius:1.4}]:[]]});export{de as default};