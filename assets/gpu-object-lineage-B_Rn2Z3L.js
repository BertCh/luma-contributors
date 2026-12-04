import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{i}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as a,N as o,O as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,n as p,s as m,t as h}from"./feature-conflation-types-zt-FtY8P.js";import{t as g}from"./spatial-join-binding-preflight-8KO5o4BF.js";import{t as _}from"./gpu-scan-DYqXBYCv.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{a as y}from"./sorted-segment-sums-CXGMYNg_.js";import{s as b}from"./wgsl-kernel-nodes-fscJqtt3.js";var x=Object.freeze({appear:0,disappear:1,split:2,merge:3,modify:4,move:5}),S=4294967295;function C(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function w(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}var T=`
const NO_ROW: u32 = ${S}u;
const INPUT_INCOMPLETE: u32 = 0u;
const APPROXIMATION: u32 = 1u;
const INVALID_METRICS: u32 = 2u;
${Object.entries(x).map(([e,t])=>`const EVENT_${e.toUpperCase()}: u32 = ${t}u;`).join(`
`)}
`,E=`
fn storeEvents(slot: u32, epoch: u32, eventMask: u32, sourceRow: u32, destinationRow: u32, confidence: f32) {
  eventCounts[eventCountsOffset + slot] = countOneBits(eventMask);
  if (eventMask == 0u) { return; }
  let address = eventRecordsOffset + slot * 4u;
  eventRecords[address] = (epoch << 8u) | eventMask;
  eventRecords[address + 1u] = sourceRow;
  eventRecords[address + 2u] = destinationRow;
  eventRecords[address + 3u] = bitcast<u32>(confidence);
}
`,D=`
const NO_PAIR: u32 = 0u;
const BAD_PAIR: u32 = 1u;
const STRUCTURAL_PAIR: u32 = 2u;
const UNCHANGED_PAIR: u32 = 3u;
const MOVE_PAIR: u32 = 4u;
const MODIFY_PAIR: u32 = 5u;
const DEGREE_WORD: u32 = 0u;
const PREFERRED_WORD: u32 = 1u;
const INHERITED_WORD: u32 = 2u;
const CONFLATION_UNCHANGED: u32 = ${h.unchanged}u;
const CONFLATION_MOVED: u32 = ${h.moved}u;
const CONFLATION_RESHAPED: u32 = ${h.reshaped}u;
const CONFLATION_MAXIMUM_CLASS: u32 = ${h.merged}u;
`,O=`
fn getComponent(node: u32) -> u32 {
  return featureEvidence[featureEvidenceOffset + node * 3u + 1u];
}
fn isStructural(component: u32) -> bool {
  if (component == NO_ROW) { return false; }
  let address = componentCountsOffset + component * 2u;
  return componentCounts[address] > 1u || componentCounts[address + 1u] > 1u;
}
`,k=`GPUObjectLineage`,A=262144,j=262144,M=1048576,N=2*M,P=[`count`,`requiredCount`,`overflow`,`complete`,`invalidCount`,`approximation`,`inputIncomplete`],F=[`count`,`requiredCount`,`overflow`,`complete`,`approximation`],I=[`matchRows`,`componentRows`,`changeClasses`,`validity`],L=[`objectIds`,`observationRows`,`epochs`,`geometryMetrics`,`validity`],R=[`epochs`,`eventTypes`,`sourceObservationRows`,`destinationObservationRows`,`confidence`];function z(e,n,{id:r,epoch:i,transition:a,leftCount:o,rightCount:s,leftOffset:c,rightOffset:l,eventOffset:u,lineageIds:d,state:m,eventCounts:h,eventRecords:g}){let{conflation:_,parameters:v}=a,{status:y}=_,b=_.leftRows.length,x=o+s,S=`epoch-${i}`,k=(e,t)=>n(`${S}-${e}`,t),A=C(`parameters`,v,`f32`),j=w(`state`,m,`atomic<u32>`),M=[w(`eventCounts`,h),w(`eventRecords`,g)],N=(n,i)=>t(e,`${r}-${S}-${n}`,`uint32`,Math.max(1,i)),P=N(`feature-evidence`,x*3),F=N(`component-counts`,o*2),I=N(`feature-work`,x*3),L=N(`pair-evidence`,b*4),R=`
const LEFT_COUNT: u32 = ${o}u;
const RIGHT_COUNT: u32 = ${s}u;
const LEFT_OBSERVATION: u32 = ${c}u;
const RIGHT_OBSERVATION: u32 = ${l}u;
const EVENT_OFFSET: u32 = ${u}u;
const EPOCH: u32 = ${i}u;
`,z=T+D+R;k(`check-input`,{invocationCount:1,bindings:[C(`pairCount`,y.count),C(`requiredPairs`,y.requiredCount),C(`pairOverflow`,y.overflow),C(`inputComplete`,y.complete),C(`inputApproximation`,y.approximation),A,j],declarations:T+p,body:`let count = pairCount[pairCountOffset];
  if (count > ${b}u || requiredPairs[requiredPairsOffset] != count ||
      pairOverflow[pairOverflowOffset] != 0u || inputComplete[inputCompleteOffset] != 1u ||
      !(${f})) {
    atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
  }
  atomicOr(&state[stateOffset + APPROXIMATION], u32(inputApproximation[inputApproximationOffset] != 0u));`}),k(`initialize`,{invocationCount:Math.max(1,x),bindings:[w(`componentCounts`,F),w(`featureWork`,I)],declarations:z,body:`if (index < LEFT_COUNT) {
    componentCounts[componentCountsOffset + index * 2u] = 0u;
    componentCounts[componentCountsOffset + index * 2u + 1u] = 0u;
  }
  if (index < LEFT_COUNT + RIGHT_COUNT) {
    let address = featureWorkOffset + index * 3u;
    featureWork[address + DEGREE_WORD] = 0u;
    featureWork[address + PREFERRED_WORD] = NO_ROW;
    featureWork[address + INHERITED_WORD] = NO_ROW;
  }`});for(let e of[`left`,`right`]){let t=e===`left`,n=t?o:s;if(n===0)continue;let r=_[e];k(`read-${e}-features`,{invocationCount:n,bindings:[C(`matches`,r.matchRows),C(`components`,r.componentRows),C(`classes`,r.changeClasses),C(`validity`,r.validity),w(`featureEvidence`,P),w(`componentCounts`,F,`atomic<u32>`),j],declarations:z,body:`let node = index + ${t?`0u`:`LEFT_COUNT`};
  let address = featureEvidenceOffset + node * 3u;
  let matchRow = matches[matchesOffset + index];
  let component = components[componentsOffset + index];
  let changeClass = classes[classesOffset + index];
  if (validity[validityOffset + index] == 0u ||
      (matchRow != NO_ROW && matchRow >= ${t?`RIGHT_COUNT`:`LEFT_COUNT`}) ||
      (component != NO_ROW && component >= LEFT_COUNT) || changeClass > CONFLATION_MAXIMUM_CLASS) {
    atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
    featureEvidence[address] = NO_ROW;
    featureEvidence[address + 1u] = NO_ROW;
    featureEvidence[address + 2u] = CONFLATION_UNCHANGED;
    return;
  }
  featureEvidence[address] = matchRow;
  featureEvidence[address + 1u] = component;
  featureEvidence[address + 2u] = changeClass;
  if (component != NO_ROW) {
    atomicAdd(&componentCounts[componentCountsOffset + component * 2u + ${+!t}u], 1u);
  }`})}b>0&&(k(`select-pairs`,{invocationCount:b,bindings:[C(`pairCount`,y.count),C(`leftRows`,_.leftRows),C(`rightRows`,_.rightRows),C(`scores`,_.scores),A,C(`featureEvidence`,P),C(`componentCounts`,F),w(`pairEvidence`,L)],declarations:z+p+O+`
fn isUnitIntervalEvidence(bits: u32) -> bool {
  // Nonnegative f32 values are ordered by their bits. Either sign of zero is accepted.
  return bits <= 0x3f800000u || bits == 0x80000000u;
}
`,body:`let address = pairEvidenceOffset + index * 4u;
  pairEvidence[address] = NO_PAIR;
  if (index >= pairCount[pairCountOffset]) { return; }
  let leftRow = leftRows[leftRowsOffset + index];
  let rightRow = rightRows[rightRowsOffset + index];
  if (leftRow >= LEFT_COUNT || rightRow >= RIGHT_COUNT) {
    pairEvidence[address] = BAD_PAIR;
    return;
  }
  // Conflation publishes a unique lexicographically ordered candidate prefix.
  if (index > 0u) {
    let previousLeft = leftRows[leftRowsOffset + index - 1u];
    let previousRight = rightRows[rightRowsOffset + index - 1u];
    if (previousLeft > leftRow || (previousLeft == leftRow && previousRight >= rightRow)) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
  }
  let leftComponent = getComponent(leftRow);
  let rightNode = LEFT_COUNT + rightRow;
  let rightComponent = getComponent(rightNode);
  let scoreAddress = scoresOffset + index * 3u;
  let overlapBits = scores[scoreAddress];
  let similarityBits = scores[scoreAddress + 2u];
  if (!isUnitIntervalEvidence(overlapBits) || !isUnitIntervalEvidence(similarityBits)) {
    pairEvidence[address] = BAD_PAIR;
    return;
  }

  let overlap = bitcast<f32>(overlapBits);
  var pairKind = NO_PAIR;
  var confidenceBits = similarityBits;
  if (isConflationGroupEdge(overlap)) {
    if (leftComponent == NO_ROW || leftComponent != rightComponent) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
    if (isStructural(leftComponent)) {
      pairKind = STRUCTURAL_PAIR;
      confidenceBits = overlapBits;
    }
  }
  let leftAddress = featureEvidenceOffset + leftRow * 3u;
  let rightAddress = featureEvidenceOffset + rightNode * 3u;
  let leftClaims = featureEvidence[leftAddress] == rightRow;
  let rightClaims = featureEvidence[rightAddress] == leftRow;
  if (leftClaims != rightClaims) {
    pairEvidence[address] = BAD_PAIR;
    return;
  }
  if (leftClaims && pairKind != STRUCTURAL_PAIR) {
    // This reciprocal correspondence conflicts with the overlap graph.
    // Withhold the lineage, including the absence claims.
    if (isStructural(leftComponent) || isStructural(rightComponent)) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
    let changeClass = featureEvidence[rightAddress + 2u];
    if (changeClass != featureEvidence[leftAddress + 2u] || changeClass > CONFLATION_RESHAPED) {
      pairEvidence[address] = BAD_PAIR;
      return;
    }
    pairKind = select(
      select(UNCHANGED_PAIR, MOVE_PAIR, changeClass == CONFLATION_MOVED),
      MODIFY_PAIR,
      changeClass == CONFLATION_RESHAPED
    );
  }
  pairEvidence[address] = pairKind;
  pairEvidence[address + 1u] = leftRow;
  pairEvidence[address + 2u] = rightRow;
  pairEvidence[address + 3u] = confidenceBits;`}),k(`count-links`,{invocationCount:b,bindings:[C(`pairEvidence`,L),w(`featureWork`,I,`atomic<u32>`),j],declarations:z,body:`let address = pairEvidenceOffset + index * 4u;
  let pairKind = pairEvidence[address];
  if (pairKind == BAD_PAIR) { atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u); }
  if (pairKind < STRUCTURAL_PAIR) { return; }
  let leftRow = pairEvidence[address + 1u];
  let rightRow = pairEvidence[address + 2u];
  let leftAddress = featureWorkOffset + leftRow * 3u;
  let rightAddress = featureWorkOffset + (LEFT_COUNT + rightRow) * 3u;
  atomicAdd(&featureWork[leftAddress + DEGREE_WORD], 1u);
  atomicAdd(&featureWork[rightAddress + DEGREE_WORD], 1u);
  atomicMin(&featureWork[leftAddress + PREFERRED_WORD], rightRow);`})),o>0&&s>0&&k(`offer-identities`,{invocationCount:o,bindings:[C(`lineageIds`,d),w(`featureWork`,I,`atomic<u32>`)],declarations:z,body:`let leftAddress = featureWorkOffset + index * 3u;
  let successor = atomicLoad(&featureWork[leftAddress + PREFERRED_WORD]);
  if (successor != NO_ROW) {
    let rightAddress = featureWorkOffset + (LEFT_COUNT + successor) * 3u;
    atomicMin(&featureWork[rightAddress + INHERITED_WORD], lineageIds[lineageIdsOffset + LEFT_OBSERVATION + index]);
  }`});for(let e of[`left`,`right`]){let t=e===`left`,n=t?o:s;n!==0&&k(`publish-${e}-features`,{invocationCount:n,bindings:[C(`featureWork`,I),C(`featureEvidence`,P),C(`componentCounts`,F),j,...M,...t?[]:[w(`lineageIds`,d)]],declarations:z+E+O,body:`let node = index + ${t?`0u`:`LEFT_COUNT`};
  let address = featureWorkOffset + node * 3u;
  let isolated = featureWork[address + DEGREE_WORD] == 0u;
  let observation = index + ${t?`LEFT_OBSERVATION`:`RIGHT_OBSERVATION`};
  ${t?``:`let inherited = featureWork[address + INHERITED_WORD];
  lineageIds[lineageIdsOffset + observation] = select(inherited, observation, inherited == NO_ROW);`}
  let hasMatch = featureEvidence[featureEvidenceOffset + node * 3u] != NO_ROW;
  if (isolated && (hasMatch || isStructural(getComponent(node)))) {
    atomicOr(&state[stateOffset + INPUT_INCOMPLETE], 1u);
  }
  let eventMask = select(0u, 1u << EVENT_${t?`DISAPPEAR`:`APPEAR`}, isolated);
  storeEvents(EVENT_OFFSET + node, EPOCH, eventMask,
    ${t?`observation, NO_ROW`:`NO_ROW, observation`}, 1.0);`})}b>0&&k(`pair-events`,{invocationCount:b,bindings:[C(`pairEvidence`,L),C(`featureWork`,I),...M],declarations:z+E,body:`let slot = EVENT_OFFSET + LEFT_COUNT + RIGHT_COUNT + index;
  let address = pairEvidenceOffset + index * 4u;
  let pairKind = pairEvidence[address];
  if (pairKind < STRUCTURAL_PAIR || pairKind == UNCHANGED_PAIR) {
    eventCounts[eventCountsOffset + slot] = 0u;
    return;
  }
  let leftRow = pairEvidence[address + 1u];
  let rightRow = pairEvidence[address + 2u];
  var eventMask = 0u;
  if (pairKind == STRUCTURAL_PAIR) {
    let outgoing = featureWork[featureWorkOffset + leftRow * 3u + DEGREE_WORD];
    let incoming = featureWork[featureWorkOffset + (LEFT_COUNT + rightRow) * 3u + DEGREE_WORD];
    eventMask = select(0u, 1u << EVENT_SPLIT, outgoing > 1u) |
      select(0u, 1u << EVENT_MERGE, incoming > 1u);
  } else {
    eventMask = 1u << select(EVENT_MODIFY, EVENT_MOVE, pairKind == MOVE_PAIR);
  }
  storeEvents(slot, EPOCH, eventMask, LEFT_OBSERVATION + leftRow, RIGHT_OBSERVATION + rightRow,
    bitcast<f32>(pairEvidence[address + 3u]));`})}function B(e,n){let{id:r,props:i,observationCount:a,observationOffsets:o,eventSlotCount:s}=n,{output:c}=i,l=[],u=(t,n)=>{l.push(b(e,{id:`${r}-${t}`,operation:k,variant:t,...n}))},d=(n,i)=>t(e,`${r}-${n}`,`uint32`,Math.max(1,i)),f=d(`state`,3),p=d(`event-counts`,s),m=d(`event-records`,s*4),h=d(`event-prefixes`,s),g=d(`lineage-ids`,a),x=d(`observations`,a),S=d(`observation-records`,a*4);u(`initialize`,{bindings:[w(`state`,f),w(`eventPrefixes`,h)],invocationCount:3,body:`state[stateOffset + index] = 0u;
  if (index == 0u) { eventPrefixes[eventPrefixesOffset] = 0u; }`});let D=o[1];D>0&&u(`initial-observations`,{bindings:[w(`lineageIds`,g),w(`eventCounts`,p),w(`eventRecords`,m)],invocationCount:D,declarations:T+E,body:`lineageIds[lineageIdsOffset + index] = index;
  storeEvents(index, 0u, 1u << EVENT_APPEAR, NO_ROW, index, 1.0);`});for(let[e,{areas:t,lengths:n}]of i.epochs.entries())t.length!==0&&u(`epoch-${e}-read-metrics`,{bindings:[C(`areas`,t),C(`lengths`,n),w(`observations`,S),w(`observationRows`,x),w(`state`,f,`atomic<u32>`)],invocationCount:t.length,declarations:T+`
fn isFiniteNonnegativeMetric(bits: u32) -> bool {
  // Accept both zeros and preserve the sign of a negative subnormal for validation.
  return bits < 0x7f800000u || bits == 0x80000000u;
}
`,body:`let observation = ${o[e]}u + index;
  let areaBits = areas[areasOffset + index];
  let perimeterBits = lengths[lengthsOffset + index];
  let measuresValid = isFiniteNonnegativeMetric(areaBits) && isFiniteNonnegativeMetric(perimeterBits);
  if (!measuresValid) { atomicAdd(&state[stateOffset + INVALID_METRICS], 1u); }
  let address = observationsOffset + observation * 4u;
  observations[address] = ${e}u;
  observations[address + 1u] = u32(measuresValid);
  observations[address + 2u] = areaBits;
  observations[address + 3u] = perimeterBits;
  observationRows[observationRowsOffset + observation] = observation;`});let O=D;for(let[t,n]of i.transitions.entries()){let i=t+1,a=o[t],s=o[i],c=s-a,l=o[i+1]-s;z(e,u,{id:r,epoch:i,transition:n,leftCount:c,rightCount:l,leftOffset:a,rightOffset:s,eventOffset:O,lineageIds:g,state:f,eventCounts:p,eventRecords:m}),O+=c+l+n.conflation.leftRows.length}if(a>0){let t=d(`sorted-ids`,a),n=d(`sorted-rows`,a);l.push(...new v({id:`${r}-history-sort`,keys:g,values:x,outputKeys:t,outputValues:n,keyBits:y(a-1)}).getCommandNodes(e)),u(`publish-object-ids`,{bindings:[C(`lineageIds`,g),C(`state`,f),w(`objectIds`,c.objectIds)],invocationCount:a,declarations:T,body:`let certified = state[stateOffset + INPUT_INCOMPLETE] == 0u;
  objectIds[objectIdsOffset + index] = select(NO_ROW, lineageIds[lineageIdsOffset + index], certified);`});let i=[C(`sortedRows`,n),C(`observations`,S),C(`state`,f)],o=`let certified = state[stateOffset + INPUT_INCOMPLETE] == 0u;
  let observation = select(index, sortedRows[sortedRowsOffset + index], certified);
  let address = observationsOffset + observation * 4u;`;u(`publish-history-keys`,{bindings:[...i,C(`sortedIds`,t),w(`objectIds`,c.history.objectIds),w(`observedRows`,c.history.observationRows),w(`epochs`,c.history.epochs)],invocationCount:a,declarations:T,body:`${o}
  objectIds[objectIdsOffset + index] = select(NO_ROW, sortedIds[sortedIdsOffset + index], certified);
  observedRows[observedRowsOffset + index] = observation;
  epochs[epochsOffset + index] = observations[address];`}),u(`publish-history-metrics`,{bindings:[...i,w(`metrics`,c.history.geometryMetrics),w(`validity`,c.history.validity)],invocationCount:a,declarations:T,body:`${o}
  let usable = certified && observations[address + 1u] != 0u;
  let nanBits = 0x7fc00000u;
  metrics[metricsOffset + index * 2u] = select(nanBits, observations[address + 2u], usable);
  metrics[metricsOffset + index * 2u + 1u] = select(nanBits, observations[address + 3u], usable);
  validity[validityOffset + index] = u32(usable);`})}let A=c.events.epochs.length;s>0&&l.push(...new _({id:`${r}-event-scan`,input:p,output:h,mode:`inclusive`}).getCommandNodes(e)),s>0&&A>0&&u(`publish-events`,{bindings:[C(`prefixes`,h),C(`eventRecords`,m),C(`state`,f),w(`epochs`,c.events.epochs),w(`eventTypes`,c.events.eventTypes),w(`sourceRows`,c.events.sourceObservationRows),w(`destinationRows`,c.events.destinationObservationRows),w(`confidence`,c.events.confidence,`f32`)],invocationCount:s,declarations:T+`
fn publish(row: u32, address: u32, eventType: u32) {
  if (row >= ${A}u) { return; }
  epochs[epochsOffset + row] = eventRecords[address] >> 8u;
  eventTypes[eventTypesOffset + row] = eventType;
  sourceRows[sourceRowsOffset + row] = eventRecords[address + 1u];
  destinationRows[destinationRowsOffset + row] = eventRecords[address + 2u];
  confidence[confidenceOffset + row] = bitcast<f32>(eventRecords[address + 3u]);
}
`,body:`if (state[stateOffset + INPUT_INCOMPLETE] != 0u) { return; }
  var start = 0u;
  if (index > 0u) { start = prefixes[prefixesOffset + index - 1u]; }
  let end = prefixes[prefixesOffset + index];
  if (start == end || start >= ${A}u) { return; }
  let address = eventRecordsOffset + index * 4u;
  let eventMask = eventRecords[address] & 0xffu;
  publish(start, address, firstTrailingBit(eventMask));
  if (end - start == 2u) { publish(start + 1u, address, EVENT_MERGE); }`});let{status:j}=c,M=[C(`prefixes`,h),C(`state`,f)],N=`let incomplete = state[stateOffset + INPUT_INCOMPLETE];
  let required = select(prefixes[prefixesOffset + ${Math.max(1,s)-1}u], 0u, incomplete != 0u);
  let overflow = u32(required > ${A}u);`;return u(`publish-counts`,{bindings:[...M,w(`outCount`,j.count),w(`outRequiredCount`,j.requiredCount),w(`outOverflow`,j.overflow)],invocationCount:1,declarations:T,body:`${N}
  outCount[outCountOffset] = min(required, ${A}u);
  outRequiredCount[outRequiredCountOffset] = required;
  outOverflow[outOverflowOffset] = overflow;`}),u(`publish-diagnostics`,{bindings:[...M,w(`outInvalidCount`,j.invalidCount),w(`outApproximation`,j.approximation),w(`outInputIncomplete`,j.inputIncomplete),w(`outComplete`,j.complete)],invocationCount:1,declarations:T,body:`${N}
  let invalidCount = state[stateOffset + INVALID_METRICS];
  outInvalidCount[outInvalidCountOffset] = invalidCount;
  outApproximation[outApproximationOffset] = state[stateOffset + APPROXIMATION];
  outInputIncomplete[outInputIncompleteOffset] = incomplete;
  outComplete[outCompleteOffset] = u32(incomplete == 0u && invalidCount == 0u && overflow == 0u);`}),l}function V(t,n,r){e(t,typeof r==`object`&&!!r&&!Array.isArray(r),`${n} must be a record`)}function H(e,t,r){V(e,t,r);let{conflation:i,parameters:a}=n(r,[`conflation`,`parameters`]),o=`${t}.conflation`;V(e,o,i);let s=n(i,[`leftRows`,`rightRows`,`scores`,`left`,`right`,`status`]);return V(e,`${o}.left`,s.left),V(e,`${o}.right`,s.right),V(e,`${o}.status`,s.status),Object.freeze({parameters:a,conflation:Object.freeze({...s,left:n(s.left,I),right:n(s.right,I),status:n(s.status,F)})})}function U(e){let t=[];for(let[n,{areas:r,lengths:i}]of e.epochs.entries())t.push([`epochs[${n}].areas`,r],[`epochs[${n}].lengths`,i]);for(let[n,{conflation:r,parameters:i}]of e.transitions.entries()){let e=`transitions[${n}]`;t.push([`${e}.parameters`,i]);for(let n of[`leftRows`,`rightRows`,`scores`])t.push([`${e}.conflation.${n}`,r[n]]);for(let n of[`left`,`right`])for(let i of I)t.push([`${e}.conflation.${n}.${i}`,r[n][i]]);for(let n of F)t.push([`${e}.conflation.status.${n}`,r.status[n]])}return Object.fromEntries(t)}function W(e){return{"output.objectIds":e.objectIds,...Object.fromEntries(L.map(t=>[`output.history.${t}`,e.history[t]])),...Object.fromEntries(R.map(t=>[`output.events.${t}`,e.events[t]])),...Object.fromEntries(P.map(t=>[`output.status.${t}`,e.status[t]]))}}function G(e,t,n,r,i){l(n,[r],{id:e,contributor:k},t),i!==void 0&&o(e,t,n,i)}function K(e,t,n,r,i){let a=`transitions[${n}]`,{conflation:o,parameters:c}=t;G(e,`${a}.parameters`,c,`float32`,m),G(e,`${a}.conflation.leftRows`,o.leftRows,`uint32`);let l=o.leftRows.length;s(e,`${a}.conflation.leftRows.length`,l,j),G(e,`${a}.conflation.rightRows`,o.rightRows,`uint32`,l),G(e,`${a}.conflation.scores`,o.scores,`float32x3`,l);for(let t of[`left`,`right`])for(let n of I)G(e,`${a}.conflation.${t}.${n}`,o[t][n],`uint32`,t===`left`?r:i);for(let t of F)G(e,`${a}.conflation.status.${t}`,o.status[t],`uint32`,1)}function q(e,t,n){G(e,`output.objectIds`,t.objectIds,`uint32`,n);for(let r of L)G(e,`output.history.${r}`,t.history[r],r===`geometryMetrics`?`float32x2`:`uint32`,n);G(e,`output.events.epochs`,t.events.epochs,`uint32`);let r=t.events.epochs.length;c(e,`output.events.epochs.length`,r,0,N);for(let n of R)G(e,`output.events.${n}`,t.events[n],n===`confidence`?`float32`:`uint32`,r);for(let n of P)G(e,`output.status.${n}`,t.status[n],`uint32`,1)}var J=class{id;props;observationCount;observationOffsets;eventSlotCount;estimatedCommandNodeCount;constructor(t){V(k,`props`,t);let a=n(t,[`id`,`epochs`,`transitions`,`output`]),o=a.id??`GPUObjectLineage`;this.id=o,e(o,Array.isArray(a.epochs),`epochs must be an array of epoch records`),e(o,Array.isArray(a.transitions),`transitions must be an array of transition records`);let l=a.epochs.slice(),f=a.transitions.slice(),p=l.length;c(o,`epochs.length`,p,1,64),c(o,`transitions.length`,f.length,p-1,p-1),V(o,`output`,a.output);let m=n(a.output,[`objectIds`,`history`,`events`,`status`]);V(o,`output.history`,m.history),V(o,`output.events`,m.events),V(o,`output.status`,m.status);let h=Object.freeze({...m,history:n(m.history,L),events:n(m.events,R),status:r(o,m.status,P)}),g=Object.freeze(Array.from(l,(e,t)=>(V(o,`epochs[${t}]`,e),n(e,[`areas`,`lengths`])))),_=Object.freeze(Array.from(f,(e,t)=>H(o,`transitions[${t}]`,e)));this.props=Object.freeze({...a,epochs:g,transitions:_,output:h});let v=[0];for(let[e,{areas:t,lengths:n}]of g.entries())G(o,`epochs[${e}].areas`,t,`float32`),G(o,`epochs[${e}].lengths`,n,`float32`,t.length),v.push(v[e]+t.length);this.observationCount=v[p],this.observationOffsets=Object.freeze(v),s(o,`epochs total observation count`,this.observationCount,A);let y=g[0].areas.length;for(let[e,t]of _.entries()){let n=g[e].areas.length,r=g[e+1].areas.length;K(o,t,e,n,r),y+=n+r+t.conflation.leftRows.length}this.eventSlotCount=y,s(o,`transitions total event slot count`,y,M),this.estimatedCommandNodeCount=160+p+_.length*10,u(o,this.estimatedCommandNodeCount),q(o,h,this.observationCount);let b=W(h);d(o,b,U(this.props)),i(o,b,{strictAlignedBindings:!0})}getCommandNodes(e){let{id:t,props:n,observationCount:r,eventSlotCount:i}=this,o={...U(n),...W(n.output)};return a(t,e,Object.values(o)),s(t,`storage bindings per pass`,8,e.device.limits.maxStorageBuffersPerShaderStage),i>0&&s(t,`sort and scan workgroup size`,256,Math.min(e.device.limits.maxComputeWorkgroupSizeX,e.device.limits.maxComputeInvocationsPerWorkgroup)),g(e,t,o,{"observation metrics and metadata":r*16,"transition feature evidence":r*16,"event records":i*16}),B(e,this)}};export{S as a,w as i,A as n,C as r,J as t};