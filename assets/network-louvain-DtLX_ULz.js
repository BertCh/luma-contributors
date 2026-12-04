import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t,t as n}from"./network-optimization-bindings-BSRseo5d.js";import{d as r,h as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,D as o,F as s,_ as c,j as l,v as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as d}from"./network-louvain-dispatch-osBi_K6a.js";import{t as f}from"./gpu-sort-DJW-ayr2.js";import{t as ee}from"./gpu-scan-DYqXBYCv.js";import{t as te}from"./gpu-gather-B0Pk5qPs.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{n as m,t as h}from"./network-topology-D81-sX4w.js";import{o as g,s as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as ne,n as re,o as v}from"./sorted-segment-sums-CXGMYNg_.js";import{t as ie}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as y}from"./sorted-segment-offsets-CEdZBaHs.js";import{t as b}from"./binary-search-wgsl-KqEjkes6.js";import{p as x,r as ae}from"./wgsl-common-BKrfDSni.js";import{t as S}from"./permutation-random-DeOcgHca.js";import{t as C}from"./philox-random-CF1QEW4n.js";import{n as oe}from"./define-run-CmSjKmXo.js";import{n as w,r as T,t as E}from"./commute-flows-CmHJas7f.js";import{l as D,s as se,u as O}from"./pointer-overlay-BrluZLp7.js";import{n as ce}from"./graphs-BC0FeBBI.js";import{zu as k}from"./entry-preview-BpX85BBF.js";function le(e,t,r){let o=[[`weights`,r.weights],[`parameters`,r.parameters],[`topology.offsets`,r.topology?.offsets],[`topology.neighbors`,r.topology?.neighbors],[`topology.weights`,r.topology?.weights],[`topology.nodePositions`,r.topology?.nodePositions],[`output.communities`,r.output.communities],[`output.objectiveTrace`,r.output.objectiveTrace],[`output.summary`,r.output.summary],...Object.entries(r.output.status??{}).map(([e,t])=>[`output.status.${e}`,t])];for(let[n,r]of o)r&&a(e.device,t,n,i(r).size,`reduce the view length or its prefix within the aligned binding`);n(e,t,Object.fromEntries(o))}var ue=65535,de=1073741823,fe=1073741823,A=32,j=64,pe=2049,me=10,M=352,he=320,N=208,P=65536,F=`GPUNetworkLouvain`;function I(e){return M+(e.maximumLevels??8)*((e.maximumIterations??16)*he+N)+1}function L(n,r,i){c(n,`nodeCount`,r.nodeCount,1,de);let a=m(n,r.topology,{weights:!0});c(n,`topology.neighbors.length`,a.edgeCount,0,fe),e(n,a.nodeCount===r.nodeCount,`topology.offsets must hold nodeCount + 1 rows`),c(n,`maximumLevels`,r.maximumLevels??8,1,A),c(n,`maximumIterations`,r.maximumIterations??16,1,j),c(n,`seed`,r.seed??0,0,4294967295),u(n,i,P);for(let[t,i,a,o]of[[`parameters`,r.parameters,`float32`,2],[`output.communities`,r.output.communities,`uint32`,r.nodeCount],[`output.objectiveTrace`,r.output.objectiveTrace,`float32`,1+(r.maximumLevels??8)*(r.maximumIterations??16)],[`output.summary`,r.output.summary,`uint32`,4]])l(i,[a],n),e(n,i.length===o,`${t} must hold ${o} rows`);t(n,K(r.output),[...h(r.topology),r.parameters])}function R(e,t,n,i=`two-word`){let s=n.nodeCount,l=i===`packed-reference`;l&&c(t,`packed-reference nodeCount`,s,1,ue);let u=n.topology.neighbors.length,m=Math.max(2*u,1);a(e.device,t,`sparse edge scratch`,Math.max(m*2,m+1)*4,`reduce topology edge capacity`),a(e.device,t,`sparse node scratch`,Math.max(s*4,s+1)*4,`reduce nodeCount`),le(e,t,n);for(let[r,i]of[[`sparse radix histograms`,16*Math.ceil(Math.max(s,m)/256)*4],[`sparse runtime state`,40],[`sparse round budget`,(n.maximumIterations??16)*4],[`sparse level budget`,(n.maximumLevels??8)*4],[`sparse dispatch gate allowance`,he*3*4]])a(e.device,t,r,i,`reduce the schedule or graph shape`);o(t,e,[...h(n.topology),n.parameters,...K(n.output)]);let S=[],C=(n,i)=>r(e,`${t}-${n}`,`uint32`,i),oe=new Set,w=n=>{let i=r(e,`${t}-${n}`,l?`uint32`:`uint32x2`,m);return oe.add(i),i},T=(n,i)=>r(e,`${t}-${n}`,`float32`,i),E=(e,t)=>({name:e,view:t,type:t.format===`float32`?`f32`:`u32`,access:`read`}),D=(e,t,n=!1)=>({name:e,view:t,type:n?`atomic<u32>`:t.format===`float32`?`f32`:`u32`,access:`read_write`}),se=`const NODE_COUNT: u32 = ${s}u;\nconst RECORD_COUNT: u32 = ${m}u;\nconst NONE: u32 = 0xffffffffu;\nconst NO_PAIR: vec2<u32> = vec2<u32>(NODE_COUNT);\n${x}`,O=(n,r,i,a,o=``)=>_(e,{id:`${t}-${n}`,operation:F,invocationCount:r,bindings:i,declarations:`${se}\n${i.filter(e=>oe.has(e.view)).map(e=>{let t=e.name,n=t.charAt(0).toUpperCase()+t.slice(1);return`fn get${n}Pair(position: u32) -> vec2<u32> {
  ${l?`let packedKey = ${t}[${t}Offset + position];
  if (packedKey == NONE) { return NO_PAIR; }
  return vec2<u32>(packedKey / NODE_COUNT, packedKey % NODE_COUNT);`:`return vec2<u32>(${t}[${t}Offset + 2u * position + 1u], ${t}[${t}Offset + 2u * position]);`}
}
${e.access===`read_write`?`fn set${n}Pair(position: u32, key: vec2<u32>) {
  ${l?`${t}[${t}Offset + position] = select(key.x * NODE_COUNT + key.y, NONE, key.x == NODE_COUNT);`:`${t}[${t}Offset + 2u * position] = key.y;
  ${t}[${t}Offset + 2u * position + 1u] = key.x;`}
}`:``}`}).join(`
`)}\n${o}`,body:a}),ce=l?`${b(`pairKeys`,`u32`,`PackedPairKeys`)}
fn lowerBoundPairKeys(first: u32, last: u32, key: vec2<u32>) -> u32 {
  return lowerBoundPackedPairKeys(first, last, key.x * NODE_COUNT + key.y);
}`:b(`pairKeys`,`u64`),k=C(`state`,me),de=C(`round-budget`,n.maximumIterations??16),fe=C(`level-budget`,n.maximumLevels??8),A=(n,r,i)=>{let a=g(e,{id:`${t}-${n}-dispatch`,operation:F,shapes:r.map(e=>[(e.workload?.maximumWorkgroupCount??1)*2,2])});S.push(O(`${n}-gate`,1,[E(`state`,k),a.binding],`if (${i}) { ${a.armWGSL} } else { ${a.disarmWGSL} }`)),r.forEach((e,n)=>{if(e.type!==`compute`)throw Error(`${t} sparse stage requires compute nodes`);if(!e.workload?.maximumWorkgroupCount){S.push(d(e,k,i));return}let r=a.getGate(n);S.push({...e,condition:r.condition,resources:[...e.resources??[],...r.extraResources]})})},j=(n,r,i)=>new p({id:`${t}-${n}`,input:r,output:i,operation:`sum`}).getCommandNodes(e),M=C(`labels`,s),N=C(`groups`,s),P=T(`degree-out`,s),I=T(`degree-in`,s),L=T(`totals-out`,s),R=T(`totals-in`,s),z=w(`edge-keys`),B=T(`edge-weights`,m),V=C(`source-keys`,Math.max(u,1)),H=C(`destination-keys`,Math.max(u,1)),U=T(`raw-weights`,Math.max(u,1)),W=C(`invalid`,Math.max(s+1,u,1)),G=C(`invalid-count`,1),q=T(`total`,1),J=C(`changed`,s),Y=C(`any-changed`,1),X=C(`proposals`,s),Z=C(`reservations`,s),ge=C(`accepted`,s),Q=w(`proposal-keys`),$=T(`proposal-weights`,m),_e=n=>v(e,{id:`${t}-${n}`,operation:F,segmentCount:s,segmentKeys:M,reductions:[{name:`out`,contributions:P,output:L},{name:`in`,contributions:I,output:R}]}),ve=(e,t)=>{let r=T(`${e}-internal`,m),i=T(`${e}-penalty`,s),a=T(`${e}-internal-total`,1),o=T(`${e}-penalty-total`,1);return[O(`${e}-internal`,m,[E(`edgeKeys`,z),E(`edgeWeights`,B),E(`labels`,M),D(`internal`,r)],`let key = getEdgeKeysPair(index);
var value = 0.0;
if (key.x != NODE_COUNT && labels[labelsOffset + key.x] == labels[labelsOffset + key.y]) { value = 0.5 * edgeWeights[edgeWeightsOffset + index]; }
internal[internalOffset + index] = value;`),O(`${e}-penalty`,s,[E(`totalsOut`,L),E(`totalsIn`,R),E(`parameters`,n.parameters),D(`penalty`,i)],`penalty[penaltyOffset + index] = parameters[parametersOffset] * totalsOut[totalsOutOffset + index] * totalsIn[totalsInOffset + index];`),...j(`${e}-internal-total`,r,a),...j(`${e}-penalty-total`,i,o),O(`${e}-trace`,1,[E(`internalTotal`,a),E(`penaltyTotal`,o),D(`state`,k),D(`trace`,n.output.objectiveTrace)],`let value = internalTotal[internalTotalOffset] - penaltyTotal[penaltyTotalOffset];
if (!isFiniteValue(value)) { state[stateOffset] = 0u; state[stateOffset + 4u] = 0u; return; }
trace[traceOffset + ${t?`0u`:`state[stateOffset + 7u] + 1u`}] = value;`)]},ye=(n,r,i)=>{let a=C(`${n}-order`,m),o=w(`${n}-sorted-keys`),c=C(`${n}-primary-keys`,m),u=C(`${n}-secondary-keys`,m),d=T(`${n}-sorted-weights`,m),p=C(`${n}-flags`,m),h=C(`${n}-ranks`,m),g=C(`${n}-offsets`,m+1),_=w(`${n}-pair-keys`),v=T(`${n}-pair-weights`,m),y=C(`${n}-sorted-order`,m),b=[],x=y;if(l)b.push(...new f({id:`${t}-${n}-sort`,keys:r,values:a,outputKeys:o,outputValues:y,algorithm:`radix`}).getCommandNodes(e));else{let i=ie(e,{id:`${t}-${n}-sort`,operation:F,indices:a,indicesAreIdentity:!0,algorithm:`radix`,keys:[{view:c,keyBits:ne(s)},{view:u,keyBits:ne(s)}]});b.push(...i.nodes,...new te({id:`${t}-${n}-gather-keys`,source:r,indices:i.sortedIndices,output:o}).getCommandNodes(e)),x=i.sortedIndices}return{commands:[O(`${n}-order`,m,[E(`keys`,r),D(`order`,a),D(`primaryKeys`,c),D(`secondaryKeys`,u)],`let key = getKeysPair(index);
order[orderOffset + index] = index;
primaryKeys[primaryKeysOffset + index] = key.x;
secondaryKeys[secondaryKeysOffset + index] = key.y;`),...b,...new te({id:`${t}-${n}-gather`,source:i,indices:x,output:d}).getCommandNodes(e),O(`${n}-flags`,m,[E(`sortedKeys`,o),D(`flags`,p),D(`offsets`,g),D(`pairKeys`,_)],`var starts = index == 0u;
if (index > 0u) { starts = any(getSortedKeysPair(index) != getSortedKeysPair(index - 1u)); }
flags[flagsOffset + index] = select(0u, 1u, starts);
offsets[offsetsOffset + index] = RECORD_COUNT;
if (index == 0u) { offsets[offsetsOffset + RECORD_COUNT] = RECORD_COUNT; }
setPairKeysPair(index, NO_PAIR);`),...new ee({id:`${t}-${n}-scan`,input:p,output:h,mode:`inclusive`}).getCommandNodes(e),O(`${n}-segments`,m,[E(`sortedKeys`,o),E(`flags`,p),E(`ranks`,h),D(`offsets`,g),D(`pairKeys`,_)],`if (flags[flagsOffset + index] != 0u) {
let segment = ranks[ranksOffset + index] - 1u;
offsets[offsetsOffset + segment] = index;
setPairKeysPair(segment, getSortedKeysPair(index));
}`),re(e,{id:`${t}-${n}-sum`,operation:F,segmentCount:m,input:d,segmentOffsets:g,output:v})],pairKeys:_,pairWeights:v}};S.push(O(`initialize-state`,pe,[D(`state`,k),D(`trace`,n.output.objectiveTrace)],`if (index < arrayLength(&state) - stateOffset) { state[stateOffset + index] = 0u; }
if (index < arrayLength(&trace) - traceOffset) { trace[traceOffset + index] = getNaN(); }`,ae)),S.push(O(`validate-offsets`,W.length,[E(`offsets`,n.topology.offsets),D(`invalid`,W)],`var failed = false;
if (index <= NODE_COUNT) {
let offset = offsets[offsetsOffset + index];
failed = offset > ${u}u || (index == 0u && offset != 0u);
if (index < NODE_COUNT) { failed = failed || offset > offsets[offsetsOffset + index + 1u]; }
}
invalid[invalidOffset + index] = select(0u, 1u, failed);`)),S.push(...new p({id:`${t}-invalid-offset-count`,input:W,output:G,operation:`sum`}).getCommandNodes(e)),S.push(O(`prepare-arcs`,U.length,[E(`offsets`,n.topology.offsets),E(`neighbors`,n.topology.neighbors),E(`weights`,n.topology.weights),E(`invalidCount`,G),D(`sourceKeys`,V),D(`targetKeys`,H),D(`rawWeights`,U),D(`invalid`,W)],`sourceKeys[sourceKeysOffset + index] = NODE_COUNT;
targetKeys[targetKeysOffset + index] = NODE_COUNT;
rawWeights[rawWeightsOffset + index] = 0.0;
invalid[invalidOffset + index] = 0u;
if (invalidCount[invalidCountOffset] != 0u || index >= ${u}u || index >= offsets[offsetsOffset + NODE_COUNT]) { return; }
let destination = neighbors[neighborsOffset + index];
if (destination >= NODE_COUNT) { return; }
let weight = weights[weightsOffset + index];
if (!isFiniteValue(weight) || weight < 0.0) { invalid[invalidOffset + index] = 1u; return; }
sourceKeys[sourceKeysOffset + index] = upperBoundOffsets(0u, NODE_COUNT + 1u, index) - 1u;
targetKeys[targetKeysOffset + index] = destination;
rawWeights[rawWeightsOffset + index] = weight;`,b(`offsets`)));let be=C(`invalid-weight-count`,1);S.push(...new p({id:`${t}-invalid-weight-count`,input:W,output:be,operation:`sum`}).getCommandNodes(e)),S.push(...j(`total-weight`,U,q));for(let[n,r,i]of[[`out`,V,P],[`in`,H,I]])S.push(...v(e,{id:`${t}-initial-${n}`,operation:F,segmentCount:s,segmentKeys:r,sumContributions:U,sums:i}));S.push(O(`initialize-vertices`,s,[D(`degreeOut`,P),D(`degreeIn`,I),E(`total`,q),D(`labels`,M),D(`groups`,N),D(`communities`,n.output.communities),D(`totalsOut`,L),D(`totalsIn`,R)],`let mass = total[totalOffset];
var outgoing = 0.0; var incoming = 0.0;
if (mass > 0.0 && isFiniteValue(mass)) { outgoing = degreeOut[degreeOutOffset + index] / mass; incoming = degreeIn[degreeInOffset + index] / mass; }
degreeOut[degreeOutOffset + index] = outgoing; degreeIn[degreeInOffset + index] = incoming;
totalsOut[totalsOutOffset + index] = outgoing; totalsIn[totalsInOffset + index] = incoming;
labels[labelsOffset + index] = index; groups[groupsOffset + index] = index; communities[communitiesOffset + index] = index;`)),S.push(O(`initialize-edges`,m,[E(`sourceKeys`,V),E(`targetKeys`,H),E(`rawWeights`,U),E(`total`,q),D(`edgeKeys`,z),D(`edgeWeights`,B)],`setEdgeKeysPair(index, NO_PAIR); edgeWeights[edgeWeightsOffset + index] = 0.0;
let slot = index / 2u;
if (slot >= ${u}u) { return; }
let source = sourceKeys[sourceKeysOffset + slot]; let destination = targetKeys[targetKeysOffset + slot];
let mass = total[totalOffset];
if (rawWeights[rawWeightsOffset + slot] == 0.0 || source >= NODE_COUNT || destination >= NODE_COUNT || !(mass > 0.0) || !isFiniteValue(mass)) { return; }
var first = source; var second = destination;
if (index % 2u == 1u) { first = destination; second = source; }
setEdgeKeysPair(index, vec2<u32>(first, second));
edgeWeights[edgeWeightsOffset + index] = rawWeights[rawWeightsOffset + slot] / mass;`));let xe=C(`symmetry-invalid-count`,1);if(n.directed)S.push(O(`symmetry-skip`,1,[D(`symmetryInvalidCount`,xe)],`symmetryInvalidCount[symmetryInvalidCountOffset] = 0u;`));else{S.push(O(`symmetry-keys`,m,[E(`sourceKeys`,V),E(`targetKeys`,H),E(`rawWeights`,U),D(`proposalKeys`,Q),D(`proposalWeights`,$)],`setProposalKeysPair(index, NO_PAIR); proposalWeights[proposalWeightsOffset + index] = 0.0;
if (index >= ${u}u) { return; }
let source = sourceKeys[sourceKeysOffset + index]; let destination = targetKeys[targetKeysOffset + index];
if (source >= NODE_COUNT || destination >= NODE_COUNT) { return; }
setProposalKeysPair(index, vec2<u32>(source, destination));
proposalWeights[proposalWeightsOffset + index] = rawWeights[rawWeightsOffset + index];`));let n=ye(`symmetry`,Q,$),r=C(`symmetry-invalid`,m);S.push(...n.commands,O(`symmetry-validate`,m,[E(`pairKeys`,n.pairKeys),E(`pairWeights`,n.pairWeights),D(`failures`,r)],`failures[failuresOffset + index] = 0u;
let key = getPairKeysPair(index); if (key.x == NODE_COUNT) { return; }
let reverseKey = key.yx;
let position = lowerBoundPairKeys(0u, RECORD_COUNT, reverseKey);
var reverseWeight = 0.0;
if (position < RECORD_COUNT && all(getPairKeysPair(position) == reverseKey)) { reverseWeight = pairWeights[pairWeightsOffset + position]; }
let weight = pairWeights[pairWeightsOffset + index];
if (abs(weight - reverseWeight) > 0.000001 * max(abs(weight), abs(reverseWeight))) { failures[failuresOffset + index] = 1u; }`,ce),...new p({id:`${t}-symmetry-invalid-count`,input:r,output:xe,operation:`sum`}).getCommandNodes(e))}S.push(O(`initialize-control`,1,[D(`state`,k),E(`parameters`,n.parameters),E(`invalidCount`,G),E(`invalidWeights`,be),E(`symmetryInvalidCount`,xe),E(`total`,q)],`let resolution = parameters[parametersOffset]; let tolerance = parameters[parametersOffset + 1u];
let valid = symmetryInvalidCount[symmetryInvalidCountOffset] == 0u && invalidCount[invalidCountOffset] == 0u && invalidWeights[invalidWeightsOffset] == 0u && isFiniteValue(total[totalOffset]) && isFiniteValue(resolution) && resolution >= 0.0 && isFiniteValue(tolerance) && tolerance >= 0.0;
state[stateOffset + 4u] = select(0u, 1u, valid);
state[stateOffset] = select(0u, 1u, valid && total[totalOffset] > 0.0);
state[stateOffset + 1u] = 1u;
state[stateOffset + 5u] = select(0u, 1u, valid && total[totalOffset] == 0.0);`)),A(`initial-objective`,ve(`initial`,!0),`state[stateOffset + 4u] != 0u`);let Se=n.maximumLevels??8,Ce=n.maximumIterations??16;for(let r=0;r<Se;r++){for(let i=0;i<Ce;i++){let a=`level-${r}-round-${i}`,o=[O(`${a}-reset`,s,[D(`proposals`,X),D(`reservations`,Z)],`proposals[proposalsOffset + index] = NONE; reservations[reservationsOffset + index] = NONE;`),O(`${a}-neighbor-communities`,m,[E(`edgeKeys`,z),E(`edgeWeights`,B),E(`labels`,M),D(`proposalKeys`,Q),D(`proposalWeights`,$)],`let key = getEdgeKeysPair(index);
setProposalKeysPair(index, NO_PAIR); proposalWeights[proposalWeightsOffset + index] = 0.0;
if (key.x == NODE_COUNT) { return; }
let source = key.x; let destination = key.y;
setProposalKeysPair(index, vec2<u32>(source, labels[labelsOffset + destination]));
// A self-loop is invariant under a move and must not enter its connection gain.
if (source != destination) { proposalWeights[proposalWeightsOffset + index] = edgeWeights[edgeWeightsOffset + index]; }`)],c=ye(`${a}-candidates`,Q,$);o.push(...c.commands);let l=T(`${a}-gains`,m),u=C(`${a}-node-keys`,m),d=T(`${a}-best-gain`,s),f=C(`${a}-node-offsets`,s+1),ee=T(`${a}-strengths`,s*4);o.push(O(`${a}-strengths`,s,[E(`degreeOut`,P),E(`degreeIn`,I),E(`totalsOut`,L),E(`totalsIn`,R),D(`strengths`,ee)],`strengths[strengthsOffset + index * 4u] = degreeOut[degreeOutOffset + index];
strengths[strengthsOffset + index * 4u + 1u] = degreeIn[degreeInOffset + index];
strengths[strengthsOffset + index * 4u + 2u] = totalsOut[totalsOutOffset + index];
strengths[strengthsOffset + index * 4u + 3u] = totalsIn[totalsInOffset + index];`)),o.push(O(`${a}-gain`,m,[E(`pairKeys`,c.pairKeys),E(`pairWeights`,c.pairWeights),E(`labels`,M),E(`strengths`,ee),E(`parameters`,n.parameters),D(`gains`,l),D(`nodeKeys`,u)],`let key = getPairKeysPair(index);
gains[gainsOffset + index] = 0.0; nodeKeys[nodeKeysOffset + index] = NODE_COUNT;
if (key.x == NODE_COUNT) { return; }
let source = key.x; let destination = key.y; let original = labels[labelsOffset + source];
nodeKeys[nodeKeysOffset + index] = source;
if (destination == original) { return; }
let originalKey = vec2<u32>(source, original);
let position = lowerBoundPairKeys(0u, RECORD_COUNT, originalKey);
var connection = 0.0;
if (position < RECORD_COUNT && all(getPairKeysPair(position) == originalKey)) { connection = pairWeights[pairWeightsOffset + position]; }
let outgoing = strengths[strengthsOffset + source * 4u]; let incoming = strengths[strengthsOffset + source * 4u + 1u];
let penalty = outgoing * (strengths[strengthsOffset + destination * 4u + 3u] - strengths[strengthsOffset + original * 4u + 3u] + incoming) + incoming * (strengths[strengthsOffset + destination * 4u + 2u] - strengths[strengthsOffset + original * 4u + 2u] + outgoing);
let gain = pairWeights[pairWeightsOffset + index] - connection - parameters[parametersOffset] * penalty;
if (isFiniteValue(gain) && gain > parameters[parametersOffset + 1u]) { gains[gainsOffset + index] = gain; }`,ce)),o.push(...y(e,{id:`${t}-${a}-nodes`,operation:F,groupCount:s,sortedGroupKeys:u,segmentOffsets:f})),o.push(re(e,{id:`${t}-${a}-best-gain`,operation:F,segmentCount:s,input:l,segmentOffsets:f,output:d,reduction:`max`})),o.push(O(`${a}-choose`,m,[E(`pairKeys`,c.pairKeys),E(`gains`,l),E(`bestGain`,d),D(`proposals`,X,!0)],`let key = getPairKeysPair(index); if (key.x == NODE_COUNT) { return; }
let source = key.x; let gain = gains[gainsOffset + index];
if (gain > 0.0 && gain == bestGain[bestGainOffset + source]) { atomicMin(&proposals[proposalsOffset + source], key.y); }`)),o.push(O(`${a}-reserve`,s,[E(`proposals`,X),E(`labels`,M),D(`reservations`,Z,!0)],`let destination = proposals[proposalsOffset + index]; if (destination == NONE) { return; }
let priority = index ^ ${n.seed??0}u;
atomicMin(&reservations[reservationsOffset + labels[labelsOffset + index]], priority);
atomicMin(&reservations[reservationsOffset + destination], priority);`)),o.push(O(`${a}-accept`,s,[E(`proposals`,X),E(`labels`,M),E(`reservations`,Z),D(`accepted`,ge),D(`changed`,J)],`let proposedCommunity = proposals[proposalsOffset + index]; let originalCommunity = labels[labelsOffset + index]; let priority = index ^ ${n.seed??0}u;
var acceptedCommunity = originalCommunity;
if (proposedCommunity != NONE) {
  if (reservations[reservationsOffset + originalCommunity] == priority && reservations[reservationsOffset + proposedCommunity] == priority) { acceptedCommunity = proposedCommunity; }
}
accepted[acceptedOffset + index] = acceptedCommunity; changed[changedOffset + index] = select(0u, 1u, acceptedCommunity != originalCommunity);`)),o.push(O(`${a}-apply`,s,[E(`accepted`,ge),E(`groups`,N),D(`labels`,M),D(`communities`,n.output.communities)],`labels[labelsOffset + index] = accepted[acceptedOffset + index]; communities[communitiesOffset + index] = accepted[acceptedOffset + groups[groupsOffset + index]];`)),o.push(...new p({id:`${t}-${a}-changed`,input:J,output:Y,operation:`max`}).getCommandNodes(e)),o.push(..._e(`${a}-totals`),...ve(a,!1)),A(a,o,`state[stateOffset] != 0u && state[stateOffset + 1u] != 0u`),S.push(O(`${a}-control`,1,[D(`state`,k),E(`anyChanged`,Y),E(`roundBudget`,de),E(`levelBudget`,fe)],`if (state[stateOffset] == 0u || state[stateOffset + 1u] == 0u) { return; }
state[stateOffset + 6u] = state[stateOffset + 9u] + 1u; state[stateOffset + 7u] = state[stateOffset + 7u] + 1u;
state[stateOffset + 8u] = state[stateOffset + 8u] + 1u;
if (anyChanged[anyChangedOffset] == 0u) {
  state[stateOffset + 1u] = 0u;
  if (state[stateOffset + 2u] == 0u) { state[stateOffset + 5u] = 1u; state[stateOffset] = 0u; }
  if (state[stateOffset + 6u] >= arrayLength(&levelBudget) - levelBudgetOffset) { state[stateOffset] = 0u; }
} else {
  state[stateOffset + 2u] = 1u;
  if (state[stateOffset + 8u] >= arrayLength(&roundBudget) - roundBudgetOffset) { state[stateOffset] = 0u; }
}`))}if(r+1<Se){let e=`aggregate-${r}`,t=[O(`${e}-keys`,m,[E(`edgeKeys`,z),E(`labels`,M),D(`proposalKeys`,Q)],`let key = getEdgeKeysPair(index); var next = NO_PAIR;
if (key.x != NODE_COUNT) { next = vec2<u32>(labels[labelsOffset + key.x], labels[labelsOffset + key.y]); }
setProposalKeysPair(index, next);`)],i=ye(e,Q,B);t.push(...i.commands),t.push(O(`${e}-edges`,m,[E(`pairKeys`,i.pairKeys),E(`pairWeights`,i.pairWeights),D(`edgeKeys`,z),D(`edgeWeights`,B)],`setEdgeKeysPair(index, getPairKeysPair(index)); edgeWeights[edgeWeightsOffset + index] = pairWeights[pairWeightsOffset + index];`)),t.push(O(`${e}-vertices`,s,[E(`totalsOut`,L),E(`totalsIn`,R),E(`communities`,n.output.communities),D(`degreeOut`,P),D(`degreeIn`,I),D(`groups`,N),D(`labels`,M)],`degreeOut[degreeOutOffset + index] = totalsOut[totalsOutOffset + index]; degreeIn[degreeInOffset + index] = totalsIn[totalsInOffset + index]; groups[groupsOffset + index] = communities[communitiesOffset + index]; labels[labelsOffset + index] = index;`)),A(e,t,`state[stateOffset] != 0u && state[stateOffset + 1u] == 0u`),S.push(O(`${e}-control`,1,[D(`state`,k)],`if (state[stateOffset] != 0u && state[stateOffset + 1u] == 0u) { state[stateOffset + 1u] = 1u; state[stateOffset + 2u] = 0u; state[stateOffset + 8u] = 0u; state[stateOffset + 9u] = state[stateOffset + 9u] + 1u; }`))}}return S.push(O(`publish-summary`,1,[E(`state`,k),D(`summary`,n.output.summary)],`summary[summaryOffset] = state[stateOffset + 4u]; summary[summaryOffset + 1u] = state[stateOffset + 5u]; summary[summaryOffset + 2u] = state[stateOffset + 6u]; summary[summaryOffset + 3u] = state[stateOffset + 7u];`)),S}var z=32,B=32,V=64,H=2,U=4;function W(e,t){return{declarations:`var<private> louvainVisitOrder: array<u32, ${e}> = array<u32, ${e}>(${Array.from({length:e},(e,t)=>`${t}u`).join(`, `)});`,body:`var visitStream = createPhiloxStream(vec2<u32>(${t}u, ${C.networkLouvainVisitOrder.id}u), 0u, 0u, 0u);
for (var remaining = ${e}u; remaining > 1u; remaining--) {
  let selected = nextPhiloxBelow(&visitStream, remaining);
  let temporary = louvainVisitOrder[remaining - 1u];
  louvainVisitOrder[remaining - 1u] = louvainVisitOrder[selected];
  louvainVisitOrder[selected] = temporary;
}`}}var G=class{id;props;estimatedCommandNodeCount;constructor(n){this.id=n.id??`network-louvain`,this.props=n;let{id:r}=this;e(r,!!n.weights!=!!n.topology,`exactly one of weights or topology must be supplied`);for(let[t,i]of Object.entries(n.output.status??{}))i&&(l(i,[`uint32`],`${r} output.status.${t}`),e(r,i.length===1,`output.status.${t} must hold one row`));for(let[e,t,i]of[[`communities`,n.output.communities,`uint32`],[`objectiveTrace`,n.output.objectiveTrace,`float32`],[`summary`,n.output.summary,`uint32`]])l(t,[i],`${r} output.${e}`);let i=K(n.output),a=i.map(e=>e.buffer.defaultBuffer?s(e.buffer.defaultBuffer):e.buffer);if(e(r,new Set(a).size===i.length,`output views must use distinct buffers, including summary and status ports`),this.estimatedCommandNodeCount=n.topology?I(n):2,n.topology){L(r,n,this.estimatedCommandNodeCount);return}c(r,`nodeCount`,n.nodeCount,1,z),e(r,n.seed===void 0||Number.isInteger(n.seed)&&n.seed>=0&&n.seed<=4294967295,`seed must be an integer in [0, 4294967295]`);let o=n.maximumLevels??8,u=n.maximumIterations??16;c(r,`maximumLevels`,o,1,B),c(r,`maximumIterations`,u,1,V),l(n.weights,[`float32`],this.id),l(n.parameters,[`float32`],this.id),l(n.output.communities,[`uint32`],this.id),l(n.output.objectiveTrace,[`float32`],this.id),l(n.output.summary,[`uint32`],this.id),e(r,n.weights.length===n.nodeCount**2,`weights must hold nodeCount squared rows`),e(r,n.parameters.length===H,`parameters must hold ${H} rows: resolution and minimum improvement`),e(r,n.output.communities.length===n.nodeCount,`output.communities must hold nodeCount rows`),e(r,n.output.objectiveTrace.length===1+o*u,`output.objectiveTrace must hold 1 + maximumLevels * maximumIterations rows`),e(r,n.output.summary.length===U,`output.summary must hold ${U} rows`),t(this.id,K(n.output),[n.weights,n.parameters])}getCommandNodes(e){let{id:t,props:n}=this;if(n.topology)return[...R(e,t,n),...q(e,t,n.output)];le(e,t,n),a(e.device,t,`dense level budget`,(n.maximumLevels??8)*4,`reduce maximumLevels`),a(e.device,t,`dense round budget`,(n.maximumIterations??16)*4,`reduce maximumIterations`),o(t,e,[n.weights,n.parameters,...K(n.output)]);let i=r(e,`${t}-level-budget`,`uint32`,n.maximumLevels??8),s=r(e,`${t}-round-budget`,`uint32`,n.maximumIterations??16);return[_(e,{id:t,operation:`GPUNetworkLouvain`,variant:`bounded-coarsened-local-moves`,invocationCount:1,workgroupSize:2,bindings:[{name:`weights`,view:n.weights,type:`f32`,access:`read`},{name:`parameters`,view:n.parameters,type:`f32`,access:`read`},{name:`communities`,view:n.output.communities,type:`u32`,access:`read_write`},{name:`trace`,view:n.output.objectiveTrace,type:`f32`,access:`read_write`},{name:`summary`,view:n.output.summary,type:`u32`,access:`read_write`},{name:`levelBudget`,view:i,type:`u32`,access:`read`},{name:`roundBudget`,view:s,type:`u32`,access:`read`}],declarations:`${ae}
${n.seed===void 0?``:`${S}
${W(n.nodeCount,n.seed).declarations}`}
const NODE_COUNT: u32 = ${n.nodeCount}u;
${x}
fn objective(total: f32, resolution: f32) -> f32 {
  var internal = 0.0;
  var strengths: array<f32, ${n.nodeCount}>;
  var incoming: array<f32, ${n.nodeCount}>;
  for (var source = 0u; source < NODE_COUNT; source++) {
    let sourceCommunity = communities[communitiesOffset + source];
    for (var destination = 0u; destination < NODE_COUNT; destination++) {
      let weight = weights[weightsOffset + source * NODE_COUNT + destination];
      strengths[sourceCommunity] += weight;
      incoming[communities[communitiesOffset + destination]] += weight;
      if (sourceCommunity == communities[communitiesOffset + destination]) { internal += weight; }
    }
  }
  var penalty = 0.0;
  for (var community = 0u; community < NODE_COUNT; community++) { penalty += (strengths[community] / total) * (incoming[community] / total); }
  return internal / total - resolution * penalty;
}`,body:`for (var word = 0u; word < 4u; word++) { summary[summaryOffset + word] = 0u; }
for (var entry = 0u; entry < arrayLength(&trace) - traceOffset; entry++) { trace[traceOffset + entry] = getNaN(); }
var groups: array<u32, ${n.nodeCount}>;
${n.seed===void 0?``:W(n.nodeCount,n.seed).body}
for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { communities[communitiesOffset + vertex] = vertex; groups[vertex] = vertex; }
let resolution = parameters[parametersOffset];
let tolerance = parameters[parametersOffset + 1u];
if (!isFiniteValue(resolution) || resolution < 0.0 || !isFiniteValue(tolerance) || tolerance < 0.0) { return; }
var total = 0.0;
for (var source = 0u; source < NODE_COUNT; source++) {
  for (var destination = 0u; destination < NODE_COUNT; destination++) {
    let weight = weights[weightsOffset + source * NODE_COUNT + destination];
    if (!isFiniteValue(weight) || weight < 0.0${n.directed?``:` || weight != weights[weightsOffset + destination * NODE_COUNT + source]`}) { return; }
    total += weight;
  }
}
if (!isFiniteValue(total)) { return; }
summary[summaryOffset] = 1u;
if (total == 0.0) { trace[traceOffset] = 0.0; summary[summaryOffset + 1u] = 1u; return; }
var current = objective(total, resolution);
if (!isFiniteValue(current)) { summary[summaryOffset] = 0u; return; }
trace[traceOffset] = current;
var sweeps = 0u;
for (var level = 0u; level < arrayLength(&levelBudget) - levelBudgetOffset; level++) {
  var levelChanged = false;
  var stable = false;
  for (var round = 0u; round < arrayLength(&roundBudget) - roundBudgetOffset; round++) {
    var changed = false;
    for (var visit = 0u; visit < NODE_COUNT; visit++) {
      let group = ${n.seed===void 0?`visit`:`louvainVisitOrder[visit]`};
      var present = false;
      var original = 0u;
      for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { if (groups[vertex] == group) { present = true; original = communities[communitiesOffset + vertex]; } }
      if (!present) { continue; }
      var best = original;
      var bestObjective = current;
      for (var candidate = 0u; candidate < NODE_COUNT; candidate++) {
        // Only existing neighboring communities are Louvain local-move candidates.
        var adjacent = false;
        for (var source = 0u; source < NODE_COUNT; source++) {
          if (groups[source] != group) { continue; }
          for (var destination = 0u; destination < NODE_COUNT; destination++) {
            if (groups[destination] != group && communities[communitiesOffset + destination] == candidate && (weights[weightsOffset + source * NODE_COUNT + destination] > 0.0 || weights[weightsOffset + destination * NODE_COUNT + source] > 0.0)) { adjacent = true; }
          }
        }
        if (!adjacent || candidate == original) { continue; }
        for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { if (groups[vertex] == group) { communities[communitiesOffset + vertex] = candidate; } }
        let candidateObjective = objective(total, resolution);
        if (candidateObjective > bestObjective + tolerance) { best = candidate; bestObjective = candidateObjective; }
        for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { if (groups[vertex] == group) { communities[communitiesOffset + vertex] = original; } }
      }
      for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { if (groups[vertex] == group) { communities[communitiesOffset + vertex] = best; } }
      if (best != original) { changed = true; current = bestObjective; }
    }
    sweeps++;
    trace[traceOffset + sweeps] = current;
    levelChanged = levelChanged || changed;
    if (!changed) { stable = true; break; }
  }
  summary[summaryOffset + 2u] = level + 1u;
  summary[summaryOffset + 3u] = sweeps;
  if (!stable) { return; }
  if (!levelChanged) { summary[summaryOffset + 1u] = 1u; return; }
  // An implicit quotient graph preserves every original weighted edge exactly.
  for (var vertex = 0u; vertex < NODE_COUNT; vertex++) { groups[vertex] = communities[communitiesOffset + vertex]; }
}`}),...q(e,t,n.output)]}};function K(e){return[e.communities,e.objectiveTrace,e.summary,...Object.values(e.status??{}).filter(e=>!!e)]}function q(e,t,n){let r=Object.entries(n.status??{}).filter(e=>!!e[1]);if(!r.length)return[];let i={converged:`summary[summaryOffset + 1u]`,iterationCount:`summary[summaryOffset + 3u]`,iterationLimitReached:`select(0u, 1u, summary[summaryOffset] != 0u && summary[summaryOffset + 1u] == 0u)`,invalidCount:`select(1u, 0u, summary[summaryOffset] != 0u)`,approximation:`1u`};return[_(e,{id:`${t}-status`,operation:`GPUNetworkLouvain`,invocationCount:1,bindings:[{name:`summary`,view:n.summary,type:`u32`,access:`read`},...r.map(([e,t])=>({name:e,view:t,type:`u32`,access:`read_write`}))],body:r.map(([e])=>`${e}[${e}Offset] = ${i[e]};`).join(`
`)})]}var J=se(k,`resolution`),Y=se(k,`minimumJobs`),X=32,Z=oe({parameters:k,caption:`Commuter communities among 32 Chicago tracts, weighted by jobs flowing between them.`,createInputs:({world:e})=>{let t=new Float64Array(w.length);for(let[e,n,r]of E)t[e]+=r,t[n]+=r;let n=Array.from(t.keys()).sort((e,n)=>t[n]-t[e]).slice(0,X),r=new Float32Array(1024);for(let[e,t,i]of E){let a=n.indexOf(e),o=n.indexOf(t);a<0||o<0||(r[a*X+o]+=i,r[o*X+a]+=i)}let i=T(e);return{pairs:r,positions:ce(Float32Array.from(n.flatMap(e=>[i[e*2],i[e*2+1]])),e),weights:new Float32Array(1024),lines:new Float32Array(4096),lineCount:{value:0}}},build(e,t){let n=e.allocate(`weights`,`float32`,1024),r=e.allocate(`parameters`,`float32`,2),i=e.allocate(`communities`,`uint32`,X),a=e.allocate(`objective-trace`,`float32`,129),o=e.allocate(`summary`,`uint32`,4);e.graph.add(new G({nodeCount:X,seed:4332,weights:n.view,parameters:r.view,output:{communities:i.view,objectiveTrace:a.view,summary:o.view}}));let s=e.upload(`ties`,`float32x4`,t.lines);return{outputs:{communities:i,ties:s,positions:e.upload(`positions`,`float32x2`,t.positions)},update:e=>{let i=0;for(let n=0;n<X;n++)for(let r=0;r<X;r++){let a=t.pairs[n*X+r],o=a>=e.minimumJobs?a:0;t.weights[n*X+r]=o,o>0&&n<r&&t.lines.set([t.positions[n*2],t.positions[n*2+1],t.positions[r*2],t.positions[r*2+1]],i++*4)}t.lines.fill(-100,i*4),t.lineCount.value=i,n.write(t.weights),s.write(t.lines),r.write(Float32Array.of(e.resolution,1e-6))}}},interaction:{kind:`pad`,hint:`tune the communities`,rest:[D(J,J.default),1-D(Y,Y.default)],resolve(e,{outputs:t,peek:n}){let r=O(J,e.unitX),i=O(Y,1-e.unitY),a=n(t.communities),o=a?new Set(a).size:0;return{values:{resolution:r,minimumJobs:i},readout:`resolution ${r.toFixed(1)} · minimumJobs ${i} · ${o} communities`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.ties,radius:1.2},{layer:`dots`,positions:e.positions,values:e.communities,radius:9}]});export{Z as default};