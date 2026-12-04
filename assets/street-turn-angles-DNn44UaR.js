import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n,r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-reduction-3lRYdrui.js";import{t as a}from"./gpu-segmented-reduction-CKOHljCl.js";import{D as o,N as s,_ as c,j as l,v as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as d,p as f,r as p}from"./wgsl-common-BKrfDSni.js";import{d as m,s as h,t as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as _,o as v,s as y}from"./network-view-utils-Byx8CXxa.js";import{i as b,l as x,t as S}from"./street-statistics-kernels-BBL4CToS.js";import{r as C,t as w}from"./street-simplification-parameters-D0b4JhAl.js";import{n as T}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as E}from"./define-run-CmSjKmXo.js";import{R as D,z as O}from"./pointer-overlay-BrluZLp7.js";import{n as k,o as A}from"./text-fVlFSh6m.js";import{vu as j}from"./entry-preview-BpX85BBF.js";var M=`
${p}
${d}
${b}
${T}
fn isTraversableCost(cost: f32) -> bool {
  let bits = bitcast<u32>(cost);
  return (bits & 0x7fffffffu) == 0u ||
    (bits >= 0x00800000u && bits <= bitcast<u32>(0x1p115f));
}
fn getOutwardBearing(orientedChain: u32) -> vec2<f32> {
  let base = endpointBearingsOffset + (orientedChain / 2u) * 4u + (orientedChain % 2u) * 2u;
  return vec2<f32>(endpointBearings[base], endpointBearings[base + 1u]);
}
fn getBearingMagnitude(bearing: vec2<f32>) -> f32 {
  let magnitude = abs(bearing);
  if (!all(magnitude <= vec2<f32>(0x1p121f))) { return 0.0; }
  return max(magnitude.x, magnitude.y);
}`,N=`
  signedAngles[signedAnglesOffset + index] = getNaN();
  let liveCount = chainCount[chainCountOffset];
  if ((flags[flagsOffset] & LAYOUT_INVALID) != 0u || liveCount > CHAIN_CAPACITY) { return; }
  let incoming = turnPairs[turnPairsOffset + index * 2u];
  let outgoing = turnPairs[turnPairsOffset + index * 2u + 1u];
  if (incoming / 2u >= liveCount || outgoing / 2u >= liveCount) { return; }
  let arrival = incoming ^ 1u;
  if (chainNodes[chainNodesOffset + arrival] != chainNodes[chainNodesOffset + outgoing] ||
      !isTraversableCost(chainCosts[chainCostsOffset + incoming]) ||
      !isTraversableCost(chainCosts[chainCostsOffset + outgoing])) { return; }
  let incomingBearing = -getOutwardBearing(arrival);
  let outgoingBearing = getOutwardBearing(outgoing);
  let incomingMagnitude = getBearingMagnitude(incomingBearing);
  let outgoingMagnitude = getBearingMagnitude(outgoingBearing);
  if (incomingMagnitude < 0x1p-126f || outgoingMagnitude < 0x1p-126f) { return; }
  let incomingDirection = incomingBearing / incomingMagnitude;
  let outgoingDirection = outgoingBearing / outgoingMagnitude;
  let crossProduct = incomingDirection.x * outgoingDirection.y -
    incomingDirection.y * outgoingDirection.x;
  let dotProduct = dot(incomingDirection, outgoingDirection);
  if (dotProduct < 0.0 && abs(crossProduct) <= 4.0e-6) {
    // Unit-range products can cancel or lose their sign near the atan2 branch cut.
    // Determine the sign from the unnormalized float32 displacements in integer arithmetic.
    let turnSign = orientExact(vec2<f32>(0.0), incomingBearing, outgoingBearing);
    if (turnSign == 2) { return; }
    var angleMagnitude = 3.141592653589793f;
    if (turnSign != 0 && crossProduct != 0.0) {
      angleMagnitude = guardedAtan2(abs(crossProduct), dotProduct);
    }
    signedAngles[signedAnglesOffset + index] = select(angleMagnitude, -angleMagnitude, turnSign < 0);
    return;
  }
  signedAngles[signedAnglesOffset + index] = guardedAtan2(crossProduct, dotProduct);`,P=f,F=`
  let angle = signedAngles[signedAnglesOffset + index];
  let valid = isFiniteValue(angle);
  validPairs[validPairsOffset + index] = select(0u, 1u, valid);
  absoluteAngles[absoluteAnglesOffset + index] = select(0.0, abs(angle), valid);`,I=`${p}
${b}`,L=`
  let layoutValid = (flags[flagsOffset] & LAYOUT_INVALID) == 0u;
  let usableCount = validCount[validCountOffset + index];
  let total = angleSum[angleSumOffset + index];
  let usable = layoutValid && usableCount > 0u;
  var average = getNaN();
  if (usable) { average = total / f32(usableCount); }
  sum[sumOffset + index] = select(getNaN(), total, layoutValid);
  mean[meanOffset + index] = average;
  validity[validityOffset + index] = select(0u, 1u, usable);`,R=`GPUStreetTurnAngles`,z=[`complete`,`invalidCount`,`inputIncomplete`],B=[`count`,`requiredCount`,`overflow`,`invalidCount`,`complete`],V=14,H=class{id;estimatedCommandNodeCount=V;props;constructor(t){let{id:i=`street-turn-angles`,turnOffsets:a,turnPairs:o,streets:d,output:f}=n(t,[`id`,`turnOffsets`,`turnPairs`,`streets`,`output`]);this.id=i,e(i,!!d,`streets is required`);let{status:p,...m}=n(d,[`chainNodes`,`chainCosts`,`endpointBearings`,`status`]);e(i,!!p,`streets.status is required`);let h=n(p,B);e(i,!!f,`output is required`);let{status:g,...v}=n(f,[`signedAngles`,`validCount`,`sum`,`mean`,`validity`,`status`]);e(i,!!g,`output.status is required`);let b=r(i,g,z),x={id:i,contributor:R};for(let[e,t,n]of[[`turnOffsets`,a,`uint32`],[`turnPairs`,o,`uint32x2`],[`streets.chainNodes`,m.chainNodes,`uint32x2`],[`streets.chainCosts`,m.chainCosts,`float32x2`],[`streets.endpointBearings`,m.endpointBearings,`float32x4`],[`output.signedAngles`,v.signedAngles,`float32`],[`output.validCount`,v.validCount,`uint32`],[`output.sum`,v.sum,`float32`],[`output.mean`,v.mean,`float32`],[`output.validity`,v.validity,`uint32`]])l(t,[n],x,e);let S=m.chainNodes.length,T=o.length,E=a.length-1;c(i,`turnOffsets rows`,a.length,2,C+1),c(i,`turnPairs rows`,T,0,C),c(i,`streets.chainNodes rows`,S,0,w),s(i,`streets.chainCosts`,m.chainCosts,S),s(i,`streets.endpointBearings`,m.endpointBearings,S),s(i,`output.signedAngles`,v.signedAngles,T),s(i,`output.validCount`,v.validCount,E),s(i,`output.sum`,v.sum,E),s(i,`output.mean`,v.mean,E),s(i,`output.validity`,v.validity,E);for(let e of B){let t=`streets.status.${e}`,n=h[e];l(n,[`uint32`],x,t),s(i,t,n,1)}for(let e of z){let t=`output.status.${e}`,n=b[e];l(n,[`uint32`],x,t),s(i,t,n,1)}this.props={turnOffsets:a,turnPairs:o,streets:{...m,status:h},output:{...v,status:b}},y(i,this.props.output,[{outputs:{signedAngles:v.signedAngles}},{outputs:{validCount:v.validCount}},{inputs:{validCount:v.validCount},outputs:{sum:v.sum,mean:v.mean,validity:v.validity}},{outputs:{inputIncomplete:b.inputIncomplete}},{inputs:{inputIncomplete:b.inputIncomplete},outputs:{complete:b.complete,invalidCount:b.invalidCount}}]),_(i,[...Object.values(v),...Object.values(b)],[a,o,...Object.values(m),...Object.values(h)]),u(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n}=this,{turnOffsets:r,turnPairs:s,streets:c,output:l}=this.props,{chainNodes:u,chainCosts:d,endpointBearings:f,status:_}=c,{signedAngles:y,validCount:C,sum:w,mean:T,validity:E,status:D}=l,O=u.length,k=s.length,A=r.length-1,j=[r,s,u,d,f,...Object.values(_),y,C,w,T,E,...Object.values(D)];o(n,e,j),v(n,e,j.filter(e=>e.length!==0),{"normalized turn offsets":r.length*4,"prepared turn values":k*4,"turn group sums":A*4});let z=t(e,`${n}-flags`,`uint32`,1),B=t(e,`${n}-safe-offsets`,`uint32`,r.length),V=t(e,`${n}-angle-sum`,`float32`,A),H=t(e,`${n}-global-valid`,`uint32`,1),U=[g(e,{id:`${n}-clear-flags`,operation:R,view:z,type:`u32`,value:`0u`}),h(e,{id:`${n}-validate-offsets`,operation:R,variant:`validate-offsets`,bindings:[m(`streetOffsets`,r),m(`flags`,z,`atomic`)],invocationCount:r.length,declarations:`${b}
const STREET_COUNT: u32 = ${A}u;
const SEGMENT_COUNT: u32 = ${k}u;`,body:x}),h(e,{id:`${n}-normalize-offsets`,operation:R,variant:`normalize-offsets`,bindings:[m(`streetOffsets`,r),m(`flags`,z),m(`safeOffsets`,B,`read_write`)],invocationCount:r.length,declarations:b,body:S})];if(k===0||O===0)U.push(...[[`valid-count`,C,`u32`,`0u`],[`angle-sum`,V,`f32`,`0.0`],[`global-valid`,H,`u32`,`0u`]].map(([t,r,i,a])=>g(e,{id:`${n}-empty-${t}`,operation:R,view:r,type:i,value:a}))),k!==0&&U.push(h(e,{id:`${n}-empty-signed-angles`,operation:R,variant:`empty-angles`,bindings:[m(`signedAngles`,y,`read_write`)],invocationCount:k,declarations:p,body:`signedAngles[signedAnglesOffset + index] = getNaN();`}));else{let r=t(e,`${n}-valid-pairs`,`uint32`,k),o=t(e,`${n}-absolute-angles`,`float32`,k);U.push(h(e,{id:`${n}-evaluate-turns`,operation:R,variant:`evaluate-turns`,bindings:[m(`turnPairs`,s),m(`chainNodes`,u),m(`chainCosts`,d),m(`endpointBearings`,f),m(`chainCount`,_.count),m(`flags`,z),m(`signedAngles`,y,`read_write`)],invocationCount:k,declarations:`const CHAIN_CAPACITY: u32 = ${O}u;\n${M}`,body:N}),h(e,{id:`${n}-prepare-totals`,operation:R,variant:`prepare-totals`,bindings:[m(`signedAngles`,y),m(`validPairs`,r,`read_write`),m(`absoluteAngles`,o,`read_write`)],invocationCount:k,declarations:P,body:F}),...new a({id:`${n}-reduce-valid-count`,operation:`sum`,segmentOffsets:B,input:r,output:C}).getCommandNodes(e),...new a({id:`${n}-reduce-angle-sum`,operation:`sum`,segmentOffsets:B,input:o,output:V}).getCommandNodes(e),...new i({id:`${n}-reduce-global-valid`,operation:`sum`,input:r,output:H}).getCommandNodes(e))}return U.push(h(e,{id:`${n}-publish-groups`,operation:R,variant:`publish-groups`,bindings:[m(`flags`,z),m(`validCount`,C),m(`angleSum`,V),m(`sum`,w,`read_write`),m(`mean`,T,`read_write`),m(`validity`,E,`read_write`)],invocationCount:A,declarations:I,body:L}),h(e,{id:`${n}-publish-input-status`,operation:R,variant:`publish-input-status`,bindings:[m(`chainCount`,_.count),m(`requiredCount`,_.requiredCount),m(`inputOverflow`,_.overflow),m(`inputInvalidCount`,_.invalidCount),m(`inputComplete`,_.complete),m(`inputIncomplete`,D.inputIncomplete,`read_write`)],invocationCount:1,declarations:`const CHAIN_CAPACITY: u32 = ${O}u;`,body:`
  let liveCount = chainCount[chainCountOffset];
  let incomplete = inputComplete[inputCompleteOffset] != 1u ||
    liveCount > CHAIN_CAPACITY || liveCount != requiredCount[requiredCountOffset] ||
    inputOverflow[inputOverflowOffset] != 0u || inputInvalidCount[inputInvalidCountOffset] != 0u;
  inputIncomplete[inputIncompleteOffset] = select(0u, 1u, incomplete);`}),h(e,{id:`${n}-publish-status`,operation:R,variant:`publish-status`,bindings:[m(`flags`,z),m(`globalValid`,H),m(`inputIncomplete`,D.inputIncomplete),m(`complete`,D.complete,`read_write`),m(`invalidCount`,D.invalidCount,`read_write`)],invocationCount:1,declarations:`${b}
const TURN_COUNT: u32 = ${k}u;`,body:`
  let layoutValid = (flags[flagsOffset] & LAYOUT_INVALID) == 0u;
  let rejected = select(0u, TURN_COUNT - globalValid[globalValidOffset], layoutValid);
  invalidCount[invalidCountOffset] = rejected;
  complete[completeOffset] = select(0u, 1u,
    layoutValid && inputIncomplete[inputIncompleteOffset] == 0u && rejected == 0u);`})),U}},U=[.15,.22,.94,.82],W=[-3.3,3.3],G=[`1`,`2`,`3`,`4`],K=E({parameters:j,caption:`The streets slider changes the northward component of one terminal bearing. Positive turns are counterclockwise.`,createInputs:()=>null,build(e){let t=e.upload(`chain-nodes`,`uint32x2`,Uint32Array.of(0,1,1,2,1,3,1,4)),n=e.upload(`chain-costs`,`float32x2`,Float32Array.of(2,3,7,5,6,8,4,9)),r=e.allocate(`endpoint-bearings`,`float32x4`,t.length),i=e.allocate(`turn-pairs`,`uint32x2`,G.length),a=e.upload(`turn-offsets`,`uint32`,Uint32Array.of(0,2,4)),o=e.upload(`pair-centers`,`float32`,Float32Array.of(.5,1.5,2.5,3.5)),s=a.length-1,c=e.allocate(`signed-angles`,`float32`,i.length),l=e.allocate(`mean`,`float32`,s),u=(t,n)=>e.upload(t,`uint32`,Uint32Array.of(n)).view;return e.graph.add(new H({streets:{chainNodes:t.view,chainCosts:n.view,endpointBearings:r.view,status:{count:u(`chain-count`,t.length),requiredCount:u(`required-chains`,t.length),overflow:u(`chain-overflow`,0),invalidCount:u(`invalid-edges`,0),complete:u(`chains-complete`,1)}},turnOffsets:a.view,turnPairs:i.view,output:{signedAngles:c.view,validCount:e.allocate(`valid-count`,`uint32`,s).view,sum:e.allocate(`sum`,`float32`,s).view,mean:l.view,validity:e.allocate(`validity`,`uint32`,s).view,status:{complete:e.allocate(`complete`,`uint32`,1).view,invalidCount:e.allocate(`invalid-count`,`uint32`,1).view,inputIncomplete:e.allocate(`input-incomplete`,`uint32`,1).view}}})),{outputs:{signedAngles:c,mean:l,pairCenters:o},update:e=>{r.write(Float32Array.of(1,0,-1,0,1,e.streets,-1,-1,1,-1,-1,1,0,1,0,-1));let t=e.turnPairs===1;i.write(Uint32Array.of(0,t?4:2,0,t?2:4,0,6,0,1))}}},interaction:{kind:`probe`,hint:`inspect a turn`,rest:[U[0]+(U[2]-U[0])/(2*G.length),.5],resolve(e,{outputs:t,world:n,peek:r}){let{u:i}=D(U,n,e.x,e.y),a=Math.min(G.length-1,Math.floor(i*G.length)),o=Math.floor(a/2),s=r(t.signedAngles)?.[a],c=r(t.mean)?.[o],l=O(U,n,(a+.5)/G.length),u=((s??0)-W[0])/(W[1]-W[0]);return{spotlight:null,glyphs:[{shape:`crosshair`,at:[l,U[1]+u*(U[3]-U[1])]}],readout:`Turn ${a+1} · ${s?.toFixed(2)??`…`} rad · mean ${c?.toFixed(2)??`…`}`}}},draw:({outputs:e,world:t})=>{let{grid:n,...r}=k({rectangle:A(t,U),x:{categories:G},y:{range:W,ticks:[-3,0,3],title:`Signed turn (rad)`}});return[{layer:`text`,...n},{layer:`chart`,kind:`scatter`,values:e.signedAngles,xValues:e.pairCenters,xRange:[0,G.length],range:W,rectangle:U,radius:7},{layer:`text`,...r}]}});export{K as default};