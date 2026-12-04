import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{n as t}from"./temporal-context-xddVhAJD.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{t as a}from"./validate-writable-import-handles-G4nkyxoD.js";import{a as o,i as s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,O as d,_ as f,j as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as _}from"./gpu-scan-DYqXBYCv.js";import{t as v}from"./gpu-sort-DJW-ayr2.js";import{t as y}from"./binary-search-wgsl-KqEjkes6.js";import{n as b}from"./uint64-wgsl-j3I60ZlC.js";import{d as x,s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as C}from"./time-window-classify-node-6zntrV32.js";import{n as w}from"./define-run-CmSjKmXo.js";import{a as T}from"./pointer-overlay-BrluZLp7.js";import{dg as E}from"./entry-preview-BpX85BBF.js";var D=`
fn getTimeMagnitudeSignificand(magnitude: u32) -> u32 {
  return (magnitude & 0x7fffffu) | select(0u, 0x800000u, magnitude >= 0x800000u);
}

// Compare the sum of two nonnegative finite magnitudes to a third. Positive float bit patterns
// already compare in magnitude order. If bound is between larger and twice larger, align at
// larger's exponent: only a single left shift can be needed, and the remainder fits 24 bits.
// Re-encode that exact remainder to compare the smaller addend, even at subnormal precision.
fn compareTimeMagnitudeSum(first: u32, second: u32, bound: u32) -> i32 {
  let larger = max(first, second);
  let smaller = min(first, second);
  if (bound < larger) { return 1i; }
  if (bound == larger) { return select(1i, 0i, smaller == 0u); }
  let largerExponent = max(1u, larger >> 23u);
  let boundExponent = max(1u, bound >> 23u);
  let exponentGap = boundExponent - largerExponent;
  let largerSignificand = getTimeMagnitudeSignificand(larger);
  let boundSignificand = getTimeMagnitudeSignificand(bound);
  if (exponentGap > 1u || (exponentGap == 1u && boundSignificand > largerSignificand)) {
    return -1i;
  }
  let remainder = (boundSignificand << exponentGap) - largerSignificand;
  let shift = min(countLeadingZeros(remainder) - 8u, largerExponent - 1u);
  let normalizedSignificand = remainder << shift;
  let remainderBits = ((largerExponent - shift - 1u) << 23u) + normalizedSignificand;
  if (smaller == remainderBits) { return 0i; }
  return select(-1i, 1i, smaller > remainderBits);
}

fn withinTolerance(timeBits: u32, timeKey: u32, candidateKey: u32, toleranceBits: u32) -> bool {
  let tolerance = toleranceBits & 0x7fffffffu;
  if (tolerance == 0u) { return timeKey == candidateKey; }
  if (tolerance >= 0x7f800000u || (toleranceBits & 0x80000000u) != 0u) { return false; }
  let candidateBits = select(~candidateKey, candidateKey ^ 0x80000000u, candidateKey >= 0x80000000u);
  let timeMagnitude = timeBits & 0x7fffffffu;
  let candidateMagnitude = candidateBits & 0x7fffffffu;
  let timeNegative = timeKey < 0x80000000u;
  let candidateNegative = candidateKey < 0x80000000u;
  // Candidate <= time. For same-sign times, add tolerance to the smaller magnitude.
  if (timeNegative) {
    return compareTimeMagnitudeSum(timeMagnitude, tolerance, candidateMagnitude) >= 0i;
  }
  if (!candidateNegative) {
    return compareTimeMagnitudeSum(candidateMagnitude, tolerance, timeMagnitude) >= 0i;
  }
  return compareTimeMagnitudeSum(timeMagnitude, candidateMagnitude, tolerance) <= 0i;
}
`,O=`GPUAsOfJoin`,k=`
fn getWordTimeKey(low: u32, high: u32) -> vec2<u32> {
  return vec2<u32>(high ^ 0x80000000u, low);
}
`,A=`
fn isFiniteTimeBits(bits: u32) -> bool {
  return (bits & 0x7fffffffu) < 0x7f800000u;
}
`;function j(e,t){return{name:e,view:t,type:`u32`,access:`read`}}function M(e,t,r){let{leftTimestamps:i,rightTimestamps:a,rightGroupIds:o,rightMask:s,output:c}=r,l=i.length,u=a.length,d=a.format===`uint32x2`,f=[],p,m;if(l>0&&u>0){let i=n(e,`${t}-selection-keys`,`uint32`,u),c=n(e,`${t}-index-values`,`uint32`,u),h=n(e,`${t}-compact-times`,d?`uint32x2`:`uint32`,u),g=o?n(e,`${t}-compact-groups`,`uint32`,u):void 0;m=n(e,`${t}-compact-rows`,`uint32`,u),p=n(e,`${t}-candidates`,`uint32`,l),f.push(S(e,{id:`${t}-classify-right`,operation:O,invocationCount:u,bindings:[...d?[]:[j(`rightTimes`,a)],...s?[x(`rightMask`,s)]:[],...o?[x(`rightGroups`,o)]:[],x(`selectionKeys`,i,`read_write`),...o?[x(`sourceRows`,c,`read_write`)]:[]],declarations:d?``:A,body:`
  let eligible = true
    ${d?``:`&& isFiniteTimeBits(rightTimes[rightTimesOffset + index])`}
    ${s?`&& rightMask[rightMaskOffset + index] != 0u`:``};
  ${o?`
  let groupId = rightGroups[rightGroupsOffset + index];
  selectionKeys[selectionKeysOffset + index] = select(0xffffffffu, groupId, eligible);
  sourceRows[sourceRowsOffset + index] = index;
  `:`
  selectionKeys[selectionKeysOffset + index] = select(0u, 1u, eligible);
  `}
`})),g?f.push(...new v({id:`${t}-sort-groups`,keys:i,values:c,outputKeys:g,outputValues:m}).getCommandNodes(e)):f.push(...new _({id:`${t}-scan-right`,input:i,output:c,mode:`inclusive`}).getCommandNodes(e)),f.push(S(e,{id:`${t}-index-right-times`,operation:O,invocationCount:u,bindings:[j(`rightTimes`,a),x(`compactTimes`,h,`read_write`),...g?[x(`compactGroups`,g),x(`compactRows`,m)]:[x(`flags`,i),x(`prefixes`,c),x(`compactRows`,m,`read_write`)]],declarations:d?k:C,body:`
  ${g?`
  if (compactGroups[compactGroupsOffset + index] == 0xffffffffu) { return; }
  let slot = index;
  let sourceRow = compactRows[compactRowsOffset + slot];
  `:`
  if (flags[flagsOffset + index] == 0u) { return; }
  let slot = prefixes[prefixesOffset + index] - 1u;
  let sourceRow = index;
  compactRows[compactRowsOffset + slot] = sourceRow;
  `}
  ${d?`
  let timeOffset = rightTimesOffset + 2u * sourceRow;
  let key = getWordTimeKey(rightTimes[timeOffset], rightTimes[timeOffset + 1u]);
  let keyOffset = compactTimesOffset + 2u * slot;
  compactTimes[keyOffset] = key.y;
  compactTimes[keyOffset + 1u] = key.x;
  `:`
  let timeBits = rightTimes[rightTimesOffset + sourceRow];
  compactTimes[compactTimesOffset + slot] = getTimeLaneOrderKey(timeBits);
  `}
`}),N(e,t,r,g?void 0:c,h,g,p))}return l>0&&f.push(P(e,t,r,p,m)),f.push(S(e,{id:`${t}-count`,operation:O,invocationCount:1,bindings:[x(`rowCount`,c.status.count,`read_write`)],declarations:`override LEFT_ROW_COUNT: u32;`,constants:{LEFT_ROW_COUNT:l},body:`rowCount[rowCountOffset + index] = LEFT_ROW_COUNT;`})),f}function N(e,t,n,r,i,a,o){let{leftTimestamps:s,rightTimestamps:c,leftGroupIds:l,leftMask:u,parameters:d}=n,f=s.format===`uint32x2`;return S(e,{id:`${t}-lookup`,operation:O,invocationCount:s.length,bindings:[j(`leftTimes`,s),...r?[x(`prefixes`,r)]:[],x(`compactTimes`,i),...u?[x(`leftMask`,u)]:[],...l?[x(`leftGroups`,l)]:[],...a?[x(`compactGroups`,a)]:[],...d?[j(`toleranceWords`,d)]:[],x(`candidates`,o,`read_write`)],constants:{RIGHT_ROW_COUNT:c.length},declarations:`
override RIGHT_ROW_COUNT: u32;
${f?k:A+C}
${d?f?b:D:``}
${y(`compactTimes`,f?`u64`:`u32`)}
${a?y(`compactGroups`):``}
`,body:`
  candidates[candidatesOffset + index] = 0xffffffffu;
  ${u?`if (leftMask[leftMaskOffset + index] == 0u) { return; }`:``}
  ${a?`
  let groupId = leftGroups[leftGroupsOffset + index];
  if (groupId == 0xffffffffu) { return; }
  let first = lowerBoundCompactGroups(0u, RIGHT_ROW_COUNT, groupId);
  let last = upperBoundCompactGroups(first, RIGHT_ROW_COUNT, groupId);
  `:`
  let first = 0u;
  let last = prefixes[prefixesOffset + RIGHT_ROW_COUNT - 1u];
  `}
  if (first == last) { return; }
  ${f?`
  let timeOffset = leftTimesOffset + 2u * index;
  let timeKey = getWordTimeKey(leftTimes[timeOffset], leftTimes[timeOffset + 1u]);
  `:`
  let timeBits = leftTimes[leftTimesOffset + index];
  if (!isFiniteTimeBits(timeBits)) { return; }
  let timeKey = getTimeLaneOrderKey(timeBits);
  `}
  let upper = upperBoundCompactTimes(first, last, timeKey);
  if (upper == first) { return; }
  let candidateIndex = upper - 1u;
  ${d&&f?`
  let keyOffset = compactTimesOffset + 2u * candidateIndex;
  let candidateKey = vec2<u32>(compactTimes[keyOffset + 1u], compactTimes[keyOffset]);
  let tolerance = vec2<u32>(
    toleranceWords[toleranceWordsOffset + 1u], toleranceWords[toleranceWordsOffset]
  );
  if (!isLessOrEqualUint64(subtractUint64(timeKey, candidateKey), tolerance)) { return; }
  `:d?`
  let candidateKey = compactTimes[compactTimesOffset + candidateIndex];
  if (!withinTolerance(timeBits, timeKey, candidateKey, toleranceWords[toleranceWordsOffset])) {
    return;
  }
  `:``}
  candidates[candidatesOffset + index] = candidateIndex;
`})}function P(e,t,{leftTimestamps:n,leftSourceIds:r,rightSourceIds:i,output:a},o,s){let{rightRows:c,validity:l,leftIds:u,rightIds:d}=a;return S(e,{id:`${t}-publish`,operation:O,invocationCount:n.length,bindings:[...o?[x(`candidates`,o)]:[],...s?[x(`compactRows`,s)]:[],...r?[x(`leftSourceIds`,r)]:[],...i&&o?[x(`rightSourceIds`,i)]:[],x(`rightRows`,c,`read_write`),x(`validity`,l,`read_write`),...u?[x(`leftIds`,u,`read_write`)]:[],...d?[x(`rightIds`,d,`read_write`)]:[]],body:`
  var rightRow = 0xffffffffu;
  ${d?`var rightId = 0xffffffffu;`:``}
  ${o?`
  let candidateIndex = candidates[candidatesOffset + index];
  if (candidateIndex != 0xffffffffu) {
    rightRow = compactRows[compactRowsOffset + candidateIndex];
    ${d?`rightId = rightSourceIds[rightSourceIdsOffset + rightRow];`:``}
  }
  `:``}
  rightRows[rightRowsOffset + index] = rightRow;
  validity[validityOffset + index] = select(0u, 1u, rightRow != 0xffffffffu);
  ${u?`leftIds[leftIdsOffset + index] = leftSourceIds[leftSourceIdsOffset + index];`:``}
  ${d?`rightIds[rightIdsOffset + index] = rightId;`:``}
`})}var F=`as-of-join`,I=2147483616,L=(1n<<64n)-1n,R=(2-2**-23)*2**127;function z(t){return typeof t==`bigint`?(e(F,t>=0n&&t<=L,`tolerance must be an unsigned duration in [0, ${L}]; received ${t}`),new Uint32Array([Number(t&4294967295n),Number(t>>32n)])):(g(F,`tolerance`,t,0,R),e(F,t>=0,`tolerance must be non-negative before rounding to float32`),new Float32Array([Math.fround(t)]))}var B=[`float32`,`uint32x2`],V=11,H=104,U=class{id;estimatedCommandNodeCount;inputs;output;constructor(n){let{id:o=F,output:c,temporalContext:l,...d}=r(n,[`id`,`output`,`temporalContext`,`leftTimestamps`,`rightTimestamps`,`leftGroupIds`,`rightGroupIds`,`leftMask`,`rightMask`,`leftSourceIds`,`rightSourceIds`,`parameters`]);this.id=o;let g={id:o,contributor:`GPUAsOfJoin`};e(o,!!c,`output must supply rightRows, validity and status`);let{status:_,...v}=r(c,[`rightRows`,`validity`,`leftIds`,`rightIds`,`status`]);e(o,!!_,`output.status must supply count`),this.inputs=d,this.output={...v,status:i(o,_,[`count`])};let{leftTimestamps:y,rightTimestamps:b,parameters:x}=d;p(y,B,g,`leftTimestamps`);let S=y.format;p(b,[S],g,`rightTimestamps`);let C=y.length,w=b.length;f(o,`leftTimestamps length`,C,0,I),f(o,`rightTimestamps length`,w,0,I);let T=S===`uint32x2`;l&&t(`${o} temporalContext`,l,{encodings:[T?`int64-words`:`float32-relative`]}),e(o,!!d.leftGroupIds==!!d.rightGroupIds,`leftGroupIds and rightGroupIds must be supplied together`),e(o,!!d.leftSourceIds==!!v.leftIds,`leftSourceIds and output.leftIds must be supplied together`),e(o,!!d.rightSourceIds==!!v.rightIds,`rightSourceIds and output.rightIds must be supplied together`);for(let[e,t,n]of[[`leftGroupIds`,d.leftGroupIds,C],[`rightGroupIds`,d.rightGroupIds,w],[`leftMask`,d.leftMask,C],[`rightMask`,d.rightMask,w],[`leftSourceIds`,d.leftSourceIds,C],[`rightSourceIds`,d.rightSourceIds,w]])t!==void 0&&(p(t,[`uint32`],g,e),u(o,e,t,n));x!==void 0&&(p(x,[T?`uint32`:`float32`],g,`parameters`),u(o,`parameters`,x,T?2:1));for(let[e,t,n]of[[`output.rightRows`,v.rightRows,!1],[`output.validity`,v.validity,!1],[`output.leftIds`,v.leftIds,!0],[`output.rightIds`,v.rightIds,!0]])n&&t===void 0||(p(t,[`uint32`],g,e),f(o,`${e} length`,t.length,C,I));p(this.output.status.count,[`uint32`],g,`output.status.count`),u(o,`output.status.count`,this.output.status.count,1);let E=this.getActivePorts();s(o,E.outputs),a(o,E.outputs,E.inputs),h(o,E.outputs,E.inputs);let D=d.rightGroupIds?H:V;this.estimatedCommandNodeCount=C===0?1:w===0?2:5+D,m(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,inputs:n,output:r}=this,i=n.leftTimestamps.length>0&&n.rightTimestamps.length>0;i||l(t,e,[...Object.values(n),...Object.values(this.getOutputViews())]);let a=this.getActivePorts();if(o(e,t,{...a.inputs,...a.outputs}),i){let r=Math.max(n.leftTimestamps.length*Uint32Array.BYTES_PER_ELEMENT,n.rightTimestamps.length*n.rightTimestamps.rowByteLength);c(e.device,t,`join scratch`,r,`reduce left or right timestamp rows`),d(t,`join scratch byteLength`,r,e.device.limits.maxBufferSize)}return M(e,t,{...n,output:r})}getActivePorts(){let{inputs:e,output:t}=this;return e.leftTimestamps.length===0?{inputs:{},outputs:{"output.status.count":t.status.count}}:{inputs:e.rightTimestamps.length===0?{leftSourceIds:e.leftSourceIds}:e,outputs:this.getOutputViews()}}getOutputViews(){let{rightRows:e,validity:t,leftIds:n,rightIds:r,status:i}=this.output;return{"output.rightRows":e,"output.validity":t,"output.leftIds":n,"output.rightIds":r,"output.status.count":i.count}}},W=new Float32Array([0,2,3,5,6,8,9,11,12,14,15,16,1,2,4,6,7,8,10,11,13,14,16,6,11,16]),G=new Uint32Array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,2,2,2]),K=new Float32Array([0,1,2,2,4,5,7,7,9,10,12,14,15]),q=new Uint32Array([0,1,0,0,1,0,1,1,0,1,0,1,0]),J=[new Uint32Array(K.length).fill(1),Uint32Array.from(K,(e,t)=>Number(t!==3&&t!==7)),Uint32Array.from(K,(e,t)=>Number(t%2==0))];function Y(e,t){return(.09+.82*e/16)*t}var X=w({parameters:E,createInputs({world:e}){let t=new Float32Array(2*W.length),n=new Float32Array(2*K.length);return W.forEach((n,r)=>{t.set([Y(n,e.width),.7-.26*G[r]],2*r)}),K.forEach((t,r)=>{let i=t===K[r-1]?.06:0;n.set([Y(t,e.width),.84-.26*q[r]+i],2*r)}),{leftPositions:t,rightPositions:n}},build(e,t){let n=e.allocate(`right-mask`,`uint32`,K.length),r=e.allocate(`tolerance`,`float32`,1),i=e.allocate(`right-rows`,`uint32`,W.length),a=e.allocate(`validity`,`uint32`,W.length);return e.graph.add(new U({leftTimestamps:e.upload(`left-times`,`float32`,W).view,rightTimestamps:e.upload(`right-times`,`float32`,K).view,leftGroupIds:e.upload(`left-groups`,`uint32`,G).view,rightGroupIds:e.upload(`right-groups`,`uint32`,q).view,rightMask:n.view,parameters:r.view,output:{rightRows:i.view,validity:a.view,status:{count:e.allocate(`left-count`,`uint32`,1).view}}})),{outputs:{leftPositions:e.upload(`left-positions`,`float32x2`,t.leftPositions),rightPositions:e.upload(`right-positions`,`float32x2`,t.rightPositions),rightRows:i,validity:a},update(e){r.write(z(e.parameters)),n.write(J[e.rightMask])}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let i=await n(t.rightRows),a=new Uint32Array(i.buffer,i.byteOffset,W.length),o=[];return a.forEach((t,n)=>{t!==4294967295&&o.push(e.leftPositions[2*n],e.leftPositions[2*n+1],e.rightPositions[2*t],e.rightPositions[2*t+1])}),o.length?r(`match-links`,`float32x4`,new Float32Array(o)):null},interaction:T(E,{kind:`pad`,hint:`adjust tolerance and mask`,x:`parameters`,y:`rightMask`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`${e.parameters} ticks · ${E[1].options?.[e.rightMask]}`})}),draw:({outputs:e,extra:t})=>[{layer:`dots`,context:!0,positions:e.rightPositions,radius:3.5},{layer:`dots`,context:!0,positions:e.leftPositions,radius:2.5},...t?[{layer:`lines`,segments:t,radius:1.5}]:[],{layer:`dots`,positions:e.leftPositions,values:e.validity,range:[0,1],ramp:`sequential`,fade:!0,radius:3}]});export{X as default};