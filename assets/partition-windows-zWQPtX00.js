import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,I as r,N as i,O as a,_ as o,j as s,v as c,w as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as u}from"./temporal-context-xddVhAJD.js";import{t as d}from"./validate-writable-import-handles-G4nkyxoD.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./gpu-scan-DYqXBYCv.js";import{t as v}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{f as y}from"./wgsl-common-BKrfDSni.js";import{d as b,s as x}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as S}from"./time-window-classify-node-6zntrV32.js";import{t as C}from"./exact-float32-product-wgsl-xcsNQi7t.js";import{n as w}from"./uint64-wgsl-j3I60ZlC.js";import{n as T}from"./define-run-CmSjKmXo.js";import{a as E}from"./pointer-overlay-BrluZLp7.js";import{Oh as D}from"./entry-preview-BpX85BBF.js";var O=`partition-windows`,k=2**20;function A(e=1,t=1){return o(O,`lagOffset`,e,0),o(O,`leadOffset`,t,0),new Uint32Array([e,t])}var j=`
const ACCUMULATOR_WORD_COUNT: u32 = 10u;
const PREFIX_WORD_COUNT: u32 = 11u;
`,M=`
alias WindowTotal = array<u32, 10>;
const SIGN_BIT: u32 = 0x80000000u;
`,N=Array.from({length:10},(e,t)=>`prefixInput[prefixRow + ${t}u]`),P=`
${y}
const NULL_VALUE_BITS: u32 = 0x7fc00000u;
`;function F(e){return`
${P}
fn readObservationBits(sourceRow: u32) -> u32 {
  let valueBits = observations[observationsOffset + sourceRow];
  let isPresent = ${e?`observationValidity[observationValidityOffset + sourceRow] != 0u`:`true`};
  return select(NULL_VALUE_BITS, valueBits, isPresent && isFiniteValueBits(valueBits));
}
`}var I={declarations:`
${j}
${M}
${w}
${C(10)}
`,body:`
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let valueBits = readObservationBits(sourceRow);
  let hasValue = isFiniteValueBits(valueBits);
  var total: WindowTotal;
  if (hasValue) {
    // A binary32 value is significand * 2^(shift - 149), including subnormals.
    addExactShiftedMagnitude(&total, vec3u(getExactFloat32Significand(valueBits), 0u, 0u),
      getExactFloat32Shift(valueBits), (valueBits & SIGN_BIT) != 0u);
  }
  let destination = prefixOutputOffset + index * PREFIX_WORD_COUNT;
  for (var wordIndex = 0u; wordIndex < ACCUMULATOR_WORD_COUNT; wordIndex++) {
    prefixOutput[destination + wordIndex] = total[wordIndex];
  }
  prefixOutput[destination + ACCUMULATOR_WORD_COUNT] = u32(hasValue);
`},L={declarations:`
${j}
override WINDOW_STRIDE: u32;
`,body:`
  let currentRow = prefixInputOffset + index * PREFIX_WORD_COUNT;
  let destination = prefixOutputOffset + index * PREFIX_WORD_COUNT;
  let canMerge = partitionPositions[partitionPositionsOffset + index] >= WINDOW_STRIDE;
  if (canMerge) {
    // Each input already covers up to WINDOW_STRIDE trailing rows in this partition.
    let precedingRow = currentRow - WINDOW_STRIDE * PREFIX_WORD_COUNT;
    var carry = 0u;
    for (var wordIndex = 0u; wordIndex < ACCUMULATOR_WORD_COUNT; wordIndex++) {
      let currentWord = prefixInput[currentRow + wordIndex];
      let precedingWord = prefixInput[precedingRow + wordIndex];
      let partial = currentWord + precedingWord;
      let combined = partial + carry;
      carry = u32(partial < currentWord || combined < partial);
      prefixOutput[destination + wordIndex] = combined;
    }
    prefixOutput[destination + ACCUMULATOR_WORD_COUNT] =
      prefixInput[currentRow + ACCUMULATOR_WORD_COUNT] |
      prefixInput[precedingRow + ACCUMULATOR_WORD_COUNT];
  } else {
    for (var wordIndex = 0u; wordIndex < PREFIX_WORD_COUNT; wordIndex++) {
      prefixOutput[destination + wordIndex] = prefixInput[currentRow + wordIndex];
    }
  }
`},R={declarations:`
${j}
${M}
${P}
${w}

fn roundWindowTotal(total: ptr<function, WindowTotal>) -> u32 {
  let signBit = (*total)[ACCUMULATOR_WORD_COUNT - 1u] & SIGN_BIT;
  if (signBit != 0u) {
    var carry = 1u;
    for (var wordIndex = 0u; wordIndex < ACCUMULATOR_WORD_COUNT; wordIndex++) {
      let word = (*total)[wordIndex];
      (*total)[wordIndex] = ~word + carry;
      carry = u32(word == 0u && carry != 0u);
    }
  }

  var highestBit = 0u;
  for (var wordLimit = ACCUMULATOR_WORD_COUNT; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*total)[wordIndex];
    if (word != 0u) {
      highestBit = 32u * wordIndex + firstLeadingBit(word);
      break;
    }
  }
  // One integer unit is one subnormal quantum. Subnormal results need no rounding.
  if (highestBit < 23u) { return signBit | (*total)[0u]; }
  if (highestBit >= 277u) { return signBit | 0x7f800000u; }

  let shift = highestBit - 23u;
  let wordIndex = shift / 32u;
  let wordPair = vec2u((*total)[wordIndex + 1u], (*total)[wordIndex]);
  var significand = shiftRightUint64(wordPair, shift % 32u).y;
  if (shift > 0u) {
    let guardPosition = shift - 1u;
    let guardWord = guardPosition / 32u;
    let guardBit = 1u << (guardPosition % 32u);
    let guard = ((*total)[guardWord] & guardBit) != 0u;
    var sticky = ((*total)[guardWord] & (guardBit - 1u)) != 0u;
    // contract-allow: single-invocation sticky bits occupy at most ten accumulator words.
    for (var lowerWord = 0u; lowerWord < guardWord; lowerWord++) {
      sticky = sticky || (*total)[lowerWord] != 0u;
    }
    significand += u32(guard && (sticky || (significand & 1u) != 0u));
  }
  if (significand == 0x1000000u) {
    highestBit++;
    significand >>= 1u;
  }
  // The exponent becomes 255 when a carry crosses the largest finite exponent.
  return signBit | ((highestBit - 22u) << 23u) | (significand & 0x7fffffu);
}
`,body:`
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let partitionPosition = partitionPositions[partitionPositionsOffset + index];
  let peerPosition = peerPositions[peerPositionsOffset + index];
  rankOutput[rankOutputOffset + sourceRow] = partitionPosition - peerPosition + 1u;

  let prefixRow = prefixInputOffset + index * PREFIX_WORD_COUNT;
  var sumBits = NULL_VALUE_BITS;
  if (prefixInput[prefixRow + ACCUMULATOR_WORD_COUNT] != 0u) {
    // Initialize every limb directly before rounding dynamically indexes the array.
    var total = array<u32, 10>(
      ${N.join(`,
      `)}
    );
    sumBits = roundWindowTotal(&total);
  }
  sumOutput[sumOutputOffset + sourceRow] = sumBits;
  validityOutput[validityOutputOffset + 3u * sourceRow + 2u] = u32(isFiniteValueBits(sumBits));
`},z=`GPUPartitionWindows`;function B(e,t,n=`read`){return{name:e,view:t,type:`u32`,access:n}}function V(e,t,n){let{timestamps:r,timestampValidity:i,partitionIds:a,values:o,observationValidity:s,parameters:c,output:l}=n,u=r.length,d=()=>x(e,{id:`${t}-count`,operation:z,invocationCount:1,bindings:[b(`countOutput`,l.status.count,`read_write`)],declarations:`override ROW_COUNT: u32;`,constants:{ROW_COUNT:u},body:`countOutput[countOutputOffset] = ROW_COUNT;`});if(u===0)return[d()];let p=(n,r=u)=>f(e,`${t}-internal-${n}`,`uint32`,r),m=r.format===`uint32x2`,h=p(`original-rows`),g=p(`time-low`),C=m?p(`time-high`):void 0,w=m&&i?p(`time-null`):void 0,T=[x(e,{id:`${t}-keys`,operation:z,invocationCount:u,bindings:[B(`timeWords`,r),...i?[b(`timestampValidity`,i)]:[],b(`originalRows`,h,`read_write`),b(`timeLow`,g,`read_write`),...C?[b(`timeHigh`,C,`read_write`)]:[],...w?[b(`timeNull`,w,`read_write`)]:[]],declarations:m?``:y+S,body:`
  originalRows[originalRowsOffset + index] = index;
  let isPresent = ${i?`timestampValidity[timestampValidityOffset + index] != 0u`:`true`};
  ${m?`
  let timeOffset = timeWordsOffset + 2u * index;
  timeLow[timeLowOffset + index] = select(0u, timeWords[timeOffset], isPresent);
  timeHigh[timeHighOffset + index] = select(0u, timeWords[timeOffset + 1u] ^ 0x80000000u, isPresent);
  ${w?`timeNull[timeNullOffset + index] = u32(!isPresent);`:``}
  `:`
  let timeBits = timeWords[timeWordsOffset + index];
  timeLow[timeLowOffset + index] =
    select(0xffffffffu, getTimeLaneOrderKey(timeBits), isPresent && isFiniteValueBits(timeBits));
  `}
`})],{nodes:E,sortedIndices:D,sortedPrimaryKeys:O}=v(e,{id:`${t}-internal-order`,operation:z,indices:h,indicesAreIdentity:!0,keys:[{view:a},...w?[{view:w,keyBits:1}]:[],...C?[{view:C}]:[],{view:g}]});T.push(...E);let k=p(`ones`),A=p(`partition-starts`),j=p(`peer-starts`),M=p(`partition-positions`),N=p(`peer-positions`);T.push(x(e,{id:`${t}-boundaries`,operation:z,invocationCount:u,bindings:[b(`sortedPartitions`,O),b(`sortedRows`,D),b(`timeLow`,g),...C?[b(`timeHigh`,C)]:[],...w?[b(`timeNull`,w)]:[],b(`ones`,k,`read_write`),b(`partitionStarts`,A,`read_write`),b(`peerStarts`,j,`read_write`)],body:`
  var startsPartition = true;
  var startsPeerGroup = true;
  if (index > 0u) {
    startsPartition = sortedPartitions[sortedPartitionsOffset + index] !=
      sortedPartitions[sortedPartitionsOffset + index - 1u];
    let sourceRow = sortedRows[sortedRowsOffset + index];
    let previousRow = sortedRows[sortedRowsOffset + index - 1u];
    startsPeerGroup = startsPartition ||
      timeLow[timeLowOffset + sourceRow] != timeLow[timeLowOffset + previousRow]
      ${C?`|| timeHigh[timeHighOffset + sourceRow] != timeHigh[timeHighOffset + previousRow]`:``}
      ${w?`|| timeNull[timeNullOffset + sourceRow] != timeNull[timeNullOffset + previousRow]`:``};
  }
  ones[onesOffset + index] = 1u;
  partitionStarts[partitionStartsOffset + index] = u32(startsPartition);
  peerStarts[peerStartsOffset + index] = u32(startsPeerGroup);
`}),...new _({id:`${t}-internal-partition-positions`,input:k,segmentFlags:A,output:M,mode:`exclusive`}).getCommandNodes(e),...new _({id:`${t}-internal-peer-positions`,input:k,segmentFlags:j,output:N,mode:`exclusive`}).getCommandNodes(e));let P=u*11,V=p(`prefix-first`,P),H=u>1?p(`prefix-second`,P):V,U=[B(`observations`,o),...s?[b(`observationValidity`,s)]:[]],W=F(!!s),G=V,K=H;T.push(x(e,{id:`${t}-prefix-initialize`,operation:z,invocationCount:u,bindings:[b(`sortedRows`,D),...U,b(`prefixOutput`,V,`read_write`)],...I,declarations:I.declarations+W}));for(let n=1;n<u;n*=2)T.push(x(e,{id:`${t}-prefix-stride-${n}`,operation:z,invocationCount:u,bindings:[b(`partitionPositions`,M),b(`prefixInput`,G),b(`prefixOutput`,K,`read_write`)],constants:{WINDOW_STRIDE:n},...L})),[G,K]=[K,G];return T.push(x(e,{id:`${t}-publish-neighbors`,operation:z,invocationCount:u,bindings:[b(`sortedRows`,D),b(`sortedPartitions`,O),...U,...c?[b(`offsetParameters`,c)]:[],B(`lagOutput`,l.lag,`read_write`),B(`leadOutput`,l.lead,`read_write`),b(`validityOutput`,l.validity,`read_write`)],declarations:`
${W}

fn readNeighborValue(neighborIndex: u32, partitionId: u32) -> u32 {
  if (sortedPartitions[sortedPartitionsOffset + neighborIndex] != partitionId) {
    return NULL_VALUE_BITS;
  }
  return readObservationBits(sortedRows[sortedRowsOffset + neighborIndex]);
}
`,body:`
  let sourceRow = sortedRows[sortedRowsOffset + index];
  let partitionId = sortedPartitions[sortedPartitionsOffset + index];
  let lagDistance = ${c?`offsetParameters[offsetParametersOffset]`:`1u`};
  let leadDistance = ${c?`offsetParameters[offsetParametersOffset + 1u]`:`1u`};
  var lagBits = NULL_VALUE_BITS;
  var leadBits = NULL_VALUE_BITS;
  if (lagDistance <= index) {
    lagBits = readNeighborValue(index - lagDistance, partitionId);
  }
  // Check the distance before adding so even the largest uint32 offset cannot wrap.
  if (leadDistance < INVOCATION_COUNT - index) {
    leadBits = readNeighborValue(index + leadDistance, partitionId);
  }
  lagOutput[lagOutputOffset + sourceRow] = lagBits;
  leadOutput[leadOutputOffset + sourceRow] = leadBits;
  let validityRow = validityOutputOffset + 3u * sourceRow;
  validityOutput[validityRow] = u32(isFiniteValueBits(lagBits));
  validityOutput[validityRow + 1u] = u32(isFiniteValueBits(leadBits));
`}),x(e,{id:`${t}-publish-rank-and-total`,operation:z,invocationCount:u,bindings:[b(`sortedRows`,D),b(`partitionPositions`,M),b(`peerPositions`,N),b(`prefixInput`,G),b(`rankOutput`,l.rank,`read_write`),B(`sumOutput`,l.sum,`read_write`),b(`validityOutput`,l.validity,`read_write`)],...R}),d()),T}var H=[`float32`,`uint32x2`],U=105,W=class{id;estimatedCommandNodeCount;inputs;output;constructor(t){let{id:n=O,temporalContext:r,output:a,...f}=p(t,[`id`,`temporalContext`,`partitionIds`,`timestamps`,`timestampValidity`,`values`,`observationValidity`,`parameters`,`output`]);this.id=n,this.inputs=f;let h={id:n,contributor:`GPUPartitionWindows`};e(n,!!a,`output must supply rank, lag, lead, sum, validity and status`);let{status:_,...v}=p(a,[`rank`,`lag`,`lead`,`sum`,`validity`,`status`]);e(n,!!_,`output.status must supply count`),this.output={...v,status:m(n,_,[`count`])};let{timestamps:y,timestampValidity:b,partitionIds:x,values:S,observationValidity:C,parameters:w}=f;s(y,H,h,`timestamps`);let T=y.length;o(n,`timestamps length`,T,0,k);let E=y.format===`uint32x2`;r&&u(`${n} temporalContext`,r,{encodings:[E?`int64-words`:`float32-relative`]});for(let[e,t,r,a,o]of[[`partitionIds`,x,[`uint32`],T,!1],[`timestampValidity`,b,[`uint32`],T,!0],[`values`,S,[`float32`],T,!1],[`observationValidity`,C,[`uint32`],T,!0],[`parameters`,w,[`uint32`],2,!0]])o&&t===void 0||(s(t,r,h,e),i(n,e,t,a));let D=this.getOutputViews();for(let[e,t,r]of[[`output.rank`,D[`output.rank`],[`uint32`]],[`output.lag`,D[`output.lag`],[`float32`]],[`output.lead`,D[`output.lead`],[`float32`]],[`output.sum`,D[`output.sum`],[`float32`]],[`output.validity`,D[`output.validity`],[`uint32x3`]]])s(t,r,h,e),o(n,`${e} length`,t.length,T,k);if(s(this.output.status.count,[`uint32`],h,`output.status.count`),i(n,`output.status.count`,this.output.status.count,1),T>0)g(n,D),d(n,D,f),l(n,D,f);else{let{"output.status.count":t,...r}=D,i=G(t),a=t.byteOffset+t.rowByteLength;for(let[o,s]of Object.entries({...f,...r})){if(!s||s.length===0||G(s)!==i)continue;let r=s.byteOffset+s.length*s.rowByteLength;e(n,a<=s.byteOffset||r<=t.byteOffset,`output.status.count and ${o} logical byte ranges must not overlap`)}}let A=E?b?4:3:2;this.estimatedCommandNodeCount=T===0?1:6+A*U+22+Math.ceil(Math.log2(T)),c(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:r,inputs:i,output:o}=this,s=i.timestamps.length,c=this.getOutputViews();if(s===0)n(r,e,[...Object.values(i),...Object.values(c)]),h(e,r,{"output.status.count":o.status.count});else{h(e,r,{...i,...c});let n=s*11*Uint32Array.BYTES_PER_ELEMENT;t(e.device,r,`running-total scratch`,n,`reduce the timestamp row count`),a(r,`running-total scratch byteLength`,n,e.device.limits.maxBufferSize);let o=i.timestamps.format===`uint32x2`&&i.timestampValidity||i.observationValidity&&i.parameters;a(r,`window storage bindings`,o?8:7,e.device.limits.maxStorageBuffersPerShaderStage)}return V(e,r,{...i,output:o})}getOutputViews(){let{rank:e,lag:t,lead:n,sum:r,validity:i,status:a}=this.output;return{"output.rank":e,"output.lag":t,"output.lead":n,"output.sum":r,"output.validity":i,"output.status.count":a.count}}};function G(e){let t=r(e),n=`handle`in t?t.handle:void 0;return typeof n==`object`&&n||typeof n==`function`?n:t}var K=Uint32Array.of(7,2,7,3,7,7,2,7,7,4294967295,4294967295,7),q=Float32Array.of(2,-1e3,-0,4,0,2,1,NaN,1/0,5,2,-1/0),J=Uint32Array.of(1,0,1,1,1,1,1,1,1,1,1,1),Y=Float32Array.of(5,8,NaN,NaN,2,-1,3,4,NaN,11,-3,6),X=K.length,Z=[-4,12],Q=[.05,.55,.47,.87],$=[.53,.55,.95,.87],ee=[.05,.2,.47,.43],te=[.53,.2,.95,.43],ne=T({parameters:D,createInputs:()=>void 0,build(e){let t=e.upload(`observations`,`float32`,Y),n=e.allocate(`offsets`,`uint32`,2),r=e.allocate(`rank`,`uint32`,X),i=e.allocate(`lag`,`float32`,X),a=e.allocate(`lead`,`float32`,X),o=e.allocate(`sum`,`float32`,X);return e.graph.add(new W({partitionIds:e.upload(`partition-ids`,`uint32`,K).view,timestamps:e.upload(`timestamps`,`float32`,q).view,timestampValidity:e.upload(`timestamp-validity`,`uint32`,J).view,values:t.view,parameters:n.view,output:{rank:r.view,lag:i.view,lead:a.view,sum:o.view,validity:e.allocate(`validity`,`uint32x3`,X).view,status:{count:e.allocate(`count`,`uint32`,1).view}}})),{outputs:{observations:t,rank:r,lag:i,lead:a,sum:o,rowPositions:e.upload(`row-positions`,`float32`,Float32Array.from(K,(e,t)=>(t+.5)/X))},update({lagOffset:e,leadOffset:t}){n.write(A(e,t))}}},interaction:E(D,{kind:`pad`,hint:`adjust row offsets`,x:`lagOffset`,y:`leadOffset`,decorate:({lagOffset:e,leadOffset:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Lag ${e} · Lead ${t} rows`})}),draw:({outputs:e,world:t,theme:n})=>[...[Q,$].map(t=>({layer:`chart`,kind:`bars`,context:!0,values:e.observations,range:Z,panel:t})),{layer:`chart`,kind:`scatter`,values:e.lag,xValues:e.rowPositions,range:Z,panel:Q,radius:7,color:[...n.categories[0],1]},{layer:`chart`,kind:`scatter`,values:e.lead,xValues:e.rowPositions,range:Z,panel:$,radius:7,color:[...n.categories[0],1]},{layer:`chart`,kind:`bars`,values:e.rank,range:[0,8],ramp:`sequential`,panel:ee},{layer:`chart`,kind:`scatter`,values:e.sum,xValues:e.rowPositions,range:[-4,18],panel:te},{layer:`text`,labels:[{text:`Lag`,at:[.05*t.width,.93*t.height],anchor:`left`},{text:`Lead`,at:[.53*t.width,.93*t.height],anchor:`left`},{text:`Rank`,at:[.05*t.width,.49*t.height],anchor:`left`},{text:`Running sum`,at:[.53*t.width,.49*t.height],anchor:`left`}]}]});export{ne as default};