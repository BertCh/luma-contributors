import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,M as r,N as i,O as a,_ as o,j as s,v as c,w as l,x as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as d,r as f}from"./construction-snapshot-DoJVhTks.js";import{a as p,i as m,s as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as g}from"./gpu-indexed-mesh-DbjwLq6N.js";import{t as _}from"./gpu-scan-DYqXBYCv.js";import{b as v,c as y,d as b,m as x,s as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as C}from"./spatial-context-DmS4L1rK.js";import{t as w}from"./indexed-mesh-cartesian-frame-CqFbQEpn.js";import{t as T}from"./stable-lexicographic-index-sort-ClOq9Obb.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{pr as O}from"./entry-preview-BpX85BBF.js";var k=`GPUMeshWeld`,A=`GPUMeshExpansion`;function j(e,t){m(e,{"output.status.count":t.count,"output.status.requiredCount":t.requiredCount,"output.status.invalidCount":t.invalidCount}),m(e,{"output.status.overflow":t.overflow,"output.status.complete":t.complete})}function M(e,t,n,r){return v(e,`${t}-internal-${n}`,`uint32`,r)}function N(e,t,n,r,i){return new _({id:`${t}-internal-${n}`,input:r,output:i,mode:`inclusive`}).getCommandNodes(e)}function P(e,t,n=`read`){return{name:e,view:t,type:`u32`,access:n}}var ee=`
fn copyMeshPosition(sourceRow: u32, destinationRow: u32) {
  let sourceWord = inputPositionsOffset + sourceRow * 3u;
  let destinationWord = outputPositionsOffset + destinationRow * 3u;
  outputPositions[destinationWord] = inputPositions[sourceWord];
  outputPositions[destinationWord + 1u] = inputPositions[sourceWord + 1u];
  outputPositions[destinationWord + 2u] = inputPositions[sourceWord + 2u];
}
`,te=`
fn getMeshCompactRow(sourceRow: u32) -> u32 {
  let prefix = eligiblePrefix[eligiblePrefixOffset + sourceRow];
  var previous = 0u;
  if (sourceRow > 0u) {
    previous = eligiblePrefix[eligiblePrefixOffset + sourceRow - 1u];
  }
  if (prefix == previous) { return 0xffffffffu; }
  return prefix - 1u;
}
`;function F(e,t,n,r,i,a,o,s){let c=o?`acceptedPrefix[acceptedPrefixOffset + ${o.length-1}u]`:`0u`,l=s?`eligiblePrefix[eligiblePrefixOffset + ${s.eligiblePrefix.length-1}u]`:`accepted`,u=s?`vertexPrefix[vertexPrefixOffset + ${s.vertexPrefix.length-1}u]`:`0u`,d=[b(`inputInfo`,i),...o?[b(`acceptedPrefix`,o)]:[],...s?[b(`eligiblePrefix`,s.eligiblePrefix)]:[]],f=`
let accepted = ${c};
let retained = min(${l}, ${a}u);
let rejected = inputInfo[inputInfoOffset] - accepted;
`;return[S(e,{id:`${t}-counts`,operation:n,variant:`compact-face-counts`,invocationCount:1,bindings:[...d,b(`count`,r.count,`read_write`),b(`requiredCount`,r.requiredCount,`read_write`),b(`invalidCount`,r.invalidCount,`read_write`)],body:`${f}
count[countOffset] = retained;
requiredCount[requiredCountOffset] = accepted;
invalidCount[invalidCountOffset] = rejected;
`}),S(e,{id:`${t}-complete`,operation:n,variant:`compact-face-complete`,invocationCount:1,bindings:[...d,...s?[b(`vertexPrefix`,s.vertexPrefix)]:[],b(`overflow`,r.overflow,`read_write`),b(`complete`,r.complete,`read_write`)],body:`${f}
let didOverflow = retained < accepted || ${u} > ${s?.vertexCapacity??0}u;
overflow[overflowOffset] = u32(didOverflow);
complete[completeOffset] = u32(!didOverflow && rejected == 0u && inputInfo[inputInfoOffset + 1u] == 1u);
`})]}var I=8388607,L=3728270,R=3*L,z=`gpu-mesh-weld`;function B(e){return V(z,e)}function V(e,t){return u(e,`weldTolerance`,t,2**-126,34028234663852886e22),Float32Array.of(t)}var H=[`count`,`requiredCount`,`overflow`,`complete`];function U(e,t){let n=C(e,t.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});return w(e,t,n),n}function W(e,t,n){s(n,[`float32x3`],`${e} ${t}`,e);let r=n.length/3;return o(e,`${t}.length / 3 (triangle capacity)`,r,0,L,`GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES`),r}function G(e,t,n,r){o(e,`${t}.positions.length`,n.length,0,R,`GPU_MESH_CONVERSION_MAXIMUM_VERTICES`),o(e,`${t}.triangles.length`,r.length,0,L,`GPU_MESH_CONVERSION_MAXIMUM_TRIANGLES`)}function K(t,n,r){e(t,r!=null,`${n} must give one packed uint32 row`),s(r,[`uint32`],`${t} ${n}`,t),i(t,n,r,1)}function q(e,n,r){let i=r*Uint32Array.BYTES_PER_ELEMENT;o(n,`mesh scratch allocation byteLength`,i,0,e.device.limits.maxBufferSize,`device maxBufferSize`),t(e.device,n,`mesh scratch`,i,`reduce the input capacities`)}function J(e,t,r,i){n(t,e,r),p(e,t,i)}function ne(e,t,n,r){a(t,`storage bindings per kernel`,n,e.device.limits.maxStorageBuffersPerShaderStage,`device maxStorageBuffersPerShaderStage`);let i=r>0?256:y(1);x(e,{id:t,operation:t,bindings:[],invocationCount:Math.max(1,r),workgroupSize:i})}var re=24,ie=197,ae=`
const KEY_BIAS: u32 = ${I}u;
const EXCLUDED_KEY: u32 = 0xffffffu;

fn quantizeMeshCoordinate(positionBits: u32, spacingBits: u32) -> u32 {
  let positionExponent = (positionBits >> 23u) & 0xffu;
  let spacingExponent = (spacingBits >> 23u) & 0xffu;
  if (positionExponent == 255u) { return EXCLUDED_KEY; }
  let exponentDifference = i32(max(positionExponent, 1u)) - i32(spacingExponent);
  if (exponentDifference < -1) { return KEY_BIAS; }
  // With normalized significands a shift of 24 or more implies magnitude > 2^23.
  if (exponentDifference > 23) { return EXCLUDED_KEY; }

  let positionMantissa = (positionBits & 0x7fffffu) | select(0x800000u, 0u, positionExponent == 0u);
  let spacingMantissa = (spacingBits & 0x7fffffu) | 0x800000u;
  var magnitude = 0u;
  if (exponentDifference == -1) {
    // The quotient is in [0, 1). Exactly one half rounds to zero.
    magnitude = u32(positionMantissa > spacingMantissa);
  } else {
    magnitude = positionMantissa / spacingMantissa;
    var remainder = positionMantissa - magnitude * spacingMantissa;
    // contract-allow: single-invocation The exponent difference above bounds this to 23 bit steps.
    for (var shift = 0; shift < exponentDifference; shift++) {
      remainder *= 2u;
      let nextBit = u32(remainder >= spacingMantissa);
      remainder -= nextBit * spacingMantissa;
      magnitude = 2u * magnitude + nextBit;
    }
    let twiceRemainder = 2u * remainder;
    if (twiceRemainder > spacingMantissa ||
        (twiceRemainder == spacingMantissa && (magnitude & 1u) != 0u)) {
      magnitude++;
    }
  }
  if (magnitude > KEY_BIAS) { return EXCLUDED_KEY; }
  return select(KEY_BIAS + magnitude, KEY_BIAS - magnitude, (positionBits >> 31u) != 0u);
}

fn getInputCornerKey(corner: u32, spacingBits: u32) -> vec3u {
  let word = inputPositionsOffset + corner * 3u;
  return vec3u(
    quantizeMeshCoordinate(inputPositions[word], spacingBits),
    quantizeMeshCoordinate(inputPositions[word + 1u], spacingBits),
    quantizeMeshCoordinate(inputPositions[word + 2u], spacingBits)
  );
}
fn storeCornerKey(corner: u32, key: vec3u) {
  xKeys[xKeysOffset + corner] = key.x;
  yKeys[yKeysOffset + corner] = key.y;
  zKeys[zKeysOffset + corner] = key.z;
  sourceOrder[sourceOrderOffset + corner] = corner;
}
`;function oe(e,t,n,r,i,a){let o=k,s=(n,r)=>M(e,t,n,r),c=(n,r)=>S(e,{id:`${t}-${n}`,operation:o,variant:n,...r}),l=n.status,u=[[`candidateOverflow`,l.candidateOverflow],[`unresolvedCount`,l.unresolvedCount],[`precisionCullCount`,l.precisionCullCount],[`sourceComplete`,l.complete]].flatMap(([e,t])=>t?[b(e,t)]:[]),d=a>0?8:4+u.length,f=a*3;ne(e,t,d,f);let p=s(`input-info`,2),m=u.map(({name:e})=>` || ${e}[${e}Offset] ${e===`sourceComplete`?`!= 1u`:`!= 0u`}`).join(``),g=[c(`input-status`,{invocationCount:1,bindings:[b(`sourceCount`,l.count),b(`sourceRequiredCount`,l.requiredCount),b(`sourceOverflow`,l.overflow),...u,b(`inputInfo`,p,`read_write`)],body:`
let reported = sourceCount[sourceCountOffset];
let live = min(reported, ${a}u);
let lost = live != reported || reported != sourceRequiredCount[sourceRequiredCountOffset] ||
  sourceOverflow[sourceOverflowOffset] != 0u${m};
inputInfo[inputInfoOffset] = live;
inputInfo[inputInfoOffset + 1u] = u32(!lost);
`})],_=r.positions.length,v=r.triangles.length,y=e=>c(`vertex-counts`,{invocationCount:1,bindings:[...e?[b(`vertexPrefix`,e)]:[],b(`vertexCount`,r.status.vertexCount,`read_write`),b(`requiredVertexCount`,r.status.requiredVertexCount,`read_write`),b(`approximation`,r.status.approximation,`read_write`)],body:`
let requiredVertices = ${e?`vertexPrefix[vertexPrefixOffset + ${e.length-1}u]`:`0u`};
vertexCount[vertexCountOffset] = min(requiredVertices, ${_}u);
requiredVertexCount[requiredVertexCountOffset] = requiredVertices;
approximation[approximationOffset] = 1u;
`});if(a===0)return g.push(y(),...F(e,t,o,r.status,p,v)),g;let{parameters:x,nodes:C}=h(e,`${t}-internal-parameters`,i),w=s(`x-keys`,f),E=s(`y-keys`,f),D=s(`z-keys`,f),O=s(`source-order`,f),A=s(`accepted-flags`,a);g.push(...C,c(`keys`,{invocationCount:a,bindings:[P(`inputPositions`,n.positions),{...b(`settings`,x),type:`u32`},b(`inputInfo`,p),b(`xKeys`,w,`read_write`),b(`yKeys`,E,`read_write`),b(`zKeys`,D,`read_write`),b(`sourceOrder`,O,`read_write`),b(`acceptedFlags`,A,`read_write`)],declarations:ae,body:`
let firstCorner = index * 3u;
let spacingBits = settings[settingsOffset];
let validSpacing = spacingBits >= 0x00800000u && spacingBits < 0x7f800000u;
let excluded = vec3u(EXCLUDED_KEY);
var firstKey = excluded;
var secondKey = excluded;
var thirdKey = excluded;
if (index < inputInfo[inputInfoOffset] && validSpacing) {
  firstKey = getInputCornerKey(firstCorner, spacingBits);
  secondKey = getInputCornerKey(firstCorner + 1u, spacingBits);
  thirdKey = getInputCornerKey(firstCorner + 2u, spacingBits);
}
let accepted = all(firstKey != excluded) && all(secondKey != excluded) && all(thirdKey != excluded);
acceptedFlags[acceptedFlagsOffset + index] = u32(accepted);
storeCornerKey(firstCorner, select(excluded, firstKey, accepted));
storeCornerKey(firstCorner + 1u, select(excluded, secondKey, accepted));
storeCornerKey(firstCorner + 2u, select(excluded, thirdKey, accepted));
`}));let j=T(e,{id:`${t}-internal-key-order`,operation:o,indices:O,indicesAreIdentity:!0,keys:[w,E,D].map(e=>({view:e,keyBits:re}))});g.push(...j.nodes);let I=s(`vertex-flags`,f),L=s(`vertex-prefix`,f),R=s(`corner-vertices`,f),z=b(`sortedOrder`,j.sortedIndices);g.push(c(`mark-vertices`,{invocationCount:f,bindings:[z,b(`xKeys`,w),b(`yKeys`,E),b(`zKeys`,D),b(`vertexFlags`,I,`read_write`)],declarations:`
fn getSortedCornerKey(sortedRow: u32) -> vec3u {
  let corner = sortedOrder[sortedOrderOffset + sortedRow];
  return vec3u(xKeys[xKeysOffset + corner], yKeys[yKeysOffset + corner], zKeys[zKeysOffset + corner]);
}
`,body:`
let key = getSortedCornerKey(index);
var startsGroup = key.x != 0xffffffu;
if (startsGroup && index > 0u) {
  startsGroup = any(key != getSortedCornerKey(index - 1u));
}
vertexFlags[vertexFlagsOffset + index] = u32(startsGroup);
`}),...N(e,t,`vertex-scan`,I,L),c(`scatter-vertices`,{invocationCount:f,bindings:[z,b(`vertexPrefix`,L),b(`cornerVertices`,R,`read_write`),..._?[b(`vertexFlags`,I),P(`inputPositions`,n.positions),P(`outputPositions`,r.positions,`read_write`),b(`vertexSourceRows`,r.vertexSourceRows,`read_write`)]:[]],declarations:_?ee:``,body:`
let sourceCorner = sortedOrder[sortedOrderOffset + index];
let vertex = vertexPrefix[vertexPrefixOffset + index] - 1u;
// Only accepted faces read the IDs of their corners. Excluded corners own no vertex group.
cornerVertices[cornerVerticesOffset + sourceCorner] = vertex;
${_?`
if (vertexFlags[vertexFlagsOffset + index] == 1u && vertex < ${_}u) {
  copyMeshPosition(sourceCorner, vertex);
  vertexSourceRows[vertexSourceRowsOffset + vertex] = sourceCorner;
}`:``}
`}));let B=s(`eligible-flags`,a),V=s(`eligible-prefix`,a),H=s(`accepted-prefix`,a),U=[b(`cornerVertices`,R)],W=`
fn getWeldedFace(sourceTriangle: u32) -> vec3u {
  let word = cornerVerticesOffset + sourceTriangle * 3u;
  return vec3u(cornerVertices[word], cornerVertices[word + 1u], cornerVertices[word + 2u]);
}
`;return g.push(c(`mark-faces`,{invocationCount:a,bindings:[...U,b(`acceptedFlags`,A),b(`eligibleFlags`,B,`read_write`)],declarations:W,body:`
let accepted = acceptedFlags[acceptedFlagsOffset + index] == 1u;
eligibleFlags[eligibleFlagsOffset + index] = u32(accepted && all(getWeldedFace(index) < vec3u(${_}u)));
`}),...N(e,t,`eligible-face-scan`,B,V),...N(e,t,`accepted-face-scan`,A,H)),v>0&&_>0&&g.push(c(`emit-faces`,{invocationCount:a,bindings:[...U,b(`eligiblePrefix`,V),b(`outputTriangles`,r.triangles,`read_write`),b(`triangleSourceRows`,r.triangleSourceRows,`read_write`)],declarations:W+te,body:`
let destination = getMeshCompactRow(index);
if (destination >= ${v}u) { return; }
let face = getWeldedFace(index);
let word = outputTrianglesOffset + destination * 3u;
outputTriangles[word] = face.x;
outputTriangles[word + 1u] = face.y;
outputTriangles[word + 2u] = face.z;
triangleSourceRows[triangleSourceRowsOffset + destination] = index;
`})),g.push(y(L),...F(e,t,o,r.status,p,v,H,{eligiblePrefix:V,vertexPrefix:L,vertexCapacity:_})),g}var se=[`count`,`requiredCount`,`overflow`],ce=[`complete`,`candidateOverflow`,`unresolvedCount`,`precisionCullCount`,`approximation`],Y=[...H,`vertexCount`,`requiredVertexCount`,`invalidCount`,`approximation`],le=class{id;spatialContext;estimatedCommandNodeCount;mesh;input;output;settings;inputTriangleCapacity;declaredViews;bindings;constructor(t){let{id:n=z,input:a,frame:o,weldTolerance:u,parameters:p,output:h}=d(t,[`id`,`input`,`frame`,`weldTolerance`,`parameters`,`output`]);this.id=n,e(n,typeof a==`object`&&!!a,`input must be a triangle soup port`);let _=d(a,[`positions`,`status`]);this.inputTriangleCapacity=W(n,`input.positions`,_.positions),e(n,_.status!=null&&typeof _.status==`object`,`input.status must give one-row uint32 count, requiredCount and overflow views`);let v=d(_.status,[...se,...ce]);for(let e of se)K(n,`input.status.${e}`,v[e]);for(let e of ce)v[e]!==void 0&&K(n,`input.status.${e}`,v[e]);this.input={positions:_.positions,status:v},e(n,p!==void 0||u!==void 0,`weldTolerance must be supplied as a positive normal float32 when parameters is absent`);let y=u===void 0?void 0:V(n,u);p!==void 0&&(s(p,[`float32`],{id:n,contributor:`GPUMeshWeld`},`parameters`),i(n,`parameters`,p,1)),this.settings=p??y,e(n,typeof h==`object`&&!!h,`output must be an indexed mesh destination`);let b=d(h,[`positions`,`triangles`,`vertexSourceRows`,`triangleSourceRows`,`status`]);e(n,b.status!=null&&typeof b.status==`object`,`output.status must give the indexed mesh status views`),r(n,b.status,Y,e=>`output.status.${String(e)} is unsupported; accepted fields are ${Y.join(`, `)}`);let x=f(n,b.status,Y);for(let e of Y)K(n,`output.status.${e}`,x[e]);let S={id:n,contributor:`GPUMeshWeld`};s(b.vertexSourceRows,[`uint32`],S,`output.vertexSourceRows`),s(b.triangleSourceRows,[`uint32`],S,`output.triangleSourceRows`);let{positions:C,triangles:w,vertexSourceRows:T,triangleSourceRows:E}=b,D=new g(n,{frame:o,positions:C,triangles:w,vertexSourceRows:T,triangleSourceRows:E,status:d(x,[...H,`vertexCount`,`requiredVertexCount`])});G(n,`output`,D.positions,D.triangles),this.spatialContext=U(n,D.frame),this.mesh=D,this.output={positions:C,triangles:w,vertexSourceRows:T,triangleSourceRows:E,status:x};let O={"input.positions":_.positions,parameters:p,...Object.fromEntries(Object.entries(v).map(([e,t])=>[`input.status.${e}`,t]))},k={"output.positions":C,"output.triangles":w,"output.vertexSourceRows":T,"output.triangleSourceRows":E,...Object.fromEntries(Object.entries(x).map(([e,t])=>[`output.status.${e}`,t]))};l(n,k,O),m(n,k,{separateDispatches:!0}),j(n,x),m(n,{"output.status.vertexCount":x.vertexCount,"output.status.requiredVertexCount":x.requiredVertexCount,"output.status.approximation":x.approximation});let A=this.inputTriangleCapacity>0,M=A&&C.length>0,N=M&&w.length>0;M&&m(n,{"output.positions":C,"output.vertexSourceRows":T}),N&&m(n,{"output.triangles":w,"output.triangleSourceRows":E}),this.declaredViews=Object.values({...O,...k}),this.bindings={...O,...k,"input.positions":A?_.positions:void 0,"input.status.approximation":void 0,parameters:A?p:void 0,"output.positions":M?C:void 0,"output.vertexSourceRows":M?T:void 0,"output.triangles":N?w:void 0,"output.triangleSourceRows":N?E:void 0},this.estimatedCommandNodeCount=this.inputTriangleCapacity===0?4:ie,c(n,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,input:n,output:r,settings:i,inputTriangleCapacity:a}=this;return J(e,t,this.declaredViews,this.bindings),q(e,t,Math.max(2,3*a)),oe(e,t,n,r,i,a)}},ue={id:`local-mesh-preview`,axes:[`x`,`y`,`z`],units:[`m`,`m`,`m`]},X=[[1,0],[.7,.7],[0,1],[-.7,.7],[-1,0],[-.7,-.7],[0,-1],[.7,-.7]],Z=X.length,Q=3*Z,de=Uint32Array.from({length:Q},(e,t)=>t);function $(e,t){let n=new Float32Array(2*(e.length/3));for(let r=0;r<e.length/3;r++)n[2*r]=t*(.5+.32*e[3*r]),n[2*r+1]=.5+.34*e[3*r+1];return n}var fe=E({parameters:O,caption:`Faint edges show the source soup. Bright points mark the original corners chosen as representatives.`,createInputs({world:e}){let t=new Float32Array(3*Q);for(let e=0;e<Z;e++){let[n,r]=X[e],[i,a]=X[(e+1)%Z],o=e%2==0?.06:-.06,s=e%4<2?.055:-.055;t.set([o,s,0,n,r,0,i+o,a+s,0],9*e)}return{soup:t,width:e.width}},build(e,{soup:t,width:n}){let r=e.allocate(`source-count`,`uint32`,1),i=e.allocate(`source-required-count`,`uint32`,1),a=t=>e.allocate(t,`uint32`,1),o=e.allocate(`weld-parameters`,`float32`,1),s=e.allocate(`welded-positions`,`float32x3`,Q),c=e.allocate(`welded-triangles`,`uint32x3`,Z),l=a(`welded-count`),u=a(`welded-vertex-count`);return e.graph.add(new le({input:{positions:e.upload(`source-positions`,`float32x3`,t).view,status:{count:r.view,requiredCount:i.view,overflow:a(`source-overflow`).view}},frame:ue,parameters:o.view,output:{positions:s.view,triangles:c.view,vertexSourceRows:e.allocate(`vertex-source-rows`,`uint32`,Q).view,triangleSourceRows:e.allocate(`triangle-source-rows`,`uint32`,Z).view,status:{count:l.view,requiredCount:a(`required-count`).view,vertexCount:u.view,requiredVertexCount:a(`required-vertex-count`).view,overflow:a(`overflow`).view,complete:a(`complete`).view,invalidCount:a(`invalid-count`).view,approximation:a(`approximation`).view}}})),{outputs:{sourcePositions:e.upload(`source-projected`,`float32x2`,$(t,n)),sourceTriangles:e.upload(`source-triangles`,`uint32x3`,de),positions:s,triangles:c,count:l,vertexCount:u},update(e){let t=Uint32Array.of(e[`input.status.count`]);r.write(t),i.write(t),o.write(B(e.weldTolerance))}}},async afterRun({inputs:e,outputs:t,read:n,upload:r}){let[i,a,o,s]=await Promise.all([n(t.positions),n(t.triangles),n(t.count),n(t.vertexCount)]),c=new Float32Array(i.buffer,i.byteOffset,i.byteLength/4),l=new Uint32Array(a.buffer,a.byteOffset,a.byteLength/4);return{positions:r(`welded-projected`,`float32x2`,$(c,e.width)),triangles:r(`welded-display-triangles`,`uint32x3`,l),count:new DataView(o.buffer,o.byteOffset).getUint32(0,!0),vertexCount:new DataView(s.buffer,s.byteOffset).getUint32(0,!0)}},interaction:D(O,{kind:`pad`,hint:`sweep weld spacing`,x:`weldTolerance`,y:`input.status.count`}),draw:({outputs:e,extra:t,values:n})=>[{layer:`triangles`,context:!0,positions:e.sourcePositions,triangles:e.sourceTriangles,count:n[`input.status.count`],alpha:.55},...t?[{layer:`triangles`,positions:t.positions,triangles:t.triangles,count:t.count},{layer:`dots`,positions:t.positions,count:t.vertexCount,radius:4}]:[]]});export{ue as MESH_PREVIEW_FRAME,X as MESH_PREVIEW_RING,q as a,ee as c,M as d,fe as default,F as f,j as h,J as i,te as l,N as m,ne as n,W as o,P as p,$ as projectMeshPreview,G as r,K as s,H as t,A as u};