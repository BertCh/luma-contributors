import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,d as n,m as r,s as i,t as a,u as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as s,N as c,O as l,_ as u,j as d,p as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{l as g}from"./raster-band-utils-CSuUYOxG.js";import{t as _}from"./gpu-raster-DyQ7IG51.js";import{d as v,n as y,r as b}from"./construction-snapshot-DoJVhTks.js";import{i as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as S,i as C,t as w}from"./gpu-raster-connected-components-BLCp_rCD.js";import{a as T,n as E}from"./raster-grid-metadata-DO6MhI3g.js";import{r as D}from"./raster-storage-preflight-7PdhsIKy.js";import{t as O}from"./gpu-matmul-BAxBjl_e.js";import{n as k}from"./uint64-wgsl-j3I60ZlC.js";import{a as A,p as j,r as M}from"./wgsl-common-BKrfDSni.js";import{t as N}from"./gpu-reduction-3lRYdrui.js";import{t as P}from"./raster-component-forest-D3t3vqRS.js";import{t as F}from"./raster-band-CkYV6eRc.js";import{t as ee}from"./gpu-raster-grid-Czdi1kaA.js";import{n as te}from"./define-run-CmSjKmXo.js";import{a as ne}from"./pointer-overlay-BrluZLp7.js";import{r as re}from"./text-fVlFSh6m.js";import{su as I}from"./entry-preview-BpX85BBF.js";import{t as L}from"./bands-B1XJ904f.js";var R=65536,z=4294967295,B=`const UNOBSERVED: u32 = 0x80000000u;`;function V(t,n=new Float32Array(2)){let r=`getGPUContourBoxplotParameterValues`;e(r,f(n)===`Float32Array`,`destination must be a Float32Array`),g(r,n,2);let{isovalue:i,epsilon:a=0}=t;return h(r,`isovalue`,i),h(r,`epsilon`,a,0,1),n[0]=i,n[1]=a,n}var H=6,U=3;function ie(e,t,r,o,s,c,l){let{grid:u,members:d,maximumIterations:f,output:p}=o,m=d.length,{topology:h,status:g}=p,_=(n,r)=>v(e,`${t}-topology-${n}`,`uint32`,r),y=_(`mask`,s),b=_(`labels`,s),x=_(`label-validity`,s),S=_(`empty-table`,0),C=_(`exterior`,s),T=_(`hole-root-flags`,s),E=_(`hole-count`,1),D=_(`solve-results`,H*m),O={count:_(`written-count`,1),requiredCount:_(`required-count`,1),overflow:_(`table-overflow`,1),componentCount:_(`component-count`,1),iterationCount:_(`round-count`,1),converged:_(`converged`,1),iterationLimitReached:_(`iteration-limit-reached`,1),complete:_(`table-complete`,1)},k=[];for(let o=0;o<m;o++)for(let d of[!1,!0]){let p=`${t}-member-${o}-${d?`background`:`foreground`}`;k.push(i(e,{id:`${p}-mask`,operation:r,bindings:[n(`membership`,c),n(`overlaps`,l),n(`componentMask`,y,`read_write`)],invocationCount:s,declarations:B,body:`let bits = membership[membershipOffset + index];
  let hasDomain = overlaps[overlapsOffset] > 0.0;
  let foreground = (bits & UNOBSERVED) == 0u && (bits & (1u << ${o}u)) != 0u;
  componentMask[componentMaskOffset + index] = u32(hasDomain && ${d?`!foreground`:`foreground`});`}),...new w({id:p,grid:u,input:{id:`topology-mask`,format:`uint32`,storage:{kind:`buffer`,values:y},noDataValue:0},connectivity:d?8:4,labelMode:`minimum-cell`,maximumIterations:f,output:{labels:b,validity:x,components:{ids:S,classValues:S,cellCount:S,minimumColumn:S,minimumRow:S,maximumColumn:S,maximumRow:S,touchesRasterEdge:S,status:O}}}).getCommandNodes(e)),d&&k.push(a(e,{id:`${p}-clear-exterior`,operation:r,view:C,type:`u32`,value:`0u`}),i(e,{id:`${p}-mark-exterior`,operation:r,bindings:[n(`labels`,b),n(`membership`,c),n(`exterior`,C,`atomic`)],invocationCount:s,declarations:B,body:`let root = labels[labelsOffset + index];
  let column = index % ${u.width}u;
  let row = index / ${u.width}u;
  let boundary = column == 0u || column + 1u == ${u.width}u ||
    row == 0u || row + 1u == ${u.height}u;
  let missing = (membership[membershipOffset + index] & UNOBSERVED) != 0u;
  if (root != ${P}u && (boundary || missing)) {
    atomicOr(&exterior[exteriorOffset + root], 1u);
  }`}),i(e,{id:`${p}-mark-hole-roots`,operation:r,bindings:[n(`labels`,b),n(`exterior`,C),n(`rootFlags`,T,`read_write`)],invocationCount:s,body:`let root = labels[labelsOffset + index];
  rootFlags[rootFlagsOffset + index] = u32(root == index && exterior[exteriorOffset + index] == 0u);`}),...new N({id:`${p}-count-holes`,input:T,output:E,operation:`sum`}).getCommandNodes(e));let m=o*H+(d?U:0);k.push(i(e,{id:`${p}-save-state`,operation:r,bindings:[n(`groupCount`,d?E:O.requiredCount),n(`converged`,O.converged),n(`iterationCount`,O.iterationCount),n(`solveResults`,D,`read_write`)],invocationCount:1,body:`let state = solveResultsOffset + ${m}u;
  solveResults[state] = groupCount[groupCountOffset];
  solveResults[state + 1u] = converged[convergedOffset];
  solveResults[state + 2u] = iterationCount[iterationCountOffset];`}))}return k.push(i(e,{id:`${t}-publish-topology`,operation:r,bindings:[n(`overlaps`,l),n(`solveResults`,D),n(`componentCounts`,h.componentCounts,`read_write`),n(`holeCounts`,h.holeCounts,`read_write`),n(`topologyValidity`,h.validity,`read_write`)],invocationCount:m,body:`let hasDomain = overlaps[overlapsOffset] > 0.0;
  let state = solveResultsOffset + index * ${H}u;
  componentCounts[componentCountsOffset + index] = select(0u, solveResults[state], hasDomain);
  holeCounts[holeCountsOffset + index] = select(0u, solveResults[state + 3u], hasDomain);
  topologyValidity[topologyValidityOffset + index] = u32(hasDomain &&
    solveResults[state + 1u] != 0u && solveResults[state + 4u] != 0u);`}),i(e,{id:`${t}-publish-status`,operation:r,bindings:[n(`overlaps`,l),n(`solveResults`,D),n(`validCount`,g.validCount,`read_write`),n(`complete`,g.complete,`read_write`),n(`converged`,g.converged,`read_write`),n(`iterationCount`,g.iterationCount,`read_write`),n(`iterationLimitReached`,g.iterationLimitReached,`read_write`)],invocationCount:1,body:`let observedCells = u32(overlaps[overlapsOffset]);
  var allConverged = true;
  var rounds = 0u;
  for (var member = 0u; member < ${m}u; member++) {
    let state = solveResultsOffset + member * ${H}u;
    allConverged = allConverged && solveResults[state + 1u] != 0u && solveResults[state + 4u] != 0u;
    rounds = max(rounds, max(solveResults[state + 2u], solveResults[state + 5u]));
  }
  let hasDomain = observedCells != 0u;
  validCount[validCountOffset] = observedCells;
  complete[completeOffset] = u32(hasDomain && allConverged);
  converged[convergedOffset] = u32(hasDomain && allConverged);
  iterationCount[iterationCountOffset] = rounds;
  iterationLimitReached[iterationLimitReachedOffset] = u32(hasDomain && !allConverged);`})),k}var W=`GPUContourBoxplot`,ae=`
${j}
${A}
${B}

fn contourSampleKey(value: f32) -> u32 {
  let key = getOrderedKey(value);
  // Canonicalize negative zero to the key of positive zero.
  return select(key, 0x80000000u, key == 0x7fffffffu);
}
`,oe=`
${k}

fn withinEpsilon(mismatch: u32, area: u32, epsilonBits: u32) -> bool {
  if (mismatch == 0u) {
    return true;
  }
  if (epsilonBits > 0x3f800000u) {
    return false;
  }
  let shift = 150u - (epsilonBits >> 23u);
  // At the 65,536-cell cap, the smallest positive fraction is 2^-16.
  // Shift >= 40 covers zero, subnormals and normals strictly below that fraction.
  if (shift >= 40u) {
    return false;
  }
  let significand = (epsilonBits & 0x7fffffu) | 0x800000u;
  // The left side needs at most 56 bits and the right side at most 40.
  let scaledMismatch = shiftLeftUint64(vec2u(0u, mismatch), shift);
  let scaledArea = multiplyUint32Wide(area, significand);
  return isLessUint64(scaledMismatch, scaledArea);
}
`;function se(e,t){let n=e*(e-1)/2,r=1+2*n,i=1+e;return{pairCount:n,pairRows:r,memberColumns:i,pairIndicatorLength:r*t,memberIndicatorLength:t*i}}function ce(e,r,s,c,l){let{members:u,parameters:d,output:f}=s,p=u.length,{pairCount:m,pairRows:h,memberColumns:g}=l,_=v(e,`${r}-membership`,`uint32`,c),y=v(e,`${r}-pair-indicators`,`float32`,l.pairIndicatorLength),b=v(e,`${r}-member-indicators`,`float32`,l.memberIndicatorLength),x=v(e,`${r}-overlaps`,`float32`,h*g),S=v(e,`${r}-accepted-pairs`,`float32`,p*m),C=v(e,`${r}-pair-ones`,`float32`,m),w=v(e,`${r}-depth-counts`,`float32`,p),T=v(e,`${r}-ranked-members`,`uint32`,p),E=v(e,`${r}-selections`,`uint32`,3),D=[];for(let e=1;e<p;e++)for(let t=0;t<e;t++)D.push(`vec2u(${t}u, ${e}u)`);let k=`
const PAIR_MEMBERS = array<vec2u, ${m}>(${D.join(`, `)});
`,A=u.map((a,s)=>{let{validity:l,noDataValue:u}=a,f=Math.fround(a.scale??1),p=Math.fround(a.offset??0),m=f===1&&p===0,h=u===void 0||Number.isNaN(u)?``:` && contourSampleKey(rawValue) != contourSampleKey(${o(u)})`,g=m?`let calibrated = rawValue;`:`let product = twoProd(rawValue, ${o(f)});
    let calibrated = sum_fp64(product, vec2f(${o(p)}, 0.0)).x;`;return i(e,{id:`${r}-threshold-${s}`,operation:W,variant:`member-threshold`,bindings:[n(`values`,a.storage.values),n(`settings`,d),n(`membership`,_,`read_write`),...l?[n(`inputValidity`,l)]:[]],invocationCount:c,declarations:ae,modules:m?void 0:[t],body:`let isovalue = settings[settingsOffset + 0u];
  let epsilonBits = bitcast<u32>(settings[settingsOffset + 1u]);
  let rawValue = values[valuesOffset + index];
  let epsilonValid = epsilonBits <= 0x3f800000u || epsilonBits == 0x80000000u;
  var bits = UNOBSERVED;
  if (isFiniteValue(isovalue) && epsilonValid &&
      isFiniteValue(rawValue)${h}${l?` && inputValidity[inputValidityOffset + index] != 0u`:``}) {
    ${g}
    if (${m?`true`:`isFiniteValue(product.x) && isFiniteValue(calibrated)`}) {
      bits = select(0u, 1u << ${s}u, contourSampleKey(calibrated) > contourSampleKey(isovalue));
    }
  }
  membership[membershipOffset + index] = ${s===0?`bits`:`membership[membershipOffset + index] | bits`};`})});return A.push(i(e,{id:`${r}-pair-indicators`,operation:W,bindings:[n(`membership`,_),n(`pairIndicators`,y,`read_write`)],invocationCount:l.pairIndicatorLength,declarations:`${B}${k}`,body:`let rasterCell = index % ${c}u;
  let bandRow = index / ${c}u;
  let bits = membership[membershipOffset + rasterCell];
  var present = (bits & UNOBSERVED) == 0u;
  if (present && bandRow > 0u) {
    let pair = PAIR_MEMBERS[(bandRow - 1u) / 2u];
    let pairMask = (1u << pair.x) | (1u << pair.y);
    let observedBits = bits & pairMask;
    present = select(observedBits == 0u, observedBits == pairMask, bandRow % 2u == 1u);
  }
  pairIndicators[pairIndicatorsOffset + index] = select(0.0, 1.0, present);`}),i(e,{id:`${r}-member-indicators`,operation:W,bindings:[n(`membership`,_),n(`memberIndicators`,b,`read_write`)],invocationCount:l.memberIndicatorLength,declarations:B,body:`let bits = membership[membershipOffset + index / ${g}u];
  let column = index % ${g}u;
  // Column zero is common support, so no member bit is needed for it.
  let memberBit = 1u << (max(column, 1u) - 1u);
  let present = (bits & UNOBSERVED) == 0u && (column == 0u || (bits & memberBit) != 0u);
  memberIndicators[memberIndicatorsOffset + index] = select(0.0, 1.0, present);`}),...new O({id:`${r}-count-overlaps`,left:y,right:b,output:x,m:h,k:c,n:g}).getCommandNodes(e),i(e,{id:`${r}-compare-with-pairs`,operation:W,bindings:[n(`overlaps`,x),n(`settings`,d),n(`acceptedPairs`,S,`read_write`)],invocationCount:p*m,declarations:`${k}${oe}`,body:`let member = index / ${m}u;
  let pairIndex = index % ${m}u;
  let pair = PAIR_MEMBERS[pairIndex];
  var included = false;
  if (member != pair.x && member != pair.y) {
    let epsilonBits = bitcast<u32>(settings[settingsOffset + 1u]);
    let memberColumn = member + 1u;
    let intersectionRow = overlapsOffset + (1u + 2u * pairIndex) * ${g}u;
    let outsideRow = intersectionRow + ${g}u;
    let intersectionArea = overlaps[intersectionRow];
    let memberArea = overlaps[overlapsOffset + memberColumn];
    let missedIntersection = intersectionArea - overlaps[intersectionRow + memberColumn];
    let outsideUnion = overlaps[outsideRow + memberColumn];
    included = withinEpsilon(u32(missedIntersection), u32(intersectionArea), epsilonBits) &&
      withinEpsilon(u32(outsideUnion), u32(memberArea), epsilonBits);
  }
  acceptedPairs[acceptedPairsOffset + index] = select(0.0, 1.0, included);`}),a(e,{id:`${r}-fill-pair-ones`,operation:W,view:C,type:`f32`,value:`1.0`}),...new O({id:`${r}-count-accepted-pairs`,left:S,right:C,output:w,m:p,k:m,n:1}).getCommandNodes(e),i(e,{id:`${r}-rank-members`,operation:W,bindings:[n(`overlaps`,x),n(`depthCounts`,w),n(`depth`,f.depth,`read_write`),n(`rank`,f.rank,`read_write`),n(`outliers`,f.outliers,`read_write`),n(`rankedMembers`,T,`read_write`)],invocationCount:p,declarations:M,body:`let hasDomain = overlaps[overlapsOffset] > 0.0;
  let score = depthCounts[depthCountsOffset + index];
  var memberRank = 0u;
  // A bounded dense ranking over at most 16 members, using integer-exact scores.
  for (var other = 0u; other < ${p}u; other++) {
    let otherScore = depthCounts[depthCountsOffset + other];
    memberRank += u32(otherScore > score || (otherScore == score && other < index));
  }
  rankedMembers[rankedMembersOffset + memberRank] = index;
  depth[depthOffset + index] = select(getNaN(),
    score / ${(p-1)*(p-2)/2}.0, hasDomain);
  rank[rankOffset + index] = select(${z}u, memberRank, hasDomain);
  outliers[outliersOffset + index] = u32(hasDomain && score == 0.0);`}),i(e,{id:`${r}-select-members`,operation:W,bindings:[n(`overlaps`,x),n(`depthCounts`,w),n(`rankedMembers`,T),n(`selections`,E,`read_write`),n(`medianMember`,f.medianMember,`read_write`)],invocationCount:1,body:`let deepest = rankedMembers[rankedMembersOffset];
  let hasDomain = overlaps[overlapsOffset] > 0.0;
  var retained = 0u;
  for (var memberRank = 0u; memberRank < ${p}u; memberRank++) {
    let member = rankedMembers[rankedMembersOffset + memberRank];
    if (hasDomain && depthCounts[depthCountsOffset + member] > 0.0) {
      retained |= 1u << member;
    }
  }
  let centralCount = (countOneBits(retained) + 1u) / 2u;
  var central = 0u;
  for (var memberRank = 0u; memberRank < centralCount; memberRank++) {
    central |= 1u << rankedMembers[rankedMembersOffset + memberRank];
  }
  selections[selectionsOffset] = select(0u, 1u << deepest, hasDomain);
  selections[selectionsOffset + 1u] = central;
  selections[selectionsOffset + 2u] = retained;
  medianMember[medianMemberOffset] = select(${z}u, deepest, hasDomain);`}),i(e,{id:`${r}-publish-rasters`,operation:W,bindings:[n(`membership`,_),n(`selections`,E),n(`median`,f.median,`read_write`),n(`centralLower`,f.centralLower,`read_write`),n(`centralUpper`,f.centralUpper,`read_write`),n(`nonOutlierLower`,f.nonOutlierLower,`read_write`),n(`nonOutlierUpper`,f.nonOutlierUpper,`read_write`),n(`validity`,f.validity,`read_write`)],invocationCount:c,declarations:B,body:`let bits = membership[membershipOffset + index];
  let observed = (bits & UNOBSERVED) == 0u;
  let central = selections[selectionsOffset + 1u];
  let retained = selections[selectionsOffset + 2u];
  median[medianOffset + index] = u32(observed && (bits & selections[selectionsOffset]) != 0u);
  centralLower[centralLowerOffset + index] = u32(observed && central != 0u && (bits & central) == central);
  centralUpper[centralUpperOffset + index] = u32(observed && (bits & central) != 0u);
  nonOutlierLower[nonOutlierLowerOffset + index] = u32(observed && retained != 0u && (bits & retained) == retained);
  nonOutlierUpper[nonOutlierUpperOffset + index] = u32(observed && (bits & retained) != 0u);
  validity[validityOffset + index] = u32(observed);`}),...ie(e,r,W,s,c,_,x)),A}var G=[`median`,`centralLower`,`centralUpper`,`nonOutlierLower`,`nonOutlierUpper`,`validity`],K=[`depth`,`rank`,`outliers`],q=[`componentCounts`,`holeCounts`,`validity`],J=[`validCount`,`complete`,`converged`,`iterationCount`,`iterationLimitReached`],le=2048,Y=Symbol.for(`@luma-contributors/analysis/contour-boxplot-sources/v1`),X=globalThis;X[Y]??=new WeakMap;var ue=X[Y],de=class{id;estimatedCommandNodeCount;props;cellCount;inputs;outputs;constructor(t){let n=y(t,[`id`,`grid`,`members`,`parameters`,`maximumIterations`,`output`]),r=n.id??`contour-boxplot`;this.id=r,e(r,n.grid!=null,`grid must describe a raster lattice`);let i=E(n.grid),a=T(r,i);l(r,`grid cell count`,a,R);let o=n.maximumIterations??16;u(r,`maximumIterations`,o,1,64),e(r,Array.isArray(n.members),`members must be an array of bands`);let s=Array.from(n.members),f=s.length;u(r,`members length`,f,3,16);let g=s.map((t,n)=>{let o=`members[${n}]`;e(r,t!=null,`${o} must be a buffer-backed band`);let s=y(t,[`id`,`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);e(r,s.storage!=null,`${o} must be a buffer-backed band`);let l=y(s.storage,[`kind`,`values`]);e(r,l.kind===`buffer`,`${o}.storage.kind must be buffer`),e(r,s.format===`float32`,`${o}.format must be float32`);let u={...s,storage:l};return d(u.storage.values,[`float32`],`${r} ${o}.storage.values`),c(r,`${o}.storage.values`,u.storage.values,a),u.validity!==void 0&&(d(u.validity,[`uint32`],`${r} ${o}.validity`),c(r,`${o}.validity`,u.validity,a)),S(r,`${o}.scale`,u.scale??1),h(r,`${o}.offset`,u.offset??0),u.noDataValue!==void 0&&!Number.isNaN(u.noDataValue)&&h(r,`${o}.noDataValue`,u.noDataValue),new _({id:`${r} ${o}`,metadata:i,bands:[u]}),u}),{parameters:v}=n;d(v,[`float32`],`${r} parameters`),c(r,`parameters`,v,2);let w=n.output;e(r,w!=null,`output must contain boxplot and topology destinations`);let D=y(w,[...G,...K,`medianMember`,`topology`,`status`]);e(r,D.topology!=null,`output.topology must contain member count and validity views`),e(r,D.status!=null,`output.status must contain one-row uint32 views`);let O=y(D.topology,q),k=b(r,D.status,J,`output.status`),A={...D,topology:O,status:k},j={},M=(e,t,n,i=`uint32`)=>{d(t,[i],`${r} ${e}`),c(r,e,t,n),j[e]=t};for(let e of G)M(`output.${e}`,A[e],a);for(let e of K)M(`output.${e}`,A[e],f,e===`depth`?`float32`:`uint32`);M(`output.medianMember`,A.medianMember,1);for(let e of q)M(`output.topology.${e}`,O[e],f);for(let e of J)M(`output.status.${e}`,k[e],1);let N={parameters:v};for(let[e,t]of g.entries())N[`members[${e}].storage.values`]=t.storage.values,N[`members[${e}].validity`]=t.validity;m(r,j,N),x(r,j,{strictAlignedBindings:!0});let P=C(a,o,!1,!1);this.estimatedCommandNodeCount=11+f*(1+2*P+16),p(r,this.estimatedCommandNodeCount),this.cellCount=a,this.inputs=N,this.outputs=j,this.props={id:r,grid:i,members:g,parameters:v,maximumIterations:o,output:A},ue.set(this,{grid:i,output:A,inputViews:N})}getCommandNodes(t){let{id:n,props:i,cellCount:a}=this,o=[...Object.values(this.inputs),...Object.values(this.outputs)];s(n,t,o);let c=se(i.members.length,a);D(t,n,o,{"pair indicator matrix":c.pairIndicatorLength*4,"member indicator matrix":c.memberIndicatorLength*4,"overlap matrix":c.pairRows*c.memberColumns*4,"contour membership bitset":a*4,"component adjacency offsets":(a+1)*4,"component adjacency neighbors":a*4*4});let{limits:u}=t.device;return e(n,t.device.type===`webgpu`,`device must support WebGPU`),e(n,u.maxComputeWorkgroupSizeX>=256&&u.maxComputeInvocationsPerWorkgroup>=256&&u.maxComputeWorkgroupSizeY>=16,`device must support 256-thread linear and 16 × 16 matrix workgroups`),l(n,`matrix workgroup storage bytes`,le,u.maxComputeWorkgroupStorageSize),l(n,`storage bindings per shader stage`,8,u.maxStorageBuffersPerShaderStage),l(n,`grid width`,i.grid.width,8*u.maxComputeWorkgroupsPerDimension),l(n,`grid height`,i.grid.height,8*u.maxComputeWorkgroupsPerDimension),r(t,{id:n,operation:n,bindings:[],invocationCount:c.pairIndicatorLength,workgroupSize:256}),ce(t,n,i,a,c)}},Z=57,Q=39,$=[[-.02,.01,.39],[0,-.01,.48],[.02,.015,.56],[-.015,.005,.63],[.01,-.015,.71],[.16,.035,.53]];function fe(e,t){let n=e.allocate(`boxplot-display`,`uint32`,2223);return e.graph.add({getCommandNodes:e=>[i(e,{id:`contour-boxplot-display`,operation:`ContourBoxplotDisplay`,invocationCount:n.length,bindings:[{name:`median`,view:t.median,type:`u32`,access:`read`},{name:`centralLower`,view:t.centralLower,type:`u32`,access:`read`},{name:`centralUpper`,view:t.centralUpper,type:`u32`,access:`read`},{name:`outerLower`,view:t.nonOutlierLower,type:`u32`,access:`read`},{name:`outerUpper`,view:t.nonOutlierUpper,type:`u32`,access:`read`},{name:`bands`,view:n.view,type:`u32`,access:`read_write`}],body:`
let column = index % ${Z}u;
let row = index / ${Z}u;
let cell = medianOffset + index;
var color = 0u;
if (outerUpper[outerUpperOffset + index] > outerLower[outerLowerOffset + index]) { color = 1u; }
if (centralUpper[centralUpperOffset + index] > centralLower[centralLowerOffset + index]) { color = 2u; }
if (median[cell] == 1u) {
  if (column == 0u || column == 56u || row == 0u || row == 38u) {
    color = 3u;
  } else if (median[cell - 1u] * median[cell + 1u] *
             median[cell - ${Z}u] * median[cell + ${Z}u] == 0u) {
    color = 3u;
  }
}
bands[bandsOffset + index] = color;`})]}),n}var pe=te({parameters:I,caption:`Compare the median contour and uncertainty bands of six synthetic fields.`,createInputs({world:e}){return{grid:ee({width:Z,height:Q,cellSize:[e.width/Z,e.height/Q],origin:[0,e.height]}),samples:$.map(([e,t,n],r)=>Float32Array.from({length:2223},(i,a)=>{let o=2*(a%Z+.5)/Z-1,s=2*(Math.floor(a/Z)+.5)/Q-1,c=o-e,l=s-t,u=n-Math.hypot(c,1.26*l)+.055*Math.cos(3*Math.atan2(l,c))+.065*Math.sin(4.5*o+3*s);if(r!==$.length-1)return u;let d=Math.hypot(c+.04,l+.05)-.17,f=.12-Math.hypot(o+.66,s-.25);return Math.max(Math.min(u,d),f)})),columns:Z,rows:Q}},build(e,{grid:t,samples:n}){let r=n.length,i=n.map((t,n)=>e.upload(`field-${n}`,`float32`,t)),a=i.map((e,n)=>F(e.view,t,{id:`member-${n}`})),o=e.allocate(`parameters`,`float32`,2),s=t=>e.allocate(t,`uint32`,2223).view,c=t=>e.allocate(t,`uint32`,r).view,l=t=>e.allocate(t,`uint32`,1).view,u={depth:e.allocate(`depth`,`float32`,r).view,rank:c(`rank`),outliers:c(`outliers`),medianMember:l(`median-member`),median:s(`median`),centralLower:s(`central-lower`),centralUpper:s(`central-upper`),nonOutlierLower:s(`non-outlier-lower`),nonOutlierUpper:s(`non-outlier-upper`),validity:s(`validity`),topology:{componentCounts:c(`component-counts`),holeCounts:c(`hole-counts`),validity:c(`topology-validity`)},status:{complete:l(`complete`),converged:l(`converged`),iterationCount:l(`iteration-count`),iterationLimitReached:l(`iteration-limit-reached`),validCount:l(`valid-count`)}};return e.graph.add(new de({grid:t,members:a,parameters:o.view,output:u})),{outputs:{reference:i[2],bands:fe(e,u)},update:({isovalue:e,epsilon:t})=>o.write(V({isovalue:e,epsilon:t}))}},interaction:ne(I,{kind:`pad`,hint:`adjust contour depth`,x:`isovalue`,y:`epsilon`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({inputs:e,outputs:t,theme:n})=>[L(e,t.reference,{context:!0,range:[-.6,.6],smoothing:!0,alpha:.5}),L(e,t.bands,{range:[0,3],categories:[[0,0,0,0],[...n.categories[0],.52],n.categories[3],n.categories[1]]}),{layer:`text`,...re({entries:[{label:`Median`,swatch:1},{label:`Central 50%`,swatch:3},{label:`Non-outlier band`,swatch:0}]})}]});export{pe as default};