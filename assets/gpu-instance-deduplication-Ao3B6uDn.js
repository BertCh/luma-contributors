import{b as e}from"./spatial-context-DmS4L1rK.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as o,N as s,_ as c,j as l,v as u,w as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as f,c as p,d as m,h}from"./raster-band-utils-CSuUYOxG.js";import{r as g}from"./raster-storage-preflight-7PdhsIKy.js";import{t as _}from"./gpu-sort-DJW-ayr2.js";import{d as v,o as y,s as b,t as x,u as S}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as C,p as w}from"./wgsl-common-BKrfDSni.js";import{t as T}from"./instance-deduplication-parameters-B-OYezuX.js";import{t as E}from"./gpu-scan-DYqXBYCv.js";import{a as D,n as O}from"./raster-grid-metadata-DO6MhI3g.js";import{R as k}from"./dist-DkmyNt-b.js";import{n as A}from"./uint64-wgsl-j3I60ZlC.js";var j=1024,M=32640,N=2**22,P=2**60,F=4294967295,I=4294967294,L=`GPUInstanceDeduplication`,R=`
fn readBoxWords(row: u32) -> vec4<u32> {
  let offset = boxesOffset + row * 4u;
  return vec4<u32>(boxes[offset], boxes[offset + 1u], boxes[offset + 2u], boxes[offset + 3u]);
}

fn readBox(row: u32) -> vec4<f32> {
  return bitcast<vec4<f32>>(readBoxWords(row));
}

fn rectangleArea(span: vec2<f32>) -> f32 {
  let positiveSpan = max(span, vec2<f32>(0.0));
  return positiveSpan.x * positiveSpan.y;
}

fn boxIntersectionOverUnion(left: vec4<f32>, right: vec4<f32>) -> f32 {
  let leftSpan = left.zw - left.xy;
  let rightSpan = right.zw - right.xy;
  let maximumArea = max(rectangleArea(leftSpan), rectangleArea(rightSpan));
  // A common power of two on both axes preserves the ratio. Cap the span shift at 63
  // (spans are at most 2^61) and reserve exponent headroom to sum the scaled areas.
  let scale = ldexp(1.0, min(63, (125 - frexp(maximumArea).exp) / 2));
  // Scale before subtracting the overlap endpoints so a narrow span can also survive flushing.
  let intersection = rectangleArea(min(left.zw, right.zw) * scale - max(left.xy, right.xy) * scale);
  let unionArea = rectangleArea(leftSpan * scale) + rectangleArea(rightSpan * scale) - intersection;
  return min(1.0, intersection / unionArea);
}
`,z=`
fn decayGaussianScore(score: f32, overlap: f32, sigma: f32) -> f32 {
  if (score == 0.0 || sigma > ${S(2**126)}) { return score; }
  // Divide first so a subnormal overlap squared cannot erase a representable penalty.
  let decay = (overlap / sigma) * overlap;
  if (decay <= 80.0) { return score * exp(-decay); }
  // In this range exp(-decay) can underflow while the scaled score is still normal.
  if (score < ${S(T)}) { return 0.0; }
  return exp(log(score) - decay);
}
`;function B(e,t,r){let i=r.boxes.length,a=r.output.ids.length,o=r.suppression??`hard`,s=o===`hard`,c=Math.ceil(i/32),l={...v(`boxes`,r.boxes),type:`u32`},u=n(e,`${t}-control`,`uint32`,3),d=[],f=w+`
fn parametersValid() -> bool {
  ${o===`gaussian`?`let sigma = parameters[parametersOffset + 2u];
  if (!isFiniteValue(sigma) || sigma < ${S(T)}) { return false; }`:`let threshold = parameters[parametersOffset];
  if (!isFiniteValue(threshold) || threshold < 0.0 || threshold > 1.0) { return false; }`}
  ${s?``:`let scoreFloor = parameters[parametersOffset + 1u];
  if (!isFiniteValue(scoreFloor) || scoreFloor < 0.0) { return false; }`}
  return true;
}`;if(i===0)d.push(b(e,{id:`${t}-empty-boxes`,operation:L,invocationCount:1,bindings:[v(`parameters`,r.parameters),v(`control`,u,`read_write`)],declarations:f,body:`control[controlOffset] = 0u;
control[controlOffset + 1u] = 0u;
control[controlOffset + 2u] = u32(parametersValid());`}));else{let p=n(e,`${t}-keys`,`uint32`,i),m=s?n(e,`${t}-rows`,`uint32`,i):void 0,h=s?n(e,`${t}-ordered-keys`,`uint32`,i):p,g=s?n(e,`${t}-ordered-rows`,`uint32`,i):void 0;d.push(b(e,{id:`${t}-box-order-keys`,operation:L,invocationCount:i,bindings:[l,v(`inputScores`,r.scores),...r.classAgnostic?[]:[v(`classIds`,r.classIds)],v(`keys`,p,`read_write`),...m?[v(`rows`,m,`read_write`)]:[]],declarations:R+w+C,body:`let score = inputScores[inputScoresOffset + index];
let boxWords = readBoxWords(index);
let coordinateWord = boxWords & vec4<u32>(0x7fffffffu);
let subnormal = (coordinateWord - vec4<u32>(1u)) < vec4<u32>(0x007fffffu);
let limit = bitcast<u32>(${S(P)});
var key = 0xffffffffu;
if (isFiniteValue(score)${s?``:` && score >= 0.0`}
    ${r.classAgnostic?``:`&& classIds[classIdsOffset + index] != 0xffffffffu`} && !any(subnormal) && all(coordinateWord <= vec4<u32>(limit))) {
  let box = bitcast<vec4<f32>>(boxWords);
  let span = box.zw - box.xy;
  let minimumNormal = ${S(T)};
  if (all(span >= vec2<f32>(minimumNormal)) && rectangleArea(span) >= minimumNormal) {
    // Canonicalize the sign of zero before ordering numerically equal scores by input row.
    let canonicalScore = select(score, 0.0, (bitcast<u32>(score) & 0x7fffffffu) == 0u);
    key = ~getOrderedKey(canonicalScore);
  }
}
keys[keysOffset + index] = key;
${m?`rows[rowsOffset + index] = index;`:``}`})),m&&g&&d.push(...new _({id:`${t}-score-sort`,keys:p,values:m,outputKeys:h,outputValues:g,algorithm:`bitonic`}).getCommandNodes(e));let y=n(e,`${t}-pair-matrix`,s?`uint32`:`float32`,i*(s?c:i)),x=r.classAgnostic?[]:[v(`classIds`,r.classIds)],E=r.classAgnostic?`true`:`classIds[classIdsOffset + leftRow] == classIds[classIdsOffset + rightRow]`;d.push(b(e,{id:`${t}-pair-matrix`,operation:L,invocationCount:y.length,bindings:[l,v(`orderKeys`,h),...x,...g?[v(`orderedRows`,g)]:[],...s?[v(`parameters`,r.parameters)]:[],v(`matrix`,y,`read_write`)],declarations:R,body:s?`
let leftRank = index / ${c}u;
let firstRank = (index % ${c}u) * 32u;
var suppressionWord = 0u;
if (firstRank + 31u > leftRank && orderKeys[orderKeysOffset + leftRank] != 0xffffffffu) {
  let leftRow = orderedRows[orderedRowsOffset + leftRank];
  let leftBox = readBox(leftRow);
  let threshold = parameters[parametersOffset];
  // Each invocation owns its word and only visits later ranks in that word.
  for (var bit = 0u; bit < 32u; bit++) {
    let rightRank = firstRank + bit;
    if (rightRank >= ${i}u) { break; }
    if (rightRank <= leftRank || orderKeys[orderKeysOffset + rightRank] == 0xffffffffu) { continue; }
    let rightRow = orderedRows[orderedRowsOffset + rightRank];
    if ((${E}) && boxIntersectionOverUnion(leftBox, readBox(rightRow)) > threshold) {
      suppressionWord |= 1u << bit;
    }
  }
}
matrix[matrixOffset + index] = suppressionWord;`:`
let leftRow = index / ${i}u;
let rightRow = index % ${i}u;
var overlap = 0.0;
if (leftRow != rightRow && orderKeys[orderKeysOffset + leftRow] != 0xffffffffu &&
    orderKeys[orderKeysOffset + rightRow] != 0xffffffffu && (${E})) {
  overlap = boxIntersectionOverUnion(readBox(leftRow), readBox(rightRow));
}
matrix[matrixOffset + index] = overlap;`}));let D=s?void 0:n(e,`${t}-working-scores`,`float32`,i),O=a===0?``:`
  if (requiredCount < ${a}u) {
    selectedIds[selectedIdsOffset + requiredCount] = selectedRow;
    selectedScores[selectedScoresOffset + requiredCount] = selectedScore;
  }`;d.push(b(e,{id:`${t}-box-resolve`,operation:L,invocationCount:1,bindings:[v(`inputScores`,r.scores),v(`orderKeys`,h),...g?[v(`orderedRows`,g)]:[],v(`matrix`,y),v(`parameters`,r.parameters),...a>0?[v(`selectedIds`,r.output.ids,`read_write`),v(`selectedScores`,r.output.scores,`read_write`)]:[],v(`control`,u,`read_write`),...D?[v(`currentScores`,D,`read_write`)]:[]],declarations:f+(o===`gaussian`?z:``),body:`
var validCount = 0u;
var requiredCount = 0u;
let usableParameters = parametersValid();
${s?`
var suppressed: array<u32, ${c}>;
for (var rank = 0u; rank < ${i}u; rank++) {
  if (orderKeys[orderKeysOffset + rank] == 0xffffffffu) { break; }
  validCount += 1u;
  if (!usableParameters || (suppressed[rank / 32u] & (1u << (rank % 32u))) != 0u) { continue; }
  let selectedRow = orderedRows[orderedRowsOffset + rank];
  let selectedScore = inputScores[inputScoresOffset + selectedRow];
  ${O}
  requiredCount += 1u;
  for (var word = rank / 32u; word < ${c}u; word++) {
    suppressed[word] |= matrix[matrixOffset + rank * ${c}u + word];
  }
}`:`
for (var row = 0u; row < ${i}u; row++) {
  let valid = orderKeys[orderKeysOffset + row] != 0xffffffffu;
  validCount += u32(valid);
  currentScores[currentScoresOffset + row] = select(-1.0, inputScores[inputScoresOffset + row], valid);
}
if (usableParameters) {
  let scoreFloor = parameters[parametersOffset + 1u];
  for (var selection = 0u; selection < ${i}u; selection++) {
    var selectedRow = 0u;
    var selectedScore = -1.0;
    for (var row = 0u; row < ${i}u; row++) {
      if (currentScores[currentScoresOffset + row] > selectedScore) {
        selectedRow = row;
        selectedScore = currentScores[currentScoresOffset + row];
      }
    }
    if (selectedScore < scoreFloor) { break; }
    ${O}
    requiredCount += 1u;
    currentScores[currentScoresOffset + selectedRow] = -1.0;
    for (var row = 0u; row < ${i}u; row++) {
      let overlap = matrix[matrixOffset + selectedRow * ${i}u + row];
      if (currentScores[currentScoresOffset + row] < scoreFloor || overlap == 0.0) { continue; }
      ${o===`linear`?`if (overlap >= parameters[parametersOffset]) { currentScores[currentScoresOffset + row] *= 1.0 - overlap; }`:`currentScores[currentScoresOffset + row] = decayGaussianScore(currentScores[currentScoresOffset + row], overlap, parameters[parametersOffset + 2u]);`}
    }
  }
}`}
control[controlOffset] = requiredCount;
control[controlOffset + 1u] = ${i}u - validCount;
control[controlOffset + 2u] = u32(usableParameters);`}))}let{status:p}=r.output;return d.push(b(e,{id:`${t}-box-status`,operation:L,invocationCount:1,bindings:[v(`control`,u),...Object.entries(p).map(([e,t])=>v(e,t,`read_write`))],body:`
let required = control[controlOffset];
let invalid = control[controlOffset + 1u];
count[countOffset] = min(required, ${a}u);
requiredCount[requiredCountOffset] = required;
overflow[overflowOffset] = u32(required > ${a}u);
complete[completeOffset] = u32(control[controlOffset + 2u] != 0u && invalid == 0u && required <= ${a}u);
invalidCount[invalidCountOffset] = invalid;`})),d}var V=`GPUInstanceDeduplication`;function H(e,{id:t,maximumIterations:r,eligible:i,prefix:a,roots:o,state:s,pairCapacity:c}){let l=o.length,u=n(e,`${t}-mask-hooks`,`uint32`,l),d=n(e,`${t}-mask-edges`,`uint32`,c),f=y(e,{id:`${t}-mask-round-gate`,operation:V,shapes:[[l],[c]]}),p=f.getGate(0),m=f.getGate(1),h=[b(e,{id:`${t}-mask-retain-edges`,operation:V,invocationCount:i.length,bindings:[v(`eligible`,i),v(`prefix`,a),v(`edges`,d,`read_write`)],body:`
let rank = prefix[prefixOffset + index];
if (eligible[eligibleOffset + index] != 0u && rank <= ${c}u) {
  edges[edgesOffset + rank - 1u] = index;
}`}),b(e,{id:`${t}-mask-initialize-rounds`,operation:V,invocationCount:1,bindings:[v(`prefix`,a),v(`state`,s,`read_write`),f.binding],body:`
let retained = min(prefix[prefixOffset + ${i.length-1}u], ${c}u);
state[stateOffset] = u32(retained == 0u);
state[stateOffset + 1u] = 0u;
state[stateOffset + 2u] = 0u;
state[stateOffset + 3u] = retained;
if (retained > 0u) { ${f.armWGSL} }
else { ${f.disarmWGSL} }`})];for(let n=0;n<r;n++)h.push(b(e,{id:`${t}-mask-reset-hooks-${n}`,operation:V,invocationCount:l,...p,bindings:[v(`proposals`,u,`read_write`),v(`state`,s,`read_write`)],body:`
proposals[proposalsOffset + index] = index;
if (index == 0u) { state[stateOffset + 2u] = 0u; }`}),b(e,{id:`${t}-mask-propose-hooks-${n}`,operation:V,invocationCount:c,...m,bindings:[v(`edges`,d),v(`roots`,o),v(`state`,s),v(`proposals`,u,`atomic`)],body:`
if (index >= state[stateOffset + 3u]) { return; }
let pair = edges[edgesOffset + index];
let leftRoot = roots[rootsOffset + pair / ${l}u];
let rightRoot = roots[rootsOffset + pair % ${l}u];
let highRoot = max(leftRoot, rightRoot);
let lowRoot = min(leftRoot, rightRoot);
if (highRoot != lowRoot) {
  atomicMin(&proposals[proposalsOffset + highRoot], lowRoot);
}`}),b(e,{id:`${t}-mask-apply-hooks-${n}`,operation:V,invocationCount:l,...p,bindings:[v(`proposals`,u),v(`roots`,o,`read_write`),v(`state`,s,`atomic`)],body:`
let previousRoot = roots[rootsOffset + index];
var root = previousRoot;
// Every nontrivial hop strictly decreases the ID. The constructor caps the chain at 256.
for (var hop = 0u; hop < ${l}u; hop++) {
  let next = proposals[proposalsOffset + root];
  if (next == root) { break; }
  root = next;
}
roots[rootsOffset + index] = root;
if (root != previousRoot) { atomicOr(&state[stateOffset + 2u], 1u); }`}),b(e,{id:`${t}-mask-finish-round-${n}`,operation:V,invocationCount:1,bindings:[v(`state`,s,`read_write`),f.binding],body:`
if (state[stateOffset] != 0u) { return; }
state[stateOffset + 1u] += 1u;
if (state[stateOffset + 2u] == 0u) {
  state[stateOffset] = 1u;
  ${f.disarmWGSL}
}`}));return h}var U=`GPUInstanceDeduplication`;function W(e,n){let{grid:r}=n;D(e,r),t(e,r.pixelInterpretation===`area`,`grid.pixelInterpretation must be 'area'`);let[i,a,o,u,d,f]=r.affine,p=i*d-a*u;t(e,Number.isFinite(p)&&p!==0,`grid.affine determinant must be finite and nonzero`);let m=n.maximumInstances??256;c(e,`maximumInstances`,m,0,256),c(e,`pairCapacity`,n.pairCapacity,0,M);let g=n.maximumIterations??16;c(e,`maximumIterations`,g,1,64);let _=0,v=0,y=n.tiles.map((n,p)=>{let g=`tiles[${p}]`;c(e,`${g}.columnOffset`,n.columnOffset,0,r.width-1),c(e,`${g}.rowOffset`,n.rowOffset,0,r.height-1),c(e,`${g}.width`,n.width,1,r.width-n.columnOffset),c(e,`${g}.height`,n.height,1,r.height-n.rowOffset),c(e,`${g}.instanceCount`,n.instanceCount,0,m);let y=n.width*n.height,b=_,x=v;_+=y,v+=n.instanceCount,c(e,`sum of tile cell counts`,_,1,N),c(e,`sum of tiles[].instanceCount`,v,0,m);let S={width:n.width,height:n.height,affine:[i,a,o+i*n.columnOffset+a*n.rowOffset,u,d,f+u*n.columnOffset+d*n.rowOffset],pixelInterpretation:r.pixelInterpretation,coordinateReferenceSystem:r.coordinateReferenceSystem,level:r.level};if(t(e,S.affine.every(Number.isFinite),`${g} translated affine must be finite`),t(e,n.labels.format===`uint32`,`${g}.labels.format must be uint32`),n.labels.storage.kind===`buffer`){let t=`${g}.labels.storage.values`;l(n.labels.storage.values,[`uint32`],{id:e,contributor:U},t),s(e,t,n.labels.storage.values,y)}else t(e,n.labels.storage.view?.texture!=null,`${g}.labels.storage.view must be a graph texture view`),t(e,(n.labels.storage.view.texture.usage&k.SAMPLE)!==0,`${g}.labels.storage.view.texture.usage must include Texture.SAMPLE`);return n.labels.validity&&s(e,`${g}.labels.validity`,n.labels.validity,y),h(`${e} ${g}.labels`,n.labels,S),{...n,grid:S,firstCell:b,firstInstance:x,cellCount:y}}),b=[];for(let[e,t]of y.entries())for(let n=e+1;n<y.length;n++){let r=y[n];if(t.instanceCount===0||r.instanceCount===0)continue;let i=Math.max(t.columnOffset,r.columnOffset),a=Math.max(t.rowOffset,r.rowOffset),o=Math.min(t.columnOffset+t.width,r.columnOffset+r.width)-i,s=Math.min(t.rowOffset+t.height,r.rowOffset+r.height)-a;o>0&&s>0&&b.push({left:e,right:n,column:i,row:a,width:o,height:s})}return{tiles:y,overlaps:b,instanceCount:v,atlasCellCount:_,iterations:b.length>0&&n.pairCapacity>0?g:0}}function G(e,t,r,i){let{tiles:a,overlaps:o,instanceCount:s,atlasCellCount:c,iterations:l}=i,{pairCapacity:u,output:d}=r,p=Math.max(1,s),m=p**2,h=a.length*p,g=n(e,`${t}-atlas`,`uint32`,c),_=n(e,`${t}-owners`,`uint32`,p),y=n(e,`${t}-invalid-cells`,`uint32`,1),S=n(e,`${t}-roots`,`uint32`,p),C=n(e,`${t}-area`,`uint32`,p),w=n(e,`${t}-mask-round-state`,`uint32`,4),T=n(e,`${t}-pair-status`,`uint32`,2),D=`${F}u`,O=`${I}u`,k={...v(`parameters`,r.parameters),type:`u32`},j=`
fn usableThreshold(bits: u32) -> bool {
  return bits <= 0x3f800000u || bits == 0x80000000u;
}
`,M=A+`
fn exceedsMaskThreshold(intersection: u32, unionArea: u32, threshold: u32) -> bool {
  let exponent = (threshold >> 23u) & 0xffu;
  // Subnormal thresholds and zero are smaller than any positive IoU under the cell limit.
  if (exponent == 0u) { return intersection != 0u; }
  let significand = (threshold & 0x007fffffu) | 0x00800000u;
  // An integer exceeds threshold * union exactly when it exceeds its integer floor.
  let scaledUnion = multiplyUint32Wide(unionArea, significand);
  return intersection > shiftRightUint64(scaledUnion, 150u - exponent).y;
}
`,N=[x(e,{id:`${t}-clear-invalid-cells`,operation:U,view:y,type:`u32`,value:`0u`}),x(e,{id:`${t}-clear-area`,operation:U,view:C,type:`u32`,value:`0u`})];for(let[n,r]of a.entries()){let i=f(e,`${t}-source-${n}`,r.labels,r.grid);N.push(...i.nodes,b(e,{id:`${t}-pack-tile-${n}`,operation:U,invocationCount:Math.max(r.cellCount,r.instanceCount),bindings:[v(`sourceLabels`,i.band.storage.values),v(`sourceValidity`,i.band.validity),v(`atlas`,g,`read_write`),v(`owners`,_,`read_write`),v(`invalidCells`,y,`atomic`)],body:`
if (index < ${r.instanceCount}u) {
  owners[ownersOffset + ${r.firstInstance}u + index] = ${n}u;
}
if (index >= ${r.cellCount}u) { return; }
let label = sourceLabels[sourceLabelsOffset + index];
var stored = ${O};
if (sourceValidity[sourceValidityOffset + index] != 0u) {
  if (label < ${r.instanceCount}u) {
    stored = ${r.firstInstance}u + label;
  } else if (label == ${D}) {
    stored = ${D};
  } else {
    atomicAdd(&invalidCells[invalidCellsOffset], 1u);
  }
}
atlas[atlasOffset + ${r.firstCell}u + index] = stored;`}))}if(N.push(b(e,{id:`${t}-mask-initialize-roots`,operation:U,invocationCount:p,bindings:[v(`roots`,S,`read_write`)],body:`roots[rootsOffset + index] = index;`})),o.length>0){let r=n(e,`${t}-intersections`,`uint32`,m),i=n(e,`${t}-marginals`,`uint32`,h),c=n(e,`${t}-eligible-pairs`,`uint32`,m),d=n(e,`${t}-pair-prefix`,`uint32`,m);N.push(x(e,{id:`${t}-clear-intersections`,operation:U,view:r,type:`u32`,value:`0u`}),x(e,{id:`${t}-clear-marginals`,operation:U,view:i,type:`u32`,value:`0u`}));for(let{left:n,right:c,column:l,row:u,width:d,height:f}of o){let o=a[n],m=a[c],h=o.firstCell+(u-o.rowOffset)*o.width+l-o.columnOffset,_=m.firstCell+(u-m.rowOffset)*m.width+l-m.columnOffset;N.push(b(e,{id:`${t}-overlap-${n}-${c}`,operation:U,invocationCount:d*f,bindings:[v(`atlas`,g),v(`intersections`,r,`atomic`),v(`marginals`,i,`atomic`)],body:`
let column = index % ${d}u;
let row = index / ${d}u;
let leftLabel = atlas[atlasOffset + ${h}u + row * ${o.width}u + column];
let rightLabel = atlas[atlasOffset + ${_}u + row * ${m.width}u + column];
if (leftLabel == ${O} || rightLabel == ${O}) { return; }
if (leftLabel < ${s}u) {
  atomicAdd(&marginals[marginalsOffset + ${c*p}u + leftLabel], 1u);
}
if (rightLabel < ${s}u) {
  atomicAdd(&marginals[marginalsOffset + ${n*p}u + rightLabel], 1u);
}
if (leftLabel < ${s}u && rightLabel < ${s}u) {
  atomicAdd(&intersections[intersectionsOffset + leftLabel * ${p}u + rightLabel], 1u);
}`}))}N.push(b(e,{id:`${t}-threshold-pairs`,operation:U,invocationCount:m,bindings:[v(`intersections`,r),v(`marginals`,i),v(`owners`,_),k,v(`eligible`,c,`read_write`)],declarations:j+M,body:`
let intersection = intersections[intersectionsOffset + index];
let threshold = parameters[parametersOffset];
var qualifies = 0u;
if (intersection != 0u && usableThreshold(threshold)) {
  let leftLabel = index / ${p}u;
  let rightLabel = index % ${p}u;
  let leftTile = owners[ownersOffset + leftLabel];
  let rightTile = owners[ownersOffset + rightLabel];
  let leftSize = marginals[marginalsOffset + rightTile * ${p}u + leftLabel];
  let rightSize = marginals[marginalsOffset + leftTile * ${p}u + rightLabel];
  let unionArea = leftSize + rightSize - intersection;
  qualifies = u32(exceedsMaskThreshold(intersection, unionArea, threshold));
}
eligible[eligibleOffset + index] = qualifies;`}),...new E({id:`${t}-scan-pairs`,input:c,output:d,mode:`inclusive`}).getCommandNodes(e)),l>0&&N.push(...H(e,{id:t,maximumIterations:l,eligible:c,prefix:d,roots:S,state:w,pairCapacity:u})),N.push(b(e,{id:`${t}-pair-status`,operation:U,invocationCount:1,bindings:[v(`prefix`,d),k,v(`pairStatus`,T,`read_write`)],declarations:j,body:`
pairStatus[pairStatusOffset] = u32(prefix[prefixOffset + ${m-1}u] > ${u}u);
pairStatus[pairStatusOffset + 1u] = u32(usableThreshold(parameters[parametersOffset]));`}))}else N.push(b(e,{id:`${t}-no-pairs`,operation:U,invocationCount:1,bindings:[k,v(`pairStatus`,T,`read_write`)],declarations:j,body:`
pairStatus[pairStatusOffset] = 0u;
pairStatus[pairStatusOffset + 1u] = u32(usableThreshold(parameters[parametersOffset]));`}));if(l===0&&N.push(b(e,{id:`${t}-trivial-convergence`,operation:U,invocationCount:1,bindings:[v(`state`,w,`read_write`)],body:`state[stateOffset] = 1u; state[stateOffset + 1u] = 0u;`})),s>0){for(let[n,r]of a.entries()){if(r.instanceCount===0)continue;let i=o.filter(e=>e.right===n).map(({left:e,column:t,row:n,width:r,height:i})=>{let o=a[e];return`
if (column >= ${t}u && column < ${t+r}u && row >= ${n}u && row < ${n+i}u) {
  let earlierLabel = atlas[atlasOffset + ${o.firstCell}u +
    (row - ${o.rowOffset}u) * ${o.width}u + (column - ${o.columnOffset}u)];
  if (earlierLabel < ${s}u && roots[rootsOffset + earlierLabel] == root) { return; }
}`}).join(`
`);N.push(b(e,{id:`${t}-tile-area-${n}`,operation:U,invocationCount:r.cellCount,bindings:[v(`atlas`,g),v(`roots`,S),v(`area`,C,`atomic`)],body:`
let label = atlas[atlasOffset + ${r.firstCell}u + index];
if (label >= ${s}u) { return; }
let root = roots[rootsOffset + label];
let column = ${r.columnOffset}u + index % ${r.width}u;
let row = ${r.rowOffset}u + index / ${r.width}u;
${i}
atomicAdd(&area[areaOffset + root], 1u);`}))}N.push(b(e,{id:`${t}-mask-results`,operation:U,invocationCount:s,bindings:[v(`roots`,S),v(`area`,C),v(`globalIds`,d.globalIds,`read_write`),v(`mergedArea`,d.mergedArea,`read_write`)],body:`
let root = roots[rootsOffset + index];
globalIds[globalIdsOffset + index] = root;
mergedArea[mergedAreaOffset + index] = area[areaOffset + root];`}))}let{status:P}=d;return N.push(b(e,{id:`${t}-mask-status`,operation:U,invocationCount:1,bindings:[v(`invalidCells`,y),v(`pairStatus`,T),v(`state`,w),v(`candidateOverflow`,P.candidateOverflow,`read_write`),v(`invalidCount`,P.invalidCount,`read_write`),v(`complete`,P.complete,`read_write`)],body:`
let lostPairs = pairStatus[pairStatusOffset];
let didConverge = state[stateOffset];
let invalid = invalidCells[invalidCellsOffset];
candidateOverflow[candidateOverflowOffset] = lostPairs;
invalidCount[invalidCountOffset] = invalid;
complete[completeOffset] = u32(didConverge != 0u && lostPairs == 0u && invalid == 0u && pairStatus[pairStatusOffset + 1u] != 0u);`}),b(e,{id:`${t}-iteration-status`,operation:U,invocationCount:1,bindings:[v(`state`,w),v(`iterationCount`,P.iterationCount,`read_write`),v(`converged`,P.converged,`read_write`),v(`iterationLimitReached`,P.iterationLimitReached,`read_write`)],body:`
let didConverge = state[stateOffset];
iterationCount[iterationCountOffset] = state[stateOffset + 1u];
converged[convergedOffset] = didConverge;
iterationLimitReached[iterationLimitReachedOffset] = 1u - didConverge;`})),N}var K=[`count`,`requiredCount`,`overflow`,`complete`,`invalidCount`],q=[`candidateOverflow`,`iterationCount`,`converged`,`iterationLimitReached`,`complete`,`invalidCount`];function J(e,n,r){t(e,typeof n==`object`&&!!n,`output.status must provide the named result views`);let a=i(e,n,r);for(let t of r)Y(e,`output.status.${t}`,a[t],`uint32`,1);return a}function Y(e,t,n,r,i){l(n,[r],{id:e,contributor:`GPUInstanceDeduplication`},t),i!==void 0&&s(e,t,n,i)}var X=class{id;props;estimatedCommandNodeCount;maskPlan;constructor(n){let i=r(n,[`id`,`mode`,`parameters`,`output`]),o=i.id??`instance-deduplication`;if(this.id=o,t(o,i.mode===`boxes`||i.mode===`masks`,`mode must be 'boxes' or 'masks'`),t(o,i.output!==null&&typeof i.output==`object`,`output must provide caller-owned result views`),Y(o,`parameters`,i.parameters,`float32`,3),i.mode===`boxes`){let a=r(n,[`boxes`,`scores`,`classIds`,`classAgnostic`,`suppression`,`maximumBoxes`,`spatialContext`]),s=r(i.output,[`ids`,`scores`,`status`]),l=Object.freeze({...i,...a,mode:`boxes`,spatialContext:e(o,a.spatialContext),output:Object.freeze({...s,status:J(o,s.status,K)})}),u=l.suppression??`hard`;t(o,[`hard`,`linear`,`gaussian`].includes(u),`suppression must be 'hard', 'linear' or 'gaussian'`),t(o,l.classAgnostic===void 0||typeof l.classAgnostic==`boolean`,`classAgnostic must be a boolean`);let d=u===`hard`?j:256,f=l.maximumBoxes??d;c(o,`maximumBoxes`,f,0,d),Y(o,`boxes`,l.boxes,`float32x4`),c(o,`boxes.length`,l.boxes.length,0,f),Y(o,`scores`,l.scores,`float32`,l.boxes.length),Y(o,`classIds`,l.classIds,`uint32`,l.boxes.length),Y(o,`output.ids`,s.ids,`uint32`),c(o,`output.ids.length`,s.ids.length,0,f),Y(o,`output.scores`,s.scores,`float32`,s.ids.length),this.props=l,this.estimatedCommandNodeCount=u===`hard`?64:5}else{let e=r(n,[`grid`,`tiles`,`maximumInstances`,`pairCapacity`,`maximumIterations`]),a=r(i.output,[`globalIds`,`mergedArea`,`status`]);t(o,Array.isArray(e.tiles),`tiles must be an array of placed label bands`);let s=e.tiles.length;c(o,`tiles.length`,s,1,16),t(o,e.grid!==null&&typeof e.grid==`object`&&Array.isArray(e.grid.affine),`grid must have a six-coefficient raster affine`);let l=Object.freeze({...i,...e,mode:`masks`,grid:O(e.grid),tiles:Object.freeze(Array.from({length:s},(n,i)=>{let a=e.tiles[i];t(o,typeof a==`object`&&!!a,`tiles[${i}] must be a placed label band`);let s=r(a,[`columnOffset`,`rowOffset`,`width`,`height`,`instanceCount`,`labels`]);return t(o,s.labels?.storage?.kind===`buffer`||s.labels?.storage?.kind===`texture`,`tiles[${i}].labels.storage.kind must be 'buffer' or 'texture'`),Object.freeze({...s,labels:Object.freeze(p(s.labels))})})),output:Object.freeze({...a,status:J(o,a.status,q)})});this.maskPlan=W(o,l),Y(o,`output.globalIds`,a.globalIds,`uint32`,this.maskPlan.instanceCount),Y(o,`output.mergedArea`,a.mergedArea,`uint32`,this.maskPlan.instanceCount),this.props=l,this.estimatedCommandNodeCount=32+l.tiles.length*4+this.maskPlan.overlaps.length+this.maskPlan.iterations*4}let{inputs:s,outputs:l}=Z(this.props);a(o,l,{strictAlignedBindings:!0}),d(o,l,s),u(o,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n,maskPlan:r}=this,{inputs:i,outputs:a}=Z(n),s=[...Object.values(i),...Object.values(a)];if(o(t,e,s),n.mode===`boxes`){let r=n.boxes.length,i=(n.suppression??`hard`)===`hard`;return g(e,t,s,{"box pair matrix":r*(i?Math.ceil(r/32):r)*4,"box order or score state":r*4,"box control":12}),B(e,t,n)}if(r){for(let n of r.tiles)m(t,e,n.labels,[]);let i=Math.max(1,r.instanceCount);return g(e,t,s,{"mask atlas":r.atlasCellCount*4,"largest native label or validity plane":Math.max(...r.tiles.map(e=>e.cellCount))*4,"mask instance pairs":i**2*4,"mask overlap marginals":i*n.tiles.length*4,"mask union roots or proposals":i*4,"mask retained pairs":n.pairCapacity*4,"mask round state":16,"mask indirect dispatch slots":24}),G(e,t,n,r)}return[]}};function Z(e){let t={parameters:e.parameters},n={};if(e.mode===`boxes`)Object.assign(t,{boxes:e.boxes,scores:e.scores,classIds:e.classIds}),Object.assign(n,{"output.ids":e.output.ids,"output.scores":e.output.scores});else{for(let[n,r]of e.tiles.entries()){let e=`tiles[${n}].labels`;r.labels.storage.kind===`buffer`&&(t[`${e}.values`]=r.labels.storage.values),r.labels.validity&&(t[`${e}.validity`]=r.labels.validity)}Object.assign(n,{"output.globalIds":e.output.globalIds,"output.mergedArea":e.output.mergedArea})}for(let[t,r]of Object.entries(e.output.status))n[`output.status.${t}`]=r;return{inputs:t,outputs:n}}export{F as n,X as t};