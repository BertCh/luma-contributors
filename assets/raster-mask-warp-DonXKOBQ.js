import{d as e,s as t,t as n}from"./wgsl-kernel-nodes-fscJqtt3.js";import{rt as r}from"./dist-DkmyNt-b.js";import{C as i,N as a,O as o,_ as s,j as c,v as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as d}from"./analysis-validation-error-CvcPbFHS.js";import{d as f,n as p,r as m}from"./construction-snapshot-DoJVhTks.js";import{a as h,i as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as _}from"./gpu-reduction-3lRYdrui.js";import{t as v}from"./binary-search-wgsl-KqEjkes6.js";import{n as y}from"./uint64-wgsl-j3I60ZlC.js";import{p as b,r as x}from"./wgsl-common-BKrfDSni.js";import{o as S}from"./palette-DV5vWmEG.js";import{n as C}from"./define-run-CmSjKmXo.js";import{a as w}from"./pointer-overlay-BrluZLp7.js";import{Ro as T,zo as E}from"./entry-preview-BpX85BBF.js";var D=Object.freeze({unmatched:0,matched:1,ambiguous:2,unavailable:3,unused:4});Object.freeze([`unmatched`,`matched`,`ambiguous`,`unavailable`,`unused`]);function O(e,t,n,r,i){if(d(e,n===void 0==(r===void 0),`association and output.association must be supplied together`),n===void 0||r===void 0)return;d(e,t===`uint32`,`association requires uint32 instance input`),d(e,typeof n==`object`&&!!n,`association must supply instance capacities, ID tables and currentInstances`);let a=p(n,[`previousInstanceCapacity`,`currentInstanceCapacity`,`previousInstanceIds`,`currentInstanceIds`,`currentInstances`,`currentComplete`]);for(let t of[`previousInstanceCapacity`,`currentInstanceCapacity`])s(e,`association.${t}`,a[t],1,256);d(e,a.currentInstances!==null&&typeof a.currentInstances==`object`,`association.currentInstances must supply a uint32 raster band`),d(e,typeof r==`object`&&!!r,`output.association must supply previous, current and status`);let o=p(r,[`previous`,`current`,`status`]),{status:c}=o;d(e,typeof c==`object`&&!!c,`output.association.status must supply complete and invalidCount`);function l(t){let n=o[t];return d(e,typeof n==`object`&&!!n,`output.association.${t} must supply matchedInstanceIds, intersectionOverUnion and associationStatus`),p(n,[`matchedInstanceIds`,`intersectionOverUnion`,`associationStatus`])}return{...a,output:{previous:l(`previous`),current:l(`current`),status:m(e,c,[`complete`,`invalidCount`],`output.association.status`,i)}}}var k=`
const INVALID_DICTIONARY_WORD: u32 = 0u;
const INVALID_PIXEL_WORD: u32 = 1u;
const INCOMPLETE_INPUT_WORD: u32 = 2u;
const MISSING: u32 = 0xffffffffu;
`,A=`
override PREVIOUS_INSTANCE_CAPACITY: u32;
override CURRENT_INSTANCE_CAPACITY: u32;
`,j=`
${k}
${A}
const TALLY_HEADER_LENGTH: u32 = 3u;
fn previousAreaAddress(row: u32) -> u32 {
  return talliesOffset + TALLY_HEADER_LENGTH + row;
}
fn currentAreaAddress(row: u32) -> u32 {
  return previousAreaAddress(PREVIOUS_INSTANCE_CAPACITY) + row;
}
fn intersectionAddress(previousRow: u32, currentRow: u32) -> u32 {
  return currentAreaAddress(CURRENT_INSTANCE_CAPACITY) +
    previousRow * CURRENT_INSTANCE_CAPACITY + currentRow;
}
`,M=`
// Choice rows for the previous dictionary precede choice rows for the current dictionary.
// Each row contains the chosen opposite row (or a sentinel), intersection and union.
const CHOICE_STRIDE: u32 = 3u;
const TIED_CHOICE: u32 = 0xfffffffeu;
`;function ee(e){let t=e.length>0?`
if (index == 0u && (${e.map(e=>`${e}[${e}Offset] != 1u`).join(` || `)})) {
  atomicStore(&tallies[talliesOffset + INCOMPLETE_INPUT_WORD], 1u);
}`:``;function n(e,t){return`
if (index < ${t}) {
  let address = ${e}Offset + index;
  let instanceId = ${e}[address];
  if (instanceId != MISSING) {
    var invalid = instanceId == 0u;
    if (index > 0u) {
      invalid = invalid || ${e}[address - 1u] >= instanceId;
    }
    // The dictionary capacity caps the prefix walk at 255 entries. Count every live row
    // after padding, even if the immediately preceding row was live and ordered.
    for (var earlierRow = 0u; earlierRow < index && !invalid; earlierRow++) {
      invalid = ${e}[${e}Offset + earlierRow] == MISSING;
    }
    if (invalid) { atomicAdd(&tallies[talliesOffset + INVALID_DICTIONARY_WORD], 1u); }
  }
}`}return{declarations:k+A,body:t+n(`previousInstanceIds`,`PREVIOUS_INSTANCE_CAPACITY`)+n(`currentInstanceIds`,`CURRENT_INSTANCE_CAPACITY`)}}function N(e){return{declarations:j+v(`previousInstanceIds`)+v(`currentInstanceIds`),body:`
if (atomicLoad(&tallies[talliesOffset + INVALID_DICTIONARY_WORD]) != 0u ||
    atomicLoad(&tallies[talliesOffset + INCOMPLETE_INPUT_WORD]) != 0u ||
    warpedValidity[warpedValidityOffset + index] == 0u) { return; }
${e?`if (currentValidity[currentValidityOffset + index] == 0u) { return; }`:``}
let currentId = currentInstances[currentInstancesOffset + index];
if (currentId == MISSING) { return; }
let previousId = warpedInstances[warpedInstancesOffset + index];
if (previousId == 0u && currentId == 0u) { return; }
var previousRow = MISSING;
var currentRow = MISSING;
if (previousId != 0u) {
  previousRow = lowerBoundPreviousInstanceIds(0u, PREVIOUS_INSTANCE_CAPACITY, previousId);
  if (previousRow == PREVIOUS_INSTANCE_CAPACITY ||
      previousInstanceIds[previousInstanceIdsOffset + previousRow] != previousId) {
    atomicAdd(&tallies[talliesOffset + INVALID_PIXEL_WORD], 1u);
    return;
  }
}
if (currentId != 0u) {
  currentRow = lowerBoundCurrentInstanceIds(0u, CURRENT_INSTANCE_CAPACITY, currentId);
  if (currentRow == CURRENT_INSTANCE_CAPACITY ||
      currentInstanceIds[currentInstanceIdsOffset + currentRow] != currentId) {
    atomicAdd(&tallies[talliesOffset + INVALID_PIXEL_WORD], 1u);
    return;
  }
}
if (previousRow != MISSING) { atomicAdd(&tallies[previousAreaAddress(previousRow)], 1u); }
if (currentRow != MISSING) { atomicAdd(&tallies[currentAreaAddress(currentRow)], 1u); }
if (previousRow != MISSING && currentRow != MISSING) {
  atomicAdd(&tallies[intersectionAddress(previousRow, currentRow)], 1u);
}
`}}var te={declarations:j+M+y,body:`
let isPrevious = index < PREVIOUS_INSTANCE_CAPACITY;
let row = index - select(PREVIOUS_INSTANCE_CAPACITY, 0u, isPrevious);
let oppositeCapacity = select(PREVIOUS_INSTANCE_CAPACITY, CURRENT_INSTANCE_CAPACITY, isPrevious);
var chosenRow = MISSING;
var bestIntersection = 0u;
var bestUnion = 1u;
var tied = false;
// Both capacities are construction-validated against the dense association limit.
for (var oppositeRow = 0u; oppositeRow < oppositeCapacity; oppositeRow++) {
  let previousRow = select(oppositeRow, row, isPrevious);
  let currentRow = select(row, oppositeRow, isPrevious);
  let intersection = tallies[intersectionAddress(previousRow, currentRow)];
  if (intersection == 0u) { continue; }
  let unionCount = tallies[previousAreaAddress(previousRow)] +
    tallies[currentAreaAddress(currentRow)] - intersection;
  // Exact cross-products distinguish equal ratios from unequal ratios rounded to the same f32.
  let comparison = compareUint64(
    multiplyUint32Wide(intersection, bestUnion), multiplyUint32Wide(bestIntersection, unionCount)
  );
  if (comparison > 0i) {
    bestIntersection = intersection;
    bestUnion = unionCount;
    chosenRow = oppositeRow;
    tied = false;
  } else if (comparison == 0i) {
    tied = true;
  }
}
let address = choicesOffset + index * CHOICE_STRIDE;
choices[address] = select(chosenRow, TIED_CHOICE, tied);
choices[address + 1u] = bestIntersection;
choices[address + 2u] = bestUnion;
`},P=k+`
fn countInvalid() -> u32 {
  return tallies[talliesOffset + INVALID_DICTIONARY_WORD] + tallies[talliesOffset + INVALID_PIXEL_WORD];
}
fn isComplete() -> bool {
  return countInvalid() == 0u && tallies[talliesOffset + INCOMPLETE_INPUT_WORD] == 0u;
}
`;function F(e){let t=e===`previous`,n=t?`index`:`PREVIOUS_INSTANCE_CAPACITY + index`,r=t?`PREVIOUS_INSTANCE_CAPACITY + chosenRow`:`chosenRow`,i=D;return{declarations:P+M+x+`override PREVIOUS_INSTANCE_CAPACITY: u32;`,body:`
let statusAddress = associationStatusOffset + index;
matchedInstanceIds[matchedInstanceIdsOffset + index] = MISSING;
intersectionOverUnion[intersectionOverUnionOffset + index] = getNaN();
if (!isComplete()) {
  associationStatus[statusAddress] = ${i.unavailable}u;
  return;
}
if (ownInstanceIds[ownInstanceIdsOffset + index] == MISSING) {
  associationStatus[statusAddress] = ${i.unused}u;
  return;
}
let address = choicesOffset + (${n}) * CHOICE_STRIDE;
let chosenRow = choices[address];
if (chosenRow == MISSING) {
  associationStatus[statusAddress] = ${i.unmatched}u;
  return;
}
associationStatus[statusAddress] = ${i.ambiguous}u;
if (chosenRow == TIED_CHOICE) { return; }
let reciprocalAddress = choicesOffset + (${r}) * CHOICE_STRIDE;
if (choices[reciprocalAddress] != index) { return; }
matchedInstanceIds[matchedInstanceIdsOffset + index] = oppositeInstanceIds[oppositeInstanceIdsOffset + chosenRow];
intersectionOverUnion[intersectionOverUnionOffset + index] =
  f32(choices[address + 1u]) / f32(choices[address + 2u]);
associationStatus[statusAddress] = ${i.matched}u;
`}}var I={declarations:P,body:`
complete[completeOffset] = select(0u, 1u, isComplete());
invalidCount[invalidCountOffset] = countInvalid();
`},L=`GPURasterMaskWarp`,ne=7;function re(e,{id:t,association:n}){if(!n)return;o(t,`association storage bindings per shader stage`,ne,e.device.limits.maxStorageBuffersPerShaderStage,`maxStorageBuffersPerShaderStage`);let{tallyLength:r,choiceLength:a}=R(n);for(let[n,o]of[[`tallies`,r],[`choices`,a]])i(e.device,t,`association ${n} scratch`,o*Uint32Array.BYTES_PER_ELEMENT,`reduce association instance capacities`)}function ie(r,{id:i,association:a,pixelCount:o,output:s,inputComplete:c,flowComplete:l}){if(!a)return[];let{previousInstanceCapacity:u,currentInstanceCapacity:d}=a,{tallyLength:p,choiceLength:m}=R(a),h=f(r,`${i}-internal-association-tallies`,`uint32`,p),g=f(r,`${i}-internal-association-choices`,`uint32`,m),_=e(`tallies`,h),v=e(`tallies`,h,`atomic`),y=e(`choices`,g),b=[e(`previousInstanceIds`,a.previousInstanceIds),e(`currentInstanceIds`,a.currentInstanceIds)],x=[];c&&x.push(e(`previousCertificate`,c)),l&&x.push(e(`flowCertificate`,l)),a.currentComplete&&x.push(e(`currentCertificate`,a.currentComplete));let S={PREVIOUS_INSTANCE_CAPACITY:u,CURRENT_INSTANCE_CAPACITY:d},C=[n(r,{id:`${i}-association-clear`,operation:L,view:h,type:`u32`,value:`0u`}),t(r,{id:`${i}-association-validate`,operation:L,invocationCount:Math.max(u,d),constants:S,bindings:[v,...b,...x],...ee(x.map(e=>e.name))}),t(r,{id:`${i}-association-accumulate`,operation:L,invocationCount:o,constants:S,bindings:[v,...b,e(`warpedInstances`,s.values),e(`warpedValidity`,s.validity),e(`currentInstances`,a.currentValues),...a.currentValidity?[e(`currentValidity`,a.currentValidity)]:[]],...N(a.currentValidity!==void 0)}),t(r,{id:`${i}-association-select`,operation:L,invocationCount:u+d,constants:S,bindings:[_,e(`choices`,g,`read_write`)],...te})];for(let n of[`previous`,`current`]){let o=n===`previous`,s=a.output[n];C.push(t(r,{id:`${i}-association-publish-${n}`,operation:L,invocationCount:o?u:d,constants:{PREVIOUS_INSTANCE_CAPACITY:u},bindings:[_,y,e(`ownInstanceIds`,o?a.previousInstanceIds:a.currentInstanceIds),e(`oppositeInstanceIds`,o?a.currentInstanceIds:a.previousInstanceIds),e(`matchedInstanceIds`,s.matchedInstanceIds,`read_write`),e(`intersectionOverUnion`,s.intersectionOverUnion,`read_write`),e(`associationStatus`,s.associationStatus,`read_write`)],...F(n)}))}return C.push(t(r,{id:`${i}-association-status`,operation:L,invocationCount:1,bindings:[_,e(`complete`,a.output.status.complete,`read_write`),e(`invalidCount`,a.output.status.invalidCount,`read_write`)],...I})),C}function R(e){let{previousInstanceCapacity:t,currentInstanceCapacity:n}=e,r=t+n;return{tallyLength:3+r+t*n,choiceLength:3*r}}var z=2**23,ae=2**24,B=Object.freeze({uncovered:0,covered:1,occluded:2}),oe=`raster-mask-warp`,V=[`complete`,`unresolvedCount`];function se(e,t){d(e,typeof t==`object`&&!!t,`grid must declare width and height`);let{width:n,height:r}=p(t,[`width`,`height`]);s(e,`grid.width`,n,1,z),s(e,`grid.height`,r,1,z);let i=n*r;return s(e,`grid pixel count`,i,1,ae),{width:n,height:r,pixelCount:i}}function H(e,t,n){d(e,t===`uint32`||t===`float32`,`input.format must be uint32 instance IDs or float32 probabilities`),d(e,n===`nearest`||t===`float32`&&n===`bilinear`,`sampling must be 'nearest' for uint32 or 'nearest' or 'bilinear' for float32`)}var U=`
const UNCOVERED: u32 = ${B.uncovered}u;
const COVERED: u32 = ${B.covered}u;
const OCCLUDED: u32 = ${B.occluded}u;
`;function W(e){return{declarations:U,body:`
let address = coverageOffset + index;
if (visibility[visibilityOffset + index] == 0u) {
  coverage[address] = OCCLUDED;
  return;
}
// COVERED is provisional until the sampling pass resolves this pixel.
coverage[address] = select(UNCOVERED, COVERED, ${[e.flowValidity&&`flowUsable[flowUsableOffset + index] != 0u`,e.inputComplete&&`inputCertificate[inputCertificateOffset] == 1u`,e.flowComplete&&`flowCertificate[flowCertificateOffset] == 1u`].filter(Boolean).join(` && `)||`true`});
`}}function G(e){let t=e.format===`uint32`,n=t?`u32`:`f32`,r=t?`0xffffffffu`:`getNaN()`,i=t?`return inputValues[inputValuesOffset + sourceIndex];`:`
  let value = inputValues[inputValuesOffset + sourceIndex];
  if (!isFiniteValue(value) || value < 0.0 || value > 1.0) { return ${r}; }
  return value;`;return{declarations:`
override WIDTH: u32;
override HEIGHT: u32;
${U}
${b}
${t?``:x}

fn readPreviousPixel(pixel: vec2u) -> ${n} {
  let sourceIndex = pixel.y * WIDTH + pixel.x;
  ${e.inputValidity?`if (sourceUsable[sourceUsableOffset + sourceIndex] == 0u) { return ${r}; }`:``}
  ${i}
}

fn gatherPreviousPixel(destinationPixel: vec2i, displacement: vec2f) -> ${n} {
  // Express the source domain relative to the destination center. Its integer origin never
  // enters a float32 sum with a subpixel displacement.
  let firstCenterOffset = vec2f(-destinationPixel);
  let lastCenter = vec2i(i32(WIDTH) - 1, i32(HEIGHT) - 1);
  let lastCenterOffset = vec2f(lastCenter - destinationPixel);
  ${e.sampling===`nearest`?ce(r):le}
}
`,body:`
let coverageAddress = coverageOffset + index;
let valueAddress = warpedValuesOffset + index;
let validityAddress = destinationUsableOffset + index;
warpedValues[valueAddress] = ${r};
destinationUsable[validityAddress] = 0u;
if (coverage[coverageAddress] != COVERED) { return; }
coverage[coverageAddress] = UNCOVERED;

let displacement = vec2f(
  horizontalFlow[horizontalFlowOffset + index], verticalFlow[verticalFlowOffset + index]);
if (!isFiniteValue(displacement.x) || !isFiniteValue(displacement.y)) { return; }
let destinationPixel = vec2i(i32(index % WIDTH), i32(index / WIDTH));
let value = gatherPreviousPixel(destinationPixel, displacement);
if (${t?`value == 0xffffffffu`:`!isFiniteValue(value)`}) { return; }
warpedValues[valueAddress] = value;
destinationUsable[validityAddress] = 1u;
coverage[coverageAddress] = COVERED;
`}}function ce(e){return`
  // The source domain extends half a pixel beyond the outer centers. The upper edge is open.
  if (any(displacement < firstCenterOffset - vec2f(0.5)) ||
      any(displacement >= lastCenterOffset + vec2f(0.5))) {
    return ${e};
  }
  let lowerOffset = floor(displacement);
  let stepUp = displacement >= lowerOffset + vec2f(0.5);
  let nearestOffset = vec2i(lowerOffset) + select(vec2i(0), vec2i(1), stepUp);
  return readPreviousPixel(vec2u(destinationPixel + nearestOffset));
`}var le=`
  // A position outside the closed center domain needs an off-grid tap with positive weight.
  if (any(displacement < firstCenterOffset) || any(displacement > lastCenterOffset)) {
    return getNaN();
  }
  let lowerOffset = floor(displacement);
  let upperOffset = ceil(displacement);
  let lower = vec2u(destinationPixel + vec2i(lowerOffset));
  let upper = vec2u(destinationPixel + vec2i(upperOffset));
  // Compute both weights from the displacement so a small tap survives a rounded complement.
  // At exact centers the upper and lower taps coincide.
  let lowerWeight = select(upperOffset - displacement, vec2f(1.0), lowerOffset == upperOffset);
  let upperWeight = displacement - lowerOffset;
  let upperLeft = readPreviousPixel(lower);
  let upperRight = readPreviousPixel(vec2u(upper.x, lower.y));
  let lowerLeft = readPreviousPixel(vec2u(lower.x, upper.y));
  let lowerRight = readPreviousPixel(upper);
  if (!isFiniteValue(upperLeft) || !isFiniteValue(upperRight) ||
      !isFiniteValue(lowerLeft) || !isFiniteValue(lowerRight)) {
    return getNaN();
  }
  let upperRow = upperLeft * lowerWeight.x + upperRight * upperWeight.x;
  let lowerRow = lowerLeft * lowerWeight.x + lowerRight * upperWeight.x;
  return clamp(upperRow * lowerWeight.y + lowerRow * upperWeight.y, 0.0, 1.0);
`,K=`GPURasterMaskWarp`,q=256;function ue(e){return Math.max(1,Math.ceil(Math.log2(e)/Math.log2(q)))}function de(n,r){let{id:a,pixelCount:o,width:s,height:c,output:l}=r,{complete:u,unresolvedCount:d}=l.status??{};h(n,a,{...r.namedInputs,...r.namedOutputs}),re(n,r),(u||d)&&i(n.device,a,`coverage reduction scratch`,Math.ceil(o/q)*Uint32Array.BYTES_PER_ELEMENT,`reduce grid pixel count`);let p=e(`coverage`,l.coverage,`read_write`),m=[t(n,{id:`${a}-eligibility`,operation:K,invocationCount:o,bindings:[p,e(`visibility`,r.visibility),...r.flowValidity?[e(`flowUsable`,r.flowValidity)]:[],...r.inputComplete?[e(`inputCertificate`,r.inputComplete)]:[],...r.flowComplete?[e(`flowCertificate`,r.flowComplete)]:[]],...W(r)}),t(n,{id:`${a}-sample`,operation:K,invocationCount:o,constants:{WIDTH:s,HEIGHT:c},bindings:[p,e(`inputValues`,r.inputValues),e(`horizontalFlow`,r.flow.u),e(`verticalFlow`,r.flow.v),e(`warpedValues`,l.values,`read_write`),e(`destinationUsable`,l.validity,`read_write`),...r.inputValidity?[e(`sourceUsable`,r.inputValidity)]:[]],...G(r)})];if(u||d){let r=f(n,`${a}-valid-count`,`uint32`,1);m.push(...new _({id:`${a}-sum-validity`,input:l.validity,output:r,operation:`sum`}).getCommandNodes(n),t(n,{id:`${a}-status`,operation:K,invocationCount:1,constants:{PIXEL_COUNT:o},bindings:[e(`validCount`,r),...u?[e(`complete`,u,`read_write`)]:[],...d?[e(`unresolvedCount`,d,`read_write`)]:[]],declarations:`override PIXEL_COUNT: u32;`,body:`
let unavailable = PIXEL_COUNT - validCount[validCountOffset];
${u?`complete[completeOffset] = select(0u, 1u, unavailable == 0u);`:``}
${d?`unresolvedCount[unresolvedCountOffset] = unavailable;`:``}
`}))}return m.push(...ie(n,r)),m}var fe=class{id;estimatedCommandNodeCount;plan;constructor(e){this.plan=pe(e),this.id=this.plan.id,this.estimatedCommandNodeCount=this.plan.estimatedCommandNodeCount}getCommandNodes(e){return de(e,this.plan)}};function pe(e){d(oe,typeof e==`object`&&!!e,`props must supply grid, input, flow, visibility, sampling and output`);let t=p(e,[`id`,`grid`,`input`,`flow`,`flowValidity`,`visibility`,`inputComplete`,`flowComplete`,`sampling`,`association`,`output`]),n=t.id??`raster-mask-warp`,{width:r,height:i,pixelCount:a}=se(n,t.grid);d(n,t.input!==null&&typeof t.input==`object`,`input must be a uint32 or float32 buffer band`);let{format:o,storage:s,validity:c,noDataValue:f,scale:h,offset:_}=p(t.input,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);H(n,o,t.sampling),d(n,s?.kind===`buffer`,`input.storage must be a buffer`),d(n,f===void 0||o===`uint32`&&f===4294967295,`input.noDataValue must be undefined or 0xffffffff for uint32. Use input.validity for other missing samples`),d(n,(h===void 0||h===1)&&(_===void 0||_===0),`input.scale and input.offset must be identity (1 and 0). Supply calibrated values`);let v=s.values;J(n,`input.storage.values`,v,o,a),d(n,t.flow!==null&&typeof t.flow==`object`,`flow must supply u and v views`);let y=p(t.flow,[`u`,`v`]);J(n,`flow.u`,y.u,`float32`,a),J(n,`flow.v`,y.v,`float32`,a);let{flowValidity:b,visibility:x,inputComplete:S,flowComplete:C}=t;J(n,`visibility`,x,`uint32`,a);let w={"input.validity":c,flowValidity:b,inputComplete:S,flowComplete:C};for(let[e,t]of Object.entries(w))t!==void 0&&J(n,e,t,`uint32`,e===`inputComplete`||e===`flowComplete`?1:a);d(n,t.output!==null&&typeof t.output==`object`,`output must supply values, validity and coverage`);let T=p(t.output,[`values`,`validity`,`coverage`,`status`,`association`]),E=T.status;d(n,E===void 0||typeof E==`object`&&!!E,`output.status must map complete and unresolvedCount to views`);let D={values:T.values,validity:T.validity,coverage:T.coverage,status:E&&m(n,E,V)};J(n,`output.values`,D.values,o,a),J(n,`output.validity`,D.validity,`uint32`,a),J(n,`output.coverage`,D.coverage,`uint32`,a);for(let e of V){let t=D.status?.[e];t!==void 0&&J(n,`output.status.${e}`,t,`uint32`,1)}let O=me(n,o,a,t.association,T.association),k={"input.storage.values":v,"flow.u":y.u,"flow.v":y.v,visibility:x,...w,...O?.namedInputs},A={"output.values":D.values,"output.validity":D.validity,"output.coverage":D.coverage,"output.status.complete":D.status?.complete,"output.status.unresolvedCount":D.status?.unresolvedCount},j={...A,...O?.namedOutputs};if(g(n,A),O){g(n,j,{separateDispatches:!0});for(let e of Object.values(O.writableGroups))g(n,e,{strictAlignedBindings:!0})}u(n,j,k);let M=2+(D.status?.complete||D.status?.unresolvedCount?ue(a)+2:0)+(O?7:0);return l(n,M),{id:n,width:r,height:i,pixelCount:a,format:o,sampling:t.sampling,inputValues:v,inputValidity:c,flow:y,flowValidity:b,visibility:x,inputComplete:S,flowComplete:C,output:D,association:O,namedInputs:k,namedOutputs:j,estimatedCommandNodeCount:M}}function me(e,t,n,r,i){let a=O(e,t,r,i,`views`);if(!a)return;let{previousInstanceCapacity:o,currentInstanceCapacity:s}=a,{format:c,storage:l,validity:u,noDataValue:f,scale:m,offset:h}=p(a.currentInstances,[`format`,`storage`,`validity`,`noDataValue`,`scale`,`offset`]);d(e,c===`uint32`&&l?.kind===`buffer`,`association.currentInstances must use uint32 buffer storage`),d(e,f===void 0||f===4294967295,`association.currentInstances.noDataValue must be undefined or 0xffffffff`),d(e,(m===void 0||m===1)&&(h===void 0||h===0),`association.currentInstances.scale and offset must be identity (1 and 0)`);let g=l.values,_={"association.previousInstanceIds":a.previousInstanceIds,"association.currentInstanceIds":a.currentInstanceIds,"association.currentInstances.storage.values":g,"association.currentInstances.validity":u,"association.currentComplete":a.currentComplete};J(e,`association.previousInstanceIds`,a.previousInstanceIds,`uint32`,o),J(e,`association.currentInstanceIds`,a.currentInstanceIds,`uint32`,s),J(e,`association.currentInstances.storage.values`,g,`uint32`,n),u!==void 0&&J(e,`association.currentInstances.validity`,u,`uint32`,n),a.currentComplete!==void 0&&J(e,`association.currentComplete`,a.currentComplete,`uint32`,1);let v={previous:{},current:{},status:{}};for(let t of[`previous`,`current`]){let n=t===`previous`?o:s,r=a.output[t];for(let i of[`matchedInstanceIds`,`intersectionOverUnion`,`associationStatus`]){let a=`output.association.${t}.${i}`,o=r[i];J(e,a,o,i===`intersectionOverUnion`?`float32`:`uint32`,n),v[t][a]=o}}for(let t of[`complete`,`invalidCount`]){let n=`output.association.status.${t}`,r=a.output.status[t];J(e,n,r,`uint32`,1),v.status[n]=r}return{previousInstanceCapacity:o,currentInstanceCapacity:s,previousInstanceIds:a.previousInstanceIds,currentInstanceIds:a.currentInstanceIds,currentValues:g,currentValidity:u,currentComplete:a.currentComplete,output:a.output,namedInputs:_,namedOutputs:{...v.previous,...v.current,...v.status},writableGroups:v}}function J(e,t,n,i,o){c(n,[i],`${e} ${t}`,e),a(e,t,n,o),d(e,(n.buffer.usage&r.STORAGE)!==0,`${t} buffer usage must include Buffer.STORAGE`)}var Y={width:48,height:32},X={columns:Y.width,rows:Y.height},Z=Y.width*Y.height,Q=4262605911,$=7,he=T.map(({color:e})=>S(e)),ge=C({parameters:E,caption:`Move two synthetic instances with supplied flow. The pink occluder stays fixed in the target frame.`,createInputs(){let e=new Uint32Array(Z),t=new Uint32Array(Z).fill(1);for(let n=0;n<Z;n++){let r=n%Y.width,i=Math.floor(n/Y.width);i>=7&&i<21&&r>=10&&r<20&&(e[n]=Q),i>=12&&i<24&&r>=20&&r<34&&(e[n]=$),i>=11&&i<23&&r>=26&&r<30&&(t[n]=0)}return{instances:e,visibility:t}},build(e,n){let r=e.upload(`previous-instances`,`uint32`,n.instances),i=e.upload(`previous-foreground`,`float32`,Float32Array.from(n.instances,e=>e===0?NaN:1)),a=e.upload(`target-visibility`,`uint32`,n.visibility),o=e.allocate(`flow-u`,`float32`,Z),s=e.allocate(`flow-v`,`float32`,Z),c=e.allocate(`warped-instances`,`uint32`,Z),l=e.allocate(`coverage`,`uint32`,Z),u=e.allocate(`validity`,`uint32`,Z),d=e.allocate(`display-classes`,`uint32`,Z);e.graph.add(new fe({grid:Y,input:{id:r.id,format:`uint32`,storage:{kind:`buffer`,values:r.view}},flow:{u:o.view,v:s.view},visibility:a.view,sampling:`nearest`,output:{values:c.view,validity:u.view,coverage:l.view}})),e.graph.add({getCommandNodes:e=>[t(e,{id:`mask-warp-display`,operation:`MaskWarpDisplay`,invocationCount:Z,bindings:[{name:`warpedIds`,view:c.view,type:`u32`,access:`read`},{name:`coverageCodes`,view:l.view,type:`u32`,access:`read`},{name:`displayCodes`,view:d.view,type:`u32`,access:`read_write`}],body:`
let cellCoverage = coverageCodes[coverageCodesOffset + index];
let instanceId = warpedIds[warpedIdsOffset + index];
var displayClass = 3u;
if (cellCoverage == ${B.covered}u) {
  displayClass = select(0u, 1u, instanceId == ${Q}u);
  displayClass = select(displayClass, 2u, instanceId == ${$}u);
} else if (cellCoverage == ${B.occluded}u) {
  displayClass = 4u;
}
displayCodes[displayCodesOffset + index] = displayClass;
`})]});let f=new Float32Array(Z),p=new Float32Array(Z);return{outputs:{context:i,display:d},update(e){o.write(f.fill(e[`flow.u`])),s.write(p.fill(e[`flow.v`]))}}},interaction:w(E,{kind:`pad`,hint:`move the masks`,x:{parameter:`flow.u`,flip:!0},y:`flow.v`,decorate(e,t){return{glyphs:[{shape:`crosshair`,at:[t.x,t.y]}],readout:`flow.u ${e[`flow.u`]} · flow.v ${e[`flow.v`]} px`}}}),draw:({outputs:e})=>[{layer:`raster`,...X,values:e.context,context:!0,range:[0,1]},{layer:`raster`,...X,values:e.display,ramp:`categorical`,range:[0,4],categories:he}]});export{ge as default};