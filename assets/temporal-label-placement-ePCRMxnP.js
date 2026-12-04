import{b as e}from"./spatial-context-DmS4L1rK.js";import{C as t,I as n,N as r,_ as i,j as a,v as o,w as s,x as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,n as u,r as d}from"./construction-snapshot-DoJVhTks.js";import{a as f}from"./graph-chunk-dispatch-DLy3DHz3.js";import{_ as p,a as m,c as h,d as g,f as _,g as v,h as y,i as b,l as x,m as ee,o as te,p as ne,r as S,s as re,t as ie,u as ae,v as oe}from"./gpu-point-label-placement-DF5oQVO5.js";import{t as se}from"./gpu-reduction-3lRYdrui.js";import{t as ce}from"./gpu-sort-DJW-ayr2.js";import{t as le}from"./binary-search-wgsl-KqEjkes6.js";import{r as C}from"./analysis-validation-error-CvcPbFHS.js";import{n as ue}from"./point-neighbor-grid-index-VRPoS6gn.js";import{r as de}from"./wgsl-common-BKrfDSni.js";import{d as fe,o as pe,s as me}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as w}from"./define-run-CmSjKmXo.js";import{s as T}from"./shape-segments-C12eHnty.js";import{Od as E}from"./entry-preview-BpX85BBF.js";var he=`GPUTemporalLabelPlacement`,D=16384,O=16384,k=11,A={opacityIncrease:5,opacityDecrease:6,showThreshold:7,hideThreshold:8,maximumAppearances:9,maximumDisappearances:10},j=2**24;function M({gridOrigin:e=[0,0],cellSize:t,gap:n=0,opacityIncrease:r=.25,opacityDecrease:a=.25,showThreshold:o=.6,hideThreshold:s=.4,maximumAppearances:l=D,maximumDisappearances:u=D}){let d=he;c(d,`gridOrigin[0]`,e[0],-v,v),c(d,`gridOrigin[1]`,e[1],-v,v),c(d,`cellSize`,t,p,v),c(d,`gap`,n,0,Math.fround(t)),c(d,`opacityIncrease`,r,0,1),c(d,`opacityDecrease`,a,0,1),c(d,`hideThreshold`,s,0,1),c(d,`showThreshold`,o,Math.fround(s),1),i(d,`maximumAppearances`,l,0,D),i(d,`maximumDisappearances`,u,0,D);let f=new Float32Array(k);return f.set(oe({gridOrigin:e,cellSize:t,gap:n})),f.set([r,a,o,s,l,u],5),f}var ge=`
const CAN_RESOLVE = 0u;
const FRAME_OVERFLOW = 1u;
const TEMPORAL_ROUNDS = 2u;
const ROUND_ARMED = 3u;
const USE_SHORTLIST = 4u;
const USE_PROTECTED = 5u;

const ROW_VISIBLE = 1u;
const ROW_INVALID = 2u;
const FOOTPRINT_PRECISION_LOSS = 2u;
const GEOMETRY_SHIFT = 8u;
const NO_TRANSITION = 0u;
const APPEARANCE = 1u;
const DISAPPEARANCE = 2u;
const DEFERRED = 3u;
const DEPARTURE_KEYS = ${D*256}u;
const UNCHANGED_KEYS = 2u * DEPARTURE_KEYS;
const SLOT_KEY_COUNT = ${D}u;
const MAXIMUM_PRIORITY_TIER = 255u;
const OPACITY_UNITS = ${j}u;
const GHOST_BIT = 8u;
const DRAW_SLOT_MASK = 7u;
const DRAW_POSITION_SHIFT = 4u;
`,_e=`
fn getOpacityIncrease() -> f32 { return parameters[parametersOffset + ${A.opacityIncrease}u]; }
fn getOpacityDecrease() -> f32 { return parameters[parametersOffset + ${A.opacityDecrease}u]; }
fn getShowThreshold() -> f32 { return parameters[parametersOffset + ${A.showThreshold}u]; }
fn getHideThreshold() -> f32 { return parameters[parametersOffset + ${A.hideThreshold}u]; }
fn getAppearanceBudget() -> f32 { return parameters[parametersOffset + ${A.maximumAppearances}u]; }
fn getDisappearanceBudget() -> f32 { return parameters[parametersOffset + ${A.maximumDisappearances}u]; }

fn fractionKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}

fn isFraction(value: f32) -> bool {
  // Valid fractions have positive float32 ordering, with either sign of zero allowed.
  return fractionKey(value) <= 0x3f800000u;
}

fn isTransitionBudget(value: f32) -> bool {
  let bits = fractionKey(value);
  return bits <= bitcast<u32>(f32(SLOT_KEY_COUNT)) &&
    bits == bitcast<u32>(f32(u32(value)));
}

fn temporalParametersAreUsable(lattice: Lattice) -> bool {
  return parametersAreUsable(lattice) && getRefinementStep() == 0.0 &&
    isFraction(getOpacityIncrease()) && isFraction(getOpacityDecrease()) &&
    isFraction(getShowThreshold()) && isFraction(getHideThreshold()) &&
    fractionKey(getHideThreshold()) <= fractionKey(getShowThreshold()) &&
    isTransitionBudget(getAppearanceBudget()) && isTransitionBudget(getDisappearanceBudget());
}
`;function ve(e,t){return t?`fn outranks(first: u32, second: u32) -> bool { return first < second; }`:`
fn outranks(first: u32, second: u32) -> bool {
  let firstRank = candidateInfo[candidateInfoOffset + 4u * first + 2u];
  let secondRank = candidateInfo[candidateInfoOffset + 4u * second + 2u];
  ${e?`
  if ((firstRank & 1u) != (secondRank & 1u)) { return (firstRank & 1u) != 0u; }
  `:``}
  return firstRank > secondRank || (firstRank == secondRank && first < second);
}
`}var ye=`
fn chooseTemporalPosition(row: u32, packed: u32, lattice: Lattice) -> u32 {
  let live = packed & 0xffu;
  let word = candidateInfoOffset + 4u * row;
  let historical = candidateInfo[word];
  let fresh = candidateInfo[word + 1u];
  var slot = firstTrailingBit(live);
  if (fresh != 0u && (live & candidateBit(fresh - 1u)) != 0u) {
    slot = fresh - 1u;
  }
  if ((candidateInfo[word + 2u] & 1u) != 0u &&
      historical != 0u && (live & candidateBit(historical - 1u)) != 0u) {
    slot = historical - 1u;
  }
  return select(slot, packed, waitsForHigherPriority(row, loadBox(row * CANDIDATE_COUNT + slot), lattice));
}
`,be=`
let rank = candidateInfo[candidateInfoOffset + 4u * index + 2u];
let admitted = (rank & 1u) != 0u;
let tier = rank / 2u;
let packed = states[statesOffset + index];
var key = UNCHANGED_KEYS + index;
if (control[controlOffset + CAN_RESOLVE] != 0u && !admitted && packed < CANDIDATE_COUNT) {
  key = (MAXIMUM_PRIORITY_TIER - tier) * SLOT_KEY_COUNT + index;
}
`,xe=`
let historyWord = historyOffset + 4u * index;
let oldOpacity = min(history[historyWord + 2u], OPACITY_UNITS);
if (control[controlOffset + CAN_RESOLVE] == 0u) {
  opacityOutput[opacityOutputOffset + index] = f32(oldOpacity) / f32(OPACITY_UNITS);
  drawCandidates[drawCandidatesOffset + index] = 0u;
  return;
}
let candidateWord = candidateInfoOffset + 4u * index;
let previousSlot = candidateInfo[candidateWord];
let chosen = states[statesOffset + index];
let decision = transitionCodes[transitionCodesOffset + index];
var admitted = history[historyWord + 1u] != 0u;
if (decision == APPEARANCE) { admitted = true; }
if (decision == DISAPPEARANCE) { admitted = false; }
let step = u32(floor(select(getOpacityDecrease(), getOpacityIncrease(), admitted) * f32(OPACITY_UNITS)));
let opacity = select(oldOpacity - min(oldOpacity, step), min(oldOpacity + step, OPACITY_UNITS), admitted);
var position = history[historyWord];
var draw = 0u;
if (admitted && chosen < CANDIDATE_COUNT) {
  position = POSITIONS[chosen] + 1u;
  draw = (position << DRAW_POSITION_SHIFT) | chosen;
} else if (previousSlot != 0u) {
  draw = (position << DRAW_POSITION_SHIFT) | GHOST_BIT | (previousSlot - 1u);
}
if (!admitted && opacity == 0u) { position = 0u; }
history[historyWord] = position;
history[historyWord + 1u] = select(0u, 1u, admitted);
history[historyWord + 2u] = opacity;
history[historyWord + 3u] = candidateInfo[candidateWord + 3u] & ROW_VISIBLE;
opacityOutput[opacityOutputOffset + index] = f32(opacity) / f32(OPACITY_UNITS);
drawCandidates[drawCandidatesOffset + index] = select(0u, draw, opacity != 0u);
`,Se=`
fn ghostHasClearPrimary(row: u32, box: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, box.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let cell = cellOffsetsOffset + gridRow * GRID_SIZE + column;
      let start = cellOffsets[cell];
      let end = min(cellOffsets[cell + 1u], start + MAXIMUM_CELL_OCCUPANCY);
      for (var cursor = start; cursor < end; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (other >= OBSTACLE_START) {
          if (boxesOverlap(box, loadBox(other))) { return false; }
          continue;
        }
        let otherRow = other / CANDIDATE_COUNT;
        if (otherRow == row) { continue; }
        let draw = drawCandidates[drawCandidatesOffset + otherRow];
        if (draw == 0u || (draw & GHOST_BIT) != 0u ||
            (draw & DRAW_SLOT_MASK) != other % CANDIDATE_COUNT) { continue; }
        if (boxesOverlap(box, loadBox(other))) { return false; }
      }
    }
  }
  return true;
}
`,Ce=`
let draw = drawCandidates[drawCandidatesOffset + index];
var chosen = NOT_PLACED;
var box = vec4f(getNaN());
let slot = draw & DRAW_SLOT_MASK;
if (draw != 0u && ((draw & GHOST_BIT) == 0u || ghostStates[ghostStatesOffset + index] == slot)) {
  chosen = (draw >> DRAW_POSITION_SHIFT) - 1u;
  box = loadBox(index * CANDIDATE_COUNT + slot);
}
chosenOutput[chosenOutputOffset + index] = chosen;
storeOutputBox(index, box);
validityOutput[validityOutputOffset + index] = select(0u, 1u, chosen != NOT_PLACED);
`;function N(e,t){let{id:n,inputs:r,output:i,state:a,spatialContext:o,candidatePositions:s,gridSize:c,maximumCellOccupancy:u,maximumIterations:d}=t,{anchors:f,labelSizes:p,priorityTiers:v,mask:oe,obstacleBoxes:w,visibilityFractions:T,parameters:E}=r,{status:D}=i,O=f.length,k=w?.length??0,A=s.map(e=>S.indexOf(e)),j=O*A.length+k,M=c*c,N=(t,r,i)=>l(e,`${n}-${t}`,r,i),P=fe,F=(e,t)=>P(e,t,`read_write`),I=g(O,c,u,A),L=t=>me(e,{...t,id:`${n}-${t.variant}${t.round===void 0?``:`-${t.round}`}`,operation:he,declarations:I+ge+(t.declarations??``)}),R=(t,r,i,a=`sum`)=>new se({id:`${n}-${t}`,input:r,output:i,operation:a}).getCommandNodes(e),z=N(`row-eligibility`,`uint32`,O),B=N(`fresh-mask`,`uint32`,O),V=N(`fresh-priorities`,`float32`,O),H=N(`fresh-positions`,`uint32`,O),we=N(`fresh-boxes`,`float32x4`,O),U={count:N(`fresh-count`,`uint32`,1),unplacedCount:N(`fresh-unplaced-count`,`uint32`,1),unresolvedCount:N(`fresh-unresolved-count`,`uint32`,1),invalidCount:N(`fresh-invalid-count`,`uint32`,1),validity:N(`fresh-validity`,`uint32`,1),candidateOverflow:N(`fresh-candidate-overflow`,`uint32`,1),iterationCount:N(`fresh-iteration-count`,`uint32`,1),converged:N(`fresh-converged`,`uint32`,1),iterationLimitReached:N(`fresh-iteration-limit-reached`,`uint32`,1),complete:N(`fresh-complete`,`uint32`,1),approximation:N(`fresh-approximation`,`uint32`,1)},W=N(`temporal-boxes`,`float32x4`,j),Te=N(`temporal-grid-positions`,`float32x2`,j),G=N(`candidate-info`,`uint32x4`,O),K=N(`initial-states`,`uint32`,O),Ee=N(`temporal-decisions`,`uint32`,O),q=N(`row-flags`,`uint32`,O),De=N(`temporal-cell-sizes`,`uint32`,M),Oe=N(`temporal-largest-cell`,`uint32`,1),J=N(`frame-control`,`uint32`,6),ke=N(`draw-candidates`,`uint32`,O),Ae=N(`temporal-invalid`,`uint32`,1),je=N(`temporal-approximation`,`uint32`,1),Y=[P(`parameters`,E)],X=x+_e,Me=y(`boxes`,`storeBox`),Ne=ne(`boxes`,`loadBox`),Pe=x+h+re+Me,Fe=new ie({id:`${n}-fresh`,coordinateUnits:`screen`,spatialContext:o,anchors:f,labelSizes:p,priorities:V,mask:B,obstacleBoxes:w,parameters:e.createDataView(E.buffer,{format:`float32`,length:5,byteOffset:E.byteOffset}),candidatePositions:s,gridSize:c,maximumCellOccupancy:u,maximumIterations:d,output:{chosenPositions:H,boxes:we,status:U}}),Z=[L({variant:`prepare-visibility`,invocationCount:O,bindings:[...Y,P(`history`,a),P(`priorityTiers`,v),...oe?[P(`labelMask`,oe)]:[],...T?[P(`visibilityFractions`,T)]:[],F(`rowEligibility`,z),F(`freshMask`,B),F(`freshPriorities`,V)],declarations:X,body:`
let include = ${oe?`labelMask[labelMaskOffset + index] != 0u`:`true`};
let tier = priorityTiers[priorityTiersOffset + index];
let fraction = ${T?`visibilityFractions[visibilityFractionsOffset + index]`:`1.0`};
let wasVisible = history[historyOffset + 4u * index + 3u] != 0u;
let threshold = select(getShowThreshold(), getHideThreshold(), wasVisible);
let validRow = tier <= MAXIMUM_PRIORITY_TIER && isFraction(fraction);
let visible = include && validRow && temporalParametersAreUsable(getLattice()) &&
  fractionKey(fraction) >= fractionKey(threshold);
let eligible = select(0u, ROW_VISIBLE, visible);
rowEligibility[rowEligibilityOffset + index] = eligible | select(0u, ROW_INVALID, include && !validRow);
freshMask[freshMaskOffset + index] = eligible;
let admitted = history[historyOffset + 4u * index + 1u] != 0u;
freshPriorities[freshPrioritiesOffset + index] =
  f32(2u * min(tier, MAXIMUM_PRIORITY_TIER) + select(0u, 1u, admitted));`}),...Fe.getCommandNodes(e),L({variant:`index-temporal-candidates`,invocationCount:O,bindings:[...Y,P(`history`,a),P(`rowEligibility`,z),P(`anchors`,f),P(`labelSizes`,p),F(`boxes`,W),F(`gridPositions`,Te),F(`candidateInfo`,G)],declarations:Pe+b+m+_(-1)+te,body:`
let visibility = rowEligibility[rowEligibilityOffset + index] & ROW_VISIBLE;
let encoded = history[historyOffset + 4u * index];
let sizeWord = labelSizesOffset + index * 2u;
let size = vec2f(labelSizes[sizeWord], labelSizes[sizeWord + 1u]);
let anchor = getAnchor(index);
let lattice = getLattice();
let widthBits = bitcast<u32>(size.x);
let heightBits = bitcast<u32>(size.y);
let cellSizeBits = bitcast<u32>(lattice.cellSize);
let usableRow = visibility != 0u && isUsablePoint(anchor) &&
  widthBits > 0u && widthBits <= cellSizeBits && heightBits > 0u && heightBits <= cellSizeBits;
var historical = 0u;
var live = 0u;
var precisionLoss = false;
for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
  let boxRow = index * CANDIDATE_COUNT + slot;
  var box = vec4f(0.0);
  var usable = false;
  if (usableRow) {
    let footprint = getCandidateBox(anchor, size, slot);
    box = footprint.box;
    usable = footprint.accuracy != FOOTPRINT_UNENCODABLE && isUsableBox(box, lattice);
    precisionLoss = precisionLoss || footprint.accuracy != FOOTPRINT_EXACT;
    if (usable) {
      live |= candidateBit(slot);
      if (encoded == POSITIONS[slot] + 1u) { historical = slot + 1u; }
    }
  }
  storeBox(boxRow, box);
  storeIndexPosition(boxRow, usable, box, lattice);
}
let word = candidateInfoOffset + index * 4u;
candidateInfo[word] = historical;
candidateInfo[word + 3u] = visibility | select(0u, FOOTPRINT_PRECISION_LOSS, precisionLoss) |
  (live << GEOMETRY_SHIFT);`}),L({variant:`prepare-temporal-preferences`,invocationCount:O,bindings:[P(`history`,a),P(`priorityTiers`,v),P(`freshPositions`,H),P(`freshConverged`,U.converged),F(`candidateInfo`,G)],body:`
let word = candidateInfoOffset + index * 4u;
let admitted = history[historyOffset + index * 4u + 1u] != 0u;
let fresh = freshPositions[freshPositionsOffset + index];
var freshPreference = 0u;
// Partial fresh proposals are advisory. The temporal solve below owns pending flags
// for every row and starts from the same complete candidate set in either case.
if (freshConverged[freshConvergedOffset] != 0u) {
  for (var slot = 0u; slot < CANDIDATE_COUNT; slot++) {
    if (POSITIONS[slot] == fresh) { freshPreference = slot + 1u; }
  }
}
candidateInfo[word + 1u] = freshPreference;
candidateInfo[word + 2u] = 2u * min(priorityTiers[priorityTiersOffset + index], MAXIMUM_PRIORITY_TIER) +
  select(0u, 1u, admitted);`})];w&&k>0&&Z.push(L({variant:`index-obstacles`,invocationCount:k,bindings:[...Y,P(`obstacles`,w),F(`boxes`,W),F(`gridPositions`,Te)],declarations:Pe+m+ne(`obstacles`,`loadObstacle`),body:`
let lattice = getLattice();
let box = loadObstacle(index);
let usable = parametersAreUsable(lattice) && isUsableBox(box, lattice);
storeBox(OBSTACLE_START + index, box);
storeIndexPosition(OBSTACLE_START + index, usable, box, lattice);`}));let Ie=ue(e,{id:`${n}-temporal-grid`,positions:Te,gridSize:[c,c],rowCount:j}),Le=[P(`cellOffsets`,Ie.cellOffsets),P(`objectIds`,Ie.sortedRows)],Re=k>0;Z.push(...Ie.nodes,L({variant:`measure-cell-sizes`,invocationCount:M,bindings:[Le[0],F(`cellSizes`,De)],body:`cellSizes[cellSizesOffset + index] = cellOffsets[cellOffsetsOffset + index + 1u] - cellOffsets[cellOffsetsOffset + index];`}),...R(`largest-temporal-cell`,De,Oe,`max`),L({variant:`begin-temporal-solve`,invocationCount:1,bindings:[...Y,P(`freshValidity`,U.validity),P(`freshOverflow`,U.candidateOverflow),P(`gridOverflow`,Ie.gridOverflow),P(`largestCell`,Oe),F(`control`,J),F(`frameValidity`,D.validity)],declarations:X,body:`
let valid = freshValidity[freshValidityOffset] != 0u && temporalParametersAreUsable(getLattice());
let overflow = freshOverflow[freshOverflowOffset] != 0u || gridOverflow[gridOverflowOffset] != 0u ||
  largestCell[largestCellOffset] > MAXIMUM_CELL_OCCUPANCY;
frameValidity[frameValidityOffset] = select(0u, 1u, valid);
control[controlOffset + CAN_RESOLVE] = select(0u, 1u, valid && !overflow);
control[controlOffset + FRAME_OVERFLOW] = select(0u, 1u, overflow);
control[controlOffset + TEMPORAL_ROUNDS] = 0u;
control[controlOffset + ROUND_ARMED] = 0u;
control[controlOffset + USE_SHORTLIST] = 0u;
control[controlOffset + USE_PROTECTED] = 0u;`}),L({variant:`prepare-temporal-candidates`,invocationCount:O,bindings:[P(`control`,J),P(`candidateInfo`,G),F(`initialStates`,K),...Re?[...Y,P(`boxes`,W),...Le]:[]],declarations:Re?x+h+Ne+ee(!1):``,body:`
let word = candidateInfoOffset + index * 4u;
let live = candidateInfo[word + 3u] >> GEOMETRY_SHIFT;
var packed = REJECTED;
if (control[controlOffset + CAN_RESOLVE] != 0u && live != 0u) {
  packed = PENDING | live;
  ${Re?`packed = retireCandidates(index, packed, getLattice());`:``}
}
initialStates[initialStatesOffset + index] = packed;`}));let ze=[...Y,P(`boxes`,W),...Le],Be=x+h+Ne,Ve=[];for(let e=O;e>0&&(Ve.push([e,256]),!(e<=256));e=Math.ceil(e/256));Ve.push([2,2]);function He(t,r,i,a){let o=N(`${t}-states`,`uint32`,O),s=N(`${t}-pending`,`uint32`,1),c=i===`shortlist`?`USE_SHORTLIST`:i===`protected`?`USE_PROTECTED`:`CAN_RESOLVE`;if(Z.push(L({variant:`initialize-${t}`,invocationCount:O,bindings:[P(`initial`,r),P(`control`,J),...a?[P(`approval`,a),P(`candidateInfo`,G)]:[],F(`states`,o),F(`rowFlags`,q)],body:`
var packed = REJECTED;
if (control[controlOffset + ${c}] != 0u) {
  packed = initial[initialOffset + index];
  ${a?`
  if ((candidateInfo[candidateInfoOffset + 4u * index + 2u] & 1u) == 0u &&
      approval[approvalOffset + index] != APPEARANCE) { packed = REJECTED; }
  `:``}
}
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`}),...R(`initial-${t}-pending`,q,s)),O===0||d===0)return{states:o,pending:s};let l=pe(e,{id:`${n}-${t}-dispatch`,operation:he,shapes:[[O],...Ve]});Z.push(L({variant:`arm-${t}-rounds`,invocationCount:1,bindings:[P(`pendingCount`,s),F(`control`,J),l.binding],body:`
let shouldRun = pendingCount[pendingCountOffset] != 0u;
control[controlOffset + ROUND_ARMED] = select(0u, 1u, shouldRun);
if (shouldRun) { ${l.armWGSL} } else { ${l.disarmWGSL} }`}));let u=i===`ghosts`,f=[...ze,...u?[]:[P(`candidateInfo`,G)]],p=Be+ve(i===`protected`,u);for(let e=0;e<d;e++){let r=l.getGate(0);Z.push(L({variant:`choose-${t}-position`,invocationCount:O,round:e,...r,bindings:[...f,P(`states`,o),F(`decisions`,Ee)],declarations:p+ae+(u?``:ye),body:`
var packed = states[statesOffset + index];
if (isPending(packed)) {
  packed = ${u?`choosePosition`:`chooseTemporalPosition`}(index, packed, getLattice());
}
decisions[decisionsOffset + index] = packed;`}),L({variant:`retire-${t}-candidates`,invocationCount:O,round:e,...r,bindings:[...f,P(`decisions`,Ee),F(`states`,o),F(`rowFlags`,q)],declarations:p+ee(!0),body:`
var packed = decisions[decisionsOffset + index];
if (isPending(packed)) { packed = retireCandidates(index, packed, getLattice()); }
states[statesOffset + index] = packed;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, isPending(packed));`}),...R(`remaining-${t}-${e}`,q,s).map((e,t)=>{C(n,e.type===`compute`,`temporal pending reduction must generate compute nodes`);let{condition:r,extraResources:i}=l.getGate(t+1);return{...e,condition:r,resources:[...e.resources??[],...i]}}),L({variant:`advance-${t}-rounds`,invocationCount:1,round:e,bindings:[P(`pendingCount`,s),F(`control`,J),l.binding],body:`
let ran = control[controlOffset + ROUND_ARMED];
if (ran == 0u) { return; }
control[controlOffset + TEMPORAL_ROUNDS] += ran;
if (pendingCount[pendingCountOffset] == 0u) {
  control[controlOffset + ROUND_ARMED] = 0u;
  ${l.disarmWGSL}
}`}))}return{states:o,pending:s}}function Ue(t,r,i){let a=N(`${t}-transition-spans`,`uint32`,2),o=N(`${t}-transition-codes`,`uint32`,O);if(O===0)return Z.push(L({variant:`empty-${t}-transition-groups`,invocationCount:1,bindings:[F(`transitionSpans`,a)],body:`transitionSpans[transitionSpansOffset] = 0u; transitionSpans[transitionSpansOffset + 1u] = 0u;`})),{spans:a,codes:o};let s=N(`${t}-transition-keys`,`uint32`,O),c=N(`${t}-transition-rows`,`uint32`,O),l=N(`${t}-sorted-keys`,`uint32`,O),u=N(`${t}-sorted-rows`,`uint32`,O);return Z.push(L({variant:`rank-${t}-transitions`,invocationCount:O,bindings:[P(`states`,r),P(`control`,J),P(`candidateInfo`,G),...i?[P(`initialStates`,K)]:[],F(`transitionKeys`,s),F(`transitionRows`,c)],body:be+(i?`
let definite = initialStates[initialStatesOffset + index] == REJECTED;
let noProtection = control[controlOffset + USE_PROTECTED] == 0u;
if (control[controlOffset + CAN_RESOLVE] != 0u && admitted &&
    (definite || (noProtection && packed == REJECTED))) {
  key = DEPARTURE_KEYS + tier * SLOT_KEY_COUNT + index;
}
`:``)+`
transitionKeys[transitionKeysOffset + index] = key;
transitionRows[transitionRowsOffset + index] = index;`}),...new ce({id:`${n}-${t}-transition-sort`,keys:s,values:c,outputKeys:l,outputValues:u,keyBits:24}).getCommandNodes(e),L({variant:`find-${t}-transition-groups`,invocationCount:1,bindings:[P(`sortedKeys`,l),F(`transitionSpans`,a)],declarations:le(`sortedKeys`),body:`
let departures = lowerBoundSortedKeys(0u, LABEL_COUNT, DEPARTURE_KEYS);
let unchanged = lowerBoundSortedKeys(departures, LABEL_COUNT, UNCHANGED_KEYS);
transitionSpans[transitionSpansOffset] = departures;
transitionSpans[transitionSpansOffset + 1u] = unchanged - departures;`}),L({variant:`apply-${t}-transition-budgets`,invocationCount:O,bindings:[...Y,P(`sortedRows`,u),P(`control`,J),P(`transitionSpans`,a),F(`transitionCodes`,o)],declarations:X,body:`
let row = sortedRows[sortedRowsOffset + index];
let appearanceCount = transitionSpans[transitionSpansOffset];
let disappearanceCount = transitionSpans[transitionSpansOffset + 1u];
var decision = NO_TRANSITION;
if (control[controlOffset + CAN_RESOLVE] != 0u) {
  if (index < appearanceCount) {
    decision = select(DEFERRED, APPEARANCE, index < u32(getAppearanceBudget()));
  } else if (index < appearanceCount + disappearanceCount) {
    decision = select(DEFERRED, DISAPPEARANCE, index - appearanceCount < u32(getDisappearanceBudget()));
  }
}
transitionCodes[transitionCodesOffset + row] = decision;`})),{spans:a,codes:o}}let Q=He(`temporal`,K,`preferred`),We=Ue(`proposed`,Q.states,!1);Z.push(L({variant:`choose-shortlist`,invocationCount:1,bindings:[...Y,P(`transitionSpans`,We.spans),P(`preferredPending`,Q.pending),F(`control`,J)],declarations:X,body:`
if (control[controlOffset + CAN_RESOLVE] != 0u && preferredPending[preferredPendingOffset] == 0u) {
  control[controlOffset + USE_SHORTLIST] =
    select(0u, 1u, transitionSpans[transitionSpansOffset] > u32(getAppearanceBudget()));
}`}));let $=He(`shortlist`,K,`shortlist`,We.codes),Ge=N(`proposed-departures`,`uint32`,1);Z.push(L({variant:`measure-departure-demand`,invocationCount:O,bindings:[P(`preferredStates`,Q.states),P(`shortlistStates`,$.states),P(`candidateInfo`,G),P(`control`,J),F(`rowFlags`,q)],body:`
let useShortlist = control[controlOffset + USE_SHORTLIST] != 0u;
let packed = select(preferredStates[preferredStatesOffset + index],
  shortlistStates[shortlistStatesOffset + index], useShortlist);
let admitted = (candidateInfo[candidateInfoOffset + index * 4u + 2u] & 1u) != 0u;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, admitted && packed == REJECTED);`}),...R(`proposed-departure-count`,q,Ge),L({variant:`choose-protection`,invocationCount:1,bindings:[...Y,P(`preferredPending`,Q.pending),P(`shortlistPending`,$.pending),P(`departureDemand`,Ge),F(`control`,J)],declarations:X,body:`
if (control[controlOffset + CAN_RESOLVE] != 0u) {
  let pending = preferredPending[preferredPendingOffset] != 0u || shortlistPending[shortlistPendingOffset] != 0u;
  let overBudget = departureDemand[departureDemandOffset] > u32(getDisappearanceBudget());
  control[controlOffset + USE_PROTECTED] = select(0u, 1u, pending || overBudget);
}`}));let Ke=He(`protected`,K,`protected`),qe=N(`effective-states`,`uint32`,O);Z.push(L({variant:`choose-frame-layout`,invocationCount:O,bindings:[P(`preferredStates`,Q.states),P(`shortlistStates`,$.states),P(`protectedStates`,Ke.states),P(`control`,J),F(`effective`,qe)],body:`
let shortlisted = select(preferredStates[preferredStatesOffset + index],
  shortlistStates[shortlistStatesOffset + index], control[controlOffset + USE_SHORTLIST] != 0u);
effective[effectiveOffset + index] = select(shortlisted,
  protectedStates[protectedStatesOffset + index], control[controlOffset + USE_PROTECTED] != 0u);`}));let Je=Ue(`committed`,qe,!0),Ye=N(`ghost-initial-states`,`uint32`,O);Z.push(L({variant:`update-history`,invocationCount:O,bindings:[...Y,P(`control`,J),P(`states`,qe),P(`candidateInfo`,G),P(`transitionCodes`,Je.codes),F(`history`,a),F(`opacityOutput`,i.opacity),F(`drawCandidates`,ke)],declarations:X,body:xe}),L({variant:`prepare-ghost-candidates`,invocationCount:O,bindings:[...ze,P(`drawCandidates`,ke),F(`initial`,Ye)],declarations:Be+Se,body:`
let draw = drawCandidates[drawCandidatesOffset + index];
var packed = REJECTED;
if ((draw & GHOST_BIT) != 0u) {
  let slot = draw & DRAW_SLOT_MASK;
  let box = loadBox(index * CANDIDATE_COUNT + slot);
  if (ghostHasClearPrimary(index, box, getLattice())) { packed = PENDING | candidateBit(slot); }
}
initial[initialOffset + index] = packed;`}));let Xe=He(`ghosts`,Ye,`ghosts`);return Z.push(L({variant:`publish-boxes`,invocationCount:O,bindings:[P(`boxes`,W),P(`drawCandidates`,ke),P(`ghostStates`,Xe.states),F(`chosenOutput`,i.chosenPositions),F(`boxOutput`,i.boxes),F(`validityOutput`,i.validity)],declarations:de+Ne+y(`boxOutput`,`storeOutputBox`),body:Ce}),...R(`drawable-count`,i.validity,D.count),L({variant:`invalid-row-flags`,invocationCount:O,bindings:[P(`rowEligibility`,z),F(`rowFlags`,q)],body:`rowFlags[rowFlagsOffset + index] = select(0u, 1u, (rowEligibility[rowEligibilityOffset + index] & ROW_INVALID) != 0u);`}),...R(`invalid-temporal-rows`,q,Ae),L({variant:`precision-row-flags`,invocationCount:O,bindings:[P(`candidateInfo`,G),F(`rowFlags`,q)],body:`
let word = candidateInfo[candidateInfoOffset + index * 4u + 3u];
rowFlags[rowFlagsOffset + index] = select(0u, 1u, (word & FOOTPRINT_PRECISION_LOSS) != 0u);`}),...R(`temporal-precision`,q,je),L({variant:`unresolved-row-flags`,invocationCount:O,bindings:[P(`preferredStates`,Q.states),P(`shortlistStates`,$.states),P(`effective`,qe),P(`candidateInfo`,G),P(`ghostStates`,Xe.states),P(`control`,J),P(`transitionCodes`,Je.codes),F(`rowFlags`,q)],body:`
let preferred = preferredStates[preferredStatesOffset + index];
let shortlisted = shortlistStates[shortlistStatesOffset + index];
let packed = effective[effectiveOffset + index];
let decision = transitionCodes[transitionCodesOffset + index];
let admitted = (candidateInfo[candidateInfoOffset + index * 4u + 2u] & 1u) != 0u;
let pending = isPending(preferred) || isPending(shortlisted) || isPending(packed) ||
  isPending(ghostStates[ghostStatesOffset + index]);
let lostAppearance = !admitted && preferred < CANDIDATE_COUNT && decision != APPEARANCE;
let withheldDeparture = admitted && decision != DISAPPEARANCE &&
  (packed == REJECTED || (preferred == REJECTED && control[controlOffset + USE_PROTECTED] != 0u));
let unresolved = control[controlOffset + CAN_RESOLVE] == 0u ||
  pending || decision == DEFERRED || lostAppearance || withheldDeparture;
rowFlags[rowFlagsOffset + index] = select(0u, 1u, unresolved);`}),...R(`unresolved-temporal-rows`,q,D.unresolvedCount),L({variant:`publish-transition-counts`,invocationCount:1,bindings:[...Y,P(`control`,J),P(`transitionSpans`,Je.spans),F(`appearances`,D.appearanceCount),F(`disappearances`,D.disappearanceCount)],declarations:X,body:`
var appearanceCount = 0u;
var disappearanceCount = 0u;
if (control[controlOffset + CAN_RESOLVE] != 0u) {
  appearanceCount = min(transitionSpans[transitionSpansOffset], u32(getAppearanceBudget()));
  disappearanceCount = min(transitionSpans[transitionSpansOffset + 1u], u32(getDisappearanceBudget()));
}
appearances[appearancesOffset] = appearanceCount;
disappearances[disappearancesOffset] = disappearanceCount;`}),L({variant:`publish-invalid-count`,invocationCount:1,bindings:[P(`freshInvalid`,U.invalidCount),P(`temporalInvalid`,Ae),F(`invalidCount`,D.invalidCount)],body:`invalidCount[invalidCountOffset] = freshInvalid[freshInvalidOffset] + temporalInvalid[temporalInvalidOffset];`}),L({variant:`publish-iterations`,invocationCount:1,bindings:[P(`control`,J),P(`freshIterations`,U.iterationCount),P(`temporalPending`,Q.pending),P(`shortlistPending`,$.pending),P(`protectedPending`,Ke.pending),P(`ghostPending`,Xe.pending),F(`iterationCount`,D.iterationCount),F(`iterationLimitReached`,D.iterationLimitReached)],body:`
let pending = (temporalPending[temporalPendingOffset] | shortlistPending[shortlistPendingOffset] |
  protectedPending[protectedPendingOffset] | ghostPending[ghostPendingOffset]) != 0u;
iterationCount[iterationCountOffset] = freshIterations[freshIterationsOffset] + control[controlOffset + TEMPORAL_ROUNDS];
iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, pending);`}),L({variant:`publish-solve-flags`,invocationCount:1,bindings:[P(`control`,J),P(`iterationLimitReached`,D.iterationLimitReached),F(`candidateOverflow`,D.candidateOverflow),F(`converged`,D.converged)],body:`
candidateOverflow[candidateOverflowOffset] = control[controlOffset + FRAME_OVERFLOW];
converged[convergedOffset] = select(0u, 1u,
  control[controlOffset + CAN_RESOLVE] != 0u && iterationLimitReached[iterationLimitReachedOffset] == 0u);`}),L({variant:`publish-completeness`,invocationCount:1,bindings:[P(`converged`,D.converged),P(`unresolvedCount`,D.unresolvedCount),P(`invalidCount`,D.invalidCount),P(`freshApproximation`,U.approximation),P(`temporalApproximation`,je),F(`approximation`,D.approximation),F(`complete`,D.complete)],body:`
let precisionLoss = select(0u, 1u,
  (freshApproximation[freshApproximationOffset] | temporalApproximation[temporalApproximationOffset]) != 0u);
let certified = converged[convergedOffset] != 0u && invalidCount[invalidCountOffset] == 0u &&
  unresolvedCount[unresolvedCountOffset] == 0u && precisionLoss == 0u;
approximation[approximationOffset] = precisionLoss;
complete[completeOffset] = select(0u, 1u, certified);`})),Z}var P=[`count`,`unresolvedCount`,`invalidCount`,`candidateOverflow`,`iterationCount`,`converged`,`iterationLimitReached`,`approximation`,`complete`,`validity`,`appearanceCount`,`disappearanceCount`],F=[`anchors`,`labelSizes`,`priorityTiers`,`mask`,`obstacleBoxes`,`visibilityFractions`,`parameters`];function I(e,t,n,i,o){a(n,[i],`${e} ${t}`),o!==void 0&&r(e,t,n,o)}var L=class{id;spatialContext;estimatedCommandNodeCount;inputs;output;state;candidatePositions;gridSize;maximumCellOccupancy;maximumIterations;constructor(t){let r=u(t,[`id`,`spatialContext`,`candidatePositions`,`gridSize`,`maximumCellOccupancy`,`maximumIterations`,`state`,`output`]);this.inputs=u(t,F);let a=r.id??`temporal-label-placement`;this.id=a,this.spatialContext=e(`${a} spatialContext`,r.spatialContext),C(a,this.spatialContext.coordinateSpace===`planar`&&this.spatialContext.metric===`native`&&this.spatialContext.frame===void 0&&this.spatialContext.units!==`meters`&&this.spatialContext.units!==`kilometers`,`spatialContext must be native and unframed for screen pixels`);let c=r.candidatePositions;C(a,c===void 0||Array.isArray(c),`candidatePositions must be an ordered array of positions`),this.candidatePositions=Object.freeze([...c??S]),i(a,`candidatePositions length`,this.candidatePositions.length,1,S.length),C(a,this.candidatePositions.every(e=>S.includes(e))&&new Set(this.candidatePositions).size===this.candidatePositions.length,`candidatePositions must be a unique ordered subset of ${S.join(`, `)}`),this.gridSize=r.gridSize??64,i(a,`gridSize`,this.gridSize,1,256),this.maximumCellOccupancy=r.maximumCellOccupancy??128,i(a,`maximumCellOccupancy`,this.maximumCellOccupancy,1,256),this.maximumIterations=r.maximumIterations??32,i(a,`maximumIterations`,this.maximumIterations,0,64);let{anchors:l,labelSizes:f,priorityTiers:p,mask:m,obstacleBoxes:h,visibilityFractions:g,parameters:_}=this.inputs;I(a,`anchors`,l,`float32x2`);let v=l.length;i(a,`anchors length`,v,0,D),I(a,`labelSizes`,f,`float32x2`,v),I(a,`priorityTiers`,p,`uint32`,v),m!==void 0&&I(a,`mask`,m,`uint32`,v),h!==void 0&&(I(a,`obstacleBoxes`,h,`float32x4`),i(a,`obstacleBoxes length`,h.length,0,O)),g!==void 0&&I(a,`visibilityFractions`,g,`float32`,v),I(a,`parameters`,_,`float32`,k),I(a,`state`,r.state,`uint32x4`,v),C(a,!r.state.buffer.transient,`state must be a caller-owned imported buffer`),this.state=r.state,C(a,typeof r.output==`object`&&r.output!==null,`output must be an object with chosenPositions, boxes, opacity, validity and status`);let y=u(r.output,[`chosenPositions`,`boxes`,`opacity`,`validity`,`status`]);C(a,typeof y.status==`object`&&y.status!==null,`output.status must be an object with the named uint32 scalar views`),this.output=Object.freeze({...y,status:d(a,y.status,P)}),I(a,`output.chosenPositions`,y.chosenPositions,`uint32`,v),I(a,`output.boxes`,y.boxes,`float32x4`,v),I(a,`output.opacity`,y.opacity,`float32`,v),I(a,`output.validity`,y.validity,`uint32`,v);for(let e of P)I(a,`output.status.${e}`,this.output.status[e],`uint32`,1);let b=this.getWritableViews();s(a,b,this.inputs);let x=new Map;for(let[e,t]of Object.entries(b)){let r=n(t);C(a,!x.has(r),`${e} must use a distinct writable buffer from ${x.get(r)}`),x.set(r,e)}this.estimatedCommandNodeCount=656+(20+5*this.maximumIterations)*4+15*this.maximumIterations,o(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,inputs:r,output:a,state:o,spatialContext:s,gridSize:c,maximumCellOccupancy:l,maximumIterations:u}=this;f(e,n,{...r,...this.getWritableViews()});let d=r.anchors.length,p=r.obstacleBoxes?.length??0,m={"fresh candidate boxes":Math.max(1,d*this.candidatePositions.length+p)*16,"temporal candidate boxes":Math.max(1,d*this.candidatePositions.length+p)*16,"temporal row records":Math.max(1,d)*16,"grid cell offsets":(c*c+1)*4};for(let[r,a]of Object.entries(m))t(e.device,n,r,a,`reduce the label or obstacle count, candidatePositions or gridSize`),i(n,`${r} buffer byteLength`,a,0,e.device.limits.maxBufferSize);return N(e,{id:n,inputs:r,output:a,state:o,spatialContext:s,candidatePositions:this.candidatePositions,gridSize:c,maximumCellOccupancy:l,maximumIterations:u})}getWritableViews(){return{state:this.state,"output.chosenPositions":this.output.chosenPositions,"output.boxes":this.output.boxes,"output.opacity":this.output.opacity,"output.validity":this.output.validity,...Object.fromEntries(P.map(e=>[`output.status.${e}`,this.output.status[e]]))}}},R=512,z=[.5,.5],B=[[.27,.29],[.73,.29],[.27,.69],[.73,.69]],V=B.length*3,H={cellSize:128,gap:4},we=w({parameters:E,caption:`Pan a synthetic scene to see which label boxes persist or fade in.`,createInputs({world:e}){let t=Math.round(e.width*R),n=new Float32Array(V*2),r=new Float32Array(V*2),i=new Uint32Array(V),a=new Float32Array(V);for(let[e,[o,s]]of B.entries()){let c=e*3;for(let e=0;e<3;e++){let l=c+e;n.set([Math.round(o*t),Math.round(s*R)+(e===0?45:0)],l*2),r.set([Math.min(96,Math.max(1,Math.round(t*(e===0?.14:.105)))),e===0?27:22],l*2),i[l]=e===0?2:1,a[l]=e===0?.125:1}}return{width:t,anchors:n,sizes:r,tiers:i,visibility:a,camera:{x:0,y:0}}},build(e,t){let n=e.upload(`sizes`,`float32x2`,t.sizes),r=e.upload(`tiers`,`uint32`,t.tiers),i=new Uint32Array(V*4),a=e.upload(`history`,`uint32x4`,i),o=new Float32Array(t.anchors.length),s=new Float32Array(V),c=e.allocate(`controls`,`float32`,k),l=e.allocate(`current-anchors`,`float32x2`,V),u=e.allocate(`current-visibility`,`float32`,V),d=e.allocate(`current-count`,`uint32`,1),f=e.allocate(`current-appearances`,`uint32`,1);function p(i){let o=e.allocate(`${i}-boxes`,`float32x4`,V),s=e.allocate(`${i}-opacity`,`float32`,V),p=e.allocate(`${i}-validity`,`uint32`,V),m=t=>e.allocate(`${i}-status-${t}`,`uint32`,1).view,h=i===`current`;return e.graph.add(new L({id:i,anchors:h?l.view:e.upload(`previous-anchors`,`float32x2`,t.anchors).view,labelSizes:n.view,priorityTiers:r.view,visibilityFractions:h?u.view:e.upload(`previous-visibility`,`float32`,t.visibility).view,parameters:h?c.view:e.upload(`previous-controls`,`float32`,M({...H,opacityIncrease:1})).view,state:a.view,candidatePositions:[`right`,`left`],gridSize:32,maximumIterations:6,output:{chosenPositions:e.allocate(`${i}-choices`,`uint32`,V).view,boxes:o.view,opacity:s.view,validity:p.view,status:{count:h?d.view:m(`count`),unresolvedCount:m(`unresolvedCount`),invalidCount:m(`invalidCount`),candidateOverflow:m(`candidateOverflow`),iterationCount:m(`iterationCount`),converged:m(`converged`),iterationLimitReached:m(`iterationLimitReached`),approximation:m(`approximation`),complete:m(`complete`),validity:m(`validity`),appearanceCount:h?f.view:m(`appearanceCount`),disappearanceCount:m(`disappearanceCount`)}}})),{boxes:o,opacity:s,validity:p}}p(`previous`);let{boxes:m,opacity:h,validity:g}=p(`current`),_=e.allocate(`box-corners`,`float32x2`,V*4),v=e.allocate(`corner-opacity`,`float32`,V*4),y=e.allocate(`screen-points`,`float32x2`,V),b=new Uint32Array(V*8);for(let e=0;e<V*4;e++)b.set([e,4*Math.floor(e/4)+(e+1)%4],2*e);let x=e.upload(`box-edges`,`uint32x2`,b);return T(e,{id:`draw-temporal-boxes`,invocationCount:V,bindings:[{name:`anchors`,buffer:l,access:`read`},{name:`boxes`,buffer:m,access:`read`},{name:`opacity`,buffer:h,access:`read`},{name:`validity`,buffer:g,access:`read`},{name:`corners`,buffer:_,access:`read_write`},{name:`cornerOpacity`,buffer:v,access:`read_write`},{name:`points`,buffer:y,access:`read_write`}],body:`let anchorBase = anchorsOffset + 2u * index;
  points[pointsOffset + 2u * index] = anchors[anchorBase] / ${R}.0;
  points[pointsOffset + 2u * index + 1u] = 1.0 - anchors[anchorBase + 1u] / ${R}.0;
  let drawable = validity[validityOffset + index] != 0u;
  let boxBase = boxesOffset + 4u * index;
  for (var corner = 0u; corner < 4u; corner++) {
    let xIndex = select(0u, 2u, corner == 1u || corner == 2u);
    let yIndex = select(1u, 3u, corner >= 2u);
    let vertex = 4u * index + corner;
    corners[cornersOffset + 2u * vertex] = select(-2.0, boxes[boxBase + xIndex] / ${R}.0, drawable);
    corners[cornersOffset + 2u * vertex + 1u] = select(-2.0, 1.0 - boxes[boxBase + yIndex] / ${R}.0, drawable);
    cornerOpacity[cornerOpacityOffset + vertex] = select(0.0, opacity[opacityOffset + index], drawable);
  }`}),{outputs:{points:y,corners:_,edges:x,cornerOpacity:v,count:d,appearances:f},update(e){a.write(i);for(let e=0;e<V;e++){let n=e%3==1?2:1,r=t.anchors[2*e]+t.camera.x*n;o[2*e]=r,o[2*e+1]=t.anchors[2*e+1]+t.camera.y,s[e]=Math.min(1,Math.abs(r/t.width-.5)*8)}l.write(o),u.write(s),c.write(M({...H,maximumAppearances:e.maximumAppearances,maximumDisappearances:2,opacityIncrease:e.opacityIncrease}))}}},interaction:{kind:`drag`,hint:`pan the camera`,rest:z,resolve(e,{inputs:t,outputs:n,peek:r}){let i=Math.round((e.unitX-z[0])*t.width*.26),a=Math.round((e.unitY-z[1])*R*.19),o=i!==t.camera.x||a!==t.camera.y;t.camera.x=i,t.camera.y=a;let s=r(n.count)?.[0],c=r(n.appearances)?.[0];return{rerun:o,glyphs:[{shape:`crosshair`,at:[e.x,e.y]}],readout:`${s??`…`} drawn · ${c??`…`} admitted`}}},draw:({outputs:e})=>[{layer:`dots`,context:!0,positions:e.points,radius:2.6},{layer:`segments`,nodes:e.corners,edges:e.edges,values:e.cornerOpacity,range:[0,1],fade:!0,radius:1.8}]});export{we as default};