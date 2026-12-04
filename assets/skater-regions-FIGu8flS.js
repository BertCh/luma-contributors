import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{r as t}from"./regional-moment-wgsl-BUdJYT1Y.js";import{a as n,o as r}from"./weights-construction-snapshot-BSTQgOz3.js";import{i,u as a}from"./spatial-weights-loss-CW3ZOBX8.js";import{d as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{o as c,s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as u,O as d,_ as f,f as p,j as m,v as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as _}from"./spatial-weights-PUAK1p6Y.js";import{i as v,n as y,r as b,t as x}from"./gpu-spatial-weights-minimum-spanning-tree-BTEuKzKj.js";import{n as S}from"./define-run-CmSjKmXo.js";import{a as C,j as w}from"./pointer-overlay-BrluZLp7.js";import{h as T}from"./inputs-whB07slW.js";import{Hp as E}from"./entry-preview-BpX85BBF.js";import{c as D}from"./geometry-BfcyBcN8.js";import{c as O,n as k,s as A,t as j}from"./regions-CgWE-U7C.js";var M=`GPUSkaterRegions`;function ee(e){return p(e,4)}var N=0,P=1;function F(e){let t=e.minimumRegionSize??1;f(`GPUSkaterRegions`,`regionCount`,e.regionCount),f(`GPUSkaterRegions`,`minimumRegionSize`,t);let n=new Uint32Array(2);return n[N]=e.regionCount,n[P]=t,n}var te=0,ne=1,re=2,ie=3,ae=4,oe=5,se=6,ce=7,le=8,I=9,L=class{id;props;estimatedCommandNodeCount;stepCount;constructor(i){let o=n(i,[`id`,`weights`,`treeEdgeFlags`,`componentLabels`,`treeStatus`,`values`,`columnCount`,`maximumRegionCount`,`parameters`,`output`]);i=Object.freeze({...o,weights:r(o.weights),output:n(o.output,[`labels`,`regionCount`,`cutEdges`,`cutGains`])});let s=i.id??`skater-regions`;this.id=s,this.props=i;let c=_(s,i.weights);t(s,i.weights);let l=i.columnCount??1,{output:u}=i;f(s,`columnCount`,l,1,16),f(s,`maximumRegionCount`,i.maximumRegionCount,2),this.stepCount=Math.min(i.maximumRegionCount-1,Math.max(0,c-1));let d=a(s,[i.weights]),p=d.length+Number(!!i.treeStatus),v=p?Math.ceil(p/7)+1+Number(!!u.regionCount)+Number(!!u.cutEdges)+Number(!!u.cutGains):0;this.estimatedCommandNodeCount=11+Math.max(1,Math.ceil(Math.log2(Math.max(2,2*c))))+8*this.stepCount+v,h(s,this.estimatedCommandNodeCount),m(i.values,[`float32`],`${s} values`),i.values.length!==c*l&&e(s,!1,`values length must equal rows * columnCount; received props.values.length=${i.values.length}`),m(i.treeEdgeFlags,[`uint32`],`${s} treeEdgeFlags`),i.treeEdgeFlags.length!==i.weights.neighbors.length&&e(s,!1,`treeEdgeFlags length must equal the weights slot capacity; received props.treeEdgeFlags.length=${i.treeEdgeFlags.length}, props.weights.neighbors.length=${i.weights.neighbors.length}`),m(i.componentLabels,[`uint32`],`${s} componentLabels`),i.componentLabels.length!==c&&e(s,!1,`componentLabels length must equal the weights row count; received props.componentLabels.length=${i.componentLabels.length}`),i.treeStatus&&(m(i.treeStatus,[`uint32`],`${s} treeStatus`),i.treeStatus.length<y.length&&e(s,!1,`treeStatus must hold ${y.length} word; received props.treeStatus.length=${i.treeStatus.length}, GPU_MINIMUM_SPANNING_TREE_STATUS_LAYOUT.length=${y.length}`)),m(i.parameters,[`uint32`],`${s} parameters`),i.parameters.length<2&&e(s,!1,`parameters must hold 2 words; received props.parameters.length=${i.parameters.length}`),m(u.labels,[`uint32`],`${s} output.labels`),u.labels.length!==c&&e(s,!1,`output.labels length must equal the weights row count; received output.labels.length=${u.labels.length}`),u.regionCount&&(m(u.regionCount,[`uint32`],`${s} output.regionCount`),f(s,`output.regionCount length`,u.regionCount.length,1));let b=i.maximumRegionCount-1;u.cutEdges&&(m(u.cutEdges,[`uint32`],`${s} output.cutEdges`),u.cutEdges.length<b&&e(s,!1,`output.cutEdges must hold maximumRegionCount - 1 entries; received output.cutEdges.length=${u.cutEdges.length}`)),u.cutGains&&(m(u.cutGains,[`float32`],`${s} output.cutGains`),u.cutGains.length<b&&e(s,!1,`output.cutGains must hold maximumRegionCount - 1 entries; received output.cutGains.length=${u.cutGains.length}`)),g(s,[u.labels,u.regionCount,u.cutEdges,u.cutGains],[i.values,i.parameters,i.treeStatus,i.treeEdgeFlags,i.componentLabels,i.weights.offsets,i.weights.neighbors,...d])}getCommandNodes(e){let{id:t,props:n}=this,{weights:r,values:f,output:p}=n,{labels:m}=p;u(t,e,[f,n.treeEdgeFlags,n.componentLabels,n.parameters,n.treeStatus,m,p.regionCount,p.cutEdges,p.cutGains,r.offsets,r.neighbors,...a(t,[r])]);let h=r.offsets.length-1,g=r.neighbors.length,_=n.columnCount??1,x=ee(e.device);d(t,`weights.neighbors rows x (2 + columnCount)`,g*(2+_),x),d(t,`weights rows x (2 + columnCount)`,h*(2+_),x);let S=this.stepCount,C=2+_,w=I+2*S,T=n.treeStatus?e.createDataView(n.treeStatus.buffer,{format:`uint32`,byteOffset:n.treeStatus.byteOffset+4*y.candidateOverflow,length:1}):void 0,E=i(e,t,[r,{status:{candidateOverflow:T}}]),D=o(e,`${t}-twin`,`uint32`,g),O=o(e,`${t}-arc-flags`,`uint32`,g),k=o(e,`${t}-arc-info`,`uint32`,g),A=o(e,`${t}-gain-key`,`uint32`,g),j=o(e,`${t}-rank-next-a`,`uint32`,g),F=o(e,`${t}-rank-next-b`,`uint32`,g),L=o(e,`${t}-rank-distance-a`,`uint32`,g),R=o(e,`${t}-rank-distance-b`,`uint32`,g),z=o(e,`${t}-arc-stats`,`float32`,g*C),B=o(e,`${t}-row-down-arc`,`uint32`,h),V=o(e,`${t}-region-stats`,`float32`,h*C),H=o(e,`${t}-state`,`uint32`,w),U=c(e,{id:`${t}-step-dispatch`,operation:M,shapes:[[g],[h]]}),W=[{name:`offsets`,view:r.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`}],G=`const ROWS: u32 = ${h}u;
const COLUMNS: u32 = ${_}u;
const STRIDE: u32 = ${C}u;
const STEP_COUNT: u32 = ${S}u;
const MAXIMUM_REGIONS: u32 = ${n.maximumRegionCount}u;
const STATE_BEST_KEY: u32 = ${te}u;
const STATE_BEST_EDGE: u32 = ${ne}u;
const STATE_REGION_COUNT: u32 = ${re}u;
const STATE_APPLIED: u32 = ${ie}u;
const STATE_TARGET: u32 = ${ae}u;
const STATE_MINIMUM_SIZE: u32 = ${oe}u;
const STATE_OLD_REGION: u32 = ${se}u;
const STATE_CHILD: u32 = ${ce}u;
const STATE_STEP: u32 = ${le}u;
const STATE_LOG: u32 = ${I}u;
const SLOT_MASK: u32 = 0x3fffffffu;
${v}`,ue=`${b}
fn isLive(flags: u32) -> bool { return (flags & 1u) != 0u; }

// Successor of an arc in the Euler tour of the live arcs: the next live arc after the twin of
// the arc around the arc's head, cyclically.
fn getSuccessor(arc: u32) -> u32 {
  let head = neighbors[neighborsOffset + arc];
  let twinArc = twin[twinOffset + arc];
  let rowStart = offsets[offsetsOffset + head];
  let degree = offsets[offsetsOffset + head + 1u] - rowStart;
  for (var step = 1u; step <= degree; step++) {
    let slot = rowStart + (twinArc - rowStart + step) % degree;
    if (isLive(arcFlags[arcFlagsOffset + slot])) {
      return slot;
    }
  }
  return twinArc;
}

// First live arc of a row, or NONE.
fn getFirstLiveArc(row: u32) -> u32 {
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    if (isLive(arcFlags[arcFlagsOffset + slot])) {
      return slot;
    }
  }
  return NONE;
}`,de=`fn getInfoSuccessor(info: u32) -> u32 { return info & SLOT_MASK; }
fn isInfoLive(info: u32) -> bool { return ((info >> 30u) & 1u) != 0u; }
fn isInfoDown(info: u32) -> bool { return ((info >> 31u) & 1u) != 0u; }
fn isInfoLiveFlag(flags: u32) -> bool { return (flags & 1u) != 0u; }
${s}`,K=G,q=`${G}\n${ue}`,J=`${G}\n${de}`,Y=[...E.nodes];Y.push(l(e,{id:`${t}-clear-arcs`,operation:M,variant:`clear-arcs`,bindings:[{name:`arcFlags`,view:O,type:`u32`,access:`read_write`}],invocationCount:g,body:`arcFlags[arcFlagsOffset + index] = 0u;`})),Y.push(l(e,{id:`${t}-twins`,operation:M,variant:`twins`,bindings:[...W,{name:`treeFlags`,view:n.treeEdgeFlags,type:`u32`,access:`read`},{name:`twin`,view:D,type:`u32`,access:`read_write`},{name:`arcFlags`,view:O,type:`u32`,access:`read_write`}],invocationCount:h,declarations:`${G}\n${b}`,body:`for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let twinSlot = findSlot(neighbor, index);
    twin[twinOffset + slot] = twinSlot;
    var edge = slot;
    if (twinSlot != NONE && twinSlot < slot) {
      edge = twinSlot;
    }
    arcFlags[arcFlagsOffset + slot] =
      select(0u, 1u, twinSlot != NONE && treeFlags[treeFlagsOffset + edge] != 0u);
  }`})),Y.push(l(e,{id:`${t}-rank-init`,operation:M,variant:`rank-init`,bindings:[...W,{name:`twin`,view:D,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read`},{name:`treeRoots`,view:n.componentLabels,type:`u32`,access:`read`},{name:`nextOut`,view:j,type:`u32`,access:`read_write`},{name:`distanceOut`,view:L,type:`u32`,access:`read_write`}],invocationCount:g,declarations:q,body:`if (!isLive(arcFlags[arcFlagsOffset + index])) {
    nextOut[nextOutOffset + index] = index;
    distanceOut[distanceOutOffset + index] = 0u;
    return;
  }
  let successor = getSuccessor(index);
  let root = treeRoots[treeRootsOffset + neighbors[neighborsOffset + index]];
  let isLast = successor == getFirstLiveArc(root);
  nextOut[nextOutOffset + index] = select(successor, index, isLast);
  distanceOut[distanceOutOffset + index] = select(1u, 0u, isLast);`}));let X={next:j,distance:L},Z={next:F,distance:R},fe=Math.max(1,Math.ceil(Math.log2(Math.max(2,2*h))));for(let n=0;n<fe;n++)Y.push(l(e,{id:`${t}-rank-jump-${n}`,operation:M,variant:`rank-jump`,bindings:[{name:`nextIn`,view:X.next,type:`u32`,access:`read`},{name:`distanceIn`,view:X.distance,type:`u32`,access:`read`},{name:`nextOut`,view:Z.next,type:`u32`,access:`read_write`},{name:`distanceOut`,view:Z.distance,type:`u32`,access:`read_write`}],invocationCount:g,body:`let successor = nextIn[nextInOffset + index];
  distanceOut[distanceOutOffset + index] =
    distanceIn[distanceInOffset + index] + distanceIn[distanceInOffset + successor];
  nextOut[nextOutOffset + index] = nextIn[nextInOffset + successor];`})),[X,Z]=[Z,X];Y.push(l(e,{id:`${t}-orient`,operation:M,variant:`orient`,bindings:[{name:`twin`,view:D,type:`u32`,access:`read`},{name:`distance`,view:X.distance,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read_write`}],invocationCount:g,body:`let flags = arcFlags[arcFlagsOffset + index];
  if ((flags & 1u) != 0u &&
      distance[distanceOffset + index] > distance[distanceOffset + twin[twinOffset + index]]) {
    arcFlags[arcFlagsOffset + index] = flags | 2u;
  }`})),Y.push(l(e,{id:`${t}-init-state`,operation:M,variant:`init-state`,bindings:[{name:`parameters`,view:n.parameters,type:`u32`,access:`read`},{name:`state`,view:H,type:`u32`,access:`read_write`},...E.view?[{name:`weightsLoss`,view:E.view,type:`u32`,access:`read`}]:[],...n.treeStatus?[{name:`treeStatus`,view:n.treeStatus,type:`u32`,access:`read`}]:[],U.binding],invocationCount:w,declarations:K,body:`if (index == 0u) {
    ${U.armWGSL}
  }
  var word = 0u;
  if (index == STATE_TARGET) {
    // A nonzero invalid count from the tree sets the target to 0, so no step finds a candidate.
    word = ${n.treeStatus?`select(min(parameters[parametersOffset + ${N}u], MAXIMUM_REGIONS), 0u, treeStatus[treeStatusOffset + ${y.invalidCount}u] > 0u)`:`min(parameters[parametersOffset + ${N}u], MAXIMUM_REGIONS)`};
    ${E.view?`if (weightsLoss[weightsLossOffset] != 0u) { word = 0u; }`:``}
  } else if (index == STATE_MINIMUM_SIZE) {
    word = max(parameters[parametersOffset + ${P}u], 1u);
  } else if (index >= STATE_LOG && ((index - STATE_LOG) % 2u) == 0u) {
    word = NONE;
  }
  state[stateOffset + index] = word;`}),l(e,{id:`${t}-init-labels`,operation:M,variant:`init-labels`,bindings:[{name:`treeRoots`,view:n.componentLabels,type:`u32`,access:`read`},{name:`labels`,view:m,type:`u32`,access:`read_write`},{name:`state`,view:H,type:`atomic<u32>`,access:`read_write`}],invocationCount:h,declarations:K,body:`let root = treeRoots[treeRootsOffset + index];
  labels[labelsOffset + index] = root;
  if (root == index) {
    atomicAdd(&state[stateOffset + STATE_REGION_COUNT], 1u);
  }`}));let Q=X.distance;Y.push(l(e,{id:`${t}-successors`,operation:M,variant:`successors`,bindings:[...W,{name:`twin`,view:D,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read`},{name:`arcInfo`,view:k,type:`u32`,access:`read_write`}],invocationCount:g,declarations:q,body:`let flags = arcFlags[arcFlagsOffset + index];
  var info = (flags & 3u) << 30u;
  if (isLive(flags)) {
    info = info | getSuccessor(index);
  }
  arcInfo[arcInfoOffset + index] = info;`}),l(e,{id:`${t}-row-down-arcs`,operation:M,variant:`row-down-arcs`,bindings:[...W,{name:`twin`,view:D,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read`},{name:`rowDownArc`,view:B,type:`u32`,access:`read_write`}],invocationCount:h,declarations:J,body:`var downArc = NONE;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let flags = arcFlags[arcFlagsOffset + slot];
    if (isInfoLiveFlag(flags) && (flags & 2u) == 0u) {
      downArc = twin[twinOffset + slot];
    }
  }
  rowDownArc[rowDownArcOffset + index] = downArc;`}),l(e,{id:`${t}-tree-stats`,operation:M,variant:`tree-stats`,bindings:[...W,{name:`arcInfo`,view:k,type:`u32`,access:`read`},{name:`values`,view:f,type:`f32`,access:`read`},{name:`labels`,view:m,type:`u32`,access:`read`},{name:`regionStats`,view:V,type:`f32`,access:`read_write`}],invocationCount:h,declarations:J,body:`if (labels[labelsOffset + index] != index) {
    return;
  }
  var count = 1.0;
  var sums: array<f32, ${_}>;
  // Rounding error of every addition into sums, so a sum over a whole tree is right to its last
  // place (a plain serial float32 sum of n rows can be off by n / 2 last places).
  var roundingErrors: array<f32, ${_}>;
  var constantColumns = 0u;
  for (var column = 0u; column < COLUMNS; column++) {
    sums[column] = values[valuesOffset + index * COLUMNS + column];
    if ((bitcast<u32>(sums[column]) & 0x7fffffffu) < 0x7f800000u) {
      constantColumns |= 1u << column;
    }
  }
  var head = NONE;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    if (isInfoLive(arcInfo[arcInfoOffset + slot])) {
      head = slot;
      break;
    }
  }
  // Identify finite columns constant within this tree before forming any sums. Such a
  // column contributes exactly zero to every cut, even when n * its value would overflow.
  // This scan is tree-local: a different constant on an island cannot erase useful features.
  if (head != NONE) {
    var arc = head;
    for (var guard = 0u; guard < 2u * ROWS; guard++) {
      let info = arcInfo[arcInfoOffset + arc];
      if (isInfoDown(info)) {
        let row = neighbors[neighborsOffset + arc];
        for (var column = 0u; column < COLUMNS; column++) {
          if (values[valuesOffset + row * COLUMNS + column] != sums[column]) {
            constantColumns &= ~(1u << column);
          }
        }
      }
      arc = getInfoSuccessor(info);
      if (arc == head) { break; }
    }
  }
  for (var column = 0u; column < COLUMNS; column++) {
    if ((constantColumns & (1u << column)) != 0u) { sums[column] = 0.0; }
  }
  if (head != NONE) {
    var arc = head;
    for (var guard = 0u; guard < 2u * ROWS; guard++) {
      let info = arcInfo[arcInfoOffset + arc];
      if (isInfoDown(info)) {
        let row = neighbors[neighborsOffset + arc];
        count += 1.0;
        for (var column = 0u; column < COLUMNS; column++) {
          let value = select(values[valuesOffset + row * COLUMNS + column], 0.0, (constantColumns & (1u << column)) != 0u);
          let next = sums[column] + value;
          roundingErrors[column] += getAdditionRoundingError(sums[column], value, next);
          sums[column] = next;
        }
      }
      arc = getInfoSuccessor(info);
      if (arc == head) {
        break;
      }
    }
  }
  let base = regionStatsOffset + index * STRIDE;
  regionStats[base] = count;
  // At most 16 bits, exactly representable as f32. Descendant regions inherit this mask.
  regionStats[base + 1u] = f32(constantColumns);
  for (var column = 0u; column < COLUMNS; column++) {
    regionStats[base + 2u + column] = sums[column] + roundingErrors[column];
  }`}),l(e,{id:`${t}-arc-stats`,operation:M,variant:`arc-stats`,bindings:[{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`twin`,view:D,type:`u32`,access:`read`},{name:`arcInfo`,view:k,type:`u32`,access:`read`},{name:`values`,view:f,type:`f32`,access:`read`},{name:`treeRoots`,view:n.componentLabels,type:`u32`,access:`read`},{name:`regionStats`,view:V,type:`f32`,access:`read`},{name:`arcStats`,view:z,type:`f32`,access:`read_write`}],invocationCount:g,declarations:J,body:`let startInfo = arcInfo[arcInfoOffset + index];
  if (!isInfoLive(startInfo) || !isInfoDown(startInfo)) {
    return;
  }
  let child = neighbors[neighborsOffset + index];
  let root = treeRoots[treeRootsOffset + child];
  let constantColumns = u32(regionStats[regionStatsOffset + root * STRIDE + 1u]);
  let end = twin[twinOffset + index];
  var count = 1.0;
  var sums: array<f32, ${_}>;
  var roundingErrors: array<f32, ${_}>;
  for (var column = 0u; column < COLUMNS; column++) {
    sums[column] = select(values[valuesOffset + child * COLUMNS + column], 0.0, (constantColumns & (1u << column)) != 0u);
  }
  var arc = getInfoSuccessor(startInfo);
  for (var guard = 0u; guard < 2u * ROWS && arc != end; guard++) {
    let info = arcInfo[arcInfoOffset + arc];
    if (isInfoDown(info)) {
      let row = neighbors[neighborsOffset + arc];
      count += 1.0;
      for (var column = 0u; column < COLUMNS; column++) {
        let value = select(values[valuesOffset + row * COLUMNS + column], 0.0, (constantColumns & (1u << column)) != 0u);
        let next = sums[column] + value;
        roundingErrors[column] += getAdditionRoundingError(sums[column], value, next);
        sums[column] = next;
      }
    }
    arc = getInfoSuccessor(info);
  }
  let base = arcStatsOffset + index * STRIDE;
  arcStats[base] = count;
  arcStats[base + 1u] = 0.0;
  for (var column = 0u; column < COLUMNS; column++) {
    arcStats[base + 2u + column] = sums[column] + roundingErrors[column];
  }`}));for(let n=0;n<S;n++){let i=`${t}-step-${n}`;Y.push(l(e,{id:`${i}-candidates`,operation:M,variant:`candidates`,...U.getGate(0),bindings:[{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read`},{name:`arcStats`,view:z,type:`f32`,access:`read`},{name:`labels`,view:m,type:`u32`,access:`read`},{name:`regionStats`,view:V,type:`f32`,access:`read`},{name:`gainKey`,view:A,type:`u32`,access:`read_write`},{name:`state`,view:H,type:`u32`,access:`read`}],invocationCount:g,declarations:J,body:`gainKey[gainKeyOffset + index] = 0u;
  let flags = arcFlags[arcFlagsOffset + index];
  if (!isInfoLiveFlag(flags) || (flags & 2u) == 0u ||
      state[stateOffset + STATE_REGION_COUNT] >= state[stateOffset + STATE_TARGET]) {
    return;
  }
  let child = neighbors[neighborsOffset + index];
  let childBase = arcStatsOffset + index * STRIDE;
  let count = arcStats[childBase];
  let base = regionStatsOffset + labels[labelsOffset + child] * STRIDE;
  let regionCount = regionStats[base];
  let remainder = regionCount - count;
  let minimum = f32(state[stateOffset + STATE_MINIMUM_SIZE]);
  if (count < minimum || remainder < minimum) {
    return;
  }
  // SSD(region) - SSD(side A) - SSD(side B) in its direct form, the between-side sum of squares
  // nA nB / (nA + nB) |mean A - mean B|^2 (the Ward increase). The three-term difference loses
  // the gain below the last place of the region's sum of squares; this has no such cancellation.
  var squaredDifference = 0.0;
  var maximumDifference = 0.0;
  var finiteDifferences = true;
  for (var column = 0u; column < COLUMNS; column++) {
    let regionSum = regionStats[base + 2u + column];
    let childSum = arcStats[childBase + 2u + column];
    let difference = childSum / count - (regionSum - childSum) / remainder;
    maximumDifference = max(maximumDifference, abs(difference));
    finiteDifferences = finiteDifferences && ((bitcast<u32>(difference) & 0x7fffffffu) < 0x7f800000u);
    squaredDifference += difference * difference;
  }
  // The division comes last so that small integer inputs give the exact gain.
  var gain = count * remainder * squaredDifference / regionCount;
  if ((bitcast<u32>(gain) & 0x7fffffffu) >= 0x7f800000u && finiteDifferences && maximumDifference > 0.0) {
    // A representable weighted norm can have an overflowing unweighted square. Keep the
    // original arithmetic for ordinary gains; only this fallback separates mantissa/exponent.
    // frexp/ldexp prevent fast-math reassociation from squaring the large difference first.
    var scaledSquares = 0.0;
    for (var column = 0u; column < COLUMNS; column++) {
      let regionSum = regionStats[base + 2u + column];
      let childSum = arcStats[childBase + 2u + column];
      let difference = childSum / count - (regionSum - childSum) / remainder;
      let scaled = difference / maximumDifference;
      scaledSquares += scaled * scaled;
    }
    let magnitude = frexp(maximumDifference);
    let weighted = frexp(magnitude.fract * magnitude.fract * (count * remainder / regionCount) * scaledSquares);
    let exponent = 2i * magnitude.exp + weighted.exp;
    // ldexp's finite f32 exponent range ends at 128; a larger exponent is a genuinely
    // unrepresentable gain and retains the original nonfinite rejection below.
    if (exponent <= 128i) { gain = ldexp(weighted.fract, exponent); }
  }
  // A NaN or infinite gain (a non-finite attribute in the region, when no treeStatus stopped the
  // run) is not a candidate: as a key it would outrank every finite gain.
  if ((bitcast<u32>(gain) & 0x7fffffffu) >= 0x7f800000u) {
    return;
  }
  gainKey[gainKeyOffset + index] = bitcast<u32>(max(gain, 0.0)) + 1u;`}),l(e,{id:`${i}-reset-best`,operation:M,variant:`reset-best`,bindings:[{name:`state`,view:H,type:`u32`,access:`read_write`}],invocationCount:1,declarations:K,body:`state[stateOffset + STATE_BEST_KEY] = 0u;
  state[stateOffset + STATE_BEST_EDGE] = NONE;
  state[stateOffset + STATE_APPLIED] = 0u;
  state[stateOffset + STATE_STEP] = state[stateOffset + STATE_STEP] + 1u;`}),l(e,{id:`${i}-best-gain`,operation:M,variant:`best-gain`,...U.getGate(0),bindings:[{name:`gainKey`,view:A,type:`u32`,access:`read`},{name:`state`,view:H,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:K,body:`let key = gainKey[gainKeyOffset + index];
  if (key != 0u) {
    atomicMax(&state[stateOffset + STATE_BEST_KEY], key);
  }`}),l(e,{id:`${i}-best-edge`,operation:M,variant:`best-edge`,...U.getGate(0),bindings:[{name:`gainKey`,view:A,type:`u32`,access:`read`},{name:`twin`,view:D,type:`u32`,access:`read`},{name:`state`,view:H,type:`atomic<u32>`,access:`read_write`}],invocationCount:g,declarations:K,body:`let key = gainKey[gainKeyOffset + index];
  if (key != 0u && key == atomicLoad(&state[stateOffset + STATE_BEST_KEY])) {
    atomicMin(&state[stateOffset + STATE_BEST_EDGE], min(index, twin[twinOffset + index]));
  }`}),l(e,{id:`${i}-apply`,operation:M,variant:`apply`,bindings:[{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`twin`,view:D,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read`},{name:`arcStats`,view:z,type:`f32`,access:`read`},{name:`labels`,view:m,type:`u32`,access:`read`},{name:`regionStats`,view:V,type:`f32`,access:`read_write`},{name:`state`,view:H,type:`u32`,access:`read_write`},U.binding],invocationCount:1,declarations:J,body:`let edge = state[stateOffset + STATE_BEST_EDGE];
  if (state[stateOffset + STATE_BEST_KEY] == 0u || edge == NONE) {
    ${U.disarmWGSL}
    return;
  }
  let other = twin[twinOffset + edge];
  let down = select(other, edge, (arcFlags[arcFlagsOffset + edge] & 2u) != 0u);
  let child = neighbors[neighborsOffset + down];
  let region = labels[labelsOffset + child];
  let regionBase = regionStatsOffset + region * STRIDE;
  let childBase = regionStatsOffset + child * STRIDE;
  let removedBase = arcStatsOffset + down * STRIDE;
  regionStats[childBase] = arcStats[removedBase];
  regionStats[childBase + 1u] = regionStats[regionBase + 1u];
  regionStats[regionBase] = regionStats[regionBase] - arcStats[removedBase];
  for (var column = 0u; column < COLUMNS; column++) {
    let sum = arcStats[removedBase + 2u + column];
    regionStats[childBase + 2u + column] = sum;
    regionStats[regionBase + 2u + column] = regionStats[regionBase + 2u + column] - sum;
  }
  state[stateOffset + STATE_REGION_COUNT] = state[stateOffset + STATE_REGION_COUNT] + 1u;
  state[stateOffset + STATE_APPLIED] = down + 1u;
  state[stateOffset + STATE_OLD_REGION] = region;
  state[stateOffset + STATE_CHILD] = child;
  // The step index comes from the cursor, so every step shares one pipeline (rule 12).
  let logSlot = STATE_LOG + 2u * (state[stateOffset + STATE_STEP] - 1u);
  state[stateOffset + logSlot] = min(edge, other);
  state[stateOffset + logSlot + 1u] = state[stateOffset + STATE_BEST_KEY];`}),l(e,{id:`${i}-relabel`,operation:M,variant:`relabel`,...U.getGate(1),bindings:[{name:`rowDownArc`,view:B,type:`u32`,access:`read`},{name:`twin`,view:D,type:`u32`,access:`read`},{name:`tourDistance`,view:Q,type:`u32`,access:`read`},{name:`labels`,view:m,type:`u32`,access:`read_write`},{name:`state`,view:H,type:`u32`,access:`read`}],invocationCount:h,declarations:K,body:`let applied = state[stateOffset + STATE_APPLIED];
  if (applied == 0u || labels[labelsOffset + index] != state[stateOffset + STATE_OLD_REGION]) {
    return;
  }
  let down = applied - 1u;
  let child = state[stateOffset + STATE_CHILD];
  var isBelow = index == child;
  let parentArc = rowDownArc[rowDownArcOffset + index];
  if (parentArc != NONE) {
    let distance = tourDistance[tourDistanceOffset + parentArc];
    isBelow = isBelow || (distance < tourDistance[tourDistanceOffset + down] &&
      distance > tourDistance[tourDistanceOffset + twin[twinOffset + down]]);
  }
  if (isBelow) {
    labels[labelsOffset + index] = child;
  }`}),l(e,{id:`${i}-update-ancestors`,operation:M,variant:`update-ancestors`,...U.getGate(0),bindings:[{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`twin`,view:D,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read`},{name:`tourDistance`,view:Q,type:`u32`,access:`read`},{name:`arcStats`,view:z,type:`f32`,access:`read_write`},{name:`labels`,view:m,type:`u32`,access:`read`},{name:`state`,view:H,type:`u32`,access:`read`}],invocationCount:g,declarations:J,body:`let applied = state[stateOffset + STATE_APPLIED];
  let flags = arcFlags[arcFlagsOffset + index];
  if (applied == 0u || applied - 1u == index || !isInfoLiveFlag(flags) || (flags & 2u) == 0u) {
    return;
  }
  let down = applied - 1u;
  if (labels[labelsOffset + neighbors[neighborsOffset + index]] != state[stateOffset + STATE_OLD_REGION]) {
    return;
  }
  if (!(tourDistance[tourDistanceOffset + index] > tourDistance[tourDistanceOffset + down] &&
      tourDistance[tourDistanceOffset + twin[twinOffset + index]] < tourDistance[tourDistanceOffset + twin[twinOffset + down]])) {
    return;
  }
  let base = arcStatsOffset + index * STRIDE;
  let removedBase = arcStatsOffset + down * STRIDE;
  for (var word = 0u; word < STRIDE; word++) {
    arcStats[base + word] = arcStats[base + word] - arcStats[removedBase + word];
  }`}),l(e,{id:`${i}-deactivate`,operation:M,variant:`deactivate`,bindings:[{name:`twin`,view:D,type:`u32`,access:`read`},{name:`arcFlags`,view:O,type:`u32`,access:`read_write`},{name:`state`,view:H,type:`u32`,access:`read`},U.binding],invocationCount:1,declarations:K,body:`if (state[stateOffset + STATE_REGION_COUNT] >= state[stateOffset + STATE_TARGET]) {
    ${U.disarmWGSL}
  }
  let applied = state[stateOffset + STATE_APPLIED];
  if (applied == 0u) {
    return;
  }
  let down = applied - 1u;
  arcFlags[arcFlagsOffset + down] = arcFlags[arcFlagsOffset + down] & ~1u;
  let up = twin[twinOffset + down];
  arcFlags[arcFlagsOffset + up] = arcFlags[arcFlagsOffset + up] & ~1u;`}))}let $=[{name:`state`,view:H,type:`u32`,access:`read`},...p.regionCount?[{name:`regionCountOut`,view:p.regionCount,type:`u32`,access:`read_write`}]:[],...p.cutEdges?[{name:`cutEdgesOut`,view:p.cutEdges,type:`u32`,access:`read_write`}]:[],...p.cutGains?[{name:`cutGainsOut`,view:p.cutGains,type:`f32`,access:`read_write`}]:[]];if($.length>1&&Y.push(l(e,{id:`${t}-publish`,operation:M,variant:`publish`,bindings:$,invocationCount:p.cutEdges||p.cutGains?n.maximumRegionCount-1:1,declarations:K,body:`${p.regionCount?`if (index == 0u) { regionCountOut[regionCountOutOffset] = state[stateOffset + STATE_REGION_COUNT]; }`:``}
  if (index < STEP_COUNT) {
    let edge = state[stateOffset + STATE_LOG + 2u * index];
    let key = state[stateOffset + STATE_LOG + 2u * index + 1u];
    ${p.cutEdges?`cutEdgesOut[cutEdgesOutOffset + index] = edge;`:``}
    ${p.cutGains?`cutGainsOut[cutGainsOutOffset + index] = select(0.0, bitcast<f32>(key - 1u), key != 0u);`:``}
  } else {
    ${p.cutEdges?`cutEdgesOut[cutEdgesOutOffset + index] = NONE;`:``}
    ${p.cutGains?`cutGainsOut[cutGainsOutOffset + index] = 0.0;`:``}
  }`})),E.view)for(let[r,i,a,o,s]of[[`labels`,p.labels,`u32`,`0xffffffffu`,h],[`region-count`,p.regionCount,`u32`,`0u`,1],[`cut-edges`,p.cutEdges,`u32`,`0xffffffffu`,n.maximumRegionCount-1],[`cut-gains`,p.cutGains,`f32`,`bitcast<f32>(nanBits)`,n.maximumRegionCount-1]])i&&Y.push(l(e,{id:`${t}-incomplete-${r}`,operation:M,invocationCount:s,bindings:[{name:`loss`,view:E.view,type:`u32`,access:`read`},{name:`result`,view:i,type:a,access:`read_write`}],body:`if (loss[lossOffset] != 0u) {
                ${a===`f32`?`var nanBits = 0x7fc00000u;`:``}
                result[resultOffset + index] = ${o};
              }`}));return Y}},R=12,z=S({parameters:E,caption:`Contiguous regions from cutting the spanning tree (white), cut where the red edges fall.`,createInputs:({world:e})=>A(w(7),e,8,2),build(e,t){let{tracts:n,attributes:r,columnCount:i}=t,a=T(e,n.contiguity),o=e.upload(`attributes`,`float32`,r),s=e.allocate(`flags`,`uint32`,n.contiguity.neighbors.length),c=e.allocate(`components`,`uint32`,n.count),l=e.allocate(`standardized`,`float32`,r.length);e.graph.add(new x({weights:a,values:o.view,columnCount:i,standardize:!0,output:{treeEdgeFlags:s.view,componentLabels:c.view,standardizedValues:l.view}}));let u=e.allocate(`parameters`,`uint32`,2),d=e.allocate(`labels`,`uint32`,n.count),f=e.allocate(`cut-edges`,`uint32`,11);e.graph.add(new L({weights:a,treeEdgeFlags:s.view,componentLabels:c.view,values:l.view,columnCount:i,maximumRegionCount:R,parameters:u.view,output:{labels:d.view,regionCount:e.allocate(`region-count`,`uint32`,1).view,cutEdges:f.view,cutGains:e.allocate(`cut-gains`,`float32`,11).view}}));let p=new Float32Array(n.contiguity.neighbors.length*4);for(let e=0;e<n.count;e++)for(let t=n.contiguity.offsets[e];t<n.contiguity.offsets[e+1];t++){let r=n.contiguity.neighbors[t];p.set([n.centers[e*2],n.centers[e*2+1],n.centers[r*2],n.centers[r*2+1]],t*4)}let m=e.upload(`slot-segments`,`float32x4`,p);return{outputs:{labels:d,tree:j(e,s,m,`tree`),cuts:k(e,f,m,`cuts`),...D(e,n)},update:e=>u.write(F({regionCount:e.regionCount,minimumRegionSize:e.minimumRegionSize}))}},interaction:C(E,{kind:`pad`,hint:`cut the tree`,x:`regionCount`,y:`minimumRegionSize`}),draw:({inputs:e,outputs:t})=>[...O(e,t,t.labels),{layer:`lines`,segments:t.tree,count:e.tracts.contiguity.neighbors.length,radius:1.4,color:[1,1,1,.9]},{layer:`lines`,segments:t.cuts,radius:3.2,color:[.95,.2,.2,1]}]});export{z as default};