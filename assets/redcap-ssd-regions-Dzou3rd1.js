import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{a as t,n,o as r,t as i}from"./gpu-redcap-ssd-forest-cut-BQMFRTUq.js";import{d as a,r as o}from"./construction-snapshot-DoJVhTks.js";import{t as s}from"./gpu-reduction-3lRYdrui.js";import{i as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{D as l,N as u,_ as d,j as f,l as p,v as m,w as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{p as _,r as v}from"./wgsl-common-BKrfDSni.js";import{t as y}from"./regionalization-inputs-C-2B3rKt.js";import{i as b,r as x,t as S}from"./gpu-spatial-weights-minimum-spanning-tree-BTEuKzKj.js";import{r as C}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{t as ee}from"./spatial-statistics-bindings-Du05cp3H.js";import{c as w}from"./spatial-weights-PUAK1p6Y.js";import{d as T,i as E}from"./spatial-weights-loss-CW3ZOBX8.js";import{a as D,i as O}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as k}from"./gpu-scan-DYqXBYCv.js";import{t as A}from"./list-ranking-DN2Ze7TC.js";import{n as j}from"./define-run-CmSjKmXo.js";import{h as M,t as N}from"./inputs-whB07slW.js";import{s as P}from"./pointer-overlay-BrluZLp7.js";import{r_ as F}from"./entry-preview-BpX85BBF.js";var I=1073741823,L=1024;function R(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read`}}function z(e,t,n=`u32`){return{name:e,view:t,type:n,access:`read_write`}}function B(e,n,r,o){let{weights:s,values:c,columnCount:l=1}=r,u=s.neighbors.length,d=2*o;ee(e,n,r,{"CSR offsets":4*(o+1),"slot scan":4*(u+1),"Euler arc records":16*d,"preorder attributes":4*o*l});let f=(t,r)=>a(e,`${n}-${t}`,`uint32`,r),p=E(e,n,[s]),m=[...p.nodes],h=f(`incomplete`,1),v=f(`unresolved-links`,1),y=f(`safe-offsets`,o+1),C=f(`tree-edges`,u),w=f(`components`,o),T=f(`reverse-slots`,u),D=f(`live-slots`,u+1),O=f(`slot-prefix`,u+1),j=f(`arc-records`,4*d),M=[f(`tour-next-first`,d),f(`tour-next-second`,d)],N=[f(`tour-distance-first`,d),f(`tour-distance-second`,d)],P=f(`component-sizes`,o),F=f(`component-starts`,o),I=f(`entry-flags`,d),L=f(`entry-prefix`,d),B=f(`row-tour-records`,3*o),V=f(`row-order`,o),H=f(`parents`,o),U=f(`subtree-ends`,o),te=`
const ROWS: u32 = ${o}u;
const COLUMNS: u32 = ${l}u;
const SLOT_CAPACITY: u32 = ${u}u;
${b}`,W=(r,i)=>{m.push(g(e,{...i,id:`${n}-${r}`,operation:t,variant:r,declarations:`${te}\n${i.declarations??``}`}))},G=(t,r,i)=>{m.push(...new k({id:`${n}-${t}`,input:r,output:i}).getCommandNodes(e))},K=R(`offsets`,s.offsets),q=R(`offsets`,y),J=R(`neighbors`,s.neighbors),Y=z(`incomplete`,h,`atomic<u32>`);W(`initialize`,{invocationCount:1,bindings:[z(`incomplete`,h),z(`unresolved`,v),...p.view?[R(`loss`,p.view)]:[]],body:`incomplete[incompleteOffset] = ${p.view?`loss[lossOffset]`:`0u`};
  unresolved[unresolvedOffset] = 0u;`}),W(`validate-offsets`,{invocationCount:o,bindings:[K,Y],body:`
  let first = offsets[offsetsOffset + index];
  let past = offsets[offsetsOffset + index + 1u];
  if ((index == 0u && first != 0u) || first > past || past > SLOT_CAPACITY) {
    atomicOr(&incomplete[incompleteOffset], 1u);
  }`}),W(`validate-links`,{invocationCount:u,bindings:[K,J,Y,z(`twins`,T)],declarations:x,body:`
  twins[twinsOffset + index] = NONE;
  if (atomicLoad(&incomplete[incompleteOffset]) != 0u ||
      index >= offsets[offsetsOffset + ROWS]) { return; }
  let row = getRowOfSlot(index);
  let adjacent = neighbors[neighborsOffset + index];
  if (adjacent >= ROWS || adjacent == row ||
      (index > offsets[offsetsOffset + row] && neighbors[neighborsOffset + index - 1u] >= adjacent)) {
    atomicOr(&incomplete[incompleteOffset], 1u);
    return;
  }
  let reverse = findSlot(adjacent, row);
  if (reverse == NONE) {
    atomicOr(&incomplete[incompleteOffset], 1u);
    return;
  }
  twins[twinsOffset + index] = reverse;`}),W(`sanitize-offsets`,{invocationCount:o+1,bindings:[K,R(`incomplete`,h),z(`safe`,y)],body:`safe[safeOffset + index] = select(offsets[offsetsOffset + index], 0u, incomplete[incompleteOffset] != 0u);`});let X=r.standardize!==!1,Z=X?a(e,`${n}-standardized-values`,`float32`,c.length):void 0,Q=Z??c,$=new S({id:`${n}-mst`,weights:{offsets:y,neighbors:s.neighbors,weights:s.weights},values:c,columnCount:l,standardize:X,output:{treeEdgeFlags:C,componentLabels:w,standardizedValues:Z}});m.push(...$.getCommandNodes(e)),W(`classify-arcs`,{invocationCount:u+1,bindings:[q,J,R(`twins`,T),R(`treeFlags`,C),R(`metric`,Q,`f32`),z(`live`,D),z(`unresolved`,v,`atomic<u32>`)],declarations:_,body:`
  live[liveOffset + index] = 0u;
  if (index >= offsets[offsetsOffset + ROWS]) { return; }
  let reverse = twins[twinsOffset + index];
  live[liveOffset + index] = treeFlags[treeFlagsOffset + min(index, reverse)];
  if (index > reverse) { return; }
  let first = neighbors[neighborsOffset + reverse];
  let second = neighbors[neighborsOffset + index];
  for (var column = 0u; column < COLUMNS; column++) {
    let firstValue = metric[metricOffset + first * COLUMNS + column];
    let secondValue = metric[metricOffset + second * COLUMNS + column];
    let firstWord = bitcast<u32>(firstValue);
    let secondWord = bitcast<u32>(secondValue);
    if (isFiniteValue(firstValue) && isFiniteValue(secondValue) &&
        firstWord != secondWord && ((firstWord | secondWord) & 0x7fffffffu) != 0u) {
      let magnitude = bitcast<u32>(firstValue - secondValue) & 0x7fffffffu;
      // The MST squares the metric difference before adding up to 32 columns.
      if (magnitude < 0x20000000u || magnitude > 0x5d800000u) {
        atomicAdd(&unresolved[unresolvedOffset], 1u);
        break;
      }
    }
  }`}),G(`compact-arc-slots`,D,O),W(`clear-tour`,{invocationCount:d,bindings:[z(`arcs`,j),z(`flags`,I)],body:`arcs[arcsOffset + 4u * index] = NONE;
  flags[flagsOffset + index] = 0u;`}),W(`record-arcs`,{invocationCount:u,bindings:[q,J,R(`twins`,T),R(`live`,D),R(`prefix`,O),R(`components`,w),z(`arcs`,j)],body:`
  if (live[liveOffset + index] == 0u) { return; }
  let reverseSlot = twins[twinsOffset + index];
  let first = neighbors[neighborsOffset + reverseSlot];
  let second = neighbors[neighborsOffset + index];
  let root = components[componentsOffset + first];
  let address = arcsOffset + 4u * prefix[prefixOffset + index];
  arcs[address] = second;
  arcs[address + 1u] = first;
  arcs[address + 2u] = prefix[prefixOffset + reverseSlot];
  arcs[address + 3u] = prefix[prefixOffset + offsets[offsetsOffset + root]];`}),W(`link-tour`,{invocationCount:d,bindings:[q,R(`arcs`,j),R(`prefix`,O),z(`nextArc`,M[0]),z(`distance`,N[0])],body:`
  let address = arcsOffset + 4u * index;
  let head = arcs[address];
  nextArc[nextArcOffset + index] = NONE;
  distance[distanceOffset + index] = 0u;
  if (head == NONE) { return; }
  // Rotate around the head after the reverse arc, wrapping to its first live arc.
  let rowStart = prefix[prefixOffset + offsets[offsetsOffset + head]];
  let rowPast = prefix[prefixOffset + offsets[offsetsOffset + head + 1u]];
  let following = arcs[address + 2u] + 1u;
  let successor = select(following, rowStart, following == rowPast);
  if (successor != arcs[address + 3u]) {
    nextArc[nextArcOffset + index] = successor;
    distance[distanceOffset + index] = 1u;
  }`});let ne=A(e,{id:`${n}-rank-tour`,operation:t,variant:`rank-tour`,length:d,pointers:M,values:[{name:`distance`,views:N,rule:`add`}]});m.push(...ne.nodes);let re=R(`distance`,N[ne.finalIndex]);W(`size-components`,{invocationCount:o,bindings:[q,R(`prefix`,O),R(`components`,w),re,z(`sizes`,P)],body:`
  var size = 0u;
  if (components[componentsOffset + index] == index) {
    let first = prefix[prefixOffset + offsets[offsetsOffset + index]];
    let past = prefix[prefixOffset + offsets[offsetsOffset + index + 1u]];
    size = 1u;
    if (first < past) { size += (distance[distanceOffset + first] + 1u) / 2u; }
  }
  sizes[sizesOffset + index] = size;`}),G(`component-prefix`,P,F),W(`record-roots`,{invocationCount:o,bindings:[R(`sizes`,P),R(`starts`,F),z(`records`,B),z(`flags`,I)],body:`
  let size = sizes[sizesOffset + index];
  if (size == 0u) { return; }
  let entry = 2u * starts[startsOffset + index];
  let address = recordsOffset + 3u * index;
  flags[flagsOffset + entry] = 1u;
  records[address] = entry;
  records[address + 1u] = entry + 2u * size - 1u;
  records[address + 2u] = index;`}),W(`record-descendants`,{invocationCount:d,bindings:[R(`arcs`,j),R(`components`,w),R(`starts`,F),re,z(`records`,B),z(`flags`,I)],body:`
  let address = arcsOffset + 4u * index;
  let child = arcs[address];
  if (child == NONE) { return; }
  let downDistance = distance[distanceOffset + index];
  let upDistance = distance[distanceOffset + arcs[address + 2u]];
  if (downDistance <= upDistance) { return; }
  let root = components[componentsOffset + child];
  let base = 2u * starts[startsOffset + root] + 1u;
  let firstDistance = distance[distanceOffset + arcs[address + 3u]];
  let entry = base + firstDistance - downDistance;
  let record = recordsOffset + 3u * child;
  flags[flagsOffset + entry] = 1u;
  records[record] = entry;
  records[record + 1u] = base + firstDistance - upDistance;
  records[record + 2u] = arcs[address + 1u];`}),G(`preorder-prefix`,I,L),W(`publish-preorder`,{invocationCount:o,bindings:[R(`records`,B),R(`prefix`,L),z(`order`,V),z(`parents`,H),z(`ends`,U)],body:`
  let address = recordsOffset + 3u * index;
  let position = prefix[prefixOffset + records[address]];
  let parent = records[address + 2u];
  order[orderOffset + position] = index;
  parents[parentsOffset + position] = prefix[prefixOffset + records[recordsOffset + 3u * parent]];
  ends[endsOffset + position] = prefix[prefixOffset + records[address + 1u]];`});let ie=new i({id:`${n}-ssd`,forest:{rowOrder:V,parentPositions:H,subtreeEnds:U,status:{inputIncomplete:h,unresolvedCount:v}},values:Q,columnCount:l,parameters:r.parameters,output:r.output});return m.push(...ie.getCommandNodes(e)),m}var V=4294967295;function H(e){return`array<u32, ${e}>(${Array.from({length:e},(e,t)=>`${t}u`).join(`, `)})`}function U(e,t,n,r,i,a){let o=e**2,s=5+2*(e-1),c={single:`linkCosts[cell] = min(linkCosts[cell], distance);`,average:`linkCosts[cell] += distance;`,complete:`linkCosts[cell] = max(linkCosts[cell], distance);`,ward:``}[r],l=i===`first-order`&&r===`complete`?`>`:`<`;return{declarations:`
const ROWS: u32 = ${e}u;
const COLUMNS: u32 = ${t}u;
const SLOT_CAPACITY: u32 = ${n}u;
const EDGE_START: u32 = 5u;
const PAIR_START: u32 = ${s}u;
const MISSING: u32 = 0xffffffffu;
// Squaring 2^-61 then dividing by the maximum region size of 16 yields 2^-126.
const MINIMUM_SCALED_DELTA_BITS: u32 = 0x21000000u;
${_}
fn readScaledValue(row: u32, column: u32, scale: f32) -> f32 {
  let value = values[valuesOffset + row * COLUMNS + column];
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x00800000u && scale >= 8.507059173023462e37) {
    let normal = f32(magnitude) * 1.1920928955078125e-7;
    return select(normal, -normal, (bits & 0x80000000u) != 0u);
  }
  return value * scale;
}
struct PairDistance {
  squared: f32,
  unresolved: bool,
}
fn getPairDistance(left: u32, right: u32, scale: f32) -> PairDistance {
  var squared = 0.0;
  var unresolved = false;
  for (var column = 0u; column < COLUMNS; column++) {
    let difference = readScaledValue(left, column, scale) - readScaledValue(right, column, scale);
    if ((bitcast<u32>(difference) & 0x7fffffffu) < MINIMUM_SCALED_DELTA_BITS) {
      // Read original bits to distinguish underflow from an exact zero, including signed zeros.
      let leftBits = bitcast<u32>(values[valuesOffset + left * COLUMNS + column]);
      let rightBits = bitcast<u32>(values[valuesOffset + right * COLUMNS + column]);
      unresolved = unresolved || (leftBits != rightBits && ((leftBits | rightBits) & 0x7fffffffu) != 0u);
    }
    squared += difference * difference;
  }
  return PairDistance(squared, unresolved);
}`,body:`
  var invalidCount = 0u;
  var maximumBits = 0u;
  for (var word = 0u; word < ROWS * COLUMNS; word++) {
    let value = values[valuesOffset + word];
    if (!isFiniteValue(value)) {
      invalidCount++;
    } else {
      maximumBits = max(maximumBits, bitcast<u32>(value) & 0x7fffffffu);
    }
  }
  var incomplete = offsets[offsetsOffset] != 0u ${a};
  var adjacency: array<u32, ${e}>;
  if (!incomplete) {
    for (var row = 0u; row < ROWS; row++) {
      let firstSlot = offsets[offsetsOffset + row];
      let lastSlot = offsets[offsetsOffset + row + 1u];
      if (firstSlot > lastSlot || lastSlot > SLOT_CAPACITY || lastSlot - firstSlot >= ROWS) {
        incomplete = true;
        break;
      }
      var previous = MISSING;
      for (var slot = firstSlot; slot < lastSlot; slot++) {
        let neighbor = neighbors[neighborsOffset + slot];
        if (neighbor >= ROWS || neighbor == row || (previous != MISSING && neighbor <= previous)) {
          incomplete = true;
          break;
        }
        previous = neighbor;
        adjacency[row] |= 1u << neighbor;
      }
    }
  }
  if (!incomplete) {
    for (var row = 0u; row < ROWS; row++) {
      for (var neighbor = row + 1u; neighbor < ROWS; neighbor++) {
        let forward = (adjacency[row] >> neighbor) & 1u;
        let reverse = (adjacency[neighbor] >> row) & 1u;
        incomplete = incomplete || forward != reverse;
      }
    }
  }

  // Uniform power-of-two scaling keeps squared distances and sums in range. Scales are
  // normal float32 values, including when the maximum attribute is near the float32 endpoints.
  let exponent = i32(maximumBits >> 23u) - 127;
  let shift = select(clamp(exponent, -126, 126), 0, exponent >= -40 && exponent <= 40);
  let scale = bitcast<f32>(u32(127 - shift) << 23u);
  forest[forestOffset] = 0u;
  forest[forestOffset + 1u] = invalidCount;
  forest[forestOffset + 2u] = select(0u, 1u, incomplete);
  forest[forestOffset + 3u] = u32(127 + shift) << 23u;
  forest[forestOffset + 4u] = 0u;
  if (incomplete || invalidCount != 0u) { return; }

  var labels = ${H(e)};
  var unresolvedCount = 0u;
  for (var row = 0u; row < ROWS; row++) {
    for (var neighbor = row + 1u; neighbor < ROWS; neighbor++) {
      let distance = getPairDistance(row, neighbor, scale);
      forest[forestOffset + PAIR_START + row * ROWS + neighbor] = bitcast<u32>(distance.squared);
      unresolvedCount += select(0u, 1u, distance.unresolved);
    }
  }
  forest[forestOffset + 4u] = unresolvedCount;
  if (unresolvedCount != 0u) { return; }
  var edgeCount = 0u;
  for (var mergeIndex = 0u; mergeIndex + 1u < ROWS; mergeIndex++) {
    var bridges: array<u32, ${o}>;
    ${r===`ward`?``:`var linkCosts: array<f32, ${o}>;`}
    ${r===`average`?`var linkCounts: array<u32, ${o}>;`:``}
    // Reset only the cells used by current representatives, with a runtime-bounded loop.
    for (var first = 0u; first < ROWS; first++) {
      if (labels[first] != first) { continue; }
      for (var second = first + 1u; second < ROWS; second++) {
        if (labels[second] != second) { continue; }
        let cell = first * ROWS + second;
        bridges[cell] = MISSING;
        ${r===`ward`?``:`linkCosts[cell] = ${r===`single`?`0x1.fffffep+127f`:`0.0`};`}
        ${r===`average`?`linkCounts[cell] = 0u;`:``}
      }
    }
    for (var left = 0u; left < ROWS; left++) {
      for (var right = left + 1u; right < ROWS; right++) {
        let first = min(labels[left], labels[right]);
        let second = max(labels[left], labels[right]);
        if (first == second) { continue; }
        let cell = first * ROWS + second;
        let pair = left * ROWS + right;
        let squared = forest[forestOffset + PAIR_START + pair];
        let linked = ((adjacency[left] >> right) & 1u) != 0u;
        if (linked) {
          let previous = bridges[cell];
          if (previous == MISSING) {
            bridges[cell] = pair;
          } else if (squared ${l} forest[forestOffset + PAIR_START + previous]) {
            bridges[cell] = pair;
          }
        }
        ${r===`ward`?``:`
        if (${i===`first-order`?`linked`:`true`}) {
          let distance = ${r===`average`?`sqrt(bitcast<f32>(squared))`:`bitcast<f32>(squared)`};
          ${c}
          ${r===`average`?`linkCounts[cell]++;`:``}
        }`}
      }
    }
    ${r===`ward`?`
    var sizes: array<u32, ${e}>;
    var meanOffsets: array<f32, ${e*t}>;
    for (var row = 0u; row < ROWS; row++) {
      let representative = labels[row];
      sizes[representative]++;
      for (var column = 0u; column < COLUMNS; column++) {
        meanOffsets[representative * COLUMNS + column] +=
          readScaledValue(row, column, scale) - readScaledValue(representative, column, scale);
      }
    }
    for (var row = 0u; row < ROWS; row++) {
      if (sizes[row] == 0u) { continue; }
      for (var column = 0u; column < COLUMNS; column++) {
        meanOffsets[row * COLUMNS + column] /= f32(sizes[row]);
      }
    }`:``}
    var bestCost = 0.0;
    var bestBridge = MISSING;
    var bestFirst = MISSING;
    var bestSecond = MISSING;
    for (var first = 0u; first < ROWS; first++) {
      if (labels[first] != first) { continue; }
      for (var second = first + 1u; second < ROWS; second++) {
        if (labels[second] != second) { continue; }
        let cell = first * ROWS + second;
        if (bridges[cell] == MISSING) { continue; }
        ${r===`ward`?`
    var squaredDifference = 0.0;
    for (var column = 0u; column < COLUMNS; column++) {
      let difference = readScaledValue(first, column, scale) - readScaledValue(second, column, scale)
        + (meanOffsets[first * COLUMNS + column] - meanOffsets[second * COLUMNS + column]);
      squaredDifference += difference * difference;
    }
    let cost = squaredDifference * f32(sizes[first] * sizes[second])
      / f32(sizes[first] + sizes[second]);`:`let cost = ${r===`average`?`linkCosts[cell] / f32(linkCounts[cell])`:`linkCosts[cell]`};`}
        if (bestBridge == MISSING || cost < bestCost) {
          bestCost = cost;
          bestBridge = bridges[cell];
          bestFirst = first;
          bestSecond = second;
        }
      }
    }
    if (bestBridge == MISSING) { break; }
    forest[forestOffset + EDGE_START + 2u * edgeCount] = bestBridge / ROWS;
    forest[forestOffset + EDGE_START + 2u * edgeCount + 1u] = bestBridge % ROWS;
    edgeCount++;
    for (var row = 0u; row < ROWS; row++) {
      if (labels[row] == bestSecond) { labels[row] = bestFirst; }
    }
  }
  forest[forestOffset] = edgeCount;`}}function te(e){return`
const ROWS: u32 = ${e}u;
const EDGE_START: u32 = 5u;
const PAIR_START: u32 = ${5+2*(e-1)}u;
const MISSING: u32 = 0xffffffffu;
fn getCutLabels(cut: u32) -> array<u32, ${e}> {
  var labels = ${H(e)};
  for (var edge = 0u; edge < forest[forestOffset]; edge++) {
    if ((cut & (1u << edge)) != 0u) { continue; }
    let first = labels[forest[forestOffset + EDGE_START + 2u * edge]];
    let second = labels[forest[forestOffset + EDGE_START + 2u * edge + 1u]];
    let lower = min(first, second);
    let upper = max(first, second);
    for (var row = 0u; row < ROWS; row++) {
      if (labels[row] == upper) { labels[row] = lower; }
    }
  }
  return labels;
}`}var W=e=>`
  candidates[candidatesOffset + index] = MISSING;
  if (forest[forestOffset + 1u] != 0u || forest[forestOffset + 2u] != 0u
      || forest[forestOffset + 4u] != 0u) { return; }
  let edgeCount = forest[forestOffset];
  let regionCount = parameters[parametersOffset];
  let minimumRegionSize = parameters[parametersOffset + 1u];
  if (index >= (1u << edgeCount) || regionCount == 0u || regionCount > ROWS
      || minimumRegionSize == 0u || minimumRegionSize > ROWS / regionCount
      || ROWS - edgeCount + countOneBits(index) != regionCount) { return; }
  var labels = getCutLabels(index);
  // Pairwise squared-distance identity for SSD uses only nonnegative terms and
  // avoids subtracting a squared sum from a sum of squares.
  var sizes: array<u32, ${e}>;
  for (var row = 0u; row < ROWS; row++) { sizes[labels[row]]++; }
  for (var row = 0u; row < ROWS; row++) {
    if (sizes[row] != 0u && sizes[row] < minimumRegionSize) { return; }
  }
  var objective = 0.0;
  for (var left = 0u; left < ROWS; left++) {
    for (var right = left + 1u; right < ROWS; right++) {
      if (labels[left] == labels[right]) {
        let squared = bitcast<f32>(forest[forestOffset + PAIR_START + left * ROWS + right]);
        objective += squared / f32(sizes[labels[left]]);
      }
    }
  }
  candidates[candidatesOffset + index] = bitcast<u32>(objective);`,G=4,K=256,q=class{id;props;estimatedCommandNodeCount;rowCount;useScalableFirstOrder;constructor(t){let r=D(t,[`id`,`weights`,`values`,`columnCount`,`standardize`,`linkage`,`constraint`,`parameters`,`output`]),i=D(r.output,[`labels`,`regionCount`,`objective`,`status`]),a=r.id??`GPURedcapSSDRegions`,s=Object.freeze({...r,weights:O(r.weights),output:Object.freeze({...i,status:i.status?o(a,i.status,[`complete`,`inputIncomplete`,`invalidCount`,`unresolvedCount`]):void 0})});this.id=a,this.props=s,e(a,!(`chunks`in s.weights),`weights must be a single packed CSR`),this.rowCount=w(a,s.weights),T(a,s.weights),this.useScalableFirstOrder=this.rowCount>16&&s.linkage===`single`&&s.constraint===`first-order`,d(a,`weights row count`,this.rowCount,1,this.useScalableFirstOrder?n:16),this.useScalableFirstOrder&&d(a,`weights.neighbors length`,s.weights.neighbors.length,1,I);let l=s.columnCount??1;d(a,`columnCount`,l,1,32),e(a,s.linkage===void 0||[`single`,`average`,`complete`,`ward`].includes(s.linkage),`linkage must be 'single', 'average', 'complete' or 'ward'`),e(a,s.constraint===void 0||[`first-order`,`full-order`].includes(s.constraint),`constraint must be 'first-order' or 'full-order'`),e(a,s.linkage!==`ward`||s.constraint!==`first-order`,`constraint must be 'full-order' for linkage 'ward'`),f(s.values,[`float32`],`${a} values`),u(a,`values`,s.values,this.rowCount*l),f(s.parameters,[`uint32`],`${a} parameters`),u(a,`parameters`,s.parameters,2),f(i.labels,[`uint32`],`${a} output.labels`),u(a,`output.labels`,i.labels,this.rowCount);let g=this.getOutputViews();for(let[e,t]of Object.entries(g))t&&e!==`output.labels`&&(f(t,[e===`output.objective`?`float32`:`uint32`],`${a} ${e}`),u(a,e,t,1));if(c(a,g,{separateDispatches:!0}),h(a,g,[s.values,s.parameters,...p(s.weights)]),this.useScalableFirstOrder){this.estimatedCommandNodeCount=L,m(a,this.estimatedCommandNodeCount);return}let _=Math.max(1,Math.ceil((this.rowCount-1)/Math.log2(K))),v=Object.values(g).filter(Boolean).length-1;this.estimatedCommandNodeCount=G+Number(s.standardize!==!1)+2*(_+1)+v,m(a,this.estimatedCommandNodeCount)}getOutputViews(){let{output:e}=this.props;return{"output.labels":e.labels,"output.regionCount":e.regionCount,"output.objective":e.objective,"output.status.complete":e.status?.complete,"output.status.inputIncomplete":e.status?.inputIncomplete,"output.status.invalidCount":e.status?.invalidCount,"output.status.unresolvedCount":e.status?.unresolvedCount}}getCommandNodes(e){let{id:n,props:r,rowCount:i}=this;if(this.useScalableFirstOrder)return l(n,e,[...p(r.weights),r.values,r.parameters,...Object.values(this.getOutputViews())]),B(e,n,r,i);let{weights:o,output:c,columnCount:u=1,linkage:d=`average`,constraint:f=`full-order`}=r,m=C(o,n),h=[...m.loss.map(e=>({view:e,comparison:`!=`})),...m.complete.map(e=>({view:e,comparison:`==`}))],_=5+2*(i-1)+i**2,b=2**(i-1);ee(e,n,r,{forest:4*_,candidates:4*b,"standardized values":4*i*u}),l(n,e,[...p(o),r.values,r.parameters,...Object.values(this.getOutputViews())]);let x=[],S=r.values;r.standardize!==!1&&(S=a(e,`${n}-scaled`,`float32`,i*u),x.push(y(e,{id:`${n}-standardize`,operation:t,values:r.values,scaled:S,rowCount:i,columnCount:u})));let w=a(e,`${n}-forest-data`,`uint32`,_),T=a(e,`${n}-cut-candidates`,`uint32`,b),E=a(e,`${n}-selected-cost`,`uint32`,1),D=a(e,`${n}-selected-mask`,`uint32`,1),O={name:`forest`,view:w,type:`u32`,access:`read`},k={name:`candidates`,view:T,type:`u32`,access:`read_write`},A={name:`selectedCost`,view:E,type:`u32`,access:`read`},j={name:`selectedMask`,view:D,type:`u32`,access:`read`},M=te(i);x.push(g(e,{id:`${n}-agglomerate`,operation:t,variant:`${f}-${d}`,invocationCount:1,bindings:[{...O,access:`read_write`},{name:`values`,view:S,type:`f32`,access:`read`},{name:`offsets`,view:o.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:o.neighbors,type:`u32`,access:`read`},...h.map(({view:e},t)=>({name:`loss${t}`,view:e,type:`u32`,access:`read`}))],...U(i,u,o.neighbors.length,d,f,h.map(({comparison:e},t)=>`|| loss${t}[loss${t}Offset] ${e} 0u`).join(` `))}),g(e,{id:`${n}-evaluate-cuts`,operation:t,variant:`evaluate-cuts`,invocationCount:b,bindings:[O,k,{name:`parameters`,view:r.parameters,type:`u32`,access:`read`}],declarations:M,body:W(i)}),...new s({id:`${n}-min-cost`,input:T,output:E,operation:`min`}).getCommandNodes(e),g(e,{id:`${n}-tie-break-cuts`,operation:t,variant:`tie-break-cuts`,invocationCount:b,bindings:[k,A],body:`let score = selectedCost[selectedCostOffset];
  const missing = ${V}u;
  candidates[candidatesOffset + index] = select(missing, index,
    score != missing && candidates[candidatesOffset + index] == score);`}),...new s({id:`${n}-min-mask`,input:T,output:D,operation:`min`}).getCommandNodes(e),g(e,{id:`${n}-labels`,operation:t,variant:`publish-labels`,invocationCount:1,bindings:[O,j,{name:`labels`,view:c.labels,type:`u32`,access:`read_write`}],declarations:M,body:`let chosen = selectedMask[selectedMaskOffset];
  if (chosen == MISSING) {
    for (var row = 0u; row < ROWS; row++) { labels[labelsOffset + row] = MISSING; }
    return;
  }
  var result = getCutLabels(chosen);
  for (var row = 0u; row < ROWS; row++) { labels[labelsOffset + row] = result[row]; }`}));let N=[[`region-count`,c.regionCount,`u32`,`select(0u, ${i}u - forest[forestOffset] + countOneBits(chosen), valid)`],[`objective`,c.objective,`f32`,`select(getNaN(), (bitcast<f32>(selectedCost[selectedCostOffset]) * scale) * scale, valid)`],[`complete`,c.status?.complete,`u32`,`select(0u, 1u, valid)`],[`input-incomplete`,c.status?.inputIncomplete,`u32`,`forest[forestOffset + 2u]`],[`invalid-count`,c.status?.invalidCount,`u32`,`forest[forestOffset + 1u]`],[`unresolved-count`,c.status?.unresolvedCount,`u32`,`forest[forestOffset + 4u]`]];for(let[r,i,a,o]of N)i&&x.push(g(e,{id:`${n}-publish-${r}`,operation:t,variant:`publish-${r}`,invocationCount:1,bindings:[O,j,...r===`objective`?[A]:[],{name:`result`,view:i,type:a,access:`read_write`}],declarations:r===`objective`?v:``,body:`let chosen = selectedMask[selectedMaskOffset];
  let valid = chosen != ${V}u;
  ${r===`objective`?`let scale = bitcast<f32>(forest[forestOffset + 3u]);`:``}
  result[resultOffset] = ${o};`}));return x}},J=[`single`,`average`,`complete`,`ward`],Y=[[1,2],[0,3],[0,3],[1,2]],X=Y.length,Z=P(F,`regionCount`),Q=Z.max-Z.min+1;function $(e){return(e-Z.min+.5)/Q}var ne=j({parameters:F,caption:`Four adjacent areas. Colors show the minimum-SSD cut of the selected linkage tree.`,createInputs:({world:e})=>{let t=[[.24,.73],[.76,.73],[.24,.27],[.76,.27]],n=new Float32Array(X*8),r=new Uint32Array(X*6),i=new Uint32Array(X*2);for(let[a,[o,s]]of t.entries()){let t=(o-.2)*e.width,c=(o+.2)*e.width,l=s-.17,u=s+.17,d=a*4;n.set([t,l,c,l,c,u,t,u],d*2),r.set([d,d+1,d+2,d,d+2,d+3],a*6),i.set([a,a],a*2)}return{attributes:Float32Array.of(0,0,2,0,3.9,0,2,3.1),positions:Float32Array.from(t.flatMap(([t,n])=>[t*e.width,n])),edges:Uint32Array.of(0,1,0,2,1,3,2,3),weights:N(X,e=>Y[e].map(e=>[e,1])),vertices:n,indices:r,owners:i}},build(e,t,n){let i=e.allocate(`parameters`,`uint32`,2),a=e.allocate(`labels`,`uint32`,X),o=e.allocate(`objective`,`float32`,1);return e.graph.add(new q({weights:M(e,t.weights),values:e.upload(`attributes`,`float32`,t.attributes).view,columnCount:2,standardize:!1,linkage:J[n.linkage],parameters:i.view,output:{labels:a.view,objective:o.view}})),{outputs:{labels:a,objective:o,positions:e.upload(`positions`,`float32x2`,t.positions),edges:e.upload(`adjacency`,`uint32x2`,t.edges),vertices:e.upload(`area-vertices`,`float32x2`,t.vertices),indices:e.upload(`area-indices`,`uint32`,t.indices),owners:e.upload(`area-owners`,`uint32`,t.owners)},update:e=>i.write(r({regionCount:e.regionCount}))}},rebuildOn:[`linkage`],buildCache:4,interaction:{kind:`level`,hint:`cut the tree`,rest:[$(Z.default),.5],resolve(e,{outputs:t,peek:n,world:r}){let i=Math.min(Z.max,Z.min+Math.floor(e.unitX*Q));return{values:{regionCount:i},glyphs:[{shape:`dot`,at:[$(i)*r.width,.055]}],readout:`regionCount ${i} · SSD ${n(t.objective)?.[0]?.toFixed(2)??`…`}`}}},draw:({outputs:e})=>[{layer:`segments`,context:!0,nodes:e.positions,edges:e.edges},{layer:`polygons`,positions:e.vertices,indices:e.indices,owners:e.owners,values:e.labels,triangleCount:e.owners.length,range:[0,X-1]}]});export{ne as default};