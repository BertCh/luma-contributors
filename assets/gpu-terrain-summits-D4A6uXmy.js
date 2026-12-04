import{n as e,r as t}from"./terrain-binding-preflight-BtK0W7sy.js";import{d as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-compaction-By9Qv3eQ.js";import{i,n as a,r as o}from"./gpu-raster-extrema-pyramid-CFppLtRK.js";import{r as s,s as c,t as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as u,O as d,j as f,y as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as m}from"./raster-grid-metadata-DO6MhI3g.js";import{a as h,f as g,r as _,u as v}from"./raster-grid-004g_EJ0.js";import{d as y,f as b,i as x,l as S,m as C,n as w,p as T,r as E,v as D}from"./raster-band-utils-CSuUYOxG.js";import{a as O,i as k,n as A,o as j,r as M,t as N}from"./terrain-features-utils-DHZL_bKw.js";var P={cellSizeIndex:2,northEdgeIndex:4};function F(e,t,n=new Float32Array(8)){let r=`getGPUTerrainSummitsParameterValues`;return S(r,n,8),j(r,`radius`,e.radius,0,!0),j(r,`minimumDrop`,e.minimumDrop??0,0),k(r,_(t).cellSize),C(`getGPUTerrainSummitsParameterValues`,t),n[0]=e.radius,n[1]=e.minimumDrop??0,n[6]=0,n[7]=0,g(n,t,P),n}var I=class{id;props;pyramidLayout;constructor(e){this.id=e.id??`terrain-summits`,this.props=e;let{id:t}=this,{output:n}=e,r=n.status?.radiusClamped,i=m(t,e.grid);if(v(t,e.cellSizeMode??`uniform`),T(t,e.grid,e.cellSizeMode),C(t,e.grid),O(t,e.maximumRadiusPixels),e.incompleteNeighborhood!==void 0&&e.incompleteNeighborhood!==`reject`&&e.incompleteNeighborhood!==`ignore`)throw Error(`${t} incompleteNeighborhood must be 'reject' or 'ignore'`);if(!n.summitMask&&!n.drop&&!n.summits)throw Error(`${t} requires at least one output`);if(D(t,e.parameters,8),e.pyramid){if(e.incompleteNeighborhood===void 0||e.incompleteNeighborhood===`reject`)throw Error(`${t} pyramid requires incompleteNeighborhood 'ignore'`);this.pyramidLayout=z(t,e.pyramid,e.grid)}else this.pyramidLayout=o(e.grid,{firstBlockSize:L,footprint:`cell`});if(n.summitMask&&(f(n.summitMask,[`uint32`],`${t} output.summitMask`),n.summitMask.length!==i))throw Error(`${t} output.summitMask must contain one value per pixel`);if(n.drop&&(f(n.drop,[`float32`],`${t} output.drop`),n.drop.length!==i))throw Error(`${t} output.drop must contain one value per pixel`);if(n.summits&&p(t,n.summits),n.summitDrop){if(!n.summits)throw Error(`${t} output.summitDrop requires output.summits`);if(f(n.summitDrop,[`float32`],`${t} output.summitDrop`),n.summitDrop.length<n.summits.ids.length)throw Error(`${t} output.summitDrop must contain at least summits.ids.length rows`)}if(r&&(f(r,[`uint32`],`${t} output.status.radiusClamped`),r.length<1))throw Error(`${t} output.status.radiusClamped must contain one row`);b(t,[n.summitMask,n.drop,r,n.summitDrop,n.summits?.ids,n.summits?.status.count,n.summits?.status.overflow,n.summits?.status.requiredCount],[...E(e.elevation),e.parameters,...e.pyramid?[e.pyramid.combined]:[]])}getCommandNodes(i){t(i,this.id,this.props,{"canonical elevation":4*this.props.grid.width*this.props.grid.height,"pyramid fused parameters":e(this.props.pyramid?void 0:this.pyramidLayout),"maximum pyramid":this.props.pyramid?0:4*this.pyramidLayout.length});let{id:o,props:d}=this,{width:f,height:p}=d.grid,m=d.output.summits,h=d.output.status?.radiusClamped;y(o,i,d.elevation,[]),u(o,i,[d.parameters,d.pyramid?.combined,d.output.summitMask,d.output.drop,h,d.output.summitDrop,m?.ids,m?.status.count,m?.status.overflow,m?.status.requiredCount]);let g=f*p,_=d.cellSizeMode??`uniform`,v=O(o,d.maximumRadiusPixels),b=x(i,o,d.elevation,d.grid,!0),S=[...b.nodes],C=b.band.validity,w=d.output.summitMask??(m?n(i,`${o}-summit-mask`,`uint32`,g):void 0),T=d.output.drop??(d.output.summitDrop?n(i,`${o}-drop`,`float32`,g):void 0),{pyramidLayout:E}=this,D=(d.incompleteNeighborhood??`reject`)===`reject`,k;if(d.pyramid)k=d.pyramid.combined;else{k=n(i,`${o}-pyramid-maximum`,`float32`,E.length);let e=b.band.storage.values,t=C;D&&(e=n(i,`${o}-pyramid-values`,`float32`,g),t=n(i,`${o}-pyramid-validity`,`uint32`,g),S.push(c(i,{id:`${o}-pyramid-input`,operation:`GPUTerrainSummits`,variant:`pyramid-input`,bindings:[{name:`sourceValues`,view:b.band.storage.values,type:`f32`,access:`read`},{name:`sourceValidity`,view:C,type:`u32`,access:`read`},{name:`blockValues`,view:e,type:`f32`,access:`read_write`},{name:`blockValidity`,view:t,type:`u32`,access:`read_write`}],invocationCount:g,body:`let isValid = sourceValidity[sourceValidityOffset + index] != 0u;
  blockValues[blockValuesOffset + index] = select(${R}, sourceValues[sourceValuesOffset + index], isValid);
  blockValidity[blockValidityOffset + index] = 1u;`}))),S.push(...a(i,{id:`${o}-pyramid`,layout:E,values:e,validity:t,maximum:k}))}let A=[{name:`elevationValues`,view:b.band.storage.values,type:`f32`,access:`read`},{name:`elevationValidity`,view:C,type:`u32`,access:`read`},{name:`settings`,view:d.parameters,type:`f32`,access:`read`},{name:`pyramid`,view:k,type:`f32`,access:`read`},...w?[{name:`maskValues`,view:w,type:`u32`,access:`read_write`}]:[],...T?[{name:`dropValues`,view:T,type:`f32`,access:`read_write`}]:[],...h?[{name:`overflowValues`,view:h,type:`atomic<u32>`,access:`read_write`}]:[]];if(h&&S.push(l(i,{id:`${o}-overflow-clear`,operation:`GPUTerrainSummits`,view:h,type:`u32`,value:`0u`,componentCount:1})),S.push(c(i,{id:`${o}-summits`,operation:`GPUTerrainSummits`,variant:`disc-${_}-${d.incompleteNeighborhood??`reject`}`,bindings:A,invocationCount:g,declarations:V({width:f,height:p,maximumRadiusPixels:v,cellSizeMode:_,rejectIncomplete:(d.incompleteNeighborhood??`reject`)===`reject`,reportsClamp:!!h,layout:E}),body:`let column = i32(index % WIDTH);
  let row = i32(index / WIDTH);
  summitDrop = getQuietNaN(index);
  let isSummit = evaluateSummit(column, row, index);
  ${w?`maskValues[maskValuesOffset + index] = select(0u, 1u, isSummit);`:``}
  ${T?`dropValues[dropValuesOffset + index] = select(getQuietNaN(index), summitDrop, isSummit);`:``}`})),m&&w){let e=n(i,`${o}-pixel-ids`,`uint32`,g),t=n(i,`${o}-compact-rows`,`uint32`,g),a=n(i,`${o}-summit-total`,`uint32`,1);S.push(c(i,{id:`${o}-pixel-ids`,operation:`GPUTerrainSummits`,variant:`pixel-ids`,bindings:[{name:`pixelIds`,view:e,type:`u32`,access:`read_write`}],invocationCount:g,body:`pixelIds[pixelIdsOffset + index] = index;`}),...new r({id:`${o}-compaction`,input:e,flags:w,output:t,count:a}).getCommandNodes(i),s(i,{id:`${o}-publish`,operation:`GPUTerrainSummits`,requiredCount:a,compactIds:t,output:m})),d.output.summitDrop&&T&&S.push(c(i,{id:`${o}-output-drop`,operation:`GPUTerrainSummits`,variant:`gather-drop`,bindings:[{name:`idsIn`,view:m.ids,type:`u32`,access:`read`},{name:`countIn`,view:m.status.count,type:`u32`,access:`read`},{name:`dropIn`,view:T,type:`f32`,access:`read`},{name:`dropOut`,view:d.output.summitDrop,type:`f32`,access:`read_write`}],invocationCount:m.ids.length,body:`if (index < countIn[countInOffset]) {
    dropOut[dropOutOffset + index] = dropIn[dropInOffset + idsIn[idsInOffset + index]];
  } else {
    dropOut[dropOutOffset + index] = bitcast<f32>(0x7fc00000u | (index & 0u));
  }`}))}return S}},L=2,R=`3.4028234663852886e38`;function z(e,t,n){let{layout:r,combined:i}=t;if(!r||!i)throw Error(`${e} pyramid must provide a layout and a combined view`);if(r.width!==n.width||r.height!==n.height)throw Error(`${e} pyramid covers ${r.width}x${r.height} pixels but the grid is ${n.width}x${n.height}`);if(r.footprint!==`cell`)throw Error(`${e} pyramid must use the 'cell' footprint`);let a=r.levels[r.levels.length-1];if(!a||a.width!==1||a.height!==1)throw Error(`${e} pyramid must reach a single top cell`);if(f(i,[`float32`],`${e} pyramid combined`),i.length!==2*r.length)throw Error(`${e} pyramid combined must contain ${2*r.length} values`);return r}function B(e){return(3*e.levels.length+4)*3*4}function V(e){let{width:t,height:n,maximumRadiusPixels:r,cellSizeMode:a,layout:o}=e,s=3*o.levels.length+4;d(`GPUTerrainSummits`,`pyramid stack bytes plus 256 bytes of private words`,B(o)+256,8191);let c=o.levels.length-1;return`const WIDTH: u32 = ${t}u;
const HEIGHT: u32 = ${n}u;
const MAXIMUM_RADIUS_PIXELS: i32 = ${r};
const REJECT_INCOMPLETE: bool = ${e.rejectIncomplete};
const NO_INDEX: u32 = 0xffffffffu;
const FLOAT_MAXIMUM: f32 = ${R};
const STACK_SIZE: u32 = ${s}u;
${M}
${w}
${h(a,P)}
${A}
${N}
${i(o,`pyramid`)}
var<private> summitDrop: f32;
var<private> stackLevel: array<u32, ${s}>;
var<private> stackColumn: array<u32, ${s}>;
var<private> stackRow: array<u32, ${s}>;
// Whether a pixel of height \`other\` beats the centre: >= where it has the smaller index, else >.
fn beatsCentre(other: f32, ownHeight: f32, hasSmallerIndex: bool) -> bool {
  return select((other > ownHeight), (other >= ownHeight), hasSmallerIndex);
}
// Returns true when no disc pixel of rows [rowLow, rowHigh] beats the centre pixel.
fn isHalfDiscDominated(column: i32, row: i32, rowLow: i32, rowHigh: i32, ownHeight: f32,
    hasSmallerIndex: bool, exact: bool, cell: vec2<f32>, radiusSquared: f32) -> bool {
  if (rowLow > rowHigh) { return true; }
  var depth = 1u;
  stackLevel[0] = ${c}u;
  stackColumn[0] = 0u;
  stackRow[0] = 0u;
  loop {
    if (depth == 0u) { break; }
    depth--;
    let level = stackLevel[depth];
    let cellColumn = i32(stackColumn[depth]);
    let cellRow = i32(stackRow[depth]);
    let blockSize = i32(pyramidLevelBlockSize(level));
    let x0 = cellColumn * blockSize;
    let y0 = cellRow * blockSize;
    let x1 = min(x0 + blockSize, i32(WIDTH)) - 1;
    let y1 = min(y0 + blockSize, i32(HEIGHT)) - 1;
    let ya = max(y0, rowLow);
    let yb = min(y1, rowHigh);
    if (ya > yb) { continue; }
    let dxLow = x0 - column;
    let dxHigh = x1 - column;
    let dyLow = ya - row;
    let dyHigh = yb - row;
    // Block pixel nearest the centre: disjoint from the disc when it is outside.
    var nearX = 0;
    if (dxLow > 0) { nearX = dxLow; } else if (dxHigh < 0) { nearX = dxHigh; }
    var nearY = 0;
    if (dyLow > 0) { nearY = dyLow; } else if (dyHigh < 0) { nearY = dyHigh; }
    if (!isOffsetInDisc(nearX, nearY, cell, radiusSquared)) { continue; }
    let farX = max(abs(dxLow), abs(dxHigh));
    let farY = max(abs(dyLow), abs(dyHigh));
    if (!exact && ya == y0 && yb == y1 && isOffsetInDisc(farX, farY, cell, radiusSquared)) {
      let blockMaximum = pyramid[pyramidOffset + pyramidLevelIndex(level, u32(x0), u32(y0))];
      if (beatsCentre(blockMaximum, ownHeight, hasSmallerIndex)) { return false; }
      continue;
    }
    if (level == 0u) {
      for (var y = ya; y <= yb; y++) {
        for (var x = x0; x <= x1; x++) {
          if (!isOffsetInDisc(x - column, y - row, cell, radiusSquared)) { continue; }
          let pixelIndex = u32(y) * WIDTH + u32(x);
          if (elevationValidity[elevationValidityOffset + pixelIndex] == 0u) {
            if (REJECT_INCOMPLETE) { return false; }
            continue;
          }
          if (beatsCentre(elevationValues[elevationValuesOffset + pixelIndex], ownHeight, hasSmallerIndex)) {
            return false;
          }
        }
      }
      continue;
    }
    let childSize = i32(pyramidLevelBlockSize(level - 1u));
    for (var child = 0; child < 4; child++) {
      let childColumn = 2 * cellColumn + (child & 1);
      let childRow = 2 * cellRow + (child >> 1);
      if (childColumn * childSize >= i32(WIDTH) || childRow * childSize >= i32(HEIGHT)) { continue; }
      stackLevel[depth] = level - 1u;
      stackColumn[depth] = u32(childColumn);
      stackRow[depth] = u32(childRow);
      depth++;
    }
  }
  return true;
}
// Returns whether the pixel is a summit and leaves its drop in summitDrop.
fn evaluateSummit(column: i32, row: i32, index: u32) -> bool {
  let cell = getGroundCellSize(u32(row));
  if (!(isFiniteValue(cell.x) && isFiniteValue(cell.y) && cell.x > 0.0 && cell.y > 0.0)) {
    return false;
  }
  let requested = settings[settingsOffset];
  let minimumDrop = settings[settingsOffset + 1u];
  if (!(isFiniteValue(requested) && requested > 0.0)) { return false; }
  ${e.reportsClamp?`// The clamp depends only on the row's cell size: one pixel per row reports it, so at most
  // HEIGHT invocations touch the flag word instead of every pixel (review C-17).
  if (column == 0 && isRadiusClamped(requested, cell)) { atomicMax(&overflowValues[overflowValuesOffset], 1u); }`:``}
  if (elevationValidity[elevationValidityOffset + index] == 0u) { return false; }
  let radius = getEffectiveRadius(requested, cell);
  let radiusSquared = radius * radius;
  let centre = vec2<f32>(f32(column), f32(row));
  let ownHeight = elevationValues[elevationValuesOffset + index];
  // Cheap rejection first: almost every pixel has a higher disc pixel among its 8 neighbors, so the
  // search below only runs for 3x3 local maxima. Every rejection here would also be reached by
  // the full search (higher pixel, or an incomplete neighborhood under 'reject'), so results match.
  for (var nearY = -1; nearY <= 1; nearY++) {
    for (var nearX = -1; nearX <= 1; nearX++) {
      let nearPixel = vec2<i32>(column + nearX, row + nearY);
      if ((nearX == 0 && nearY == 0) || !isInDisc(nearPixel, centre, cell, radiusSquared)) { continue; }
      if (nearPixel.x < 0 || nearPixel.y < 0 || nearPixel.x >= i32(WIDTH) || nearPixel.y >= i32(HEIGHT)) { continue; }
      let nearIndex = u32(nearPixel.y) * WIDTH + u32(nearPixel.x);
      if (elevationValidity[elevationValidityOffset + nearIndex] == 0u) { continue; }
      let nearHeight = elevationValues[elevationValuesOffset + nearIndex];
      if (nearHeight > ownHeight || (nearHeight == ownHeight && nearIndex < index)) { return false; }
    }
  }
  let ownRowHalfWidth = getDiscRowHalfWidth(0, cell, radiusSquared);
  let columnHalfHeight = getDiscColumnHalfHeight(cell, radiusSquared);
  // The widest row is dy = 0 and the tallest column is dx = 0, so these decide grid containment.
  if (REJECT_INCOMPLETE &&
      (column - ownRowHalfWidth < 0 || column + ownRowHalfWidth >= i32(WIDTH) ||
       row - columnHalfHeight < 0 || row + columnHalfHeight >= i32(HEIGHT))) {
    return false;
  }
  // Heights of FLT_MAX collide with the empty/invalid sentinels of block maxima.
  let exact = abs(ownHeight) >= FLOAT_MAXIMUM;
  // Own row: every |dx| <= ownRowHalfWidth is in the disc.
  for (var offsetX = -ownRowHalfWidth; offsetX <= ownRowHalfWidth; offsetX++) {
    let pixelColumn = column + offsetX;
    if (offsetX == 0 || pixelColumn < 0 || pixelColumn >= i32(WIDTH)) { continue; }
    let neighborIndex = index + u32(offsetX) ;
    if (elevationValidity[elevationValidityOffset + neighborIndex] == 0u) {
      if (REJECT_INCOMPLETE) { return false; }
      continue;
    }
    if (beatsCentre(elevationValues[elevationValuesOffset + neighborIndex], ownHeight, offsetX < 0)) {
      return false;
    }
  }
  let lastRow = i32(HEIGHT) - 1;
  if (!isHalfDiscDominated(column, row, max(row - columnHalfHeight, 0), row - 1, ownHeight, true, exact, cell, radiusSquared) ||
      !isHalfDiscDominated(column, row, row + 1, min(row + columnHalfHeight, lastRow), ownHeight, false, exact, cell, radiusSquared)) {
    return false;
  }
  var ringHeight = 0.0;
  var hasRing = false;
  var previousHalfWidth = -1;
  var currentHalfWidth = getDiscRowHalfWidth(-columnHalfHeight, cell, radiusSquared);
  for (var offsetY = -columnHalfHeight; offsetY <= columnHalfHeight; offsetY++) {
    var nextHalfWidth = -1;
    if (offsetY < columnHalfHeight) { nextHalfWidth = getDiscRowHalfWidth(offsetY + 1, cell, radiusSquared); }
    let pixelRow = row + offsetY;
    if (pixelRow >= 0 && pixelRow <= lastRow) {
      let interiorHalfWidth = min(previousHalfWidth, min(currentHalfWidth, nextHalfWidth));
      // Interior pixels (all eight neighbors in the disc) have |dx| <= interiorHalfWidth - 1.
      let hasInterior = interiorHalfWidth > 0;
      for (var run = 0; run < 2; run++) {
        if (run == 1 && !hasInterior) { break; }
        var runStart = -currentHalfWidth;
        var runEnd = currentHalfWidth;
        if (hasInterior) {
          if (run == 0) { runEnd = -interiorHalfWidth; } else { runStart = interiorHalfWidth; }
        }
        for (var offsetX = runStart; offsetX <= runEnd; offsetX++) {
          let pixelColumn = column + offsetX;
          if ((offsetX == 0 && offsetY == 0) || pixelColumn < 0 || pixelColumn >= i32(WIDTH)) { continue; }
          let neighborIndex = u32(pixelRow) * WIDTH + u32(pixelColumn);
          if (elevationValidity[elevationValidityOffset + neighborIndex] == 0u) { continue; }
          let neighborHeight = elevationValues[elevationValuesOffset + neighborIndex];
          if (!hasRing || neighborHeight > ringHeight) {
            ringHeight = neighborHeight;
            hasRing = true;
          }
        }
      }
    }
    previousHalfWidth = currentHalfWidth;
    currentHalfWidth = nextHalfWidth;
  }
  if (hasRing) {
    let dropValue = ownHeight - ringHeight;
    if (dropValue < minimumDrop) { return false; }
    summitDrop = dropValue;
  } else {
    summitDrop = getInfinity(index);
  }
  return true;
}`}export{F as n,I as t};