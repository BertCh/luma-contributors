import{n as e,r as t,t as n}from"./counted-cell-source-BbJPxKvA.js";import{t as r}from"./cell-construction-snapshot-BWI0c0_F.js";import{d as i,v as a}from"./construction-snapshot-DoJVhTks.js";import{t as o}from"./gpu-scan-DYqXBYCv.js";import{t as s}from"./dggs-DHUGOOTR.js";import{n as c}from"./binary-search-wgsl-KqEjkes6.js";import{r as l,s as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as d,_ as f,j as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as h,i as g,n as _,r as v}from"./cell-dispatch-validation--MeYF3T2.js";import{n as y,r as b}from"./gpu-cell-geometry-JGsTKtPP.js";import{t as x}from"./s2-neighbor-wgsl-C-uO8POq.js";import{r as S}from"./s2-hilbert-tables-D0rMRerU.js";import{t as C}from"./h3-neighbor-wgsl-DdYw-iG5.js";import{i as w}from"./cell-topology-wgsl-BI5tZ44r.js";import{r as T}from"./spatial-context-DmS4L1rK.js";import{i as E,t as D}from"./gpu-segment-ring-assembly-BxzljRMn.js";var O=`GPUCellSetOutline`,k=c(`cells`,`OutlineCells`),A=4294967295,j={h3:10,quadbin:4,s2:4},M=class{id;props;edgeSlots;edgeModel;outputSpatialContext;interiorSide;ringAssembly;constructor(n){let i=r(n,[`id`,`family`,`cells`,`count`,`source`,`groups`,[`output`,[`rows`,`cells`,`edgeIndices`,`endpoints`,`groups`,[`status`,[`count`,`requiredCount`,`overflow`,`candidateOverflow`]]]],[`rings`,[`vertexTolerance`,`normalizeWinding`,[`output`,[`positions`,`ringOffsets`,`ringAreas`,`ringIsHole`,`ringShells`,`ringGroups`,`segmentRings`,`segmentVertices`,`segmentFlags`,[`polygons`,[`kind`,`positions`,`ringOffsets`,`polygonOffsets`,`featureOffsets`,`shellGroups`]],[`status`,[`count`,`requiredCount`,`overflow`,`openSegmentCount`,`touchingSegmentCount`,`candidateOverflow`,`complete`,`polygonCount`]]]]]]]),o=e(i.id??`cell-set-outline`,i);this.id=o.id??`cell-set-outline`;let s=this.id;if(![`h3`,`quadbin`,`s2`].includes(o.family))throw Error(`${s} family must be 'h3', 'quadbin' or 's2'`);this.edgeSlots=j[o.family],this.edgeModel=o.family===`quadbin`?`linear`:`great-circle`,this.outputSpatialContext={...T,edgeModel:this.edgeModel},this.interiorSide=o.family===`h3`?`left`:`right`;let{output:c}=o;p(o.cells,[`uint32x2`],`${s} cells`);let l=o.cells.length;if(l<1)throw Error(`${s} needs at least one cell row`);f(s,`cells.length times edgeSlots times endpoint components`,l*this.edgeSlots*4,1,A);for(let[e,t]of[[`count`,o.count],[`source.status.overflow`,o.source?.status.overflow],[`source.status.candidateOverflow`,o.source?.status.candidateOverflow],[`source.status.complete`,o.source?.status.complete],[`output.status.candidateOverflow`,c.status.candidateOverflow],[`output.status.count`,c.status.count],[`output.status.overflow`,c.status.overflow],[`output.status.requiredCount`,c.status.requiredCount]])if(t&&(a(t,`${s} ${e}`),t.length<1))throw Error(`${s} ${e} must contain one uint32 row`);if(o.groups&&(a(o.groups,`${s} groups`),o.groups.length!==l))throw Error(`${s} groups length must equal the cell row count`);a(c.rows,`${s} output.rows`);let u=c.rows.length;if(u<1)throw Error(`${s} output capacity must be at least 1`);p(c.cells,[`uint32x2`],`${s} output.cells`),a(c.edgeIndices,`${s} output.edgeIndices`),p(c.endpoints,[`float32x4`],`${s} output.endpoints`),f(s,`output capacity times endpoint components`,u*4,1,A);for(let[e,t]of[[`cells`,c.cells.length],[`edgeIndices`,c.edgeIndices.length],[`endpoints`,c.endpoints.length]])if(t!==u)throw Error(`${s} output.${e} must have the same length as output.rows`);if(c.groups){if(!o.groups)throw Error(`${s} output.groups needs the groups input`);if(a(c.groups,`${s} output.groups`),c.groups.length!==u)throw Error(`${s} output.groups must have the same length as output.rows`)}g(s,{..._(c),..._(o.rings?.output??{},`rings`)},[{rows:c.rows,cells:c.cells,edgeIndices:c.edgeIndices,endpoints:c.endpoints},{count:c.status.count,overflow:c.status.overflow,requiredCount:c.status.requiredCount},{candidateOverflow:c.status.candidateOverflow}]),h(s,{rows:c.rows},{groups:c.groups}),t(s,o.source,c.status),m(s,N(c),[o.cells,o.count,o.source?.status.overflow,o.source?.status.candidateOverflow,o.source?.status.complete,o.groups]),this.ringAssembly=o.rings?new D({id:`${s}-rings`,endpoints:c.endpoints,count:c.status.count,groups:c.groups,vertexTolerance:o.rings.vertexTolerance??5e-5,normalizeWinding:o.rings.normalizeWinding,interiorSide:this.interiorSide,spatialContext:this.outputSpatialContext,output:o.rings.output}):void 0,this.props=Object.freeze({...o,rings:o.rings&&Object.freeze({...o.rings,output:this.ringAssembly.props.output})})}getCommandNodes(e){let{id:t,props:r,edgeSlots:a}=this,{output:c,family:f}=r,p=[[`candidate endpoint scratch`,r.cells.length*a*16],[`outline scan scratch`,r.cells.length*4],[`outline total scratch`,4]],m=r.rings?.output;if(m){let e=m.ringOffsets.length-1;p.push([`ring input count`,4],[`ring input completeness`,4],[`ring segment sort scratch`,2**Math.ceil(Math.log2(c.rows.length))*4],[`ring counter scratch`,24],[`ring statistics scratch`,e*4])}v(e,t,{cells:r.cells,count:r.count,sourceOverflow:r.source?.status.overflow,sourceCandidateOverflow:r.source?.status.candidateOverflow,sourceComplete:r.source?.status.complete,groups:r.groups,..._(c,`output`),..._(r.rings?.output??{},`rings`)},p),(m?.ringShells||m?.polygons)&&E(e.device,t,c.endpoints.length,m.ringOffsets.length-1,m.positions.length,{records:`ring shell records`,bounds:`ring bounds`,hierarchy:`ring shell BVH`}),d(t,e,[r.cells,r.count,r.source?.status.overflow,r.source?.status.candidateOverflow,r.source?.status.complete,r.groups,...N(c)]);let h=r.cells.length,g=h*a,T=c.rows.length,A=i(e,`${t}-masks`,`uint32`,h),j=i(e,`${t}-flags`,`uint32`,h),M=i(e,`${t}-accepted`,`uint32`,h),R=i(e,`${t}-candidate-endpoints`,`float32x4`,g),z=i(e,`${t}-total`,`uint32`,1),B=[{name:`cells`,view:r.cells,type:`u32`,access:`read`}];r.count&&B.push({name:`rowCount`,view:r.count,type:`u32`,access:`read`}),r.groups&&B.push({name:`groups`,view:r.groups,type:`u32`,access:`read`}),B.push({name:`masks`,view:A,type:`u32`,access:`read_write`},{name:`flags`,view:j,type:`u32`,access:`read_write`},{name:`candidateEndpoints`,view:R,type:`f32`,access:`read_write`});let V=f===`h3`,H=u(e,{id:`${t}-classify`,operation:O,variant:f,bindings:B,invocationCount:h,modules:[k],declarations:`const ROWS: u32 = ${h}u;
const EDGE_SLOTS: u32 = ${a}u;
const CELL_TOPOLOGY_K: u32 = 0u;
const CELL_TOPOLOGY_CAPACITY: u32 = 1u;
${s.source}
${S}
${V?C:``}
${V?b:``}
${w}
${P.replace(`GROUP_TEST`,r.groups?`return groups[groupsOffset + neighborRow] == groups[groupsOffset + row];`:`return true;`)}
${V?F:f===`s2`?`${y}\n${x}\n${L}`:I}`,body:`let validRows = ${r.count?`min(rowCount[rowCountOffset], ROWS)`:`ROWS`};
  masks[masksOffset + index] = 0u;
  if (index < validRows) {
    outlineClassifyRow(index, validRows);
  }
  flags[flagsOffset + index] = countOneBits(masks[masksOffset + index]);`}),U=[{name:`accepted`,view:M,type:`u32`,access:`read`},{name:`masks`,view:A,type:`u32`,access:`read`},{name:`candidateEndpoints`,view:R,type:`f32`,access:`read`},{name:`cells`,view:r.cells,type:`u32`,access:`read`},{name:`outRows`,view:c.rows,type:`u32`,access:`read_write`},{name:`outCells`,view:c.cells,type:`u32`,access:`read_write`},{name:`outEdges`,view:c.edgeIndices,type:`u32`,access:`read_write`},{name:`outEndpoints`,view:c.endpoints,type:`f32`,access:`read_write`}],W=u(e,{id:`${t}-write`,operation:O,variant:`write`,bindings:U,invocationCount:h,declarations:`const EDGE_SLOTS: u32 = ${a}u;
const OUTPUT_CAPACITY: u32 = ${T}u;`,body:`let mask = masks[masksOffset + index];
  if (mask == 0u) { return; }
  var outputSlot = 0u;
  if (index > 0u) { outputSlot = accepted[acceptedOffset + index - 1u]; }
  for (var edge = 0u; edge < EDGE_SLOTS; edge++) {
    if ((mask & (1u << edge)) == 0u) { continue; }
    if (outputSlot < OUTPUT_CAPACITY) {
      let candidate = index * EDGE_SLOTS + edge;
      outRows[outRowsOffset + outputSlot] = index;
      outEdges[outEdgesOffset + outputSlot] = edge;
      outCells[outCellsOffset + 2u * outputSlot] = cells[cellsOffset + 2u * index];
      outCells[outCellsOffset + 2u * outputSlot + 1u] = cells[cellsOffset + 2u * index + 1u];
      for (var component = 0u; component < 4u; component++) {
        outEndpoints[outEndpointsOffset + 4u * outputSlot + component] =
          candidateEndpoints[candidateEndpointsOffset + 4u * candidate + component];
      }
    }
    outputSlot++;
  }`}),G=c.groups&&r.groups?u(e,{id:`${t}-write-groups`,operation:O,variant:`write-groups`,bindings:[{name:`accepted`,view:M,type:`u32`,access:`read`},{name:`masks`,view:A,type:`u32`,access:`read`},{name:`groups`,view:r.groups,type:`u32`,access:`read`},{name:`outGroups`,view:c.groups,type:`u32`,access:`read_write`}],invocationCount:h,declarations:`const OUTPUT_CAPACITY: u32 = ${T}u;`,body:`let keptCount = countOneBits(masks[masksOffset + index]);
  if (keptCount == 0u) { return; }
  var outputSlot = 0u;
  if (index > 0u) { outputSlot = accepted[acceptedOffset + index - 1u]; }
  let group = groups[groupsOffset + index];
  for (var kept = 0u; kept < keptCount; kept++) {
    if (outputSlot + kept < OUTPUT_CAPACITY) {
      outGroups[outGroupsOffset + outputSlot + kept] = group;
    }
  }`}):null,K=u(e,{id:`${t}-total`,operation:O,variant:`total`,bindings:[{name:`accepted`,view:M,type:`u32`,access:`read`},{name:`total`,view:z,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`const ROW_COUNT: u32 = ${h}u;`,body:`total[totalOffset] = accepted[acceptedOffset + ROW_COUNT - 1u];`}),q=[];if(this.ringAssembly){let n=i(e,`${t}-rings-input-count`,`uint32`,1),a=i(e,`${t}-rings-input-loss`,`uint32`,1);q=[u(e,{id:`${t}-rings-capture-loss`,operation:O,variant:`rings-capture-loss`,bindings:[{name:`overflow`,view:c.status.overflow,type:`u32`,access:`read`},...r.source?.status.complete?[{name:`sourceComplete`,view:r.source.status.complete,type:`u32`,access:`read`}]:[],...r.source?[{name:`sourceOverflow`,view:r.source.status.overflow,type:`u32`,access:`read`},...r.source.status.candidateOverflow?[{name:`sourceCandidate`,view:r.source.status.candidateOverflow,type:`u32`,access:`read`}]:[]]:[],{name:`ringInputLoss`,view:a,type:`u32`,access:`read_write`}],invocationCount:1,body:`ringInputLoss[ringInputLossOffset] = select(0u, 1u, overflow[overflowOffset] != 0u${r.source?` || sourceOverflow[sourceOverflowOffset] != 0u`:``}${r.source?.status.candidateOverflow?` || sourceCandidate[sourceCandidateOffset] != 0u`:``}${r.source?.status.complete?` || sourceComplete[sourceCompleteOffset] == 0u`:``});`}),u(e,{id:`${t}-rings-prepare-count`,operation:O,variant:`rings-prepare-count`,bindings:[{name:`count`,view:c.status.count,type:`u32`,access:`read`},{name:`overflow`,view:a,type:`u32`,access:`read`},{name:`ringInputCount`,view:n,type:`u32`,access:`read_write`}],invocationCount:1,body:`ringInputCount[ringInputCountOffset] = select(count[countOffset], 0u, overflow[overflowOffset] != 0u);`}),...new D({...this.ringAssembly.props,count:n,segmentStatus:{count:n,overflow:a}}).getCommandNodes(e)]}return[H,...new o({id:`${t}-scan`,input:j,output:M,mode:`inclusive`}).getCommandNodes(e),W,...G?[G]:[],K,l(e,{id:`${t}-publish`,operation:O,requiredCount:z,output:{ids:c.rows,status:{count:c.status.count,overflow:c.status.overflow,requiredCount:c.status.requiredCount}}}),...n(e,t,O,r.source,c.status),...q]}};function N(e){return[e.rows,e.cells,e.edgeIndices,e.endpoints,e.groups,e.status.count,e.status.overflow,e.status.requiredCount,e.status.candidateOverflow]}var P=`
const OUTLINE_NO_ROW: u32 = 0xffffffffu;

fn outlineGetKey(row: u32) -> vec2u {
  return vec2u(cells[cellsOffset + 2u * row + 1u], cells[cellsOffset + 2u * row]);
}

/** Row of \`key\` in the sorted set, or OUTLINE_NO_ROW. */
fn outlineFindRow(key: vec2u, validRows: u32) -> u32 {
  if (key.x == 0u && key.y == 0u) {
    return OUTLINE_NO_ROW;
  }
  let low = lowerBoundOutlineCells(0u, validRows, key);
  if (low < validRows && all(outlineGetKey(low) == key)) {
    return low;
  }
  return OUTLINE_NO_ROW;
}

/** Whether the neighbor key is in the set with the same group as \`row\`. */
fn outlineHasSameSideNeighbor(row: u32, neighbor: vec2u, validRows: u32) -> bool {
  let neighborRow = outlineFindRow(neighbor, validRows);
  if (neighborRow == OUTLINE_NO_ROW) {
    return false;
  }
  GROUP_TEST
}

fn outlineEmit(row: u32, edge: u32, a: vec2f, b: vec2f) {
  let slot = row * EDGE_SLOTS + edge;
  masks[masksOffset + row] = masks[masksOffset + row] | (1u << edge);
  candidateEndpoints[candidateEndpointsOffset + 4u * slot] = a.x;
  candidateEndpoints[candidateEndpointsOffset + 4u * slot + 1u] = a.y;
  candidateEndpoints[candidateEndpointsOffset + 4u * slot + 2u] = b.x;
  candidateEndpoints[candidateEndpointsOffset + 4u * slot + 3u] = b.y;
}
`,F=`
/** Unit vector of a (longitude, latitude) point in degrees. */
fn outlineGetUnitVector(point: vec2f) -> vec3f {
  let longitude = radians(point.x);
  let latitude = radians(point.y);
  let cosineLatitude = cos(latitude);
  return vec3f(cosineLatitude * cos(longitude), cosineLatitude * sin(longitude), sin(latitude));
}

fn outlineClassifyRow(row: u32, validRows: u32) {
  let key = outlineGetKey(row);
  if (!dggs_h3_is_valid_cell_id(key)) {
    return;
  }
  let boundary = cellIndexH3GetBoundary(key);
  var neighbors: array<vec2u, 6>;
  var centers: array<vec3f, 6>;
  for (var direction = 1u; direction <= 6u; direction++) {
    let neighbor = cellTopologyH3Neighbor(key, direction);
    neighbors[direction - 1u] = neighbor;
    if (neighbor.x != 0u || neighbor.y != 0u) {
      centers[direction - 1u] = outlineGetUnitVector(dggs_h3_get_center_lnglat(neighbor));
    }
  }
  for (var edge = 0u; edge < boundary.count; edge++) {
    let a = boundary.points[edge];
    let b = boundary.points[select(edge + 1u, 0u, edge + 1u == boundary.count)];
    // The neighbor across the edge is the one whose center is nearest the edge midpoint on the
    // sphere. Compare squared chord lengths between unit vectors: unlike planar longitude/latitude
    // distances they hold near the poles and on coarse cells, and unlike a dot product (1 - 1e-9
    // at resolution 8) the f32 differences keep their precision on fine cells.
    let midpoint = normalize(outlineGetUnitVector(a) + outlineGetUnitVector(b));
    var best = 1e30;
    var bestNeighbor = vec2u(0u);
    for (var slot = 0u; slot < 6u; slot++) {
      if (neighbors[slot].x == 0u && neighbors[slot].y == 0u) {
        continue;
      }
      let delta = centers[slot] - midpoint;
      let distance = dot(delta, delta);
      if (distance < best) {
        best = distance;
        bestNeighbor = neighbors[slot];
      }
    }
    if (!outlineHasSameSideNeighbor(row, bestNeighbor, validRows)) {
      outlineEmit(row, edge, a, b);
    }
  }
}
`,I=`
fn outlineTileLatitude(row: u32, tileScale: f32) -> f32 {
  return dggs_web_mercator_tile_y_to_latitude(f32(row), tileScale);
}

fn outlineClassifyRow(row: u32, validRows: u32) {
  let key = outlineGetKey(row);
  if (!cellIsValidQuadbin(key)) {
    return;
  }
  let z = (key.x >> 20u) & 0x1fu;
  let tile = cellTopologyQuadbinGetTile(key);
  let tileCount = i32(1u << z);
  let tileScale = f32(1u << z);
  let west = f32(tile.x) / tileScale * 360.0 - 180.0;
  let east = f32(tile.x + 1u) / tileScale * 360.0 - 180.0;
  let north = outlineTileLatitude(tile.y, tileScale);
  let south = outlineTileLatitude(tile.y + 1u, tileScale);
  // Vertices NW, NE, SE, SW; edge e runs vertex e to vertex e + 1. Neighbors: N, E, S, W.
  var corners = array<vec2f, 4>(
    vec2f(west, north), vec2f(east, north), vec2f(east, south), vec2f(west, south)
  );
  var offsets = array<vec2i, 4>(vec2i(0, -1), vec2i(1, 0), vec2i(0, 1), vec2i(-1, 0));
  for (var edge = 0u; edge < 4u; edge++) {
    let neighborTile = vec2i(tile) + offsets[edge];
    var neighbor = vec2u(0u);
    if (neighborTile.y >= 0 && neighborTile.y < tileCount) {
      let x = u32(((neighborTile.x % tileCount) + tileCount) % tileCount);
      neighbor = cellTopologyQuadbinGetKey(x, u32(neighborTile.y), z);
    }
    if (!outlineHasSameSideNeighbor(row, neighbor, validRows)) {
      outlineEmit(row, edge, corners[edge], corners[(edge + 1u) % 4u]);
    }
  }
}
`,L=`
fn outlineClassifyRow(row: u32, validRows: u32) {
  let key = outlineGetKey(row);
  if (!dggs_s2_is_valid_cell_id(key)) { return; }
  // Match GPUCellGeometry's clockwise (00, 01, 11, 10) corner order.
  let neighborSlots = array<u32, 4>(0u, 3u, 1u, 2u);
  for (var edge = 0u; edge < 4u; edge++) {
    let neighbor = s2Neighbor(key, neighborSlots[edge]);
    if (!outlineHasSameSideNeighbor(row, neighbor, validRows)) {
      outlineEmit(row, edge, geometryGetVertex(key, edge), geometryGetVertex(key, (edge + 1u) % 4u));
    }
  }
}
`;export{M as t};