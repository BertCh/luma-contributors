import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t,i as n,n as r,r as i}from"./spatial-context-DmS4L1rK.js";import{d as a,n as o,r as s}from"./construction-snapshot-DoJVhTks.js";import{a as c,i as l}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as u,_ as d,j as f,v as p,w as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./gpu-scan-DYqXBYCv.js";import{t as g}from"./binary-search-wgsl-KqEjkes6.js";import{d as _,s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as b}from"./define-run-CmSjKmXo.js";import{o as x}from"./pointer-overlay-BrluZLp7.js";import{l as S,r as C}from"./lines-Dx6x66hs.js";import{bp as w}from"./entry-preview-BpX85BBF.js";var T=`GPUAntimeridianLineCut`,E=`
const STARTS_PIECE: u32 = 1u;
const CROSSES_SEAM: u32 = 2u;
const HAS_EDGE: u32 = 4u;
`,D=`
fn getPosition(row: u32) -> vec2f {
  let word = positionsOffset + 2u * row;
  return vec2f(positions[word], positions[word + 1u]);
}

fn getSeam(longitude: f32) -> f32 {
  return select(-180.0, 180.0, longitude >= 0.0);
}

fn getEndpointLongitude(endpoint: f32, other: f32) -> f32 {
  if (abs(endpoint) != 180.0) { return endpoint; }
  if (abs(other) == 180.0) { return 180.0; }
  if (other == 0.0) { return endpoint; }
  return getSeam(other);
}
`;function O(e,t,n,r,i){let o=n.length,s=r.length-1,c=i.sourceFeatureRows.length,l=i.geometry.positions.length,d=2*o;u(e.device,t,`piece starts`,(d+1)*4,`reduce positions.length`);let f=(n,r)=>a(e,`${t}-${n}`,`uint32`,r),p=f(`invalid`,1),m=f(`piece-counts`,o),b=f(`vertex-counts`,o),x=f(`piece-ranks`,o),S=f(`vertex-ranks`,o),C=f(`edges`,o*2),w=f(`piece-starts`,d+1),O=f(`piece-sources`,d),k=f(`required-pieces`,1),A=f(`summary`,7),j=(n,r,i,a,o)=>v(e,{id:`${t}-${n}`,operation:T,variant:n,bindings:i,invocationCount:r,body:a,declarations:o}),M=_,N=(e,t)=>M(e,t,`read_write`);return[y(e,{id:`${t}-clear-invalid`,operation:T,view:p,type:`u32`,value:`0u`}),j(`validate-input`,Math.max(o,r.length),[{name:`positionWords`,view:n,type:`u32`,access:`read`},M(`lineOffsets`,r),M(`invalid`,p,`atomic`)],`
  var invalidRows = 0u;
  if (index <= ${s}u) {
    let offset = lineOffsets[lineOffsetsOffset + index];
    var previous = 0u;
    if (index > 0u) { previous = lineOffsets[lineOffsetsOffset + index - 1u]; }
    if (offset < previous || offset > ${o}u || (index == 0u && offset != 0u)) {
      invalidRows += 1u;
    }
  }
  if (index < min(${o}u, lineOffsets[lineOffsetsOffset + ${s}u])) {
    // Check stored magnitudes as integers so a subnormal longitude cannot become a zero tie.
    let word = positionWordsOffset + 2u * index;
    let longitude = positionWords[word] & 0x7fffffffu;
    let latitude = positionWords[word + 1u] & 0x7fffffffu;
    if (longitude > bitcast<u32>(180.0) || latitude > bitcast<u32>(90.0) ||
        (longitude != 0u && longitude < 0x00800000u)) {
      invalidRows += 1u;
    }
  }
  if (invalidRows != 0u) { atomicAdd(&invalid[invalidOffset], invalidRows); }`),j(`count`,o,[M(`positions`,n),M(`lineOffsets`,r),M(`invalid`,p),N(`pieceCounts`,m),N(`vertexCounts`,b),N(`edges`,C)],`
  pieceCounts[pieceCountsOffset + index] = 0u;
  vertexCounts[vertexCountsOffset + index] = 0u;
  edges[edgesOffset + 2u * index] = 0u;
  if (invalid[invalidOffset] != 0u || index >= lineOffsets[lineOffsetsOffset + ${s}u]) {
    return;
  }
  let line = upperBoundLineOffsets(0u, ${r.length}u, index) - 1u;
  if (index + 1u >= lineOffsets[lineOffsetsOffset + line + 1u]) { return; }
  let first = getPosition(index);
  let second = getPosition(index + 1u);
  let startLongitude = getEndpointLongitude(first.x, second.x);
  var startsPiece = true;
  if (index > lineOffsets[lineOffsetsOffset + line]) {
    startsPiece = getEndpointLongitude(first.x, getPosition(index - 1u).x) != startLongitude;
  }
  // Test the shorter gap without adding opposite longitudes and rounding to exactly 180.
  // The subtraction is exact whenever the larger magnitude is at least 90 degrees.
  let farther = max(abs(first.x), abs(second.x));
  let nearer = min(abs(first.x), abs(second.x));
  let oppositeSides = (first.x < 0.0) != (second.x < 0.0);
  let crosses = farther < 180.0 && oppositeSides && nearer > 180.0 - farther;
  let startExtra = u32(startsPiece);
  let crossExtra = u32(crosses);
  pieceCounts[pieceCountsOffset + index] = startExtra + crossExtra;
  vertexCounts[vertexCountsOffset + index] = 1u + startExtra + 2u * crossExtra;
  edges[edgesOffset + 2u * index] = HAS_EDGE | (STARTS_PIECE * startExtra) | (CROSSES_SEAM * crossExtra);
  edges[edgesOffset + 2u * index + 1u] = line;`,E+D+g(`lineOffsets`)),...new h({id:`${t}-scan-pieces`,input:m,output:x,mode:`exclusive`}).getCommandNodes(e),...new h({id:`${t}-scan-vertices`,input:b,output:S,mode:`exclusive`}).getCommandNodes(e),j(`piece-starts`,o,[M(`edges`,C),M(`pieceRanks`,x),M(`vertexRanks`,S),M(`pieceCounts`,m),M(`vertexCounts`,b),N(`pieceStarts`,w),N(`pieceSources`,O),N(`requiredPieces`,k)],`
  let flags = edges[edgesOffset + 2u * index];
  let piece = pieceRanks[pieceRanksOffset + index];
  let vertex = vertexRanks[vertexRanksOffset + index];
  let startsPiece = u32((flags & STARTS_PIECE) != 0u);
  if (startsPiece != 0u) {
    pieceStarts[pieceStartsOffset + piece] = vertex;
    pieceSources[pieceSourcesOffset + piece] = edges[edgesOffset + 2u * index + 1u];
  }
  if ((flags & CROSSES_SEAM) != 0u) {
    pieceStarts[pieceStartsOffset + piece + startsPiece] = vertex + startsPiece + 1u;
    pieceSources[pieceSourcesOffset + piece + startsPiece] = edges[edgesOffset + 2u * index + 1u];
  }
  if (index == ${o-1}u) {
    let total = piece + pieceCounts[pieceCountsOffset + index];
    pieceStarts[pieceStartsOffset + total] = vertex + vertexCounts[vertexCountsOffset + index];
    requiredPieces[requiredPiecesOffset] = total;
  }`,E),j(`summarize`,1,[M(`pieceStarts`,w),M(`requiredPieces`,k),M(`invalid`,p),N(`summary`,A)],`
  let needed = requiredPieces[requiredPiecesOffset];
  let fitting = upperBoundPieceStarts(0u, needed + 1u, ${l}u) - 1u;
  let written = min(fitting, ${c}u);
  let invalidCount = invalid[invalidOffset];
  summary[summaryOffset] = written;
  summary[summaryOffset + 1u] = needed;
  summary[summaryOffset + 2u] = pieceStarts[pieceStartsOffset + written];
  summary[summaryOffset + 3u] = pieceStarts[pieceStartsOffset + needed];
  summary[summaryOffset + 4u] = u32(written < needed);
  summary[summaryOffset + 5u] = invalidCount;
  summary[summaryOffset + 6u] = u32(written == needed && invalidCount == 0u);`,g(`pieceStarts`)),j(`publish-metadata`,c+1,[M(`summary`,A),M(`pieceStarts`,w),M(`pieceSources`,O),N(`lineOffsets`,i.geometry.lineOffsets),N(`sourceRows`,i.sourceFeatureRows)],`
  let count = summary[summaryOffset];
  lineOffsets[lineOffsetsOffset + index] = pieceStarts[pieceStartsOffset + min(count, index)];
  if (index < ${c}u) {
    var source = 0xffffffffu;
    if (index < count) { source = pieceSources[pieceSourcesOffset + index]; }
    sourceRows[sourceRowsOffset + index] = source;
  }`),j(`emit-positions`,o,[M(`positions`,n),M(`edges`,C),M(`vertexRanks`,S),M(`summary`,A),N(`outputPositions`,i.geometry.positions)],`
  let flags = edges[edgesOffset + 2u * index];
  var vertex = vertexRanks[vertexRanksOffset + index];
  if ((flags & HAS_EDGE) == 0u || vertex >= summary[summaryOffset + 2u]) { return; }
  let first = getPosition(index);
  let second = getPosition(index + 1u);
  if ((flags & STARTS_PIECE) != 0u) {
    writePosition(vertex, vec2f(getEndpointLongitude(first.x, second.x), first.y));
    vertex += 1u;
  }
  if ((flags & CROSSES_SEAM) != 0u) {
    let firstGap = 180.0 - abs(first.x);
    let secondGap = 180.0 - abs(second.x);
    let fraction = firstGap / (firstGap + secondGap);
    let latitude = clamp(mix(first.y, second.y, fraction), -90.0, 90.0);
    let seam = getSeam(first.x);
    writePosition(vertex, vec2f(seam, latitude));
    writePosition(vertex + 1u, vec2f(-seam, latitude));
    vertex += 2u;
  }
  writePosition(vertex, vec2f(getEndpointLongitude(second.x, first.x), second.y));`,E+D+`
fn writePosition(row: u32, position: vec2f) {
  if (row < summary[summaryOffset + 2u]) {
    let word = outputPositionsOffset + 2u * row;
    outputPositions[word] = position.x;
    outputPositions[word + 1u] = position.y;
  }
}`),j(`publish-status`,1,[M(`summary`,A),N(`count`,i.status.count),N(`requiredCount`,i.status.requiredCount),N(`vertexCount`,i.status.vertexCount),N(`requiredVertexCount`,i.status.requiredVertexCount),N(`overflow`,i.status.overflow),N(`invalidCount`,i.status.invalidCount),N(`complete`,i.status.complete)],`
  count[countOffset] = summary[summaryOffset];
  requiredCount[requiredCountOffset] = summary[summaryOffset + 1u];
  vertexCount[vertexCountOffset] = summary[summaryOffset + 2u];
  requiredVertexCount[requiredVertexCountOffset] = summary[summaryOffset + 3u];
  overflow[overflowOffset] = summary[summaryOffset + 4u];
  invalidCount[invalidCountOffset] = summary[summaryOffset + 5u];
  complete[completeOffset] = summary[summaryOffset + 6u];`)]}var k={...n,edgeModels:r},A=1073741823,j=256,M=8,N=[`count`,`requiredCount`,`vertexCount`,`requiredVertexCount`,`overflow`,`invalidCount`,`complete`],P=class{id;spatialContext;output;estimatedCommandNodeCount;positions;lineOffsets;views;constructor(n){let r=o(n,[`id`,`spatialContext`,`positions`,`lineOffsets`,`output`]),a=r.id??`antimeridian-line-cut`;this.id=a,this.spatialContext=t(a,r.spatialContext??i,k);let c=o(r.output,[`geometry`,`sourceFeatureRows`,`status`]);e(a,!!c.geometry,`output.geometry is required`),e(a,!!c.status,`output.status is required`),this.output=Object.freeze({...c,geometry:o(c.geometry,[`kind`,`positions`,`lineOffsets`]),status:s(a,c.status,N)}),this.positions=r.positions,this.lineOffsets=r.lineOffsets;let{geometry:u,sourceFeatureRows:h,status:g}=this.output;e(a,u.kind===`lines`,`output.geometry.kind must be lines`),f(r.positions,[`float32x2`],`${a} positions`),f(r.lineOffsets,[`uint32`],`${a} lineOffsets`),f(u.positions,[`float32x2`],`${a} output.geometry.positions`),f(u.lineOffsets,[`uint32`],`${a} output.geometry.lineOffsets`),f(h,[`uint32`],`${a} output.sourceFeatureRows`),d(a,`positions.length`,r.positions.length,1,A);let _=1;for(let e=r.positions.length;e>j;)e=Math.ceil(e/j),_+=2;this.estimatedCommandNodeCount=M+2*_,p(a,this.estimatedCommandNodeCount),d(a,`lineOffsets.length`,r.lineOffsets.length,1,A),d(a,`output.geometry.positions.length`,u.positions.length,1,A),d(a,`output.geometry.lineOffsets.length`,u.lineOffsets.length,2,A),d(a,`output.sourceFeatureRows.length`,h.length,u.lineOffsets.length-1,u.lineOffsets.length-1);let v={positions:r.positions,lineOffsets:r.lineOffsets},y={"output.geometry.positions":u.positions,"output.geometry.lineOffsets":u.lineOffsets,"output.sourceFeatureRows":h};for(let t of N){let n=`output.status.${t}`;e(a,!!g[t],`${n} is required`),f(g[t],[`uint32`],`${a} ${n}`),d(a,`${n}.length`,g[t].length,1,1),y[n]=g[t]}m(a,y,v),l(a,y),this.views={...v,...y}}getCommandNodes(e){return c(e,this.id,this.views),O(e,this.id,this.positions,this.lineOffsets,this.output)}},F=[129,-34],I=b({parameters:w,caption:`Drag the orange route endpoint. The sliders move the blue endpoint.`,createInputs:({world:e})=>({transform:{scale:[e.width/400,e.height/100],offset:[e.width/2,e.height/2]},offsets:Uint32Array.of(0,3,6),endpoint:[...F]}),build(e,t){let n=e.allocate(`longitude-latitude`,`float32x2`,6),r=e.upload(`input-offsets`,`uint32`,t.offsets),i=e.allocate(`cut-positions`,`float32x2`,16),a=e.allocate(`cut-offsets`,`uint32`,9),o=e.allocate(`source-rows`,`uint32`,8),s=e.allocate(`input-lines`,`float32x4`,4),c=t=>e.allocate(t,`uint32`,1),l=c(`count`);return e.graph.add(new P({positions:n.view,lineOffsets:r.view,output:{geometry:{kind:`lines`,positions:i.view,lineOffsets:a.view},sourceFeatureRows:o.view,status:{count:l.view,requiredCount:c(`required-count`).view,vertexCount:c(`vertex-count`).view,requiredVertexCount:c(`required-vertex-count`).view,overflow:c(`overflow`).view,invalidCount:c(`invalid-count`).view,complete:c(`complete`).view}}})),{outputs:{inputLines:s,...C(e,`pieces`,i,a,{lineCount:l,lineValues:o,transform:t.transform})},update({longitude:e,latitude:r}){let i=Float32Array.of(92,-23,140,4,e,r,-100,-31,-151,-19,...t.endpoint);n.write(i);let{scale:a,offset:o}=t.transform,c=i.map((e,t)=>e*a[t%2]+o[t%2]);s.write(S(c,t.offsets,!1))}}},interaction:{kind:`drag`,hint:`move orange endpoint`,rest:[.5+F[0]/400,.5-F[1]/100],resolve(e,{inputs:t}){let{scale:n,offset:r}=t.transform,i=Math.round(x((e.x-r[0])/n[0],-180,180)),a=Math.round(x((e.y-r[1])/n[1],-45,45)),o=i!==t.endpoint[0]||a!==t.endpoint[1];return t.endpoint=[i,a],{rerun:o,glyphs:[{shape:`crosshair`,at:[i*n[0]+r[0],a*n[1]+r[1]]}],readout:`Endpoint ${i}°, ${a}°`}}},draw:({outputs:e})=>[{layer:`lines`,context:!0,segments:e.inputLines,radius:1.5},{layer:`segments`,nodes:e.points,edges:e.edges,values:e.lineIds,radius:5.5}]});export{I as default};