import{n as e,t}from"./gpu-geographically-weighted-regression-ATVHgUVX.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-scan-DYqXBYCv.js";import{t as a}from"./gpu-reduction-3lRYdrui.js";import{s as o,u as s}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as c,O as l,_ as u,j as d,r as f,v as ee,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as m,o as h,r as g}from"./regression-row-tiles-DVPh92kO.js";import{t as _}from"./pairwise-sum-wgsl-iErcC5Or.js";import{t as v}from"./local-regression-intercept-wgsl-Cqlk5Qxc.js";import{t as te}from"./rounded-difference-wgsl-DgXXQtNj.js";import{a as y,i as b,n as ne,r as re,t as ie}from"./gwr-scalability-utils-BLP4NZ7k.js";import{n as x}from"./permutation-parameters-BP900sLl.js";import{c as ae}from"./permutation-inference-kernels-BBKnb8qy.js";import{t as oe}from"./permutation-random-DeOcgHca.js";import{t as se}from"./permutation-shuffle-zu7WXW69.js";import{t as ce}from"./philox-random-CF1QEW4n.js";import{T as S,_ as C,a as le,c as ue,d as de,g as w,l as fe,n as pe,o as me,v as T,w as E}from"./local-weighted-least-squares-wgsl-D6BGfOce.js";import{n as he}from"./spatial-regression-solve-BI7Ti-Za.js";import{b as D,s as O}from"./spatial-context-DmS4L1rK.js";import{p as ge,r as _e,u as ve}from"./wgsl-common-BKrfDSni.js";import{n as k}from"./define-run-CmSjKmXo.js";import{a as A}from"./pointer-overlay-BrluZLp7.js";import{n as j,o as M}from"./text-fVlFSh6m.js";import{na as N}from"./entry-preview-BpX85BBF.js";import{_ as P,a as F,g as I,l as L,m as R,u as z}from"./regression-Dh9q1Z7f.js";import{a as B}from"./weights-D9RRnpbk.js";var V={permutationCount:0,locationCount:1,observedFitCount:2,failedFitCount:3,length:4},H=Object.freeze({...O,measure:`distance`}),U=`GPUGeographicallyWeightedRegressionNonstationarityTest`,W=256,G=T,K=16777216,q=4096,ye=8,J=32,Y=8192,X=1048576,be=2048,Z=64,xe=class{id;props;rowCount;coefficientCount;maximumBandwidthCount;maximumNeighborCount;tileRowCount;tileCount;indexGridSize;batchRunCount;gaussianCutoff;estimatedCommandNodeCount;constructor(e){e=r(e,[`id`,`positions`,`predictors`,`predictorCount`,`response`,`mask`,`bandwidthParameters`,`selectedBandwidth`,`coefficients`,`parameters`,`maximumPermutations`,`maximumBandwidthCount`,`maximumNeighborCount`,`tileRowCount`,`gaussianCutoff`,`gaussianMode`,`indexGridSize`,`spatialContext`,`output`]);let t=r(e.output,[`table`,`summary`,`standardDeviations`,`status`]);e={...e,indexGridSize:e.indexGridSize?[...e.indexGridSize]:e.indexGridSize,output:{...t,status:t.status?r(t.status,[`approximation`]):void 0}};let n=e.id??`gwr-nonstationarity-test`;this.id=n,this.props=e;let{predictorCount:i,maximumPermutations:a}=e,o=ie(e.output);if(D(n,e.spatialContext,H),u(n,`predictorCount`,i,1,7),u(n,`maximumPermutations`,a,1,X),this.coefficientCount=i+1,this.maximumBandwidthCount=e.maximumBandwidthCount??32,u(n,`maximumBandwidthCount`,this.maximumBandwidthCount,1,32),this.maximumNeighborCount=e.maximumNeighborCount??128,u(n,`maximumNeighborCount`,this.maximumNeighborCount,1,128),d(e.positions,[`float32x2`],`${n} positions`),this.rowCount=e.positions.length,u(n,`positions.length`,this.rowCount,2,G),e.gaussianMode!==void 0&&e.gaussianMode!==`exact`&&e.gaussianMode!==`truncated`)throw Error(`${n} gaussianMode must be exact or truncated`);if(e.gaussianCutoff!==void 0&&y(n,`gaussianCutoff`,e.gaussianCutoff),e.gaussianMode===`exact`&&(u(n,`positions.length for gaussianMode exact`,this.rowCount,2,C),e.gaussianCutoff!==void 0))throw Error(`${n} gaussianMode exact requires gaussianCutoff to be omitted`);if(this.gaussianCutoff=e.gaussianCutoff??(e.gaussianMode===`truncated`||this.rowCount>1048576?8:null),e.indexGridSize===!1)this.indexGridSize=null;else if(e.indexGridSize){let[t,r]=e.indexGridSize;if(!Number.isInteger(t)||!Number.isInteger(r)||t<1||r<1||t*r>=4294967295)throw Error(`${n} indexGridSize must be two positive integers with columns * rows < 2^32 - 1`);this.indexGridSize=[t,r]}else if(this.rowCount>=1024){let e=Math.min(w,Math.max(1,Math.ceil(Math.sqrt(this.rowCount/8))));this.indexGridSize=[e,e]}else this.indexGridSize=null;if(this.indexGridSize||u(n,`positions.length without indexGridSize`,this.rowCount,2,C),d(e.predictors,[`float32`],`${n} predictors`),e.predictors.length!==this.rowCount*i)throw Error(`${n} predictors length must equal rows * predictorCount`);if(d(e.response,[`float32`],`${n} response`),e.response.length!==this.rowCount)throw Error(`${n} response length must equal the row count`);if(e.mask&&(d(e.mask,[`uint32`],`${n} mask`),e.mask.length!==this.rowCount))throw Error(`${n} mask length must equal the row count`);d(e.bandwidthParameters,[`float32`],`${n} bandwidthParameters`);let s=E(this.maximumBandwidthCount);if(e.bandwidthParameters.length<s)throw Error(`${n} bandwidthParameters must hold ${s} float32 values`);if(d(e.selectedBandwidth,[`float32`],`${n} selectedBandwidth`),e.selectedBandwidth.length<2)throw Error(`${n} selectedBandwidth must hold 2 float32 values`);if(d(e.coefficients,[`float32`],`${n} coefficients`),e.coefficients.length<this.rowCount*this.coefficientCount)throw Error(`${n} coefficients must hold rows * (predictorCount + 1) values`);if(d(e.parameters,[`uint32`],`${n} parameters`),e.parameters.length<4)throw Error(`${n} parameters must hold 4 uint32`);let c=this.coefficientCount*6;if(d(o.table,[`float32`],`${n} output.table`),o.table.length<c)throw Error(`${n} output.table must hold ${c} float32 values`);if(d(o.summary,[`float32`],`${n} output.summary`),o.summary.length<V.length)throw Error(`${n} output.summary must hold ${V.length} float32 values`);if(o.standardDeviations){d(o.standardDeviations,[`float32`],`${n} output.standardDeviations`);let e=(a+1)*this.coefficientCount;if(o.standardDeviations.length<e)throw Error(`${n} output.standardDeviations must hold ${e} float32 values`)}if(o.approximation){let e=`output.status.approximation`;d(o.approximation,[`uint32`],`${n} ${e}`),u(n,`${e}.length`,o.approximation.length,1)}let h=2*this.coefficientCount+1;this.batchRunCount=Math.min(a+1,Math.max(J,Math.ceil((a+1)/Y)));let g=this.batchRunCount;if(e.tileRowCount!==void 0)u(n,`tileRowCount`,e.tileRowCount),this.tileRowCount=e.tileRowCount;else{let e=this.rowCount<=1048576?a+1:g,t=Math.max(1,Math.min(q,Math.floor(K/(e*h))));this.tileRowCount=Math.max(ye,Math.ceil(this.rowCount/t))}this.tileCount=Math.ceil(this.rowCount/this.tileRowCount);let _=this.tileCount>4096?4:3;if(_===4){let e=Math.floor((f-be-32)/_);this.batchRunCount=Math.min(a+1,Math.max(this.batchRunCount,Math.ceil((a+1)/e)))}l(n,`tileCount`,this.tileCount,m),u(n,`tileCount * batchRunCount * partialStride for tileRowCount`,this.tileCount*this.batchRunCount*h,1,K),this.estimatedCommandNodeCount=2080+_*Math.ceil((a+1)/this.batchRunCount),ee(n,this.estimatedCommandNodeCount),b(n,[o.table,o.summary,o.standardDeviations,o.approximation],[{writes:[o.table,o.summary],reads:[o.standardDeviations]}]),p(n,[o.table,o.summary,o.standardDeviations,o.approximation],[e.positions,e.predictors,e.response,e.mask,e.bandwidthParameters,e.selectedBandwidth,e.coefficients,e.parameters])}getCommandNodes(t){let{id:r,props:s,rowCount:l,coefficientCount:u,maximumBandwidthCount:d,maximumNeighborCount:f,tileRowCount:ee,tileCount:p,indexGridSize:m,batchRunCount:_,gaussianCutoff:v}=this,{predictorCount:y,maximumPermutations:b,mask:x}=s,S=ie(s.output),C=Math.ceil(p/Z);c(r,t,[s.positions,s.predictors,s.response,x,s.bandwidthParameters,s.selectedBandwidth,s.coefficients,s.parameters,S.table,S.summary,S.standardDeviations,S.approximation]);let w=3*u+1;re(t.device,r,[s.positions,s.predictors,s.response,x,s.bandwidthParameters,s.selectedBandwidth,s.coefficients,s.parameters,...Object.values(S)],[[`row-valid`,l*4],[`approximation`,4],[`coefficient anchors`,u*4],[`anchor tiles and reduction scratch`,Math.ceil(l/W)*4],[`compacted training rows`,(l*(y+4)+1)*4],[`tile counts, offsets and scan scratch`,(Math.ceil(l/W)+1)*4],[`coefficient and permutation partials`,(_*p*w+1)*4],[`coefficient and permutation merge groups`,h(p,_*w)*4],[`fit-counts`,(b+1)*4],[`standard-deviations`,(b+1)*u*4],...ne(l,m)]);let T=y+4,E=Math.ceil(l/W),D=(e,i,a)=>n(t,`${r}-${e}`,i,Math.max(a,1)),O=D(`row-valid`,`uint32`,l),_e=D(`tile-counts`,`uint32`,E+1),ve=D(`tile-offsets`,`uint32`,E+1),k=D(`rows`,`float32`,l*T+1),A=m?n(t,`${r}-compact-positions`,`float32x2`,Math.max(l,1)):null,j=m&&A?me(t,{id:r,operation:U,positions:A,rowCount:l,gridSize:m}):null,M=D(`shifts`,`float32`,u),N=D(`anchor-tiles`,`uint32`,E),P=D(`anchor-row`,`uint32`,1),F=D(`partial`,`float32`,_*p*w+1),I=Math.ceil(p/g),L=D(`fit-counts`,`float32`,b+1),R=S.standardDeviations??D(`standard-deviations`,`float32`,(b+1)*u),z=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),B=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`}),H=j?[z(`cellOffsets`,j.cellOffsets,`u32`),z(`sortedIds`,j.sortedIds,`u32`)]:[],G=`const ROW_COUNT: u32 = ${l}u;
const BATCH_RUNS: u32 = ${_}u;
const BATCH_CURSOR: u32 = ${_*p*w}u;
const PREDICTOR_COUNT: u32 = ${y}u;
const P: u32 = ${u}u;
const ROW_STRIDE: u32 = ${T}u;
const PARTIAL_STRIDE: u32 = ${w}u;
const TILE_ROWS: u32 = ${ee}u;
const TILE_COUNT: u32 = ${p}u;
const SCAN_TILE_ROWS: u32 = ${W}u;
const SCAN_TILE_COUNT: u32 = ${E}u;
const LADDER: u32 = ${d}u;
const MAXIMUM_NEIGHBORS: u32 = ${f}u;
const HEADER: u32 = 4u;
const SENTINEL: f32 = 3.0e38;
const ADAPTIVE_FACTOR: f32 = ${de};
${Se}`,K=`${G}
${ae(b)}`,q=De(I>1),ye=I>1?K.replace(`const TILE_COUNT: u32 = ${p}u;`,`const TILE_COUNT: u32 = ${I}u;`):K,J=m?ue(m):``,Y=l*T,X=[o(t,{id:`${r}-validate`,operation:U,variant:`validate`,bindings:[z(`positions`,s.positions,`f32`),z(`predictors`,s.predictors,`f32`),z(`response`,s.response,`f32`),...x?[z(`rowMask`,x,`u32`)]:[],B(`rowValid`,O,`u32`)],invocationCount:l,declarations:G,body:`var isValid = true;
  ${x?`isValid = rowMask[rowMaskOffset + index] != 0u;`:``}
  if (!isFiniteBits(positions[positionsOffset + 2u * index]) ||
    !isFiniteBits(positions[positionsOffset + 2u * index + 1u]) ||
    !isFiniteBits(response[responseOffset + index])) {
    isValid = false;
  }
  for (var column = 0u; column < PREDICTOR_COUNT; column++) {
    if (!isFiniteBits(predictors[predictorsOffset + index * PREDICTOR_COUNT + column])) {
      isValid = false;
    }
  }
  rowValid[rowValidOffset + index] = select(0u, 1u, isValid);`}),o(t,{id:`${r}-tile-counts`,operation:U,variant:`tile-counts`,bindings:[z(`rowValid`,O,`u32`),B(`tileCounts`,_e,`u32`)],invocationCount:E+1,declarations:G,body:`let firstRow = index * SCAN_TILE_ROWS;
  let endRow = min(firstRow + SCAN_TILE_ROWS, ROW_COUNT);
  var count = 0u;
  for (var row = firstRow; row < endRow; row++) {
    count += select(0u, 1u, rowValid[rowValidOffset + row] != 0u);
  }
  tileCounts[tileCountsOffset + index] = count;`}),...new i({id:`${r}-tile-offsets`,input:_e,output:ve,mode:`exclusive`}).getCommandNodes(t),o(t,{id:`${r}-compact`,operation:U,variant:`compact`,bindings:[z(`positions`,s.positions,`f32`),z(`predictors`,s.predictors,`f32`),z(`response`,s.response,`f32`),z(`rowValid`,O,`u32`),z(`tileOffsets`,ve,`u32`),B(`rows`,k,`f32`)],invocationCount:l,declarations:G,body:`if (index == 0u) {
    rows[rowsOffset + ${Y}u] = f32(tileOffsets[tileOffsetsOffset + SCAN_TILE_COUNT]);
  }
  if (rowValid[rowValidOffset + index] == 0u) {
    return;
  }
  let tile = index / SCAN_TILE_ROWS;
  var rank = tileOffsets[tileOffsetsOffset + tile];
  for (var row = tile * SCAN_TILE_ROWS; row < index; row++) {
    rank += select(0u, 1u, rowValid[rowValidOffset + row] != 0u);
  }
  let base = rowsOffset + rank * ROW_STRIDE;
  rows[base] = positions[positionsOffset + 2u * index];
  rows[base + 1u] = positions[positionsOffset + 2u * index + 1u];
  rows[base + 2u] = 0.0;
  for (var column = 0u; column < PREDICTOR_COUNT; column++) {
    rows[base + 3u + column] = predictors[predictorsOffset + index * PREDICTOR_COUNT + column];
  }
  rows[base + 3u + PREDICTOR_COUNT] = response[responseOffset + index];`}),...j&&A?[o(t,{id:`${r}-compact-positions`,operation:U,variant:`compact-positions`,bindings:[z(`rows`,k,`f32`),B(`compactPositions`,A,`f32`)],invocationCount:l,declarations:G,body:`let count = u32(rows[rowsOffset + ${Y}u]);
  let invalid = bitcast<f32>(0x7fc00000u | (index & 0u));
  let included = index < count;
  compactPositions[compactPositionsOffset + 2u * index] =
    select(invalid, rows[rowsOffset + index * ROW_STRIDE], included);
  compactPositions[compactPositionsOffset + 2u * index + 1u] =
    select(invalid, rows[rowsOffset + index * ROW_STRIDE + 1u], included);`}),...j.nodes]:[],o(t,{id:`${r}-bandwidths`,operation:U,variant:`bandwidths`,bindings:[B(`rows`,k,`f32`),z(`params`,s.bandwidthParameters,`f32`),z(`selection`,s.selectedBandwidth,`f32`),...H],invocationCount:l,declarations:`${G}
${J}
${Ae()}
${m?fe():``}`,body:`let count = u32(rows[rowsOffset + ${Y}u]);
  if (index >= count) {
    return;
  }
  // Slot 1 holds the selected ladder value, also for refined candidates outside the caller ladder.
  let value = selection[selectionOffset + 1u];
  var bandwidth = -1.0;
  if (params[paramsOffset + 1u] < 0.5) {
    bandwidth = select(-1.0, value, value > 0.0);
  } else if (value >= 2.0 && value <= f32(MAXIMUM_NEIGHBORS)) {
    let neighborCount = u32(floor(value + 0.5));
    var list: array<f32, MAXIMUM_NEIGHBORS>;
    ${m?`selectNeighborDistances(index, neighborCount, &list);`:`for (var slot = 0u; slot < MAXIMUM_NEIGHBORS; slot++) {
      list[slot] = SENTINEL;
    }
    let origin = getPosition(index);
    for (var row = 0u; row < count; row++) {
      let delta = getPosition(row) - origin;
      let squared = dot(delta, delta);
      if (squared < list[neighborCount - 1u]) {
        var slot = neighborCount - 1u;
        loop {
          if (slot == 0u || list[slot - 1u] <= squared) {
            break;
          }
          list[slot] = list[slot - 1u];
          slot = slot - 1u;
        }
        list[slot] = squared;
      }
    }`}
    let squared = list[neighborCount - 1u];
    if (squared < SENTINEL) {
      bandwidth = sqrt(squared) * ADAPTIVE_FACTOR;
    }
  }
  rows[rowsOffset + index * ROW_STRIDE + 2u] = bandwidth;`}),o(t,{id:`${r}-anchor-tiles`,operation:U,variant:`anchor-tiles`,bindings:[z(`coefficients`,s.coefficients,`f32`),B(`anchorTiles`,N,`u32`)],invocationCount:E,declarations:`${G}\n${Oe}`,body:`let firstRow = index * SCAN_TILE_ROWS;
  let endRow = min(firstRow + SCAN_TILE_ROWS, ROW_COUNT);
  var firstIncludedRow = 0xffffffffu;
  for (var row = firstRow; row < endRow; row++) {
    if (isFiniteRow(row)) { firstIncludedRow = row; break; }
  }
  anchorTiles[anchorTilesOffset + index] = firstIncludedRow;`}),...new a({id:`${r}-anchor-minimum`,input:N,output:P,operation:`min`}).getCommandNodes(t),o(t,{id:`${r}-anchor`,operation:U,variant:`anchor`,bindings:[z(`coefficients`,s.coefficients,`f32`),z(`anchorRow`,P,`u32`),B(`shifts`,M,`f32`)],invocationCount:1,declarations:G,body:`let row = anchorRow[anchorRowOffset];
  for (var column = 0u; column < P; column++) {
    var value = 0.0;
    if (row < ROW_COUNT) { value = coefficients[coefficientsOffset + row * P + column]; }
    shifts[shiftsOffset + column] = value;
  }`}),o(t,{id:`${r}-observed-tiles`,operation:U,variant:`observed-tiles`,bindings:[z(`coefficients`,s.coefficients,`f32`),z(`shifts`,M,`f32`),B(`partial`,F,`f32`)],invocationCount:p,declarations:`${G}
${Oe}
${we}`,body:`var sums: array<f32, ${w}>;
  let firstRow = index * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  for (var row = firstRow; row < endRow; row++) {
    if (!isFiniteRow(row)) {
      continue;
    }
    sums[0] += 1.0;
    for (var column = 0u; column < P; column++) {
      let estimate = coefficients[coefficientsOffset + row * P + column];
      let shift = shifts[shiftsOffset + column];
      ${Ee}
    }
  }
  let base = partialOffset + index * PARTIAL_STRIDE;
  for (var slot = 0u; slot < PARTIAL_STRIDE; slot++) {
    partial[base + slot] = sums[slot];
  }`})];X.push(o(t,{id:`${r}-batch-reset`,operation:U,variant:`batch-reset`,bindings:[B(`partial`,F,`f32`)],invocationCount:1,declarations:G,body:`partial[partialOffset + BATCH_CURSOR] = 0.0;`}));let be=Math.ceil((b+1)/_);for(let n=0;n<be;n++){let i=Math.min(_,b+1-n*_),a=`${r}-batch-${n}-merge`,c=I>1?D(`batch-${n}-merge-partial-groups`,`float32`,I*i*w):null;X.push(e(t,{id:`${r}-batch-${n}-permuted-tiles`,operation:U,variant:`permuted-tiles`,bindings:[z(`rows`,k,`f32`),z(`params`,s.bandwidthParameters,`f32`),z(`parameters`,s.parameters,`u32`),z(`shifts`,M,`f32`),B(`partial`,F,`f32`),...H],workgroupSize:Z,guardIndex:!1,invocationCount:C*Z*i,declarations:`${K}
${J}
${we}
const TILE_GROUP_COUNT: u32 = ${C}u;
const PERMUTED_WORKGROUP_SIZE: u32 = ${Z}u;
${oe}
${se(ce.geographicallyWeightedRegressionNonstationarityShuffle.id)}
${J?``:ge}
${he(u)}
${pe(u)}
${le(v)}
${ke(u,!!m,v)}
${Te}`,body:`let permutationWorkgroup = index / PERMUTED_WORKGROUP_SIZE;
  let localRun = permutationWorkgroup / TILE_GROUP_COUNT;
  let permutation = u32(partial[partialOffset + BATCH_CURSOR]) + localRun;
  let tile = (permutationWorkgroup % TILE_GROUP_COUNT) * PERMUTED_WORKGROUP_SIZE + localInvocationIndex;
  let count = u32(rows[rowsOffset + ${Y}u]);
  let runsPermutation = localRun < BATCH_RUNS && permutation > 0u && permutation <= readValidPermutationCount();
  if (runsPermutation) {
    loadSwapOrNotRounds(readSeedKey(), permutation, count, localInvocationIndex, PERMUTED_WORKGROUP_SIZE);
  }
  workgroupBarrier();
  if (runsPermutation && localInvocationIndex == 0u) {
    setPermutedSpreadAnchors(count);
  }
  workgroupBarrier();
  var sums: array<f32, ${w}>;
  if (runsPermutation && tile < TILE_COUNT) {
    let firstRow = tile * TILE_ROWS;
    let endRow = min(firstRow + TILE_ROWS, count);
    for (var location = firstRow; location < endRow; location++) {
      let bandwidth = rows[rowsOffset + location * ROW_STRIDE + 2u];
      if (!(bandwidth > 0.0)) {
        continue;
      }
      var estimates: array<f32, ${u}>;
      if (!fitPermuted(location, bandwidth, count, &estimates)) {
        continue;
      }
      sums[0] += 1.0;
      for (var column = 0u; column < P; column++) {
        let estimate = estimates[column];
        let shift = permutedSpreadAnchors[column];
        ${Ee}
      }
    }
    let base = partialOffset + (localRun * TILE_COUNT + tile) * PARTIAL_STRIDE;
    for (var slot = 0u; slot < PARTIAL_STRIDE; slot++) {
      partial[base + slot] = sums[slot];
    }
  }`})),c&&X.push(o(t,{id:`${a}-partial-groups`,operation:U,variant:`merge-groups`,bindings:[z(`partial`,F,`f32`),B(`groups`,c,`f32`)],invocationCount:I*i*w,workgroupSize:64,declarations:`${G}\n${q}`,body:`let group = index / ${i*w}u;
  let term = index % ${i*w}u;
  let localRun = term / PARTIAL_STRIDE;
  let slot = term % PARTIAL_STRIDE;
  let firstTile = group * ${g}u;
  let endTile = min(firstTile + ${g}u, ${p}u);
  let firstBase = partialOffset + (localRun * TILE_COUNT + firstTile) * PARTIAL_STRIDE;
  let destination = (localRun * ${I}u + group) * PARTIAL_STRIDE + slot;
  groups[groupsOffset + destination] = mergeSpreadChannel(firstBase, endTile - firstTile, slot);`})),X.push(e(t,{id:a,operation:U,variant:`merge`,bindings:[z(`partial`,c??F,`f32`),...c?[z(`batchState`,F,`f32`)]:[],z(`parameters`,s.parameters,`u32`),B(`fitCounts`,L,`f32`),B(`standardDeviations`,R,`f32`)],invocationCount:i,workgroupSize:32,declarations:`${ye}\n${q}`,body:`let run = u32(${c?`batchState[batchStateOffset`:`partial[partialOffset`} + BATCH_CURSOR]) + index;
  if (run > ${b}u) { return; }
  let nan = getNaN();
  var sums: array<f32, ${w}>;
  if (run <= readValidPermutationCount()) {
    let firstBase = partialOffset + index * TILE_COUNT * PARTIAL_STRIDE;
    for (var slot = 0u; slot < PARTIAL_STRIDE; slot++) {
      sums[slot] = mergeSpreadChannel(firstBase, TILE_COUNT, slot);
    }
  } else {
    sums[0] = -1.0;
  }
  fitCounts[fitCountsOffset + run] = select(nan, sums[0], sums[0] >= 0.0);
  for (var column = 0u; column < P; column++) {
    var spread = nan;
    if (sums[0] > 0.0) {
      let mean = sums[1u + column] / sums[0];
      let square = sums[1u + P + column];
      spread = sqrt(max(square / sums[0] - mean * mean, 0.0));
      let mode = sums[1u + 2u * P + column];
      if (mode == SPREAD_LARGE) {
        // The population spread of finite f32 values is at most the largest f32, even if
        // rounding of the normalized moments puts the estimate slightly above that bound.
        spread = min(spread, MAXIMUM_SCALED_SPREAD) * INVERSE_SPREAD_SCALE;
      } else if (mode == SPREAD_TINY) {
        spread = scaleSpreadValue(spread, -SPREAD_TINY_SHIFT);
      }
    }
    standardDeviations[standardDeviationsOffset + run * P + column] = spread;
  }`})),X.push(o(t,{id:`${r}-batch-${n}-advance`,operation:U,variant:`batch-advance`,bindings:[B(`partial`,F,`f32`)],invocationCount:1,declarations:G,body:`partial[partialOffset + BATCH_CURSOR] += f32(BATCH_RUNS);`}))}return X.push(o(t,{id:`${r}-finish`,operation:U,variant:`finish`,bindings:[z(`standardDeviations`,R,`f32`),z(`fitCounts`,L,`f32`),z(`parameters`,s.parameters,`u32`),z(`rows`,k,`f32`),B(`table`,S.table,`f32`),B(`summary`,S.summary,`f32`)],invocationCount:u,declarations:`${K}
${te}
${Ce}`,body:`let nan = getNaN();
  let permutationCount = readValidPermutationCount();
  let observed = standardDeviations[standardDeviationsOffset + index];
  var greater = 0u;
  var validCount = 0.0;
  var total = 0.0;
  var anchor = 0.0;
  let runtimeZero = bitcast<u32>(rows[rowsOffset + ${Y}u]) & 0x80000000u;
  for (var run = 1u; run <= permutationCount; run++) {
    let value = standardDeviations[standardDeviationsOffset + run * P + index];
    if (isFiniteBits(value)) {
      if (validCount == 0.0) { anchor = value; }
      validCount += 1.0;
      total += getRoundedDifference(value, anchor, runtimeZero);
      if (isFiniteBits(observed) && value >= observed) {
        greater += 1u;
      }
    }
  }
  let meanDeviation = total / validCount;
  let mean = select(nan, anchor + meanDeviation, validCount > 0.0);
  var squares = 0.0;
  for (var run = 1u; run <= permutationCount; run++) {
    let value = standardDeviations[standardDeviationsOffset + run * P + index];
    if (isFiniteBits(value)) {
      let deviation = getRoundedDifference(value, anchor, runtimeZero) - meanDeviation;
      squares += deviation * deviation;
    }
  }
  let simulatedDeviation = select(nan, sqrt(squares / validCount), validCount > 0.0);
  let base = tableOffset + index * 6u;
  // An undefined simulation is not a non-exceedance. Keep the available simulated moments
  // as diagnostics, but withhold inference unless every requested spread is defined.
  let hasCompleteDistribution = isPermutationCountValid() && isFiniteBits(observed) && validCount == f32(permutationCount);
  table[base] = observed;
  table[base + 1u] = select(nan, f32(greater + 1u) / f32(permutationCount + 1u), hasCompleteDistribution);
  table[base + 2u] = select(nan, f32(greater), hasCompleteDistribution);
  table[base + 3u] = mean;
  table[base + 4u] = simulatedDeviation;
  table[base + 5u] = select(nan, (observed - mean) / simulatedDeviation, hasCompleteDistribution && simulatedDeviation > 0.0);
  if (index == 0u) {
    let count = rows[rowsOffset + ${Y}u];
    var failedLow = 0u;
    var failedHigh = 0u;
    for (var run = 1u; run <= permutationCount; run++) {
      let failedThisRun = u32(count) - u32(fitCounts[fitCountsOffset + run]);
      let nextLow = failedLow + failedThisRun;
      failedHigh += select(0u, 1u, nextLow < failedLow);
      failedLow = nextLow;
    }
    summary[summaryOffset + ${V.permutationCount}u] = select(nan, f32(permutationCount), isPermutationCountValid());
    summary[summaryOffset + ${V.locationCount}u] = count;
    summary[summaryOffset + ${V.observedFitCount}u] = fitCounts[fitCountsOffset];
    summary[summaryOffset + ${V.failedFitCount}u] = roundFailedFitCount(failedLow, failedHigh);
  }`})),S.approximation&&X.push(o(t,{id:`${r}-approximation`,operation:U,variant:`approximation`,invocationCount:1,bindings:[z(`params`,s.bandwidthParameters,`f32`),B(`approximation`,S.approximation,`u32`)],body:`approximation[approximationOffset] = ${v===null?`0u`:`select(1u, 0u, params[paramsOffset] > 0.5)`};`})),X}},Se=`
${_e}

${ve}
`,Ce=`
fn roundFailedFitCount(low: u32, high: u32) -> f32 {
  if (high == 0u && low <= 0x1000000u) { return f32(low); }
  // At most 2^24 rows times 2^20 runs. At most 21 discarded bits, all in low.
  var shift = 0u;
  if (high == 0u) {
    shift = 8u - countLeadingZeros(low);
  } else {
    shift = 40u - countLeadingZeros(high);
  }
  var significand = (high << (32u - shift)) | (low >> shift);
  let halfway = 1u << (shift - 1u);
  let remainder = low & ((halfway << 1u) - 1u);
  if (remainder > halfway || (remainder == halfway && (significand & 1u) != 0u)) {
    significand += 1u;
  }
  // Both the conversion (including a carry to 2^24) and power-of-two scaling are exact.
  return f32(significand) * bitcast<f32>((127u + shift) << 23u);
}
`,we=`
// 2^51 is safe unscaled: at most 2^24 deviations give a square sum <= 2^126.
const SPREAD_SAFE_DEVIATION: f32 = ${s(2**51)};
const SPREAD_LARGE_SHIFT: i32 = 80;
const INVERSE_SPREAD_SCALE: f32 = ${s(2**80)};
const MAXIMUM_SCALED_SPREAD: f32 = ${s((2**128-2**104)*2**-80)};
// Even 2^-149 is normal after shifting up, and its square is normal too.
// At the upper end, 2^24 squares of shifted 2^-38 deviations remain below 2^125.
const SPREAD_TINY_SHIFT: i32 = 88;
const SPREAD_TINY_DEVIATION_BITS: u32 = 0x20000000u; // 2^-63: squared minimum normal
const SPREAD_PROMOTABLE_DEVIATION_BITS: u32 = 0x2c800000u; // 2^-38
// When merging, a tiny term promotes compatible native moments. Beyond that range
// the tiny squares are negligible even if every other row contributes one.
const SPREAD_PROMOTABLE: f32 = 1.0;
const SPREAD_TINY: f32 = 2.0;
const SPREAD_NATIVE: f32 = 3.0;
const SPREAD_LARGE: f32 = 4.0;

fn spreadUnitExponent(mode: f32) -> i32 {
  if (mode == SPREAD_LARGE) { return SPREAD_LARGE_SHIFT; }
  if (mode == SPREAD_TINY) { return -SPREAD_TINY_SHIFT; }
  return 0i;
}

fn scaleSpreadValue(value: f32, shift: i32) -> f32 {
  if (shift == 0i) { return value; }
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return value; }
  let sign = bits & 0x80000000u;
  var exponent = i32(magnitude >> 23u);
  var significand = (magnitude & 0x007fffffu) | 0x00800000u;
  if (exponent == 0i) {
    let normalization = 23u - firstLeadingBit(magnitude);
    significand = magnitude << normalization;
    exponent = 1i - i32(normalization);
  }
  // Bias the sum so all exponent comparisons and subnormal shifts are unsigned.
  let exponentBias = 512u;
  let shiftedExponent = u32(exponent + shift + i32(exponentBias));
  if (shiftedExponent > exponentBias) {
    return bitcast<f32>(sign | ((shiftedExponent - exponentBias) << 23u) | (significand & 0x007fffffu));
  }
  if (shiftedExponent + 23u < exponentBias) { return bitcast<f32>(sign); }
  let discarded = 1u + exponentBias - shiftedExponent;
  let units = significand >> discarded;
  let remainder = significand & ((1u << discarded) - 1u);
  let halfway = 1u << (discarded - 1u);
  let roundUp = remainder > halfway || (remainder == halfway && (units & 1u) != 0u);
  return bitcast<f32>(sign | (units + select(0u, 1u, roundUp)));
}

fn spreadSlot(column: u32) -> u32 { return 1u + 2u * P + column; }
`,Te=`
var<workgroup> permutedSpreadAnchors: array<f32, P>;

// The spacing between floats reaches two at 2^24, enough to erase differences
// between ordinary refits before either moment is accumulated.
fn needsPermutedSpreadAnchor(observedAnchor: f32) -> bool {
  return (bitcast<u32>(observedAnchor) & 0x7fffffffu) >= 0x4b800000u;
}

fn setPermutedSpreadAnchors(count: u32) {
  var needsRefit = false;
  for (var column = 0u; column < P; column++) {
    let observedAnchor = shifts[shiftsOffset + column];
    permutedSpreadAnchors[column] = observedAnchor;
    if (needsPermutedSpreadAnchor(observedAnchor)) {
      permutedSpreadAnchors[column] = 0.0;
      needsRefit = true;
    }
  }
  if (needsRefit && count > 0u) {
    // Every workgroup in a draw uses the same anchor so tile moments can be merged.
    // If the first compacted location cannot fit, zero is a common finite origin.
    let bandwidth = rows[rowsOffset + 2u];
    var anchorFit: array<f32, P>;
    if (bandwidth > 0.0 && fitPermuted(0u, bandwidth, count, &anchorFit)) {
      for (var column = 0u; column < P; column++) {
        if (needsPermutedSpreadAnchor(shifts[shiftsOffset + column])) {
          permutedSpreadAnchors[column] = anchorFit[column];
        }
      }
    }
  }
}
`,Ee=`
  let sumSlot = 1u + column;
  let squareSlot = sumSlot + P;
  let modeSlot = spreadSlot(column);
  let operandMagnitude = max(bitcast<u32>(estimate) & 0x7fffffffu, bitcast<u32>(shift) & 0x7fffffffu);
  var deviation: f32;
  var mode = SPREAD_NATIVE;
  if (operandMagnitude > 0x7e800000u) {
    // Adjust exponent words before subtraction so relaxed math cannot reassociate it.
    deviation = scaleSpreadValue(estimate, -SPREAD_LARGE_SHIFT) -
      scaleSpreadValue(shift, -SPREAD_LARGE_SHIFT);
    mode = SPREAD_LARGE;
  } else if (operandMagnitude < 0x0c800000u) {
    // Below 2^-102 even a difference between two normal coefficients can be subnormal.
    deviation = scaleSpreadValue(estimate, SPREAD_TINY_SHIFT) -
      scaleSpreadValue(shift, SPREAD_TINY_SHIFT);
    mode = SPREAD_TINY;
  } else {
    deviation = estimate - shift;
    let magnitude = bitcast<u32>(deviation) & 0x7fffffffu;
    if (abs(deviation) > SPREAD_SAFE_DEVIATION) {
      deviation = scaleSpreadValue(deviation, -SPREAD_LARGE_SHIFT);
      mode = SPREAD_LARGE;
    } else if (magnitude < SPREAD_TINY_DEVIATION_BITS) {
      deviation = scaleSpreadValue(deviation, SPREAD_TINY_SHIFT);
      mode = SPREAD_TINY;
    } else if (magnitude <= SPREAD_PROMOTABLE_DEVIATION_BITS) {
      mode = SPREAD_PROMOTABLE;
    }
  }
  // Empty tiles and zero deviations never force a change of units.
  if (deviation != 0.0) {
    let previousMode = sums[modeSlot] + 0.0;
    let targetMode = max(previousMode, mode);
    let targetExponent = spreadUnitExponent(targetMode);
    if (targetMode != previousMode && previousMode != 0.0) {
      let conversion = spreadUnitExponent(previousMode) - targetExponent;
      sums[sumSlot] = scaleSpreadValue(sums[sumSlot], conversion);
      sums[squareSlot] = scaleSpreadValue(sums[squareSlot], 2i * conversion);
    }
    deviation = scaleSpreadValue(deviation, spreadUnitExponent(mode) - targetExponent);
    sums[modeSlot] = targetMode;
    sums[squareSlot] += deviation * deviation;
    sums[sumSlot] += deviation;
  }`;function De(e){return`
${we}
fn readSpreadTerm(base: u32, slot: u32, modeSlot: u32, targetExponent: i32) -> f32 {
  let value = partial[base + slot];
  if (slot == 0u) { return value; }
  let conversion = spreadUnitExponent(partial[base + modeSlot]) - targetExponent;
  return scaleSpreadValue(value, select(conversion, 2i * conversion, slot > P));
}

fn mergeSpreadChannel(firstBase: u32, count: u32, slot: u32) -> f32 {
  var mode = 0.0;
  var modeSlot = 0u;
  if (slot != 0u) {
    modeSlot = spreadSlot((slot - 1u) % P);
    for (var tile = 0u; tile < count; tile++) {
      mode = max(mode, partial[firstBase + tile * PARTIAL_STRIDE + modeSlot]);
      if (mode == SPREAD_LARGE) { break; }
    }
    if (slot == modeSlot) { return mode; }
  }
  let targetExponent = spreadUnitExponent(mode);
  ${e?_({count:`count`,term:`readSpreadTerm(firstBase + sumItem * PARTIAL_STRIDE, slot, modeSlot, targetExponent)`}):`var sum = 0.0;
  for (var tile = 0u; tile < count; tile++) {
    sum += readSpreadTerm(firstBase + tile * PARTIAL_STRIDE, slot, modeSlot, targetExponent);
  }`}
  return sum;
}
`}var Oe=`
fn isFiniteRow(row: u32) -> bool {
  for (var column = 0u; column < P; column++) {
    if (!isFiniteBits(coefficients[coefficientsOffset + row * P + column])) {
      return false;
    }
  }
  return true;
}
`;function ke(e,t,n){let r=e;return`
${te}
${v}
fn getWeight(distance: f32, bandwidth: f32) -> f32 {
  return getLocalKernelWeight(distance, bandwidth, params[paramsOffset] > 0.5);
}

fn fitPermuted(
  location: u32,
  bandwidth: f32,
  count: u32,
  estimate: ptr<function, array<f32, ${r}>>
) -> bool {
  var a: array<f32, ${r*r}>;
  var b: array<f32, ${r}>;
  var z: array<f32, ${r}>;
  var scale: array<f32, ${r}>;
  let origin = vec2f(rows[rowsOffset + location * ROW_STRIDE], rows[rowsOffset + location * ROW_STRIDE + 1u]);
  // Coincident queries have identical weights. Use one algebraic anchor for them so an
  // arbitrary focal row cannot introduce a false coefficient spread through float rounding.
  let firstOrigin = vec2f(rows[rowsOffset], rows[rowsOffset + 1u]);
  let anchorLocation = select(location, 0u, all(origin == firstOrigin));
  let focalBase = rowsOffset + getSwapOrNotPermutationIndex(anchorLocation, count) * ROW_STRIDE;
  let responseAnchor = rows[focalBase + 3u + PREDICTOR_COUNT];
  // Compaction publishes a nonnegative count; its buffer-loaded sign bit is a runtime zero.
  let runtimeZero = bitcast<u32>(rows[rowsOffset + ROW_COUNT * ROW_STRIDE]) & 0x80000000u;
  z[0] = 1.0;
  ${t?`// Bisquare weights vanish beyond the bandwidth, so only the covering grid cells are visited.
  let useGrid = ${n===null?`params[paramsOffset] > 0.5`:`true`} && bandwidth > 0.0 && isFiniteBits(bandwidth);
  let range = select(vec4u(0u, 0u, 0u, 0u), getGridRange(origin, ${n===null?`bandwidth`:`select(bandwidth * ${s(n)}, bandwidth, params[paramsOffset] > 0.5)`}), useGrid);
  let gridRowCount = select(1u, range.w - range.z + 1u, useGrid);
  for (var gridRowStep = 0u; gridRowStep < gridRowCount; gridRowStep++) {
    var firstSlot = 0u;
    var endSlot = count;
    if (useGrid) {
      let cellRow = (range.z + gridRowStep) * INDEX_WIDTH;
      firstSlot = cellOffsets[cellOffsetsOffset + cellRow + range.x];
      endSlot = cellOffsets[cellOffsetsOffset + cellRow + range.y + 1u];
    }
    for (var slot = firstSlot; slot < endSlot; slot++) {
      var row = slot;
      if (useGrid) {
        row = sortedIds[sortedIdsOffset + slot];
      }
      let rowBase = rowsOffset + row * ROW_STRIDE;
      let delta = vec2f(rows[rowBase], rows[rowBase + 1u]) - origin;
      let weight = getWeight(sqrt(dot(delta, delta)), bandwidth);
      if (!(weight > 0.0)) {
        continue;
      }
      let dataBase = rowsOffset + getSwapOrNotPermutationIndex(row, count) * ROW_STRIDE;
      for (var column = 0u; column < PREDICTOR_COUNT; column++) {
        z[column + 1u] = rows[dataBase + 3u + column] - rows[focalBase + 3u + column];
      }
      let y = getRoundedDifference(rows[dataBase + 3u + PREDICTOR_COUNT], responseAnchor, runtimeZero);
      for (var r = 0u; r < P; r++) {
        let weighted = weight * z[r];
        b[r] = b[r] + weighted * y;
        for (var c = 0u; c <= r; c++) {
          a[r * P + c] = a[r * P + c] + weighted * z[c];
        }
      }
    }
  }`:`for (var row = 0u; row < count; row++) {
    let rowBase = rowsOffset + row * ROW_STRIDE;
    let delta = vec2f(rows[rowBase], rows[rowBase + 1u]) - origin;
    let weight = getWeight(sqrt(dot(delta, delta)), bandwidth);
    if (!(weight > 0.0)) {
      continue;
    }
    let dataBase = rowsOffset + getSwapOrNotPermutationIndex(row, count) * ROW_STRIDE;
    for (var column = 0u; column < PREDICTOR_COUNT; column++) {
      z[column + 1u] = rows[dataBase + 3u + column] - rows[focalBase + 3u + column];
    }
    let y = getRoundedDifference(rows[dataBase + 3u + PREDICTOR_COUNT], responseAnchor, runtimeZero);
    for (var r = 0u; r < P; r++) {
      let weighted = weight * z[r];
      b[r] = b[r] + weighted * y;
      for (var c = 0u; c <= r; c++) {
        a[r * P + c] = a[r * P + c] + weighted * z[c];
      }
    }
  }`}
  if (!factorEquilibrated_${r}(&a, &scale)) {
    return false;
  }
  solveEquilibrated_${r}(&a, &scale, &b);
  var intercept = vec2f(responseAnchor, b[0]);
  for (var column = 1u; column < P; column++) {
    let slope = b[column];
    (*estimate)[column] = slope;
    intercept = subtractLocalRegressionInterceptProduct(intercept, slope, rows[focalBase + 2u + column]);
  }
  (*estimate)[0] = intercept.x + intercept.y;
  var finite = true;
  for (var column = 0u; column < P; column++) {
    finite = finite && isFiniteBits((*estimate)[column]);
  }
  return finite;
}
`}function Ae(){return`
fn getPosition(row: u32) -> vec2f {
  return vec2f(rows[rowsOffset + row * ROW_STRIDE], rows[rowsOffset + row * ROW_STRIDE + 1u]);
}
`}var Q=4,je=32,Me=[`int`,`x1`,`x2`],Ne=[F+.08,.42,.97,.9],$=[F+.08,.08,.97,.34],Pe=k({parameters:N,caption:`Local slope (left); observed variation (bars), shuffled variation (dots), p-values (below).`,createInputs:({random:e,world:t})=>L(e,t,8,F),build(e,n){let r=n.tracts.count,i=e.upload(`positions`,`float32x2`,n.tracts.centers),a=e.upload(`predictors`,`float32`,n.predictors),o=e.allocate(`response`,`float32`,r),s=e.allocate(`bandwidth-parameters`,`float32`,E(Q)),c=e.allocate(`permutation-parameters`,`uint32`,4),l=e.allocate(`coefficients`,`float32`,r*3),u=e.allocate(`selected-bandwidth`,`float32`,2);e.graph.add(new t({positions:i.view,predictors:a.view,predictorCount:2,response:o.view,parameters:s.view,maximumBandwidthCount:Q,maximumNeighborCount:32,refinement:!1,output:{coefficients:l.view,selectedBandwidth:u.view}}));let d=e.allocate(`table`,`float32`,18);e.graph.add(new xe({positions:i.view,predictors:a.view,predictorCount:2,response:o.view,bandwidthParameters:s.view,selectedBandwidth:u.view,coefficients:l.view,parameters:c.view,maximumPermutations:je,maximumBandwidthCount:Q,maximumNeighborCount:32,output:{table:d.view,summary:e.allocate(`summary`,`float32`,V.length).view,standardDeviations:e.allocate(`standard-deviations`,`float32`,99).view}}));let f=e.upload(`marker-positions`,`float32`,Float32Array.from([.5/3,1.5/3,2.5/3]));return{outputs:{mesh:P(e,n),slope:B(e,`local-slope`,l,3,1,r),observed:B(e,`observed`,d,6,0,3),simulated:B(e,`simulated`,d,6,3,3),pseudoP:B(e,`pseudo-p`,d,6,1,3),markerPositions:f,significance:e.upload(`significance`,`float32`,new Float32Array(64).fill(.05))},update:e=>{o.write(z(n,{noise:.3,coefficients:I(n,e.drift)})),s.write(S({bandwidths:[e.bandwidth],kernel:`bisquare`},Q)),c.write(x({seed:7,permutationCount:e.permutationCount}))}}},interaction:A(N,{kind:`pad`,hint:`permutations and bandwidth`,x:`permutationCount`,y:`bandwidth`,decorate:(e,t,{outputs:n,peek:r})=>{let i=r(n.pseudoP);return{readout:`permutationCount ${e.permutationCount} · bandwidth ${e.bandwidth} · p(x1) ${i?i[1].toFixed(2):`-`}`}}}),draw:({inputs:e,outputs:t,world:n,theme:r})=>{let i=j({rectangle:M(n,Ne),x:{categories:Me},y:{range:[0,1],ticks:[.5,1],title:`spatial SD (dot: shuffled)`}}),a=j({rectangle:M(n,$),x:{categories:Me},y:{range:[0,1],ticks:[1],title:`pseudo p`},references:[{value:.05,label:`0.05`}]});return[{layer:`text`,...i.grid},{layer:`text`,...a.grid},...R(e,t.mesh,t.slope,{ramp:`sequential`,range:[0,3.2]}),{layer:`chart`,kind:`bars`,values:t.observed,color:[.55,.65,.95,.9],range:[0,1],rectangle:Ne},{layer:`chart`,kind:`scatter`,values:t.simulated,xValues:t.markerPositions,xRange:[0,1],range:[0,1],color:[...r.ink,.95],radius:5,rectangle:Ne},{layer:`chart`,kind:`bars`,values:t.pseudoP,range:[0,1],color:[.55,.65,.95,.9],rectangle:$},{layer:`chart`,kind:`line`,values:t.significance,range:[0,1],color:[1,.55,.3,.9],radius:1,rectangle:$},{layer:`text`,...i},{layer:`text`,...a}]}});export{Pe as default};