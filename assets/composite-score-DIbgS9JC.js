import{d as e}from"./construction-snapshot-DoJVhTks.js";import{t}from"./gpu-sort-DJW-ayr2.js";import{l as n,n as r,r as i}from"./analysis-validation-error-CvcPbFHS.js";import{s as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{C as o,O as s,_ as c,j as l,w as u}from"./gpu-contributor-utils-OuVhDNj4.js";import{c as d,r as f}from"./fixed-point-accumulator-UHrsJ1AF.js";import{t as p}from"./finite-mean-wgsl-BLGvSKXq.js";import{t as ee}from"./float32-scale-down-wgsl-CdKr8KpA.js";import{n as te}from"./symmetric-eigen-wgsl-BFMWUdez.js";import{a as m,m as h,p as g,r as _,t as v,u as y}from"./wgsl-common-BKrfDSni.js";import{a as ne,i as b}from"./graph-chunk-dispatch-DLy3DHz3.js";import{n as x}from"./define-run-CmSjKmXo.js";import{c as S,d as C,o as w,s as T}from"./pointer-overlay-BrluZLp7.js";import{u as E}from"./inputs-whB07slW.js";import{C as D}from"./helpers-Drz5mMx0.js";import{eg as O}from"./entry-preview-BpX85BBF.js";var k=2**-100,A=1e-7,j=1e-5,M=1e-4,N={"min-max":0,"z-score":1,rank:2},P={"weighted-sum":0,"weighted-geometric-mean":1,"principal-component":2};function F(e,t=new Float32Array(36)){let n=`composite-score`;i(n,t.length>=36,`target must hold at least 36 float32 elements`);let{weights:a,directions:o}=e,s=a.length,c=o?o.length:0;for(let[e,t]of[[`weights.length`,s],[`directions.length`,c]])i(n,Number.isInteger(t)&&t>=0&&t<=16,`${e} must be a nonnegative integer at most 16`);let l=e.epsilon??1e-6,u=typeof l==`number`?Math.fround(l):NaN;i(n,Number.isFinite(u)&&u>0,`epsilon must be finite and positive in float32`);let d=e.scaler??`min-max`,f=e.aggregation??`weighted-sum`;r(n,`scaler`,d,Object.keys(N)),r(n,`aggregation`,f,Object.keys(P));let p=new Float32Array(36);p[0]=N[d],p[1]=P[f],p[2]=u;for(let e=0;e<16;e++){let t=e<s?a[e]:0,r=typeof t==`number`?Math.fround(t):NaN;i(n,Number.isFinite(r),`weights[${e}] must be finite in float32`),i(n,f!==`weighted-geometric-mean`||t>=0,`weights[${e}] must be non-negative for weighted-geometric-mean`),i(n,t===0||r!==0,`weights[${e}] must remain nonzero in float32 when supplied as nonzero`),i(n,t===0||Math.abs(r)>=k,`weights[${e}] must be zero or have a float32 magnitude of at least 2^-100`),p[4+e]=r;let l=o&&e<c?o[e]:1;p[20+e]=l<0?-1:1}return t.set(p),t}var I=4294967295,L=2147483648,R=`GPUCompositeScore`,z=256,B=256,V=class{id;props;rowCount;constructor(e){this.id=e.id??`composite-score`,this.props=e;let t=this.id,{indicatorCount:n,output:r}=e;if(c(t,`indicatorCount`,n,1,16),l(e.indicators,[`float32`],`${t} indicators`),e.indicators.length%n!==0)throw Error(`${t} indicators length must be a multiple of indicatorCount`);if(this.rowCount=e.indicators.length/n,s(t,`indicators length`,e.indicators.length,I),e.enableRank&&s(t,`values rows with enableRank`,this.rowCount,L),this.rowCount<1)throw Error(`${t} needs at least one row`);if(e.mask&&(l(e.mask,[`uint32`],`${t} mask`),e.mask.length!==this.rowCount))throw Error(`${t} mask length must equal the row count`);if(l(e.parameters,[`float32`],`${t} parameters`),e.parameters.length<36)throw Error(`${t} parameters must hold 36 float32 values`);let i=[[`score`,this.rowCount],[`scaled`,this.rowCount*n],[`columnStatistics`,n*4],[`loadings`,n],[`principalComponentSummary`,3]];for(let[e,n]of i){let i=r[e];if(!i){if(e===`score`)throw Error(`${t} output.score is required`)}else if(l(i,[`float32`],`${t} output.${e}`),i.length<n)throw Error(`${t} output.${e} must hold at least ${n} values`)}if((r.loadings||r.principalComponentSummary)&&!e.enablePrincipalComponent)throw Error(`${t} principal-component outputs need enablePrincipalComponent`);{let e=r,n=[[r.loadings,r.principalComponentSummary],[r.columnStatistics,r.loadings,r.score,r.scaled]];b(t,e,{separateDispatches:!0});for(let r of n)b(t,Object.fromEntries(r.map((t,n)=>[Object.entries(e).find(([,e])=>e===t)?.[0]??String(n),t])))}u(t,i.map(([e])=>r[e]),[e.indicators,e.mask,e.parameters])}getCommandNodes(r){let{props:i,id:c,rowCount:l}=this,{output:u,indicatorCount:m,parameters:h,indicators:_}=i;ne(r,c,{indicators:_,mask:i.mask,parameters:h,...u});let v=!!i.enableRank,y=!!i.enablePrincipalComponent,b=Math.ceil(l/z),x=y?m*m:m,S=y?m*(m+1)/2:m;for(let[e,t]of Object.entries({rowValid:l+2*m,tileSums:b*m*3,tileCounts:b,tileMoments:b*S,moments:x,columnStatistics:m*4,loadings:y?m:0,principalComponentSummary:y?3:0,ranks:v?l*m:0,sortRows:v?l:0,scalars:1}))t>0&&(o(r.device,c,`${e} scratch`,t*4,`reduce rows or indicatorCount`),s(c,`${e} scratch byteLength`,t*4,r.device.limits.maxBufferSize));let C=(t,n,i)=>e(r,`${c}-${t}`,n,Math.max(i,1)),w=C(`row-valid`,`uint32`,l+2*m),T=C(`valid-count`,`uint32`,1),E=C(`tile-sums`,`float32`,b*m*3),D=new n(E.buffer,{format:`uint32`,length:E.length,byteOffset:0,byteStride:4,rowByteLength:4}),O=C(`tile-min-keys`,`uint32`,b*m),k=C(`tile-max-keys`,`uint32`,b*m),N=C(`tile-counts`,`uint32`,b),P=y?m*(m+1)/2:m,F=C(`tile-moments`,`float32`,b*P),I=C(`moments`,`float32`,x),L=u.columnStatistics??C(`column-statistics`,`float32`,m*4),V=y?u.loadings??C(`loadings`,`float32`,m):void 0,J=v?C(`ranks`,`float32`,l*m):void 0,Y=(e,t,n)=>({name:e,view:t,type:n,access:`read`}),X=(e,t,n)=>({name:e,view:t,type:n,access:`read_write`}),Z=`const COLUMN_COUNT: u32 = ${m}u;
const ROW_COUNT: u32 = ${l}u;
const TILE_ROWS: u32 = ${z}u;
const TILE_COUNT: u32 = ${b}u;
const MOMENT_COUNT: u32 = ${x}u;
const PAIR_COUNT: u32 = ${P}u;
const FULL_MOMENTS: bool = ${y};
const MAXIMUM_COLUMNS: u32 = 16u;
${H}`,Q=[];if(Q.push(a(r,{id:`${c}-validate`,operation:R,variant:`validate`,bindings:[Y(`indicators`,_,`f32`),...i.mask?[Y(`rowMask`,i.mask,`u32`)]:[],X(`rowValid`,w,`u32`)],invocationCount:l,declarations:Z,body:`var isValid = true;
  ${i.mask?`isValid = rowMask[rowMaskOffset + index] != 0u;`:``}
  let base = indicatorsOffset + index * COLUMN_COUNT;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    if (!isFiniteBits(indicators[base + column])) {
      isValid = false;
    }
  }
  rowValid[rowValidOffset + index] = select(0u, 1u, isValid);`})),Q.push(a(r,{id:`${c}-tile-sums`,operation:R,variant:`tile-sums`,bindings:[Y(`indicators`,_,`f32`),Y(`rowValid`,w,`u32`),X(`tileSums`,E,`f32`),X(`tileMinKeys`,O,`u32`),X(`tileMaxKeys`,k,`u32`),X(`tileCounts`,N,`u32`)],invocationCount:b*m,declarations:Z,body:`let tile = index / COLUMN_COUNT;
  let column = index % COLUMN_COUNT;
  let firstRow = tile * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var sum = 0.0;
  var count = 0u;
  var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let value = indicators[indicatorsOffset + row * COLUMN_COUNT + column];
      sum = sum + value;
      count = count + 1u;
      let key = getOrderedKey(value);
      minimumKey = min(minimumKey, key);
      maximumKey = max(maximumKey, key);
    }
  }
  tileSums[tileSumsOffset + index] = sum;
  tileMinKeys[tileMinKeysOffset + index] = minimumKey;
  tileMaxKeys[tileMaxKeysOffset + index] = maximumKey;
  if (column == 0u) {
    tileCounts[tileCountsOffset + tile] = count;
  }`})),Q.push(a(r,{id:`${c}-means`,operation:R,variant:`means`,bindings:[Y(`tileSums`,E,`f32`),Y(`tileMinKeys`,O,`u32`),Y(`tileMaxKeys`,k,`u32`),Y(`tileCounts`,N,`u32`),X(`validCount`,T,`u32`),X(`rowValid`,w,`u32`),X(`statistics`,L,`f32`)],invocationCount:m*B,workgroupSize:B,guardIndex:!1,declarations:`${Z}
var<workgroup> laneCounts: array<u32, ${B}>;
var<workgroup> laneSums: array<f32, ${B}>;
var<workgroup> laneMinimumKeys: array<u32, ${B}>;
var<workgroup> laneMaximumKeys: array<u32, ${B}>;`,body:`let column = workgroupIndex;
  let lane = localInvocationIndex;
  var count = 0u;
  var sum = 0.0;
  var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  for (var tile = lane; tile < TILE_COUNT; tile += ${B}u) {
    count = count + tileCounts[tileCountsOffset + tile];
    sum = sum + tileSums[tileSumsOffset + tile * COLUMN_COUNT + column];
    minimumKey = min(minimumKey, tileMinKeys[tileMinKeysOffset + tile * COLUMN_COUNT + column]);
    maximumKey = max(maximumKey, tileMaxKeys[tileMaxKeysOffset + tile * COLUMN_COUNT + column]);
  }
  laneCounts[lane] = count;
  laneSums[lane] = sum;
  laneMinimumKeys[lane] = minimumKey;
  laneMaximumKeys[lane] = maximumKey;
  workgroupBarrier();
  for (var stride = ${B/2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      laneCounts[lane] = laneCounts[lane] + laneCounts[lane + stride];
      laneSums[lane] = laneSums[lane] + laneSums[lane + stride];
      laneMinimumKeys[lane] = min(laneMinimumKeys[lane], laneMinimumKeys[lane + stride]);
      laneMaximumKeys[lane] = max(laneMaximumKeys[lane], laneMaximumKeys[lane + stride]);
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let totalCount = laneCounts[0];
    if (column == 0u) {
      validCount[validCountOffset] = totalCount;
    }
    let nan = getNaN();
    let hasRows = totalCount != 0u;
    let base = statisticsOffset + column * 4u;
    let minimum = decodeOrderedKey(laneMinimumKeys[0]);
    let maximum = decodeOrderedKey(laneMaximumKeys[0]);
    // The float32 running sum drifts at large offsets (256 copies of 1e7 average to 9999980), so
    // the mean is held inside [minimum, maximum]: a constant column gets its value exactly and
    // therefore a zero deviation and zero standardized scores.
    let mean = select(clamp(laneSums[0] / f32(max(totalCount, 1u)), minimum, maximum), minimum, minimum == maximum);
    statistics[base] = select(nan, minimum, hasRows);
    statistics[base + 1u] = select(nan, maximum, hasRows);
    statistics[base + 2u] = select(nan, mean, hasRows);
    // A close same-sign column uses an endpoint so subtraction preserves small differences.
    // A wide or sparse column uses zero, avoiding many large artificial offset terms.
    var reference = 0.0;
    if (minimum > 0.0 && minimum >= maximum * 0.5) { reference = minimum; }
    if (maximum < 0.0 && maximum <= minimum * 0.5) { reference = maximum; }
    if (minimum == maximum) { reference = minimum; }
    rowValid[rowValidOffset + ROW_COUNT + 2u * column] = bitcast<u32>(reference);
    rowValid[rowValidOffset + ROW_COUNT + 2u * column + 1u] = 0u;
  }`})),Q.push(a(r,{id:`${c}-tile-centered-sums`,operation:R,variant:`tile-centered-sums`,bindings:[Y(`indicators`,_,`f32`),Y(`rowValid`,w,`u32`),Y(`statistics`,L,`f32`),X(`tileSums`,D,`u32`)],invocationCount:b*m,declarations:`${Z}
${f}`,body:`let tile = index / COLUMN_COUNT;
  let column = index % COLUMN_COUNT;
  let base = statisticsOffset + column * 4u;
  let reference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column]);
  let exponent = max(getFixedPointExponentBits(statistics[base]), getFixedPointExponentBits(statistics[base + 1u]));
  let unitExponent = getFixedPointUnitExponent(exponent, ${d(l)}u);
  let firstRow = tile * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var sum = vec3<u32>(0u);
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let difference = indicators[indicatorsOffset + row * COLUMN_COUNT + column] - reference;
      sum = addFixedPoint(sum, quantizeFixedPoint(difference, unitExponent));
    }
  }
  tileSums[tileSumsOffset + 3u * index] = sum.x;
  tileSums[tileSumsOffset + 3u * index + 1u] = sum.y;
  tileSums[tileSumsOffset + 3u * index + 2u] = sum.z;`})),Q.push(a(r,{id:`${c}-centered-means`,operation:R,variant:`centered-means`,bindings:[Y(`tileSums`,D,`u32`),Y(`validCount`,T,`u32`),X(`statistics`,L,`f32`),X(`rowValid`,w,`u32`)],invocationCount:m*B,workgroupSize:B,guardIndex:!1,declarations:`${Z}
${f}
${p}
var<workgroup> laneSums: array<vec3<u32>, ${B}>;`,body:`let column = workgroupIndex;
  let lane = localInvocationIndex;
  var sum = vec3<u32>(0u);
  for (var tile = lane; tile < TILE_COUNT; tile += ${B}u) {
    let base = tileSumsOffset + 3u * (tile * COLUMN_COUNT + column);
    sum = addFixedPoint(sum, vec3<u32>(tileSums[base], tileSums[base + 1u], tileSums[base + 2u]));
  }
  laneSums[lane] = sum;
  workgroupBarrier();
  for (var stride = ${B/2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) { laneSums[lane] = addFixedPoint(laneSums[lane], laneSums[lane + stride]); }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let count = validCount[validCountOffset];
    let base = statisticsOffset + column * 4u;
    let minimum = statistics[base];
    let maximum = statistics[base + 1u];
    let exponent = max(getFixedPointExponentBits(minimum), getFixedPointExponentBits(maximum));
    let unitExponent = getFixedPointUnitExponent(exponent, ${d(l)}u);
    let reference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column]);
    let meanOffset = getFiniteFixedPointMean(laneSums[0], unitExponent, count);
    rowValid[rowValidOffset + ROW_COUNT + 2u * column + 1u] = bitcast<u32>(meanOffset);
    statistics[base + 2u] = select(getNaN(), clamp(reference + meanOffset, minimum, maximum), count != 0u);
  }`})),Q.push(a(r,{id:`${c}-tile-moments`,operation:R,variant:y?`tile-covariance`:`tile-variance`,bindings:[Y(`indicators`,_,`f32`),Y(`rowValid`,w,`u32`),X(`tileMoments`,F,`f32`)],invocationCount:b*P,declarations:`${Z}
${G}`,body:`let tile = index / PAIR_COUNT;
  let pair = index % PAIR_COUNT;
  var left = pair;
  var right = pair;
  if (FULL_MOMENTS) {
    // Unrank the upper-triangle pair index into (left <= right).
    left = 0u;
    var remaining = pair;
    while (remaining >= COLUMN_COUNT - left) {
      remaining = remaining - (COLUMN_COUNT - left);
      left = left + 1u;
    }
    right = left + remaining;
  }
  let leftMean = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * left + 1u]);
  let rightMean = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * right + 1u]);
  let leftReference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * left]);
  let rightReference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * right]);
  let firstRow = tile * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var sum = 0.0;
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let base = indicatorsOffset + row * COLUMN_COUNT;
      let leftDeviation = getCompositeDeviation(indicators[base + left], leftReference, leftMean);
      let rightDeviation = getCompositeDeviation(indicators[base + right], rightReference, rightMean);
      sum = sum + leftDeviation * rightDeviation;
    }
  }
  tileMoments[tileMomentsOffset + index] = sum;`})),Q.push(a(r,{id:`${c}-moments`,operation:R,variant:`moments`,bindings:[Y(`tileMoments`,F,`f32`),Y(`validCount`,T,`u32`),X(`moments`,I,`f32`),X(`statistics`,L,`f32`)],invocationCount:x*B,workgroupSize:B,guardIndex:!1,declarations:`${Z}
var<workgroup> laneSums: array<f32, ${B}>;`,body:`let momentIndex = workgroupIndex;
  let lane = localInvocationIndex;
  var pair = momentIndex;
  if (FULL_MOMENTS) {
    // Mirror the lower triangle onto the upper one; the products commute, so this is exact.
    let first = momentIndex / COLUMN_COUNT;
    let second = momentIndex % COLUMN_COUNT;
    let low = min(first, second);
    let high = max(first, second);
    pair = low * COLUMN_COUNT - (low * (low - 1u)) / 2u + (high - low);
  }
  var sum = 0.0;
  for (var tile = lane; tile < TILE_COUNT; tile += ${B}u) {
    sum = sum + tileMoments[tileMomentsOffset + tile * PAIR_COUNT + pair];
  }
  laneSums[lane] = sum;
  workgroupBarrier();
  for (var stride = ${B/2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      laneSums[lane] = laneSums[lane] + laneSums[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let count = validCount[validCountOffset];
    let moment = select(getNaN(), laneSums[0] / f32(max(count, 1u)), count != 0u);
    moments[momentsOffset + momentIndex] = moment;
    var column = momentIndex;
    var isDiagonal = true;
    if (FULL_MOMENTS) {
      column = momentIndex / COLUMN_COUNT;
      isDiagonal = column == momentIndex % COLUMN_COUNT;
    }
    if (isDiagonal) {
      statistics[statisticsOffset + column * 4u + 3u] = select(sqrt(max(moment, 0.0)), moment, isNanBits(moment));
    }
  }`})),y&&V){let e=u.principalComponentSummary??C(`principal-component-summary`,`float32`,3);Q.push(a(r,{id:`${c}-principal-component`,operation:R,variant:`principal-component`,bindings:[Y(`moments`,I,`f32`),Y(`params`,h,`f32`),X(`loadings`,V,`f32`),X(`summary`,e,`f32`)],invocationCount:1,declarations:`${Z}
${g}
${te(16)}
const INVERSE_SQRT_TWO: f32 = 0.70710678118654752;
const JACOBI_MAXIMUM_SWEEPS: u32 = 24u;
const JACOBI_TOLERANCE: f32 = ${A};
const POLISH_STEPS: u32 = 4u;
const ZERO_SUM_TOLERANCE: f32 = ${j};
const LOADING_TIE_TOLERANCE: f32 = ${M};`,body:U}))}if(v&&J){let e=C(`sort-keys`,`uint32`,l),n=C(`sort-rows`,`uint32`,l),i=C(`sorted-keys`,`uint32`,l),o=C(`sorted-rows`,`uint32`,l),s=C(`rank-column`,`uint32`,1);Q.push(a(r,{id:`${c}-rank-reset`,operation:R,variant:`rank-reset`,bindings:[X(`rankColumnState`,s,`u32`)],invocationCount:1,body:`rankColumnState[rankColumnStateOffset] = 0u;`}));for(let u=0;u<m;u++)Q.push(a(r,{id:`${c}-rank-keys-${u}`,operation:R,variant:`rank-keys`,bindings:[Y(`indicators`,_,`f32`),Y(`rowValid`,w,`u32`),X(`sortKeys`,e,`u32`),X(`sortRows`,n,`u32`),Y(`rankColumnState`,s,`u32`)],invocationCount:l,declarations:Z,body:`let rankColumn = rankColumnState[rankColumnStateOffset];
  let isValid = rowValid[rowValidOffset + index] != 0u;
  let value = indicators[indicatorsOffset + index * COLUMN_COUNT + rankColumn];
  // Finite keys are below 0xff800000, so excluded rows sort after every included row; -0 ranks as +0.
  sortKeys[sortKeysOffset + index] = select(0xffffffffu, getOrderedKey(select(value, 0.0, value == 0.0)), isValid);
  sortRows[sortRowsOffset + index] = index;`})),Q.push(...new t({id:`${c}-rank-sort-${u}`,keys:e,values:n,outputKeys:i,outputValues:o,keyBits:32}).getCommandNodes(r)),Q.push(a(r,{id:`${c}-rank-scatter-${u}`,operation:R,variant:`rank-scatter`,bindings:[Y(`sortedKeys`,i,`u32`),Y(`sortedRows`,o,`u32`),Y(`validCount`,T,`u32`),X(`ranks`,J,`f32`),Y(`rankColumnState`,s,`u32`)],invocationCount:l,declarations:Z,body:W})),Q.push(a(r,{id:`${c}-rank-advance-${u}`,operation:R,variant:`rank-advance`,bindings:[X(`rankColumnState`,s,`u32`)],invocationCount:1,declarations:`const COLUMN_COUNT: u32 = ${m}u;`,body:`rankColumnState[rankColumnStateOffset] = (rankColumnState[rankColumnStateOffset] + 1u) % COLUMN_COUNT;`}))}let $=!!u.scaled;return Q.push(a(r,{id:`${c}-score`,operation:R,variant:`score`,bindings:[Y(`indicators`,_,`f32`),Y(`rowValid`,w,`u32`),X(`statistics`,L,`f32`),Y(`params`,h,`f32`),...J?[Y(`ranks`,J,`f32`)]:[],...V?[X(`loadings`,V,`f32`)]:[],...u.scaled?[X(`scaledOut`,u.scaled,`f32`)]:[],X(`score`,u.score,`f32`)],invocationCount:l,declarations:`${Z}
${ee}
${G}
${K}
const HAS_RANK: bool = ${v};
const HAS_PRINCIPAL_COMPONENT: bool = ${y};`,body:q({hasRanks:v,hasLoadings:!!V,hasScaled:$})})),Q}},H=`
${_}

${h}

${y}

${m}

${v}
`,U=`let directionBase = paramsOffset + 4u + MAXIMUM_COLUMNS;
  var deviations: array<f32, 16>;
  var nonConstant = 0.0;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let variance = moments[momentsOffset + column * COLUMN_COUNT + column];
    let isUsable = variance > 0.0;
    deviations[column] = select(0.0, sqrt(max(variance, 0.0)), isUsable);
    nonConstant = nonConstant + select(0.0, 1.0, isUsable);
  }
  var correlation: array<f32, 256>;
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let scale = deviations[row] * deviations[column];
      let sign = select(-1.0, 1.0, params[directionBase + row] >= 0.0) *
        select(-1.0, 1.0, params[directionBase + column] >= 0.0);
      var value = 0.0;
      if (scale > 0.0) {
        value = sign * moments[momentsOffset + row * COLUMN_COUNT + column] / scale;
      }
      correlation[row * COLUMN_COUNT + column] = value;
    }
  }
  // The first eigenvector. A power iteration is not used: it cannot separate two leading
  // eigenvalues that are close (a correlation of -0.01 between two indicators leaves 64 steps
  // from any start between the two eigenvectors), and its start can be an exact eigenvector of
  // the wrong eigenvalue.
  var vector: array<f32, 16>;
  var product: array<f32, 16>;
  if (COLUMN_COUNT == 2u && nonConstant == 2.0) {
    // Two indicators: [[1, r], [r, 1]] has the eigenpairs (1 + r, (1, 1) / sqrt(2)) and
    // (1 - r, (1, -1) / sqrt(2)) for every r. With r exactly 0 the two tie and (1, 1) is taken.
    vector[0] = INVERSE_SQRT_TWO;
    vector[1] = select(-INVERSE_SQRT_TWO, INVERSE_SQRT_TWO, correlation[1] >= 0.0);
  } else if (nonConstant > 0.0) {
    // Cyclic Jacobi rotations (the shared symmetric eigen decomposition), which resolve close
    // and repeated eigenvalues. It works on a copy with its own stride and destroys it.
    var working: array<f32, 256>;
    var eigenvectors: array<f32, 256>;
    for (var row = 0u; row < COLUMN_COUNT; row++) {
      for (var column = 0u; column < COLUMN_COUNT; column++) {
        working[row * MAXIMUM_COLUMNS + column] = correlation[row * COLUMN_COUNT + column];
      }
    }
    let eigen = getSymmetricEigen_16(
      &working,
      &eigenvectors,
      COLUMN_COUNT,
      JACOBI_MAXIMUM_SWEEPS,
      JACOBI_TOLERANCE
    );
    // Eigenvalues ascend: the last column is the first principal component. A non-finite
    // correlation (no included row) leaves no decomposition and gives NaN loadings.
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      vector[column] = select(
        eigenvectors[column * MAXIMUM_COLUMNS + COLUMN_COUNT - 1u],
        getNaN(),
        eigen.status == 1u
      );
    }
    // A few power steps from the Jacobi vector remove the float32 rounding the rotations leave
    // in the other eigen-directions; they start at the answer, so they need no convergence.
    for (var step = 0u; step < POLISH_STEPS; step++) {
      var norm = 0.0;
      for (var row = 0u; row < COLUMN_COUNT; row++) {
        var sum = 0.0;
        for (var column = 0u; column < COLUMN_COUNT; column++) {
          sum = sum + correlation[row * COLUMN_COUNT + column] * vector[column];
        }
        product[row] = sum;
        norm = norm + sum * sum;
      }
      norm = sqrt(norm);
      if (!(norm > 0.0)) {
        break;
      }
      for (var row = 0u; row < COLUMN_COUNT; row++) {
        vector[row] = product[row] / norm;
      }
    }
  }
  // Sign: the sum of the loadings is positive. When the sum is zero to rounding (always the case
  // for two indicators with a negative correlation), the first loading that ties the largest
  // magnitude is positive, so that rounding does not decide the sign of every score.
  var total = 0.0;
  var absoluteTotal = 0.0;
  var largestMagnitude = 0.0;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    total = total + vector[column];
    absoluteTotal = absoluteTotal + abs(vector[column]);
    largestMagnitude = max(largestMagnitude, abs(vector[column]));
  }
  var leading = 0u;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    if (abs(vector[column]) >= largestMagnitude * (1.0 - LOADING_TIE_TOLERANCE)) {
      leading = column;
      break;
    }
  }
  let isZeroSum = abs(total) <= ZERO_SUM_TOLERANCE * absoluteTotal;
  let orientation = select(
    -1.0,
    1.0,
    (!isZeroSum && total > 0.0) || (isZeroSum && vector[leading] >= 0.0)
  );
  var eigenvalue = 0.0;
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    vector[row] = orientation * vector[row];
  }
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    var sum = 0.0;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      sum = sum + correlation[row * COLUMN_COUNT + column] * vector[column];
    }
    product[row] = sum;
    eigenvalue = eigenvalue + vector[row] * sum;
  }
  var residual = 0.0;
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    let difference = product[row] - eigenvalue * vector[row];
    residual = residual + difference * difference;
    loadings[loadingsOffset + row] = vector[row];
  }
  let nan = getNaN();
  let hasVariance = nonConstant > 0.0;
  summary[summaryOffset] = select(nan, eigenvalue, hasVariance);
  summary[summaryOffset + 1u] = select(nan, eigenvalue / max(nonConstant, 1.0), hasVariance);
  summary[summaryOffset + 2u] = select(nan, sqrt(residual), hasVariance);`,W=`let rankColumn = rankColumnState[rankColumnStateOffset];
  let count = validCount[validCountOffset];
  if (index >= count) {
    return;
  }
  let key = sortedKeys[sortedKeysOffset + index];
  var low = 0u;
  var high = index;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] < key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let first = low;
  low = index;
  high = count;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] <= key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let last = low - 1u;
  let averageRank = 0.5 * (f32(first) + f32(last));
  let percentile = select(0.5, averageRank / f32(max(count, 2u) - 1u), count > 1u);
  let row = sortedRows[sortedRowsOffset + index];
  ranks[ranksOffset + row * COLUMN_COUNT + rankColumn] = percentile;`,G=`
fn getCompositeDeviation(value: f32, reference: f32, meanOffset: f32) -> f32 {
  let bits = bitcast<u32>(value - reference);
  let magnitude = bitcast<f32>(bits & 0x7fffffffu);
  if ((bits & 0x80000000u) != 0u) { return -magnitude - meanOffset; }
  return magnitude - meanOffset;
}
`,K=`
fn scaleCompositeMinMax(value: f32, minimum: f32, maximum: f32) -> f32 {
  // Leave room for a finite span and a normal reciprocal in the large endpoint path.
  let maximumMagnitude = max(bitcast<u32>(minimum) & 0x7fffffffu, bitcast<u32>(maximum) & 0x7fffffffu);
  if (maximumMagnitude >= 0x7e000000u && maximumMagnitude < 0x7f800000u) {
    let scaledMinimum = scaleDownFloat32(minimum, 3u);
    let scaledRange = scaleDownFloat32(maximum, 3u) - scaledMinimum;
    return select(0.0, (scaleDownFloat32(value, 3u) - scaledMinimum) / scaledRange, scaledRange > 0.0);
  }
  let range = maximum - minimum;
  return select(0.0, (value - minimum) / range, range > 0.0);
}
`;function q(e){let{hasRanks:t,hasLoadings:n,hasScaled:r}=e;return`let nan = getNaN();
  let isValid = rowValid[rowValidOffset + index] != 0u;
  let scaler = u32(params[paramsOffset]);
  let aggregation = u32(params[paramsOffset + 1u]);
  let epsilon = params[paramsOffset + 2u];
  let weightBase = paramsOffset + 4u;
  let directionBase = paramsOffset + 4u + MAXIMUM_COLUMNS;
  let base = indicatorsOffset + index * COLUMN_COUNT;
  let isPrincipal = aggregation == 2u;
  var isSupported = isValid && aggregation <= 2u && scaler <= 2u;
  if (scaler == 2u && !isPrincipal && !HAS_RANK) {
    isSupported = false;
  }
  if (isPrincipal && !HAS_PRINCIPAL_COMPONENT) {
    isSupported = false;
  }
  var weightShift = 0u;
  if (!isPrincipal) {
    var largestExponent = 0u;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let exponent = (bitcast<u32>(params[weightBase + column]) >> 23u) & 0xffu;
      largestExponent = max(largestExponent, exponent);
    }
    // Leave 23 exponent bits of headroom for up to 16 products with z-scores
    // (bounded by sqrt(row count) before rounding) or the logarithm of a positive f32.
    // Shift only by the excess to retain small weights when the magnitudes differ.
    let maximumExponent = 127u + 104u;
    weightShift = max(largestExponent, maximumExponent) - maximumExponent;
  }
  var weightedSum = 0.0;
  var weightTotal = 0.0;
  var logSum = 0.0;
  var positiveWeightTotal = 0.0;
  var projection = 0.0;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let value = indicators[base + column];
    let statisticBase = statisticsOffset + column * 4u;
    let isReversed = params[directionBase + column] < 0.0;
    var scaled = 0.0;
    if (isPrincipal || scaler == 1u) {
      let deviation = statistics[statisticBase + 3u];
      let reference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column]);
      let meanOffset = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column + 1u]);
      scaled = select(0.0, getCompositeDeviation(value, reference, meanOffset) / deviation, deviation > 0.0);
      scaled = select(scaled, -scaled, isReversed);
    } else {
      if (scaler == 0u) {
        scaled = scaleCompositeMinMax(value, statistics[statisticBase], statistics[statisticBase + 1u]);
      } else {
        ${t?`scaled = ranks[ranksOffset + index * COLUMN_COUNT + column];`:``}
      }
      scaled = select(scaled, 1.0 - scaled, isReversed);
    }
    ${r?`scaledOut[scaledOutOffset + index * COLUMN_COUNT + column] = select(nan, scaled, isSupported);`:``}
    let weight = params[weightBase + column];
    var scaledWeight = weight;
    if (weightShift != 0u) {
      scaledWeight = scaleDownFloat32(weight, weightShift);
    }
    weightedSum = weightedSum + scaledWeight * scaled;
    weightTotal = weightTotal + abs(scaledWeight);
    if (weight > 0.0) {
      let shifted = scaled + epsilon;
      logSum = logSum + scaledWeight * select(nan, log(shifted), shifted > 0.0);
      positiveWeightTotal = positiveWeightTotal + scaledWeight;
    }
    ${n?`projection = projection + loadings[loadingsOffset + column] * scaled;`:``}
  }
  var result = nan;
  if (isSupported) {
    if (aggregation == 0u) {
      result = select(nan, weightedSum / weightTotal, weightTotal > 0.0);
    } else if (aggregation == 1u) {
      result = select(nan, exp(logSum / positiveWeightTotal), positiveWeightTotal > 0.0);
    } else {
      result = projection;
    }
  }
  score[scoreOffset + index] = result;`}var J=[`min-max`,`z-score`,`rank`],Y=[`poverty`,`unemployment`,`age 65+`,`population`],X=[`weighted-sum`,`weighted-geometric-mean`,`principal-component`];function Z(e,t){return J[e]===`z-score`||X[t]===`principal-component`?{ramp:`diverging`,range:[-2,2]}:{ramp:`sequential`,range:[0,.7]}}function Q({random:e,world:t}){let n=E(e,t,14,.1),r=new Float32Array(n.count*4);for(let e=0;e<n.count;e++)r[e*4]=n.povertyShare[e],r[e*4+1]=n.unemploymentShare[e],r[e*4+2]=n.age65[e]/n.population[e],r[e*4+3]=n.population[e];return{tracts:n,indicators:r,world:t}}var $=x({parameters:O,caption:`Composite of poverty, unemployment, older population share and population size; the dots show the weighted indicator.`,createInputs:Q,build(e,t){let{tracts:n}=t,r=e.upload(`indicators`,`float32`,t.indicators),i=e.allocate(`parameters`,`float32`,36),a=e.allocate(`score`,`float32`,n.count);e.graph.add(new V({indicators:r.view,indicatorCount:4,enableRank:!0,enablePrincipalComponent:!0,parameters:i.view,output:{score:a.view}}));let o=e.allocate(`indicator`,`float32`,n.count);return{outputs:{...D(e,n),score:a,centers:e.upload(`centers`,`float32x2`,n.centers),indicator:o},update:e=>{let r=[1,1,1,1];r[e.indicator]=e.weight,i.write(F({scaler:J[e.scaler],aggregation:X[e.aggregation],weights:r,directions:[1,1,1,1]}));let a=Float32Array.from({length:n.count},(n,r)=>t.indicators[r*4+e.indicator]),s=a.reduce((e,t)=>Math.min(e,t),1/0),c=a.reduce((e,t)=>Math.max(e,t),-1/0);o.write(a.map(e=>(e-s)/(c-s||1)))}}},rebuildOn:[],interaction:{kind:`aim`,hint:`aim at an indicator`,rest:({world:e})=>{let t=e.height*.45,n=T(O,`weight`);return[.5+t*((n.default-n.min)/(n.max-n.min))/e.width,.5]},resolve(e,{world:t,values:n}){let r=t.height*.45,i=[t.width/2,t.height/2],a=e.x-i[0],o=e.y-i[1],s=(90-Math.atan2(o,a)*180/Math.PI+360)%360,c=T(O,`indicator`),l=T(O,`weight`),u={weight:C(l,l.min+w(Math.hypot(a,o)/r,0,1)*(l.max-l.min))};Math.hypot(a,o)>r*.06&&(u.indicator=C(c,Math.floor((s+45)%360/90)));let d={...n,...u},f=r*.3;return{values:u,glyphs:[{shape:`line`,from:[i[0],i[1]+f],to:[i[0],i[1]+r*.9],dashed:!0},{shape:`line`,from:[i[0]+f,i[1]],to:[i[0]+r*.9,i[1]],dashed:!0},{shape:`line`,from:[i[0],i[1]-f],to:[i[0],i[1]-r*.9],dashed:!0},{shape:`line`,from:[i[0]-f,i[1]],to:[i[0]-r*.9,i[1]],dashed:!0},{shape:`arrow`,from:i,to:[e.x,e.y]},{shape:`dot`,at:i}],readout:`weights[${Y[d.indicator]}] ${S(d.weight)} · others 1`}}},draw:({inputs:e,outputs:t,values:n})=>[{layer:`polygons`,positions:t.vertices,indices:t.indices,owners:t.owners,values:t.score,triangleCount:e.tracts.triangleCount,...Z(n.scaler,n.aggregation)},{layer:`lines`,context:!0,segments:t.outline,count:e.tracts.outlineCount},{layer:`dots`,context:!0,positions:t.centers,values:t.indicator,range:[0,1],radius:3}]});export{$ as default};