import{n as e,t}from"./gpu-trajectory-locations-CIu34RhU.js";import{c as n,d as r,f as i,l as a,n as o,r as s,s as c,t as l,u}from"./movement-_Ltf_jN0.js";import{r as d}from"./analysis-validation-error-CvcPbFHS.js";import{d as f,n as p}from"./construction-snapshot-DoJVhTks.js";import{r as m}from"./wgsl-common-BKrfDSni.js";import{t as h}from"./compensated-sum-wgsl-BN0GHFR_.js";import{a as g,i as _,n as v,r as y}from"./trajectory-binding-validation-wnXxmVgH.js";import{a as b,b as x,h as S}from"./spatial-context-DmS4L1rK.js";import{C,D as w,N as T,O as E,_ as D,j as O,w as k}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as A,t as j,u as M}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as N,f as P,p as F}from"./trajectory-metrics-kernels-BoQp61qN.js";import{t as I}from"./geodesic-wgsl-BfTTZBab.js";import{a as L,t as R}from"./movement-common-CynR-2Ys.js";import{n as z}from"./define-run-CmSjKmXo.js";import{t as B}from"./units-Boef4ppn.js";import{p as V}from"./entry-preview-BpX85BBF.js";function H(e,t,n){return d(e,t===void 0||t===`coordinate-mean`||t===`spherical-mean`,`gyrationCenter must be coordinate-mean or spherical-mean; received ${t}`),d(e,t!==`spherical-mean`||n?.metric===`great-circle`,`gyrationCenter spherical-mean requires a great-circle spatialContext; use coordinate-mean for planar positions`),t??(n?.metric===`great-circle`?`spherical-mean`:`coordinate-mean`)}var U=`GPUMobilityIndicators`,W=Object.freeze({...b,measure:`distance`}),G=16384,K=class{id;props;spatialContext;maximumEntropySequenceRows;constructor(e){let t=p(e,[`id`,`spatialContext`,`trackCount`,`timestamps`,`staypoints`,`triplegs`,`maximumEntropySequenceRows`,`gyrationCenter`,`output`]),n=p(t.staypoints,[`tracks`,`centroids`,`startRows`,`durations`,`locationIds`,`status`]),r=t.triplegs&&p(t.triplegs,[`tracks`,`startRows`,`endRows`,`status`,`staypointFinishRows`]),i=p(t.output,[`radiusOfGyration`,`jumpLengths`,`waitingTimes`,`randomEntropy`,`uncorrelatedEntropy`,`realEntropy`,`homeLocations`,`workLocations`,`trackingQuality`,`status`]),a={...t,staypoints:{...n,status:p(n.status,[`count`,`overflow`,`candidateOverflow`,`locationIterationLimitReached`])},triplegs:r&&{...r,status:p(r.status,[`count`,`overflow`,`candidateOverflow`])},output:{...i,status:i.status&&p(i.status,[`candidateOverflow`,`excludedLocationCount`])}},o={...a,gyrationCenter:H(a.id??`mobility-indicators`,a.gyrationCenter,a.spatialContext)};this.id=o.id??`mobility-indicators`,this.props=o;let s=this.id;this.spatialContext=x(s,o.spatialContext,W);let{staypoints:c,triplegs:l,output:u,timestamps:f}=o;for(let[e,t]of Object.entries(c.status))t&&(O(t,[`uint32`],`${s} staypoints.status.${e}`),d(s,t.length>=1,`staypoints.status.${e} must contain at least one row`));for(let[e,t]of Object.entries(l?.status??{}))t&&(O(t,[`uint32`],`${s} triplegs.status.${e}`),d(s,t.length>=1,`triplegs.status.${e} must contain at least one row`));d(s,o.gyrationCenter!==`spherical-mean`||S(this.spatialContext)!==void 0,`gyrationCenter spherical-mean requires a great-circle spatialContext; use coordinate-mean for planar positions`),D(s,`trackCount`,o.trackCount),O(f,[`float32`,`uint32x2`],`${s} timestamps`),O(c.tracks,[`uint32`],`${s} staypoints.tracks`),O(c.centroids,[`float32x2`],`${s} staypoints.centroids`),O(c.startRows,[`uint32`],`${s} staypoints.startRows`),O(c.durations,[`float32`],`${s} staypoints.durations`),c.locationIds&&O(c.locationIds,[`uint32`],`${s} staypoints.locationIds`);let m=c.tracks.length;for(let e of[c.centroids,c.startRows,c.durations,c.locationIds])e&&T(s,`staypoint column`,e,m);for(let[e,t,n]of[[`radiusOfGyration`,u.radiusOfGyration,`float32`],[`randomEntropy`,u.randomEntropy,`float32`],[`uncorrelatedEntropy`,u.uncorrelatedEntropy,`float32`],[`realEntropy`,u.realEntropy,`float32`],[`homeLocations`,u.homeLocations,`uint32`],[`workLocations`,u.workLocations,`uint32`],[`trackingQuality`,u.trackingQuality,`float32`]])t&&(O(t,[n],`${s} output.${e}`),T(s,`output.${e}`,t,o.trackCount));for(let[e,t]of[[`jumpLengths`,u.jumpLengths],[`waitingTimes`,u.waitingTimes]])t&&(O(t,[`float32`],`${s} output.${e}`),T(s,`output.${e}`,t,m));d(s,!!(u.radiusOfGyration||u.jumpLengths||u.waitingTimes||u.randomEntropy||u.uncorrelatedEntropy||u.realEntropy||u.homeLocations||u.workLocations||u.trackingQuality),`requires at least one output`),d(s,!(u.trackingQuality&&!l),`trackingQuality requires triplegs`);for(let[e,t]of Object.entries(u.status??{}))t&&(O(t,[`uint32`],`${s} output.status.${e}`),T(s,`output.status.${e}`,t,1));this.maximumEntropySequenceRows=o.maximumEntropySequenceRows??1024,E(s,`maximumEntropySequenceRows`,this.maximumEntropySequenceRows,G),y(this.id,this.props.output),g(this.id,[{randomEntropy:u.randomEntropy,uncorrelatedEntropy:u.uncorrelatedEntropy,homeLocations:u.homeLocations,workLocations:u.workLocations},{realEntropy:u.realEntropy,candidateOverflow:u.status?.candidateOverflow},{jumpLengths:u.jumpLengths,waitingTimes:u.waitingTimes}]),k(s,this.getOutputViews(),this.getInputViews())}getInputViews(){let{staypoints:e,triplegs:t,timestamps:n}=this.props;return[n,e.tracks,e.centroids,e.startRows,e.durations,e.locationIds,e.status.count,e.status.overflow,e.status.candidateOverflow,e.status.locationIterationLimitReached,t?.tracks,t?.startRows,t?.endRows,t?.status.count,t?.status.overflow,t?.status.candidateOverflow,t?.staypointFinishRows]}getOutputViews(){let{output:e}=this.props;return[e.radiusOfGyration,e.jumpLengths,e.waitingTimes,e.randomEntropy,e.uncorrelatedEntropy,e.realEntropy,e.homeLocations,e.workLocations,e.trackingQuality,e.status?.candidateOverflow,e.status?.excludedLocationCount]}getCommandNodes(e){let{id:t,props:n}=this,{staypoints:r,triplegs:i,output:a,timestamps:o,trackCount:s}=n;w(t,e,[...this.getInputViews(),...this.getOutputViews()]);let c=r.tracks.length;C(e.device,t,`centroids`,c*8,`use fewer staypoints per graph`),v(e,this.id,this.props),_(e,t,{"track offsets":(s+1)*4});let l=S(this.spatialContext),u=P({timestamps:o}),d=f(e,`${t}-track-offsets`,`uint32`,s+1),p=[L(e,{id:`${t}-offsets`,operation:U,tracks:r.tracks,count:r.status.count,offsets:d,capacity:c,trackCount:s})],g=`${l===void 0?``:I}
fn stayPoint(row: u32) -> vec2<f32> {
  return vec2<f32>(centroids[centroidsOffset + 2u * row], centroids[centroidsOffset + 2u * row + 1u]);
}
fn pointDistance(a: vec2<f32>, b: vec2<f32>) -> f32 {
  return ${l===void 0?`length(a - b)`:`geodesicHaversineDistance(a, b, ${M(l)})`};
}`;a.radiusOfGyration&&p.push(A(e,{id:`${t}-radius-of-gyration`,operation:U,invocationCount:s,bindings:[{name:`centroids`,view:r.centroids,type:`f32`,access:`read`},{name:`trackOffsets`,view:d,type:`u32`,access:`read`},{name:`radiusOfGyration`,view:a.radiusOfGyration,type:`f32`,access:`read_write`}],declarations:`${g}\n${m}\n${n.gyrationCenter===`spherical-mean`?h:``}`,body:`let begin = trackOffsets[trackOffsetsOffset + index];
  let end = trackOffsets[trackOffsetsOffset + index + 1u];
  var result = 0.0;
  if (end > begin) {
    let first = stayPoint(begin);
    var center = first;
    var undefinedCenter = false;
    ${n.gyrationCenter===`spherical-mean`?`var unitX = vec2<f32>(0.0);
    var unitY = vec2<f32>(0.0);
    var unitZ = vec2<f32>(0.0);
    var stationary = true;
    for (var row = begin; row < end; row++) {
      let point = stayPoint(row);
      stationary = stationary && all(point == first);
      let angles = point * 0.017453292519943295;
      unitX = addCompensatedValue(unitX, cos(angles.y) * cos(angles.x));
      unitY = addCompensatedValue(unitY, cos(angles.y) * sin(angles.x));
      unitZ = addCompensatedValue(unitZ, sin(angles.y));
    }
    let unitSum = vec3<f32>(getCompensated(unitX), getCompensated(unitY), getCompensated(unitZ));
    undefinedCenter = length(unitSum) <= f32(end - begin) * 1e-6;
    // Identical positions retain their exact stored center, avoiding a trigonometric round trip.
    if (!stationary && !undefinedCenter) {
      center = vec2<f32>(atan2(unitSum.y, unitSum.x), atan2(unitSum.z, length(unitSum.xy))) * 57.29577951308232;
    }`:`var sum = vec2<f32>(0.0, 0.0);
    for (var row = begin; row < end; row++) { sum += stayPoint(row) - first; }
    center = first + sum / f32(end - begin);`}
    var squares = 0.0;
    for (var row = begin; row < end; row++) {
      let separation = pointDistance(stayPoint(row), center);
      squares += separation * separation;
    }
    result = sqrt(squares / f32(end - begin));
    if (undefinedCenter) { result = getNaN(); }
  }
  radiusOfGyration[radiusOfGyrationOffset + index] = result;`})),(a.jumpLengths||a.waitingTimes)&&p.push(A(e,{id:`${t}-jumps`,operation:U,variant:u,invocationCount:c,bindings:[{name:`centroids`,view:r.centroids,type:`f32`,access:`read`},{name:`tracks`,view:r.tracks,type:`u32`,access:`read`},{name:`startRows`,view:r.startRows,type:`u32`,access:`read`},{name:`stayCount`,view:r.status.count,type:`u32`,access:`read`},...N({timestamps:o}),...a.jumpLengths?[{name:`jumpLengths`,view:a.jumpLengths,type:`f32`,access:`read_write`}]:[],...a.waitingTimes?[{name:`waitingTimes`,view:a.waitingTimes,type:`f32`,access:`read_write`}]:[]],declarations:`${g}\n${F(u)}`,body:`let isActive = index < min(stayCount[stayCountOffset], ${c}u);
  let hasPrevious = isActive && index > 0u && tracks[tracksOffset + index] == tracks[tracksOffset + index - 1u];
  ${a.jumpLengths?`jumpLengths[jumpLengthsOffset + index] = select(0.0, pointDistance(stayPoint(index - 1u), stayPoint(index)), hasPrevious);`:``}
  ${a.waitingTimes?`waitingTimes[waitingTimesOffset + index] = select(0.0, timeDifferenceRows(startRows[startRowsOffset + index], startRows[startRowsOffset + max(index, 1u) - 1u]), hasPrevious);`:``}`}));let y=r.status.locationIterationLimitReached,b=y?[{name:`locationLoss`,view:y,type:`u32`,access:`read`}]:[],x=r.locationIds,T=x?[{name:`locationIds`,view:x,type:`u32`,access:`read`}]:[],E=a.status?.excludedLocationCount;E&&p.push(j(e,{id:`${t}-excluded-location-count-reset`,operation:U,view:E,type:`u32`,value:`0u`,componentCount:1}),A(e,{id:`${t}-excluded-location-count`,operation:U,invocationCount:c,bindings:[{name:`stayCount`,view:r.status.count,type:`u32`,access:`read`},...T,...x?b:[],{name:`excluded`,view:E,type:`atomic<u32>`,access:`read_write`}],body:`if (index >= stayCount[stayCountOffset]) { return; }
  ${x?`if (${y?`locationLoss[locationLossOffset] == 0u && `:``}locationIds[locationIdsOffset + index] != ${R}) { return; }`:``}
  atomicAdd(&excluded[excludedOffset], 1u);`}));let D=a.randomEntropy||a.uncorrelatedEntropy||a.homeLocations||a.workLocations;if(D||a.realEntropy){let n=x?Math.max(1,c):1;_(e,t,{"settled location keys":n*4,"settled location durations":n*4,"settled location counts":s*4});let i=f(e,`${t}-settled-location-keys`,`uint32`,n),o=f(e,`${t}-settled-location-durations`,`float32`,n),l=f(e,`${t}-settled-location-counts`,`uint32`,s);x||p.push(j(e,{id:`${t}-empty-location-keys`,operation:U,view:i,type:`u32`,value:`0u`,componentCount:1}),j(e,{id:`${t}-empty-location-durations`,operation:U,view:o,type:`f32`,value:`0.0`,componentCount:1})),p.push(A(e,{id:`${t}-filter-locations`,operation:U,invocationCount:s,bindings:[...T,...x?[...b,{name:`trackOffsets`,view:d,type:`u32`,access:`read`},{name:`durations`,view:r.durations,type:`f32`,access:`read`}]:[],...x?[{name:`settledKeys`,view:i,type:`u32`,access:`read_write`},{name:`settledDurations`,view:o,type:`f32`,access:`read_write`}]:[],{name:`settledCounts`,view:l,type:`u32`,access:`read_write`}],body:x?`let begin = trackOffsets[trackOffsetsOffset + index];
  let end = trackOffsets[trackOffsetsOffset + index + 1u];
  var kept = 0u;
  ${y?`if (locationLoss[locationLossOffset] == 0u) {`:``}
  for (var row = begin; row < end; row++) {
    let locationId = locationIds[locationIdsOffset + row];
    if (locationId == ${R}) { continue; }
    settledKeys[settledKeysOffset + begin + kept] = locationId;
    settledDurations[settledDurationsOffset + begin + kept] = durations[durationsOffset + row];
    kept++;
  }
  ${y?`}`:``}
  settledCounts[settledCountsOffset + index] = kept;`:`settledCounts[settledCountsOffset + index] = 0u;`})),D&&p.push(A(e,{id:`${t}-locations`,operation:U,invocationCount:s,bindings:[{name:`locationIds`,view:i,type:`u32`,access:`read`},{name:`durations`,view:o,type:`f32`,access:`read`},{name:`trackOffsets`,view:d,type:`u32`,access:`read`},{name:`settledCounts`,view:l,type:`u32`,access:`read`},...a.randomEntropy?[{name:`randomEntropy`,view:a.randomEntropy,type:`f32`,access:`read_write`}]:[],...a.uncorrelatedEntropy?[{name:`uncorrelatedEntropy`,view:a.uncorrelatedEntropy,type:`f32`,access:`read_write`}]:[],...a.homeLocations?[{name:`homeLocations`,view:a.homeLocations,type:`u32`,access:`read_write`}]:[],...a.workLocations?[{name:`workLocations`,view:a.workLocations,type:`u32`,access:`read_write`}]:[]],declarations:m,body:`let begin = trackOffsets[trackOffsetsOffset + index];
  let kept = settledCounts[settledCountsOffset + index];
  let end = begin + kept;
  let total = f32(kept);
  ${a.randomEntropy||a.uncorrelatedEntropy?`let allExcluded = kept == 0u && trackOffsets[trackOffsetsOffset + index + 1u] > begin;`:``}
  var distinctCount = 0u;
  var entropy = 0.0;
  var bestDuration = -1.0;
  var bestLocation = ${R};
  var secondDuration = -1.0;
  var secondLocation = ${R};
  for (var row = begin; row < end; row++) {
    let locationId = locationIds[locationIdsOffset + row];
    var isFirst = true;
    for (var earlier = begin; earlier < row; earlier++) {
      if (locationIds[locationIdsOffset + earlier] == locationId) { isFirst = false; break; }
    }
    if (!isFirst) { continue; }
    distinctCount++;
    var count = 0u;
    var summed = 0.0;
    for (var other = row; other < end; other++) {
      if (locationIds[locationIdsOffset + other] == locationId) {
        count++;
        summed += durations[durationsOffset + other];
      }
    }
    let share = f32(count) / total;
    entropy -= share * log2(share);
    if (summed > bestDuration || (summed == bestDuration && locationId < bestLocation)) {
      secondDuration = bestDuration;
      secondLocation = bestLocation;
      bestDuration = summed;
      bestLocation = locationId;
    } else if (summed > secondDuration || (summed == secondDuration && locationId < secondLocation)) {
      secondDuration = summed;
      secondLocation = locationId;
    }
  }
  ${a.randomEntropy?`randomEntropy[randomEntropyOffset + index] = select(log2(f32(max(1u, distinctCount))), getNaN(), allExcluded);`:``}
  ${a.uncorrelatedEntropy?`uncorrelatedEntropy[uncorrelatedEntropyOffset + index] = select(entropy, getNaN(), allExcluded);`:``}
  ${a.homeLocations?`homeLocations[homeLocationsOffset + index] = bestLocation;`:``}
  ${a.workLocations?`workLocations[workLocationsOffset + index] = secondLocation;`:``}`})),a.realEntropy&&(a.status?.candidateOverflow&&p.push(j(e,{id:`${t}-entropy-overflow-reset`,operation:U,view:a.status.candidateOverflow,type:`u32`,value:`0u`,componentCount:1})),p.push(A(e,{id:`${t}-real-entropy`,operation:U,invocationCount:s,bindings:[{name:`locationIds`,view:i,type:`u32`,access:`read`},{name:`trackOffsets`,view:d,type:`u32`,access:`read`},{name:`settledCounts`,view:l,type:`u32`,access:`read`},{name:`realEntropy`,view:a.realEntropy,type:`f32`,access:`read_write`},...a.status?.candidateOverflow?[{name:`candidateOverflow`,view:a.status.candidateOverflow,type:`atomic<u32>`,access:`read_write`}]:[]],declarations:m,body:`let begin = trackOffsets[trackOffsetsOffset + index];
  let end = trackOffsets[trackOffsetsOffset + index + 1u];
  let sequenceLength = settledCounts[settledCountsOffset + index];
  var result = 0.0;
  if (sequenceLength == 0u && end > begin) {
    result = getNaN();
  } else if (sequenceLength > ${this.maximumEntropySequenceRows}u) {
    // Not computed: NaN, never the valid entropy 0, whether or not the status view is supplied.
    result = getNaN();
    ${a.status?.candidateOverflow?`atomicStore(&candidateOverflow[candidateOverflowOffset], 1u);`:``}
  } else if (sequenceLength >= 2u) {
    // Scikit-mobility true_entropy: first and last elements contribute 1 and 2.
    var sumLambda = 3.0;
    for (var position = 1u; position + 1u < sequenceLength; position++) {
      var longestMatch = 0u;
      for (var candidate = 0u; candidate < position; candidate++) {
        var matchRows = 0u;
        while (candidate + matchRows < position && position + matchRows < sequenceLength &&
          locationIds[locationIdsOffset + begin + candidate + matchRows] == locationIds[locationIdsOffset + begin + position + matchRows]) {
          matchRows++;
        }
        longestMatch = max(longestMatch, matchRows);
      }
      // scikit-mobility: the first unseen length, plus one when the match reaches the sequence end.
      var symbolLength = longestMatch + 1u;
      if (longestMatch + 1u >= sequenceLength - position) { symbolLength = sequenceLength - position + 1u; }
      sumLambda += f32(symbolLength);
    }
    let n = f32(sequenceLength);
    result = n * log2(n) / sumLambda;
  }
  realEntropy[realEntropyOffset + index] = result;`})))}if(a.trackingQuality&&i){let n=[i.status.overflow,i.status.candidateOverflow].flatMap((e,t)=>e?[{name:`triplegLoss${t}`,view:e,type:`u32`,access:`read`}]:[]),c=n.map(e=>`${e.name}[${e.name}Offset] != 0u`).join(` || `)||`false`,l=i.tracks.length,h=f(e,`${t}-tripleg-offsets`,`uint32`,s+1);p.push(L(e,{id:`${t}-tripleg-offset-table`,operation:U,tracks:i.tracks,count:i.status.count,offsets:h,capacity:l,trackCount:s}),A(e,{id:`${t}-tracking-quality`,operation:U,variant:u,invocationCount:s,bindings:[...N({timestamps:o}),{name:`stayStarts`,view:r.startRows,type:`u32`,access:`read`},{name:`stayFinishes`,view:i.staypointFinishRows,type:`u32`,access:`read`},{name:`stayOffsets`,view:d,type:`u32`,access:`read`},{name:`triplegStarts`,view:i.startRows,type:`u32`,access:`read`},{name:`triplegEnds`,view:i.endRows,type:`u32`,access:`read`},{name:`triplegOffsets`,view:h,type:`u32`,access:`read`},{name:`trackingQuality`,view:a.trackingQuality,type:`f32`,access:`read_write`}],declarations:F(u),body:`var tracked = 0.0;
  var firstStart = ${R};
  var lastFinish = ${R};
  for (var row = stayOffsets[stayOffsetsOffset + index]; row < stayOffsets[stayOffsetsOffset + index + 1u]; row++) {
    let start = stayStarts[stayStartsOffset + row];
    let finish = stayFinishes[stayFinishesOffset + row];
    if (timeDifferenceRows(finish, start) <= 0.0) { continue; }
    tracked += timeDifferenceRows(finish, start);
    if (firstStart == ${R} || timeDifferenceRows(start, firstStart) < 0.0) { firstStart = start; }
    if (lastFinish == ${R} || timeDifferenceRows(finish, lastFinish) > 0.0) { lastFinish = finish; }
  }
  for (var row = triplegOffsets[triplegOffsetsOffset + index]; row < triplegOffsets[triplegOffsetsOffset + index + 1u]; row++) {
    let start = triplegStarts[triplegStartsOffset + row];
    let finish = triplegEnds[triplegEndsOffset + row] - 1u;
    if (timeDifferenceRows(finish, start) <= 0.0) { continue; }
    tracked += timeDifferenceRows(finish, start);
    if (firstStart == ${R} || timeDifferenceRows(start, firstStart) < 0.0) { firstStart = start; }
    if (lastFinish == ${R} || timeDifferenceRows(finish, lastFinish) > 0.0) { lastFinish = finish; }
  }
  var quality = 0.0;
  if (firstStart != ${R} && lastFinish != ${R}) {
    let extent = timeDifferenceRows(lastFinish, firstStart);
    if (extent > 0.0) { quality = tracked / extent; }
  }
  trackingQuality[trackingQualityOffset + index] = quality;`})),n.length&&p.push(A(e,{id:`${t}-suppress-incomplete-quality`,operation:U,invocationCount:s,bindings:[...n,{name:`trackingQuality`,view:a.trackingQuality,type:`f32`,access:`read_write`}],declarations:m,body:`if (${c}) { trackingQuality[trackingQualityOffset + index] = getNaN(); }`}))}let O=[r.status.overflow,r.status.candidateOverflow].flatMap((e,t)=>e?[{name:`stayLoss${t}`,view:e,type:`u32`,access:`read`}]:[]),k=O.map(e=>`${e.name}[${e.name}Offset] != 0u`).join(` || `)||`false`,z=[...O,...b],B=z.map(e=>`${e.name}[${e.name}Offset] != 0u`).join(` || `)||`false`;for(let n of[`radiusOfGyration`,`jumpLengths`,`waitingTimes`,`randomEntropy`,`uncorrelatedEntropy`,`realEntropy`,`homeLocations`,`workLocations`,`trackingQuality`]){let r=a[n];if(!r)continue;let i=n===`homeLocations`||n===`workLocations`,o=i||n===`randomEntropy`||n===`uncorrelatedEntropy`||n===`realEntropy`,s=o?z:O;s.length&&p.push(A(e,{id:`${t}-suppress-incomplete-stays-${n}`,operation:U,invocationCount:r.length,bindings:[...s,{name:`values`,view:r,type:i?`u32`:`f32`,access:`read_write`}],declarations:i?``:m,body:`if (${o?B:k}) { values[valuesOffset + index] = ${i?`0xffffffffu`:`getNaN()`}; }`}))}return a.status?.candidateOverflow&&(a.realEntropy||p.push(j(e,{id:`${t}-candidate-overflow-reset`,operation:U,view:a.status.candidateOverflow,type:`u32`,value:`0u`,componentCount:1})),z.length&&p.push(A(e,{id:`${t}-staypoint-loss-status`,operation:U,invocationCount:1,bindings:[...z,{name:`candidateOverflow`,view:a.status.candidateOverflow,type:`u32`,access:`read_write`}],body:`if (${B}) { candidateOverflow[candidateOverflowOffset] = 1u; }`}))),p}},q=12,J=.62,Y=.38,X=[.05,.04,.95,.19],Z=[.05,.21,.95,.33],Q=z({parameters:V,caption:`One day of twelve Bay vessel legs, scaled to leave room for the bars. Indicators made for people over weeks are here read on vessels. Bars: radius of gyration (blue) and real entropy (amber). Distances are approximate: the frame stretches x and y differently.`,createInputs:({world:e})=>{let t=s(e,q),n=(t,n)=>[(t-e.width/2)*J+e.width/2,Y+n*J],r=Float32Array.from(t.positions);for(let e=0;e<t.rowCount;e++)r.set(n(t.positions[e*2],t.positions[e*2+1]),e*2);let i=Float32Array.from(t.segments);for(let e=0;e<t.segmentCount;e++)i.set(n(t.segments[e*4],t.segments[e*4+1]),e*4),i.set(n(t.segments[e*4+2],t.segments[e*4+3]),e*4+2);return{...t,world:e,displayPositions:r,displaySegments:i,toDisplay:n,track:3}},build(n,a){let s=u(n,a),c=o(n,a,s),d=l(n,a,s,c),f=n.allocate(`location-parameters`,`float32`,4),p=n.allocate(`location-ids`,`uint32`,512),m=n.allocate(`location-count`,`uint32`,1),h=n.allocate(`location-iteration-limit-reached`,`uint32`,1);n.graph.add(new t({centroids:c.centroids.view,tracks:c.tracks.view,count:c.count.view,staypointStatus:{overflow:c.overflow.view,candidateOverflow:c.candidateOverflow.view},parameters:f.view,output:{locationIds:p.view,status:{count:m.view,iterationLimitReached:h.view}}}));let g=a.trackCount,_=n.allocate(`radius-of-gyration`,`float32`,g),v=n.allocate(`real-entropy`,`float32`,g),y=n.allocate(`random-entropy`,`float32`,g),b=n.allocate(`home-locations`,`uint32`,g),x=n.allocate(`tracking-quality`,`float32`,g),S=n.allocate(`jump-lengths`,`float32`,512),C=n.allocate(`waiting-times`,`float32`,512),w=n.allocate(`excluded-location-count`,`uint32`,1);return n.graph.add(new K({trackCount:g,timestamps:s.timestamps.view,staypoints:{tracks:c.tracks.view,centroids:c.centroids.view,startRows:c.startRows.view,durations:c.durations.view,locationIds:p.view,status:{count:c.count.view,overflow:c.overflow.view,locationIterationLimitReached:h.view,candidateOverflow:c.candidateOverflow.view}},triplegs:{tracks:d.triplegTracks.view,startRows:d.triplegStartRows.view,endRows:d.triplegEndRows.view,status:{count:d.triplegCount.view,overflow:d.triplegOverflow.view,candidateOverflow:d.triplegCandidateOverflow.view},staypointFinishRows:c.finishRows.view},output:{radiusOfGyration:_.view,jumpLengths:S.view,waitingTimes:C.view,randomEntropy:y.view,realEntropy:v.view,homeLocations:b.view,trackingQuality:x.view,status:{excludedLocationCount:w.view}}})),{outputs:{segments:n.upload(`display-segments`,`float32x4`,a.displaySegments),positions:n.upload(`display-positions`,`float32x2`,a.displayPositions),centroids:c.centroids,tracks:c.tracks,staypointCount:c.count,staypointOverflow:c.overflow,staypointCandidateOverflow:c.candidateOverflow,locationIds:p,locationIterationLimitReached:h,excludedLocationCount:w,radiusOfGyration:_,realEntropy:v,randomEntropy:y,homeLocations:b,trackingQuality:x,selected:n.allocate(`selected-bar`,`float32`,g),selectedStays:n.allocate(`selected-stays`,`float32x2`,512)},update:t=>{r(c,t),d.parameters.write(i({maximumGap:0,activityMinimumDuration:40})),f.write(e({epsilon:t.epsilon}))}}},async afterRun({inputs:e,outputs:t,upload:r}){let[i,o,s,c,l]=await Promise.all([a(t.staypointCount),n(t.centroids),a(t.staypointOverflow),a(t.staypointCandidateOverflow),a(t.locationIterationLimitReached)]),u=!!(s[0]||c[0]),d=u?0:Math.min(i[0],512),f=new Float32Array(Math.max(1,d)*2);for(let t=0;t<d;t++)f.set(e.toDisplay(o[t*2],o[t*2+1]),t*2);return{stays:d,incomplete:u,locationIterationLimitReached:!!l[0],positions:r(`display-stays`,`float32x2`,f)}},interaction:{kind:`probe`,hint:`probe a track`,rest:({toUnit:e,inputs:t})=>e([t.displayPositions[240],t.displayPositions[241]]),resolve(e,{inputs:t,outputs:n,peek:r}){let i=0,a=1/0;for(let n=0;n<t.rowCount;n++){let r=Math.hypot(t.displayPositions[n*2]-e.x,t.displayPositions[n*2+1]-e.y);r<a&&(i=n,a=r)}let o=c(t.trackOffsets,i),s=r(n.radiusOfGyration),l=r(n.realEntropy),u=r(n.trackingQuality),d=r(n.centroids),f=r(n.tracks),p=r(n.staypointCount);if(!s||!l||!u||!d||!f||!p)return{};let m=r(n.staypointOverflow),h=r(n.staypointCandidateOverflow);if(!m||!h)return{readout:`Mobility indicators unavailable: status not read`};if(m[0]||h[0])return n.selected.write(new Float32Array(t.trackCount)),{glyphs:[],readout:`Mobility indicators unavailable: incomplete staypoint table`};let g=0,_=0,v=0,y=[];for(let e=0;e<Math.min(p[0],512);e++){if(f[e]!==o)continue;let n=t.toDisplay(d[e*2],d[e*2+1]);y.push({shape:`dot`,at:n}),g+=d[e*2],_+=d[e*2+1],v++}let b=new Float32Array(t.trackCount);b[o]=s[o],n.selected.write(b);let x=v?t.toDisplay(g/v,_/v):null,S=r(n.excludedLocationCount)?.[0]??0,C=S?` · ${S} stays excluded from location measures across all tracks`:``;return{glyphs:[...y,...x?[{shape:`ring`,at:x,radius:s[o]*J,dashed:!0},{shape:`crosshair`,at:x}]:[]],readout:`track ${o} · gyration ${B(s[o],t.metersPerUnit)} · ${v} stays · ${Number.isFinite(l[o])?`entropy ${l[o].toFixed(1)} bits`:`entropy unavailable`} · ${Number.isFinite(u[o])?`tracked ${Math.round(u[o]*100)}%`:`tracking quality unavailable: incomplete tripleg table`}${C}`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>n?.incomplete?[{layer:`lines`,context:!0,segments:t.segments,count:e.segmentCount},{layer:`dots`,context:!0,positions:t.positions,radius:2.5}]:[{layer:`lines`,context:!0,segments:t.segments,count:e.segmentCount},{layer:`dots`,context:!0,positions:t.positions,radius:2.5},...n?[{layer:`dots`,positions:n.positions,count:n.stays,radius:7,color:[1,.7,.2,.9]}]:[],...n&&!n.locationIterationLimitReached?[{layer:`chart`,kind:`bars`,values:t.realEntropy,range:[0,4],rectangle:Z,color:[...r.categories[1],1]}]:[],{layer:`chart`,kind:`bars`,values:t.radiusOfGyration,range:[0,.3],rectangle:X,color:[...r.categories[0],1]},{layer:`chart`,kind:`bars`,values:t.selected,range:[0,.3],rectangle:X,color:[1,.7,.2,1]}]});export{Q as default};