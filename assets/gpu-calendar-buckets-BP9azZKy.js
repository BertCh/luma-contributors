import{t as e}from"./dataframe-constructor-contracts-CI-L3HK3.js";import{i as t,t as n}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as r}from"./gpu-dispatch-utils-Bq7ZJYzD.js";import{l as i,r as a}from"./analysis-validation-error-CvcPbFHS.js";import{t as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as s}from"./temporal-context-xddVhAJD.js";import{h as c,j as l,u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m,o as h,r as g}from"./graph-chunk-dispatch-DLy3DHz3.js";var _=1440,v=1e9;function y(e,t=0,n=new Int32Array(2)){if(n.length<2)throw Error(`Calendar bucket parameter target must hold 2 elements`);if(!Number.isInteger(e)||Math.abs(e)>1440)throw Error(`Calendar bucket UTC offset must be an integer in [-${_}, ${_}] minutes`);if(!Number.isInteger(t)||t<0||t>6)throw Error(`Calendar bucket first day of week must be an integer in [0, 6]`);return n[0]=e,n[1]=t,n}var b=`GPUCalendarBuckets`,x=8,S=256,C=Object.freeze({encodings:Object.freeze([`int64-words`]),unixEpoch:!0}),w=[{name:`year`,field:`year`,signed:!0},{name:`month`,field:`month`},{name:`dayOfMonth`,field:`day`},{name:`hour`,field:`hour`},{name:`minute`,field:`minute`},{name:`weekday`,field:`weekday`},{name:`dayOfYear`,field:`dayOfYear`},{name:`isoWeek`,field:`isoWeek`},{name:`isoWeekYear`,field:`isoWeekYear`,signed:!0},{name:`quarter`,field:`quarter`}],T=[`id`,`timestamps`,`unit`,`temporalContext`,`mask`,`utcOffsets`,`timeZone`,`parameters`,`output`],E=class{id;props;rowCount;unit;estimatedCommandNodeCount;chunkPlan;constructor(t){let n=t,r=e(t.id??`calendar-buckets`,n,T);this.id=r.id??`calendar-buckets`,this.props=r;let a=this.id,{output:o}=r;this.unit=D(a,r);for(let e of u(r.timestamps))l(e,[`uint32x2`],`${a} timestamps`);if(this.rowCount=r.timestamps.length,this.rowCount<1)throw Error(`${a} needs at least one row`);if(r.mask){for(let e of u(r.mask))l(e,[`uint32`],`${a} mask`);if(r.mask.length!==this.rowCount)throw Error(`${a} mask length must equal timestamps length`)}if(r.utcOffsets){for(let e of u(r.utcOffsets))l(e,[`sint32`],`${a} utcOffsets`);if(r.utcOffsets.length!==this.rowCount)throw Error(`${a} utcOffsets length must equal timestamps length`)}if(r.timeZone){if(r.utcOffsets)throw Error(`${a} timeZone and utcOffsets are mutually exclusive`);if(l(r.timeZone.transitions,[`uint32x2`],`${a} timeZone.transitions`),l(r.timeZone.offsets,[`sint32`],`${a} timeZone.offsets`),r.timeZone.transitions.length<1)throw Error(`${a} timeZone needs at least one transition`);if(r.timeZone.offsets.length!==r.timeZone.transitions.length+1)throw Error(`${a} timeZone.offsets length must be transitions length + 1`)}if(l(r.parameters,[`sint32`],`${a} parameters`),r.parameters.length<2)throw Error(`${a} parameters must hold 2 sint32 values`);let s=0;for(let e of w){let t=o[e.name];if(t){s++;for(let n of u(t))l(n,[e.signed?`sint32`:`uint32`],`${a} output.${e.name}`);if(t.length<this.rowCount)throw Error(`${a} output.${e.name} must hold one row per timestamp`)}}if(o.hourWeekdayCounts&&(s++,l(o.hourWeekdayCounts,[`uint32`],`${a} output.hourWeekdayCounts`),o.hourWeekdayCounts.length<168))throw Error(`${a} output.hourWeekdayCounts must hold 168 elements`);if(s===0)throw Error(`${a} needs at least one output`);f(a,this.getOutputViews(),this.getInputViews());let p=Object.fromEntries(w.map(({name:e})=>{let t=o[e];return[e,c(t)&&t.length>this.rowCount?new i(t.buffer,{...t,length:this.rowCount}):t]}));this.chunkPlan=g(a,{timestamps:r.timestamps,mask:r.mask,utcOffsets:r.utcOffsets,...p});let h=2+Number(!!r.mask)+Number(!!r.utcOffsets)+(r.timeZone?2:0),_=o.hourWeekdayCounts,v=_?new i(_.buffer,{..._,length:168}):void 0,y=[...w.filter(e=>o[e.name]).map(e=>p[e.name]),..._?[_]:[]],b=[];for(let e=0;e<y.length;e+=x-h)b.push(y.slice(e,e+x-h));{let e={...p,hourWeekdayCounts:v},t=b;m(a,e,{separateDispatches:!0});for(let n of t)m(a,Object.fromEntries(n.map((t,n)=>[Object.entries(e).find(([,e])=>e===t)?.[0]??(t===_?`hourWeekdayCounts`:String(n)),t])))}this.estimatedCommandNodeCount=Number(!!o.hourWeekdayCounts)+this.chunkPlan.nonemptyChunkCount*Math.ceil(s/(x-h)),d(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{props:i,id:a,unit:s,chunkPlan:c}=this,{output:l}=i;h(e,a,c),p(e,a,{parameters:i.parameters,transitions:i.timeZone?.transitions,zoneOffsets:i.timeZone?.offsets,hourWeekdayCounts:l.hourWeekdayCounts}),t(e,a,Math.min(x,2+Number(!!i.mask)+Number(!!i.utcOffsets)+(i.timeZone?2:0)+Object.values(l).filter(Boolean).length),S);for(let t of c.chunks)t.length>0&&r(a,t.length,S,e.device.limits.maxComputeWorkgroupsPerDimension);let u=[],d=[];for(let e of w)l[e.name]&&d.push({name:e.name,type:e.signed?`i32`:`u32`,write:`${e.name}Out[${e.name}OutBase + index] = fields.${e.field};`});l.hourWeekdayCounts&&(u.push(o(e,{id:`${a}-fill-matrix`,operation:b,view:l.hourWeekdayCounts,type:`u32`,value:`0u`,componentCount:168})),d.push({name:`hourWeekdayCounts`,type:`atomic<u32>`,write:`if (fields.valid) {
    atomicAdd(&hourWeekdayCountsOut[hourWeekdayCountsOutOffset + fields.weekday * 24u + fields.hour], 1u);
  }`}));let f=(e,t,n)=>({name:e,view:t,type:n,access:`read`});for(let t of c.chunks){if(t.length===0)continue;let r=[f(`timestamps`,t.views.timestamps,`u32`),f(`params`,i.parameters,`i32`)];i.mask&&r.push(f(`rowMask`,t.views.mask,`u32`)),i.utcOffsets&&r.push(f(`rowOffsets`,t.views.utcOffsets,`i32`)),i.timeZone&&r.push(f(`zoneTransitions`,i.timeZone.transitions,`u32`),f(`zoneOffsets`,i.timeZone.offsets,`i32`));let o=x-r.length;for(let c=0,f=0;c<d.length;c+=o,f++){let p=d.slice(c,c+o);u.push(n(e,{id:`${a}-decode-${f}-chunk-${t.chunkIndex}`,operation:b,variant:`decode`,bindings:[...r,...p.map(e=>({name:`${e.name}Out`,view:e.name===`hourWeekdayCounts`?l.hourWeekdayCounts:t.views[e.name],type:e.type,access:`read_write`}))],invocationCount:t.length,workgroupSize:S,declarations:`${O}${j[s]}${i.timeZone?M:``}`,body:`if (index >= getChunkParameter(1u)) { return; }
  let timestampsBase = arrayLength(&timestamps) - 2u * getChunkParameter(1u);
  ${i.mask?`let rowMaskBase = arrayLength(&rowMask) - getChunkParameter(1u);`:``}
  ${i.utcOffsets?`let rowOffsetsBase = arrayLength(&rowOffsets) - getChunkParameter(1u);`:``}
  ${p.filter(e=>e.name!==`hourWeekdayCounts`).map(e=>`let ${e.name}OutBase = arrayLength(&${e.name}Out) - getChunkParameter(1u);`).join(`
  `)}
  let time = toEpochMilliseconds(vec2<u32>(timestamps[timestampsBase + 2u * index], timestamps[timestampsBase + 2u * index + 1u]));
  let offsetMilliseconds = ${i.timeZone?`getZoneOffsetMilliseconds(time)`:`minutesToMilliseconds(${i.utcOffsets?`rowOffsets[rowOffsetsBase + index]`:`params[paramsOffset]`})`};
  let firstDay = u32(((params[paramsOffset + 1u] % 7) + 7) % 7);
  var fields = decodeCalendar(time, offsetMilliseconds, firstDay);
  ${i.mask?`if (rowMask[rowMaskBase + index] == 0u) {
    fields = invalidCalendar();
  }`:``}
  ${p.map(e=>e.write).join(`
  `)}`}))}}return u}getInputViews(){let{props:e}=this;return[e.timestamps,e.mask,e.utcOffsets,e.timeZone?.transitions,e.timeZone?.offsets,e.parameters].filter(e=>!!e)}getOutputViews(){return Object.values(this.props.output).filter(e=>!!e)}};function D(e,{unit:t,temporalContext:n}){if(a(e,t===void 0||[`second`,`millisecond`,`microsecond`,`nanosecond`].includes(t),`unit must be one of second, millisecond, microsecond, nanosecond; received ${String(t)}`),!n)return t??`millisecond`;let r=s(e,n,C).unit;if(t!==void 0&&t!==r)throw Error(`${e} unit ${t} contradicts temporalContext unit ${r}`);return r}var O=`
const MILLISECONDS_PER_DAY: u32 = 86400000u;
const MAXIMUM_DAYS: u32 = ${v}u;

struct CalendarFields {
  valid: bool,
  year: i32,
  month: u32,
  day: u32,
  hour: u32,
  minute: u32,
  weekday: u32,
  dayOfYear: u32,
  isoWeek: u32,
  isoWeekYear: i32,
  quarter: u32
}

fn invalidCalendar() -> CalendarFields {
  let invalidYear = bitcast<i32>(0x80000000u);
  return CalendarFields(false, invalidYear, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, invalidYear, 0xffffffffu);
}

fn isLeapYear(year: i32) -> bool {
  return (year % 4 == 0) && ((year % 100 != 0) || (year % 400 == 0));
}

// Hinnant civil_from_days: days since 1970-01-01 to (year, month, day).
fn civilFromDays(days: i32) -> vec3<i32> {
  let z = days + 719468;
  let era = select((z - 146096) / 146097, z / 146097, z >= 0);
  let dayOfEra = z - era * 146097;
  let yearOfEra = (dayOfEra - dayOfEra / 1460 + dayOfEra / 36524 - dayOfEra / 146096) / 365;
  let dayOfMarchYear = dayOfEra - (365 * yearOfEra + yearOfEra / 4 - yearOfEra / 100);
  let monthPrime = (5 * dayOfMarchYear + 2) / 153;
  let day = dayOfMarchYear - (153 * monthPrime + 2) / 5 + 1;
  let month = select(monthPrime - 9, monthPrime + 3, monthPrime < 10);
  let year = yearOfEra + era * 400 + select(0, 1, month <= 2);
  return vec3<i32>(year, month, day);
}

fn getDayOfYear(date: vec3<i32>) -> i32 {
  let adjustment = select(select(-2, -1, isLeapYear(date.x)), 0, date.y <= 2);
  return (367 * date.y - 362) / 12 + date.z + adjustment;
}

struct DivideResult {
  quotientLow: u32,
  quotientHigh: u32,
  remainder: u32
}

// Exact unsigned 64-bit division by a divisor below 2^28, one nibble at a time so that
// remainder * 16 never overflows 32 bits.
fn divideUnsigned64(value: vec2<u32>, divisor: u32) -> DivideResult {
  var remainder = value.y % divisor;
  var quotientLow = 0u;
  for (var nibble = 7i; nibble >= 0i; nibble = nibble - 1i) {
    let shift = u32(nibble) * 4u;
    let current = (remainder << 4u) | ((value.x >> shift) & 0xfu);
    quotientLow = quotientLow | ((current / divisor) << shift);
    remainder = current % divisor;
  }
  return DivideResult(quotientLow, value.y / divisor, remainder);
}

// Minutes to milliseconds; an offset beyond +-1440 minutes maps to a value the decode rejects.
fn minutesToMilliseconds(offsetMinutes: i32) -> i32 {
  return select(offsetMinutes * 60000, 0x7fffffff, offsetMinutes < -1440 || offsetMinutes > 1440);
}

fn decodeCalendar(time: vec2<u32>, offsetMilliseconds: i32, firstDay: u32) -> CalendarFields {
  let invalid = invalidCalendar();
  if (offsetMilliseconds < -86400000 || offsetMilliseconds > 86400000) {
    return invalid;
  }
  // Signed 64-bit local time = time + offset, with overflow detection.
  let offsetLow = bitcast<u32>(offsetMilliseconds);
  let offsetHigh = select(0u, 0xffffffffu, offsetMilliseconds < 0);
  let low = time.x + offsetLow;
  let high = time.y + offsetHigh + select(0u, 1u, low < time.x);
  let timeSign = time.y >> 31u;
  let sumSign = high >> 31u;
  if (timeSign == (offsetHigh >> 31u) && sumSign != timeSign) {
    return invalid;
  }
  let isNegative = sumSign != 0u;
  var magnitude = vec2<u32>(low, high);
  if (isNegative) {
    let negatedLow = ~low + 1u;
    magnitude = vec2<u32>(negatedLow, ~high + select(0u, 1u, negatedLow == 0u));
  }
  let division = divideUnsigned64(magnitude, MILLISECONDS_PER_DAY);
  if (division.quotientHigh != 0u || division.quotientLow > MAXIMUM_DAYS) {
    return invalid;
  }
  var days = i32(division.quotientLow);
  var millisecondsOfDay = division.remainder;
  if (isNegative) {
    // floor(-(q * D + r) / D) = -(q + 1) with D - r left over when r is not zero.
    if (millisecondsOfDay != 0u) {
      days = days + 1;
      millisecondsOfDay = MILLISECONDS_PER_DAY - millisecondsOfDay;
    }
    // The floored day, not the truncated quotient, must lie within -MAXIMUM_DAYS.
    if (u32(days) > MAXIMUM_DAYS) {
      return invalid;
    }
    days = -days;
  }
  let date = civilFromDays(days);
  let isoWeekday = u32(((days + 3) % 7 + 7) % 7);
  let thursday = days - i32(isoWeekday) + 3;
  let thursdayDate = civilFromDays(thursday);
  var fields = invalid;
  fields.valid = true;
  fields.year = date.x;
  fields.month = u32(date.y);
  fields.day = u32(date.z);
  fields.hour = millisecondsOfDay / 3600000u;
  fields.minute = (millisecondsOfDay % 3600000u) / 60000u;
  fields.weekday = (isoWeekday + 7u - firstDay) % 7u;
  fields.dayOfYear = u32(getDayOfYear(date));
  fields.isoWeek = u32((getDayOfYear(thursdayDate) - 1) / 7 + 1);
  fields.isoWeekYear = thursdayDate.x;
  fields.quarter = u32((date.y - 1) / 3 + 1);
  return fields;
}
`,k=`
fn negateInt64(value: vec2<u32>) -> vec2<u32> {
  let low = ~value.x + 1u;
  return vec2<u32>(low, ~value.y + select(0u, 1u, low == 0u));
}
`,A=e=>`${k}
fn toEpochMilliseconds(time: vec2<u32>) -> vec2<u32> {
  let isNegative = (time.y >> 31u) != 0u;
  let magnitude = select(time, negateInt64(time), isNegative);
  let division = divideUnsigned64(magnitude, ${e}u);
  var quotient = vec2<u32>(division.quotientLow, division.quotientHigh);
  if (isNegative && division.remainder != 0u) {
    quotient = vec2<u32>(quotient.x + 1u, quotient.y + select(0u, 1u, quotient.x == 0xffffffffu));
  }
  return select(quotient, negateInt64(quotient), isNegative);
}
`,j={millisecond:`
fn toEpochMilliseconds(time: vec2<u32>) -> vec2<u32> {
  return time;
}
`,microsecond:A(`1000`),nanosecond:A(`1000000`),second:`${k}
fn toEpochMilliseconds(time: vec2<u32>) -> vec2<u32> {
  let isNegative = (time.y >> 31u) != 0u;
  let magnitude = select(time, negateInt64(time), isNegative);
  if (magnitude.y >= 0x100000u) {
    return select(vec2<u32>(0xffffffffu, 0x7fffffffu), vec2<u32>(0u, 0x80000000u), isNegative);
  }
  let lowPart = (magnitude.x & 0xffffu) * 1000u;
  let highPart = (magnitude.x >> 16u) * 1000u;
  let shifted = highPart << 16u;
  let low = shifted + lowPart;
  let high = magnitude.y * 1000u + (highPart >> 16u) + select(0u, 1u, low < shifted);
  let product = vec2<u32>(low, high);
  return select(product, negateInt64(product), isNegative);
}
`},M=`
// Signed 64-bit a <= b on (low, high) words.
fn lessOrEqualInt64(a: vec2<u32>, b: vec2<u32>) -> bool {
  let aHigh = bitcast<i32>(a.y);
  let bHigh = bitcast<i32>(b.y);
  if (aHigh != bHigh) {
    return aHigh < bHigh;
  }
  return a.x <= b.x;
}

// Upper-bound binary search: the number of transitions at or before the instant, which indexes the
// offset in force.
fn getZoneOffsetMilliseconds(time: vec2<u32>) -> i32 {
  var low = 0u;
  var high = (arrayLength(&zoneTransitions) - zoneTransitionsOffset) / 2u;
  loop {
    if (low >= high) {
      break;
    }
    let middle = low + (high - low) / 2u;
    let transition = vec2<u32>(
      zoneTransitions[zoneTransitionsOffset + 2u * middle],
      zoneTransitions[zoneTransitionsOffset + 2u * middle + 1u]);
    if (lessOrEqualInt64(transition, time)) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let seconds = zoneOffsets[zoneOffsetsOffset + low];
  // A table offset beyond +-86400 s maps to a value the decode rejects.
  return select(seconds * 1000, 0x7fffffff, seconds < -86400 || seconds > 86400);
}
`;export{y as n,E as t};