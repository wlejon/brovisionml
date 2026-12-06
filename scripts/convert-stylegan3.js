// Convert an NVlabs StyleGAN3 generator pickle (.pkl) to a brovisionml
// FP32 safetensors file without Python, PyTorch, or NVlabs/stylegan3.

const USAGE = `Convert an NVlabs StyleGAN3 generator pickle to a brovisionml FP32 safetensors file.

Supports raw PyTorch .pkl files (inline torch.storage._load_from_bytes or legacy
storage blocks) and ZIP-wrapped PyTorch .pkl archives via a data-only Pickle VM.

Usage:
  bronze run scripts/convert-stylegan3.js -- STYLEGAN3.pkl OUT/model.safetensors [--key G_ema] [--dump-keys]
  bronze run scripts/convert-stylegan3.js -- STYLEGAN3.pkl --dump-keys [--key G_ema]

Options:
  --key NAME    network key inside the pickle (default: G_ema)
  --dump-keys   print extracted tensor names, shapes, and dtypes
  -h, --help    show this help message`;

const tdUtf8 = new TextDecoder('utf-8'), teUtf8 = new TextEncoder();
const PY_MAGIC = 0x1950a86a20f9469cfc6cn, MARK = Symbol('MARK');
const DTYPE_SIZE = { float32: 4, float16: 2, bfloat16: 2, float64: 8, int64: 8, int32: 4, int16: 2, int8: 1, uint8: 1, bool: 1 };
const DTYPE_MAP = {
  FloatStorage: 'float32', HalfStorage: 'float16', BFloat16Storage: 'bfloat16', DoubleStorage: 'float64',
  LongStorage: 'int64', IntStorage: 'int32', ShortStorage: 'int16', CharStorage: 'int8', ByteStorage: 'uint8',
  BoolStorage: 'bool', UntypedStorage: 'uint8', float: 'float32', half: 'float16', double: 'float64',
  long: 'int64', int: 'int32', short: 'int16',
};

const _bfU32 = new Uint32Array(1), _bfF32 = new Float32Array(_bfU32.buffer);
const f16ToF32 = (h) => {
  const s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  if (e === 0) return (s ? -1 : 1) * (m / 1024) * Math.pow(2, -14);
  return e === 31 ? (m ? NaN : (s ? -Infinity : Infinity)) : (s ? -1 : 1) * (1 + m / 1024) * Math.pow(2, e - 15);
};
const READERS = {
  float32: (dv, o) => dv.getFloat32(o, true), float16: (dv, o) => f16ToF32(dv.getUint16(o, true)),
  bfloat16: (dv, o) => { _bfU32[0] = dv.getUint16(o, true) << 16; return _bfF32[0]; },
  float64: (dv, o) => dv.getFloat64(o, true), int64: (dv, o) => Number(dv.getBigInt64(o, true)),
  int32: (dv, o) => dv.getInt32(o, true), int16: (dv, o) => dv.getInt16(o, true),
  int8: (dv, o) => dv.getInt8(o), uint8: (dv, o) => dv.getUint8(o), bool: (dv, o) => dv.getUint8(o),
};

const resolveDtype = (v) => {
  const k = typeof v === 'string' ? v : (v && v.__global ? v.name : '');
  return DTYPE_MAP[k] || (DTYPE_SIZE[k] ? k : 'float32');
};
const isZip = (u8) => u8.length >= 4 && u8[0] === 0x50 && u8[1] === 0x4b && u8[2] === 0x03 && u8[3] === 0x04;
const encodeLatin1 = (s) => { const o = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) o[i] = s.charCodeAt(i) & 0xff; return o; };
function decodeLatin1(u8, off, len) {
  let out = '';
  for (let i = 0; i < len; i += 8192) {
    const end = Math.min(len, i + 8192), ch = [];
    for (let j = i; j < end; j++) ch.push(u8[off + j]);
    out += String.fromCharCode(...ch);
  }
  return out;
}

function readZipEntries(u8, diskPath) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let eocd = -1;
  for (let p = u8.length - 22, lo = Math.max(0, u8.length - 65557); p >= lo; p--)
    if (dv.getUint32(p, true) === 0x06054b50) { eocd = p; break; }
  if (eocd < 0) throw new Error('invalid ZIP archive (missing EOCD)');
  let cdCount = dv.getUint16(eocd + 10, true), cdOff = dv.getUint32(eocd + 16, true);
  if (eocd >= 20 && dv.getUint32(eocd - 20, true) === 0x07064b50) {
    const z64 = Number(dv.getBigUint64(eocd - 12, true));
    if (z64 + 56 <= u8.length && dv.getUint32(z64, true) === 0x06064b50) {
      cdCount = Number(dv.getBigUint64(z64 + 32, true)); cdOff = Number(dv.getBigUint64(z64 + 48, true));
    }
  }
  const entries = new Map();
  let needsUnzip = false, p = cdOff;
  for (let i = 0; i < cdCount; i++) {
    if (p + 46 > u8.length || dv.getUint32(p, true) !== 0x02014b50) throw new Error('invalid ZIP central directory');
    const method = dv.getUint16(p + 10, true);
    let comp = dv.getUint32(p + 20, true), uncomp = dv.getUint32(p + 24, true), lhOff = dv.getUint32(p + 42, true);
    const nLen = dv.getUint16(p + 28, true), xLen = dv.getUint16(p + 30, true), cLen = dv.getUint16(p + 32, true);
    const name = tdUtf8.decode(u8.subarray(p + 46, p + 46 + nLen));
    if (uncomp === 0xffffffff || comp === 0xffffffff || lhOff === 0xffffffff) {
      for (let ep = p + 46 + nLen, eEnd = ep + xLen; ep + 4 <= eEnd; ) {
        const hid = dv.getUint16(ep, true), hlen = dv.getUint16(ep + 2, true); ep += 4;
        if (hid === 0x0001) {
          let fp = ep;
          if (uncomp === 0xffffffff) { uncomp = Number(dv.getBigUint64(fp, true)); fp += 8; }
          if (comp === 0xffffffff) { comp = Number(dv.getBigUint64(fp, true)); fp += 8; }
          if (lhOff === 0xffffffff) lhOff = Number(dv.getBigUint64(fp, true));
          break;
        }
        ep += hlen;
      }
    }
    p += 46 + nLen + xLen + cLen;
    if (name.endsWith('/')) continue;
    if (method === 0) {
      if (lhOff + 30 > u8.length || dv.getUint32(lhOff, true) !== 0x04034b50) throw new Error(`bad ZIP header: ${name}`);
      const dOff = lhOff + 30 + dv.getUint16(lhOff + 26, true) + dv.getUint16(lhOff + 28, true);
      entries.set(name, u8.subarray(dOff, dOff + comp));
    } else if (method === 8) { needsUnzip = true; entries.set(name, null); }
    else throw new Error(`unsupported ZIP method ${method} for ${name}`);
  }
  if (needsUnzip) {
    const tmp = Bronze.path.join(Bronze.fs.tempDir(), `sg3_zip_${Date.now()}_${Math.floor(Math.random() * 1e6)}`);
    const outDir = Bronze.path.join(tmp, 'out'); Bronze.fs.mkdir(outDir, { recursive: true });
    try {
      const zf = diskPath || Bronze.path.join(tmp, '__in.zip');
      if (!diskPath) Bronze.fs.writeBytes(zf, u8);
      const res = Bronze.exec(['unzip', '-q', '-o', zf, '-d', outDir]);
      if (res.status !== 0) throw new Error(`unzip failed (${res.status}): ${res.stderr}`);
      for (const [k, v] of entries) if (v === null) entries.set(k, Bronze.fs.readBytes(Bronze.path.join(outDir, k)));
    } finally { Bronze.fs.rm(tmp, { recursive: true }); }
  }
  return entries;
}

function decodeLong(u8, off, n) {
  if (n === 0) return 0;
  let v = 0n;
  for (let i = n - 1; i >= 0; i--) v = (v << 8n) | BigInt(u8[off + i]);
  if (u8[off + n - 1] & 0x80) v -= 1n << BigInt(n * 8);
  return (v >= -9007199254740991n && v <= 9007199254740991n) ? Number(v) : v;
}

function unpickleStream(u8, startPos, persistentLoad) {
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let pos = startPos;
  const stack = [], memo = new Map(), makeDict = () => Object.create(null), top = () => stack[stack.length - 1];
  const popMark = () => {
    let i = stack.length - 1; while (i >= 0 && stack[i] !== MARK) i--;
    if (i < 0) throw new Error('pickle stack underflow (missing MARK)');
    const items = stack.splice(i + 1); stack.pop(); return items;
  };
  const readLine = () => {
    let end = pos; while (end < u8.length && u8[end] !== 0x0a) end++;
    const s = decodeLatin1(u8, pos, end > pos && u8[end - 1] === 0x0d ? end - 1 - pos : end - pos);
    pos = end < u8.length ? end + 1 : end; return s;
  };
  const rdBytes = (n) => { const s = u8.subarray(pos, pos + n); pos += n; return s; };
  const rdU32 = () => { const v = dv.getUint32(pos, true); pos += 4; return v; };
  const rdI32 = () => { const v = dv.getInt32(pos, true); pos += 4; return v; };
  const rdU64 = () => { const v = Number(dv.getBigUint64(pos, true)); pos += 8; return v; };
  const setPairs = (t, items) => { if (t && typeof t === 'object') for (let i = 0; i < items.length; i += 2) t[items[i]] = items[i + 1]; };
  const applyBuild = (obj, st) => {
    if (!obj || typeof obj !== 'object' || st == null) return;
    const merge = (d) => { if (d && typeof d === 'object' && !Array.isArray(d)) for (const k of Object.keys(d)) obj[k] = d[k]; };
    if (Array.isArray(st) && st.length === 2) { merge(st[0]); merge(st[1]); } else merge(st);
  };
  const applyCall = (fn, args) => {
    const a = Array.isArray(args) ? args : [];
    const mod = fn && fn.__global ? fn.mod : '', name = fn && fn.__global ? fn.name : '';
    if (mod.includes('torch')) {
      if (name === '_load_from_bytes') return loadPyTorchBytes(a[0], null);
      if (name === '_rebuild_tensor_v2' || name === '_rebuild_tensor_v3' || name === '_rebuild_tensor')
        return { __type: 'tensor', storage: a[0], offset: Number(a[1] || 0), shape: Array.from(a[2] || [], Number), stride: Array.from(a[3] || [], Number) };
      if (name === '_rebuild_parameter' || name === '_rebuild_parameter_with_state' || name === 'Parameter') return a[0];
      if (name === '_rebuild_typed_storage') return { __type: 'storage', dtype: resolveDtype(a[1]), bytes: a[0] ? a[0].bytes : null, ref: a[0] };
    }
    if (name === '_reconstruct_persistent_obj') return { __persistent: true, state: a[0] && a[0].state ? a[0].state : a[0] };
    if (name === 'OrderedDict' && mod === 'collections') {
      const d = makeDict();
      if (Array.isArray(a[0])) for (const p of a[0]) if (Array.isArray(p) && p.length >= 2) d[p[0]] = p[1];
      return d;
    }
    if (name === 'encode' && (mod === '_codecs' || mod === 'codecs')) return encodeLatin1(String(a[0] || ''));
    if (mod === 'builtins' || mod === '__builtin__') {
      if (name === 'bytearray') return a[0] instanceof Uint8Array ? a[0] : encodeLatin1(String(a[0] || ''));
      if (name === 'set' || name === 'frozenset') return new Set(Array.isArray(a[0]) ? a[0] : []);
      if (name === 'getattr') return a[0] && a[0].__global ? { __global: true, mod: `${a[0].mod}.${a[0].name}`, name: String(a[1]) } : (a[0] ? a[0][a[1]] : null);
    }
    const obj = makeDict();
    if (fn && fn.__global) obj.__cls = `${mod}.${name}`;
    if (name === '_reconstructor' && (mod === 'copyreg' || mod === 'copy_reg') && a[2] && typeof a[2] === 'object' && !(a[2] instanceof Uint8Array)) applyBuild(obj, a[2]);
    return obj;
  };

  while (pos < u8.length) {
    const op = u8[pos++];
    switch (op) {
      case 0x80: pos += 1; break; case 0x95: pos += 8; break; case 0x98: break;
      case 0x2e: return { value: stack.pop(), pos };
      case 0x28: stack.push(MARK); break; case 0x30: stack.pop(); break;
      case 0x31: popMark(); break; case 0x32: stack.push(top()); break;
      case 0x70: memo.set(parseInt(readLine(), 10), top()); break;
      case 0x71: memo.set(u8[pos++], top()); break; case 0x72: memo.set(rdU32(), top()); break;
      case 0x94: memo.set(memo.size, top()); break;
      case 0x67: stack.push(memo.get(parseInt(readLine(), 10))); break;
      case 0x68: stack.push(memo.get(u8[pos++])); break; case 0x6a: stack.push(memo.get(rdU32())); break;
      case 0x4e: stack.push(null); break; case 0x88: stack.push(true); break; case 0x89: stack.push(false); break;
      case 0x49: { const s = readLine(); stack.push(s === '01' ? true : s === '00' ? false : Number(s)); break; }
      case 0x4a: stack.push(rdI32()); break; case 0x4b: stack.push(u8[pos++]); break;
      case 0x4d: stack.push(dv.getUint16(pos, true)); pos += 2; break;
      case 0x4c: { const v = BigInt(readLine().replace(/L$/, '')); stack.push(v >= -9007199254740991n && v <= 9007199254740991n ? Number(v) : v); break; }
      case 0x8a: { const n = u8[pos++]; stack.push(decodeLong(u8, pos, n)); pos += n; break; }
      case 0x8b: { const n = rdI32(); stack.push(decodeLong(u8, pos, n)); pos += n; break; }
      case 0x46: stack.push(parseFloat(readLine())); break;
      case 0x47: stack.push(dv.getFloat64(pos, false)); pos += 8; break;
      case 0x53: { const s = readLine(); stack.push(s.length >= 2 && (s[0] === "'" || s[0] === '"') ? s.slice(1, -1) : s); break; }
      case 0x54: { const n = rdI32(); stack.push(decodeLatin1(u8, pos, n)); pos += n; break; }
      case 0x55: { const n = u8[pos++]; stack.push(decodeLatin1(u8, pos, n)); pos += n; break; }
      case 0x56: stack.push(readLine()); break;
      case 0x58: stack.push(tdUtf8.decode(rdBytes(rdU32()))); break;
      case 0x8c: stack.push(tdUtf8.decode(rdBytes(u8[pos++]))); break;
      case 0x8d: stack.push(tdUtf8.decode(rdBytes(rdU64()))); break;
      case 0x42: stack.push(rdBytes(rdU32())); break; case 0x43: stack.push(rdBytes(u8[pos++])); break;
      case 0x8e: case 0x96: stack.push(rdBytes(rdU64())); break;
      case 0x29: case 0x5d: stack.push([]); break; case 0x74: case 0x6c: stack.push(popMark()); break;
      case 0x85: stack.push([stack.pop()]); break;
      case 0x86: { const b = stack.pop(); stack.push([stack.pop(), b]); break; }
      case 0x87: { const c = stack.pop(), b = stack.pop(); stack.push([stack.pop(), b, c]); break; }
      case 0x61: { const v = stack.pop(); if (Array.isArray(top())) top().push(v); break; }
      case 0x65: { const items = popMark(); if (Array.isArray(top())) top().push(...items); break; }
      case 0x7d: stack.push(makeDict()); break;
      case 0x75: { const items = popMark(); setPairs(top(), items); break; }
      case 0x64: { const d = makeDict(); setPairs(d, popMark()); stack.push(d); break; }
      case 0x73: { const v = stack.pop(), k = stack.pop(); if (top() && typeof top() === 'object') top()[k] = v; break; }
      case 0x8f: stack.push(new Set()); break; case 0x91: stack.push(new Set(popMark())); break;
      case 0x90: { const items = popMark(); if (top() instanceof Set) for (const x of items) top().add(x); break; }
      case 0x63: { const mod = readLine(); stack.push({ __global: true, mod, name: readLine() }); break; }
      case 0x93: { const name = stack.pop(); stack.push({ __global: true, mod: stack.pop(), name }); break; }
      case 0x52: case 0x81: { const args = stack.pop(); stack.push(applyCall(stack.pop(), args)); break; }
      case 0x92: { stack.pop(); const args = stack.pop(); stack.push(applyCall(stack.pop(), args)); break; }
      case 0x62: { const st = stack.pop(); applyBuild(top(), st); break; }
      case 0x69: { const mod = readLine(); stack.push(applyCall({ __global: true, mod, name: readLine() }, popMark())); break; }
      case 0x6f: { const items = popMark(); stack.push(applyCall(items[0], items.slice(1))); break; }
      case 0x50: stack.push(persistentLoad(readLine())); break; case 0x51: stack.push(persistentLoad(stack.pop())); break;
      default: throw new Error(`unsupported pickle opcode 0x${op.toString(16)} at offset ${pos - 1}`);
    }
  }
  throw new Error('unexpected EOF before pickle STOP');
}

function loadPyTorchBytes(u8, diskPath) {
  const storages = new Map();
  const makePers = (getBytes) => (pid) => {
    if (!Array.isArray(pid) || pid[0] !== 'storage') return pid;
    const dtype = resolveDtype(pid[1]), key = String(pid[2]);
    if (!storages.has(key)) storages.set(key, { __type: 'storage', dtype, key, bytes: getBytes(key) });
    return storages.get(key);
  };
  if (isZip(u8)) {
    const entries = readZipEntries(u8, diskPath);
    let pklName = null;
    for (const k of entries.keys()) if (k === 'data.pkl' || k.endsWith('/data.pkl')) { pklName = k; break; }
    if (!pklName) throw new Error('ZIP archive does not contain data.pkl');
    const prefix = pklName.slice(0, pklName.length - 'data.pkl'.length);
    return unpickleStream(entries.get(pklName), 0, makePers((key) => {
      const b = entries.get(`${prefix}data/${key}`);
      if (!b) throw new Error(`missing storage entry ${prefix}data/${key}`);
      return b;
    })).value;
  }
  const persLoad = makePers(() => null);
  const first = unpickleStream(u8, 0, persLoad);
  if (first.value !== PY_MAGIC) return first.value;
  let cur = unpickleStream(u8, first.pos, persLoad); // protocol_version
  cur = unpickleStream(u8, cur.pos, persLoad);       // sys_info
  const root = unpickleStream(u8, cur.pos, persLoad);
  const keys = unpickleStream(u8, root.pos, persLoad);
  const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  let pos = keys.pos;
  for (const k of keys.value || []) {
    const st = storages.get(String(k)), count = Number(dv.getBigUint64(pos, true)); pos += 8;
    const nBytes = count * (DTYPE_SIZE[st ? st.dtype : 'uint8'] || 1);
    if (st) st.bytes = u8.subarray(pos, pos + nBytes);
    pos += nBytes;
  }
  return root.value;
}

function tensorToF32Bytes(t) {
  let st = t.storage;
  const dtype = st && st._dtype ? resolveDtype(st._dtype) : (st && st.dtype ? st.dtype : 'float32');
  if (st && st._untyped_storage) st = st._untyped_storage;
  if (st && st.ref && !st.bytes) st = st.ref;
  if (!st || !st.bytes) throw new Error('tensor has missing storage bytes');
  const { shape, stride, offset } = t;
  let numel = 1, contig = true, exp = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    numel *= shape[i];
    if (shape[i] > 1 && stride[i] !== exp) contig = false;
    exp *= shape[i];
  }
  if (numel === 0) return new Uint8Array(0);
  if (contig && dtype === 'float32') return st.bytes.subarray(offset * 4, (offset + numel) * 4);
  const read = READERS[dtype];
  if (!read) throw new Error(`unsupported tensor dtype: ${dtype}`);
  const dv = new DataView(st.bytes.buffer, st.bytes.byteOffset, st.bytes.byteLength);
  const elemSz = DTYPE_SIZE[dtype], out = new Float32Array(numel);
  if (contig) { for (let i = 0; i < numel; i++) out[i] = read(dv, (offset + i) * elemSz); }
  else {
    const idx = new Array(shape.length).fill(0);
    for (let flat = 0; flat < numel; flat++) {
      let src = offset;
      for (let d = 0; d < shape.length; d++) src += idx[d] * stride[d];
      out[flat] = read(dv, src * elemSz);
      for (let d = shape.length - 1; d >= 0; d--) { if (++idx[d] < shape[d]) break; idx[d] = 0; }
    }
  }
  return new Uint8Array(out.buffer);
}

function collectTensors(node, prefix, out, seen) {
  if (!node || typeof node !== 'object' || seen.has(node)) return;
  seen.add(node);
  while (node && typeof node === 'object' && node.state && typeof node.state === 'object'
         && !node._modules && !node._parameters && !node._buffers) node = node.state;
  if (!node || typeof node !== 'object') return;
  const add = (name, t) => {
    if (!t || t.__type !== 'tensor') return;
    const full = prefix + name;
    if (!full.endsWith('.up_filter') && !full.endsWith('.down_filter') && full !== 'up_filter' && full !== 'down_filter') out.set(full, t);
  };
  if (node._parameters || node._buffers || node._modules) {
    if (node._parameters) for (const k of Object.keys(node._parameters)) add(k, node._parameters[k]);
    const nonP = node._non_persistent_buffers_set instanceof Set ? node._non_persistent_buffers_set : null;
    if (node._buffers) for (const k of Object.keys(node._buffers)) if (!nonP || !nonP.has(k)) add(k, node._buffers[k]);
    if (node._modules) for (const k of Object.keys(node._modules)) collectTensors(node._modules[k], `${prefix}${k}.`, out, seen);
    return;
  }
  for (const k of Object.keys(node)) {
    if (k.startsWith('__')) continue;
    const v = node[k];
    if (v && v.__type === 'tensor') add(k, v); else if (v && typeof v === 'object') collectTensors(v, `${prefix}${k}.`, out, seen);
  }
}

function writeSafetensors(outPath, tensors) {
  const names = Array.from(tensors.keys()).sort(), header = {}, chunks = [];
  let dataOffset = 0;
  for (const name of names) {
    const t = tensors.get(name), bytes = tensorToF32Bytes(t);
    header[name] = { dtype: 'F32', shape: t.shape, data_offsets: [dataOffset, dataOffset + bytes.length] };
    chunks.push(bytes); dataOffset += bytes.length;
  }
  const hdrBytes = teUtf8.encode(JSON.stringify(header));
  const pad = (8 - (hdrBytes.length % 8)) % 8, hdrLen = hdrBytes.length + pad;
  const out = new Uint8Array(8 + hdrLen + dataOffset);
  new DataView(out.buffer).setBigUint64(0, BigInt(hdrLen), true);
  out.set(hdrBytes, 8); out.fill(0x20, 8 + hdrBytes.length, 8 + hdrLen);
  let off = 8 + hdrLen;
  for (const c of chunks) { out.set(c, off); off += c.length; }
  const dir = Bronze.path.dirname(Bronze.path.resolve(outPath));
  if (dir) Bronze.fs.mkdir(dir, { recursive: true });
  Bronze.fs.writeBytes(outPath, out);
  return names.length;
}

function main() {
  let pklPath = null, outPath = null, key = 'G_ema', keyExplicit = false, dumpKeys = false;
  for (let i = 0; i < Bronze.args.length; i++) {
    const a = Bronze.args[i];
    if (a === '-h' || a === '--help') { console.log(USAGE); Bronze.exit(0); }
    else if (a === '--dump-keys') dumpKeys = true;
    else if (a === '--key' || a.startsWith('--key=')) {
      key = a === '--key' ? Bronze.args[++i] : a.slice(6); keyExplicit = true;
      if (!key) { console.error('error: --key needs a value'); Bronze.exit(2); }
    } else if (a.startsWith('-')) { console.error(`error: unknown flag '${a}' (try --help)`); Bronze.exit(2); }
    else if (!pklPath) pklPath = a; else if (!outPath) outPath = a;
    else { console.error(`error: unexpected argument '${a}'`); Bronze.exit(2); }
  }
  if (!pklPath || (!outPath && !dumpKeys)) { console.error(USAGE); Bronze.exit(2); }
  if (!Bronze.fs.exists(pklPath)) { console.error(`error: input file not found: ${pklPath}`); Bronze.exit(1); }
  const root = loadPyTorchBytes(Bronze.fs.readBytes(pklPath), pklPath);
  let target = root;
  if (root && typeof root === 'object' && !root._modules && !root._parameters && !root._buffers && !root.state) {
    if (key in root) target = root[key];
    else if (keyExplicit) { console.error(`error: key '${key}' not found (keys: ${Object.keys(root).join(', ')})`); Bronze.exit(1); }
  }
  const tensors = new Map();
  collectTensors(target, '', tensors, new Set());
  if (tensors.size === 0) { console.error(`error: no tensors found under key '${key}' in ${pklPath}`); Bronze.exit(1); }
  if (dumpKeys) {
    for (const name of Array.from(tensors.keys()).sort()) {
      const t = tensors.get(name), dt = t.storage && t.storage._dtype ? resolveDtype(t.storage._dtype) : (t.storage ? t.storage.dtype : 'unknown');
      console.log(`${name}\t[${t.shape.join(', ')}]\t${dt}`);
    }
  }
  if (outPath) console.error(`wrote ${writeSafetensors(outPath, tensors)} tensors to ${outPath}`);
}
main();
