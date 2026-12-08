import sqlite3, zlib, gzip, re, glob, json, sys, os

def varint(b, i):
    shift = 0
    val = 0
    while True:
        if i >= len(b) or shift > 63:
            return None
        c = b[i]
        i += 1
        val |= (c & 0x7f) << shift
        if not c & 0x80:
            return val, i
        shift += 7

def parse(b):
    # returns the length-delimited chunks of a protobuf message, or None if b is not one
    if not b:
        return None
    i = 0
    out = []
    while i < len(b):
        r = varint(b, i)
        if r is None:
            return None
        tag, i = r
        fn, wt = tag >> 3, tag & 7
        if fn == 0 or fn > 5000:
            return None
        if wt == 0:
            r = varint(b, i)
            if r is None:
                return None
            _, i = r
        elif wt == 1:
            i += 8
        elif wt == 5:
            i += 4
        elif wt == 2:
            r = varint(b, i)
            if r is None:
                return None
            n, i = r
            if i + n > len(b):
                return None
            out.append(b[i:i + n])
            i += n
        else:
            return None
        if i > len(b):
            return None
    return out

def strings(b, depth=0):
    if depth > 12:
        return []
    parts = parse(b)
    if parts is not None:
        out = []
        for p in parts:
            out.extend(strings(p, depth + 1))
        return out
    try:
        s = b.decode('utf-8')
    except UnicodeDecodeError:
        return []
    if not s or not all(ch.isprintable() or ch in '\n\t\r' for ch in s):
        return []
    return [s]

ID = re.compile(r'^[\W_]*(?:[0-9a-fA-F]{8}-[0-9a-fA-F-]{27}|[0-9a-f]{32}|call_\d+|[A-Za-z0-9_\-]{20,30})[\W_]*$')
def keep(s):
    s = s.strip()
    return bool(s) and not ID.match(s)

LABEL = {14: 'USER', 15: 'AGENT', 17: 'ERROR', 132: 'TOOL', 101: 'OTHER'}
path = glob.glob('sessions/antigravity/raw-conversations/*.db')[0]
con = sqlite3.connect('file:' + path + '?mode=ro&immutable=1', uri=True)
rows = con.execute('select idx, step_type, step_payload from steps order by idx').fetchall()
steps = []
for idx, st, pl in rows:
    b = pl or b''
    for fn in (zlib.decompress, gzip.decompress):
        try:
            b = fn(b)
            break
        except Exception:
            pass
    texts = [s.strip() for s in strings(b) if keep(s)]
    steps.append({'step': idx, 'type': st, 'label': LABEL.get(st, str(st)), 'text': texts})

outdir = sys.argv[1] if len(sys.argv) > 1 else 'sessions/antigravity/readable'
os.makedirs(outdir, exist_ok=True)
with open(os.path.join(outdir, 'conversation_full.json'), 'w') as f:
    json.dump(steps, f, indent=2, ensure_ascii=False)
def write(name, labels):
    with open(os.path.join(outdir, name), 'w') as f:
        for s in steps:
            if s['label'] in labels:
                f.write('[%s] step %s\n%s\n\n' % (s['label'], s['step'], '\n'.join(s['text'])))
write('conversation_chat_only.txt', {'USER', 'AGENT', 'ERROR'})
write('conversation_full.txt', set(LABEL.values()))
print(len(steps), 'steps written to', outdir)
