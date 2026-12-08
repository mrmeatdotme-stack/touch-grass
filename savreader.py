"""Minimal SPSS .sav reader (numeric + string vars, bytecode compression, value labels).
Written because pyreadstat is unavailable in this environment."""
import struct
import pandas as pd


def read_sav(path):
    with open(path, "rb") as f:
        buf = f.read()
    pos = 0

    def take(n):
        nonlocal pos
        b = buf[pos:pos + n]
        pos += n
        return b

    def i32():
        return struct.unpack("<i", take(4))[0]

    magic = take(4)
    assert magic in (b"$FL2", b"$FL3"), magic
    take(60)  # product
    i32()  # layout
    i32()  # nominal case size
    compression = i32()
    i32()  # weight index
    ncases = i32()
    bias = struct.unpack("<d", take(8))[0]
    take(9 + 8 + 64 + 3)

    slots = []          # one entry per 8-byte slot: (var_index or None)
    variables = []      # dicts: name, type(width), label
    value_labels = {}   # var index -> {value: label}
    long_names = {}
    encoding = "utf-8"

    while True:
        rt = i32()
        if rt == 2:
            vtype = i32(); has_label = i32(); nmiss = i32(); i32(); i32()
            name = take(8).decode("latin-1").strip()
            label = ""
            if has_label:
                ln = i32()
                label = take((ln + 3) // 4 * 4)[:ln]
            if nmiss:
                take(8 * abs(nmiss))
            if vtype == -1:
                slots.append(slots[-1])  # continuation of string
            else:
                variables.append({"name": name, "width": vtype, "label": label})
                slots.append(len(variables) - 1)
        elif rt == 3:
            n = i32()
            labs = []
            for _ in range(n):
                val = take(8)
                ln = take(1)[0]
                txt = take((ln + 1 + 7) // 8 * 8 - 1)[:ln]
                labs.append((val, txt))
            assert i32() == 4
            nv = i32()
            idxs = [i32() for _ in range(nv)]
            for ix in idxs:
                vi = slots[ix - 1]
                d = value_labels.setdefault(vi, {})
                for val, txt in labs:
                    if variables[vi]["width"] == 0:
                        d[struct.unpack("<d", val)[0]] = txt
                    else:
                        d[val.rstrip(b" ")] = txt
        elif rt == 6:
            n = i32(); take(80 * n)
        elif rt == 7:
            sub = i32(); size = i32(); count = i32()
            data = take(size * count)
            if sub == 13:
                for pair in data.decode("latin-1").split("\t"):
                    if "=" in pair:
                        k, v = pair.split("=", 1)
                        long_names[k.strip()] = v
            elif sub == 20:
                encoding = data.decode("ascii").strip().lower() or "utf-8"
        elif rt == 999:
            i32()
            break
        else:
            raise ValueError(f"unknown record {rt} at {pos}")

    dec = lambda b: b.decode(encoding, errors="replace") if isinstance(b, bytes) else b
    for v in variables:
        v["label"] = dec(v["label"])
        if v["name"] in long_names:
            v["name"] = dec(long_names[v["name"]].encode("latin-1"))
    nslots = len(slots)

    # --- data ---
    rows = []
    sysmis = None
    if compression == 1:
        cmds, ci = [], 8
        def next_slot():
            nonlocal cmds, ci
            while True:
                if ci >= 8:
                    if pos >= len(buf):
                        return "EOF"
                    cmds, ci = list(take(8)), 0
                c = cmds[ci]; ci += 1
                if c == 0:
                    continue
                if c == 252:
                    return "EOF"
                if c == 253:
                    return take(8)
                if c == 254:
                    return b" " * 8
                if c == 255:
                    return sysmis
                return struct.pack("<d", c - bias)
        while True:
            raw = []
            for _ in range(nslots):
                s = next_slot()
                if s == "EOF":
                    break
                raw.append(s)
            if len(raw) < nslots:
                break
            rows.append(raw)
    else:
        while pos + 8 * nslots <= len(buf):
            rows.append([take(8) for _ in range(nslots)])

    out = {v["name"]: [] for v in variables}
    for raw in rows:
        strs = {}
        for si, s in enumerate(raw):
            vi = slots[si]
            v = variables[vi]
            if v["width"] == 0:
                if s is None:
                    out[v["name"]].append(float("nan"))
                else:
                    x = struct.unpack("<d", s)[0]
                    out[v["name"]].append(float("nan") if x < -1.7e308 else x)
            else:
                strs.setdefault(vi, b"")
                strs[vi] += s if s is not None else b" " * 8
        for vi, b in strs.items():
            v = variables[vi]
            out[v["name"]].append(dec(b[: v["width"]]).rstrip())
    df = pd.DataFrame(out)
    meta = {
        "labels": {v["name"]: v["label"] for v in variables},
        "value_labels": {variables[k]["name"]: {kk: dec(vv) for kk, vv in d.items()}
                         for k, d in value_labels.items()},
        "ncases_header": ncases,
    }
    return df, meta
