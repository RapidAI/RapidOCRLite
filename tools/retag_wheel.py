#!/usr/bin/env python3
"""Copy a wheel under a different CPython tag, preserving tag order and payload.

RapidOCRLite's Python package is pure Python over a ctypes-loaded native
library (no CPython extension), so the same wheel payload is valid for every
CPython. cibuildwheel v2.23.3 predates CPython 3.14, so the cp314 wheels are
made by copying the cp313 wheel and rewriting only the python/abi tag in the
filename, the WHEEL metadata and RECORD.

Usage: retag_wheel.py <wheel> <from-pytag> <to-pytag> <outdir>
"""
import base64, csv, hashlib, io, os, shutil, sys, zipfile

src, src_tag, dst_tag, outdir = sys.argv[1:5]
name = os.path.basename(src)
parts = name[:-4].split("-")
# {distribution}-{version}(-{build})?-{python}-{abi}-{platform}.whl
idx = len(parts) - 3
if parts[idx] != src_tag or parts[idx + 1] != src_tag:
    sys.exit(f"{name}: python/abi tag is not {src_tag}")
parts[idx] = parts[idx + 1] = dst_tag
dst = os.path.join(outdir, "-".join(parts) + ".whl")
os.makedirs(outdir, exist_ok=True)

zin = zipfile.ZipFile(src)
wheel_name = [n for n in zin.namelist() if n.endswith(".dist-info/WHEEL")][0]
record_name = wheel_name[: -len("WHEEL")] + "RECORD"
new_wheel = []
for line in zin.read(wheel_name).decode().splitlines(keepends=True):
    if line.startswith("Tag: "):
        t = line[len("Tag: "):].rstrip("\r\n").split("-")
        if t[0] == src_tag and t[1] == src_tag:
            t[0] = t[1] = dst_tag
        line = "Tag: " + "-".join(t) + line[len(line.rstrip("\r\n")):]
    new_wheel.append(line)
new_wheel = "".join(new_wheel).encode()

def rec_hash(b):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode()

rows = list(csv.reader(io.StringIO(zin.read(record_name).decode())))
for row in rows:
    if row[0] == wheel_name:
        row[1] = rec_hash(new_wheel)
        row[2] = str(len(new_wheel))
buf = io.StringIO()
csv.writer(buf, lineterminator="\n").writerows(rows)
new_record = buf.getvalue().encode()

with zipfile.ZipFile(dst, "w") as zout:
    for info in zin.infolist():
        data = zin.read(info)
        if info.filename == wheel_name:
            data = new_wheel
        elif info.filename == record_name:
            data = new_record
        zout.writestr(info, data)
print(os.path.basename(dst))
