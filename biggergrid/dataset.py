"""Data checks and review import for the 25 by 25 network. Standard library only."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIDES = {"targets": (19,), "test": (19,), "validation": (19,), "train": (19,), "unknown": (13,19,23)}
FAMILIES = {"targets": 1, "test": 10, "validation": 10, "train": 40, "unknown": 6}


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def components(points, diagonal):
    remaining = set(points)
    count = 0
    neighbors = [(1,0),(-1,0),(0,1),(0,-1)]
    if diagonal:
        neighbors += [(1,1),(1,-1),(-1,1),(-1,-1)]
    while remaining:
        count += 1
        stack = [remaining.pop()]
        while stack:
            x,y = stack.pop()
            for dx,dy in neighbors:
                point = x+dx,y+dy
                if point in remaining:
                    remaining.remove(point)
                    stack.append(point)
    return count


def inspect(bits):
    if len(bits) != 625 or "1" not in bits or set(bits) - {"0","1"}:
        raise ValueError("Expected 625 binary pixels with some ink")
    ink = {(i%25, i//25) for i,p in enumerate(bits) if p == "1"}
    x,y = zip(*ink)
    if min(x) < 1 or min(y) < 1 or max(x) > 23 or max(y) > 23:
        raise ValueError("Ink touches the border")
    if min(x)+max(x) not in (23,24) or min(y)+max(y) not in (23,24):
        raise ValueError("Off center")
    holes = components(((x,y) for x in range(25) for y in range(25) if (x,y) not in ink), False) - 1
    return max(y)-min(y)+1, components(ink, True), holes


def check_noise(bits, count, field, digits):
    if len(bits) != 625 or set(bits) - {"0","1"} or bits.count("1") != count:
        raise ValueError("Malformed noise sample")
    ink = {(i%25,i//25) for i,c in enumerate(bits) if c=="1"}
    margin = (25-field)//2
    if any(not (margin <= c < 25-margin) for xy in ink for c in xy):
        raise ValueError("Noise outside its sampling region")
    if components(ink, True) < 8:
        raise ValueError("Too few separate groups of pixels")
    mask = int(bits,2)
    if any((mask & g).bit_count()*100 > 35*(mask | g).bit_count() for g in digits):
        raise ValueError("Noise overlaps a known digit too closely")


def entries(row):
    if "patterns" in row:
        for i,bits in enumerate(row["patterns"]):
            yield f"{row['id']}.{chr(65+i)}", -1, bits
    else:
        for d,bits in enumerate(row["digits"]):
            yield f"{row['id']}.{d}", d, bits


def validate(data):
    ids, seen, families = set(), {}, {}
    if set(data) != set(SIDES) | {"non_digits","validation_noise"}:
        raise ValueError("Missing or unexpected set")
    for split in SIDES:
        rows = data[split]
        sizes = {}
        for row in rows:
            name, code = row["family"], row["id"]
            if families.setdefault(name.casefold(), split) != split:
                raise ValueError(f"Shared family {name}")
            sizes.setdefault(name, []).append(row["height"])
            if code in ids or len(row["digits"]) != 10:
                raise ValueError(f"Invalid row {code}")
            ids.add(code)
            for d, bits in enumerate(row["digits"]):
                key = f"{code}.{d}"
                if bits in seen:
                    raise ValueError(f"Duplicate {key} and {seen[bits]}")
                seen[bits] = key
                height, parts, holes = inspect(bits)
                if height != row["height"]:
                    raise ValueError(f"{key} has height {height}")
                if split != "unknown":
                    allowed = {0: (1,), 4: (0,1), 6: (1,), 8: (2,), 9: (1,)}.get(d, (0,))
                    if parts != 1 or holes not in allowed:
                        raise ValueError(f"{key} has {parts} parts and {holes} holes")
        if len(sizes) != FAMILIES[split] or any(tuple(s) != SIDES[split] for s in sizes.values()):
            raise ValueError(f"Wrong family count or sizes in {split}")

    digits = [int(bits,2) for bits in seen]
    noise = data["non_digits"]
    if len(noise) != 10:
        raise ValueError("Expected ten rows of noise")
    for n,row in enumerate(noise,1):
        if (row["id"] != f"N{n:02}" or row["label"] != "Unknown" or
                row["field"] != (25 if n<=5 else 19) or len(row["patterns"]) != 10):
            raise ValueError("Invalid noise metadata")
        for key, _, bits in entries(row):
            if bits in seen:
                raise ValueError(f"Duplicate {key} and {seen[bits]}")
            seen[bits] = key
            check_noise(bits, row["ink"], row["field"], digits)

    extra = data["validation_noise"]
    if len(extra)!=1:
        raise ValueError("Expected one row of validation noise")
    row = extra[0]
    if (row["id"]!="VN01" or row["label"]!="Unknown" or row["field"]!=25
            or row["ink"]!=75 or len(row["patterns"])!=10):
        raise ValueError("Invalid validation noise metadata")
    for key, _, bits in entries(row):
        if bits in seen:
            raise ValueError(f"Duplicate {key} and {seen[bits]}")
        seen[bits] = key
        check_noise(bits, row["ink"], row["field"], digits)


def load():
    data = {s:json.loads((ROOT / "data" / f"{s}.json").read_text(encoding="utf-8")) for s in (*SIDES,"non_digits","validation_noise")}
    validate(data)
    return data


def reviewed(path):
    """Import explicit human decisions. Never work from an unreviewed candidate."""
    data = load()
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    # A previous 890-item review still identifies the original checkpoint exactly.
    # It cannot confer approval on the ten new validation samples.
    previous = {s:rows for s,rows in data.items() if s!="validation_noise"}
    if report.get("dataset") == digest(previous):
        data = previous
    if report.get("dataset") != digest(data):
        raise ValueError("The review does not match these exact pixels and labels")
    marks = report["decisions"]
    result = {}
    ids = set()
    for split, rows in data.items():
        kept = []
        for row in rows:
            for key,d,bits in entries(row):
                ids.add(key)
                if marks.get(key) not in ("keep", "exclude"):
                    raise ValueError(f"Pending review for {key}")
                if marks[key] == "keep":
                    kept.append((key, d, bits))
        result[split] = kept
    if set(marks) != ids:
        raise ValueError("Unknown drawing ID in review")
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        for split, items in reviewed(sys.argv[1]).items():
            if split in ("non_digits", "validation_noise"):
                print(split, "kept", len(items))
                continue
            print(split, "kept", len(items), "per digit", [sum(d==i for _,d,_ in items) for i in range(10)])
    else:
        print("Checked dataset", digest(load()))
