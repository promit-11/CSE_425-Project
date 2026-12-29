"""CelebA-Spoof intra-test reader. Only the selected 112px RGB crops go into the pack."""

import os, sys, io, csv, json, math, time, random, hashlib, tempfile, shutil, zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image, UnidentifiedImageError

SPLITS = ("train", "validation", "test")
TYPES = (
    "Live",
    "Photo",
    "Poster",
    "A4",
    "Face mask",
    "Upper body mask",
    "Region mask",
    "PC",
    "Pad",
    "Phone",
    "3D mask",
)
GROUPS = {
    "Print": (1, 2, 3),
    "Paper cut": (4, 5, 6),
    "Replay": (7, 8, 9),
    "3D mask": (10,),
}
DEFAULT_LIMITS = (12000, 2500, 6000)
VERSION = "celeb425-v1"


def digest(x):
    return hashlib.sha256(x).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def safe_parts(key):
    p = PurePosixPath(str(key).replace("\\", "/"))
    check(
        not p.is_absolute() and ".." not in p.parts and ":" not in str(p),
        "Invalid relative dataset path",
    )
    return p.parts


def subject_and_path(key):
    parts = safe_parts(key)
    low = [x.lower() for x in parts]
    if "data" in low:
        parts = parts[low.index("data") + 1 :]
    check(
        len(parts) >= 4 and parts[-2].lower() in ("live", "spoof"),
        f"Expected Data/train/<identity>/live or spoof/<image>. Got {key}",
    )
    identity = parts[-3].strip().casefold()
    check(identity != "", "Missing represented subject identifier")
    if identity.isdigit():
        identity = str(int(identity))
    return identity, "/".join(parts)


class Release:
    """Open the extracted official directory or a conventional single ZIP."""

    def __init__(self, source):
        source = Path(source)
        self.z = None
        if source.is_file():
            check(
                zipfile.is_zipfile(source),
                "Extract split archives first. Supply a complete ZIP or extracted folder.",
            )
            self.z = zipfile.ZipFile(source)
            hits = [
                n
                for n in self.z.namelist()
                if n.lower().endswith("metas/intra_test/train_label.json")
                and "__MACOSX" not in n
            ]
            check(
                len(hits) == 1,
                "ZIP must contain one metas/intra_test/train_label.json.",
            )
            self.meta = hits[0].rsplit("/", 1)[0] + "/"
            base = hits[0].rsplit("/", 3)[0] + "/" if hits[0].count("/") >= 3 else ""
            self.data = next(
                (
                    base + d + "/"
                    for d in ("Data", "data")
                    if any(n.startswith(base + d + "/") for n in self.z.NameToInfo)
                ),
                None,
            )
            check(self.data, "Missing Data directory inside ZIP")
        else:
            options = [source] + (
                [p for p in source.iterdir() if p.is_dir()]
                if source.is_dir() and not (source / "metas").is_dir()
                else []
            )
            candidates = [
                p
                for p in options
                if (p / "metas/intra_test/train_label.json").is_file()
            ]
            check(
                len(candidates) == 1,
                f"Expected one CelebA-Spoof root with metas/intra_test/train_label.json under {source}. Check section 2.",
            )
            base = candidates[0]
            self.meta = base / "metas/intra_test"
            self.data = base / ("Data" if (base / "Data").is_dir() else "data")
            check(self.data.is_dir(), "Missing Data or data folder beside metas")

    def exists(self, name):
        return (
            self.meta + name in self.z.NameToInfo
            if self.z
            else (self.meta / name).is_file()
        )

    def read(self, name, metadata=False):
        base = self.meta if metadata else self.data
        if self.z:
            try:
                return self.z.read(base + name)
            except KeyError:
                raise FileNotFoundError(name) from None
        return (base / name).read_bytes()

    def close(self):
        if self.z:
            self.z.close()


def int_label(value):
    if isinstance(value,int):return int(value)
    if isinstance(value,float) and value.is_integer():return int(value)
    if isinstance(value,str) and value.strip().lstrip('-').isdigit():return int(value.strip())
    return None


def parse_labels(reader,name):
    raw=reader.read(name,True)
    signature=digest(raw)
    labels=json.loads(raw)
    del raw
    check(isinstance(labels,dict) and labels, f"Expected a nonempty path-to-attributes object in {name}")
    counts=Counter()
    lengths=Counter()
    records=[]
    problems=Counter()
    examples=[]
    all_ids=set()
    # Infer only the polarity of the binary flag. Do not change the documented subtype labels.
    for path,attr in labels.items():
        lengths[len(attr) if isinstance(attr,list) else 'non-list']+=1
        try:sid,rel=subject_and_path(path)
        except ValueError:
            problems['unexpected path']+=1
            if len(examples)<4: examples.append((str(path)[:120],'unexpected path'))
            continue
        all_ids.add(sid)
        folder=rel.split('/')[-2].lower()
        t=int_label(attr[40]) if isinstance(attr,list) and len(attr)>40 else None
        f=int_label(attr[43]) if isinstance(attr,list) and len(attr)>43 else None
        counts[folder,t,f]+=1
        if t not in range(11) or f not in (0,1):
            problems['invalid/missing subtype or flag']+=1
            if len(examples)<4: examples.append((rel,f'index40={t}, index43={f}'))
            continue
        records.append((sid,rel,t,f))
    n=len(labels)
    del labels
    print("JSON records:",n,"| annotation lengths:",dict(lengths))
    for folder in ('live','spoof'):
        sub=Counter()
        flags=Counter()
        for (fd,t,f),num in counts.items():
            if fd==folder:sub[t]+=num;flags[f]+=num
        print(f"  {folder}: subtype[40] {dict(sub.most_common(14))} | flag[43] {dict(flags.most_common(5))}")
    # Identify the flag value associated with each folder independently.
    modes={}
    for folder in ('live','spoof'):
        tallies=[sum(k for (fd,t,f),k in counts.items() if fd==folder and f==i) for i in (0,1)]
        if sum(tallies):modes[folder]=int(tallies[1]>tallies[0])
    polarity=modes.get('live')
    valid_mapping=polarity in (0,1) and modes.get('spoof')==1-polarity
    clean=[]
    for row in records:
        sid,rel,t,f=row
        is_live=rel.split('/')[-2].lower()=='live'
        if is_live!=(t==0):reason='folder vs subtype'
        elif valid_mapping and (f==polarity)!=is_live:reason='binary flag disagreement'
        else:
            clean.append(row);continue
        problems[reason]+=1
        if len(examples)<4:examples.append((rel,f'{reason}, index40={t}, index43={f}'))
    lost=n-len(clean)
    print(f"  Conflicts: {lost}/{n} ({100*lost/n:.4f}%) | {dict(problems)}")
    for path,desc in examples:print('  Example:',path,desc)
    # An optional text-file lookup gives context for the first few examples only.
    # Text labels do not replace rich annotations.
    textname=name[:-5]+'.txt'
    if examples and reader.z is None and reader.exists(textname):
        wanted={a for a,_ in examples}
        matches={}
        with (reader.meta/textname).open(encoding="utf-8-sig",errors="replace") as txt:
            for line in txt:
                parts=line.strip().rsplit(None,1)
                if len(parts)!=2:continue
                rel=parts[0].replace(chr(92),'/').lstrip('./')
                if rel.lower().startswith('data/'):rel=rel[5:]
                if rel in wanted and parts[1] in ('0','1'):matches[rel]=parts[1]
                if len(matches)==len(wanted):break
        if matches:print("  TXT flags for matching examples:",matches)
    stats=dict(total=n,excluded=lost,reasons=dict(problems),binary_live=polarity,
               coherent=valid_mapping and not problems.get('unexpected path') and lost/n<=.01)
    return clean,signature,stats,all_ids


def audit(groups):
    seen = {}
    counts = {}
    for s in SPLITS:
        ids = {r[0] for r in groups[s]}
        for other, prev in seen.items():
            check(
                ids.isdisjoint(prev),
                f"Identity leakage between {s} and {other}. Check official metadata.",
            )
        seen[s] = ids
        c = Counter(r[2] for r in groups[s])
        n = len(groups[s])
        check(0 < c[0] < n, f"{s} requires live and attack images")
        counts[s] = dict(
            n=n,
            subjects=len(ids),
            live=c[0],
            attacks=n - c[0],
            types=[c[k] for k in range(11)],
        )
    return counts


def choose_records(reader, limits, seed, allow_exclusions=False):
    files = {"train": "train_label.json", "test": "test_label.json"}
    val = next(
        (
            f
            for f in [
                "val_label.json",
                "validation_label.json",
                "dev_label.json",
                "valid_label.json",
            ]
            if reader.exists(f)
        ),
        None,
    )
    if val:
        files["validation"] = val
    groups = {}
    hashes = {}
    stats,source_ids={},{}
    for s, f in files.items():
        check(reader.exists(f), f"Missing {f} in metas/intra_test")
        print("Reading", f, flush=True)
        groups[s], hashes[f],stats[s],source_ids[s] = parse_labels(reader, f)
        print(" ", s, len(groups[s]), "records,", len({r[0] for r in groups[s]}), "IDs,",sum(r[2]==10 for r in groups[s]),"3D mask images",flush=True)
    total_lost=sum(v['excluded'] for v in stats.values())
    print('Total conflicting rows:',total_lost)
    check(all(v['coherent'] for v in stats.values()),'Review needed. Unknown paths, ambiguous binary flags, or more than 1% conflicts in a source split. Do not force the pack. Share the diagnostic output.')
    if total_lost:
        print("Exclusion preview: no conflicting rows are relabeled. Only consistently labeled rows are eligible.")
        check(allow_exclusions,'Review the audit first. To omit the reported conflicts explicitly, use --exclude-conflicts.')
    indicators = {
        int(t > 0) ^ flag for rows in groups.values() for _, _, t, flag in rows
    }
    check(
        len(indicators) == 1,
        "Binary annotation and spoof type conflict. Inspect vector indices 40 and 43.",
    )
    # Prefer test membership, then validation. Never move any sample to a different source file.
    # Exclude conflicting identities only from the lower-priority working pool.
    test_ids=source_ids["test"]
    val_ids=source_ids.get("validation",set())
    train_ids={r[0] for r in groups["train"]}
    overlap=(train_ids & (val_ids | test_ids)) | (test_ids & val_ids)
    print("Shared metadata IDs:", len(overlap), sorted(overlap)[:12], flush=True)
    if overlap:
        check(len(overlap)<=max(10, len(train_ids)//50),
              "Extensive ID overlap. Inspect the supplied split files before sampling.")
    removed = {}
    for split, blocked in (("train",test_ids | val_ids),("validation",test_ids)):
        if split not in groups: continue
        before=len(groups[split])
        groups[split]=[r for r in groups[split] if r[0] not in blocked]
        removed[split]=before-len(groups[split])
    print("Overlap exclusions from working pools:", removed,flush=True)
    notice=("" if not overlap else
        f" Shared IDs: {len(overlap)}. Excluded {removed['train']} train and {removed.get('validation',0)} validation rows before sampling. Test IDs retained.")
    if total_lost:
        breakdown='/'.join(str(stats.get(split,{}).get("excluded",0)) for split in SPLITS)
        notice+=f" Label rows omitted (train/val/test): {breakdown}."
    if not val:
        ids = sorted({r[0] for r in groups["train"]})
        random.Random(seed).shuffle(ids)
        hold = set(ids[: max(1, round(len(ids) / 9))])
        groups["validation"] = [r for r in groups["train"] if r[0] in hold]
        groups["train"] = [r for r in groups["train"] if r[0] not in hold]
    source_counts = audit(groups)
    selected = {}
    for k, (s, cap) in enumerate(zip(SPLITS, limits)):
        check(type(cap) == int and cap >= 0, "Caps must be non-negative integers")
        rows = sorted(groups[s])
        if cap and len(rows) > cap:
            rows = sorted(random.Random(seed + 100 + k).sample(rows, cap))
        selected[s] = rows
    counts = audit(selected)
    for title, classes in GROUPS.items():
        check(
            sum(counts["test"]["types"][i] for i in classes) > 0,
            f"Test has no {title}. Check metadata or increase the cap before fitting.",
        )
    return selected, dict(
        source_counts=source_counts,
        annotation_audit=stats,
        metadata_sha256=hashes,
        validation=(
            "Official " + val
            if val
            else "Seeded 1/9 train-ID holdout."
        ) + notice,
        binary_live_flag=next(iter(indicators)),
        overlap_id_count=len(overlap), overlap_exclusions=removed,
        selected=counts,
    )


def read_crop(reader, path, box_mode):
    raw = reader.read(path)
    with Image.open(io.BytesIO(raw)) as img:
        width, height = img.size
        if box_mode != "precropped":
            prefix = path.rsplit(".", 1)[0]
            box = None
            for suffix in ("_BB.txt", "_bb.txt"):
                try:
                    box = (
                        reader.read(prefix + suffix).decode("utf-8-sig").strip().split()
                    )
                    break
                except FileNotFoundError:
                    continue
            if box is None:
                raise FileNotFoundError(prefix + "_BB.txt")
            if len(box) < 4:
                raise ArithmeticError("empty box")
            try:
                x, y, w, h = map(float, box[:4])
            except ValueError:
                raise ArithmeticError("malformed box")
            if not all(math.isfinite(z) for z in (x, y, w, h)):
                raise ArithmeticError("invalid coordinates")
            sx, sy = (width / 224, height / 224) if box_mode == "xywh224" else (1, 1)
            a, b = max(0, math.floor(x * sx)), max(0, math.floor(y * sy))
            c, d = min(width, math.ceil((x + w) * sx)), min(
                height, math.ceil((y + h) * sy)
            )
            if c - a < 2 or d - b < 2:
                raise ArithmeticError("invalid box")
            img = img.crop((a, b, c, d))
        return np.asarray(
            img.convert("RGB").resize((112, 112), Image.Resampling.BILINEAR)
        )


def verify_pack(path):
    """Read every saved member, checking CRC, record counts, ID and pixel separation."""
    owners, rows = {}, {}
    size = 112 * 112 * 3
    with zipfile.ZipFile(path) as z:
        info = json.loads(z.read("audit.json"))
        for split in SPLITS:
            rows[split] = json.loads(z.read(split + ".json"))
            with z.open(split + ".rgb") as pixels:
                for _ in rows[split]:
                    crop = pixels.read(size)
                    check(len(crop) == size, "Truncated RGB member: " + split)
                    owner = owners.setdefault(digest(crop), split)
                    check(owner == split, f"Cross-split RGB overlap: {owner} and {split}")
                check(not pixels.read(1), "Extra RGB pixels in " + split)
        check(audit(rows) == info["counts"], "Packed counts changed")
    print("Verified saved ZIP: 0 shared IDs and 0 exact RGB crops across splits.", flush=True)


def pack_data(
    source, output, limits=DEFAULT_LIMITS, seed=425, box_mode="xywh224", demo=False, allow_exclusions=False
):
    """A portable, uncompressed cache. Keep it private, as it contains face crops."""
    check(box_mode in ("xywh224", "native_xywh", "precropped"), "Unknown box mode")
    check(len(limits) == 3, "Specify train, validation and test caps")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    check(not output.exists(), "Choose a new pack name or reuse the existing pack")
    scratch = tempfile.TemporaryDirectory(dir=output.parent, prefix="prep425_")
    reader = None
    try:
        reader = Release(source)
        selected, info = choose_records(reader, limits, seed, allow_exclusions)
        info.update(
            version=VERSION,
            seed=seed,
            limits=list(limits),
            box_mode=box_mode,
            demo=demo,
        )
        n = sum(map(len, selected.values()))
        print(
            "Selected before image checks:",
            {s: len(rows) for s, rows in selected.items()},
            flush=True,
        )
        check(
            shutil.disk_usage(output.parent).free > n * 38000 + 10**7,
            "Insufficient room for selected RGB pixels",
        )
        excluded = {}
        valid = defaultdict(list)
        seen = {}
        dupes = 0
        skip_log = []
        tmp = Path(scratch.name) / "pack.part"
        priority = ("test", "validation", "train")
        print("Exact RGB matches across splits: keep test first, then validation, then train.")
        matches, pair_counts = [], Counter()
        type_conflicts = binary_conflicts = 0
        repeated = Counter()
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
            for s in priority:
                rows = selected[s]
                errors = Counter()
                dropped = 0
                meta = []
                with z.open(s + ".rgb", "w", force_zip64=True) as f:
                    for j, r in enumerate(rows, 1):
                        sid, path, t, _ = r
                        try:
                            rgb = read_crop(reader, path, box_mode)
                        except (
                            ArithmeticError,
                            UnidentifiedImageError,
                            FileNotFoundError,
                        ) as ex:
                            if isinstance(ex, FileNotFoundError):
                                why = (
                                    "missing box"
                                    if str(ex).lower().endswith("txt")
                                    or ".txt" in str(ex)
                                    else "missing image"
                                )
                            else:
                                why = (
                                    "invalid box"
                                    if isinstance(ex, ArithmeticError)
                                    else "unreadable image"
                                )
                            errors[why] += 1
                            if len(skip_log) < 8:
                                skip_log.append([path, why])
                            if (
                                sum(errors.values()) >= 50
                                and sum(errors.values()) / j > 0.20
                            ):
                                raise ValueError(
                                    f"Too many input failures. Check paths and BOX_MODE. First failures: {skip_log}"
                                )
                            continue
                        b = rgb.tobytes()
                        key = digest(b)
                        if key in seen:
                            keep, keep_id, keep_path, keep_t = seen[key]
                            if keep != s:
                                dropped += 1
                                pair_counts[f"{s} matched {keep}"] += 1
                                type_conflicts += int(t != keep_t)
                                binary_conflicts += int((t == 0) != (keep_t == 0))
                                matches.append((s, sid, path, t, keep, keep_id, keep_path,
                                                keep_t, key, int(rgb.min() == rgb.max())))
                                continue
                            # Same-split copies are counted, preserving the original sampling rule.
                            dupes += 1
                            repeated[s] += 1
                        else:
                            seen[key] = (s, sid, path, t)
                        f.write(b)
                        valid[s].append(r)
                        meta.append([sid, path, t])
                        if j % 1000 == 0:
                            print(f"{s}  {j:,}/{len(rows):,}", flush=True)
                check(len(meta) + dropped + sum(errors.values()) == len(rows),
                      "Record accounting failed for " + s)
                check(
                    sum(errors.values()) <= len(rows) * 0.05,
                    f"Over 5% missing or invalid in {s}. Check release. {skip_log}",
                )
                if dropped:
                    errors["cross-split duplicate"] = dropped
                excluded[s] = dict(errors)
                print(f"{s} complete | kept {len(meta):,}/{len(rows):,} | "
                      f"cross-split copies removed {dropped:,}", flush=True)
                if dropped > len(rows) * 0.05:
                    print("REVIEW: over 5% cross-split matches. Inspect boxes and IDs before training.")
                z.writestr(s + ".json", json.dumps(meta))
            info.update(
                counts=audit(valid), excluded=excluded, within_split_duplicates=dupes,
                within_split_by_split={s: repeated[s] for s in SPLITS},
                cross_split_dedup=dict(
                    priority=list(priority), criterion="SHA-256 of 112x112 RGB bytes",
                    removed=len(matches), pairs=dict(pair_counts),
                    subtype_disagreements=type_conflicts,
                    live_vs_attack_disagreements=binary_conflicts,
                    constant_intensity_matches=sum(row[-1] for row in matches),
                ),
            )
            check(
                info["counts"]["test"]["live"] >= 4
                and info["counts"]["test"]["types"][10] >= 4,
                "Need at least 4 live and 4 mask test images for the example panels",
            )
            for g, types in GROUPS.items():
                check(
                    sum(info["counts"]["test"]["types"][i] for i in types) > 0,
                    "Missing test group " + g,
                )
            z.writestr("audit.json", json.dumps(info, sort_keys=True))
        print("Cross-split RGB exclusions:", len(matches), dict(pair_counts))
        print("Within-split repeats retained:", dict(repeated))
        print("Verifying saved pixels and metadata...", flush=True)
        verify_pack(tmp)
        if matches:
            # Keep the path-level log private and outside the pack. Never overwrite an old log.
            with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8-sig",
                    dir=output.parent, prefix="celeba425_private_duplicates_",
                    suffix=".csv", delete=False) as log:
                writer = csv.writer(log)
                writer.writerow(["removed_split", "removed_id", "removed_path", "removed_type",
                                 "kept_split", "kept_id", "kept_path", "kept_type",
                                 "rgb_sha256", "constant_intensity"])
                writer.writerows(matches)
            print("Private match log (keep local):", log.name)
            print("Subtype disagreements:", type_conflicts, "| Live vs attack:", binary_conflicts)
            if type_conflicts or any(row[-1] for row in matches):
                print("REVIEW: inspect the private log for conflicting types or flat crops before training.")
        check(not output.exists(), "Output path is already in use")
        os.replace(tmp, output)
        if skip_log:
            print("First exclusions for private review:", skip_log)
        print(
            "Private pack saved:", output, round(output.stat().st_size / 1e6, 1), "MB"
        )
        return info
    finally:
        if reader is not None:
            reader.close()
        scratch.cleanup()



def load_pack(path, work, demo):
    """Extract fixed member names. Validate byte counts and recheck subject sets."""
    verify_pack(path)
    work = Path(work)
    work.mkdir(exist_ok=True, parents=True)
    meta = {}
    images = {}
    with zipfile.ZipFile(path) as z:
        info = json.loads(z.read("audit.json"))
        check(
            info["version"] == VERSION and info["demo"] == demo,
            "Unexpected pack version or demo/research mismatch",
        )
        for s in SPLITS:
            rows = json.loads(z.read(s + ".json"))
            meta[s] = rows
            check(all(0 <= r[2] <= 10 for r in rows), "Invalid packed subtype")
            file = work / (s + ".rgb")
            check(
                z.getinfo(file.name).file_size == len(rows) * 112 * 112 * 3,
                "Invalid pixel count",
            )
            with z.open(file.name) as source, file.open("wb") as target:
                shutil.copyfileobj(source, target, 1 << 20)
            images[s] = np.memmap(
                file, mode="r", dtype="uint8", shape=(len(rows), 112, 112, 3)
            )
    check(audit(meta) == info["counts"], "Packed split metadata changed")
    return info, meta, images


def fixture(folder):
    """Software test fixture. No people or real photographs."""
    rng = np.random.default_rng(425)
    for s, base, n in [("train", 0, 12), ("val", 100, 4), ("test", 200, 6)]:
        labels = {}
        for i in range(n):
            for j, t in enumerate([0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]):
                name = (
                    f"Data/{s}/{base+i:04d}/{'live' if t==0 else 'spoof'}/{j:03d}.png"
                )
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                img = rng.integers(0, 185, (64, 80, 3), dtype=np.uint8)
                img[:, :: (3 if t else 4)] += 55
                Image.fromarray(img).save(path)
                path.with_name(path.stem + "_BB.txt").write_text("12 8 200 205 0.99")
                labels[name] = [0] * 40 + [t, 0, 0, int(t > 0)]
        d = folder / "metas/intra_test"
        d.mkdir(parents=True, exist_ok=True)
        atomic_json(d / (s + "_label.json"), labels)


def main():
    import argparse
    p=argparse.ArgumentParser(description="Check the CelebA-Spoof metadata and prepare a private Colab pack. No source images are changed.")
    p.add_argument("root",nargs="?",type=Path,default=Path.cwd(),help="Folder containing Data and metas, or its parent")
    p.add_argument("--exclude-conflicts",action="store_true",help="Explicitly omit isolated annotation conflicts and record counts. Never edits source files.")
    p.add_argument("--audit-only",action="store_true",help="Check metadata and print sampled counts without writing anything")
    p.add_argument("--output",type=Path,default=Path.cwd()/"celeba425.pack.zip")
    p.add_argument("--box-mode",choices=("xywh224","native_xywh","precropped"),default="xywh224")
    args=p.parse_args()
    root=args.root.resolve()
    if (root/"CelebA_Spoof"/"metas").is_dir() and not (root/"metas").is_dir():
        root=root/"CelebA_Spoof"
    print("Dataset:",root)
    md=root/"metas"/"intra_test"
    check(md.is_dir(),"Run from the extracted folder with Data and metas. Cannot find "+str(md))
    print("Files in intra_test:", sorted(x.name for x in md.iterdir() if x.is_file())[:30])
    for name in ["train_label.json","test_label.json"]:
        check((md/name).is_file(),"Missing "+str(md/name))
    if args.audit_only:
        reader=Release(root)
        try:
            selected,info=choose_records(reader,DEFAULT_LIMITS,425,True)
            print("Metadata audit only. No images read or files written.")
            counts=info["selected"]
        finally:reader.close()
    else:
        info=pack_data(root,args.output,box_mode=args.box_mode,allow_exclusions=args.exclude_conflicts)
        counts=info["counts"]
    print("Split rule:",info["validation"])
    print("All three identity sets are disjoint after the audit.")
    for s,c in counts.items():
        print(s,"| total",c["n"],"| IDs",c["subjects"],"| live",c["live"],"| attacks",c["attacks"],"| masks",c["types"][10])
    if args.audit_only:
        lost=sum(v["excluded"] for v in info["annotation_audit"].values())
        print("AUDIT PASSED for eligible metadata. No images checked yet.")
        print("Pack command after reviewing exclusions: py .\\Prepare_CelebA425_v3.py"+(" --exclude-conflicts" if lost else ""))
    if not args.audit_only:
        print("Image exclusions:",info["excluded"])
        print("ZIP verified. Upload this file privately to MyDrive/CSE425_CelebA/ and select pack mode.")
if __name__=="__main__":
    try:main()
    except Exception as error:
        print("STOP:",type(error).__name__,str(error),file=sys.stderr)
        sys.exit(1)
