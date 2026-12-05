"""Lossless volume queue. Offsets refer to the decoded source, including its newlines."""
import codecs
import re
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

from common import ROOT, WORK, digest, read_json, save, write_bytes

NUM = r"[零〇一二两三四五六七八九十百千万\d]+"
VOLUME = re.compile(rf"^(第\s*{NUM}\s*[卷篇](?![、，。！？])|Vol\.\s*\d+|短篇集(?=$|\s)|短篇(?=$|\s))", re.I)
CHAPTER = re.compile(rf"^(?:第\s*({NUM})\s*[章节回]|Chapter\s+(\d+)|序章|楔子|前言|终章|尾声|后记|附录)(?=$|[\s：:·\-])", re.I)


def decode(data):
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16"), "UTF-16"
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            result = data.decode(encoding)
            if "\0" in result:
                raise ValueError("文本包含 NUL 字节，请检查源文件编码。")
            return result, encoding
        except UnicodeDecodeError:
            continue
    raise ValueError("无法按 UTF-8 或 GBK/GB18030 无损读取。")


def import_zip(path):
    directory = ROOT / "input"
    directory.mkdir(exist_ok=True)
    with ZipFile(path) as archive:
        for info in archive.infolist():
            name = Path(info.filename.replace("\\", "/")).name
            if info.is_dir() or not name.lower().endswith(".txt"):
                continue
            if not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]+', name) or Path(name).is_reserved():
                raise ValueError("ZIP 含 Windows 不支持的文件名。")
            target = directory / name
            data = archive.read(info)
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f"同名输入内容不同：{name}")
            if not target.exists():
                write_bytes(target, data)


def chapter_number(value):
    if not value:
        return None
    if value.isdecimal():
        return int(value)
    digits = dict(zip("零一二三四五六七八九", range(10)), 〇=0, 两=2)
    total = section = last = 0
    for char in value:
        if char == "万":
            total += (section + last or 1) * 10000
            section = last = 0
        elif char in "十百千":
            section += (last or 1) * {"十": 10, "百": 100, "千": 1000}[char]
            last = 0
        else:
            last = last * 10 + (int(char) if char.isdecimal() else digits[char])
    return total + section + last


def headings(text):
    offset = 0
    for line in text.splitlines(keepends=True):
        title = line.strip()
        if len(title) <= 100:
            vol = VOLUME.match(title)
            chap = CHAPTER.match(title)
            if not chap and not re.search(r"[。！？，；、]", title):
                chap = re.match(rf"^第\s*({NUM})\s*章(?=[\u3400-\u9fff])", title)
            if vol or chap:
                key = re.sub(r"\s+", "", vol[1]).casefold() if vol else None
                number = chapter_number(next((g for g in chap.groups() if g), None)) if chap else None
                yield offset, title, key, number
        offset += len(line)


def chapters(text):
    markers = list(headings(text))
    if len(markers) > 1 and markers[0][2] and not markers[1][2]:
        header = text[markers[0][0]:markers[1][0]].strip()
        if header == markers[0][1]:
            markers = markers[1:]
    if not markers:
        return [("正文", text)]
    starts = [0] + [h[0] for h in markers[1:]] + [len(text)]
    return [(h[1], text[a:b]) for h, a, b in zip(markers, starts, starts[1:])]


def volumes(text):
    markers = list(headings(text))
    labeled = [h for h in markers if h[2]]
    if labeled:
        starts = [next(group)[0] for _, group in groupby(labeled, key=lambda h: h[2])]
        starts[0] = 0
    else:
        starts = [0]
        previous = None
        for offset, _, _, number in markers:
            reset = previous is not None and number is not None and number <= previous
            if offset > starts[-1] and (reset or offset - starts[-1] >= 100_000):
                starts.append(offset)
            if number is not None:
                previous = number
    return [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]


def prepare():
    queue = ROOT / "queue"
    queue.mkdir(exist_ok=True)
    inputs = ROOT / "input"
    inputs.mkdir(exist_ok=True)
    manifest = WORK / "queue.json"
    old = {v["file"]: v["sha256"] for v in read_json(manifest, [])}
    items = []
    for source in sorted(inputs.glob("*.txt"), key=lambda p: p.name.casefold()):
        body, encoding = decode(source.read_bytes())
        if not body.strip():
            continue
        occurrences = {}
        for volume in volumes(body):
            data = volume.encode()
            sha = digest(data)
            occurrences[sha] = occurrences.get(sha, 0) + 1
            key = digest(f"{source.name}\0{sha}\0{occurrences[sha]}".encode())
            name = f"Vol_{len(items)+1:03d}.txt"
            path = queue / name
            previous = digest(path.read_bytes()) if path.exists() else None
            if previous != sha:
                if previous and previous != old.get(name):
                    raise ValueError(f"队列文件已有手工修改：{name}")
                write_bytes(path, data)
            items.append(dict(id=key, source=source.name, file=name, sha256=sha,
                              encoding=encoding, characters=len(volume), chapters=len(chapters(volume))))
    for name in old.keys() - {v["file"] for v in items}:
        if re.fullmatch(r"Vol_\d+\.txt", name):
            path = queue / name
            if path.exists() and digest(path.read_bytes()) == old[name]:
                path.unlink()
    save(manifest, items)
    return items
