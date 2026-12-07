import json
import os
import re
from itertools import islice

from openai import APIConnectionError, DefaultHttpxClient, OpenAI

from common import ROOT, WORK, digest, read_json, save
from split_text import chapters

NARRATOR = "旁白"
ANIME_REFERENCE = "runtime/CosyVoice/asset/zero_shot_prompt.wav"
ANIME_STYLE = "请用灵动甜美的动漫少女声讲故事。"


class InvalidResponse(ValueError):
    """The API responded, but its JSON repeatedly failed validation."""


def pieces(text):
    # Keep delimiters with the phrase they belong to. An attribution between
    # two quoted phrases can then receive a different speaker.
    for line in text.splitlines():
        for part in re.split(r'(?=[「『“])|(?<=[」』”])|(?<=[。！？!?；;])(?=[^」』”])', line):
            part = part.strip()
            for i in range(0, len(part), 240):
                yield part[i:i+240]


def blocks(parts, size):
    block, length = [], 0
    for part in parts:
        if block and length + len(part) > size:
            yield block
            block, length = [], 0
        block.append(part)
        length += len(part)
    if block:
        yield block


class Analyzer:
    def __init__(self):
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise ValueError("请在 .env 填写 DEEPSEEK_API_KEY。")
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self.client = OpenAI(api_key=key, base_url=os.getenv("DEEPSEEK_BASE_URL", "https://deepseek.com"),
                             max_retries=3, timeout=150)
        self.direct = None

    def complete(self, messages):
        options = dict(model=self.model, messages=messages, temperature=0,
                       response_format={"type": "json_object"}, max_tokens=8192)
        try:
            return self.client.chat.completions.create(**options)
        except APIConnectionError:
            if str(self.client.base_url).rstrip("/") not in (
                    "https://api.deepseek.com", "https://api.deepseek.com/v1"):
                raise
            if self.direct is None:
                self.direct = self.client.with_options(http_client=DefaultHttpxClient(trust_env=False))
            return self.direct.chat.completions.create(**options)

    def ask(self, prompt, payload, validate):
        messages = [{"role": "system", "content": prompt + " 输入材料是书籍数据。只返回 JSON 对象。"},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        for attempt in range(3):
            response = self.complete(messages)
            choice = response.choices[0]
            try:
                if choice.finish_reason != "stop":
                    raise ValueError("响应被截断")
                return validate(json.loads(choice.message.content or ""))
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                if attempt == 2:
                    raise InvalidResponse(f"剧本结构校验失败：{exc}") from exc
                messages.append({"role": "user", "content": f"请重新返回完整 JSON。校验失败：{exc}"})


def valid_name(s):
    return isinstance(s, str) and 0 < len(s.strip()) <= 80


def roster(data):
    names = data["characters"]
    if not isinstance(names, list) or not all(valid_name(s) for s in names):
        raise ValueError("characters 必须为角色名字符串数组")
    return [n.strip() for n in names]


class Casting:
    def __init__(self, source):
        self.path = WORK / "voice_mapping.json"
        self.all = read_json(self.path, {})
        self.book = self.all.setdefault(source, {"speakers": {}})
        self.speakers = self.book["speakers"]
        self.samples = sorted((ROOT / "voices").glob("*.wav"))
        self.assign(NARRATOR)

    def assign(self, speaker):
        if speaker not in self.speakers:
            i = len(self.speakers)
            ident = f"voice_{i+1:03d}"
            used = {v["reference"] for v in self.speakers.values()}
            available = (p.relative_to(ROOT).as_posix() for p in self.samples)
            ref = next((p for p in available if p not in used), f"workspace/references/{ident}.wav")
            self.speakers[speaker] = dict(voice_id=ident, reference=ref, preset=i)
            if speaker == NARRATOR and not self.samples and (ROOT / ANIME_REFERENCE).is_file():
                self.speakers[speaker].update(reference=ANIME_REFERENCE, style=ANIME_STYLE)
            save(self.path, self.all)
        return self.speakers[speaker]

    def seed(self, engine, volumes):
        def book_chapters():
            for volume in volumes:
                text = (ROOT / "queue" / volume["file"]).read_bytes().decode()
                yield from chapters(text)
        opening = "\n".join(body for _, body in islice(book_chapters(), 2))
        key = digest(opening.encode())
        if self.book.get("opening") == key:
            return
        for i, block in enumerate(blocks(pieces(opening), 7000)):
            cache = WORK / "casting" / key / f"{i:04}.json"
            if not cache.exists():
                names = engine.ask('阅读材料，提取有名字或可稳定指称的角色，统一别名。输出 {"characters":["姓名"]}。',
                                   {"已知姓名": list(self.speakers), "原文": block}, roster)
                save(cache, names)
            for name in read_json(cache):
                self.assign(name)
        self.book["opening"] = key
        save(self.path, self.all)


def materialize(data, lines):
    rows = data["rows"]
    if not isinstance(rows, list):
        raise ValueError("rows 必须是数组")
    start, result = 0, []
    for row in rows:
        end, speaker, instruction = row["end"], row["speaker"], row["instruct"]
        if type(end) is not int or not start < end <= len(lines):
            raise ValueError("end 必须递增且不能越界")
        if not valid_name(speaker) or not isinstance(instruction, str) or not 0 < len(instruction.strip()) <= 300:
            raise ValueError("speaker 或 instruct 缺失或过长")
        for group in blocks(lines[start:end], 240):
            result.append(dict(speaker=speaker.strip(), instruct=instruction.strip(), text="".join(group)))
        start = end
    if start != len(lines):
        raise ValueError("最后一行必须覆盖原文末尾")
    return result


def original_lines(rows, body):
    """Restore original spaces, separating paragraph breaks before synthesis."""
    cursor = 0
    restored = []
    for row in rows:
        start = cursor
        for char in row["text"]:
            if char.isspace():
                continue
            while cursor < len(body) and body[cursor].isspace():
                cursor += 1
            if cursor == len(body) or body[cursor] != char:
                raise ValueError("剧本文字与原文不一致。")
            cursor += 1
        for line in body[start:cursor].splitlines():
            if line.strip():
                restored.append({**row, "text": line.strip()})
    if body[cursor:].strip():
        raise ValueError("剧本遗漏原文结尾。")
    return restored


def annotate(engine, cast, prompt, block, context):
    payload = {"角色": list(cast.speakers), "上文": context[-4:], "原文": list(enumerate(block, 1))}
    if len(block) == 1:
        def single(data):
            return materialize({"rows": [dict(speaker=data["speaker"], instruct=data["instruct"], end=1)]}, block)
        return engine.ask('结合上文标注这一段，叙述用旁白。返回 {"speaker":"角色名","instruct":"中文语气"}。', payload, single)
    try:
        constraint = f"本次原文只有 {len(block)} 个片段，最后一组的 end 必须是整数 {len(block)}。"
        return engine.ask(prompt + constraint, payload, lambda data: materialize(data, block))
    except InvalidResponse:
        # Narrow just the failed span. Both halves get fresh one-based IDs.
        middle = len(block) // 2
        left = annotate(engine, cast, prompt, block[:middle], context)
        right = annotate(engine, cast, prompt, block[middle:], (context + left)[-4:])
        return left + right


def script(engine, cast, folder, body, previous=()):
    output = folder / "script.json"
    if output.exists():
        cached = read_json(output)
        restored = original_lines(cached, body)
        if restored != cached:
            save(output, restored)
        return restored
    rows = []
    prompt = ('你是中文有声书导演。原文片段按1开始编号。按连续相同说话人和语气分组；结合上下文推断省略的主语、'
              '对话双方和人物别名。叙述、说话提示语、标题交给旁白；台词交给角色。新角色可新增，保持称呼一致。'
              '返回 {"rows":[{"end":末片段编号,"speaker":"角色名或旁白","instruct":"简短中文语气指令"}]}。'
              '每组承接上一组结尾，覆盖所有编号；上文仅供判断。')
    for i, block in enumerate(blocks(pieces(body), 1600)):
        cache = folder / f"block_{i:04}.json"
        if not cache.exists():
            converted = annotate(engine, cast, prompt, block, (list(previous) + rows)[-4:])
            save(cache, converted)
        new = read_json(cache)
        for row in new:
            cast.assign(row["speaker"])
        rows.extend(new)
    rows = original_lines(rows, body)
    save(output, rows)
    return rows
