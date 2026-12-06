"""Batched, non-streaming instruct2 inference for the pinned CosyVoice3 model."""
import hashlib
import logging
import queue
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch
from transformers import StaticCache


class BatchDecoder:
    """One fixed CUDA graph for token steps. Each lane has its own attention mask."""

    def __init__(self, lm, width, capacity=2304):
        self.lm = lm.half()
        self.model = lm.llm.model.model
        self.width = width
        self.capacity = capacity
        self.cache = StaticCache(self.model.config, max_batch_size=width, max_cache_len=capacity,
                                 device="cuda", dtype=torch.float16)
        self.index = torch.arange(capacity, device="cuda")
        self.position = torch.zeros(1, device="cuda", dtype=torch.long)
        self.left = torch.zeros(width, device="cuda", dtype=torch.long)
        self.token = torch.zeros(width, device="cuda", dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.logits = self.step()

    def forward(self, inputs, pos):
        valid = (self.index[None, :] >= self.left[:, None])[:, None, :] & (self.index <= pos[:, None])
        mask = torch.zeros_like(valid, dtype=inputs.dtype).masked_fill_(~valid, torch.finfo(inputs.dtype).min)
        positions = (pos[None, :] - self.left[:, None]).clamp_min(0)
        result = self.model(inputs_embeds=inputs, attention_mask=mask[:, None], position_ids=positions,
                            past_key_values=self.cache, use_cache=True, cache_position=pos)
        return self.lm.llm_decoder(result.last_hidden_state[:, -1]).float()

    def step(self):
        inputs = self.lm.speech_embedding(self.token[:, None])
        return self.forward(inputs, self.position)

    def sample(self, scores, history, minimum, step):
        # CosyVoice3 repetition-aware sampling (top-p .8, top-k 25, window 10).
        scores[:, self.lm.speech_token_size:] = scores[:, self.lm.speech_token_size:].masked_fill(
            (step < minimum)[:, None], -torch.inf)
        weights, ids = scores.softmax(-1).topk(25)
        weights.masked_fill_(weights.cumsum(-1) - weights >= 0.8, 0)
        choice = ids.gather(1, torch.multinomial(weights, 1))
        repeated = (history == choice).any(dim=1)
        scores.scatter_(1, choice, -torch.inf)
        alternative = torch.multinomial(scores.softmax(-1), 1)
        return torch.where(repeated, alternative[:, 0], choice[:, 0])

    def decode(self, items):
        # Left padding aligns the task marker at the end of every prompt.
        prompts = []
        limits = []
        for item in items:
            text = torch.cat((item["prompt_text"], item["text"]), 1)
            if not (text == 151646).any().item():
                raise ValueError("缺少 CosyVoice3 指令结束标记")
            boundaries = self.lm.speech_embedding.weight
            prompts.append(torch.cat((boundaries[self.lm.sos][None], self.model.embed_tokens(text)[0],
                                      boundaries[self.lm.task_id][None]), 0))
            limits.append(item["text"].shape[1] * 20)
        length = max(len(p) for p in prompts)
        if length + max(limits) > self.capacity:
            raise OverflowError("语句超过批量解码器的最大长度")
        prompts += [prompts[-1]] * (self.width-len(prompts))
        self.left.copy_(torch.tensor([length-len(p) for p in prompts], device="cuda"))
        padded = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True, padding_side="left")
        scores = self.forward(padded, self.index[:length])
        history = torch.full((self.width, 10), -1, device="cuda", dtype=torch.long)
        minimum = torch.tensor([n//10 for n in limits] + [0]*(self.width-len(items)), device="cuda")
        output = [[] for _ in items]
        active = set(range(len(items)))
        self.position.fill_(length)
        for i in range(max(limits)):
            token = self.sample(scores, history, minimum, i)
            values = token.tolist()
            for lane in list(active):
                if values[lane] >= self.lm.speech_token_size or i >= limits[lane]:
                    active.remove(lane)
                else:
                    output[lane].append(values[lane])
            if not active:
                break
            history[:, i % 10] = token
            self.token.copy_(token)
            self.graph.replay()
            scores = self.logits
            self.position.add_(1)
        return output


class VoiceBatcher:
    """Coalesce simultaneous HTTP requests on a single model-owning thread."""

    def __init__(self, voice, width, fallback, work):
        self.voice = voice
        self.width = width
        self.fallback = fallback
        self.work = work
        self.references = OrderedDict()
        self.decoder = None
        self.requests = queue.Queue()
        self.enabled = True
        threading.Thread(target=self.run, daemon=True).start()

    def submit(self, text, instruction, wav):
        future = Future()
        self.requests.put((text, instruction, wav, future))
        return future.result()

    def prepare(self, request):
        text, instruction, wav, _ = request
        frontend = self.voice.frontend
        key = hashlib.sha256(wav).digest()
        if key not in self.references:
            with tempfile.TemporaryDirectory(dir=self.work) as temp:
                path = Path(temp)/"reference.wav"
                path.write_bytes(wav)
                features = frontend.frontend_instruct2("", instruction, str(path), self.voice.sample_rate, "")
            self.references[key] = {k: features[k] for k in
                                    ("flow_prompt_speech_token", "prompt_speech_feat", "flow_embedding")}
            if len(self.references) > 64:
                self.references.popitem(last=False)
        self.references.move_to_end(key)
        prompt, _ = frontend._extract_text_token(instruction)
        for sentence in frontend.text_normalize(text, split=True):
            tokens, _ = frontend._extract_text_token(sentence)
            yield dict(self.references[key], prompt_text=prompt, text=tokens)

    def waveform(self, item, tokens):
        core = self.voice.model
        # Match CosyVoiceModel.llm_job's cap on consecutive silence tokens.
        speech = []
        quiet = 0
        for token in tokens:
            quiet = quiet+1 if token in core.silent_tokens else 0
            if quiet <= 5:
                speech.append(token)
        if not speech:
            raise ValueError("空语音")
        key = "batch_nonstream"
        core.hift_cache_dict[key] = None
        try:
            wave = core.token2wav(torch.tensor([speech]), item["flow_prompt_speech_token"],
                                  item["prompt_speech_feat"], item["flow_embedding"], 0, key, finalize=True)
            return (np.clip(wave.float().cpu().numpy(), -1, 1)*32767).astype("<i2").tobytes()
        finally:
            core.hift_cache_dict.pop(key, None)

    @torch.inference_mode()
    def synthesize(self, batch):
        if self.decoder is None:
            self.decoder = BatchDecoder(self.voice.model.llm, self.width)
        segments = [(i, s) for i, request in enumerate(batch) for s in self.prepare(request)]
        results = [bytearray() for _ in batch]
        for start in range(0, len(segments), self.width):
            group = segments[start:start+self.width]
            generated = self.decoder.decode([s for _, s in group])
            for (i, item), tokens in zip(group, generated):
                results[i].extend(self.waveform(item, tokens))
        if not all(results):
            raise ValueError("未能合成完整批次")
        return [bytes(r) for r in results]

    def run(self):
        while True:
            batch = [self.requests.get()]
            deadline = time.monotonic()+0.035
            while len(batch) < self.width:
                try:
                    batch.append(self.requests.get(timeout=max(0, deadline-time.monotonic())))
                except queue.Empty:
                    break
            started = time.monotonic()
            if self.enabled:
                try:
                    audio = self.synthesize(batch)
                    logging.info("Batch %d, speech %.2fs, wall %.2fs", len(batch),
                                 sum(map(len, audio))/48000, time.monotonic()-started)
                    for request, data in zip(batch, audio):
                        request[-1].set_result(data)
                    continue
                except (ValueError, OverflowError):
                    logging.exception("Using standard inference for this batch")
                except Exception:
                    logging.exception("Disabling accelerated inference")
                    self.enabled = False
            for text, instruction, wav, future in batch:
                try:
                    future.set_result(self.fallback(text, instruction, wav))
                except Exception as exc:
                    future.set_exception(exc)
