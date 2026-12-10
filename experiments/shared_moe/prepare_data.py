"""Prepare the shared MoE pilot corpus on Modal CPU workers."""

import gzip
import hashlib
import io
import json
import random
import re
import shutil
import tempfile
import time
from contextlib import ExitStack, closing
from pathlib import Path

import modal

app = modal.App("emo-prepare-data")
volume = modal.Volume.from_name("emo-data", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "requests==2.32.5", "numpy==2.2.6", "tokenizers==0.22.2", "zstandard==0.25.0"
)
ROOT = Path("/data/olmoe-6p5b-v1")
REPO = "allenai/OLMoE-mix-0924"
MAIN = "1e44595eaffc7491dfab23947ea4d5a62b33aff3"
ARXIV = "2a28489529f3415d648518a8a0136bb0bfc5934b"
TOKENIZER = "allenai/gpt-neox-olmo-dolma-v1_5"
TOKENIZER_REV = "8571ec72989ee67572049df907dec46cebe92335"
SPLITS = ("train", "validation", "test")
BLOCK = 4096
# Published billions of tokens, and number of disjoint shard groups per source.
SOURCES = {
    "dclm": (3860, 32),
    "starcoder": (101, 16),
    "pes2o": (57.2, 4),
    "arxiv": (21.1, 4),
    "open-web-math": (12.7, 4),
    "algebraic-stack": (12.6, 4),
    "wiki": (3.69, 2),
}


def allocate(blocks):
    weights = {k: w for k, (w, _) in SOURCES.items()}
    raw = {k: blocks * w / sum(weights.values()) for k, w in weights.items()}
    result = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - result[k], reverse=True)[
        : blocks - sum(result.values())
    ]:
        result[k] += 1
    return result


def inventory(source, rev):
    import requests

    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{rev}/data/{source}?limit=1000"
    paths = []
    while url:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        paths.extend(f["path"] for f in response.json() if f["type"] == "file")
        url = response.links.get("next", {}).get("url")
    if source == "arxiv":
        paths = [p for p in paths if re.fullmatch(r"data/arxiv/arxiv-\d{4}\.json\.gz", p)]
    return sorted(p for p in paths if p.endswith((".gz", ".zst")))


def compressed_chunks(url):
    import requests
    from urllib3.exceptions import HTTPError as StreamError

    offset = 0
    for attempt in range(6):
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if offset:
                    content_range = response.headers.get("Content-Range", "")
                    if response.status_code != 206 or not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError(f"Server did not resume at byte {offset}: {url}")
                for chunk in response.raw.stream(1024 * 1024, decode_content=False):
                    offset += len(chunk)
                    yield chunk
                return
        except (requests.ConnectionError, requests.Timeout, StreamError):
            if attempt == 5:
                raise
            print(f"Retrying {url} at compressed byte {offset}", flush=True)
            time.sleep(2 ** attempt)


class ChunkReader(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks = chunks
        self.pending = memoryview(b"")

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.pending:
            self.pending = memoryview(next(self.chunks, b""))
        count = min(len(buffer), len(self.pending))
        buffer[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        return count


def documents(rev, path):
    import zstandard

    url = f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/{path}"
    with closing(compressed_chunks(url)) as chunks, io.BufferedReader(ChunkReader(chunks)) as raw:
        if path.endswith(".gz"):
            reader = gzip.GzipFile(fileobj=raw)
        else:
            reader = zstandard.ZstdDecompressor().stream_reader(raw)
        with io.BufferedReader(reader) as lines:
            for line in lines:
                yield json.loads(line)["text"]


def pack(tokenizer, texts, files, remaining):
    import numpy as np

    batch = []
    size = 0

    def flush():
        for (split, _), encoding in zip(
            batch, tokenizer.encode_batch([s for _, s in batch], add_special_tokens=False)
        ):
            if remaining[split]:
                ids = encoding.ids[: remaining[split] - 1]
                ids.append(50279)
                files[split].write(np.asarray(ids, dtype="<u2").tobytes())
                remaining[split] -= len(ids)
        batch.clear()

    for text in texts:
        if not text:
            continue
        digest = hashlib.blake2b(text.encode(), digest_size=8, person=b"emo-sample-v1").digest()
        if digest[0] >= 64:  # Keep one quarter of documents within selected shards.
            continue
        bucket = int.from_bytes(digest[1:3], "little")
        split = "validation" if bucket < 128 else "test" if bucket < 256 else "train"
        if remaining[split]:
            batch.append((split, text))
            size += len(text)
        if len(batch) >= 128 or size >= 512000:
            flush()
            size = 0
            if not any(remaining.values()):
                return
    flush()


@app.function(
    image=image,
    volumes={"/data": volume},
    cpu=4,
    memory=8192,
    timeout=86400,
    retries=2,
    max_containers=16,
)
def prepare_part(name, revision, paths, targets):
    from tokenizers import Tokenizer

    marker = ROOT / "parts" / f"{name}.json"
    outputs = {s: ROOT / s / f"{name}.bin" for s in SPLITS}
    if marker.exists() and all(p.is_file() and p.stat().st_size == 2 * targets[s] for s, p in outputs.items()):
        return json.loads(marker.read_text())
    tokenizer = Tokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REV)
    if tokenizer.get_vocab_size() != 50280 or tokenizer.id_to_token(50279) is None:
        raise ValueError("Unexpected tokenizer vocabulary")
    remaining = targets.copy()
    used = []
    with tempfile.TemporaryDirectory() as temp:
        with ExitStack() as stack:
            files = {s: stack.enter_context(open(Path(temp) / s, "wb")) for s in SPLITS}
            for path in paths:
                used.append(path)
                with closing(documents(revision, path)) as texts:
                    pack(tokenizer, texts, files, remaining)
                if not any(remaining.values()):
                    break
            if any(remaining.values()):
                raise ValueError(f"{name} ran out of documents: {remaining}")
        for s, dest in outputs.items():
            dest.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as staged:
                with open(Path(temp) / s, "rb") as src:
                    shutil.copyfileobj(src, staged)
            Path(staged.name).replace(dest)
    record = dict(name=name, revision=revision, shards=used, tokens=targets)
    marker.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=marker.parent, delete=False) as staged:
        json.dump(record, staged)
    Path(staged.name).replace(marker)
    volume.commit()
    return record


@app.function(image=image, volumes={"/data": volume}, timeout=86400)
def prepare():
    totals = (99_183 * 16, 3200, 3200)  # 4096-token blocks in train/validation/test
    quotas = [allocate(n) for n in totals]
    jobs = []
    for source, (_, groups) in SOURCES.items():
        rev = ARXIV if source == "arxiv" else MAIN
        paths = inventory(source, rev)
        if len(paths) < groups:
            raise ValueError(f"Missing shards for {source}")
        random.Random(f"42/{source}").shuffle(paths)
        for i in range(groups):
            targets = {
                s: BLOCK * (q[source] // groups + (i < q[source] % groups))
                for s, q in zip(SPLITS, quotas)
            }
            jobs.append((f"{source}-{i:02d}", rev, paths[i::groups], targets))
    parts = list(prepare_part.starmap(jobs))
    volume.reload()
    for part in parts:
        for split, count in part["tokens"].items():
            if (ROOT / split / (part["name"] + ".bin")).stat().st_size != count * 2:
                raise ValueError(f"Incomplete shard: {part['name']} {split}")
    manifest = dict(
        dataset=REPO,
        tokenizer=TOKENIZER,
        tokenizer_revision=TOKENIZER_REV,
        seed=42,
        tokens=dict(zip(SPLITS, (n * BLOCK for n in totals))),
        parts=parts,
    )
    with tempfile.NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as staged:
        json.dump(manifest, staged, indent=2)
    Path(staged.name).replace(ROOT / "manifest.json")
    volume.commit()
    print(f"Ready: {ROOT} {manifest['tokens']}", flush=True)
