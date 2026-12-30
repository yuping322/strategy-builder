"""Provider-neutral responses and optional, explicitly requested chat completions."""

from __future__ import annotations

import difflib
import http.client
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .inputs import require
from .workspace import FILES, JSON, encode, read, reserve, run_dev, write

FORMAT = """只返回一个 JSON 对象。strategy 是完整独立 Python 源码字符串，card 是策略卡对象，
proposal 是含 hypothesis、risk、tests 的对象。或仅返回 {"stop":"原因"}。不使用 Markdown。"""


def messages(w: Path, repair: bool) -> list[dict[str, str]]:
    data = {"task": (w / "MODEL_TASK.md").read_text(encoding="utf-8")}
    if (w / "parent").exists():
        for name in FILES[:2]:
            data["parent/" + name] = (w / "parent" / name).read_text(encoding="utf-8")
    if repair:
        for name in FILES:
            if (w / "candidate" / name).exists():
                data[name] = (w / "candidate" / name).read_text(encoding="utf-8")
        if (w / "feedback.json").exists():
            data["feedback"] = encode(read(w / "feedback.json"))
    return [{"role": "system", "content": FORMAT}, {"role": "user", "content": encode(data)}]


def request(payload: JSON) -> bytes:
    url = urlsplit(os.environ["SB_ENDPOINT"])
    require(
        url.hostname
        and not (url.username or url.password or url.query or url.fragment)
        and (
            url.scheme == "https"
            or (url.scheme == "http" and url.hostname in {"localhost", "::1", "127.0.0.1"})
        ),
        "HTTPS or loopback endpoint required",
    )
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    client = cls(str(url.hostname), url.port, timeout=90)
    try:
        client.request(
            "POST",
            url.path,
            encode(payload).encode(),
            headers={
                "Authorization": "Bearer " + os.environ["SB_API_KEY"],
                "Content-Type": "application/json",
            },
        )
        response = client.getresponse()
        require(response.status == 200, f"model HTTP {response.status}")
        return json.loads(response.read(1048576))["choices"][0]["message"]["content"].encode()
    finally:
        client.close()


def unique(pairs: list) -> JSON:
    data = dict(pairs)
    require(len(pairs) == len(data), "duplicate key")
    return data


def generate(w: Path, task: JSON, args: Any) -> JSON:
    require(
        bool(args.response) != args.llm and args.model, "provide model and either response or --llm"
    )
    require(
        0 <= args.repairs <= 4 and (not args.repairs or args.llm), "repair requires explicit --llm"
    )
    for attempt in range(args.repairs + 1):
        if args.repairs or args.test:
            require(
                len(list((w / "history/development").glob("*")))
                < task["budget"]["development_tests"],
                "development budget exhausted",
            )
        dest = reserve(w, "generation", task["budget"]["generation_attempts"])
        payload = {"messages": messages(w, args.repair or attempt > 0), "model": args.model}
        write(dest / "request.json", payload)
        write(w / "feedback.json", dict(status="GENERATING", attempt=dest.name))
        try:
            if args.llm:
                raw = request(payload)
            else:
                with args.response.open("rb") as stream:
                    raw = stream.read(262145)
            require(0 < len(raw) <= 262144, "response size")
            (dest / "response.json").write_bytes(raw)
            answer = json.loads(raw, object_pairs_hook=unique)
            require(isinstance(answer, dict), "invalid model response")
            if (
                set(answer) == {"stop"}
                and isinstance(answer["stop"], str)
                and answer["stop"].strip()
            ):
                result = {"status": "STOP", "reason": answer["stop"]}
                write(w / "feedback.json", result)
                return result
            require(
                set(answer) == {"strategy", "card", "proposal"}
                and isinstance(answer["strategy"], str)
                and isinstance(answer["card"], dict)
                and isinstance(answer["proposal"], dict),
                "invalid model response",
            )
            encode(answer)
            folder = w / "candidate"
            source = answer["strategy"]
            (folder / "strategy.py").write_text(source, encoding="utf-8")
            write(folder / "card.yaml", answer["card"])
            write(folder / "proposal.json", answer["proposal"])
            if (w / "parent").exists():
                before = (w / "parent/strategy.py").read_text(encoding="utf-8")
                (dest / "changes.diff").write_text(
                    "".join(
                        difflib.unified_diff(
                            before.splitlines(True),
                            source.splitlines(True),
                            fromfile="parent",
                            tofile="candidate",
                        )
                    ),
                    encoding="utf-8",
                )
            if args.repairs or args.test:
                return run_dev(w, task)
            result = {"status": "GENERATED", "attempt": dest.name}
            write(w / "feedback.json", result)
            return result
        except (OSError, http.client.HTTPException) as exc:
            error = {"status": "FAILED", "reason": str(exc)[:1500]}
            write(dest / "error.json", error)
            write(w / "feedback.json", error)
            raise RuntimeError(str(exc)) from exc
        except (
            SyntaxError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
        ) as exc:
            error = {"status": "FAILED", "reason": str(exc)[:1500]}
            write(dest / "error.json", error)
            write(w / "feedback.json", error)
            if attempt == args.repairs or "budget exhausted" in str(exc) or "ISOLATION" in str(exc):
                raise
    raise ValueError("invalid repair count")
