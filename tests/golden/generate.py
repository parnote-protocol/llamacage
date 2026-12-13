# SPDX-License-Identifier: MIT OR Apache-2.0
"""Regenerate the template golden files with the reference Jinja2 renderer.

Renders assets/gemma4_chat_template.jinja exactly as Hugging Face
`apply_chat_template` does (trim_blocks, lstrip_blocks, raise_exception)
for every case in cases.json and writes <case>.expected.txt.

    python3 -I tests/golden/generate.py
"""
import json
import pathlib
import sys

import jinja2

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def raise_exception(msg):
    raise jinja2.exceptions.TemplateError(msg)


def param_json(p):
    k = p["kind"]
    out = {"description": p["description"]}
    if k["type"] == "enum":
        out["type"] = "string"
        out["enum"] = k["values"]
    else:
        out["type"] = k["type"]
    return out


def tool_json(t):
    params = sorted(t["params"], key=lambda p: p["name"])
    return {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": {
                "type": "object",
                "properties": {p["name"]: param_json(p) for p in params},
                "required": [p["name"] for p in params if p["required"]],
            },
        },
    }


def messages_json(system, messages):
    out = []
    if system:
        out.append({"role": "system", "content": system})
    seq = 0
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"].strip()})
        elif m["role"] == "assistant":
            obj = {"role": "assistant", "content": m["content"].strip()}
            calls = []
            for c in m.get("tool_calls", []):
                calls.append({"id": f"call_{seq}", "type": "function",
                              "function": {"name": c["name"], "arguments": c["args"]}})
                seq += 1
            if calls:
                obj["tool_calls"] = calls
            out.append(obj)
        else:
            out.append({"role": "tool", "name": m["name"], "content": m["content"]})
    return out


def main():
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = raise_exception
    tmpl = env.from_string((ROOT / "assets/gemma4_chat_template.jinja").read_text("utf-8"))
    tools = sorted(json.loads((HERE / "tools.json").read_text("utf-8")), key=lambda t: t["name"])
    cases = json.loads((HERE / "cases.json").read_text("utf-8"))
    for name, case in cases.items():
        text = tmpl.render(
            messages=messages_json(case["system_prompt"], case["messages"]),
            tools=[tool_json(t) for t in tools] if case["use_tools"] else [],
            bos_token="<bos>",
            add_generation_prompt=case["add_generation_prompt"],
            enable_thinking=case["enable_thinking"],
        )
        (HERE / f"{name}.expected.txt").write_text(text, "utf-8")
        print(name, len(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
