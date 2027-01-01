"""Rebuilds nemochonk.json with the chat template of the GGUF file.

python nemochonk.py MODEL.gguf OUT.json [folder that holds jinja2] [folder that holds markupsafe]
"""
import json, struct, sys

sys.path += sys.argv[3:]
from jinja2.sandbox import ImmutableSandboxedEnvironment


def template(path):
    f = open(path, "rb")
    one = lambda s: struct.unpack("<" + s, f.read(struct.calcsize(s)))[0]
    text = lambda: f.read(one("Q"))
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    f.read(4), one("I"), one("Q")
    for _ in range(one("Q")):
        key, kind = text(), one("I")
        if kind == 8:
            value = text()
            if key == b"tokenizer.chat_template":
                return value.decode()
        elif kind == 9:
            item, count = one("I"), one("Q")
            if item == 8:
                for _ in range(count):
                    text()
            else:
                f.read(size[item] * count)
        else:
            f.read(size[kind])


def fail(message):
    raise ValueError(message)


env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
env.globals["raise_exception"] = fail
source = env.from_string(template(sys.argv[1]))
call = lambda i, name, args: {"id": i, "type": "function", "function": {"name": name, "arguments": args}}
say = lambda role, content, **more: {"role": role, "content": content, **more}
tools = [
    {"type": "function", "function": {"name": "meteo", "description": "Météo d'une ville : \"où\", <quand>",
     "parameters": {"type": "object", "properties": {"ville": {"type": "string", "enum": ["Paris", "Lyon, a:b"]}, "a": {"type": "number", "minimum": 0.5}}, "required": ["ville"]}}},
    {"type": "function", "function": {"name": "heure"}},
]
cases = [
    ("simple", [say("user", "Bonjour")], [], "low"),
    ("system and tools", [say("system", "Sois bref."), say("user", "Quel temps ?")], tools, "high"),
    ("whole exchange", [say("system", "Aide."), say("user", "Temps et heure ?"),
      say("assistant", "Je regarde.", reasoning_content="Deux outils.", tool_calls=[call("a", "meteo", '{"ville":"Paris"}'), call("b", "heure", "{}")]),
      say("tool", "10:00", tool_call_id="b"), say("tool", "Pluie\n12 °C", tool_call_id="a"),
      say("assistant", "Il pleut."), say("user", "Merci")], tools, "max"),
    ("call without text", [say("user", "x"), say("assistant", None, tool_calls=[call("a", "heure", "")]), say("tool", "", tool_call_id="a")], tools, "high"),
    ("unknown result last", [say("user", "x"), say("assistant", "", tool_calls=[call("a", "heure", "{}")]),
      say("tool", "perdu", tool_call_id="z"), say("tool", "trouvé", tool_call_id="a")], tools, "high"),
    ("neighbours", [say("system", "Un."), say("system", "Deux."), say("user", "a"), say("user", ""), say("user", "b"),
      say("assistant", "c"), say("assistant", "d", reasoning_content="r"), say("assistant", "e"), say("user", "f")], [], "high"),
    ("late system", [say("user", "a"), say("system", "Change."), say("user", "b")], [], "low"),
]
out = [{"name": n, "messages": m, "tools": t, "effort": e,
        "prompt": source.render(messages=m, tools=t, reasoning_effort=e, bos_token="<s>", eos_token="</s>")}
       for n, m, t, e in cases]
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
