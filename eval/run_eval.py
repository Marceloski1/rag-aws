import json
import sys

from rag.core.container import build_container
from rag.services.query import QueryService

svc = QueryService(build_container())
ok_source = ok_kw = total = 0
for line in open(sys.argv[1] if len(sys.argv) > 1 else "eval/golden.jsonl", encoding="utf-8"):
    case = json.loads(line)
    total += 1
    res = svc.ask(case["pregunta"])
    sources = {f["fuente"] for f in res["fuentes"]}
    hit_src = case["fuente_esperada"] in sources
    hit_kw = all(k.lower() in res["respuesta"].lower() for k in case["palabras_clave"])
    ok_source += hit_src
    ok_kw += hit_kw
    print(f"{'OK ' if hit_src and hit_kw else 'FAIL'} | src={hit_src} kw={hit_kw} | {case['pregunta']}")
print(f"\nRecuperación correcta: {ok_source}/{total} | Respuesta con palabras clave: {ok_kw}/{total}")
