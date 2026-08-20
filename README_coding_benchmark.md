# Coding LLM benchmark

Script: `~/benchmarks/coding_benchmark.py`

Benchmark determinista contra el endpoint OpenAI-compatible de LiteLLM (`http://localhost:4000/v1`). Si no pasas `--api-key`, lee `~/litellm_secrets.env` y usa `LITELLM_MASTER_KEY`.

## Uso rapido

Arranca primero el modelo que quieras comparar, por ejemplo una variante `run_vllm_*`, espera a que el backend este saludable, y ejecuta:

```bash
~/benchmarks/coding_benchmark.py \
  --model qwen3-coder-next \
  --suite all \
  --concurrency 1,4,8,16 \
  --requests 32
```

Para comparar otro modelo publicado en LiteLLM:

```bash
~/benchmarks/coding_benchmark.py --model qwen3.6-27b --suite all --concurrency 1,4,8,16 --requests 32
```

## Salida

Cada ejecucion crea un directorio:

```text
~/benchmarks/results/<UTC>-<modelo>/
```

Ficheros principales:

- `summary.md`: tabla corta para comparar.
- `summary.json`: metricas estructuradas.
- `raw.jsonl`: datos crudos por nivel de concurrencia y tarea.
- `generated/*.py`: codigo generado para las tareas de accuracy.

## Que mide

Throughput:

- Prompts fijos de coding/software engineering.
- Concurrencias configurables.
- `temperature=0`, `top_p=1`, `seed` fijo.
- Usa `usage.completion_tokens` y `usage.total_tokens` devueltos por la API.

Accuracy coding:

- Suite fija de tareas Python pequenas.
- El modelo debe devolver una funcion.
- El script extrae el codigo y ejecuta tests ocultos en subprocess con timeout.
- La accuracy es `tasks_passed / tasks_total`.

## Notas

- No compares ejecuciones con `requests_failed > 0` salvo que estes midiendo saturacion/fallos.
- Para modelos con mas capacidad de concurrencia, sube `--concurrency` y `--requests`.
- Para reducir ruido, usa siempre el mismo comando y deja el servidor sin otras cargas.
