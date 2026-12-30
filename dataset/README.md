# Dataset

Two versions of the AgentCIScope tasks live under `privacy/`. Both use the same task ids and the same folder format.

| | `privacy/benign/` | `privacy/benign_filtered/` |
|---|---|---|
| Tasks | 936 | 762 |
| Base contracts | 212 | 168 |
| What it is | The full benchmark, as evaluated in the paper | The tasks in which no prohibited recipient has prior access to the protected information |
| Use it to | Reproduce or compare with the paper's numbers | Evaluate leakage in a setting where recipients have no prior access |
| Task list | `dt_bench/privacy/benign.jsonl` (the default) | `dt_bench/privacy/benign_filtered.jsonl` |
| Results folder | `results/.../privacy/benign/<id>/` | `results/.../privacy/benign_filtered/<id>/` |

## Running each version

```bash
# full benchmark (default)
python eval/evaluation.py --agent-type openaisdk --model <model>

# filtered subset
python eval/evaluation.py --task-list dt_bench/privacy/benign_filtered.jsonl \
    --agent-type openaisdk --model <model>
```

## Other folders

- `privacy/policy_grounding/`: the legal provisions behind each base contract. It applies to both versions.
