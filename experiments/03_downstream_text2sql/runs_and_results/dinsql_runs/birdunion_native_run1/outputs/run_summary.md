# DIN-SQL run token summary

- Protocol: `dinsql_gert_replaces_schema_linker_k15_v4`
- Run: `birdunion_desc_sf_t0`
- Model: `deepseek-ai/DeepSeek-V3.2` (temperature=0.0; enable_thinking=false)

| Condition | Completed | Prompt Tokens | Completion Tokens | Total Tokens | Avg Tokens / Question | Avg Wall Time |
| :-- | --: | --: | --: | --: | --: | --: |
| DIN-SQL Selector (full union schema input) | 227/227 | 32843398 | 326916 | 33170314 | 146124.73 | 97.67s |

`Total Tokens` includes the LLM calls in each pipeline: four stages for native DIN-SQL and three stages for GERT.
