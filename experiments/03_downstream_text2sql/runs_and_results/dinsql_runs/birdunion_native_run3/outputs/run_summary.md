# DIN-SQL run token summary

- Protocol: `dinsql_gert_replaces_schema_linker_k15_v4`
- Run: `birdunion_desc_sf_t0_run3`
- Model: `deepseek-ai/DeepSeek-V3.2` (temperature=0.0; enable_thinking=false)

| Condition | Completed | Prompt Tokens | Completion Tokens | Total Tokens | Avg Tokens / Question | Avg Wall Time |
| :-- | --: | --: | --: | --: | --: | --: |
| DIN-SQL Selector (full union schema input) | 227/227 | 32979864 | 330396 | 33310260 | 146741.23 | 84.88s |

`Total Tokens` includes the LLM calls in each pipeline: four stages for native DIN-SQL and three stages for GERT.
