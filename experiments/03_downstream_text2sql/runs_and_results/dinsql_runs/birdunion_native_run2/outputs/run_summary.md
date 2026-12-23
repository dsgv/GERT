# DIN-SQL run token summary

- Protocol: `dinsql_gert_replaces_schema_linker_k15_v4`
- Run: `birdunion_desc_sf_t0_run2`
- Model: `deepseek-ai/DeepSeek-V3.2` (temperature=0.0; enable_thinking=false)

| Condition | Completed | Prompt Tokens | Completion Tokens | Total Tokens | Avg Tokens / Question | Avg Wall Time |
| :-- | --: | --: | --: | --: | --: | --: |
| DIN-SQL Selector (full union schema input) | 227/227 | 33369790 | 322290 | 33692080 | 148423.26 | 102.13s |

`Total Tokens` includes the LLM calls in each pipeline: four stages for native DIN-SQL and three stages for GERT.
