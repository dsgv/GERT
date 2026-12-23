# DIN-SQL run token summary

- Protocol: `dinsql_gert_replaces_schema_linker_k15_v4`
- Run: `birdunion_desc_sf_t0_gert_direct_run3_rerun`
- Model: `deepseek-ai/DeepSeek-V3.2` (temperature=0.0; enable_thinking=false)

| Condition | Completed | Prompt Tokens | Completion Tokens | Total Tokens | Avg Tokens / Question | Avg Wall Time |
| :-- | --: | --: | --: | --: | --: | --: |
| DIN-SQL + GERT (ours) | 227/227 | 4700469 | 252554 | 4953023 | 21819.48 | 83.61s |

`Total Tokens` includes the LLM calls in each pipeline: four stages for native DIN-SQL and three stages for GERT.
