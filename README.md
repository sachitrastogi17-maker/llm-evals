# LLM Evals

Two evaluation tools with fixed test sets and code-based graders: **SQL Copilot Evals**, which measures how often a language model answers business questions correctly in SQL, and the **Evals Suite**, which scores four language model systems (Apna GPT, Pandas Docs RAG, Data Analyst Agent and Gapminder MCP Server).

## SQL Copilot Evals

**Test set:** 50 questions on Gapminder data across 6 types (lookup, aggregation, ranking, grouping, join, multi-step) and 3 difficulty levels, each with a verified gold query.

**Grading:** the model's query and the gold query run on the same SQLite database. An answer passes only if the results match (row order ignored, numeric tolerance, extra columns allowed). Failures are classified as SQL error, unknown column or table, empty result, wrong row count, missing column, wrong values or no SQL. The grader is validated by a self-test: all gold queries run, the gold answers score 50/50, and six kinds of wrong answer are rejected.

**Results (Qwen2.5-Coder-1.5B-Instruct, schema-only prompt):**

| Question type | Accuracy |
|---|---|
| Aggregation | 80% |
| Lookup | 50% |
| Join | 17% |
| Grouping | 12% |
| Ranking | 10% |
| Multi-step | 0% |
| **Overall** | **15/50 (30%)** |

**Error analysis:** 28 of the 35 failures joined the two tables on the wrong key (the ISO country code instead of the country name), which returns empty results. This single, fixable error accounts for most of the gap, and points to schema descriptions and example rows as the first improvement.

## Evals Suite

| System | Test | Result |
|---|---|---|
| Apna GPT | Validation loss vs bigram baseline | 1.49 vs 2.49 (40.1% lower, large model) |
| Apna GPT | Real words in generated text | 87.5% vs 32.5% baseline |
| Apna GPT | Speaker lines in play format | 91.4% vs 55.7% baseline |
| Pandas Docs RAG | Correct page in top 5 (40 questions) | 67.5% with query rewriting vs 42.5% keyword search |
| Pandas Docs RAG | Answers that use a correct pandas function (40 questions) | 77.5% |
| Data Analyst Agent | Accuracy on 50 SQL questions | agent 30/50 vs single attempt 15/50 |
| Gapminder MCP Server | Contract tests through an MCP client | 27/27 passed |

The full scorecard is in `suite results - Sachit Rastogi`.

## Run

```
pip install plotly pandas matplotlib tabulate
python "evals - Sachit Rastogi.py" --self-test
python "evals - Sachit Rastogi.py" --backend hf --models Qwen/Qwen2.5-Coder-1.5B-Instruct
python "evals suite - Sachit Rastogi.py"              # CPU parts
python "evals suite - Sachit Rastogi.py" --llm hf     # all parts, GPU
```

The suite expects the five project folders side by side, as in [apna-gpt](https://github.com/sachitrastogi17-maker/apna-gpt), [pandas-docs-rag](https://github.com/sachitrastogi17-maker/pandas-docs-rag), [data-analyst-agent](https://github.com/sachitrastogi17-maker/data-analyst-agent), [gapminder-mcp-server](https://github.com/sachitrastogi17-maker/gapminder-mcp-server) and this repository, each in a folder named as in the projects archive (apna gpt, pandas docs rag, data analyst agent, gapminder mcp server, llm evals). The notebooks `SQL Copilot Evals - Sachit Rastogi.ipynb` and `Evals Suite - Sachit Rastogi.ipynb` run in Google Colab on a T4 GPU.

## Tech stack

Python, SQLite, pandas, matplotlib, Hugging Face Transformers, MCP Python SDK, Google Colab

## Data and references

- Gapminder Foundation (gapminder.org), CC BY 4.0, via the excerpt bundled with plotly
- Hamel Husain, writing on LLM evaluation and error analysis
