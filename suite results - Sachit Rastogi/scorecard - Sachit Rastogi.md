# LLM Evals Suite: scorecard

Run on 14 Dec 2026, Google Colab, T4 GPU. Language model: Qwen2.5-Coder-1.5B-Instruct (SQL) and Qwen2.5-1.5B-Instruct (RAG).

| Project | Metric | Value | Test size |
|---|---|---|---|
| Apna GPT | validation loss (bigram baseline) | 2.493 |  |
| Apna GPT | validation loss (Apna GPT) | 1.681 |  |
| Apna GPT | loss reduction vs baseline % | 32.6 |  |
| Apna GPT | real-word rate % (baseline) | 32.5 | 5 samples x 600 chars |
| Apna GPT | real-word rate % (Apna GPT) | 87.5 | 5 samples x 600 chars |
| Apna GPT | speaker lines in play format % (baseline) | 55.7 |  |
| Apna GPT | speaker lines in play format % (Apna GPT) | 91.4 |  |
| Pandas Docs RAG | hit@5 % (BM25) | 30.0 | 40 |
| Pandas Docs RAG | MRR (BM25) | 0.248 | 40 |
| Pandas Docs RAG | hit@5 % (TF-IDF) | 37.5 | 40 |
| Pandas Docs RAG | MRR (TF-IDF) | 0.239 | 40 |
| Pandas Docs RAG | hit@5 % (Hybrid (BM25 + TF-IDF)) | 42.5 | 40 |
| Pandas Docs RAG | MRR (Hybrid (BM25 + TF-IDF)) | 0.252 | 40 |
| Pandas Docs RAG | hit@5 % (Dense (MiniLM)) | 52.5 | 40 |
| Pandas Docs RAG | MRR (Dense (MiniLM)) | 0.443 | 40 |
| Pandas Docs RAG | hit@5 % (Hybrid (BM25 + TF-IDF + Dense (MiniLM))) | 52.5 | 40 |
| Pandas Docs RAG | MRR (Hybrid (BM25 + TF-IDF + Dense (MiniLM))) | 0.33 | 40 |
| Pandas Docs RAG | hit@5 % (Query rewrite + Hybrid (BM25 + TF-IDF + Dense (MiniLM))) | 67.5 | 40 |
| Pandas Docs RAG | MRR (Query rewrite + Hybrid (BM25 + TF-IDF + Dense (MiniLM))) | 0.599 | 40 |
| Pandas Docs RAG | answers that use a correct pandas function % | 77.5 | 40 |
| Pandas Docs RAG | answers that cite a correct page in [brackets] % | 2.5 | 40 |
| Data Analyst Agent | accuracy, single shot (of 50) | 15 | 50 |
| Data Analyst Agent | accuracy, agent (of 50) | 30 | 50 |
| Data Analyst Agent | answers rescued by fixing its own SQL error | 0 | 50 |
| Gapminder MCP Server | contract tests passed | 27/27 | 27 |
