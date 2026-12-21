# 评测报告

- 评测集：`data/eval/questions.jsonl`，共 50 题
- 配置：LLM `hy4flash-free` ｜ Embedding `BAAI/bge-small-zh-v1.5（local）` ｜ Rerank：local `BAAI/bge-reranker-base`（sigmoid 阈值 MIN_RELEVANCE=0.35） ｜ BM25=开 ｜ 查询改写=开 ｜ 依据校验=开 ｜ RERANK_TOP_K=5
- 追踪：backend=`jsonl` ｜ session_id=`eval-50-final` ｜ 本地 JSONL=`data/traces/traces.jsonl`
- 题型：答案类 42、直接回复 2、应拒答 4、应澄清 2（其中带金标分块的检索题 42）

## 总览

| 指标 | 值 | 说明 |
|---|---|---|
| 检索 Recall@K（K=5，送入生成的上下文条数） | 100.0% | 42 道有金标分块的题 |
| 检索 MRR | 0.964 | 首个命中分块的平均倒数排名 |
| 答案正确率（correct） | 100.0% | 44 道需判分题（LLM-as-judge） |
| 答案正确+部分（correct+partial） | 100.0% | |
| 应拒答正确率 | 100.0% | 4/4 |
| 答案类误拒率 | 0.0% | 0/42 |
| 模糊题澄清正确率 | 100.0% | 2/2 |
| 总通过率 | 100.0% | 按每题判定口径 |
| 延迟 P50 / P95 | 5006ms / 17514ms | 单题端到端 |

## 分类别

| 类别 | 题数 | Recall@K | 通过率 | 平均延迟 |
|---|---|---|---|---|
| ambiguous | 2 | - | 100.0% | 4ms |
| chitchat | 1 | - | 100.0% | 9ms |
| condition | 4 | 100.0% | 100.0% | 10438ms |
| cross_doc | 3 | 100.0% | 100.0% | 4267ms |
| fact_single | 24 | 100.0% | 100.0% | 7488ms |
| followup | 2 | 100.0% | 100.0% | 4134ms |
| materials | 3 | 100.0% | 100.0% | 5886ms |
| out_of_scope | 1 | - | 100.0% | 3ms |
| procedure | 6 | 100.0% | 100.0% | 5813ms |
| unanswerable | 4 | - | 100.0% | 12911ms |

## 未通过样例（0 条）

（无）

