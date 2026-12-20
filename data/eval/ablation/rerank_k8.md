# 评测报告

- 评测集：`/Users/zhaozhuangzhuang/Desktop/code/idea/gov-policy-rag/data/eval/questions.jsonl`，共 31 题
- 配置：LLM `hy4flash-free` ｜ Embedding `BAAI/bge-small-zh-v1.5（local）` ｜ Rerank：local `BAAI/bge-reranker-base`（sigmoid 阈值 MIN_RELEVANCE=0.35） ｜ BM25=开 ｜ 查询改写=开 ｜ 依据校验=开 ｜ RERANK_TOP_K=8
- 题型：答案类 23、直接回复 2、应拒答 4、应澄清 2（其中带金标分块的检索题 23）

## 总览

| 指标 | 值 | 说明 |
|---|---|---|
| 检索 Recall@K（K=8，送入生成的上下文条数） | 93.5% | 23 道有金标分块的题 |
| 检索 MRR | 0.957 | 首个命中分块的平均倒数排名 |
| 答案正确率（correct） | 100.0% | 25 道需判分题（LLM-as-judge） |
| 答案正确+部分（correct+partial） | 100.0% | |
| 应拒答正确率 | 100.0% | 4/4 |
| 答案类误拒率 | 0.0% | 0/23 |
| 模糊题澄清正确率 | 100.0% | 2/2 |
| 总通过率 | 100.0% | 按每题判定口径 |
| 延迟 P50 / P95 | 9285ms / 23328ms | 单题端到端 |

## 分类别

| 类别 | 题数 | Recall@K | 通过率 | 平均延迟 |
|---|---|---|---|---|
| ambiguous | 2 | - | 100.0% | 2402ms |
| chitchat | 1 | - | 100.0% | 2712ms |
| condition | 3 | 100.0% | 100.0% | 9815ms |
| cross_doc | 2 | 75.0% | 100.0% | 9747ms |
| fact_single | 9 | 100.0% | 100.0% | 14264ms |
| followup | 2 | 75.0% | 100.0% | 9289ms |
| materials | 3 | 100.0% | 100.0% | 9133ms |
| out_of_scope | 1 | - | 100.0% | 1575ms |
| procedure | 4 | 87.5% | 100.0% | 10168ms |
| unanswerable | 4 | - | 100.0% | 8933ms |

## 未通过样例（0 条）

（无）

