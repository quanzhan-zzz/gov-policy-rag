# 评测报告

- 评测集：`/Users/zhaozhuangzhuang/Desktop/code/idea/gov-policy-rag/data/eval/questions.jsonl`，共 31 题
- 配置：LLM `hy4flash-free` ｜ Embedding `BAAI/bge-small-zh-v1.5（local）` ｜ Rerank：未启用（按 RRF 融合分数排序，无相关性阈值） ｜ BM25=关 ｜ 查询改写=开 ｜ 依据校验=开 ｜ RERANK_TOP_K=5
- 题型：答案类 23、直接回复 2、应拒答 4、应澄清 2（其中带金标分块的检索题 23）

## 总览

| 指标 | 值 | 说明 |
|---|---|---|
| 检索 Recall@K（K=5，送入生成的上下文条数） | 95.7% | 23 道有金标分块的题 |
| 检索 MRR | 0.725 | 首个命中分块的平均倒数排名 |
| 答案正确率（correct） | 88.0% | 25 道需判分题（LLM-as-judge） |
| 答案正确+部分（correct+partial） | 88.0% | |
| 应拒答正确率 | 100.0% | 4/4 |
| 答案类误拒率 | 13.0% | 3/23 |
| 模糊题澄清正确率 | 100.0% | 2/2 |
| 总通过率 | 90.3% | 按每题判定口径 |
| 延迟 P50 / P95 | 7015ms / 13048ms | 单题端到端 |

## 分类别

| 类别 | 题数 | Recall@K | 通过率 | 平均延迟 |
|---|---|---|---|---|
| ambiguous | 2 | - | 100.0% | 5386ms |
| chitchat | 1 | - | 100.0% | 3708ms |
| condition | 3 | 100.0% | 100.0% | 6162ms |
| cross_doc | 2 | 75.0% | 50.0% | 7230ms |
| fact_single | 9 | 100.0% | 100.0% | 9209ms |
| followup | 2 | 100.0% | 50.0% | 6427ms |
| materials | 3 | 100.0% | 100.0% | 7281ms |
| out_of_scope | 1 | - | 100.0% | 1217ms |
| procedure | 4 | 87.5% | 75.0% | 8549ms |
| unanswerable | 4 | - | 100.0% | 10463ms |

## 未通过样例（3 条）

- **q014**（procedure｜期望 answer）公租房申请的办理流程包含哪些环节？各环节办理时限是多少？
  - 判定：`false_refusal`（intent=procedure，grounded=True，recall@5=0.50）
  - 回答：根据资料，公租房申请办理流程及办理时限如下：  1. **申请**：办理时限 **0个工作日**。[3]  2. **受理**：办理时限 **1个工作日**。[3]  资料中仅列明上述办理流程环节及对应时限；其他环节办理时限根据现有资料无法回答。
- **q019**（cross_doc｜期望 answer）个体工商户信息确认和公租房申请是否收费？
  - 判定：`false_refusal`（intent=policy_qa，grounded=True，recall@5=0.50）
  - 回答：个体工商户信息确认：根据现有资料无法回答是否收费。[2][5]  公租房申请：不收费。[1]
- **q023**（followup｜期望 answer）它的办结时限是多久？
  - 判定：`false_refusal`（intent=procedure，grounded=True，recall@5=1.00）
  - 回答：“个体工商户信息确认”的办结时限为：  - 办件类型：即办件。[1][2]   - 法定办结时限：1个工作日。[1]   - 承诺办结时限：1个工作日。[1]    如您问的是“公租房申请”，现有资料未提供其办结时限，仅显示办件类型为承诺件。[5]
