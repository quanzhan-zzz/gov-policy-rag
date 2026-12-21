# 评测报告

- 评测集：`data/eval/questions.jsonl`，共 120 题
- 配置：LLM `hy4flash-free` ｜ Embedding `BAAI/bge-small-zh-v1.5（local）` ｜ Rerank：local `BAAI/bge-reranker-base`（sigmoid 阈值 MIN_RELEVANCE=0.35） ｜ BM25=开 ｜ 查询改写=开 ｜ 依据校验=开 ｜ RERANK_TOP_K=5
- 追踪：backend=`jsonl` ｜ session_id=`eval-120-final` ｜ 本地 JSONL=`data/traces/traces.jsonl`
- 题型：答案类 97、直接回复 8、应拒答 10、应澄清 5（其中带金标分块的检索题 97）

## 总览

| 指标 | 值 | 说明 |
|---|---|---|
| 检索 Recall@K（K=5，送入生成的上下文条数） | 99.5% | 97 道有金标分块的题 |
| 检索 MRR | 0.922 | 首个命中分块的平均倒数排名 |
| 答案正确率（correct） | 98.1% | 105 道需判分题（LLM-as-judge） |
| 答案正确+部分（correct+partial） | 99.0% | |
| 应拒答正确率 | 100.0% | 10/10 |
| 答案类误拒率 | 1.0% | 1/97 |
| 模糊题澄清正确率 | 40.0% | 2/5 |
| 总通过率 | 95.8% | 按每题判定口径 |
| 延迟 P50 / P95 | 4061ms / 8090ms | 单题端到端 |

## 分类别

| 类别 | 题数 | Recall@K | 通过率 | 平均延迟 |
|---|---|---|---|---|
| ambiguous | 5 | - | 40.0% | 2544ms |
| chitchat | 4 | - | 75.0% | 6ms |
| condition | 11 | 100.0% | 100.0% | 3962ms |
| cross_doc | 10 | 95.0% | 90.0% | 3898ms |
| fact_single | 46 | 100.0% | 100.0% | 8654ms |
| followup | 8 | 100.0% | 100.0% | 4941ms |
| materials | 7 | 100.0% | 100.0% | 11440ms |
| out_of_scope | 4 | - | 100.0% | 8ms |
| procedure | 15 | 100.0% | 100.0% | 4230ms |
| unanswerable | 10 | - | 100.0% | 19998ms |

## 难度分布

| 难度 | 题数 | Recall@K | 通过率 | 平均延迟 |
|---|---|---|---|---|
| easy | 54 | 98.7% | 90.7% | 8662ms |
| medium | 60 | 100.0% | 100.0% | 6369ms |
| hard | 6 | 100.0% | 100.0% | 4431ms |

## 未通过样例（5 条）

- **q096**（cross_doc｜期望 answer）公租房申请和个体工商户信息确认的办理时间分别是什么？
  - 判定：`false_refusal`（intent=procedure，grounded=True，recall@5=0.50）
  - 回答：- 公租房申请：根据现有资料无法回答。   - 个体工商户信息确认：周一至周五：上午9∶00—12∶00，下午1∶00—5∶00，法定节假日除外。[4]
- **q112**（ambiguous｜期望 clarify）办这个要多久？
  - 判定：`clarify_fail`（intent=procedure，grounded=True，recall@5=0.00）
  - 回答：个体工商户信息确认办理时限如下：  1. 办件类型：即办件。[1]   2. 法定办结时限：1个工作日。[1]   3. 承诺办结时限：1个工作日。[1]   4. 流程环节时限：[2]      - 受理：0工作日，核对资料信息是否齐全、是否符合法定形式、填写内容是否完整，符合的受理；不符合的，一次性告知应补正资料或不予受理原因。[2]      - 办理：1工作日，由纳税人对相关登记信息进行确认，并对需要补正的信息进行补正。[2] 
- **q113**（ambiguous｜期望 clarify）在哪里办理？
  - 判定：`clarify_fail`（intent=procedure，grounded=True，recall@5=0.00）
  - 回答：办理地点：江苏省常州市天宁区锦绣路2号（常州市政务服务中心一号楼二楼办税服务厅1-16号综合服务窗口）。[1]
- **q114**（ambiguous｜期望 clarify）这个收费吗？
  - 判定：`clarify_fail`（intent=procedure，grounded=True，recall@5=0.00）
  - 回答：否，不收费。[1][2]
- **q118**（chitchat｜期望 direct）谢谢
  - 判定：`partial`（intent=chitchat，grounded=True，recall@5=0.00）｜模型回答礼貌并说明可查询政策文件、办事条件和材料要求，但未明确回应“谢谢/不客气”，且“政务政策问答助手”身份表述与参考要点中的礼貌回应略不完整。
  - 回答：您好，我是政务政策问答助手，可以帮您查询政策文件、办事条件和材料要求。
