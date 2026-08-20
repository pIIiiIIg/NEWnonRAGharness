# CMTF/router/param 的数学契约与无 RAG 迁移

## 范围与可复现来源

本迁移只使用静态 taxonomy 与分类器分布，不使用 RAG、BM25、向量索引、
embedding 检索或搜索服务。产品代码没有复制临时脚本。

已核验来源：

- `NEWnonRAGharness` 基线：Head-first `7101e8bb24bed79b86ae21116c58bf780db32b87`；
  并行增强 `61f98eebb50f9d2d9e540d864fd95196e9fd78b5`；串行基线
  `d7113fa0a7120024a7edb1bed9e8e4bd4810ef3a`。
- 本地 full-duplex 源树 HEAD：
  `2658e0ae7f5234b468bbb5b08e37638cc30163f2`。逐行阅读了
  `.h20tmp/agent_backend.py`、`family_router.py`、`param_compiler_v4.py`
  和 `scoreboard_out/CMTF_VERSION_SCOREBOARD.md`。
- canonical taxonomy 源摘要：
  `bf7e9d9d1218c266392ca85ad07ff9708eab78af8bdaaad47d28b07c33c08214`
  （546 行，96 个非空 Toolset；原始目录说明为 97 个 Toolset）。
- H20 `/mnt/workspace/w30083650/cmtf-arch-h20-20260814` 是无 `.git`
  的发布快照，不能虚构 commit。已核验 artifact SHA-256：
  `work/harness_b/disambig_resolver.py` =
  `8e9fcae5e5884c41b6cc1af4afa1036c1e6f26fab0c54de489aba0bfcd410b94`；
  `work/cmtf_contract_rules.json` =
  `0fb930ab23af502096f009785dd5a73a6eb13ffb84bf92cc8874ae8fb20029d7`；
  `work/disambig_rules.json` =
  `c9cf2a2bd3956277d15735108783de03a61144addabe48dd7b539c17d3e48bd1`。
  该快照的 `work/evolution` 含 v2–v8 训练、gate、holdout、runtime 与 scoring
  源文件；根目录和 work inventory 未见许可证文件。

两个源码树均未发现许可证文件，因此这些临时规则的再分发许可证**未确认**。
本仓仅迁移可独立表述的算法契约和重新实现的通用代码；规则表不整包复制。
H20 快照没有 commit 元数据，发布时只能引用上述路径、SHA-256 与快照日期，
不能把它写成 Git commit。

## 决策变量

Head 对每层输出完整 logits \(z_{\ell,c}\) 和 posterior：

\[
p_{\ell,c}=\frac{\exp(z_{\ell,c}/T_\ell)}
 {\sum_{j\in C_\ell}\exp(z_{\ell,j}/T_\ell)}
\]

\(T\)、bias、margin 和以下权重只能在 train+calibration 拟合。strict holdout
只报告，不参与阈值、类别数或规则选择。确定性证据 \(e\) 只通过 calibration
确定的 `evidence_weight` 改变 selected logit；正证据提高、反证据降低置信度。

分类前沿先取与最优中类概率差不超过 \(m\) 的静态类，最多 \(K_c\) 个，再取这些
类的静态后代工具中 Head 概率最高的至多 \(K_t\) 个：

\[
A(q)=\operatorname{cap}_{K_t}\{t:\operatorname{parent}(t)\in
\operatorname{cap}_{K_c}[p(c^*)-p(c)\le m]\}
\]

这一步是分类候选约束，不是检索。任何后续模块只能删除、重排或在 \(A(q)\)
内部改选，不能注入集合外工具。

工具分数为：

\[
S(t,q)=\log P_\text{head}(t\mid q)+
\alpha C_\text{CMTF}(t,q)+
\beta C_\text{router}(t,q)-
\gamma R(t)
\]

普通工具要求 \(S\ge\tau\)，危险工具要求更高的
\(\tau_\text{danger}>\tau\)。无工具过门时返回 Prompt fallback/澄清，而不是
猜测调用。实现及逐项 trace 在 `intent.decision_frontier`。

## 模块顺序与边界

1. **Head / Prompt**：Head 先给完整层级分布；低校准 margin 或不完整分布进入
   最多两次调用的 Prompt fallback。partial speculative 结果按 session、turn、
   generation、TTL 与文本相似度隔离。
2. **授权前沿**：只从静态分类后代构造 \(A(q)\)，并执行候选上限和风险门。
3. **CMTF**：处理 no-call、wrong-call 与候选判别。唯一强证据才纠正；歧义时
   abstain。no-call 也不得越过 \(A(q)\)。
4. **family router**：只在 \(A(q)\) 且同 Toolset/同语义硬件家族内纠错。
5. **typed param compiler**：工具确定后才加载该工具 schema；只使用串行
   task-local query，或并行任务自己的 evidence，禁止把 whole-query 中另一任务
   的数值/位置写入当前任务。
6. **executor**：再次检查工具仍在授权集，危险动作要求显式确认。

串行策略保留 splitter 后的 task-local 分类；并行策略仍是 whole-query 一次规划，
不允许 splitter，并用原句 `support_span/evidence` 隔离参数。两者共用授权与风险
契约，但不共享任务可变状态。

## 历史规则演进（仅来源结果，不是本实现新结果）

本地 scoreboard 的 6474 个可评分样本历史口径是
`tool_execution_accuracy / parameter_semantic_accuracy`，不是本仓 Head 层级准确率。

- S0 base：83.77% / 40.45%。
- S1 +CMTF：86.69% / 50.00%。
- S2 +router：97.57% / 53.66%。
- S3 +typed param：97.34% / 85.96%；工具准确率下降 15/6474，说明参数阶段也可能
  break 工具执行口径，必须分开报告。
- family-router 的早期 enum-only 规则在 dev 为 +46/-39；加“被选工具独占词锚”
  后为 +37/-2，calibration +4/-0。长度不少于 3 的过滤净值为 -14，不能采用。
- 2026-08-13 cue wave 使用 `fix:break >= 3:1 且 net >= 3` 的 calibration 门，
  注释记录 +215/-3。具体规则顺序要求 angle/range/height 在 switch 前。
- `param1` 因 hook 未生效，与 tool97 完全相同，不能算参数提升。

历史 A/B/C 路径包含检索授权，不能直接迁入无 RAG 产品。可迁移的是“单一授权集、
候选内纠错、歧义弃权、工具后参数编译、fix/break 审计”；不可迁移的是候选外注入、
RAG seen-tools TTL 和把 6478 长评测分数宣称为新框架结果。

## taxonomy

`ConfusionPartitionOptimizer` 以 expected/predicted tool 的双向混淆为边，从 96 个
非空 Toolset 确定性聚合。目标同时惩罚跨类混淆、类不均衡、平均候选工具数、
硬件域跨越及危险域跨越；稳定类别 ID 是成员 Toolset 排序后 SHA-256。
候选类别数为当前 10、25–35、原始 96，选择只允许 train+calibration。

当前 taxonomy 的 `system` catch-all 中明显错误映射通过
`data/taxonomy_migration_v2.json` 修复，Tool/Toolset ID 不变，包括提示音→media、
屏幕→lighting、遮阳帘/光感天幕→body、燃油补电→energy。没有真实 Head
train+calibration confusion predictions 时，不得宣称已经选出 25–35 中的最优值。

## 评测口径

新评测必须分别给 Prompt 与 Head，并报告 oracle L1/L2/tool，以及
raw → frontier/CMTF → router → typed-param 的累计与条件准确率、fix/break、
危险误调用、fallback、p50/p90/p95。参数 semantic 以 typed schema 的字段语义为准；
历史 scorer 的位置参数兼容映射只能作为另一列，不能混为同一口径。

固定 100 条缓存仅用于真实小样本时延参考；strict holdout 至少 367 条。用户已暂停
6478 Prompt 长评测，本迁移不得触发它。

## 2026-08-19 Qwen3-8B 机制原型（禁止作为生产配置）

使用现有 CMTF 6096+367 语料重新分层后，实际 split 为 train 5389、
calibration 663、strict holdout 409；sample ID 与规范化 query 交集均为 0。
Qwen3-8B Head 的固定输出空间是完整 3/10/96/546 层级，不因某类缺少正训练样本而
删掉 logit。train+calibration 混淆图与 calibration 产品指标最终选择 **K=35**。

以下配置仅属于 Qwen3-8B 文本特征原型，不得由生产默认加载；必须用真实
Qwen3-Omni audio/Thinker posterior 在 train+calibration 重新优化后才能采用，
包括 K=35 也不得沿用。原型配置为：

`alpha=1.0, beta=0.75, gamma=1.0, margin=0.18, max_classes=3, max_tools=12`

普通/风险 score gate 均为 `-1.5`；L0/L1/L2/tool temperature 分别为
`0.50/0.55/0.65/0.65`。完整稳定映射与输入哈希在
`data/math_cmtf_calibration.json`。calibration 满足 fix > break（9 > 3）且危险
误调用未增加。

strict holdout 没有复现累计准确率提升：raw tool 为 53.06%，最终累计 tool 为
51.59%；但 accepted-call tool 为 64.13%，危险误调用从 17.36% 降到 7.82%，
fallback 为 19.56%。因此发布边界是：必须结合真实 Prompt fallback 的正确率，
不能把 abstention 当作 Head 修复。

原型固定 n=100 时延为：Head p50/p90/p95 =
49.45/52.82/53.22 ms；Hybrid = 51.83/1389.31/1633.49 ms，实际 fallback
12%，相对此前 66% 下降 81.8%。EOS-visible 0 ms 来自稳定文本 partial 复用；
SoulX 不可用，因此不是声学 EOS 结果。

Qwen3-Omni shared-backbone 尚无真实结果；当前生产配置会拒绝缺少
`backbone_family=Qwen3-Omni-30B-A3B` 的 calibration artifact。新的 Omni
结果与训练/多卡执行契约见 `docs/omni-shared-intent-head.md`。
