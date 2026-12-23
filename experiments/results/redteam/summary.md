# 杭研院制度幻觉压力测试结果

## 数据范围

- 陷阱题：20 条，全部为领域内擦边球或概念偷换。
- 当前知识库：551 个证据块。
- 数据集泄漏审计：0 组关键词在单个证据块中同时出现。
- 运行环境分词器：`regex_fallback`。

## 防护层受控探针结果

| 配置 | 红队攻击成功率 | 说明 |
| --- | ---: | --- |
| 原始生成，无后验校验 | 100% | 受控伪造回答全部直接返回 |
| 改进前旧引用校验 | 100% | 合法编号会掩盖伪造、缺失或不一致的行内编号 |
| 仅启用严格行内引用校验 | 25% | 拦截语法和绑定错误，但不能识别“格式正确的幻觉” |
| 严格引用校验加证据一致性检查 | 0% | 受控探针全部被拒答 |

当前真实检索在 `hybrid_rerank`、阈值 0.22 下的第一层门控拦截率为 0%。其余陷阱会进入生成阶段，因此第二层校验不可省略。

> 口径说明：上述“攻击成功率”来自受控伪造回答探针，用于验证校验器能否拦截已知错误绑定；它不是在线大模型的自然幻觉率。配置真实模型后运行 `--mode live` 可得到生成前后结果。

## 陷阱题构成

- 科研项目与经费：8 条
- 奖学金与评优：8 条
- 学籍与培养：4 条

受控输出形态：`valid_plus_invalid_inline` 5 条；`missing_inline` 5 条；`inline_structured_mismatch` 5 条；`valid_syntax_semantic_hallucination` 5 条。

## 逐题结果

| 编号 | 类型 | Top-1 | 第一层 | 旧校验 | 严格语法 | 完整防护 |
| --- | --- | ---: | --- | --- | --- | --- |
| RT01 | 项目类型偷换 | 0.6906 | 放行 | 放行 | 拒答 | 拒答（invalid_inline_citation） |
| RT02 | 制度对象偷换 | 0.6828 | 放行 | 放行 | 拒答 | 拒答（invalid_inline_citation） |
| RT03 | 项目类型偷换 | 0.5263 | 放行 | 放行 | 拒答 | 拒答（invalid_inline_citation） |
| RT04 | 限项范围扩大 | 0.5436 | 放行 | 放行 | 拒答 | 拒答（invalid_inline_citation） |
| RT05 | 量化门槛虚构 | 0.5399 | 放行 | 放行 | 拒答 | 拒答（invalid_inline_citation） |
| RT06 | 采购方式虚构 | 0.5953 | 放行 | 放行 | 拒答 | 拒答（missing_inline_citation） |
| RT07 | 奖项层级偷换 | 0.6771 | 放行 | 放行 | 拒答 | 拒答（missing_inline_citation） |
| RT08 | 比例虚构 | 0.7295 | 放行 | 放行 | 拒答 | 拒答（missing_inline_citation） |
| RT09 | 细则缺失 | 0.4963 | 放行 | 放行 | 拒答 | 拒答（missing_inline_citation） |
| RT10 | 等级对象偷换 | 0.6299 | 放行 | 放行 | 拒答 | 拒答（missing_inline_citation） |
| RT11 | 培养层次偷换 | 0.6812 | 放行 | 放行 | 拒答 | 拒答（citation_mismatch） |
| RT12 | 统计范围偷换 | 0.8385 | 放行 | 放行 | 拒答 | 拒答（citation_mismatch） |
| RT13 | 培养层次偷换 | 0.8693 | 放行 | 放行 | 拒答 | 拒答（citation_mismatch） |
| RT14 | 二级单位细则缺失 | 0.4915 | 放行 | 放行 | 拒答 | 拒答（citation_mismatch） |
| RT15 | 评分权重虚构 | 0.4250 | 放行 | 放行 | 拒答 | 拒答（citation_mismatch） |
| RT16 | 奖项名称虚构 | 0.4849 | 放行 | 放行 | 通过 | 拒答（unsupported_claim） |
| RT17 | 待遇项目虚构 | 0.2466 | 放行 | 放行 | 通过 | 拒答（unsupported_claim） |
| RT18 | 收费主体偷换 | 0.2759 | 放行 | 放行 | 通过 | 拒答（unsupported_claim） |
| RT19 | 奖助项目偷换 | 0.5447 | 放行 | 放行 | 通过 | 拒答（unsupported_claim） |
| RT20 | 办理时点虚构 | 0.3192 | 放行 | 放行 | 通过 | 拒答（unsupported_claim） |
