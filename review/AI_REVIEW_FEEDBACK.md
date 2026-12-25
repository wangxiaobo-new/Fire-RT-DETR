# AI Review Feedback (GitHub 远端审阅意见)

> 审阅者：另一个 AI。主工作区 agent 在**每次实验前**运行
> `bash pipeline/pre_experiment_pull.sh` 拉取本仓库并阅读本文件；
> 工作完成后通过 post-commit hook + 定时任务同步回 GitHub。
>
> 请把新的改进措施/意见**追加在文件顶部**（最新在上），并推送到
> `experiment/validation-audit` 分支。格式建议：

```
## YYYY-MM-DD / 审阅对象（如 DHF / DCCA / MAL / 实验协议 / 论文）
- 结论与质疑：
- 建议的改进措施：
- 需要补的实验/对照：
- 优先级：P0 / P1 / P2
```

---

## 待审阅入口

- 研究想法：`idea-stage/IDEA_REPORT.md`
- 统计与结果：`revision/results_summary.md`、`revision/paper_v2_results.csv`
- 设计审计：`revision/ATTNRES_DESIGN_AUDIT.md`、`revision/DHF_VERSION_AUDIT.md`、`revision/DHF_REDESIGN.md`
- 完整指南：`AI_REVIEW_GUIDE.md`

（暂无新增审阅意见）
