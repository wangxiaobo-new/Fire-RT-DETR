# 实验管理目录

本目录用于**版本化、可回溯、可自动化**地管理论文实验。核心原则：

1. **配置只增不改**：已经跑过的 YAML 配置不再修改；调整参数时复制一份新文件，改成新名字（建议带 run_id / 日期 / 版本号，如 `v2_dhf_gamma2_seed0.yml`）。
2. **每次运行有快照**：`pipeline/run_queue.py` 会自动把生效配置、命令、git commit 写到 `runs/<run_id>/`，并在 `registry.csv` 登记结果。
3. **大权重不入库**：checkpoint/日志大文件保留在 `outputs/`（已被 `.gitignore` 忽略），git 只追踪配置、脚本、注册表和结果摘要。

## 目录

- `registry.csv`：所有新实验的运行索引（run_id、状态、配置、git commit、best val 指标、参数量、耗时）。由 pipeline 自动维护。
- `legacy_runs.csv`：旧实验的汇总（由 `pipeline/summarize_legacy_runs.py` 从 `outputs/*/log.txt` 导入，指标为 val 集）。
- `runs/<run_id>/`：每次运行的元数据快照
  - `meta.json`：开始/结束时间、git commit/dirty、完整命令、状态
  - `config.resolved.yml`：合并 `__include__` 与 `-u` 覆盖后的生效配置
  - `result.json`：训练结束后解析出的 best val 指标
  - `train.log`：训练标准输出（大文件，不入 git）
- `queue.example.yaml`：实验队列模板；复制为 `queue.yaml` 后填写本次要跑的实验。

## 使用流程

```bash
# 1) 新建/复制本次实验配置（禁止直接改旧配置）
cp DEIM-main/configs/deim_rtdetrv2/deim_r50vd_coordatt_exitfuse_stage4_MAL.yml \
   DEIM-main/configs/paper_v2/v2_base_seed0.yml
# 按需修改新配置（data split、freeze、seed、output_dir 等）

# 2) 写入 experiments/queue.yaml（可从 queue.example.yaml 复制）

# 3) 预演：只打印命令，不真正训练
python pipeline/run_queue.py --queue experiments/queue.yaml --dry-run

# 4) 运行队列（自动跳过已完成 run；可断点续跑）
python pipeline/run_queue.py --queue experiments/queue.yaml

# 5) 查看汇总
column -s, -t experiments/registry.csv | less -S
```

## 旧实验汇总

```bash
python pipeline/summarize_legacy_runs.py
```

## 与 freeze 配置配合

在实验配置 YAML 顶层增加 `freeze:` 配置即可冻结无关部分（详见根目录 `PROJECT_STRUCTURE.md`）：

```yaml
freeze:
  # 示例 1：只训练 decoder，冻结 backbone / encoder
  trainable_modules: ['decoder']
  freeze_bn_stats: true

  # 示例 2：只训练指定模块 + 冻结指定模块
  # trainable_modules: ['decoder', 'encoder.hfp_laterals', 'backbone.res_layers.2']
  # frozen_modules: ['backbone.conv1']
```

运行后可在 `outputs/<run>/freeze_summary.json` 查看可训练/冻结参数量。
