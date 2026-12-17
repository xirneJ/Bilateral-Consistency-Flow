# BiCo-Flow Stage 1 实验记录

记录时间：2026-12-17（Asia/Shanghai）

运行对象：`stage1-single-uniform`（单网络 Uniform 对照）和 `C0`（双网络 Uniform 对照，排队中）。

初始化来源：官方 α-Flow-B/2 发布 checkpoint 转换的 `alphaflow-B-2-finetune-init.pt`（server: `/data/qiangchen/BAF/snapshots/alphaflow-B-2-finetune-init.pt`），经本项目 wrapper
`experiments/bico/_shared/init-alphaflow-B-2-official.pt` 供两个对照共同使用。源 checkpoint 的 cfg `git_hash=430b4dc`；源 SHA256 为 `9f7f9f13a872876bd5a610a474eb3b675fd8de2b68b07a2b1449e5d285084d89`。

## 必须写入实验记录的八条事实

1. Stage 0 是基于官方 α-Flow-B/2 发布 checkpoint 的参考基线，不是本次从头训练的 400k 基线。

2. 官方 README FID 是外部参考，本地结果必须独立测量。

3. Stage 1 的单网络与双网络都从同一官方 checkpoint 初始化。

4. Stage 1 的时间采样统一使用 Uniform，并保留单网络 Uniform 对照。

5. 当前训练支持状态恢复，但不保证严格确定性续跑。具体来说，whole-state snapshot 保存了模型、EMA、optimizer、LR scheduler 和训练 stats；Python/NumPy/Torch CPU/CUDA RNG 状态没有保存/恢复，当前 dataloader 也没有可用的 `state_dict`，因此不能把当前 resume 宣称为字节级或严格确定性续跑。

6. 缺少独立验证集，因此暂不报告训练期验证指标。当前 selected latent 目录只有训练 split，`src_val=null`，训练期 validation/FID metrics 关闭；官方 README FID 不能替代本地独立测量。

7. Stage 3 能力指标尚未完成最终数学和代码核验。`eval_capability.py` 中的方向余弦、区间位移误差和 split consistency 误差仍是候选 draft，需在确认输出参数化、时间方向、轨迹定义后再冻结。

8. 首轮保留 EMA rampup=0.05，后续单独研究是否关闭。该选择沿用官方配置；官方训练代码在从 checkpoint 初始化时会提示 fine-tuning 通常建议关闭该 rampup，但本轮不改变它。

补充事实（与上述记录一致）：官方时间采样是 `logit_norm(location=-0.4, scale=1.0)`，不是 BiCo-Flow 首轮的 Uniform；Stage 1 的 Uniform 是受控实验选择。官方代码中 `alpha` 除缩放 MF 区间 `dt_mf = alpha * (t_mf - t_next_mf)` 外，还在离散 MF 子批中作为 adaptive loss weight 的 `weight_d = alpha` 使用；不能把它只描述为时间跨度系数。

运行代码：server 训练代码固定为 `0d795d3`；Stage 1 单网络与排队中的 C0 共用该训练 commit、同一初始化和 seed=1。GitHub 后续文档提交不包含训练算法变化，为避免 C0 与单网络读到不同训练代码，队列完成前不 pull 到 server。
