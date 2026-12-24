# ECC-SID

端云协同推荐研究项目。所有数据集共用一个 Git 仓库和同一套 Python 入口，数据集差异由配置描述。

## 快速检查

在仓库根目录运行。Python 3.9 及以上即可，无需 GPU 或额外安装依赖。

```bash
python3 -m ecc_sid list
python3 -m ecc_sid check ebnerd --root /path/to/ebnerd/raw
python3 -m unittest discover -s tests -v
```

多数据集机器上，将 `paths.example.json` 复制为 `paths.local.json`，把需要的数据集 ID 映射到各自的本机目录。建议使用绝对路径。已有配置时直接编辑，避免覆盖。

```bash
python3 -m ecc_sid check beauty
python3 -m ecc_sid check
```

不指定 ID 时检查全部已登记的数据集。目录未配置、文件缺失或为空时返回非零退出码。此检查只核对文件布局和大小，不加载行为记录，不验证内容质量，也不启动训练。

## 数据目录约定

| ID | 数据集 | 根目录下的输入 |
| --- | --- | --- |
| `ebnerd` | EB-NeRD Large | 文章表和对比学习向量压缩包，以及 train、validation 下的行为和历史文件 |
| `beauty` | Amazon Beauty 5-Core | 评论与元数据两个压缩文件 |
| `yambda` | Yambda-50M | 多事件日志和音频向量两个 Parquet 文件 |
| `recflow` | RecFlow | realshow 下从 2024-01-13 至 2024-02-18 的 37 个每日 Feather 文件 |

文件名见 [数据集配置](configs/datasets)。用户需自行取得相应数据集的使用授权。仓库不分发数据、预训练权重或访问凭据。

## 新增数据集

在 `configs/datasets/` 中新增一个 JSON 文件。文件名去掉扩展名就是数据集 ID。以 `example.json` 为例：

```json
{
  "name": "Example",
  "files": {
    "events": "events.parquet",
    "items": "items.parquet"
  }
}
```

每个输入角色对应一个相对文件名，也可像 [RecFlow](configs/datasets/recflow.json) 那样配置起止日期和每日文件名模板，首尾日期均包含在内。登记后直接使用 `python3 -m ecc_sid check example --root /path/to/example`。共用的 `resolve_files` 接口按角色返回文件路径，按日分片以日期升序排列。

## Beauty 5-Core 序列预处理

使用 Amazon Reviews 2014 Beauty 5-Core 全量交互和对应元数据。安装 PyArrow（实测 Python 3.14、PyArrow 23.0.1），配置好本地路径后运行以下命令。

```bash
python -m ecc_sid.preprocess beauty --realtime-length 2
```

[预处理配置](configs/preprocess/beauty.json) 固定两个输入文件的 SHA-256 和数据规模。可用 `--root` 指定原始数据目录。输出默认写入 `data/processed/beauty/leave_last3_rt2/`，随实时长度变化。已有目录不会覆盖，可通过 `--output` 指定新目录。

- 每位用户按时间升序排列，同时间按原始行号排序。只有日期时无法还原日内先后。按用户留出末尾行为后，不同用户的训练和测试日期可能交叉。
- 设实时长度为 R，默认 2。每位用户留出最后 R+1 条，第一条用于验证，余下 R 条属于测试集。R 必须为正且不大于历史窗口，每位用户都须有足够的训练历史，否则报错。更改 R 会改变训练和验证划分。
- 训练从第 2 条开始滑动预测。验证用训练历史预测倒数第 3 条（R=2）。仅使用物品序列，保留最近 20 条，不足左补 0，长度不含补位。用户和物品从 1 编号。
- 测试每人只预测最后一条。云侧取最近 20 条训练历史，端侧将验证行为和目标前的测试行为追加到训练历史后再取最近 20 条。R=2 时，输入最多为 18 条训练历史和 2 条实时行为。验证和测试行为均不参与参数训练。
- `train.parquet`、`validation.parquet`、`test.parquet` 为样本。`interactions.parquet` 保存全部交互和原始行号，`item_metadata.parquet` 保存目录元数据，`users.json` 和 `items.json` 保存映射。统计见 `statistics.json`，配置、版本和文件校验值见 `manifest.json`。

## 版本管理

- 共享代码放在 `ecc_sid/`，数据集配置放在 `configs/datasets/`，测试放在 `tests/`。增加数据集时无需复制项目或单独建仓库。
- 本机路径配置只放在已忽略的 `paths.local.json`。原始数据、缓存和模型权重存放在仓库外，运行输出可写入已忽略的 `runs/<dataset_id>/<run_id>/`。
- 实验记录使用 Git 提交号、数据集 ID 和配置标识版本。预处理不会启动模型训练。

## Beauty 内容向量与 RQ-VAE

从上述用户级留出目录开始，使用[码本配置](configs/rqvae/beauty.json)。运行目录必须新建，原始文本、物品划分、向量和权重均留在本机。数据准备使用 PyArrow 23.0.1。编码和训练实测使用 PyTorch 2.10.0、Transformers 4.57.6、NumPy 2.5.5 和 PyPI autoencoders 0.6.8。BERT 路径指向含分词器、配置及 model.safetensors 的本地目录，权重校验值见配置。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run=runs/beauty/rqvae_k64_s37_b2048
python -m ecc_sid.rq_data "$run"
python -m ecc_sid.rq_embed "$run" --bert /path/to/local/bert
python -u -m ecc_sid.rq_train "$run"
```

- 物品 ID 从 1 开始，向量行号为 ID 减 1。输入仅含标题、去重品类和描述。冻结 BERT，按非补位 token 平均池化并缩放至 L2 范数 √768。
- 在训练期出现的 11,998 个物品中，以种子 37 打乱排序后的物品 ID，前 1,200 个留作验证。仅对其余 10,798 个物品做一次逐层 K-Means 初始化和后续梯度更新。验证集只用于评估和早停。
- 默认 4 层各 64 个可学习码字，最近邻分配，无 EMA、死码重置和额外防碰撞位。每轮以 2,048 为训练批量，保留尾批。验证批量 1,024。
- 在 1,200 个验证物品上监控总损失和重构 MSE，在 11,998 个训练期物品上监控完整 SID 碰撞率，即 (物品数 − 唯一 SID 数) / 物品数。三者任一严格改善即清零计数，连续 50 轮均未改善时停止，无最大轮数。
- 每轮统计见 `history.jsonl`。独立保存 `best_loss.pt`、`best_recon.pt`、`best_collision.pt` 和 `last.pt`。同轮权重可以共用磁盘数据，每次写入使用新文件和原子替换。在相同环境和设备上可对完整轮次追加 `--resume` 续训。
- 训练结束后重新加载三个最优权重，校验指标并另算全部 12,101 个物品的碰撞率，结果写入 `report.json`。可用 `--audit-only` 复核。此阶段不训练推荐模型。


### 逐层设置 SID 码字数量

`rq.codebook_sizes` 的列表长度决定层数，各元素是对应层的码字数量，默认 `[64, 64, 64, 64]`。向量维度由 `rq.latent_dim` 控制，保持为 32。等宽配置直接使用 PyPI 库的 RQ-VAE。混合大小（如 `[64, 64, 32, 16]`）适配了各层码表和 K-Means 初始化，仍调用库的残差量化和损失计算。保留[原始 4×32 配置](configs/rqvae/beauty_32.json)和旧 checkpoint 的加载支持。

在已有完整 4×32 实验的机器上，可替代上面的数据准备与 BERT 编码步骤，复用输入、向量和物品划分。目标目录必须不存在。此命令只允许码本大小或层数变化，不载入旧权重。

```bash
run=runs/beauty/rqvae_k64_s37_b2048
python -m ecc_sid.rq_data "$run" --reuse-from runs/beauty/rqvae_s37_b2048
python -u -m ecc_sid.rq_train "$run"
```

## Beauty 五位 SID 独立推荐

[配置](configs/recommend/beauty.json)固定 4×64 码本第 484 轮的 Best Recon、Qwen3-0.6B 权重校验值、训练及解码参数。按同一四位 SID 内的 ASIN 升序从 0 编号，消歧位有 22 个取值。第五位仅解决物品映射歧义，不改变 RQ 模型。物品 ID 为 1 到 12,101，0 仅用于补齐。SID 词表使用四段 64 和一段 22，PAD 为 278。

在仓库根目录准备输入。先用 PyArrow 环境读取 Parquet，再用安装了前述 PyTorch、autoencoders 和 Transformers 的环境执行编码和训练。服务器上只读取本地模型。以下命令中的 Qwen 目录应含 config.json 和 model.safetensors。

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run=runs/beauty/recon484_d22_s37
qwen=/path/to/local/Qwen3-0.6B
python -m ecc_sid.rec_data prepare "$run"
python -m ecc_sid.rec_data encode "$run"
bash ecc_sid/rec_offline.sh "$run" "$qwen"
python -m ecc_sid.rec_report "$run"
```

- 两个单卡进程分别使用 CLOUD_GPU 和 EDGE_GPU（默认 0、1）。可在 tmux 中运行。训练和验证期间不读取测试样本。两端训练集、每轮顺序、损失函数一致。随机打乱后在每 16 个批次内依长度分组，随机排列整批，保留尾批。只裁剪批内共同的左侧补齐位置。
- 每件物品展开成连续 5 个 token，目标前 4 位接在历史后。只对目标 5 位的独立分类头计算等权交叉熵。云端加载全部 28 层预训练主干并全量更新，移除自然语言词表。端侧 4 层随机初始化，使用完整 FP32。学习率预热 200 步后恒定。每轮在 22,363 条验证样本上同时检查 Loss 和 NDCG@5。
- 每侧独立保存 pre_validation.pt、last.pt、best_loss.pt、best_ndcg5.pt。连续 5 轮两个指标都未严格改善则停止。可用 `python -m ecc_sid.rec_train "$run" --qwen "$qwen" --kind cloud --resume pre_validation.pt` 恢复未完成的验证，或从 last.pt 开始下一轮。单独恢复时须等待双方都结束，再分别执行 `python -m ecc_sid.rec_eval "$run" --qwen "$qwen" --kind cloud` 和对应的 edge 命令。
- 两个模型均早停后，以各自验证 NDCG@5 最优权重分别预测同一个末尾物品。纯历史组取最近 20 条训练期行为，实时组追加验证行为和倒数第二条行为后取最近 20 条。每个模型独立从头解码 5 位。只按静态目录屏蔽非法后继，归一化后累加对数概率。Beam 宽度和推荐长度均为 20，同分稳定排序。解码后过滤输入中已见物品，空位不补。报告指标按物品 ID 计算，teacher_acc 仅用于教师强制诊断。
- rec_report 复核逐轮早停、检查点、逐用户排名和同四位 SID 的物品子集。配对差异区间按同一用户的指标差计算，使用均值 ± 1.96 倍标准误，仅反映用户抽样变动。原始数据、排序明细和模型文件都存放在已忽略的目录中。
