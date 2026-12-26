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
python -m ecc_sid.preprocess beauty
```

[预处理配置](configs/preprocess/beauty.json) 固定两个输入文件的 SHA-256 和数据规模。可用 `--root` 指定原始数据目录。输出默认写入 `data/processed/beauty/leave_last3_rt2/`。已有目录不会覆盖，可通过 `--output` 指定新目录。

- 每位用户按时间升序排列，同时间按原始行号排序。只有日期时无法还原日内先后。按用户留出末尾行为后，不同用户的训练和测试日期可能交叉。
- Beauty 固定留三。每位用户末尾三条依次为验证项、第一条测试行为和最终测试目标。实时长度只控制推理时可见的行为，不改变训练、验证、测试的划分。
- 训练从第 2 条开始滑动预测。验证用训练历史预测倒数第 3 条。仅使用物品序列，保留最近 20 条，不足左补 0，长度不含补位。用户和物品从 1 编号。
- 测试每人只预测最后一条。H 使用训练段最近 20 条。RT=1 仅加入验证项，倒数第二条不参与输入或历史过滤。RT=2 再加入倒数第二条。均保留末尾 20 条，不足左补零。四组实验只切换推理输入。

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

[配置](configs/recommend/beauty.json)固定 4×64 码本第 484 轮的 Best Recon、Qwen3-0.6B 权重校验值、训练及解码参数。按同一四位 SID 内的 ASIN 升序从 0 编号，该检查点的最大碰撞组有 22 个物品。第五位仅解决物品映射歧义，不改变 RQ 模型。物品 ID 为 1 到 12,101，0 仅用于补齐。本例 SID 词表使用四段 64 和一段 22，PAD 为 278。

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

## Beauty 同预算对照实验

[对照配置](configs/recommend/beauty_compare.json)使用云侧 BF16、端侧 FP32，关闭 TF32。实时长度由推荐配置的 `realtime` 选择。预处理目录名中的 rt2 表示可用的两条行为。两套模型共享 109,050 个训练样本，每位用户一个验证目标和一个测试目标。使用 `--reuse-sid` 可核验并复用已有留三 SID 权重，输出在新目录，原始检查点保持不变。下例仅补训 Item ID，并复测两套模型的独立推荐。

```bash
run=runs/beauty/leave3_s37
qwen=/path/to/local/Qwen3-0.6B
python -m ecc_sid.compare_data "$run" --reuse-sid
GPUS="0 1 2 3" bash ecc_sid/compare_train.sh "$run" "$qwen" > "$run/process.log" 2>&1
python -m ecc_sid.standalone_report "$run"
```

两套方法共用同一个主干实现、优化器和训练循环。Item ID 的输入向量与输出矩阵共享，行 0 仅用于左补齐。使用最后一个有效位置对全部 12,101 个物品做点积和交叉熵。SID 模型生成五位离散码。词表和输出头的差别影响参数、计算和部署存储。两者的训练 Loss 不可直接比较。用各自的验证 NDCG@5 最优权重做四组独立测试以及预算相同的协同实验。

### 协同验证和通信

验证阶段将训练历史的最后 R 条只给端侧，云侧取其之前最多 20 条，预测验证目标。测试阶段只有端侧看到实时行为，云侧只读取训练历史。每次传输真实的 45 字节 uint8 数组，在两种方法内分别用验证 NDCG@5 锁定方案与权重，再进行协同测试。并列时依次比较 HR@10、较少的有效位和较低的云端权重。权重网格为 0、0.25、0.5、0.75、1。无额外协议头，收发双方事先约定模式和公共目录。

| 协议 | 字段 | 有效位 | 填充位 |
|---|---|---:|---:|
| SID | 20 对前缀，每对 2×6 位及 6 位分数 | 360 | 0 |
| Item ID 带分 | 18 个 14 位物品编号，各带 6 位分数 | 360 | 0 |
| Item ID 有序 | 25 个按云端分数降序排列的 14 位物品编号 | 350 | 10 |

- 分数用最优分与当前分的对数差，截断至 [0,12]，线性映射到 0–63 并就近取整。有序列表只使用名次的负对数。端侧按云侧权重 α 与端侧权重 1−α 融合。Item ID 只重算收到的物品。SID 对相同前缀在两端的分数加权，再累加端侧生成后三位的对数概率，始终保持 20 条 Beam。
- 下发时不额外补候选。以云侧传输的候选集合是否包含目标定义候选覆盖率，另记录候选平均数量与全局目录覆盖。SID 根据静态前缀索引展开。各组按分数取最多 20 条后，过滤该次最终推理可见的历史物品，不回填。主指标按全部用户计算。协同组不允许跨越所收前缀或候选列表。
- 算力按矩阵乘法和注意力的稠密形状估计，1 次乘加计 2 FLOPs，包含预测头，不含排序、归一化等非矩阵算子。存储分别报告浮点参数及实际 SID 静态查找表，排除优化器、通用物品目录和运行时 KV 缓存。单请求延迟在同一张空闲 GPU 上串行测量，预热 20 次、固定种子抽取 200 个用户，每次同步。协同计时包括相应端的打包或解包，不含网络和加载，属于服务器模拟。
- `locked.json` 记录验证网格和选择，`comparison.json` 聚合排名、逐轮验证、性能和配对差异。报告程序用 NumPy 独立拆包并检查物品范围、候选从属、用户、历史过滤、最优权重和所有排名分数。

## 更换内容编码器和导出语义码

[Sentence-BERT 对照配置](configs/rqvae/beauty_sbert.json) 使用 [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2/tree/e8c3b32edf5434bc2275fc9bab85f82640a19130)。与原始 BERT 使用同一批 12,101 个物品、相同文本、相同的 10,798 个码本训练物品和 1,200 个验证物品。这里保留原始 RQ 实验的物品划分，推荐模型中的实时行为长度不改变这次码本对照。语义码本为 64×64×64×64。使用 Transformers 直接加载冻结的编码器，按掩码均值池化、L2 归一化，再沿用原实验的 √768 缩放。为了控制输入长度，文本上限是 80 个 Token。

```bash
run=runs/beauty/rqvae_sbert_mpnet_k64_s37_b2048
python -m ecc_sid.rq_data "$run" --config configs/rqvae/beauty_sbert.json
python -m ecc_sid.rq_embed "$run" --model-dir /path/to/all-mpnet-base-v2 --device cpu
python -m ecc_sid.rq_train "$run" --device cpu
python -m ecc_sid.rq_export "$run" --key all --device cpu
```

可将设备改为 cuda，建议训练与导出使用相同设备。对其他提供 last_hidden_state 的本地 Hugging Face 编码器，修改 text_encoder 中的模型来源、版本、model.safetensors 校验值、文本字段、截断长度和向量维度。支持 masked_mean_l2_sqrt_dim、cls_l2_sqrt_dim、last_l2_sqrt_dim 三种池化方式。若编码器另有投影层或专用提示，需显式适配。旧版 bert 配置和 --bert 参数仍可使用。

导出程序检查权重、输入顺序和目录统计。export_recon/sid.npy 的第 i 行对应 item_id=i+1，内容为四位原始语义码，item_sid.csv 同时提供 ASIN。另有 export_loss 和 export_collision。四位语义码另存，五位完整映射见 sid_full.npy。替换内容编码器会改变 SID 含义，请勿直接代入其他码本训练的推荐模型。

## 单侧训练和计算精度

两个模型分别读取 `cloud.precision` 与 `edge.precision`，可选 `fp32`、`bf16`、`fp16`。
FP16 使用 autocast、动态梯度缩放、FP32 主权重和 AdamW 状态。Qwen 的门控激活、乘积与下投影保持 FP32，避免预训练激活溢出。发生梯度溢出时，降低缩放并重试原批次。FP32 基线关闭 TF32。
`rec_variant` 在新目录复用同一个已完成实验的样本，单独选择训练角色，测试时仅等待该角色完成。SID 还会核验 RQ 导出的物品顺序、文件摘要和消歧位。示例使用 Beauty R=1 的样本。

```bash
base=runs/beauty/leave3_s37
rq=runs/beauty/rqvae_sbert_mpnet_k64_s37_b2048
out=runs/beauty/variants
python -m ecc_sid.rec_variant "$base/sid" "$out/sid" --kind edge --precision fp32 --rq "$rq"
python -m ecc_sid.rec_variant "$base/item" "$out/item" --kind cloud --precision fp16
# QWEN 指向本地 Qwen3-0.6B 目录
for step in rec_train rec_eval; do
  python -m ecc_sid.$step "$out/sid" --kind edge --qwen "$QWEN"
  python -m ecc_sid.$step "$out/item" --kind cloud --qwen "$QWEN"
done
```

## MIND-small 端侧序列推荐

按 [MIND 官方研究许可](https://msnews.github.io/#getting-start) 获取数据，原始目录包含 train 和 dev，每个目录中需有 behaviors.tsv 和 news.tsv。数据保留在私有目录。引用 Wu 等人的 [MIND 论文](https://aclanthology.org/2020.acl-main.331/)。
本任务将两个文件的用户按匿名 ID 合并，每人只读取一次一致的历史快照，追加按时间排序的正点击。时间相同时保留文件、行与曝光列表顺序，无法还原同次曝光内的真实先后。保留重复点击。未点击曝光不进入序列。使用筛选后所有被点击新闻形成全库，指标不能直接与官方曝光排序榜单比较。

`configs/preprocess/mind_small.json` 控制最短序列 10、历史上限 50、实时长度 5。每人末 6 条中的首条作验证，末条作测试目标。H 输入只含训练历史，RT 输入再追加验证和前 4 条测试，左填充或截为最近 50 条。按模型输入过滤已见物品且不补位，重复目标可能无法命中。前缀逐条生成训练样本。训练段出现的物品按种子 37 留出 10% 做 RQ 验证。新闻文本使用标题、两级类别和摘要。四位 64 路语义码后按新闻 ID 排序追加消歧位，词表由完整目录的最大碰撞组大小确定。

```bash
umask 077
out=runs/mind_small/sbert_rt5_s37
python -m ecc_sid.mind "$out" --raw "$MIND_RAW"
# MPNET 指向与 beauty_sbert.json 匹配的本地模型，--gpus 仅用于冻结文本编码
python -m ecc_sid.rq_embed "$out/rq" --model-dir "$MPNET" --gpus 1
python -m ecc_sid.rq_train "$out/rq"
python -m ecc_sid.rq_export "$out/rq" --key recon
for role in sid item; do
  python -m ecc_sid.mind "$out" --role "$role"
  python -m ecc_sid.rec_train "$out/$role" --kind edge --qwen "$QWEN"
  python -m ecc_sid.rec_eval "$out/$role" --kind edge --qwen "$QWEN"
done
```

端侧只读取 Qwen 架构配置，从头初始化。Item ID 分支仅复制相同的样本，使用可训练的共享输入输出向量。数据统计、RQ 和端侧指标依次保存在 samples/manifest.json、rq/report.json 及各分支的 edge_results.json。

## Beauty 三种实时长度的配对评测

在 `compare_data --reuse-sid` 之后、训练和评测之前执行以下命令。仅使用原有第 323 轮 SBERT Best Recon，训练参数从 BERT SID 配置继承。每个模型只训练一次，以验证 NDCG@5 选择一个检查点，依次评测 H、RT1 和 RT2。每组输出独立的逐用户排名，训练集、验证集与末次点击目标逐一核对。复用 BERT 的训练目录只用于读取。

```bash
python -m ecc_sid.beauty_views "$run" --rq runs/beauty/rqvae_sbert_mpnet_k64_s37_b2048
# 在设置好训练环境的 Linux 主机上运行，QWEN 为本地模型目录
tmux new-session -d -s beauty_views "bash ecc_sid/beauty_queue.sh '$run' '$qwen' >> '$run/queue.log' 2>&1"
```

调度器按可用显存从大到小选择卡，允许与已有进程共享。即使利用率达到 100%，只要启动前两次检查的空闲显存都达到预计峰值加 15 GiB，任务即可运行。云侧训练预算为 SID 56 GiB、Item ID 24 GiB，云侧评测为 SID 28 GiB、Item ID 14 GiB，端侧统一为 8 GiB。检查按准入时刻计算，其他进程后续显存增长可能改变余量。运行目录锁防止重复提交，同一账号的调度器通过卡锁避免并发预订同一卡。可设置 GPUS 限制候选卡。协同评测预留峰值 36 GiB，共享卡测出的延迟会受其他进程影响。每个模型训练后，等待该表示的另一侧完成再分别评测。完成后 `standalone.json` 汇总 18 组和配对差值区间。每组的 *_results.json 里 history、realtime、realtime2 分别对应 0、1、2 条新增行为。


### 新实验的消歧位

冻结选定的 RQ 权重后，在本次完整候选目录上编码。每个原始物品 ID 只能出现一次，按四个语义位分组。K5 取最大组大小，最小为 1。组内按原始 ID 升序从 0 编号。导出时核验完整 SID 唯一性和每位的取值范围。PAD 使用全部词表大小之和，在有效索引之外。

导出目录中的 original_ids.json 与 sid_full.npy 按行对应，summary.json 保存 K5、各级大小、目录和检查点摘要。推荐实验将实际 sizes、k5 和版本摘要写入 config.json，云端与端侧共同读取一份 sid.npy。推理和续训沿用原目录中的词表和映射，不从新导出覆盖旧表。当前运行中使用的历史配置仍保留原第五位大小。

### MIND-small 固定留六复测与云侧补训

已训练一侧的实验补齐另一侧时，复用其完整词表（包括未使用的消歧位类别）、目录顺序和映射。只有全新实验才按最大碰撞组配置 K5。复测读取原端侧验证 NDCG@5 最优权重。RT1 至 RT4 从验证行为开始，依次追加测试集最前面的行为，保留最近 50 条，预测末条。未使用的中间事件也不参加过滤。RT0 和 RT5 沿用原结果。

```bash
src=runs/mind_small/sbert_rt5_s37
out=runs/mind_small/leave6_views_s37
# 仅在新目录准备一次。qwen 指向离线权重目录
python -m ecc_sid.mind_views "$out" --source "$src" --qwen "$qwen"
tmux new-session -d -s mind_views "bash ecc_sid/mind_queue.sh '$out' '$qwen' >>'$out/schedule.log' 2>&1"
```

两套云侧模型复用原训练和验证样本，沿用 Beauty 的 Qwen3 主干配置和学习率。训练结束自动用各自最佳权重评测纯历史和 RT5。按显存安排两个训练任务和八个互相独立的复测任务，保持 15 GiB 启动余量。端侧每个结果写入各自的 result.json，写入前复核用户、目标、去重、可见历史过滤和逐项指标。

### Beauty 固定下发 20 条的端云协同评测

```bash
base=runs/beauty/leave3_s37
out=runs/beauty/joint20_fixed050_s37
GPUS="2 3 4 5 6 7" bash ecc_sid/beauty_joint.sh "$out" "$base" "$qwen"
```

只读复用 SBERT SID 和 Item ID 的四个最佳检查点。SID 前两位以宽度 20 的束搜索生成，端侧融合前缀分数后续写两位语义码及第五位消歧码。Item ID 下发 20 件物品供端侧重排。两者分数都是相对第一名的对数概率差，在 0 到 12 之间用 6 位均匀量化。实际有效载荷分别为 45 B 和 50 B，不含协议头。每个表示的 RT1 和 RT2 复用相同的纯历史报文，按端侧可见历史过滤，不补位。

云侧权重 SID_ALPHA 与 ITEM_ALPHA 分别配置，默认均为 0.5。端侧权重等于 1 减云侧权重。直接测试，不搜索或训练权重。SID 只融合前两位对数分数，后缀保留完整的端侧条件对数概率。receive 也支持一个用历史、候选键和云侧分数返回逐请求权重的可调用对象。更改权重时使用新目录。

四组测试均为原 22,363 位用户，RT1 只追加验证行为，RT2 再加第一条测试行为，均预测末条。最终 report.json 包含运行配置、逐用户配对差值、通信量、计算量和同卡单样本计时。延迟会受共享 GPU 上其他进程影响。

### MIND-small 云侧 SID 从单卡切换到 8 卡

仅适用于本项目的 Linux 单机 8 卡环境，源任务须为 rec_train 的 MIND 云侧 BF16 SID 训练。先用 ddp_probe 独立核对原始单卡、同样分片的单卡累积和 8 卡训练。全局 64，沿用原始长度分桶和每步的最大宽度，按原始顺序连续分给八个进程。每轮最后 6 个样本由前 6 卡各处理一个，其余进程只贡献零梯度。每卡将 5 位损失的总和乘以 8 / (全局条数 × 5)，对梯度取全卡平均后统一裁剪和更新。

rec_ddp 默认使用 NCCL。单机配置 SID_REDUCTION=shared 时，梯度由 DDP 通信钩子通过本机共享内存进行 FP32 归约，需额外约 15 GiB 的主机共享内存。每张卡使用相同的完整优化器状态。验证由主进程按原顺序和批量运行，其余进程在 CPU 上等待。输入、序列、目标、种子、AdamW、学习率、warmup 及双指标早停均继承原配置。BF16 改变分片形状时，矩阵计算与舍入可能不同，数值复核应同时保留整批及同分片的参考值。

ddp_handoff 按指定进程号、进程起始时刻和运行路径检查身份。只接受刚刚写完的完整验证记录，错过边界则等下一轮。检查点校验包括验证前后模型、优化器、步数、随机状态、最佳轮及早停历史。源目录保留，续训在独立目录写入，所有进程恢复并报告就绪后才允许更新。若仍处于交接阶段且原进程可恢复，失败时放行原进程。交接后若分布式训练失败，从最近完整轮或验证前检查点回退单卡。已早停的模型不再训练。

### Beauty SBERT SID 的 1+3 与 3+1 前缀对照

```bash
GPUS="2 3 4 5 6 7" SID_ALPHA=0 bash ecc_sid/beauty_depth.sh \
  runs/beauty/depth13_a0_s37 runs/beauty/leave3_s37 "$qwen"
```

只新增两种语义位分层。每种分层由云侧按训练历史做合法路径束搜索，全局宽度 20，按路径条件对数概率之和选 20 个前缀。每个前缀含 1 或 3 个六位数字和六位量化分数，实际载荷分别为 30、60 字节。端侧读入 RT1 或 RT2，重新计算每条指定前缀的全部条件概率。云侧分数权重默认 0，两侧融合仅作用于已下发的前缀。剩余语义位和第 5 位消歧码由端侧继续生成。每一位保留全局 20 条路径，完成后过滤已见物品，不补位。

核验程序只读取已存的 2+2（α 为 0 和 0.5）与纯端排名，逐用户对齐目标、候选及命中。lost10 为纯端命中但协同未命中的用户数，missing_prefix10 为其中目标前缀未下发的人数。gained10 为纯端未命中而协同命中的人数。前缀目录覆盖不等于实际逐物品打分量。计算量按密集矩阵乘加估算，前缀重算使端侧各深度的估算值相同。两种新增深度在同一张共享 GPU 上先后计时，单样本预热 20 次后测 200 次。旧 2+2 延迟使用历史测量值。
