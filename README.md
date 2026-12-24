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

[预处理配置](configs/preprocess/beauty.json) 固定两个输入文件的 SHA-256 和数据规模。可用 `--root` 指定原始数据目录。输出默认写入 `data/processed/beauty/rt2/`，随实时长度变化。已有目录不会覆盖，可通过 `--output` 指定新目录。

- 全局按 UTC 日期划分，累计交互数最接近 80%、90% 的日界线作为切点。每个用户按时间升序，同时间按原文件行号排序，逐条使用。同日顺序无法反映真实的日内先后。
- 训练期每位用户从第 2 条开始逐条预测下一物品。输入保留最近 20 条，不足左补 0，用户和物品从 1 编号。不使用评分或评论文本。
- 验证期的每条交互都作为一次预测目标。历史取训练期和该目标之前的验证期交互，最多 20 条。无历史时左补 20 个 0。验证不受实时行为长度影响。
- 仅在测试期筛选本段内至少有 R+1 条行为的用户。每人仅预测第 R+1 条，前 R 条为实时行为。后续行为不参与样本。云端仅取训练期历史，端侧在训练期历史后追加实时行为，均截取最近 20 条。测试不使用验证期行为。
- 无训练历史的合格测试样本仍保留，云端全为 0。`is_main` 仅标记是否达到配置的最少训练历史数，默认 1。长度字段不含补位。
- `train.parquet`、`validation.parquet`、`test.parquet` 为样本。`interactions.parquet` 保存全部交互和原始行号，`item_metadata.parquet` 保存目录元数据，`users.json` 和 `items.json` 保存映射。统计见 `statistics.json`，配置、版本和文件校验值见 `manifest.json`。

## 版本管理

- 共享代码放在 `ecc_sid/`，数据集配置放在 `configs/datasets/`，测试放在 `tests/`。增加数据集时无需复制项目或单独建仓库。
- 本机路径配置只放在已忽略的 `paths.local.json`。原始数据、缓存和模型权重存放在仓库外，运行输出可写入已忽略的 `runs/<dataset_id>/<run_id>/`。
- 实验记录使用 Git 提交号、数据集 ID 和配置标识版本。预处理不会启动模型训练。
