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

## 版本管理

- 共享代码放在 `ecc_sid/`，数据集配置放在 `configs/datasets/`，测试放在 `tests/`。增加数据集时无需复制项目或单独建仓库。
- 本机路径配置只放在已忽略的 `paths.local.json`。原始数据、缓存和模型权重存放在仓库外，运行输出可写入已忽略的 `runs/<dataset_id>/<run_id>/`。
- 后续实验记录使用 Git 提交号、数据集 ID 和配置标识版本。当前版本只管理数据输入，数据划分、模型和训练规则待确认后再实现。
