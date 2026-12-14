# BlockadeZero

[下载离线对战与 100 局回放](https://github.com/Aletheiar/BlockadeZero/releases/latest/download/PlayZero.html) · [评测棋谱](evaluation.json) · [训练记录](gpu13.json)

为 [15×15 封锁游戏](https://blockade-grid15.zhangshunhan2536.chatgpt.site/) 制作的离线对手。第 13 代采用 AlphaZero 式自战数据、GPU 训练的策略与价值网络，以及允许移动和筑墙交替进行的束搜索。针对本地协作包的原版 LV3，独立评测 **100 局，93 胜 7 负**。

## 立即对战

用 Edge 或 Chrome 打开 PlayZero.html，无需账号、服务器或 GPU。默认执 A 先手。切换执子后点击「重新开始」。点击圆点移动，点击金色虚线筑墙。每回合最多 5 步，可以提前结束。双方一旦被墙隔开，可达面积更大的一方获胜，无人区不计分。

点击「查看 LV3 对战回放」可选择任一测试对局，包含全部败局。默认展示终局，点击播放会从头回放。拖动进度条可以逐回合查看，返回练习会保留当前对局。

## 第 13 代实测

| 开局 | 执 A 胜 / 负 | 执 B 胜 / 负 | 合计 | 胜率 |
| --- | ---: | ---: | ---: | ---: |
| 标准角落 | 30 / 0 | 28 / 2 | 58 / 60 | 96.7% |
| 双方各随机移动一回合 | 17 / 3 | 18 / 2 | 35 / 40 | 87.5% |
| 总计 | 47 / 3 | 46 / 4 | 93 / 100 | 93.0% |

- 训练和最初 12 局试跑完成后，固定模型与搜索参数，换用两组新种子。每个种子交换先后手。变式开局的两方各连续随机移动 5 步，不筑墙，同一对测试复用开局。所有对局从标准角落状态出发，300 回合上限内全部隔离，无和局或截断，100 份棋谱互不重复。
- 对手是协作包 engine.js 的原始 `playLevel` 第三档。评测只在本机进行，无线上账号或计分。Agent 只使用规则与战术接口，不调用 LV3 的选招函数。结果限于这个对手和这些开局。
- 对照测试使用标准开局前 24 局相同的种子。完整模型 23 胜 1 负，保留搜索并把策略和价值网络的评分权重置零后为 22 胜 2 负。这个样本不足以证明神经网络带来显著优势。搜索改进是重要因素。
- 使用独立版的战术求解器对原版 LV3 另测 20 局，19 胜 1 负。它和原版的战术枚举顺序可能不同。该组及对照组均未并入主评测。

## 运行与核验

使用 Node.js 22，不需要 npm 依赖。以下命令从仓库根目录运行。

```sh
node az/test.js
node az/evidence.js
node az/offline.js
```

`az/evidence.js` 使用独立规则逐步验证所有棋谱的合法性、面积、先后手配对和胜负，并核对模型摘要。若拥有相同版本的原协作包，可以加 `--verify-bots` 逐回合重新计算双方决策，耗时较长。`az/offline.js` 生成 PlayZero.html。

### 原版界面与 LV3 复测

可将环境变量 `BLOCKADE_DIR` 指向含 engine.js 的协作包目录，默认路径为 `封锁游戏-协作版/封锁游戏-协作版/`。训练和评测优先使用该引擎，设 `BLOCKADE_STANDALONE=1` 可切换到独立规则。原版 LV1–3 评测需要协作包。

```sh
node az/build.js model.json 96
node az/arena.js model.json lv3 60 96 standard 0 7145000 14 300
node az/arena.js model.json lv3 40 96 varied 2 2740000 14 300
```

评测参数依次为模型、对手、偶数局数、搜索预算、实验名、随机移动开局回合数、种子、工作线程数和回合上限。结果在 `arena/<实验名>-<对手>/`。同名结果会阻止覆盖。对照组可设 `ZERO_NO_NET_SCORE=1`，独立版对原版 LV3 可设 `ZERO_USE_PORTABLE_RULES=1`。完整命令参数见 [gpu13.json](gpu13.json)。

构建原版界面需协作包内的 template.html、engine.js、example.json、lv2v3.json、lv3v3.json 和 model.json。生成的 BlockadeZero.html 保留原三档对手，默认选择第 13 代。两个页面均生成后，可用装有 Playwright 和 Edge 的 Python 环境运行 `python az/browser_test.py`。

## 训练

第 1–12 代在 CPU 上自战 1,600 局，产生 62,703 个搜索样本。第 13 代用 RTX 5070 Laptop GPU 在第 12 代检查点上继续拟合，使用第 9–12 代已有的 384 局自战数据，按整局划分 27,793 个训练样本与 3,399 个验证样本。未把 LV3 测试棋谱用于训练。实际环境为 Windows、Python 3.12、PyTorch 2.9.1+cu128。GPU 负责拟合，Node.js 工作线程负责游戏模拟。

```sh
uv venv --python 3.12 .venv
uv pip install numpy
uv pip install "torch==2.9.1+cu128" --index https://download.pytorch.org/whl/cu128 --default-index https://pypi.org/simple
```

使用该虚拟环境的 Python。已有本地 r12 训练状态和 r09–r12 样本时，可以直接运行最后一条。

```sh
python az/train.py --rounds 1 --games 96 --sims 24
python az/train.py --rounds 8 --games 160 --sims 32
python az/train.py --rounds 12 --games 96 --sims 40 --epochs 4
python az/gpu_fit.py runs/r09 runs/r10 runs/r11 runs/r12 --out runs/g13 --resume runs/r12/train.pt
```

`az/train.py` 可加 `--device cuda` 训练前 12 代，默认使用 CPU。重复运行会跳过已有检查点，新实验另指定 `--out runs-new`。训练命令使用本地数据，克隆仓库只包含推理权重。不同硬件、规则实现与浮点误差可能影响复现。新权重可以用 `node az/offline.js runs/g13/model.json` 测试。

### 搜索与训练细节

- 早期自战以一整个回合作为一条树边，用 PUCT 搜索、根节点 Dirichlet 噪声和访问分布监督策略。两个小型全连接网络分别接收 24 维局面特征与 53 维局面及行动特征。
- 前 8 代使用终局结果训练价值网络。从第 9 代起检查下一回合能否被对手直接击败，并混入短期区域控制目标。自战达到 100 回合上限时终局结果项取零，共 294 局截断。历史指标见 [results.json](results.json)。
- 第 13 代策略沿用访问分布目标，价值目标在有后续样本时采用 65% 原目标和 35% 后续区域控制均值。运行 12 个训练轮次，按验证集策略 KL 散度与价值均方误差之和选择检查点。
- 第 13 代对战采用束搜索。每步保留最多 22 个局面，允许先筑墙后移动。用可达面积、通道、局部机动性和神经网络重新排序，并检查隔离杀招。在预算 96 下深入比较至多 8 个候选回合，使用宽度 5 预判对方应手。剪枝可能漏掉最优着法。

MIT 许可覆盖本仓库的代码与模型。原协作包、站点素材及账号服务代码未随仓库发布。
