# BlockadeZero

[下载离线对战与 92 局回放](https://github.com/Aletheiar/BlockadeZero/releases/latest/download/PlayZero.html) · [评测棋谱](evaluation.json) · [训练记录](gpu14.json)

为 [15×15 封锁游戏](https://blockade-grid15.zhangshunhan2536.chatgpt.site/) 制作的离线对手。默认使用第 14 代。独立评测中对本地原版 LV3 为 **54 胜 6 负**，对第 13 代为 **22 胜 2 负，8 局到达上限**。

## AlphaZero 训练

[训练和复现说明](zero/README.md) · [各轮指标](zero/results) · [训练检查点](https://github.com/Aletheiar/BlockadeZero/releases) · [固定的 G14](models/G14.json)

[AZ13 至 AZ16](zero/README.md#az13-至-az16-评测) 依次测试未决成本、区域分割、连续四回合计划和策略蒸馏。固定开局去重后，[AZ15](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az15) 对 G14 为 8 胜 4 负 32 未决，对原版 LV3 为 42 胜 2 未决。[AZ16](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az16) 对 LV3 为 44 胜，对 G14 为 3 胜 3 负 38 未决。网页继续默认使用 G14。

[AZ12 多分支续弈](zero/README.md#az12-多分支续弈)从 20 个训练中盘各尝试三条路线。按开局去重后，AZ12 对原版 LV3 为 43 胜 1 负，对 G14 为 2 胜 1 负 41 未决。相较 AZ11，对 LV3 的胜局增多，对 G14 的未决局也增多。该版本作为[实验检查点](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az12)发布。

[AZ10](zero/results/az10.json) 和 [AZ11](zero/results/az11.json) 引入固定 G14、历史模型、原版 LV3 和中盘续弈，每轮用 100 局混合模式棋谱更新模型。在 AZ09 对 G14 剩 60 回合的 34 个局面上，AZ11 的未决概率预测均值为 89.9%，实际为 88.2%。[三批实战](zero/README.md#对固定-g14-的实战)按开局去重后，AZ11 对 G14 为 5 胜 4 负 35 未决，保留网页默认模型。

[AZ09 混合模式](zero/README.md#az09-补充测试)在 180 回合上限下对原版 LV3 两批共 47 胜、1 未决，按开局去重后 43 胜、1 未决。逐步 PUCT 对 LV3 为 11 胜 11 负 2 平。混合模式对油猴版 G14 两批共 3 胜 3 负 30 未决，网页仍默认使用 G14。

[AZ07 混合模式](zero/README.md#az07-整回合搜索实测)使用整回合束搜索和训练后的网络打分，对原版 LV3 两批共 48 胜，按开局位置去重后 40 胜。相同搜索关闭网络后，去重为 35 胜 4 负 1 未决。AZ07 默认逐步搜索对 LV3 为 1 胜 9 负 14 平。混合模式对油猴版 G14 为 2 胜 4 负 6 未决，继续保留网页默认对手。

新版逐步搜索移动、筑墙与提前结束回合。自战和训练均使用 GPU，训练版本单独发布。第五轮将正常平局设为双方各 −0.1，未决局为双方各 −1.5。

浏览器默认对手和油猴脚本仍为第 14 代。使用相同的 12 组开局交换先后手，AZ05 对浏览器版 G14 为 **0 胜 6 负 11 平 7 未决**，对 LV3 为 5 胜 12 负 7 平。早先的 13 胜来自使用原版引擎做封口搜索的 G14，该版本在这 13 个局面中都漏掉了能立即保平的走法。详见[对照评测与复核方法](zero/README.md#基准版本对照)。

## 在原站看推荐点位或自动下棋

1. 在装有 Tampermonkey 的浏览器中点击 [安装 BlockadeZero 用户脚本](https://raw.githubusercontent.com/Aletheiar/BlockadeZero/main/BlockadeZero.user.js)，确认安装，刷新 [封锁游戏](https://blockade-grid15.zhangshunhan2536.chatgpt.site/)。
2. 进入练习局，轮到你时看「推荐点位」。紫色圆环表示移动目标，紫色线段表示筑墙位置。坐标顺序为横列、纵行，均从 1 开始。展开「查看本回合路线」可看剩余步骤。偏离路线或悔棋会重新匹配局面，点击「重算」可主动刷新。
3. 原站封口后仍可悔棋，确认回合才会结算。脚本显示双方可达面积，提示确认或撤回。对局结束后点击「赛后复盘」，拖动滑块查看各步行动前的推荐。退出复盘恢复原棋盘。

脚本 1.1.0 起，在「推荐点位」下拉框选择下棋模式。每局默认手动，建议先用人机练习试用。

| 模式 | 落子和筑墙 | 结束回合、确认结算 |
| --- | --- | --- |
| 手动下棋 · 仅推荐 | 玩家 | 玩家 |
| 自动落子 · 手动确认 | 脚本 | 玩家 |
| 自动下棋 · 自动确认回合 | 脚本 | 脚本 |

按 **Esc**、点击「停止」或切回手动即可接管。手动落子或悔棋也会停止托管。已走的步保留，已经确认的回合不能撤回。同机双人只代下开启时的那一方。全自动模式在对手回合等待，下一回合继续。遇到无关弹窗会等待，若检测到封口后将落败、计算错误或提交未确认，会停止托管。页面计时仍会继续。

脚本读取页面的棋子位置、墙和剩余行动力，将副本发送到浏览器 Worker，用内置的第 14 代模型和搜索程序计算路线。推荐通过透明画布显示。托管时每步重新核对局面、行动方和合法性，通过页面原有点击与确认流程执行。脚本不向第三方上传棋谱，在线对局的回合仍由游戏网站提交。真人对战使用前请遵守站点规则并征得对方同意。页面结构和规则更新可能影响兼容性。若安装链接只打开源码，可以在 Tampermonkey 新建脚本并粘贴全部内容。

源文件在 `az/hints.js`、`az/hint-worker.js` 和 `az/build-hints.js`。修改后运行 `node az/build-hints.js` 重新生成单文件，发布时同时更新脚本版本号和 GitHub 上的安装文件。运行 `python az/hints_test.py` 和 `python az/auto_test.py` 验证推荐与托管。加 `--site` 后使用网站的匿名同机双人及人机练习，不进入真人房间。

## 立即对战

用 Edge 或 Chrome 打开 PlayZero.html，无需账号、服务器或 GPU。默认执 A 先手。切换执子后点击「重新开始」。点击圆点移动，点击金色虚线筑墙。每回合最多 5 步，可以提前结束。双方一旦被墙隔开，可达面积更大的一方获胜，无人区不计分。

点击「查看实战回放」可选择任一测试对局，包含全部败局。默认展示终局，点击播放会从头回放。拖动进度条可以逐回合查看，返回练习会保留当前对局。

## 第 14 代实测

| 对手与开局 | 胜 | 负 | 平 | 到达上限 | 上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| LV3 标准开局 | 33 | 3 | 0 | 0 | 300 |
| LV3 双方各随机移动一回合 | 21 | 3 | 0 | 0 | 300 |
| 第 13 代标准开局 | 22 | 2 | 0 | 8 | 500 |

全部对局按种子交换先后手，主评测独立于调参。第 14 代对第 13 代先手 10 胜 2 负、后手 12 胜 0 负，各有 4 局截断。独立版另测原版 LV3 为 16 胜 0 负。第 13 代历史 LV3 成绩为 93/100，本次为 54/60，种子不同，未证明对 LV3 的胜率有所提高。采用新版主要依据是新旧版本直接交锋。

两批自战各 96 局，共 37,174 个搜索样本。第 14 代在第一批上训练 25 轮，选择验证集第 23 轮。第 15 代在两批数据上继续训练 20 轮，选第 19 轮。两代使用相同深度配置，对 LV3 筛选赛均为 11 胜 1 负。对 G13 的 14 局筛选赛中，G14 为 7 胜 0 负 7 截断，G15 为 6 胜 2 负 1 平 5 截断。保留了 [G13](models/G13.json) 和 [G15](models/G15.json) 权重。

- 新版增加跨位置筑墙搜索，重放动作验证能否在 5 AP 内获胜。通过图的桥估算双方抢先封口的机会，并预判对方应手后的下一回合。束搜索会剪枝，可能遗漏好棋。
- [训练与筛选记录](gpu14.json) 包含各实验配置。旧版可参阅 [G13 发布页](https://github.com/Aletheiar/BlockadeZero/releases/tag/v0.2.0) 和 [历史指标](gpu13.json)。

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
node az/arena.js model.json lv3 36 96 standard 0 583048 14 300
node az/arena.js model.json lv3 24 96 varied 2 1298007 14 300
node az/arena.js model.json models/G13.json 32 96 duel 0 9102704 16 500
```

评测参数依次为模型、对手、偶数局数、搜索预算、实验名、随机移动开局回合数、种子、工作线程数和回合上限。结果在 `arena/<实验名>-<对手>/`。同名结果会阻止覆盖。对照组可设 `ZERO_NO_NET_SCORE=1`，独立版对原版 LV3 可设 `ZERO_USE_PORTABLE_RULES=1`。完整命令参数见 [gpu14.json](gpu14.json)。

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

### 从第 13 代继续训练

以下示例在 PowerShell 运行。自战输出目录需为新目录。后两代用搜索分数的 softmax 分布拟合策略，结合终局和后续控制范围训练价值网络。拟合使用 GPU，对战和生成样本使用 CPU。

```powershell
node az/selfplay.js models/G13.json runs/self13 96 60 120098 14 220 '{"width":12,"reply":4,"jitter":1.2}'
python az/gpu_fit.py runs/self13 --generation 14 --out runs/g14 --resume runs/g13/train.pt --epochs 25 --lr 0.0015
node az/configure.js runs/g14/model.json runs/g14/deep.json
node az/selfplay.js runs/g14/deep.json runs/self14 96 60 177175 12 300 '{"width":14,"reply":4,"follow":3,"jitter":1.4}'
python az/gpu_fit.py runs/self13 runs/self14 --generation 15 --out runs/g15 --resume runs/g14/train.pt --epochs 20 --lr 0.0006
node az/configure.js runs/g15/model.json runs/g15/deep.json
```

### 前 13 代搜索与训练细节

- 早期自战以一整个回合作为一条树边，用 PUCT 搜索、根节点 Dirichlet 噪声和访问分布监督策略。两个小型全连接网络分别接收 24 维局面特征与 53 维局面及行动特征。
- 前 8 代使用终局结果训练价值网络。从第 9 代起检查下一回合能否被对手直接击败，并混入短期区域控制目标。自战达到 100 回合上限时终局结果项取零，共 294 局截断。历史指标见 [results.json](results.json)。
- 第 13 代策略沿用访问分布目标，价值目标在有后续样本时采用 65% 原目标和 35% 后续区域控制均值。运行 12 个训练轮次，按验证集策略 KL 散度与价值均方误差之和选择检查点。
- 第 13 代对战采用束搜索。每步保留最多 22 个局面，允许先筑墙后移动。用可达面积、通道、局部机动性和神经网络重新排序，并检查隔离杀招。在预算 96 下深入比较至多 8 个候选回合，使用宽度 5 预判对方应手。剪枝可能漏掉最优着法。

MIT 许可覆盖本仓库的代码与模型。原协作包、站点素材及账号服务代码未随仓库发布。
