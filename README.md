# BlockadeZero

为 [15×15 封锁游戏](https://blockade-grid15.zhangshunhan2536.chatgpt.site/) 制作的实验性离线对手。用 Node.js 并行自我对弈，用 PyTorch 训练策略和价值网络，再用 JavaScript 在浏览器里执行蒙特卡洛树搜索。第 12 代累计自战 **1,600 局**，能赢下部分原版电脑对局，目前没有证据表明它稳定强于无网络的搜索基线。

## 立即对战

从 [Releases](https://github.com/Aletheiar/BlockadeZero/releases) 下载 **PlayZero.html**，用 Edge 或 Chrome 打开。也可从源码运行 `node az/offline.js` 生成同一文件。对战无需账号、服务器、Python 或网络。

- 默认执 A 先手。切换执子后点击「重新开始」。
- 点击圆点移动，点击金色虚线筑墙。每回合最多 5 步，可以提前结束。
- 双方被墙隔开后立即结算，能到达的格子更多的一方胜。无人区不计分。

## 第 12 代评测

每回合最多 96 次模拟，从标准角落开局，成对交换先后手。表中胜负从模型视角统计。随机对手均匀抽取单步合法动作，无网络基线保留同样的候选生成、搜索和战术检查。LV1–3 使用本地协作包引擎。各组样本较小，且共用固定开局。

| 对手 | 胜 | 负 | 平 | 达上限 | 回合上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 随机 | 20 | 0 | 0 | 0 | 120 |
| 无网络基线 | 4 | 5 | 18 | 21 | 300 |
| LV1 | 5 | 11 | 4 | 0 | 300 |
| LV2 | 3 | 9 | 4 | 0 | 300 |
| LV3 | 0 | 8 | 4 | 0 | 300 |

最初的 120 回合测试有大量未完成对局，因此另外换种子跑了 300 回合测试。相同长局设置下第 8 代对 LV1 为 1 胜 10 负 9 平。两次实验的逐代训练指标、分先后手统计和截断数见 [results.json](results.json)。独立版战术求解器与协作包的枚举顺序可能不同，表中数字对应协作包版本。

## 从源码运行

已在 Windows、Node.js 22、NumPy 2.0 与 PyTorch 2.9 CPU 上测试。不需要安装 npm 依赖。以下命令从仓库根目录运行。

```sh
node az/test.js
node az/offline.js
node az/arena.js model.json random 20 96 check
node az/arena.js model.json prior 48 96 check 0 970000 12 300
```

评测参数依次为模型、对手、偶数局数、模拟数、实验名、随机移动开局回合数、种子、工作线程数和回合上限。输出在 `arena/<实验名>-<对手>/`，包括逐步棋谱。重复实验需使用新名字。

### 训练与续训

```sh
python -m pip install numpy torch
python az/train.py --rounds 1 --games 96 --sims 24
python az/train.py --rounds 8 --games 160 --sims 32
python az/train.py --rounds 12 --games 96 --sims 40 --epochs 4
node az/offline.js runs/r12/model.json
```

三条训练命令依次执行，复现本次训练的参数安排。默认 12 个工作线程，可用 `--workers` 下调。每代目录包含模型、优化器、棋谱、样本与指标。训练命令跳过已完成的检查点，增加 `--rounds` 即可续训。新实验请另指定 `--out runs-new`。仓库内的 model.json 用于推理，完整训练状态保留在本地 runs 中。不同规则实现、运行环境和数值误差可能导致结果不同。

### 可选的原版接入

仓库自带独立规则实现。若有本地协作包，可将环境变量 `BLOCKADE_DIR` 指向包含 engine.js 的目录，默认在 `封锁游戏-协作版/封锁游戏-协作版/` 下查找。训练与评测将优先使用该引擎。设 `BLOCKADE_STANDALONE=1` 可强制使用独立规则。

```sh
node az/test.js
node az/build.js model.json 96
node az/arena.js model.json lv1 20 96 check 0 970000 10 300
```

构建需要协作包内的 template.html、engine.js、example.json、lv2v3.json、lv3v3.json 和 model.json，输出 BlockadeZero.html。该页面保留原有三档对手，默认选择 BlockadeZero。两种页面均生成后，可用安装了 Playwright 和 Edge 的 Python 环境运行 `python az/browser_test.py`。

## 算法与局限

- 每条树边代表一整个回合。策略从最短移动路径、局部筑墙组合和提前结束中选招。每步通过规则引擎检查，候选剪枝会漏掉一些走法，尤其是筑墙后继续移动的组合。
- 两个小型全连接网络分别根据 24 维局面特征估值、根据 53 维局面与候选特征打分。输入包含双方可达范围、出口、距离和区域控制。策略分数叠加在固定启发式分数上。PUCT 逐层翻转价值，自战根节点加入 Dirichlet 噪声，用访问次数分布监督策略。
- 前 8 代用终局结果训练价值网络。第 9 代起自战额外检查对方能否下一回合获胜。有两回合后样本时，价值目标混合 60% 终局结果和 40% 短期区域评估。此阶段叶节点评分也保留部分静态评估。两个阶段的价值误差不可直接比较。
- 总计产生 62,703 个搜索样本。每代按整局留出约 10% 验证，在同阶段最近三代上训练。自战 100 回合截断的 294 局中，终局结果项按零计。对战页面没有回合数上限，训练不模拟超时和认输。
- MIT 许可覆盖本仓库的代码与模型。原协作包、站点素材及账号服务代码未随仓库发布。
