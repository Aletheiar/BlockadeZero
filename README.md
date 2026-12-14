# BlockadeZero

为 [15×15 封锁游戏](https://blockade-grid15.zhangshunhan2536.chatgpt.site/) 训练的离线对手。用 Node.js 并行自我对弈，以 PyTorch 拟合搜索访问分布和终局结果。MIT 许可只适用于本仓库提供的 Agent 代码和模型。原协作包、服务端与站点素材不包含在仓库内。

## 本地对战

使用 Node.js 22。将自己取得的协作包解压到 `封锁游戏-协作版/封锁游戏-协作版/`，确保其下有 engine.js、template.html、example.json、lv2v3.json、lv3v3.json 和 model.json。运行 `node az/build.js`，双击生成的 BlockadeZero.html，选「人机对弈 · Zero」。可选先后手和原三档对手。模型在浏览器 Worker 内执行，无需 Python。

## 训练与评测

训练环境为 Python、NumPy 和 PyTorch 2.9 CPU 版。以下命令均在仓库根目录运行。

```sh
python -m pip install numpy torch
python az/train.py --rounds 8 --games 160 --sims 32 --workers 12
node az/build.js runs/r08/model.json 96
node az/arena.js model.json prior 40 96 trial
node az/arena.js model.json lv1 20 96 trial
```

每轮保存模型、优化器、棋谱、训练样本与指标。重复运行会跳过已有检查点，增加 rounds 即可续训。新实验请另指定 `--out runs-new`。评测可选 random、prior（无神经网络的同搜索基线）、lv1、lv2 和 lv3。按先后手配对，完整棋谱和统计在 arena 下。120 回合未隔离记为截断，单独统计。

## 算法与限制

- 用整个回合作为搜索树的一条边。每回合最多 5 AP，候选包含最短移动路线、连续筑墙和提前结束。每个动作都由规则引擎验证。候选经过筛选，会遗漏部分走法，尤其是筑墙后继续移动的组合。
- 两个小型全连接网络分别根据 24 维局面特征估值、根据 53 维局面与候选特征打分。策略加到固定启发式分数上。PUCT 逐层翻转价值，训练时根节点加入 Dirichlet 噪声。对战时另查一步胜负。
- 按整局留出约 10% 验证，训练复用最近三代数据。达到自战回合上限时价值目标取 0。规则本身没有这个上限。训练不模拟计时或认输。
- 第 8 代来自 1,216 局自战，产生 31,511 个搜索样本，35 局截断。第一轮为 96 局、24 次搜索，随后每轮 160 局、32 次搜索。模型棋力需通过对局评估。
