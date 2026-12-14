# BlockadeZero 的 AlphaZero 训练

从仓库根目录运行，使用 Python 3.12、NumPy、PyTorch 2.9.1+cu128、Node 22 和支持 C++17 的 g++。首次导入会编译本地规则和搜索库。训练需要支持 BF16 的 NVIDIA GPU。安装方法见[主文档](../README.md)。测试使用独立规则，有本地协作包时自动与原版引擎交叉核验。

```powershell
.\.venv\Scripts\Activate.ps1
python zero/test.py
python zero/run.py runs-zero/az01 --parent runs-zero/warm.pt
```

[首轮下载](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az01)中的 warm.pt 放到 runs-zero 下即可使用该起点。也可以省略 --parent 从随机权重开始，使用独立的输出目录。已有旧版自战 runs/self13 和 runs/self14 时，运行 `python zero/fit.py --epochs 12` 可重新生成起点。预训练仅模仿完整对局的动作，价值头末层置零。训练阶段从双方自战获得新样本，不读测评集。

## 搜索与学习

- 以行棋方为视角，15×15×16 输入包括双方位置、四向墙、距离、控制区、行程范围与剩余行动点。五个 48 通道残差块共享表示。策略头读取棋子处和全局特征，价值头预测当前方终局胜负。
- 21 个策略槽对应四向移动、四向贴身筑墙、相邻格外侧 12 条边和提前换手。棋谱中的 675 代表提前换手。合法动作先掩码再归一化。每个节点用 PUCT 选择，每次模拟每盘扩展一个叶子。根节点自战加入 25% Dirichlet 噪声，α 为 0.3。终局直接按实际可达面积结算，回传按各边行棋方变号。
- 通过 FP16、卷积与归一化层融合、CUDA Graphs 在多盘间合并推理。PyTorch 使用 BF16 混合精度、AdamW、随机八种旋转镜像增强和整局切分。前三轮使用根访问分布交叉熵加胜负均方误差，跳过未决局。第四轮开始保留未决局并增加风险预测。旧数据参与回放时，验证集仅衡量当前轮，跨轮比较请看对弈。
- 每轮保存独立权重、优化器、经验和棋谱。通过 --parent、--optimizer 和 --replay 指定上轮权重、优化器和一个或多个 samples.npz。固定 G14 使用原有束搜索与预算 96。新模型评测关闭噪声，取访问次数最多的行动。第一对标准开局，后续各对共用随机移动开局，交换先后手。偶数索引由新模型先手。未决局面积记为 [0,0]，单独统计。小样本对局仅作筛查。
- `python zero/publish.py runs-zero/az01` 会在 main 提交该轮摘要、推送 GitHub、发布预发行附件并核对 SHA-256。需要 git 和 gh 登录，先单独提交代码更改。训练发布不更换浏览器正式版本。

## 连续迭代

第二轮起在根节点先检查是否有一步必胜封口，叶子编码使用 OpenMP，整盘自战均以温度 1 采样。首轮在前 12 回合后使用温度 1/3。已有前序训练目录可以按顺序执行以下命令。发布模式下每一轮都会先推送指标并校验附件，成功后才开始下一轮。中断时重新执行同一条命令可复用完整结果。去掉 --publish 则仅在本地运行。

```powershell
python zero/iterate.py 2 --rounds 1 --publish
python zero/iterate.py 3 --rounds 2 --window 3 --publish
```

默认每轮新生成 256 局，单步 32 次模拟，每局最多 220 回合，最近三轮经验联合拟合 3 个 epoch。通过 --games、--sims、--limit、--epochs、--pairs、--eval-sims 调整预算。检查点下载后按轮次分别放在 runs-zero/az01、runs-zero/az02 等目录。训练沿用上轮权重和优化器。推理权重与经验库不混入 Git 历史。

第三轮开始，搜索跳过同回合中刚移动后立刻原路返回的分支。两步不改变局面且允许提前结束回合。筑墙或换手即清除这一限制。规则层保留全部合法动作。评测时所有新网络使用同一搜索配置，G14 始终保留原搜索。

## 第四轮的未决惩罚

第四轮起把达到回合上限且双方仍连通的局标为未决，双方奖励均为 −1.5。胜负仍为 +1 和 −1。第四轮平局为 0。最后一个行动点封口按实际胜负结算，优先于上限判定。若最后只能在失败和未决中二选一，搜索会选择失败。只有胜负分量随换手变号。网络额外接收剩余回合数，风险头估计未决概率 p，搜索回传的期望收益为 (1−p) × V − 1.5p，V 为正常结算时的条件价值。验证指标依次为策略交叉熵、正常结算的价值误差对全体样本的均值、未决二元交叉熵。训练时未决损失权重为 1.5。旧权重加载时新增头保守初始化，原有参数和 Adam 状态继续使用。

同时加上本回合内走到对方身旁并按合法顺序封闭所有出口的胜局验证。若实际可达面积无优势，搜索不会当作必胜。它只覆盖部分战术。轮次间的差异不能单独归因于奖励变化。

第四轮 512 盘自战有 4 盘未决，共 1,967 个位置，全部进入训练集。验证集没有未决局，无法据此评估识别未决的能力。与第三轮相同开局复测如下，列顺序为胜、负、平、未决。G14 评测上限为 180 回合，原版 LV3 为 120 回合，搜索预算为每步 64 次模拟。和每轮训练包中 8 局筛查分开报告。

| 版本 | G14 共 24 局 | 原版 LV3 共 12 局 |
| --- | --- | --- |
| AZ03 | [11 / 12 / 0 / 1](results/az03-g14.json) | [0 / 3 / 9 / 0](results/az03-lv3.json) |
| AZ04 | [13 / 7 / 0 / 4](results/az04-g14.json) | [1 / 4 / 7 / 0](results/az04-lv3.json) |

```powershell
python zero/iterate.py 4 --games 512 --sims 48 --limit 120 --epochs 4 --lr .0004 --eval-sims 64 --publish
python zero/audit.py runs-zero/az04
python zero/arena.py runs-zero/az04/model.pt runs-zero/lv3-check.json --opponent LV3 --games 12
python zero/arena.py runs-zero/az04/model.pt runs-zero/g14-check.json --games 24 --seed 751409 --limit 180
```

复现历史搜索配置需切换至对应的 train-azNN 标签。LV3 测试依赖本地原版引擎。审计工具校验附件哈希、合法性、棋谱对应的策略和奖励、剩余回合以及终局面积。
