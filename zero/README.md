# BlockadeZero 的 AlphaZero 训练

从仓库根目录运行，使用 Python 3.12、NumPy、PyTorch 2.9.1+cu128、Node 22 和支持 C++17 的 g++。首次导入会编译本地规则和搜索库。训练需要支持 BF16 的 NVIDIA GPU。安装方法见[主文档](../README.md)。测试使用独立规则，有本地协作包时自动与原版引擎交叉核验。

```powershell
.\.venv\Scripts\Activate.ps1
python zero/test.py
python zero/run.py runs-zero/az01 --parent runs-zero/warm.pt
```

[首轮下载](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az01)中的 warm.pt 放到 runs-zero 下即可使用该起点。也可以省略 --parent 从随机权重开始，使用独立的输出目录。已有旧版自战 runs/self13 和 runs/self14 时，运行 `python zero/fit.py --epochs 12` 可重新生成起点。预训练仅模仿完整对局的动作，价值头末层置零。训练阶段从双方自战获得新样本，不读测评集。

## 基准版本对照

G14 的权重一直相同。AZ01 至 AZ05 在本机评测时把协作包引擎交给 G14，油猴脚本和独立页面则使用仓库的 `az/rules.js`。两种实现的合法性和面积计算一致，但搜索封口的方法不同。早期结果中的 G14 对应下表的 G14-original。今后评测默认使用 G14-browser，并在结果中记录实际对手。命令行参数 `--opponent G14` 指向 G14-browser。原版引擎缺失时，选择 G14-original 或 LV3 会明确报错。

以种子 751409 固定 12 组开局，第一组是标准开局，其余每方随机移动五步，每组交换先后手。上限 180 回合，AZ05 每步 64 次模拟，G14 预算 96。浏览器版复用脚本内的搜索与规则，并使用固定种子。胜负从左方看，未决单列。

| 左方 | 右方 | 胜 | 负 | 平 | 未决 |
| --- | --- | ---: | ---: | ---: | ---: |
| AZ05 | G14-original | 13 | 6 | 0 | 5 |
| AZ05 | G14-browser | 0 | 6 | 11 | 7 |
| AZ05 | LV3 | 5 | 12 | 7 | 0 |
| G14-original | LV3 | 22 | 1 | 0 | 1 |
| G14-browser | LV3 | 22 | 2 | 0 | 0 |

原版封口搜索沿连接双方的路径找墙。两子相邻时，直接切断共用边可能让己方只剩一格，先封对手的其他出口再切断共用边却能保平。G14-original 的束搜索还会跳过已经隔离但没有赢的分支，候选耗尽后可能返回空回合。AZ05 的 13 场胜局都出现过这种空回合。将这 13 个局面分别交给 G14-browser 和 LV3，两者都能立即以 1∶1 结算。整局重跑时搜索可能从开局就有差异，因此表中成绩不能视作对旧胜局直接改判。

[原始 AZ05 对 G14 棋谱](results/az05-g14.json)和[其余四组棋谱](results/az05-matched.json)共 120 局。运行 `node zero/compare.js` 核查开局、动作、终局及 13 个保平局面。安装原版协作包后还会复核 G14-original 的空回合和 LV3 的保平走法。下载 [AZ05](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az05) 的 model.pt 后可重新对局。

```powershell
python zero/arena.py runs-zero/az05/model.pt runs-zero/browser.json --opponent G14-browser --games 24 --seed 751409 --limit 180 --sims 64
python zero/arena.py runs-zero/az05/model.pt runs-zero/original.json --opponent G14-original --games 24 --seed 751409 --limit 180 --sims 64
python zero/arena.py runs-zero/az05/model.pt runs-zero/lv3.json --opponent LV3 --games 24 --seed 751409 --limit 180 --sims 64
```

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

| 版本 | G14-original 共 24 局 | 原版 LV3 共 12 局 |
| --- | --- | --- |
| AZ03 | [11 / 12 / 0 / 1](results/az03-g14.json) | [0 / 3 / 9 / 0](results/az03-lv3.json) |
| AZ04 | [13 / 7 / 0 / 4](results/az04-g14.json) | [1 / 4 / 7 / 0](results/az04-lv3.json) |
| AZ05 | [13 / 6 / 0 / 5](results/az05-g14.json) | [2 / 5 / 5 / 0](results/az05-lv3.json) |

```powershell
python zero/iterate.py 4 --games 512 --sims 48 --limit 120 --epochs 4 --lr .0004 --eval-sims 64 --publish
python zero/audit.py runs-zero/az04
python zero/arena.py runs-zero/az04/model.pt runs-zero/lv3-check.json --opponent LV3 --games 12
python zero/arena.py runs-zero/az04/model.pt runs-zero/g14-check.json --games 24 --seed 751409 --limit 180
```

复现历史搜索配置需切换至对应的 train-azNN 标签。LV3 测试依赖本地原版引擎。审计工具校验附件哈希、合法性、棋谱对应的策略和奖励、剩余回合以及终局面积。

## 第五轮的平局惩罚

第五轮把双方隔离后面积相等的正常平局改为双方各 −0.1。胜局 +1，负局 −1，达到回合上限仍未隔离双方各 −1.5。终局按双方实测面积计分。这改变训练与搜索的偏好，不改变原游戏对平局的判定。

令 p 为未决概率，d 为已结算条件下的平局概率，V 为分出胜负条件下的胜负期望。局面评价为 (1−p)(1−d)V − 0.1(1−p)d − 1.5p。只有第一项随视角变号。策略头仍以搜索访问分布为目标，验证指标第四项为平局二元交叉熵在全部位置的平均贡献，未决局不参与平局分类。旧棋谱回放时将正常平局标签从 0 转为 −0.1，未决标签保持不变。每次发布均保留对应版本的原始样本。

第五轮新自战 256 局，39 平、0 未决。新平局样本 2,843 个。与第三、四轮经验合并后共 162,564 个位置，包含 11,183 个平局位置和 1,967 个未决位置。与上一轮使用相同新版搜索对弈 8 局全部打平。验证集仍无未决局。对弈结果受开局和训练随机性影响。

```powershell
python zero/iterate.py 5 --games 256 --sims 48 --limit 120 --epochs 2 --lr .0002 --eval-sims 64 --publish
python zero/audit.py runs-zero/az05
```

## 第六轮起的训练评测

训练默认在本轮新对局里按整局留出约 10% 作验证，旧经验只参与训练。若新对局至少有两局未决，验证集至少留一局未决。每个 epoch 计算策略交叉熵、胜负均方误差、未决与平局交叉熵，按训练目标的权重 1、1、1.5、0.1 求和，保存总损失最低的 epoch 及对应的优化器状态。模型能否替换默认版本仍以实际对局为准。

使用 --lv3 增加对原版 LV3 的评测，需要本地协作包。--eval-seed 固定所有对手的开局种子。以下命令从 AZ05 继续，评测使用与 AZ05 对照组相同的 12 组开局，每组交换先后手。

```powershell
python zero/iterate.py 6 --games 512 --sims 64 --limit 120 --epochs 3 --lr .0002 --eval-sims 64 --pairs 12 --eval-limit 180 --eval-seed 751409 --lv3 --publish
python zero/audit.py runs-zero/az06
```

## 第七轮的封口搜索

第七轮在根节点遍历行动力可达的位置，把筑墙范围外不能切断的边缩成连通分量，枚举局部分割。找到可行分割后，按先外后内的顺序逐步验算胜负。该搜索覆盖先走后筑墙，可能遗漏交错的解法。若唯一出口通向对手，且本回合可以先封住其余出口再切断共用边，则按 1∶1 保平，搜索回传双方各 −0.1。用 `python zero/test.py` 复测原来的 13 个保平残局、双缺口封锁及换手时的符号。

以下各组都是种子 751409、每组 24 局，180 回合上限。列顺序为胜、负、平、未决。使用相同开局便于比较，不代表独立泛化成绩。

| 模型和搜索 | LV3 | G14-browser | 上一轮权重，使用本轮搜索 |
| --- | --- | --- | --- |
| [AZ06](results/az06.json) | 2 / 7 / 15 / 0 | 0 / 2 / 17 / 5 | 1 / 0 / 15 / 8 |
| [AZ06 权重和第七轮搜索](results/az06-search07-lv3.json) | 5 / 4 / 15 / 0 | 未测 | 未测 |
| [AZ07](results/az07.json) | 1 / 9 / 14 / 0 | 1 / 18 / 2 / 3 | 7 / 10 / 6 / 1 |

AZ06 新增 512 局、82,121 个位置。AZ07 新增 384 局、51,214 个位置。两次均选择第一个 epoch。第七轮验证集上风险预测损失下降，但胜负误差没有下降，实战也未达到替换浏览器版 G14 的条件。第六轮复现用 train-az06 标签，第七轮用 train-az07。

```powershell
python zero/iterate.py 7 --games 384 --sims 64 --limit 120 --epochs 3 --lr .00015 --eval-sims 64 --pairs 12 --eval-limit 180 --eval-seed 751409 --lv3 --publish
python zero/audit.py runs-zero/az07
```

### 整回合搜索对照

在 `zero/arena.py` 中选择 --mode hybrid 即可用 AZ 权重为整回合候选路线打分。候选来自浏览器版的几何评分和对手应手搜索，关闭 G14 的两个旧网络。以预算 96 生成路线，再加上 3 倍平均动作对数概率和 16 倍换手后的己方期望收益。强制封口只有一条路线。--mode beam 关闭 AZ 网络打分，保留相同候选流程。对照实验单独统计，不计入默认 --mode puct 的训练评测。

### AZ07 整回合搜索实测

两批均使用原版 LV3、每局上限 180 回合、先后手互换。以下按胜、负、平、未决记录。第一批开局也用于前面的训练筛查。第二批更换种子，保留相同配置，不把评测棋谱用于训练。

| 模式 | 种子 751409 | 种子 846271 | 按开局位置去重 |
| --- | --- | --- | --- |
| 束搜索，无神经网络 | [21 / 2 / 0 / 1](results/az07-beam-LV3-751409.json) | [21 / 3 / 0 / 0](results/az07-beam-LV3-846271.json) | 35 / 4 / 0 / 1 |
| 束搜索加 AZ07 打分 | [24 / 0 / 0 / 0](results/az07-hybrid-LV3-751409.json) | [24 / 0 / 0 / 0](results/az07-hybrid-LV3-846271.json) | 40 / 0 / 0 / 0 |

去重按双方开局位置保留首次出现的一对，标准开局保留一次。每组包含两局，20 组共 40 局。路线打分在 1,940 个回合中有 600 次改变了搜索原本排第一的选择。关闭网络依旧能赢大部分对局，这些结果同时反映了候选生成和网络打分的作用。样本量有限，不能推断任意开局的胜率。用相同混合配置[对 G14-browser 的 12 局](results/az07-hybrid-G14-browser-846271.json)为 2 胜 4 负 6 未决，浏览器版本继续使用 G14。

复现时用当前 main 的训练代码，将 [AZ07 预发行版](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az07) 的 model.pt 放入 runs-zero/az07。运行以下命令需要本地原版引擎。复核公开棋谱无需 GPU 或原版引擎。

```powershell
python zero/arena.py runs-zero/az07/model.pt runs-zero/hybrid-check.json --mode hybrid --opponent LV3 --games 24 --seed 846271 --limit 180
python zero/arena.py runs-zero/az07/model.pt runs-zero/beam-check.json --mode beam --opponent LV3 --games 24 --seed 846271 --limit 180
python zero/check_matches.py zero/results/az07.json zero/results/az07-hybrid-LV3-751409.json zero/results/az07-hybrid-LV3-846271.json
python zero/check_matches.py zero/results/az07.json zero/results/az07-beam-LV3-751409.json zero/results/az07-beam-LV3-846271.json
python zero/check_matches.py zero/results/az07.json zero/results/az07-hybrid-G14-browser-846271.json
```

## 第八、九轮的训练与中盘续弈

AZ08 和 AZ09 保持相同的胜负、平局及未决奖励。每步自战从 64 次模拟提高到 96 次，训练上限 120 回合，学习率 0.00012。各拟合四个 epoch，按本轮验证损失保存最佳权重和对应的 AdamW 状态。正式逐步评测仍为每步 64 次模拟，12 组开局交换先后手，种子 751409、每局 180 回合。

- [AZ08](results/az08.json) 从标准开局自战 512 局，511 局正常结算，得到 72,376 个训练位置。验证集中无未决局。
- [AZ09](results/az09.json) 从标准开局开始 192 局，另从旧版自战中的 192 个不同位置开始。只有后者使用预先给定的棋谱片段。旧版训练数据来自 runs/self13 和 runs/self14，每局从历史长度的 40% 到 85% 之间抽取一个完整回合边界。AZ09 不读取旧局的胜负和后续走法作为监督目标。评测棋谱不参与抽样。
- 续弈保留墙体、棋子和行动方，重新给 120 回合预算。192 局全部完成，贡献 9,375 个位置。标准开局 187 局完成，5 局未决。合计 39,756 个位置。完整记录含 98,865 步历史动作，经验库只含重新搜索的部分。旧版棋谱中的部分位置曾参与初始策略预训练，续弈验证指标不能视为完全未见过这些棋盘的测试。

从项目根目录运行。下载相应预发行包的 model.pt、optimizer.pt、samples.npz 等文件后，按轮次放入 runs-zero 下的对应目录。AZ09 的 starts.json 已随训练包提供，可直接保存为 runs-zero/starts09.json。只有在本地存在旧训练记录且需要重新生成时，才需执行 `python zero/curriculum.py runs-zero/starts09.json`。

```powershell
python zero/iterate.py 8 --games 512 --sims 96 --limit 120 --epochs 4 --lr .00012 --eval-sims 64 --pairs 12 --eval-limit 180 --eval-seed 751409 --lv3
python zero/iterate.py 9 --games 384 --sims 96 --limit 120 --epochs 4 --lr .00012 --eval-sims 64 --pairs 12 --eval-limit 180 --eval-seed 751409 --lv3 --starts runs-zero/starts09.json
python zero/audit.py runs-zero/az08 runs-zero/az09
python zero/holdout.py runs-zero/az09 runs-zero/az07/model.pt runs-zero/az08/model.pt runs-zero/az09/model.pt
```

`zero/holdout.py` 以每局相同权重计算策略交叉熵和期望奖励均方误差，区分标准开局与中盘续弈。期望奖励包含平局和未决成本，与训练日志中的条件胜负损失定义不同。该验证集参与过 AZ09 的检查点选择。

### 固定开局复测

逐步 PUCT 评测的开局种子为 751409。各行按胜、负、平、未决排列。上一轮权重使用与本轮相同的搜索程序。

| 版本 | 原版 LV3 | G14-browser | 上一轮权重 |
| --- | --- | --- | --- |
| [AZ08](results/az08.json) | 12 / 7 / 5 / 0 | 0 / 8 / 3 / 13 | 1 / 1 / 1 / 21 |
| [AZ09](results/az09.json) | 11 / 11 / 2 / 0 | 1 / 5 / 7 / 11 | 2 / 2 / 1 / 19 |

混合模式统一使用种子 846271，束搜索预算 96，LV3 共 24 局，G14-browser 各 12 局。两种回合上限分别从头运行。模型会读取剩余回合数，改变上限也可能改变开局选择。不能把长局测试当成短局未决部分的续弈。未决仍按 −1.5 计算训练收益。

| 版本 | 原版 LV3，180 回合 | G14-browser，180 回合 | G14-browser，360 回合 |
| --- | --- | --- | --- |
| AZ07 | [24 / 0 / 0 / 0](results/az07-hybrid-LV3-846271.json) | [2 / 4 / 0 / 6](results/az07-hybrid-G14-browser-846271.json) | [2 / 6 / 0 / 4](results/az07-hybrid-G14-browser-long.json) |
| AZ08 | [22 / 2 / 0 / 0](results/az08-hybrid-LV3-846271.json) | [1 / 0 / 0 / 11](results/az08-hybrid-G14-browser-846271.json) | [2 / 8 / 1 / 1](results/az08-hybrid-G14-browser-long.json) |
| AZ09 | [24 / 0 / 0 / 0](results/az09-hybrid-LV3-846271.json) | [0 / 1 / 0 / 11](results/az09-hybrid-G14-browser-846271.json) | [4 / 2 / 0 / 6](results/az09-hybrid-G14-browser-long.json) |

[同批验证位置](results/az09-holdout.json)含 18 局标准开局和 20 局中盘续弈。中盘续弈的策略交叉熵从 AZ08 的 1.937 降至 AZ09 的 1.863，期望奖励均方误差从 1.191 升至 1.235。样本较少，训练后对走法和收益的预测变化方向不同。AZ09 的 360 回合测试中 4 个胜局全部来自后手，尚不能判断整体优于 G14。

### AZ09 补充测试

第二批混合模式测试使用种子 2840232，包含标准开局和 11 个此前评测未使用的开局。每个开局交换先后手各下一局，束搜索预算为 96，回合上限为 180。下表合并种子 846271 和 2840232 的结果，按胜、负、平、未决排列。去重时每种开局位置只保留第一次出现的两局。

| 对手 | 第二批 | 两批合计 | 按开局去重 |
| --- | --- | --- | --- |
| 原版 LV3 | [23 / 0 / 0 / 1](results/az09-hybrid-LV3-2840232.json) | 47 / 0 / 0 / 1 | 43 / 0 / 0 / 1 |
| G14-browser | [3 / 2 / 0 / 19](results/az09-hybrid-G14-browser-2840232.json) | 3 / 3 / 0 / 30 | 3 / 3 / 0 / 28 |

从项目根目录执行以下命令可回放棋谱并复核统计。

```powershell
python zero/check_matches.py zero/results/az09.json zero/results/az09-hybrid-LV3-846271.json zero/results/az09-hybrid-LV3-2840232.json
python zero/check_matches.py zero/results/az09.json zero/results/az09-hybrid-G14-browser-846271.json zero/results/az09-hybrid-G14-browser-2840232.json
```
## 从 AZ10 开始的混合模式训练

每轮使用上一轮模型和优化器，另冻结 G14-browser 和前两轮的模型。100 局分为 40 局混合自战、30 局对 G14、20 局对 G14 的中盘续弈、6 局对原版 LV3、4 局对历史模型。训练开局双方各走四步再筑一面墙，固定评测使用标准或纯移动开局。续弈取自本轮对 G14 的前 30 局，在第 90 回合选最近 20 回合筑墙最少的 20 个未结束局面，保留前史并换随机种子，剩余 90 回合。训练和评测均用 180 回合上限。双方的胜、负、平、未决目标保持 +1、−1、−0.1、−1.5。

每一步在 GPU 上用 96 次 PUCT 模拟重新构造策略目标。赢家的目标为 75% 访问分布和 25% 实际动作，其他位置只用访问分布。历史前缀不生成训练目标。模型还回放 AZ08、AZ09 的探索性自战样本，从 AZ11 开始加入上一轮混合对局。每轮保留整局验证集，同一局及其续弈始终在同一侧。

逐步 PUCT 的未决预测头继续学习探索性自战。混合模式另在本轮训练集的回合起点拟合带正则化的逻辑回归，输入包括未决预测头原始输出、剩余回合、墙数、可达格数量及双方距离，参数随 model.pt 保存。验证损失数组第三项在混合验证集上被屏蔽，不能当作预测误差。实际误差见 training.calibration 和评测中的 risk_by_clock。Brier 分数是未决概率与实际未决标签之差的平方均值，越小越好。评测按剩余回合筛选尚在进行的对局，旧、新模型在同一批局面上比较，不能视为两次独立对战。

运行前将各轮的模型、优化器和样本放入 runs-zero/azNN 下，两个 PUCT 回放目录还需 result.json。需要原版 LV3 引擎。以下命令会先训练、复核，再把本轮指标提交到 main 并上传六个检查点附件，核对 SHA-256 后才进入下一轮。仅本地训练时去掉 --publish。

```powershell
python zero/train_league.py 10 --rounds 1 --publish
python zero/test.py
python zero/audit.py runs-zero/az10
```

[AZ10 主评测](results/az10.json)使用种子 2840232。每个对手各 24 局，G14 为 2 胜 9 负 13 未决，LV3 为 23 胜 1 负。在 G14 剩 60 回合的 17 个局面上，AZ09 和 AZ10 的 Brier 分数分别为 0.619 和 0.183。对 LV3 剩 120 回合时，AZ10 预测均值 71.2%，18 局实际均已在上限前结束。这一轮同时高估了对弱对手的未决概率。

补充种子 846271 的 [G14 棋谱](results/az10-hybrid-G14-browser-846271.json)为 0 胜 1 负 11 未决，[LV3 棋谱](results/az10-hybrid-LV3-846271.json)为 24 胜。两批合计对 G14 为 2 胜 10 负 24 未决，对 LV3 为 47 胜 1 负，均含重复开局。

### AZ11 的中后盘搜索与对手信息

从第十一轮开始，训练和正式评测会对当前模型启用加深搜索。剩余 5 至 120 回合时，沿原有三回合搜索选择的应对路线再模拟对方和自己各一回合，扩展部分束宽为 3，得分权重为 28%。这只检查有限的候选路线。回合即将耗尽时，已找到的直接胜局优先，其次优先能立即结算的平局。G14 对手不启用上述选项，固定权重哈希也由独立回放程序检查。

未决概率校准增加一个由训练棋局学习的 LV3 偏置项。仅明确指定原版 LV3 时使用该项，未指定的对手按通用模型处理。校准器不读取评测结果。每轮训练用 6 局 LV3，其中 1 局留给验证，样本量较少。模型训练与评测使用相同的整回合选招程序，参数更新仍以逐步 PUCT 重新搜索的分布为主。

```powershell
python zero/train_league.py 11 --workers 8 --publish
python zero/arena.py runs-zero/az11/model.pt runs-zero/az11-check.json --mode hybrid --extended --opponent G14 --games 12 --seed 451202 --limit 180
python zero/calibration.py runs-zero/az09/model.pt runs-zero/az11/model.pt runs-zero/az11-check.json
```

复测 AZ10 及更早版本时省略 --extended。额外开局种子 451202 在 AZ11 拟合前选定，包含标准开局和 5 组双方起点与 751409、846271、2840232、351003 各前 11 个随机开局均不同的棋局。每组交换先后手。这里的重复检查只看随机开局结束时的两枚棋子位置。

### 在 AZ09 原棋谱上复测未决概率

[复测明细](results/az11-calibration-on-az09.json)使用种子 846271、2840232 的两批固定棋谱。AZ09 和 AZ11 对完全相同的回合起点做前向预测，按剩余时间统计。两批开局有重复，均按实际对局计数。此处使用 FP32，实战推理使用半精度，末位会有少量差异。

| 对手 | 剩余回合 | 仍在进行 | 实际未决率 | AZ09 均值 | AZ11 均值 | AZ09 Brier | AZ11 Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G14 | 120 | 36 | 83.3% | 1.0% | 83.5% | 0.816 | 0.140 |
| G14 | 60 | 34 | 88.2% | 4.0% | 89.9% | 0.823 | 0.103 |
| G14 | 20 | 30 | 100% | 8.9% | 94.1% | 0.849 | 0.004 |
| LV3 | 120 | 39 | 2.6% | 5.6% | 13.4% | 0.044 | 0.038 |

在 G14 的这些局面上，模型显著减少了对未决概率的低估。在 LV3 剩 120 回合的子集上，平均预测仍偏高。以上只衡量历史棋谱上的风险预测，实际对局中选不同走法会改变结局。

### 对固定 G14 的实战

每项为胜 / 负 / 平 / 未决，均从左方看。固定的两批种子按 846271、2840232 顺序，额外测试种子为 451202。保留重复开局时展示实际对局总数，去重时每组位置只取第一次出现的先后手两局。

| 模型 | 固定 12 局 | 固定 24 局 | 额外 12 局 | 三批去重后 44 局 |
| --- | --- | --- | --- | --- |
| AZ09 | [0 / 1 / 0 / 11](results/az09-hybrid-G14-browser-846271.json) | [3 / 2 / 0 / 19](results/az09-hybrid-G14-browser-2840232.json) | [0 / 1 / 1 / 10](results/az09-hybrid-G14-browser-451202.json) | 3 / 4 / 1 / 36 |
| AZ10 | [0 / 1 / 0 / 11](results/az10-hybrid-G14-browser-846271.json) | [2 / 9 / 0 / 13](results/az10-hybrid-G14-browser-2840232.json) | 未测 | 未测 |
| AZ11 | [1 / 0 / 0 / 11](results/az11-hybrid-G14-browser-846271.json) | [0 / 5 / 0 / 19](results/az11-hybrid-G14-browser-2840232.json) | [5 / 0 / 0 / 7](results/az11-hybrid-G14-browser-451202.json) | 5 / 4 / 0 / 35 |

AZ11 在两批固定开局中仍有 30 局未决。额外 12 局的 5 胜中有 4 胜来自后手。考虑到重复开局和大量未决，不能判断 AZ11 已稳定超过 G14。网页仍使用固定 G14。

### 对原版 LV3 的实战

按种子 846271 和 2840232 分别复测 24 局。AZ10 在[第一批](results/az10-hybrid-LV3-846271.json)和[第二批](results/az10-hybrid-LV3-2840232.json)合计 47 胜 1 负，去重后为 43 胜 1 负。AZ11 在[第一批](results/az11-hybrid-LV3-846271.json)和[第二批](results/az11-hybrid-LV3-2840232.json)合计 44 胜 3 负 1 未决，去重后为 40 胜 3 负 1 未决。两轮都维持较高胜率，AZ11 在这组开局的成绩有所回落。

## AZ12 多分支续弈

从 [AZ11](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az11) 的权重和 AdamW 状态继续。固定 G14、历史模型 AZ10、原版 LV3 和自战的基础配比与 AZ11 相同。20 个第 90 回合的训练局面各增加两条路线，共 140 局，包含同源续弈。评测棋谱不参与训练。

同一组的三局保留相同的开局、颜色、剩余时间与随机种子。在第一次能选出三个不同落点或墙体布局的己方回合，分别选择评分前三的整回合走法，之后恢复常规选招。仅筑墙次序不同的走法会被合并。复核程序检查共同棋谱、行动方、分支形成的棋盘、终局和样本标签。同源对局始终在同一侧划分训练和验证集。刻意改走第二、第三选择的 40 局不参与未决概率校准。

本次产生 65,290 个新位置，逐步重新搜索 96 次。常规胜方位置的策略目标保留 75% 访问分布和 25% 实际动作。若同组有其他路线未获胜，获胜路线分岔回合的目标改成 25% 访问分布和 75% 实际动作。训练集内这些位置的策略损失权重为 16，价值和未决奖励保持不变。该规则只是一种小样本探索方法，单次续弈获胜不能证明该走法必胜。

| 第一选择 | 第二选择 | 第三选择 | 组数 |
| --- | --- | --- | ---: |
| 未决 | 未决 | 未决 | 17 |
| 胜 | 胜 | 胜 | 1 |
| 胜 | 未决 | 未决 | 1 |
| 负 | 负 | 负 | 1 |

详细记录见 [AZ12 的 selfplay.fork_comparisons](results/az12.json)。以下命令在仓库根目录运行，依赖 AZ08、AZ09 的经验回放及 AZ10、AZ11 的对应文件。第一条命令启用 GitHub 发布，去掉 --publish 即可只在本地训练。第二条命令补齐相同评测种子下的其他棋谱并统计去重结果，已有棋谱时可用 --phase report 只复核结果。

```powershell
python zero/train_league.py 12 --workers 8 --publish
python zero/supplement.py runs-zero/az12
python zero/audit.py runs-zero/az12
```

### AZ12 对战与未决预测

本轮新增位置中只有 5 个动作触发了额外加权。合并历史回放后，222,948 个位置训练，7,368 个位置验证。四轮拟合中采用第 3 轮参数。所有对战使用 180 回合上限。下表按胜、负、平、未决排列。按开局去重时依次使用 846271、2840232、451202，保留同一开局第一次出现的先后手两局。

| 对 G14 | 种子 846271 | 种子 2840232 | 种子 451202 | 48 局合计 | 去重后 44 局 |
| --- | --- | --- | --- | --- | --- |
| AZ11 | 1 / 0 / 0 / 11 | 0 / 5 / 0 / 19 | 5 / 0 / 0 / 7 | 6 / 5 / 0 / 37 | 5 / 4 / 0 / 35 |
| AZ12 | [0 / 1 / 0 / 11](results/az12-hybrid-G14-browser-846271.json) | [0 / 0 / 0 / 24](results/az12-hybrid-G14-browser-2840232.json) | [3 / 0 / 0 / 9](results/az12-hybrid-G14-browser-451202.json) | 3 / 1 / 0 / 44 | 2 / 1 / 0 / 41 |

[在 AZ11 棋谱上重新估计未决概率](results/az12-calibration-on-az11.json)时，对 G14 剩余 60 回合的 40 局实际未决率为 92.5%，AZ11 和 AZ12 分别预测 89.9% 和 93.2%。对 LV3 剩余 120 回合的 40 局实际未决率为 2.5%，预测由 13.7% 升至 45.3%。本轮对 G14 的未决局增多，对 LV3 的风险估计也出现退步。保留 AZ12 作为实验检查点，网页继续使用 G14。

对原版 LV3 的[第一批](results/az12-hybrid-LV3-846271.json)为 23 胜 1 负，[第二批](results/az12-hybrid-LV3-2840232.json)为 24 胜。两批合计 47 胜 1 负，按开局去重后为 43 胜 1 负。AZ11 在相同的 44 局中取得 40 胜 3 负 1 未决。

## AZ13 奖励对照与超限续弈

冻结 AZ12 权重、G14 和搜索预算。开局种子 603013，每档使用同样的 6 个独立开发开局，交换先后手共 12 局。只改变混合搜索的未决成本，按净胜局优先、未决更少次之、成本较小再次之选择。小样本只用于选择后续训练参数。

| 未决奖励 | 胜 | 负 | 平 | 未决 |
| --- | ---: | ---: | ---: | ---: |
| −0.3 | 2 | 0 | 0 | 10 |
| −0.5 | 1 | 0 | 0 | 11 |
| −1.5 | 0 | 1 | 0 | 11 |

另取 AZ12 种子 2840232 的前 12 局，全部在 180 回合未决。保留棋盘、行动方、全部历史，用新的固定随机种子 602713 续弈至 540 回合。第 240、360 回合是同一次续弈的中途计数。240 回合全部未决，360 回合 3 胜 1 负 8 未决，540 回合 4 胜 3 负 5 未决。四份原始棋谱单独附在 [AZ13 发布包](https://github.com/Aletheiar/BlockadeZero/releases/tag/train-az13)，未参与模型拟合。

AZ13 以 AZ12 生成 36 局新经验，包含对 G14 的 12 局、8 局混合自战、6 局 LV3、2 局历史模型和 8 局中盘续弈。胜负为 ±1，平局 −0.1，未决改为 −0.3。新成本从 GPU 重新搜索、训练标签到推理均生效，旧样本仍按其原始标签识别未决。损失中预测未决概率的权重与对局奖励独立。校准用本轮及上一轮的常规混合棋谱，排除刻意选次优走法的分支和本轮验证局。每个实验阶段使用 96 次逐步模拟，4 轮拟合，沿用 AZ08、AZ09 与上一轮回放和上一轮优化器。每次发布前完整回放样本和评测棋谱，再核对远端附件摘要。

## AZ14 区域分割

[AZ14](results/az14.json) 继承 AZ13 的 −0.3 未决成本。从第 41 回合开始，为每条非强制的混合搜索候选计算分割方案。对双方各自有距离优势的连通区域做多源最大流，距离优势阈值取 3 和双方距离中的较小值。每条未封闭边容量为 1。切断两片区域的最少墙数、分割后面积差和双方抵达切口的距离共同影响排序。偏好己方占大区且更容易接近的方案。该估计没有证明能在对手反击下完成施工。G14 的权重和选招过程保持不变。

单元测试会在已知只有一座桥的棋盘上核对切口和面积，再在规则测试产生的不同棋盘上实际封闭选定边，独立检查双方是否分隔以及面积计算是否一致。AZ13 至 AZ15 每轮用固定种子 846271 对每个对手各测 12 局，作为小规模筛查。每轮的 result.json 附带逐步动作和按剩余回合统计的未决概率误差。
