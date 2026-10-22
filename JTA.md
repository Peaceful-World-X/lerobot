# LeRobot-JTA 源码使用与变更说明

本目录以 LeRobot v0.6.0（基础提交 `30da8e687a6dfc617fcd94afc367ac7071c376ce`）为对象，为模型推理与动作执行子系统增加可选运行证据与配套契约测试。研究目标是检查局部增强能否补足指定条件下的构造、证据和判定能力。原版位于相邻的 `Lerobot` 目录。

本轮保留七项开发目标所对应的原有业务行为。生产代码中的增强用于观测，测试中的参考修复用于比较；两者不能合称为已经修复功能缺陷的新版 LeRobot。本文只说明本次代码交付，不替代论文中的完整案例评价。

2026-10-22 补充修正只涉及测试侧：来源事件缺少必要事实时保持 `UNKNOWN`；设备参数不能作为实际设备放置的通过证据。生产 488 个 Python 文件与 10 月 21 日矩阵版本哈希一致。当前 CPU 套件 148 项通过、6 个双 GPU 项跳过，判据自测 19 项通过；旧 900 条记录重判无变化。当前身份、失败复现及通过日志见 [补充验收](../support/case-lerobot/execution_v060/outputs/jta-evidence-guards-20261022/)，历史 151 项通过及双卡结果仍按原版本引用。

## 1. 启用与关闭

默认不创建会话，源码调用点不采集 JTA 事件。启用时，应在构造或解析 `RolloutConfig` **之前**进入 `JtaSession`，覆盖配置加载、上下文创建及执行阶段，否则早期加载事实不会被补录。

以下片段包装现有 rollout 入口，仍使用原入口的命令行参数和机器人配置；不是新增的 `--jta` 命令行选项：

```python
from lerobot.scripts.lerobot_rollout import main
from lerobot.utils.jta import JtaSession

session = JtaSession(max_events=10000)
try:
    with session:
        main()
finally:
    evidence = session.to_dict()
```

接口见 [`src/lerobot/utils/jta.py`](src/lerobot/utils/jta.py)。每次独立执行使用新会话。事件只保存可序列化的元数据，不复制张量、不追加策略推理，也不在源码调用点写文件。记录器采用有界内存和锁保护，不能描述为无锁实现。`to_dict()` 返回事件及 `attempts`、`dropped`、`errors`、`complete`，调用者可在执行后保存。

线程不会自动继承当前会话。[RTC 的 `start()`](src/lerobot/rollout/inference/rtc.py) 显式取得记录器，在现有工作线程入口通过 `use_recorder(recorder)` 绑定；未启用时仍进入原线程函数。新增工作线程若需要采集证据，也必须显式传递记录器。异常退出时应保留会话快照和执行异常，不能只保存成功路径。

三种状态必须分开：

| 状态 | 含义 | 使用范围 |
|---|---|---|
| 观测关闭 | 原有业务路径，不生成生产侧 JTA 事件 | 原版比较、关闭对照和行为保持检查 |
| 仅启用观测 | 相同业务实现，增加实际发生的运行事实 | 检查来源、调用边界和动作队列证据 |
| 测试内参考修复 | 案例夹具临时施加局部语义修复，使用同一判据 | 解释契约违反；不是生产发布版本 |

## 2. 可测试性需求与实现范围

需求编号与 [LeRobot-JTA 需求规格说明](../../报告/LeRobot-JTA/需求规格说明.tex) 一致。下表是代码对应关系，不将需求声明等同于全部验收完成。

| 需求 | 本轮实现及检查方式 |
|---|---|
| TR-01 条件构造 | 构造字段排列、队列消费、加载来源、后端和设备条件；区分刺激施加、结构偏离与实际输出感染。 |
| TR-02 运行证据 | 分开记录请求、实际传参及可取得的解析事实；记录推理、队列与下发事件，未取得的来源保持未知。 |
| TR-03 语义判别 | 用独立参考检查具体契约，返回 `PASS`、`VIOLATION` 或 `UNKNOWN`；不以形状合法或执行完成代替语义判断。 |
| TR-04 复现与追踪 | 配套运行器绑定源码、测试、条件和证据，缺陷与参考修复使用同一契约，并保留异常和未定状态。 |
| TR-05 观测完整性 | 有界记录器报告溢出和记录失败；事件判据检查必要事件组合及完整性，证据缺失不得默认为通过。 |
| TR-06 行为保持 | 对观测开关进行相同输入的配对检查；完整下发轨迹、输出和异常按案例核对，不扩大为所有运行无干扰。 |

## 3. 七个目标与源码改动

下表中的设计模式是具体机制的对应关系。配置来源记录只是模式 4 的局部实现，不等于完成行为指纹握手；局部动作来源只是模式 2 的部分实现，不等于端到端来源证书。所有目标共同遵守 TR-04 至 TR-06。

| 目标 | 主要源码位置 | 重点需求与断环 | 采用的模式及验证边界 |
|---|---|---|---|
| LF6：状态布局，关联 #4452 | [`inference/sync.py`](src/lerobot/rollout/inference/sync.py)、[`inference/rtc.py`](src/lerobot/rollout/inference/rtc.py)、[`strategies/core.py`](src/lerobot/rollout/strategies/core.py) | TR-01、TR-02、TR-03；字段顺序需要可控输入和动作语义参考，形状检查不足。 | 模式 1 水印替身、7 路径差分、10 部署入口接入。使用真实执行路径、确定性状态替身与记录机器人；等值输入可能掩蔽数值影响，结构偏离与动作感染分开计数。仅覆盖所选局部机制。 |
| LF7：延迟与裁剪，关联 #4454 | [`policies/rtc/action_queue.py`](src/lerobot/policies/rtc/action_queue.py)、[`inference/rtc.py`](src/lerobot/rollout/inference/rtc.py)、[`strategies/core.py`](src/lerobot/rollout/strategies/core.py) | TR-01、TR-02、TR-03；报告延迟与实际消费量需要关联，队列非空不等于裁剪正确。 | 模式 2 局部来源、5 契约判据、7 独立序列对照。真实队列在有限消费条件下运行，并比较完整下发序列；没有覆盖全部并发调度。 |
| LF8：加载 revision，关联 #4161 | [`rollout/configs.py`](src/lerobot/rollout/configs.py)、[`configs/policies.py`](src/lerobot/configs/policies.py)、[`rollout/context.py`](src/lerobot/rollout/context.py)、[`policies/pretrained.py`](src/lerobot/policies/pretrained.py)、[`processor/pipeline.py`](src/lerobot/processor/pipeline.py) | TR-01、TR-02、TR-03；请求版本、下游实际参数和加载结果之间缺少证据。 | 模式 4 配置来源记录。真实配置、权重与处理器加载使用两套微型离线制品及真实归一化计算；Hub 响应由夹具提供，未验证线上下载或 PEFT 路径。 |
| LF9：RTC 兼容性，关联 #4228 | [`rollout/context.py`](src/lerobot/rollout/context.py)、[`inference/rtc.py`](src/lerobot/rollout/inference/rtc.py) | TR-01、TR-02、TR-03；启动前缺少调用契约证据，失败延迟到工作线程。 | 模式 5 边界契约。记录实际方法签名能否绑定 RTC 参数；不支持条件使用真实 ACT 方法签名和真实 RTC 线程。原版已有运行时失败，本增强补充装配阶段的定位依据，不能称为原版完全不报警或已提前在线首报。 |
| LF10：编译配置，关联 #4268 | [`rollout/context.py`](src/lerobot/rollout/context.py) | TR-02、TR-03；请求编译、包装成功、失败回退与引擎标志混淆。 | 模式 4 配置记录与失败状态判据。测试实际调用 `torch.compile`，检验参数冲突和失败标志；参考成功路径执行微型函数。包装成功不表示全部计算图已编译，也不代表 GPU 性能提升。 |
| LF11：本地状态回退，关联 #3715 | [`processor/pipeline.py`](src/lerobot/processor/pipeline.py) | TR-01、TR-02、TR-03；本地状态缺失后远端回退的来源不透明。 | 模式 4 来源记录。使用真实处理器流水线及状态张量，检查本地完整、本地缺失和远端条件，比较真实归一化结果；只替代 Hub 响应，不声称访问了线上仓库。 |
| LF12：反序列化设备，关联 #4042 | [`policies/pretrained.py`](src/lerobot/policies/pretrained.py) | TR-01、TR-02、TR-03；临时加载设备可能与请求语境不一致，最终参数设备不足以说明加载过程。 | 模式 4 的设备语境记录，加双 GPU 测试侧观测。读取真实 safetensors 张量的临时设备；仅有调用参数的生产事件不能证明实际放置，裸 `cuda` 的纯事件判据保持 `UNKNOWN`。 |

加载链中，调用者的意图事件与被调用方的实际参数事件分别记录。例如 `config_load_call` 是 rollout 调用边界，`policy_config_load_call` 才记录配置加载器收到的 revision。请求 revision 不能填充为已经解析出的制品 revision；解析文件路径也不自动证明其远端提交身份。

兼容性诊断同样区分语法与语义。LF9 的 `accepts_rtc_arguments` 只说明方法签名是否接受参数；接受 `**kwargs` 的策略仍可能忽略 RTC 语义，因此 `semantic_support` 保持未知。签名检查失败不应改变原业务异常路径。

LF11 的“不从缺失本地状态静默回退到 Hub”是本轮选定的附加来源契约。v0.6.0 的原加载说明允许回退，后续修复改变了该约定；运行记录证明的是来源转移及其对附加约束的违反，不能直接当作原始需求缺陷。详见 [软件测试报告](../../报告/LeRobot-JTA/软件测试报告.tex)。

### 扩展的必要性约束

生产改动按用途保留，不以新增行数、模块数或测试数衡量成果：

- 直接支持判定的事实：实际加载参数、编译结果及下游标志、裁剪量与消费位置、处理后发送命令。
- 支持定位和完整性核对的事实：装配阶段、字段布局、请求和队列内来源。它们对应 TR-02/TR-05，不计作额外检出增益；尚未贯通的发送来源仍为未知。
- 保证观察可信的设施：显式会话与线程绑定、不可变标量快照、有界缓存及丢失状态。关闭时不采集元数据，开启时不改变待检业务逻辑。
- 2026-10-21 必要性复核删除未被实际判定链使用的 `Verdict`/`ContractResult` 封装及其专属自测，共删 17 行生产设施和 7 行测试。三值语义沿用实际测试判据，不再维护第二套类型表示。精简版重新登记执行，旧结果和修改前两个文件均保留。

这些约束支持“面向目标的局部扩展”，不构成代码量最优证明。新增点须说明删除后会丢失哪项判定、定位或完整性保证；不存在这种作用时不增加。设计模式提炼为版本与来源一致性、接口能力契约、实际生效状态、字段语义映射和消费时序约束；issue 只提供机制实例，不能由编号数量代替方法证据。

## 4. 测试入口与结果解释

新增开发测试位于 [`tests/jta`](tests/jta)，加载与配置案例见 [`loading_cases.py`](tests/jta/loading_cases.py)，执行与队列案例见 [`rtc_cases.py`](tests/jta/rtc_cases.py)。案例入口统一为 `run_case(target_id, condition_id, implementation="bug", observe=True)`；参考修复只在测试作用域内使用。

在本目录使用项目已有 Conda 前缀运行 CPU 开发测试：

```bash
PYTHONPATH=src ../.env/JTA-execution-v060/bin/python -m pytest tests/jta -q
```

实际双 GPU 检查使用微型权重文件，无训练和大模型加载。先确认两个授权设备空闲，再将下面的物理编号替换为实际可用编号；`CUDA_VISIBLE_DEVICES` 内的两张卡对应进程中的逻辑设备 0、1。

```bash
CUDA_VISIBLE_DEVICES=6,7 PYTHONPATH=src ../.env/JTA-execution-v060-cuda/bin/python -m pytest tests/jta/test_loading.py -k real_safetensors_device_placement -q
```

开发测试会检查“缺陷实现违反契约、参考修复满足或明确拒绝、证据不足保持未知”。因此 pytest 全部通过，表示这些检测行为符合断言，不表示缺陷实现已满足功能需求。实际契约的失败入口由配套运行器提供：`contract` 返回 0 表示满足，1 表示发现违反，2 表示执行或信息不足；不通过 `xfail` 隐藏违反。

原生回归沿用已登记的 **317 个不同节点、13 个原生文件**，由互不重合的 CUDA 231 项和 CPU 86 项组成。这是所选原生测试范围，不是全仓测试。旧 CPU 43 项包含于 86 项；同节点重复执行、参考修复运行和新增 JTA 测试均不累加到 317 项。精确范围以登记的节点列表为准，原生通过也不证明七个目标都被原生测试激活。

完整登记、原版对照、矩阵执行及独立复核命令见 [配套执行说明](../support/case-lerobot/execution_v060/jta_delivery/README.md)。登记后的源码身份不可随运行修改，结果写入新目录，不覆盖既有记录。10 月 21 日矩阵位于 [jta-seven-minimal-20261021](../support/case-lerobot/execution_v060/outputs/jta-seven-minimal-20261021/)；本次测试辅助修正使用补充目录中的 `current-protocol.json`，不继续以旧协议验证当前测试文件。精简前记录保留于相邻的 `jta-seven-20261021`。

10月21日登记矩阵包含 50 个不同条件，其中 CPU 46 个、设备条件 4 个。原版 300 格、增强版 600 格已完成，`cross-audit.json` 独立复核通过；300 组原版、增强关闭、增强开启的公共输出一致，三次重复判据稳定。重复次数不增加独立缺陷数。该版本原生回归为 317/317，精简后的新增测试为 151/151；功能修复导致的旧队列预言冲突单独保留。

主增强版本始终为 v0.6.0。相邻 [v0.6.1 复核](../support/case-lerobot/execution_v061/README.md) 只检查隔离原生版本及测试侧契约的可复用性，不表示本源码已升级或迁移到 v0.6.1。

## 5. 证据边界

- 七项目标均为已经接触的开发目标，不能用于声称未见预测或独立盲测。Issue 编号说明机制来源，不表示完整复现该 Issue 的所有环境和影响。
- 相同契约下，强测试侧观测可以独立检出部分乃至全部可判定偏差。应比较各配置实际可取得的证据和实现代价，不预设联合增强检出更多，也不将通用形状检查称为充分的需求测试基线。
- 记录器不执行判定。案例的测试侧判据与生产事件判据分开；后者不能读取未提供的 spy 结果或感染真值。必要事件缺失、容量耗尽或记录失败时，相关结论为 `UNKNOWN`。
- 本轮契约在执行后裁决，事件阶段用于定位事实，不是首报耗时；不能以早期事件推导在线报警已提前。系统临时盘曾耗尽，相关测试失败记录保留；复现时可将 `TMPDIR` 指向空间充足的专用目录。
- `action.dispatched` 表示经过动作处理器后的命令调用 `send_action` 并正常返回，不证明物理动作完成。下发事件的请求/动作块来源仍为 `unresolved`，不得仅按相邻事件顺序拼接为已证实的完整因果链；回合与人工接管来源也未完整覆盖。
- LF12 中真实 safetensors 放置由测试侧直接检查。裸 `cuda` 在所测版本中的行为不能从 `torch.to("cuda")` 的语义类推，也不能从最终模型参数位置倒推。CPU 调用 spy 不是双 GPU 实测。
- 已检查的轨迹一致只支持相应输入和执行条件下的行为保持；开发矩阵运行时间不是观察器边际开销。未由本交付证明实时性、总体零误报、真实策略性能、真机安全或全部设计模式的效果。

下一步应在固定需求、目标和预算下补齐完整配置与代价比较。当前原型提供可执行的证据入口与局部契约，不代替尚未完成的语义证书、优化器设计和跨案例结论。
