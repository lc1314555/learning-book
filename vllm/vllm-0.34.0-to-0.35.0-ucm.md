# vLLM 0.34.0 → 0.35.0 变化与 UCM 适配分析

> 核对日期为 2026-12-14。vLLM 对比两个正式标签。vLLM Ascend 部分为开发主线预评估。本文基于源码静态分析，未运行 GPU 或 NPU 推理测试。

## 1. 版本背景与变化总览

**当前 UCM 的常规和 Lite Connector 路径无法直接使用原生 vLLM 0.35.0。** 两条路径都在选择模型对应的 Connector 前导入 HLA 模块。该模块引用了新版已经删除的类型，所以普通 Full Attention 模型也可能在初始化阶段失败。修复导入后，还要处理缓存组结构、Mamba 状态、Block ID 映射和投机推理哈希。

| 章节 | 主要问题 |
|---|---|
| 第 2 章 · KV Cache | 缓存布局、分配策略和前缀缓存资格分别从哪里读取？ |
| 第 3 章 · KV Connector | 哪些默认值变了？哪些回调需要主动启用？ |
| 第 4 章 · Scheduler | 调度结果传给 Worker 的字段有什么变化？ |
| 第 5 章 · EC Connector | 编码器缓存被驱逐、重置后如何避免误命中？ |
| 第 6 章 · Ascend | 主线如何兼容两套结构？NPU 还需验证什么？ |
| 第 7 至 9 章 · 实施与验收 | 改哪些文件、按什么顺序改、如何证明结果正确？ |

### 本次比较的是哪些版本

| 仓库 | 对比基线 | 范围 |
|---|---|---|
| vLLM | [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)（`62d4bc3c`）→ [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（`4cc0dd4c`） | [正式标签差异](https://github.com/vllm-project/vllm/compare/v0.34.0...v0.35.0) |
| vLLM Ascend | 本地 `origin/releases/v0.34.0` 与主线的共同祖先 `c8602a87` → [主线快照](https://github.com/vllm-project/vllm-ascend/tree/95a30ef09df6193e3cc301751151a22f527f7b21) `95a30ef09` | 上游只查到 `v0.34.0rc1` 和 0.34 发布分支，未查到 0.35 正式标签或发布分支。主线部分改动可能已回合到 0.34 |
| UCM | [0.11.0，提交 349e2a23](../../lc-codebase/unified-cache-management/version.ini) | 本地 version.ini 声明 vLLM 和 Ascend 均支持 0.30.0、0.32.0、0.34.0，尚未列入 0.35.0 |

本文 UCM 源码链接按本机 `learning-book` 与 `lc-codebase` 同级的目录结构编写，行号对应上述快照。本机 UCM HEAD 已更新到 `bcdea130`，行号可能漂移。复核时可用 `git -C unified-cache-management show 349e2a23:ucm/integration/vllm/hma_connector.py` 查看原文。

| Git 差异范围 | 文件数 | 新增行 | 删除行 |
|---|---:|---:|---:|
| vLLM 全仓库 | 5,217 | 520,479 | 111,354 |
| vLLM 的 `vllm/` | 2,559 | 236,606 | 57,771 |
| Ascend 分叉点至主线的 `vllm_ascend/` | 530 | 50,261 | 13,254 |

vLLM 0.35 还涉及模型增删、Attention 与 MoE 内核、量化、权重传输、启动性能、服务端 API 和可观测性。部署时注意 Mamba1 模型及 `--mamba-cache-mode`、`--disable-cascade-attn` 等参数已移除。PD 分离方面，NIXL 扩展了流水线并行 Prefill 拉取能力，Mooncake 改进了故障检测及传输引擎共享。完整清单见 [0.35 发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)。

### 先看变化最大的四行代码

下表按 UCM 要做的事情对照。每一行右侧的表达式都有适用条件，尤其是窗口参数只能从对应的窗口管理器读取。

| UCM 要回答的问题 | v0.34.0 | v0.35.0 | 旧代码继续运行的结果 |
|---|---|---|---|
| 这一层的缓存长什么样？ | 先取 `group.kv_cache_spec`，有包装时再按层展开 | `group.kv_cache_specs[layer_name]` | 单数属性不存在，直接报错 |
| 这一组是否允许前缀缓存？ | `group.kv_cache_spec.prefix_cacheable` | `group.prefix_cacheable`，内部调用管理器 | 若继续在每层 Spec 上用 `getattr(..., True)`，可能把临时组当成持久组 |
| 滑动窗口有多长？ | `SlidingWindowSpec.sliding_window` | `SlidingWindowManager.Params.sliding_window` | 在新 Spec 上读旧字段会得到默认值 `None`，可能误入非窗口路径 |
| Mamba 需要预留几个投机块？ | `MambaSpec.num_speculative_blocks` | `group.manager_config.params.num_speculative_blocks`，参数类型为 `MambaManager.Params` | 直接读旧字段会报错，回退到 0 则可能低估预留块数 |

| 优先级 | UCM 影响 | 判断依据 |
|---|---|---|
| P0 | HLA 导入、HMA/HLA 缓存组解析、Mamba 字段访问 | 已确认上游删除类型或字段，执行相关代码就会失败 |
| P0 | 传输组下标和原始 Group ID 对应关系 | 正确性风险，须逐个回调核实是否已过滤 |
| P1 | Lookahead Hash、最终缓存容量、调度器 Patch | 默认行为或生命周期发生变化，需回归 |
| P1 | Ascend 特殊布局、LayerWise 时序、并行分片 | 主线预评估，须在 NPU 上验证 |
| P2 | 异步轮询、Encoder Cache 新能力 | 可分阶段启用，新增接口本身不要求全部重写 |

## 2. vLLM KV Cache 管理机制变化

对照 [0.34 kv_cache_interface.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py) 和 [0.35 kv_cache_interface.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py)。该文件新增 269 行、删除 990 行。迁移重点是分别读取每层的物理布局和整组的 Block 分配策略。

### 2.1 KVCacheSpec 类型变化与 UCM 导入失败

对照 [0.34 类型定义](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L559-L1047)、[0.35 类型定义](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L457-L560) 和 [0.35 管理器](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L879-L1102)。

| 0.34 的类型或判断方式 | 0.35 具体变化 | 对 UCM 的含义 |
|---|---|---|
| `FullAttentionSpec` 表示全注意力规格 | 该类从原模块删除。全注意力分配策略由 `FullAttentionManager` 等管理器表达 | HLA 依靠 `isinstance(spec, FullAttentionSpec)` 检测混合布局的地方要改为结合管理器判断 |
| `MLAAttentionSpec(FullAttentionSpec)` | 继承关系改为 `MLAAttentionSpec(AttentionSpec)` | MLA 物理布局仍可识别，但不能再通过旧父类顺带识别分配策略 |
| `SlidingWindowSpec`、`SlidingWindowMLASpec` | 两个类从原模块删除，窗口参数由窗口管理器持有 | 先确认组采用的管理器，再取窗口参数。不能把缺少旧字段解释为全注意力 |
| `CircularBufferSpec` | 旧类从原模块删除 | HLA/HMA 通过类名识别临时环形状态的逻辑需要复核 |
| `UniformTypeKVCacheSpecs` | 包装类删除，组直接保存每层 Spec 字典 | 原先只在包装类型内执行的逐层遍历，变成新组的常规访问方式 |
| `KVCacheGroupSpec.layer_names` 与单个 Spec | 新 `KVCacheGroup` 仍提供 `layer_names` 属性，同时提供每层规格和管理器 | 遍历层名的代码可以保留，读取组规格的代码需要改 |

#### 为什么普通模型也会受到 HLA 导入失败的影响

假设模型只有 Full Attention，配置使用普通 UCM Connector。可能会有两个疑问，为什么这个模型要改 HLA，为什么改完 import 仍然起不来？沿着初始化顺序看，答案就很清楚。

```text
创建 UCM Connector
  ├─ Lite 路径 ────────┐
  ├─ 耗时监控路径 → 单独初始化监控 Connector 并返回
  └─ 常规路径 ────────┤
                      ↓
              导入 HLA、HMA 模块         ← 第一处，旧类型导入失败
                      ↓
              读取各缓存组，判断模型布局   ← 第二处，旧 group 属性失效
                      ↓
              选择普通、FAWA 或 HLA 实现
                      ↓
              注册缓存并处理请求         ← 第三处，验证哈希和组映射
```

[hla_connector.py 第 23 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L23) 从 `vllm.v1.kv_cache_interface` 导入 `FullAttentionSpec` 和 `UniformTypeKVCacheSpecs`。新版该模块不再提供这两个名称，也移除了 `SlidingWindowSpec`。原生环境预计首先报 `ImportError`。

- [常规路径第 4290 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4290) 先导入 HLA 和 HMA，再调用 `can_handle_kv_cache_config()` 决定走哪条路径。
- [Lite 路径第 4253 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4253) 同样在分派前导入这些模块。
- 耗时监控分支在常规导入之前返回，不能用该分支启动成功证明普通 Connector 已兼容。

把 [UCM 分派入口](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4290) 的常规路径简化后，执行顺序如下。

```python
# 第一步，Python 必须先执行 hla_connector.py 的模块顶层代码
from ucm.integration.vllm.hla_connector import (
    UCMHybridLinearAttentionConnector,
    UCMHybridLinearAttentionLayerWiseConnector,
    uses_packed_hla_layout,
)
from ucm.integration.vllm.hma_connector import UCMFAWAConnector

# 第二步，走到这里才开始判断模型布局
is_fawa = UCMFAWAConnector.can_handle_kv_cache_config(kv_cache_config)
```

第一步会触发 HLA 模块里的这段导入。

```python
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,         # 0.35 已删除
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,   # 0.35 已删除
)
```

因此即使模型没有 Mamba 层，Python 也得先解析这两个名字。单独把 HLA 改成延迟导入，可能让部分模型绕过这次报错，却没有解决布局判断本身的旧依赖。首个验收点应同时覆盖模块导入、普通路径和 Lite 路径实例化。

### 2.2 KVCacheGroup 从单个规格改为逐层字典

先看同一组两层 Attention 在两个版本中分别怎样表示。以下是字段关系示意，省略了与本例无关的字段。

```text
0.34  KVCacheConfig.kv_cache_groups[0]
      └─ KVCacheGroupSpec
         ├─ layer_names = ["layer_0", "layer_1"]
         └─ kv_cache_spec
            ├─ 情况 A：一个合并后的 Spec
            └─ 情况 B：UniformTypeKVCacheSpecs
                       └─ kv_cache_specs = {层名 → 每层 Spec}

0.35  KVCacheConfig.kv_cache_groups[0]
      └─ KVCacheGroup
         ├─ kv_cache_specs
         │  ├─ "layer_0" → 该层 Spec
         │  └─ "layer_1" → 该层 Spec
         ├─ block_size
         └─ manager_config
            ├─ manager_cls → 哪种管理器分配、回收 Block
            └─ params      → 该管理器的参数
```

| 关注点 | 0.34 | 0.35 |
|---|---|---|
| 缓存组 | `KVCacheGroupSpec` | `KVCacheGroup` |
| 层规格 | `group.kv_cache_spec`，可能包装多层 | `group.kv_cache_specs`，以层名为键的字典 |
| Block 大小 | 从旧 Spec 提取 | 组块表使用 `group.block_size` |
| 分配行为 | 依赖具体 Spec 类型推断 | `group.manager_config.manager_cls` 和 `params` |
| 布局与分片 | 依赖旧 Spec 字段 | 逐层 Spec、[KVCacheLayout](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_layout.py)、`dcp_sharded`、`host_resident` |

将单数属性改成复数后，返回值是字典。直接取首层可能丢失同组不同层的布局差异。将 `FullAttentionSpec` 别名设为 `AttentionSpec` 也无法区分不同分配策略。

以 HMA 第 89 行为例，原有代码先拿组级 Spec，再尝试从内部取第一层。

```python
group = kv_cache_config.kv_cache_groups[group_id]
spec = group.kv_cache_spec
nested = getattr(spec, "kv_cache_specs", None)
spec = next(iter(nested.values())) if nested else spec
```

在 0.35 中，第二行就可能抛出 `AttributeError`，第三行的 `getattr` 无法兜底。若目的是读取每一层的布局，可以按下面的方式访问新结构。

```python
group = kv_cache_config.kv_cache_groups[group_id]
for layer_name, spec in group.kv_cache_specs.items():
    # 逐层读取布局。只有验证相关字段相同后，才能共用组级描述。
    inspect_layout(layer_name, spec)  # 示意函数

# 若目的是判断分配策略，则查看管理器
manager_cls = group.manager_config.manager_cls
params = group.manager_config.params
```

### 2.3 ManagerConfig 将分配策略与层布局分开

旧代码习惯从一个对象回答两个问题。**这层 KV 在内存中怎样存？这组 Block 在请求推进时怎样分配和保留？** 在 0.35 中，前一个问题要查每层的 Spec 和布局，后一个问题要查管理器及其参数。两层即使具有相同的数据类型和 Head Size，也不能据此断定它们采用相同的窗口保留策略。

这里的管理器和 Spec 承担不同职责。不能把 `isinstance(spec, FullAttentionSpec)` 机械替换成 `isinstance(spec, FullAttentionManager)`。管理器类来自 `group.manager_config.manager_cls`，层规格来自 `group.kv_cache_specs`。

以两个形状相同的 Attention 层为例。一个层需要保留整个前缀，另一个层只需要最近的窗口。只检查 `dtype` 和 `head_size` 无法区分两者。UCM 应把原先从同一个 Spec 读取的信息分成三类。

| UCM 操作 | 0.35 读取位置 | 使用原则 |
|---|---|---|
| 为每层注册内存 | `group.kv_cache_specs[layer_name]` | 逐层核对布局，避免用样本层替代整组 |
| 判断如何分配、保留和释放块 | `group.manager_config.manager_cls` 与 `params` | 先识别管理器，再读取该类型的参数 |
| 判断是否要存入前缀缓存 | `group.prefix_cacheable` 和 `cfg.prefix_cacheable_group_ids` | 优先使用上游已经计算好的判断结果 |

### 2.4 前缀缓存：筛选入口保留，资格判断从 Spec 移到组管理器

下面是两个正式标签中 `KVCacheConfig.prefix_cacheable_group_ids` 的关键差异。对照 [0.34 第 1617 行](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1617-L1623) 和 [0.35 第 896 行](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L896-L902)。

```diff
     for group_id in self.transfer_group_ids
-    if self.kv_cache_groups[group_id].kv_cache_spec.prefix_cacheable
+    if self.kv_cache_groups[group_id].prefix_cacheable
```

[新版组属性](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L747-L762) 会将判断交给管理器。

```python
@property
def prefix_cacheable(self) -> bool:
    return self.manager_cls.prefix_cacheable(self.manager_config)
```

**哪些没变？** `enable_kv_transfer`、`transfer_group_ids`、`prefix_cacheable_group_ids`、`transfer_groups`、`transfer_group_index_by_layer`、`select_transfer_block_ids()` 在 [0.34 已存在](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1540-L1660)。第 2.7 节的组号错位是既有风险，不能归因于 0.35 新增过滤操作。

**UCM 风险在默认值。** `hla_connector.py:184` 和 `hma_connector.py:742` 读取 `getattr(spec, "prefix_cacheable", True)`。如果仅修复字典遍历，旧代码仍可能在新 Spec 缺少属性时返回 True，完全绕开上游管理器。判断外部哈希存储资格时先看 `cfg.prefix_cacheable_group_ids`，再保留 UCM 对特殊临时状态的额外排除规则。

### 2.5 滑动窗口：窗口长度、保留长度与命中后重算是三个问题

[SlidingWindowManager.Params](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L1072-L1106) 提供 `sliding_window`、`extra_retained_tokens`、`bounded_replay`、`rebuilt_by_replay`。额外保留的 Token 用于延迟释放，不能直接算进 Attention 的可见窗口。

以窗口为 128 的组为例，按 0.35 管理器的两个方法计算如下。这里假设该组允许外部传输。

| bounded_replay | rebuilt_by_replay | group.prefix_cacheable | group.prefix_replay_tokens | 命中后如何处理 |
|---|---|---|---:|---|
| False | False | True | 0 | 该组可参与前缀缓存 |
| True | False | False | 128 | 该组要求重算末尾窗口 |
| False | True | False | 0 | 借其他组的重算恢复，本组不额外提出重算长度 |

**第三行尤其容易误判。** 重算长度为 0 也可能代表由其他组重建。UCM 的 `hma_connector.py:742–758` 只接受特定瞬态组，并检查旧的 `sliding_window`、`prefix_cacheable` 和 `prefix_replay_tokens`。迁移时要分别测试三行，不能只看窗口是否存在。

### 2.6 Mamba：一个旧模式字段被移除，三个参数换了归属

对照 [0.34 MambaSpec](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1121-L1135)、[0.35 MambaSpec](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L551-L563) 与 [0.35 MambaManager.Params](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L1852-L1898)。

| 0.34 从 MambaSpec 读取 | 0.35 在哪里查 | 变化性质 |
|---|---|---|
| `mamba_cache_mode == "align"` | 确认是 Mamba 管理器后，结合 `params.enable_prefix_caching`、状态角色与 checkpoint 规则判断 | 字符串模式移除，没有一对一等价字段 |
| `num_speculative_blocks` | `params.num_speculative_blocks` | 同名迁移 |
| `num_prefill_checkpoint_blocks` | `params.num_prefill_checkpoint_blocks` | 同名迁移 |
| `prefill_checkpoint_alignment` | `params.prefill_checkpoint_alignment` | 同名迁移 |

这里的 `params` 指 `group.manager_config.params`。UCM 直接依赖的是第一行。其余三行说明上游把参数放到了哪里，并不表示 UCM 已经直接引用了所有字段。

[上游 #63830](https://github.com/vllm-project/vllm/pull/63830) 同时移除了启动参数 `--mamba-cache-mode`。部署脚本也要检查。

[HLA 第 166 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L166) 通过 `spec.mamba_cache_mode == "align"` 判断状态组。[公共 Patch 第 125 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/patch/common/kv_cache_get_free_block.py#L125) 也读取旧字段，需要确认新版本是否加载该补丁。

**为什么这会影响命中后的输出？** 看一下原有判断的最后一行。

```python
return isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align"
```

Python 会先计算左侧条件。纯 Attention 测试不会访问右侧字段，所以普通模型跑通也不能覆盖这个问题。换成真正的 `MambaSpec` 后，左侧为真，才会读取已经删除的字段。

假设某个前缀在 Attention 组中有足够的 KV，但状态组只保留了较早的有效 checkpoint。恢复时必须确认该状态对应哪一个 Token 位置。如果直接沿用较长的 Attention 命中长度，却从更早的状态继续计算，中间的 Token 就可能没有参与状态更新。这个场景用于说明测试目标，并非已复现的错误。

```text
请求 Token       1 ────────── 64 ────────── 96
Attention KV     [          已缓存到 96       ]
状态 checkpoint              ↑ 仅确认位置 64 有可恢复状态
验收重点                      └─ 确认 65 至 96 的状态如何补齐
```

迁移时参照 [MambaManager](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py)，结合管理器、前缀缓存开关和实际 checkpoint 规则判断。保留 PLE、compressed、raw_key 等特殊角色的处理。不要给缺失字段统一补上 `"align"`，否则可能误用状态哈希或错误处理空块。测试时重点核对状态保存点、恢复位置和实际命中长度。

### 2.7 区分原始组、可传输组与可做前缀缓存的组

两个版本均提供 `transfer_group_ids`、`transfer_groups`、`prefix_cacheable_group_ids`、`prefix_cacheable_groups`、`transfer_group_index_by_layer` 和 `select_transfer_block_ids()`。

假设原始组为 0、1、2，组 1 是无需外部传输的临时缓存。若回调已过滤，传入的两组 Block ID 对应原始组 0、2。直接用 `enumerate()` 得到的 0、1 索引全部组，会把原始组 2 的数据写到组 1。此例说明潜在风险，尚未在真实请求中复现。

把上面的例子换成具体 Block ID，就能看出哪一步丢失了组号。

| 原始 Group ID | Block ID 列表 | 参与外部传输 | 在传输结果中的下标 |
|---:|---|---|---:|
| 0 | `[10, 11]` | 是 | 0 |
| 1 | `[20]` | 否 | — |
| 2 | `[30, 31]` | 是 | 1 |

```python
# 示例前提：cfg.transfer_group_ids == (0, 2)
all_blocks = ([10, 11], [20], [30, 31])
selected = cfg.select_transfer_block_ids(all_blocks)
# selected == ([10, 11], [30, 31])

# 错误示例：下标 1 被当成原始组 1
for gid, ids in enumerate(selected):
    group = cfg.kv_cache_groups[gid]

# 正确示例：保留原始组号，第二轮拿到的是组 2
for gid, ids in zip(cfg.transfer_group_ids, selected, strict=True):
    group = cfg.kv_cache_groups[gid]
```

[上游实现第 886 至 937 行](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L886-L937) 还说明了三个容易混淆的细节。

1. `transfer_group_ids` 按 `enable_kv_transfer` 从全部组筛选。再按 `prefix_cacheable` 筛一次，才得到可按哈希存储的组。外部传输和前缀缓存的范围可能不同。
2. `transfer_group_index_by_layer` 给出的是传输下标。在上例中，组 2 的层会映射到 1。
3. `select_transfer_block_ids()` 要求输入长度等于全部组数。把上例的两组结果再次传入会触发 `ValueError`。[NIXL 的调用示例](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py#L292-L302) 还会先处理没有块的空输入。不能据此假定所有 UCM 回调都收到了筛选后的结果。

逐个核对分配、加载、保存、结束回调的入参。全量输入只筛选一次，已筛选输入按传输组顺序映射回原始 ID。保留原始组 ID、传输下标、前缀缓存资格、层名、Block Size 的对应关系。用非连续组 ID 做单测，并验证重载后的输出 Token。

## 3. vLLM KV Connector 接口变化

### 3.1 新增接口与默认行为

对照 [0.34 基类](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py) 与 [0.35 基类](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)。`SupportsHMA`、`KVConnectorMetadata` 和 `get_finished()` 仍保留。

| 接口 | 变化 | UCM 建议 |
|---|---|---|
| `supports_lookahead_block_hashes` | 默认 False → True | 明确声明已验证的能力，核对投机解码哈希 |
| `on_kv_cache_ready()` | 新增，允许延后完成注册 | 对照最终容量检查 Store 注册 |
| `supports_transfer_polling` | 新增，默认 False | 初期关闭，单独做性能测试 |
| `only_restores_canonical_kv` | 新增，默认 False | 检查持久化数据能否完整恢复必要状态 |
| `requests_sliding_window_replay` | 新增，默认 False | 核对 SWA 恢复是否需要重放 |

### 3.2 Lookahead Hash 为什么需要单独回归

```diff
 def supports_lookahead_block_hashes(...):
-    return False  # 0.34 基类默认值
+    return True   # 0.35 基类默认值
```

如果 Connector 直接继承基类默认实现，升级依赖就会改变它对上游声明的能力。测试时可构造一个刚好跨越 Block 边界的请求。假设每块 16 个 Token，已有 15 个确认 Token，下一轮提出候选 A、B、C。若 A 被拒绝且最终提交的是 X，则第一个完整块应与直接生成 X 的基准请求一致。再次请求包含 A 的前缀时，不能误取包含 X 的块。

[request_hasher.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/request_hasher.py) 有独立的 Hash 生成逻辑。对 MTP、EAGLE 分别比较候选 Token 接受和拒绝后的哈希边界、已提交 Token 数、实际命中长度和多模态额外键。首轮可显式保持旧能力声明，验证正确性和投机接受率后再决定是否开启。

### 3.3 最终容量与内存注册

0.34 在 CUDA 和 ROCm 上默认启用可扩展 KV Cache。0.35 增加缓存最终定容后的回调。常见顺序为分配缓存、调用 `register_kv_caches()`、预热与图捕获、最终定容、调用 `on_kv_cache_ready()`、开始服务。Elastic EP 延迟预热场景顺序可能不同。

```text
register_kv_caches()     UCM 初次拿到各层缓存
        ↓
预热、图捕获               上游确定可用于 KV 的容量
        ↓
on_kv_cache_ready()      对照最终容量核对注册信息
        ↓
正式处理请求               读写最终可用的 Block
```

例如，若初次注册覆盖 1,000 个 Block，最终可用 1,200 个，即便首地址没有变化，也要确认最后 200 个块是否落在已注册范围内。只检查首地址或只跑短请求，都可能漏掉这个边界。这个数字示例不代表 UCM 已发生越界。

记录初次注册与最终定容时的地址、字节长度、Block 数和逐层范围。若发生变化，再决定是否延迟或更新 Store 和 RDMA 注册。回调必须在有限时间内返回，避免阻塞引擎启动。

### 3.4 异步传输轮询

[上游 #69701](https://github.com/vllm-project/vllm/pull/69701) 允许模型执行线程在 Step 之间高频查询传输结果。开启前核对 [普通 Connector](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L3251)、[HMA](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L3062)、[HLA](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L3797) 的完成上报路径。

```text
时间                  t0        t1        t2        t3
模型执行              Step N                         下一检查点
异步 IO               发起 ───── 完成
只在步骤边界检查                                      发现完成
允许步骤间轮询                   完成 ──── 发现完成
```

轮询有机会缩短从 IO 完成到调度器获知完成之间的等待。实际读盘或网络传输耗时不因此缩短。基类说明允许在模型执行线程上频繁调用 `get_transfer_results()` 和 `get_block_ids_with_load_errors()`，发现结果后再构造 Worker Metadata。因此只检查 `get_finished()` 的正常请求路径还不够。

验证空请求集合、重复轮询不重复上报、加载失败只报告一次、Worker Metadata 增量返回和线程非阻塞。测量传输完成至重新调度的等待时间、TTFT 和 CPU 占用，再判断收益。

### 3.5 滑窗重算与完整块恢复声明

两个新增的能力声明容易被误解。根据 [0.35 基类说明](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L244-L265)：

- `only_restores_canonical_kv` 要求每次加载的都是相同布局下由 vLLM 原生写入的完整块。后端可能据此假设未写槽位没有外来字节。若 UCM 存在格式转换、局部块恢复等情况，应先证明满足这一保证。
- `requests_sliding_window_replay` 适用于支持有限窗口重算的模型。命中后通过重算最后一个窗口重建滑窗状态，Connector 可以只保存可做前缀缓存的压缩 KV。是否可用取决于模型和 UCM 实际保存了哪些组。

第 2.5 节说明管理器如何决定哪些组可缓存。本节的 `requests_sliding_window_replay` 则是 Connector 向支持此功能的模型提出重算请求的入口。两者分别描述配置结果和能力声明。

### 3.6 同步加载失败时，0.35 多允许一种恢复方式

[0.34 build_connector_meta](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L611-L626) 与 [0.35 对应说明](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py#L658-L672) 的方法签名不变，文档中的失败处理约定变了。

| 场景 | 0.34 | 0.35 |
|---|---|---|
| 同步 READ Connector 确定本步会完整覆盖某些 Attention 块 | 允许从 `new_block_ids_to_zero` 移除这些块 | 保留这一条件 |
| 上述加载失败 | 要求本步失败 | 可继续让本步失败，也可在下一步把移除的块重新加入清零列表，必须早于重算或复用 |

这条约定只适用于实际跳过清零的同步加载路径。先确认 UCM 有没有移除待清零块，再决定是否需要补偿。不能把它理解为所有加载错误都允许直接忽略。

## 4. vLLM Scheduler 变化

### 4.1 SchedulerOutput 字段对照

对照 [0.34 调度输出](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/output.py) 和 [0.35 调度输出](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py)。

| 0.34 | 0.35 | UCM 排查重点 |
|---|---|---|
| `scheduled_encoder_input_stats`，类型为 `ScheduledEncoderInputStats` | `iteration_details`，类型为 `IterationDetails` | 统计范围扩展到 Prefill、Decode 和 Encoder，旧统计对象不能直接沿用 |
| `num_invalid_spec_tokens` | 从此结构移除 | 检查依赖旧字段的投机推理统计 |
| 无对应字段 | `has_structured_output_spec_decode` | 标记结构化输出投机解码，不等同于无效 Token 数 |
| 无对应字段 | `has_pending_kv_transfers` | 向 Worker 提示仍有异步传输 |
| 无对应字段 | `encoder_cache_events`、`encoder_cache_epoch` | 传递编码器缓存事件及其代次 |

### 4.2 调度状态如何影响 Worker

**KV 传输。** Scheduler 通过 `has_pending_kv_transfers` 表达本轮是否存在未完成的异步收发。第 3.4 节的 `supports_transfer_polling` 表达 Connector 是否支持步骤间轮询。前者是运行状态，后者是能力声明，单独设置其中一个不能证明轮询已经生效。

**编码器缓存。** 即使某一步没有调度 Token，也可能释放编码器缓存。上游要求在处理该步 Worker 输出后发布相应事件。测试必须覆盖“本步没有 Token，但有缓存释放事件”的情况。

### 4.3 UCM Patch 的检查范围

检查 [补丁选择逻辑](../../lc-codebase/unified-cache-management/ucm/integration/vllm/patch/apply_patch.py)、[耗时监控 Connector](../../lc-codebase/unified-cache-management/ucm/integration/vllm/inference_duration_monitor_connector.py) 和指标补丁。旧版本 Patch 文件中出现旧字段并不代表新版会执行，需核对实际加载路径。

部分数据类采用 `slots=True`。例如，若旧补丁直接执行 `scheduler_output.ucm_custom_data = data`，目标对象没有对应槽位也没有实例字典时，赋值就会失败。这里是排查示例，并未确认当前 UCM 存在这行代码。

## 5. vLLM EC Connector 变化

### 5.1 新增接口及默认行为

[0.34 EC 基类](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/ec_transfer/ec_connector/base.py) 与 [0.35 EC 基类](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/ec_transfer/ec_connector/base.py) 的变化集中在编码器缓存的状态管理。以下五个新增接口都有默认实现。

| 0.35 新接口 | 调用目的 | 基类默认行为 |
|---|---|---|
| `on_new_request()` | 新请求入队后通知 Connector | 不处理 |
| `bind_encoder_cache_query()` | 提供只读查询，获取每项输入已缓存的 embedding 数量 | 不保存查询 |
| `requires_encoder_cache_readmission()` | Runner 原先命中的条目被驱逐后，判断是否需要重新检查准入 | 返回 False |
| `reset()` | 本地缓存清空后，使 Connector 记录的驻留状态失效 | 不处理 |
| `take_events()` | 取出上次调用以来收集的事件 | 返回空集合 |

### 5.2 从命中到驱逐、重置的状态变化

假设图片 A 已经编码，Connector 记录 A 驻留在本地。请求再次引用 A 时，如果 Runner 在实际使用前驱逐了 A，就要判断是否重新检查准入。若整个编码器缓存被清空，Scheduler 和 Worker 两侧记录的本地驻留状态都要同步失效。清除本地驻留标记并不意味着要删除外部存储中仍然有效的副本。

### 5.3 对 UCM EC Connector 的影响

结合 [UCM EC Connector](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_ec_connector.py)、[Worker](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ec/worker.py) 和 [指标](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ec/metrics.py)，验证多图请求、缓存复用与失效、重新入队、异步完成和事件统计。

可用同一张图片发起两次请求，记录首次编码、第二次复用和命中事件。随后清空缓存并重新提交，确认旧事件不会让已失效的图片被当成命中。再用两张图片构造部分命中，检查重新入队是否重复加载了已完成的图片。

## 6. Ascend 主线预评估

### 6.1 Ascend 已有兼容层，为什么 UCM 还需要改

[Ascend 的 kv_cache_compat.py](https://github.com/vllm-project/vllm-ascend/blob/95a30ef09df6193e3cc301751151a22f527f7b21/vllm_ascend/core/kv_cache_compat.py) 为旧 Spec 提供兼容类型与转换逻辑。UCM 可以参考其设计，通用 Connector 应保持 GPU 环境可以独立加载。Ascend 自有兼容类不会自动修复 UCM 从原生 vLLM 模块导入旧名称的问题。

例如，Ascend 可以在自己的 `vllm_ascend.core.kv_cache_compat` 中定义 `FullAttentionSpec`，而 UCM 的导入语句仍然向 `vllm.v1.kv_cache_interface` 查找同名对象。两个模块的命名空间不同。即便引入同名类，也还要确认原生 vLLM 实际创建的对象能否通过 UCM 的 `isinstance` 判断。

### 6.2 Ascend 已经怎样处理组结构变化

对照 [分叉点的 worker/utils.py](https://github.com/vllm-project/vllm-ascend/blob/c8602a87fd758ee96838ad96307bf139fc6dc74d/vllm_ascend/worker/utils.py) 与 [主线第 318 至 330 行](https://github.com/vllm-project/vllm-ascend/blob/95a30ef09df6193e3cc301751151a22f527f7b21/vllm_ascend/worker/utils.py#L318-L330)。主线在计算 Kernel Block Size 时，对 0.34 做了明确分支。下面节选访问方式，省略 EncoderOnly 的跳过逻辑。

```python
if vllm_version_is("0.34.0"):
    spec = group.kv_cache_spec
    if isinstance(spec, UniformTypeKVCacheSpecs):
        spec = next(iter(spec.kv_cache_specs.values()))
    manager_block_size = group.kv_cache_spec.block_size
else:
    spec = next(iter(group.kv_cache_specs.values()), None)
    manager_block_size = group.block_size
```

这里同时改了两处。取样层从旧包装对象转到组级字典，块表的 Block Size 则从旧 Spec 移到 Group。该调用点只需要样本层，UCM 逐层注册内存时仍须读取每层的真实布局。分支里的 `else` 是这个主线快照的实现，不能据此推断所有非 0.34 版本都使用新结构。

### 6.3 主线提交与验证重点

| 主线改动 | UCM 验证重点 |
|---|---|
| [#25285 共享布局注册](https://github.com/vllm-project/vllm-ascend/pull/25285)、[#25503 Prefill 命中边界](https://github.com/vllm-project/vllm-ascend/pull/25503) | 地址、注册长度、本地命中与外部命中是否重复计算 |
| [#24508 逐层写入分配](https://github.com/vllm-project/vllm-ascend/pull/24508)、[#25311 MLA 叠加 PCP 与 DCP](https://github.com/vllm-project/vllm-ascend/pull/25311) | 副本去重、写入 Rank、分片和 Block Size |
| [#25022 PP 层范围](https://github.com/vllm-project/vllm-ascend/pull/25022)、[#25870 PCPManager 与 Slot 类型](https://github.com/vllm-project/vllm-ascend/pull/25870) | 全局层号、本地层号、Slot 数据类型 |
| [#25614 QFA INT8 传输窗口](https://github.com/vllm-project/vllm-ascend/pull/25614) | Attention 前加载完成，计算后保存，跨 Stream 同步 |
| [#21643 Encoder Cache 分层卸载](https://github.com/vllm-project/vllm-ascend/pull/21643)、[#25842 设备与 HDK 条件](https://github.com/vllm-project/vllm-ascend/pull/25842) | 设备差异、延迟初始化和多模态缓存 |

### 6.4 如何排查逐层加载与保存

```text
start_load_kv()           发起异步加载
        ↓
wait_for_layer_load(L)    确认第 L 层依赖的数据已可读
        ↓
Attention(L)              读取历史 KV，产生新的 KV
        ↓
save_kv_layer(L)          安排保存该层结果
        ↓
wait_for_save()           核对保存完成与底层缓存复用的顺序
```

这是要核对的数据依赖，具体同步点随实现变化。若只在某个并行配置下出现问题，建议按同一请求的原始组号、全局层号、Rank 和 Block ID 对照保存端与加载端。PP 先对齐层号，TP 检查副本归属，PCP/DCP 再检查 Token 分片。这样可以区分数据写错位置和读取时间过早两类问题。

在 NPU 上追踪 `start_load_kv()`、`wait_for_layer_load()`、`save_kv_layer()`、`wait_for_save()` 与 Attention 执行的先后关系。分别检查 Eager 和图模式，核实图捕获时的 IO、Tensor Shape、Stride、每块字节数和共享底层内存。待 [Ascend 正式标签](https://github.com/vllm-project/vllm-ascend/releases) 发布后重新比较，排除已回合到 0.34 的提交。

## 7. UCM 适配修改清单

### 7.1 P0 · 恢复启动并保证缓存映射正确

| UCM 位置 | 修改或核对内容 |
|---|---|
| [ucm_connector.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4253) | 覆盖 Lite 和常规分派，移除对旧类型的无条件依赖 |
| [HLA 166](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L166) | 按管理器与状态角色替换旧 align 判断 |
| [HMA 742](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L742) | 按组判断滑窗与重算资格，保留对临时组的校验 |
| [HLA 148](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L148)、[476](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L476) | 逐层解析规格，保留层名 |
| [HLA 377](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L377)、[1034](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L1034) | 状态组角色和前缀缓存资格 |
| [HLA 2119](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L2119)、[4689](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L4689) | 混合模型识别及 Block Size |
| [HMA 89](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L89)、[228](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L228) | Full Attention 与滑动窗口组的分类 |
| [cache_config.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/cache_config.py) | 最终容量、组大小与注册范围 |

### 7.2 P1 与 P2 · 先验证行为，再决定是否改动

| 优先级 | 文件或入口 | 处理条件 |
|---|---|---|
| P1 | [request_hasher.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/request_hasher.py) 和 Connector 能力声明 | 对比候选 Token 被拒绝时的块哈希，再决定是否沿用新默认值 |
| P1 | [apply_patch.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/patch/apply_patch.py)、[公共 Mamba 补丁](../../lc-codebase/unified-cache-management/ucm/integration/vllm/patch/common/kv_cache_get_free_block.py) | 只迁移 0.35 真正加载的补丁，保留旧版本路径 |
| P1 | [耗时监控](../../lc-codebase/unified-cache-management/ucm/integration/vllm/inference_duration_monitor_connector.py) | 检查旧统计字段和动态属性写入 |
| P1 | 各 Connector 的 `register_kv_caches()` | 若最终容量与注册范围不一致，在缓存就绪后补充或更新注册 |
| P2 | 普通、HMA、HLA 的完成上报路径 | 在非阻塞和幂等测试通过后评估步骤间轮询 |
| P2 | [ucm_ec_connector.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_ec_connector.py)、[ec/worker.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ec/worker.py) | 若维护驻留记录，应验证清空后不误命中，再扩展事件能力 |
| 发布 | [version.ini](../../lc-codebase/unified-cache-management/version.ini) | 按 GPU 和 Ascend 各自的实际验证结果更新版本矩阵 |

## 8. UCM 适配方案

### 8.1 实施顺序

1. **恢复启动。** 在 `ucm/integration/vllm/compat/` 集中封装不同版本的 Spec 访问，消除模块顶层对已删除类型的强依赖。先测试常规、Lite、Scheduler 和 Worker 初始化。
2. **恢复缓存语义。** 分开处理逐层布局、管理器分类、状态组和传输组索引。核对 Lookahead Hash、最终容量和旧补丁启用条件。
3. **验证设备与性能。** 完成 GPU/NPU 回归，再按实际通过的产品更新 `version.ini`。异步轮询和 EC 扩展单独评测。

### 8.2 统一新旧版本的缓存访问接口

```text
UCMConnector / HMAConnector / HLAConnector
                    ↓
        建议新增的统一访问接口
        ├─ 逐层规格与 Block Size
        ├─ 分配策略与状态角色
        └─ 原始组号与传输下标
                    ↓
        ├─ 旧结构：group.kv_cache_spec
        └─ 新结构：group.kv_cache_specs + manager_config
```

下面的示例只统一逐层规格读取，尚未实现管理器分类，也未做运行测试。

```python
def get_group_layer_specs(group):
    if hasattr(group, "kv_cache_specs"):
        return group.kv_cache_specs

    spec = group.kv_cache_spec
    if hasattr(spec, "kv_cache_specs"):
        return spec.kv_cache_specs
    return {name: spec for name in group.layer_names}
```

建议另行封装 `get_group_block_size()`、`is_full_attention_group()`、`is_sliding_window_group()`、`is_state_cache_group()` 和 `get_transfer_group_ids()`。优先检测实际接口，遇到无法识别的管理策略时明确报错。当前没有直接证据表明必须修改 UCM Store 底层 API。

## 9. 回归测试方案

| 阶段 | 场景 | 验收标准 |
|---|---|---|
| 启动 | 普通、Lite、HMA、HLA、监控分支 | 导入和双端初始化成功，注册范围与最终容量一致 |
| 基础缓存 | Full Attention、MLA、全命中、部分命中、跨 Block 边界 | 冷启动与重载后输出一致，命中长度正确 |
| 混合缓存 | FA + SWA、Mamba、PLE、非连续 Group ID | 状态恢复位置正确，无跨组错写 |
| 调度 | Chunked Prefill、抢占恢复、异步加载失败 | 无重复完成、请求挂起或块泄漏 |
| 投机推理 | MTP、EAGLE，候选全接受和部分拒绝 | 拒绝的 Token 不进入持久缓存 |
| 多模态 | 多图片、重复输入、缓存失效和重新入队 | EC 命中、输出和事件一致 |
| 分布式 | TP、PP、PCP、DCP、PD 分离、LayerWise | 各 Rank 分片、写入归属和传输时序正确 |
| 兼容性 | 现有 0.30、0.32、0.34 与目标 0.35 | 原支持路径无回退，新路径按设备记录结果 |

固定模型、输入、采样参数和并行配置，先以确定性解码比较关闭 UCM、冷缓存、热缓存与重启后回读四组结果。记录输出 Token、UCM 命中数和 vLLM 已计算 Token 数。正确性通过后，再比较 TTFT、TPOT、加载和保存带宽、CPU 占用、显存及长时间并发稳定性。

以上均为待执行的测试项。本文未修改 UCM 源码，也未将 0.35.0 加入支持矩阵。

