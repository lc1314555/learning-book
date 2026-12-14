# vLLM 0.34.0 → 0.35.0：UCM 需要修改的代码

**先修启动，再修缓存行为。** 当前 UCM 在选择具体 Connector 之前就导入了 0.35 已删除的类型。修复导入后，仍有两类问题需要处理。直接读取旧属性会报错，使用 `getattr` 回退到默认值的代码则可能继续运行，却把滑窗组当作全注意力组，或把需要重算的状态存入前缀缓存。

核对基线为 vLLM 正式标签 [0.34.0](https://github.com/vllm-project/vllm/tree/v0.34.0) 与 [0.35.0](https://github.com/vllm-project/vllm/tree/v0.35.0)，本地 UCM 0.11.0 提交 `bcdea130`。下文只列出能定位到 UCM 实际依赖的变化。Ascend 部分基于主线 `95a30ef09` 的条件性分析，未按 Ascend 0.35 正式标签验证。所有结论来自静态源码对照，验收用例尚未执行。

| 修改顺序 | 变化点 | 受影响的 UCM 路径 | 不改的后果 |
|---|---|---|---|
| 1 | 旧 Spec 类型删除 | 常规、Lite 入口 | 导入 HLA 模块失败 |
| 2 | 缓存组改为每层一个 Spec | HMA、HLA 解析和注册 | 访问单数属性时报错 |
| 3 | 全注意力分配策略与层规格分离 | HLA 模型分派 | 无法沿用旧类型判断 |
| 4 | 前缀缓存资格改由管理器决定 | HLA、HMA 临时组过滤 | 可能把临时状态当成可持久化 KV |
| 5 | 滑窗长度、重算长度迁移 | FAWA 的尾部缓存与命中计算 | 可能选错缓存范围或多报命中 |
| 6 | Mamba 删除 align 模式字段 | HLA 状态哈希和恢复 | 访问报错或状态组识别错误 |
| 7 | Ascend 新组结构分开提供块表大小和层布局 | 使用新版结构的压缩 MLA 路径 | 旧入口失效，直接替换可能混淆逻辑 Token 数和物理行数 |

## 1. 旧类型被删除，普通模型也会在导入 HLA 时失败

### 版本变化

[0.34 缓存接口](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L630) 定义了 `FullAttentionSpec` 和 `UniformTypeKVCacheSpecs`。[0.35 缓存接口](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L457-L560) 不再导出这两个类。`KVCacheSpec` 和 `MambaSpec` 仍存在。

#### 0.34 如何用类型传递信息

先区分这两个类各自解决的问题。假设模型有两层，名字分别为 `L0`、`L1`。UCM 需要知道它们各自的 KV 怎样存，还需要知道整组历史 KV 应该保留多久。

| 0.34 的名字 | 它回答的问题 | UCM 以前怎样用 |
|---|---|---|
| `FullAttentionSpec` | 这份规格是否属于全注意力这一类？ | 通过 `isinstance` 判断，继承该类的 MLA 规格也会通过 |
| `UniformTypeKVCacheSpecs` | 组里是否把多层规格包装在一个对象内？ | 如果是，拆开内部字典，分别取出 L0 和 L1 的规格 |

#### 0.35 为什么可以去掉这两个类

新版把以上两个问题分别交给组管理器和逐层字典。可以按下面的方式理解这次拆分。图中只画 UCM 用到的部分。

```text
0.34  拿到组的单个 Spec
      ├─ 检查是否为包装类 → 决定要不要拆出每层规格
      └─ 检查具体 Spec 类型 → 推断该层采用哪种注意力策略

0.35  拿到 Group
      ├─ kv_cache_specs   → 直接按层名查布局
      └─ manager_config  → 查整组的块分配和保留策略
```

因此，旧类消失并不意味着新版取消了全注意力或多层共用块表。变化在于 UCM 需要从两个不同的位置取得原有信息。第 2 节解释如何找层，第 3 节解释如何识别策略。

### 对 UCM 的影响

[hla_connector.py:23](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L23) 在模块顶层执行下面的导入。

```python
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,          # 0.35 已删除
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,    # 0.35 已删除
)
```

[Lite 入口](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4262) 和 [常规入口](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4299) 都先导入 HLA，再判断应该用哪种 Connector。因此即便最终只用普通 Attention，也可能在模型分派前触发 `ImportError`。单独启动耗时监控分支无法覆盖这两条路径。

### UCM 如何适配

把两个旧类型的导入和相关 `isinstance` 判断放进旧结构专用的兼容函数。公共模块只导入两版都有的类型。新版按第 2 节读取层规格，按第 3 节识别管理器。不要把缺失的 `FullAttentionSpec` 直接替换成 `AttentionSpec`，后者不能区分全注意力和滑窗策略。

**验收**　在 0.34 和 0.35 各自的环境中导入 HLA、HMA，并分别用普通模型实例化常规与 Lite 的 Scheduler、Worker 两端，确认真正进入模型分派。

## 2. group.kv_cache_spec 改为 group.kv_cache_specs，返回值也变了

### 版本变化

| 要读取的信息 | [0.34 KVCacheGroupSpec](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1540-L1558) | [0.35 KVCacheGroup](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L683-L753) |
|---|---|---|
| 组内层名 | `group.layer_names` | 仍可用 `group.layer_names` |
| 每层规格 | 组共用一个 Spec，或由包装对象保存逐层规格 | `group.kv_cache_specs` 直接保存层名到 Spec 的字典 |
| 块表每块覆盖的 Token 数 | 从组级 Spec 读取 | `group.block_size` |

#### 0.34 读取同一层有两条路径

假设要为 `L1` 注册缓存。旧版先取 `group.kv_cache_spec`，再看它是否包装了多层规格。下面用 A、B 代表两份层规格，图中省略与本例无关的字段。

```text
情况一：L0 和 L1 使用同一份合并规格
group
├─ layer_names = ["L0", "L1"]
└─ kv_cache_spec = A                   → L1 也使用 A

情况二：各层有自己的规格
group
├─ layer_names = ["L0", "L1"]
└─ kv_cache_spec = UniformTypeKVCacheSpecs
   └─ kv_cache_specs = {"L0": A, "L1": B}  → L1 使用 B
```

这解释了旧代码为什么先读单数 `kv_cache_spec`，再从它里面尝试读复数 `kv_cache_specs`。两个字段原来位于不同层级。

#### 0.35 读取同一层只走一条路径

```text
group
├─ kv_cache_specs = {"L0": A, "L1": B}  → group.kv_cache_specs["L1"] 得到 B
├─ block_size = 16                     → 一格块表对应 16 个 Token
└─ manager_config                      → 两层共用的块管理策略
```

若两层使用相同规格，字典仍有两个层名，都可指向 A。新版的 `layer_names` 直接从字典键生成。这样即使两层共用块表，也始终能根据层名找回自己的规格。

[0.35 的 from_layers()](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L708-L734) 在建组时检查管理策略、块大小和 DCP 分片标记一致。它没有要求两个层的所有物理属性逐项相等。因此“共用块表”只能说明两层如何一起索引 Block，不能据此推断两个层每块占用的字节数相同。

### 对 UCM 的影响

[HLA 的层名映射](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L138)、[HLA 的块大小计算](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L551)、[HMA 的组元数据](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L89) 和 [HMA 的规格展开](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1525) 都从旧属性开始读取。

```python
spec = group.kv_cache_spec                 # 0.35 在此处就会报 AttributeError
nested = getattr(spec, "kv_cache_specs", None)
```

把第一行改成复数也不够。此时 `spec` 是字典，不能继续读取 `spec.dtype`、`spec.head_size` 等层属性。只拿第一层还可能让其他层使用错误的布局。

### UCM 如何适配

HLA 和 HMA 共用以下两个访问函数。示例保留了旧版合并规格和包装规格两种情况。

```python
def layer_specs(group):
    if hasattr(group, "kv_cache_specs"):       # 0.35
        return group.kv_cache_specs
    spec = group.kv_cache_spec                # 0.34
    nested = getattr(spec, "kv_cache_specs", None)
    if nested is not None:
        return nested
    return {name: spec for name in group.layer_names}


def table_block_size(group):
    if hasattr(group, "kv_cache_specs"):
        return group.block_size
    return group.kv_cache_spec.block_size
```

逐层注册用 `layer_specs(group).items()`。只在计算块表跨度时使用 `table_block_size(group)`。需要全组共用某个物理参数时，先检查各层是否一致。

**验收**　用旧版单个 Spec、旧版包装对象、新版双层字典分别建组。确认三种输入都保留层名，且双层布局不同时不会把第一层的参数复制给第二层。

## 3. 全注意力策略不再由 FullAttentionSpec 的继承关系表达

### 版本变化

[0.34 的 MLAAttentionSpec](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L741) 继承 `FullAttentionSpec`。[0.35](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L526) 改为继承 `AttentionSpec`。新版每层 Spec 描述存储格式，组的 [ManagerConfig](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L170-L188) 提供 `manager_cls` 和 `params`，描述块管理策略。

#### 0.34 可以从类继承关系推断一部分行为

在旧版中，UCM 看到 `MLAAttentionSpec` 对象时，检查它是否属于 `FullAttentionSpec` 会得到 True。原因可以从下面的继承树直接看出来。

```text
0.34  AttentionSpec
      ├─ FullAttentionSpec
      │  └─ MLAAttentionSpec          ← 继承全注意力规格
      └─ SlidingWindowSpec
         └─ SlidingWindowMLASpec      ← 继承滑窗规格

0.35  AttentionSpec
      └─ MLAAttentionSpec             ← 只看这个名字无法判断保留策略
```

旧版已经有 [FullAttentionManager 和 SlidingWindowManager](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/single_type_kv_cache_manager.py#L744-L955)。这次真正变化的是，组配置显式保存了选用哪个管理器以及它需要的参数，UCM 无须再从层类型反推。

#### 0.35 同一种层布局可以搭配不同管理策略

[KVCacheLayerConfig](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L658-L682) 把一层的信息拆成 `spec` 和 `manager_config`。前者说明一块数据如何表示，后者包含管理器类 `manager_cls` 和参数 `params`。成组后，各层保留自己的 Spec，整组共享一份管理器配置。

例如，以下两个组都使用 MLA 格式保存状态。为了单独说明保留规则，假设没有额外保留、共享引用和投机解码。

| 观察项 | 组 A | 组 B |
|---|---|---|
| 层规格 | `MLAAttentionSpec` | `MLAAttentionSpec` |
| 组管理器 | `FullAttentionManager` | `SlidingWindowManager` |
| 处理较长序列时 | 后续计算仍可访问完整历史 | 窗口之外的旧块可以按策略释放 |
| 仅检查是否为 `AttentionSpec` | True | True |

最后一行说明为什么简单扩大类型判断会出错。UCM 需要区分 A 和 B，而单看层类型只能得到两个相同的答案。

### 对 UCM 的影响

[HLA 布局判断](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L2117) 需要同时发现全注意力和 Mamba 状态才返回 True。旧实现的关键逻辑如下。

```python
has_full_attention |= isinstance(spec, FullAttentionSpec)
has_mamba_align |= is_mamba_align_kv_cache_spec(spec)
```

即使绕过了导入错误，第一行也无法在新版表达原有条件。若扩大到所有 `AttentionSpec`，滑窗组也可能被计入全注意力。[Worker 侧的层选择](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L4045) 也依赖相同类型判断，必须同步修改。

### UCM 如何适配

把全注意力判定从 `is_full_attention(spec)` 改为接收组和层名。旧版保留原有类型判断。新版从 `group.manager_config.manager_cls` 识别 [FullAttentionManager](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L879) 与 [SlidingWindowManager](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L1072)，再结合具体层角色筛选。对于特殊管理器子类，应明确检查是否符合 UCM 支持的布局，不能无条件接纳全部子类。Scheduler 和 Worker 共享同一判定函数。

**验收**　构造“全注意力 + Mamba”和“只有滑窗 + Mamba”两种组合，验证后者不会因使用相同的 Attention 物理规格而满足全注意力条件。同时核对 Worker 选择的层与 Scheduler 一致。

## 4. 前缀缓存资格从 Spec 移到 Group，旧默认值会掩盖错误

### 版本变化

对照 [0.34](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1617-L1623) 与 [0.35](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L896-L902)，`prefix_cacheable_group_ids` 的筛选条件发生了以下变化。

```diff
     for group_id in self.transfer_group_ids
-    if self.kv_cache_groups[group_id].kv_cache_spec.prefix_cacheable
+    if self.kv_cache_groups[group_id].prefix_cacheable
```

[新版 group.prefix_cacheable](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L747-L757) 调用管理器的 `prefix_cacheable(manager_config)`。允许外部传输的组未必允许按前缀哈希持久化。

#### 0.34 先问这一组的 Spec

前缀缓存资格回答的是“这组状态能否按历史 Token 的哈希保存，之后再用于其他请求”。它和“这组数据能否被传给另一个 Worker”是两个不同问题。

在 0.34，若组使用一个普通 Spec，就直接读它的 `prefix_cacheable`。若组使用 [UniformTypeKVCacheSpecs](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1340-L1347)，包装对象会计算 `all(spec.prefix_cacheable ...)`，要求组内每层都允许前缀缓存。

#### 0.35 由组的分配策略给出答案

现在 `group.prefix_cacheable` 是一个计算属性。读取时，vLLM 先找到该组的管理器，再让管理器根据配置返回 True 或 False。以滑窗管理器为例，如果这一组可以在命中后重算出来，就可以不把它写进前缀缓存。

```text
0.34  cfg → group → kv_cache_spec → prefix_cacheable
0.35  cfg → group → prefix_cacheable
                      └─ manager_cls.prefix_cacheable(manager_config)
```

假设一个请求有三组数据，下表给出一次具体的筛选过程。

| 原始组号 | 允许外部传输 | 管理器允许前缀缓存 | 进入外部前缀缓存？ |
|---|---|---|---|
| 0 | 是 | 是 | 是 |
| 1 | 是 | 否，状态可以重建 | 否 |
| 2 | 否 | 是 | 否 |

两版都先筛出可传输组 `(0, 1)`，再筛出可做外部前缀缓存的组 `(0,)`。变化只发生在第二步读取资格的地方。若 UCM 在新版仍查每层 Spec 并把缺失字段当作 True，组 1 就会被错误放行。

### 对 UCM 的影响

[HLA 前缀判断](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L173) 与 [HMA 临时组识别](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1266) 都对旧属性使用默认值 True。即使把第 2 节的遍历修好，若仍从单层 Spec 取值，属性缺失时也不会报错，实际不可缓存的组就可能进入保存或查询流程。

另一个依赖是 [HMA 对 CircularBufferSpec 类名的判断](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L744)。0.35 已移除这个旧类型。只修复资格判断、继续按旧类名识别环形组，可能让受支持的临时组被拒绝。

### UCM 如何适配

1. 新版按原始组号读取 `set(cfg.prefix_cacheable_group_ids)`。对 HMA，使用全部原始组号减去该集合来识别不参与前缀缓存的组。旧版保留原先的判断分支。
2. 把 HLA 的资格函数改为接收组上下文。先检查上游资格，再排除 UCM 特有的请求局部状态，例如 KpoolTail。不要因为上游返回 True 就删除这些额外约束。
3. 对新版环形状态检查 `CircularBufferManager` 及对应层角色。区分环形缓冲、滑窗重算和不支持的临时布局，保留对未知布局的拒绝逻辑。

**验收**　构造允许外部传输、禁止前缀缓存的一组 KV。确认它不会生成持久缓存条目，也不会影响其他组的命中统计。

## 5. 滑窗长度与命中后重算长度迁移，影响 FAWA 保存范围

### 版本变化

[0.34 SlidingWindowSpec](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L915) 上的窗口信息在 0.35 由 [SlidingWindowManager.Params](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L1072-L1107) 和组属性提供。两个参数用途不同。

| UCM 需要的值 | 0.34 读法 | 0.35 读法 |
|---|---|---|
| 窗口长度，决定保留多少历史 Token | `spec.sliding_window` | 确认是窗口管理器后读取 `group.manager_config.params.sliding_window` |
| 命中后需要重算的 Token 数 | `group.kv_cache_spec.prefix_replay_tokens` | `group.prefix_replay_tokens` |

#### 0.34 滑窗 MLA 把窗口与重算规则都放在 Spec 里

先看同一个请求中两个看似相近的数字。窗口长度表示 Attention 计算要看的范围，重算长度表示前缀命中后需要重新执行多少个末尾 Token。窗口为 128，并不意味着每次命中都要重算 128 个 Token。

[0.34 的 SlidingWindowMLASpec](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1022-L1050) 从父类继承 `sliding_window`，自己保存 `bounded_replay`。它的两个属性可简化为：

```python
prefix_cacheable = not spec.bounded_replay
prefix_replay_tokens = spec.sliding_window if spec.bounded_replay else 0
```

也就是说，0.34 已支持命中后重算窗口。旧版 UCM 只要持有这一层的 Spec，就能读到这三个结果。

#### 0.35 由窗口管理器根据组参数分别回答三个问题

```python
# 前提是已经确认该组使用 SlidingWindowManager
params = group.manager_config.params
window = params.sliding_window       # Attention 的窗口长度
cacheable = group.prefix_cacheable   # 是否保存这一组历史状态
replay = group.prefix_replay_tokens  # 这一组要求重算的长度
```

管理器判断缓存资格时还考虑 `rebuilt_by_replay`。这个标记表示另一组发起的重算已经足以重建本组状态。因此本组可以既不保存历史状态，也不单独要求重算。不能用 `replay == 0` 推断这组一定要保存。

**用一次 512 Token 的前缀命中理解重算。** 假设窗口为 128，并忽略块对齐和其他调度限制。如果窗口状态也能直接恢复，该组不额外要求重算。如果开启 `bounded_replay`，则需要重新计算末尾的 128 个 Token 来建立窗口状态。

```text
命中的 512 个 Token
1 ─────────────────────────── 384 │ 385 ────────── 512
         可复用的前段               │   重算窗口的末段
```

这个例子说明计算范围。它并不表示 UCM 应在上报每次命中时自行减去 128，实际重算要和调度器的处理配合，避免重复扣除。

### 对 UCM 的影响

**保存阶段。** [hma_connector.py:1387](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1387) 使用 `getattr(spec, "sliding_window", None)`。当返回 None 时，代码把该组放进 `fa_group_ids`，按一个哈希块确定保存范围。新版滑窗组可能因此走错分支。以直接保存完整滑窗尾部的路径为例，若窗口为 128、哈希块为 64，误判后只会按 64 个 Token 计算尾部。

**命中阶段。** [初始化逻辑](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1272) 对各组的重算长度取最大值。[命中计算](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L2094) 会清除完全落入重算范围的命中。假设总命中 128 个 Token，重算也是 128，原逻辑应把有效命中清零。若旧属性缺失而回退为 0，这个判断就会被跳过。

### UCM 如何适配

在 [布局校验](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L742)、[组元数据初始化](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1376) 和 [Worker 侧分类](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L3197) 共用同一窗口判断。新版按管理器类型取窗口长度，并从所有组的 `group.prefix_replay_tokens` 计算最大值。注意不要先过滤掉临时组，提出重算要求的组可能恰好不参与前缀缓存。

**验收**　按上游窗口管理器的计算规则，窗口设为 128 时至少覆盖以下三种情况。

| 场景 | 可做前缀缓存 | 本组要求的重算长度 |
|---|---|---:|
| 普通滑窗 | 是 | 0 |
| `bounded_replay=True`，由自身重算窗口 | 否 | 128 |
| `rebuilt_by_replay=True`，由其他组重算时恢复 | 否 | 0 |

第三行说明重算长度为 0 不能单独作为持久化依据。再分别测试命中小于、等于和大于 128 时的有效命中数。

## 6. MambaSpec 删除 mamba_cache_mode，HLA 状态判断需要组上下文

### 版本变化

[0.34 MambaSpec](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1121-L1133) 有 `mamba_cache_mode` 字符串。[0.35 MambaSpec](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py#L551-L563) 删除了该字段。[MambaManager.Params](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L1852-L1899) 提供 `enable_prefix_caching` 和 checkpoint 参数。没有可以直接替换旧 `"align"` 判断的同名字段。

#### 0.34 为什么会检查 align

普通 Attention 读取历史 KV。Mamba 这类递推计算还需要知道“已经处理到某个位置时，累积状态是什么”。这里把某个 Token 边界保存下来的状态称作检查点（checkpoint）。只有恢复到对应位置的状态，才能从后续 Token 正确接着算。

0.34 的 `MambaSpec` 同时携带状态形状、数据类型、模式字符串和块预留参数。UCM 用 `mamba_cache_mode == "align"` 识别需要按对齐边界处理的状态组。上游在[计算内存上限](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py#L1168-L1185)时也根据配置中的模式选择分支。

#### 0.35 哪些信息保留，哪些信息换了位置

| 信息 | 0.34 | 0.35 |
|---|---|---|
| 状态张量形状、数据类型 | `MambaSpec.shapes / dtypes` | 仍在 `MambaSpec` |
| 判断是否采用前缀缓存分配策略 | 旧配置检查 `mamba_cache_mode == "align"` | 管理器检查 `params.enable_prefix_caching` |
| 投机解码预留块数 | `spec.num_speculative_blocks` | `params.num_speculative_blocks` |
| Prefill 检查点预留块数 | `spec.num_prefill_checkpoint_blocks` | `params.num_prefill_checkpoint_blocks` |
| 检查点对齐要求 | `spec.prefill_checkpoint_alignment` | `params.prefill_checkpoint_alignment` |

这里的 `params` 来自 `group.manager_config.params`。后三项用于说明分配职责的迁移，UCM 当前直接报错的是模式字段访问。

用同一组数字对照两版的分配计算。假设投机解码预留 1 块，Prefill 检查点预留 2 块。旧版计算字节数，新版 [MambaManager](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py#L1884-L1897) 先计算块数。将旧版结果除以每页字节数后，可以比较两者。

| 分支 | 0.34 进入条件 | 0.35 进入条件 | 本例的预留上限 |
|---|---|---|---|
| 考虑前缀检查点 | 模式为 align | 启用前缀缓存 | 2 + 1 + 2 = 5 块 |
| 只保留基本状态和投机块 | 其余模式 | 未启用前缀缓存 | 1 + 1 = 2 块 |

这个对照只说明分配公式迁到了哪里。启用前缀缓存表示管理器允许这种分配，并不能证明某个请求已经保存了可加载的检查点。

### 对 UCM 的影响

[hla_connector.py:170](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L170) 当前使用以下判断。

```python
return isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align"
```

纯 Attention 模型因短路求值不会触发右侧访问。真正遇到 Mamba 层时会报错。这个函数还用于 [状态组角色判定](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L377)、[状态哈希路径选择](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L1427) 和 [HLA 布局分派](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L2128)。若统一补上默认值 `"align"`，则可能把没有可复用状态的层也当成可恢复的状态组。

### UCM 如何适配

把 `is_mamba_align_kv_cache_spec(spec)` 改为接收组、层规格及角色的判断函数。旧版继续读取模式字符串。新版按顺序处理：

1. 确认组使用 `MambaManager` 且层为 Mamba 状态布局。
2. 检查管理器的前缀缓存开关和该组的前缀资格。结合实际可恢复的 checkpoint 位置判断能否复用，不能只凭开关断定存在有效状态。
3. 保留原有 PLE 独立状态哈希规则，以及 compressed、raw_key 等角色的排除条件。布局识别与本次请求能否恢复状态分别判断。
4. 更新 [test_hla_connector.py](../../lc-codebase/unified-cache-management/test/suites/Unit/test_hla_connector.py#L680) 的测试构造，保留旧模式用例，并为新版构造带管理器参数的组。

**验收**　分别测试前缀缓存开关、带占位空块的状态组、PLE 和普通 Mamba。若 Attention 命中到第 96 个 Token，而唯一可恢复状态在第 64 个 Token，检查第 65–96 个 Token 的状态更新没有被跳过，并与冷启动输出比较。

## 7. Ascend 压缩 MLA 必须分别读取逻辑块跨度与物理行数

**适用条件**　仅适用于向 UCM 暴露新版 `KVCacheGroup` 的 Ascend 压缩缓存路径。此处依据开发主线代码，正式版本仍需复核。

### 版本变化

[Ascend Worker 的兼容分支](https://github.com/vllm-project/vllm-ascend/blob/95a30ef09df6193e3cc301751151a22f527f7b21/vllm_ascend/worker/utils.py#L318-L330) 对 0.34 从 `group.kv_cache_spec.block_size` 读取块表大小。新版分支从 `group.block_size` 读取块表大小，从 `group.kv_cache_specs` 读取每层布局。

#### 先区分三种计量单位

| 量 | 单位 | 对应问题 |
|---|---|---|
| 逻辑跨度 | Token / 块 | 一个块号覆盖请求中的哪段 Token？ |
| 物理行数 | 状态行 / 块 | 设备实际保存了多少行压缩状态？ |
| 内存跨度 | 字节 / 块 | 相邻物理块的起始地址相差多少？ |

#### 同一个压缩块，两个版本怎样查

下面按 Ascend 主线的两个读取分支简化，假设 `L0` 是组内目标层。旧版合并规格直接适用于 L0，若遇到包装对象则取出对应层。

```python
# 0.34 分支
layout = group.kv_cache_spec
manager_block_size = layout.block_size
if isinstance(layout, UniformTypeKVCacheSpecs):
    layout = layout.kv_cache_specs["L0"]

# 主线中使用新组结构的分支
manager_block_size = group.block_size
layout = group.kv_cache_specs["L0"]
```

拿到层规格后还需要判断它采用哪种计量约定。以下是 [UCM 现有换算逻辑](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1142-L1165) 可处理的三种输入。它们描述的是同一个压缩块。

| 层规格报告的内容 | 怎样解释 | 逻辑跨度 | 物理行数 |
|---|---|---:|---:|
| `block_size=128`、`tokens_per_state=4`、`num_states=32` | 检查 32 × 4 = 128 | 128 | 32 |
| 只给块大小 128 和压缩比 4，已知报告逻辑跨度 | 128 ÷ 4 | 128 | 32 |
| 只给块大小 32 和压缩比 4，已知报告物理行数 | 32 × 4 | 128 | 32 |

这三行是不同的规格约定，不能按版本号假定 0.34 总给物理值、0.35 总给逻辑值。版本变化明确的是取得组和层信息的入口。压缩换算要继续依据层规格和运行时约定。

### 对 UCM 的影响

[UCM 的 ascend_block_geometry](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1112) 已经区分逻辑 Token 跨度和物理存储行数，并检查组内各层的几何参数是否一致。但 [布局检查](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1219) 与 [物理块计算](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1890) 仍通过旧的单数属性传参。若只把这些访问替换为 `group.block_size`，原函数就拿不到计算物理行数需要的层规格。

例如，一个逻辑块覆盖 128 个 Token，每 4 个 Token 对应一个存储状态，在无额外填充时只需 32 行。用 128 行计算传输范围会把逻辑跨度误当成物理行数。

### UCM 如何适配

保留现有 `ascend_block_geometry` 的层级计算。新版从第 2 节的 `layer_specs(group)` 取得全部层规格，逐层解析 `tokens_per_state`、`num_states` 等数据，检查组内结果一致后再复用。按逻辑跨度计算 Token 边界，按物理行数和实际 stride 核对传输范围。旧版保留现有兼容分支。

**验收**　在 Ascend 上分别覆盖未压缩与压缩组。记录每组逻辑 Token 数、物理行数、张量 stride 和单块实际传输字节数，校验相邻块不会互相覆盖。构造同组几何参数不一致的输入，确认初始化明确拒绝该布局。

