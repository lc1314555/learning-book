# GLM-5.3-Flash KV Cache 布局变化

本文记录 vLLM 0.34.0 相关部署中 GLM-5.3-Flash 的 CUDA 布局，以及 vLLM-Ascend A5 nightly-main 实测的布局，并说明 UCM PR #1833 如何接入。Ascend 的实际布局还取决于镜像里的 vLLM-Ascend 构建。A2 和 A5 均已通过实机精度测试，本文的 Ascend 配置数值取自 A5 日志。

## 怎么读布局名和描述符

| 字母 | 含义 |
| --- | --- |
| B | 缓存块 |
| L | 模型层 |
| H | KV 头 |
| N | 块内的位置或状态，具体由缓存 spec 决定 |
| C | 每个位置、每个头的缓存内容维度 |

`LBHNC` 以层为外层，`BLHNC` 以块为外层。`BLNHC` 也把块放在外层，页内的 N 和 H 顺序与 `BLHNC` 对调。字母顺序描述轴的排列。具体地址还要看 `KVCacheTensor` 描述符和张量视图。

### 什么是描述符

这里的描述符是 vLLM 的 `KVCacheTensor` 配置对象，也就是 `KVCacheConfig.kv_cache_tensors` 列表中的一项。可以把它理解成一份设备内存的使用说明，记录分配大小、关联的逻辑层和寻址步长。实际 KV 数据位于设备张量中。

以 A5 第 3 层的 Indexer 小槽为例，启动日志里的对象可简写为：

```python
KVCacheTensor(
    size=356_769_792,
    layers=["layers.3.self_attn.indexer.k_cache",
            "layers.3.self_attn.indexer.tail_cache"],
    layer_stride=0,
    block_stride=73_728,
    offset=0,
    host_resident=False,
)
```

这项描述符表示两个成员可以使用同一份小槽分配。沿槽从 block 17 到 block 18，地址增加 73,728 B。UCM 从实际张量视图取得 block 0 的地址，再查当前请求的组 block 表。如果表里给出 block 17，就在该起点上加 `17 × 73,728` B。层属于哪个组则由 `KVCacheConfig.kv_cache_groups` 提供。

| 信息 | 含义 |
| --- | --- |
| `layers` | 描述符关联的逻辑层 |
| `size` | 描述符记录的分配大小，单位为字节 |
| `host_resident` | 是否驻留主机内存，示例中的 `False` 表示设备缓存 |
| `layer_stride` | 同一描述符内层起点之间的字节偏移 |
| `block_stride` | 相邻物理块起点之间的字节距离 |
| `offset` | 描述符的起始字节偏移 |
| 缓存组的 block 表 | 记录当前请求在该组分配到的物理 block ID |

这里的 `block_stride` 以字节计。缓存组 spec 的 `block_size` 按 token 计。比如 A5 的 SFA / Indexer 主缓存组按 1152 token 管理，一个组块同时对应大槽中的 SFA 页和小槽中的 Indexer 页，两种页的物理步长不同。

## CUDA：从 LBHNC 到 BLHNC

GLM-5.3-Flash 首次接入 CUDA 时，`KpoolTailBackend` 只声明支持 `LBHNC`。vLLM #57169 将该声明改成 `BLHNC`，让模型使用通用 packed KV 分配。该改动还将管理器块到 kernel 块的映射移到各 `AttentionGroup`，使同一缓存组内的 backend 可以按各自粒度映射。

```text
LBHNC，以层为外层
[层 A · 块 0] [层 A · 块 1] [层 B · 块 0] [层 B · 块 1]

BLHNC，以块为外层
[块 0 · 层 A] [块 0 · 层 B] [块 1 · 层 A] [块 1 · 层 B]
```

vLLM 也支持 `BLNHC`，但上述 GLM-5.3-Flash CUDA 上游变更是 `LBHNC → BLHNC`。实际启动时，vLLM 从参与运行的 backend 共同支持的布局中选择。环境变量 `VLLM_KV_CACHE_LAYOUT` 可以在兼容范围内指定布局。

[GLM-5.3-Flash 首次接入](https://github.com/vllm-project/vllm/pull/53906) · [切换通用 packed KV](https://github.com/vllm-project/vllm/pull/57169)

### CUDA 改用 BLHNC 的目的和优势

- **复用通用缓存分配。** 将 B 移到 L 前面后，同一个管理器块中的多层页可以打包在一起。GLM-5.3-Flash 因此可以接入 vLLM 的通用 packed KV 分配，移除模型专用的 KV 布局代码。
- **允许同组 backend 使用各自的 kernel 块粒度。** 旧方案在共享 block 表里统一拆块。同一组的 backend 必须使用相同的 kernel 块大小。上游改为让 block 表保持管理器块粒度，再由每个 `AttentionGroup` 按自己的 backend 要求映射。
- **打包后的寻址仍需使用实际步长。** 同一层的相邻块之间可能夹着其他层的页。UCM 要区分物理步长和复制长度。上游明确说明的收益是复用分配逻辑和支持不同的 kernel 块粒度。注意力吞吐仍需按具体配置实测。

[vLLM #57169 的目的与设计](https://github.com/vllm-project/vllm/pull/57169)

### UCM 修改前

vLLM 已分配 `BLHNC` 缓存。旧 UCM HLA 在注册阶段拒绝该布局，服务在建立外部缓存复制计划前退出。

### UCM 修改后

HLA direct 为每个缓存组建立复制列。对正步长描述符，层页的位置由 `offset` 和 `layer_stride` 决定。该描述符内属于同组的连续层页可以作为一段复制。

```text
物理块 b 内第 i 层的页起点
  = 分配基址 + b × block_stride + offset + i × layer_stride

整列起点
  = 分配基址 + b × block_stride + offset

整列复制长度
  = layer_stride × 描述符中的层数
```

以 CUDA 实测的 Sparse MLA / Indexer 组为例，配置有 2200 个物理块，前缀按 640 token 对齐，物理 `block_stride` 为 8,143,872 B。

| 列 | 块内起点 | 单层页大小 | 层数 | 复制长度 |
| --- | ---: | ---: | ---: | ---: |
| Indexer 主缓存 | 0 B | 21,120 B | 12 | 253,440 B |
| Sparse MLA | 253,440 B | 655,360 B | 12 | 7,864,320 B |

恢复物理块 1 时，两列起点相对分配基址的偏移分别是 8,143,872 B 和 8,397,312 B。两列合计复制 **8,117,760 B**。定位下一块时仍向后移动 **8,143,872 B**。**复制长度决定读写范围，物理步长决定下一块的位置。**

## Ascend：BLNHC 零步长共享槽（以 A5 实测为例）

UCM 按 NPU 平台、布局名和缓存描述符识别这条处理路径，判断条件没有限定 A5。A2 或 A3 如果由 vLLM-Ascend 生成相同类型的零步长 BLNHC 描述符，也会走这条路径。A2 已通过 GLM-5.3-Flash 精度验证，具体采用哪种布局仍需查看其启动日志。本文没有 A3 对应的布局日志或精度结果。

旧 UCM 已支持一类 Ascend layer-major `BLNHC`。它用多层描述符的 `layer_stride > block_stride` 识别每层各自连续排放多个块的情况。例如一个组有层 A、B，两层都有块 1。读取该组的块 1 时，分别从 A 和 B 各自的区域取一页。

```text
旧路径支持的排布示例
层 A 区域 [A0] [A1] [A2]
层 B 区域 [B0] [B1] [B2]
组块 1 对应 A1 和 B1
```

A5 nightly-main 实测的 GLM-5.3-Flash 同样上报 `BLNHC`，但描述符的 `layer_stride=0`。多个逻辑成员引用同一份物理分配，各组用自己的 block 表选页。配置有 4839 个物理块，前缀按 1152 token 对齐。

| 共享分配 | 描述符包含的成员 | 物理步长 |
| --- | --- | ---: |
| 大槽 | 一个 SFA 主缓存层和分别属于三个 KDA 组的状态层 | 608,256 B |
| 小槽 | 同一层的 `indexer.k_cache` 和 `indexer.tail_cache` | 73,728 B |

同一个大槽中的每个物理页存放占用该页的成员数据。SFA 和三个 KDA 组可引用同一排页，各自通过引擎分配的 block ID 使用其中的页。小槽中的 Indexer 主缓存保存可复用的压缩 Key，环形 tail 保存当前请求的状态。

### Ascend 零步长共享槽的作用

- **让不同缓存组复用设备分配。** 大槽由 SFA 和三个 KDA 组的成员共同引用。小槽由同一层的 Indexer 主缓存和请求局部的环形 tail 复用。引擎给各组分配 block ID，确定该组实际使用哪些物理页。
- **减少为每个成员单独预留整排页的需要。** 同一份分配可以服务多类缓存，即使它们的逻辑块大小、数据类型或用途不同。例如，主 Indexer 可以参与前缀复用，环形 tail 仍按请求维护。
- **用描述符表达共享关系。** `BLNHC` 描述轴顺序。A5 的共享关系来自 `layer_stride=0` 和实际张量视图。只看到 `BLNHC` 布局名，无法判断该分配是否跨组共享。

这些作用来自 A5 实测的描述符和分配方式。当前记录未量化显存节省或吞吐收益。

### UCM 修改前

A5 的零步长描述符无法匹配旧 layer-major 分支，注册时报 `BLNHC is not supported`。早期尝试复用 CUDA 策略时，注册推进到描述符解析，又因大槽同时跨四个组触发单组校验。

### UCM 修改后

HLA 将零步长描述符按参与前缀缓存的成员拆成复制列。从实际张量视图取得 block 0 的起点，保留分配对齐产生的偏移。运行时按组的 block ID 寻址，按该层 spec 的页大小复制。环形 tail 由请求自身维护。

```text
复制起点 = 实际张量的 block 0 起点 + 所属组的 block ID × block_stride
复制长度 = 该层 spec 的页大小
```

假设 SFA 和一个 KDA 成员引用同一个大槽起点 `base`，SFA 组使用 block 17，KDA 组使用 block 42：

```text
SFA 组 → block 17 → base + 17 × 608,256 → base + 10,340,352 B
KDA 组 → block 42 → base + 42 × 608,256 → base + 25,546,752 B
```

如果保存 SFA / Indexer 组的 block 17，HLA 还要从对应小槽的起点加 `17 × 73,728` B 取得 Indexer 主缓存页。两列分别来自大槽和小槽，属于同一次组块传输。旧的 Ascend layer-major 分支继续处理原有布局。

## 如何区分缓存组

一个缓存组是 vLLM 用同一张请求 block 表管理的一批缓存成员。看 `KVCacheConfig.kv_cache_groups` 中每项的 `layer_names` 就能确定层的归属，数组下标就是 `group_id`。看 `kv_cache_tensors` 则能确定这些成员使用哪份设备分配。同一个物理槽可以被多个组引用，一个组也可以跨多个物理槽。

| A5 实测 group ID | 缓存成员 | 逻辑块大小 |
| ---: | --- | ---: |
| 0 | Sparse MLA / SFA 主缓存和对应的 Indexer `k_cache` | 1152 token |
| 1 | Indexer 环形 `tail_cache` | 4 token |
| 2 | 第 0、4、8、…、44 层的 KDA state | 1152 token |
| 3 | 第 1、5、9、…、41 层的 KDA state | 1152 token |
| 4 | 第 2、6、10、…、42 层的 KDA state | 1152 token |

例如，第 3 层 SFA 的大槽描述符还列出了第 0、1、2 层 KDA，分别属于组 0、2、3、4。第 3 层的小槽描述符同时列出组 0 的 `k_cache` 和组 1 的 `tail_cache`。若组 0 的 block ID 为 17，UCM 用 17 去大槽取 SFA 页，也用 17 去小槽取 Indexer 页。若组 2 的 checkpoint 在 block 42，就用 42 去大槽取 KDA 页。三个 KDA 组即使用同一种 spec，也分别维护自己的 block 表。

## UCM 如何对接 Cache 和 Posix

CUDA 和 Ascend 分别解析描述符，随后共用 HLA direct 的复制列和地址矩阵。一行表示一个组块传输。一列表示一个复制区间。当前组拥有的列填设备地址，其他列填 0，Store 跳过这些设备地址。

| 传输任务 | SFA 列 | KDA 列 | Indexer 主缓存列 |
| --- | --- | --- | --- |
| SFA / Indexer 组，block 17 | 大槽第 17 页 | 0 | 小槽第 17 页 |
| 一个 KDA 组，block 42 | 0 | 大槽第 42 页 | 0 |

表中只展示相关的三列，实际计划还包含其他参与外部缓存的层。HLA 用 `tensor_size_list` 告诉 Store 每列的有效字节数。Cache 和 Posix 使用同一套列顺序与分片配置，设备 `block_stride` 只用于设备寻址。HLA direct 使用单分片，并独立对齐物理 I/O 尺寸。例如有效复制 30,400,000 B 时，按 4 KiB 对齐的物理 I/O 尺寸为 30,400,512 B。

命中时，假设引擎给同一段前缀分配了 block 29，UCM 按原来的 Store 列顺序读出数据，再按当前组的 block 表写回大槽和小槽的第 29 页。

PR 同时处理了两个会影响回读正确性的环节：

- FlashKDA 的边界 checkpoint 使用 vLLM 上报的实际 block ID 保存，覆盖单步 prefill 跨过边界的情况。
- CUDA `BLHNC` 缓存键包含 dtype、层顺序、复制列顺序和长度，格式变化后旧键失效。Ascend 零步长路径也有独立的缓存键命名空间。

### HLA、HMA/FAWA 和普通模型的对象命名

这里有三层标识。**缓存 key** 标识一个外部缓存对象。**shard index** 标识该对象内的分片。**Store 命名空间** 则决定对象在哪个 Store 或目录里查找。Cache 根据 key 和 shard index 找缓冲槽，Posix 根据 key 找文件，分片的文件偏移为 `shard index × shard_size`。设备 block ID 只用于本次设备寻址。

| 路径 | 如何区分 key | Cache / Posix 如何隔离 |
| --- | --- | --- |
| 普通 UCM direct 或 layerwise | 用模型配置、前缀和 rank 等信息生成缓存 key。按层传输时，用 shard index 区分同一对象的各分片。 | 常见配置使用同一个 Store。Direct 通常一次写一个分片。Layerwise 把同一对象的分片写到同一个 Posix 文件的不同偏移。 |
| HLA | 每个组的 seed 包含 group ID。SFA 和 Indexer 主缓存同属一组，共用一个前缀对象。KDA checkpoint key 还使用 `UCM_MAMBA_ALIGN_STATE`、边界 token 数和对应前缀 hash。 | SFA/Indexer 与各 KDA 组使用不同 key，共用 HLA Store 和列格式。开启 Posix 后，不同 key 对应不同文件。 |
| HMA 文件中的 FAWA connector | FA 用前缀 key，WA 使用对应前缀边界的 key。在不同 Store 中可以使用相同的 key 字节。 | FA 和 WA 各自有 Store，`unique_id` 带 `_fawa_fa` 或 `_fawa_wa`。配置 Posix 时，根目录下分别使用 `fawa_fa/` 和 `fawa_wa/` 子目录。 |

以 A5 的 HLA direct 为例，SFA/Indexer 对象只填 SFA 和 Indexer 列，KDA 对象只填对应 KDA 组的列。其他列跳过设备复制，但保留在固定的分片布局中。CUDA packed `BLHNC` 和 Ascend 零步长 `BLNHC` 的组 seed 还纳入各自的落盘格式指纹，因此切换 KDA dtype 等格式参数后会生成新 key。

## 是否可以自行配置布局

vLLM 启动时会根据实际启用的 backend 协商布局。可以在启动前设置环境变量 `VLLM_KV_CACHE_LAYOUT`，显式选择各 backend 共同支持的候选项。

```bash
export VLLM_KV_CACHE_LAYOUT=BLHNC
```

| 场景 | 怎么选择 |
| --- | --- |
| GLM-5.3-Flash + CUDA，本文所述构建 | `KpoolTailBackend` 只声明支持 `BLHNC`。默认会选中它，也可以显式指定。指定 `BLNHC` 或 `LBHNC` 会因不满足 backend 约束而在启动时失败。 |
| GLM-5.3-Flash + Ascend A5 nightly-main | 本文实测选中 `BLNHC`。能否显式指定其他布局取决于该镜像里的 vLLM-Ascend backend 和分配路径。零步长共享槽由分配逻辑生成，指定布局名本身无法控制是否共享。 |
| UCM 的 YAML | UCM 读取 vLLM 最终生成的 `KVCacheConfig` 来构建复制计划。设备端布局在引擎侧选定。 |

排查时以启动日志中的 `KVCacheConfig.kv_cache_layout` 为准。Ascend 还应结合 `kv_cache_tensors` 中的 `layer_stride` 和所在缓存组识别实际分配方式。 [vLLM 布局环境变量](https://docs.vllm.ai/en/latest/configuration/env_vars/)

## 代码阅读顺序

1. `ucm/integration/vllm/ucm_connector.py` 中的 HLA 分流选择整块传输。
2. `hla_connector.py` 的 `_packed_descriptor_ranges()` 区分正步长描述符和 Ascend 零步长共享槽。
3. `_build_packed_block_first_layout()` 根据描述符和实际张量记录各列的起点、复制长度和物理步长。
4. `extract_block_addrs()` 使用 `(group_id, block_id)` 生成设备地址矩阵。
5. `direct_store_config()` 和 `_create_store()` 将列长度、分片尺寸与对齐后的物理 I/O 尺寸传给 Store。

[UCM PR #1833](https://github.com/ModelEngine-Group/unified-cache-management/pull/1833) · [交互式布局图解](glm53-flash-kv-layout.html)
