# GLM-5.3-Flash：Ascend KV Cache 布局与 UCM 传输

整理日期：2026-12-11。依据 PR #1833、官方模型配置，以及本地 vLLM、vLLM-Ascend、UCM 代码。本文讨论缓存状态，不讨论模型权重大小。

## 1. 先区分四种“block”

| 名称 | 单位或含义 | 回答的问题 |
|---|---|---|
| vLLM block_size | token | 一个管理块在逻辑上覆盖多少原始 token？ |
| 物理 block ID | 页编号 | 当前数据分配到了哪一页？ |
| 单成员物理页 | 字节 | 某个缓存成员的一页占多大空间？ |
| UCM Store block | 字节、外部对象 | 一次缓存对象需要保存哪些复制列？ |

一个逻辑 block ID 可以同时定位一个 group 内多个层的数据，但不表示这些层的数据全部塞进一个物理页。

## 2. 模型层级

文本主干有 45 层：34 层 KDA 和 11 层 Sparse Attention。按从 0 开始的层号：

```text
[KDA → KDA → KDA → Sparse] × 11 → KDA
```

Sparse 层：3、7、11、15、19、23、27、31、35、39、43。其余为 KDA。前 3 层 FFN 为 Dense，后 42 层为 MoE。

官方配置还包含 1 层 MTP，不计入主干 45 层；视觉编码器独立，深度为 24。运行时注册的缓存成员数可能包含 MTP，不能用缓存成员数反推主干层数。

一个 Sparse 层关联多种缓存：SFA/MLA 主缓存、压缩 Indexer K、请求局部 Indexer tail。KDA 层则保存卷积历史和递归状态矩阵。

## 3. spec、group、page、padding 的联系

spec 描述缓存的形状、dtype、逻辑块大小、压缩比例和页字节数。group 描述哪些成员一起使用缓存管理规则及 block 表。

| 概念 | 含义 |
|---|---|
| block_size | 逻辑 token 容量，不能直接当字节数 |
| storage_block_size | 实际存储位置数，压缩缓存中可能小于逻辑 token 数 |
| unpadded_page_size_bytes / real_page_size_bytes | 原始缓存数据所需字节数 |
| page_size_padded | 补齐后的总页大小，并非增加的 padding 字节数 |
| page_size_bytes | 最终对外页大小，可能已经包含 padding |
| block_stride | 同一个物理槽中相邻 block 起点的字节距离 |
| layer_stride | 描述符中相邻成员起点的字节距离 |

同组不要求每个成员的物理页字节数相同。例如历史注意力组可以让 SFA 主缓存和 Indexer K 使用同一个 block ID，分别从大槽、小槽定位数据。

## 4. vLLM 默认 block size

本文读取的本地 vLLM 中，CacheConfig.DEFAULT_BLOCK_SIZE 为 64；字段初始可以为 None，随后解析默认值。平台、注意力后端及混合缓存页对齐仍可能调整最终值。

旧版本常见默认值为 16，不能跨版本套用。还要区分管理 block size、kernel block size、UCM 多组公共前缀边界。

PR 的 A5 前缀对齐数值为 1152 token；不能仅凭这条日志认定所有 group 的 block_size 都是 1152。HLA 使用 group_manager.lcm_block_size 建立公共边界。确认一次运行的精确配置，需要读取各组最终 spec 和启动日志。

## 5. KDA 单层状态页如何计算

GLM KDA 的头数 H=64，每头维度 D=128，卷积 kernel size K=4。令 T 为 get_state_shape 实际采用的有效分片数，S 为推测 token 数：

```text
recurrent shape = [H/T, D, D]
conv 元素数 = (3×H×D/T) × (K-1+S)

KDA 原始页字节数
  = (H/T)×D×D×recurrent_dtype_bytes
  + (3×H×D/T)×(K-1+S)×conv_dtype_bytes
```

系数 3 对应 Q、K、V 三路卷积历史。默认 recurrent dtype 的 auto 分支选择 FP32；conv dtype 由模型 dtype 和 mamba_cache_dtype 决定。

示例：T=8、S=0、conv BF16、recurrent FP32：

```text
recurrent = 8×128×128×4 = 524,288 B
conv      = 3072×3×2   =  18,432 B
合计                    542,720 B
```

若 S=1，conv 为 24,576 B，合计为 548,864 B。若 recurrent 改 BF16、分片数改变或推测配置改变，应重新计算。

KDA 一页保存一个边界状态，不能再乘 1152 token。总分配容量还取决于保留的状态 block/checkpoint 数量。有效分片数应以代码传入值为准，不应不加核实地等同于启动参数 TP。

以上 T=8、S=0 是解释公式的示例，未确认就是 PR A5 实测配置。

## 6. 大槽、小槽的计算与用途

Ascend 将物理页统一为两个大小类别：

```text
main_page_size  = max(SFA/MLA 主缓存页, KDA 状态页)
small_page_size = max(Indexer K 页, Indexer tail 页)
```

取最大值时同时考虑现有页大小和未 padding 的真实需求；某些带 scale 的格式还需要进一步对齐。最后把同类成员的 page_size_padded 设置为统一值。

PR 的 A5 实测：

| 类别 | 共享成员 | block_stride |
|---|---|---:|
| 大槽 | SFA 主缓存与不同 KDA 组的成员 | 608,256 B |
| 小槽 | Indexer K 与 Indexer tail | 73,728 B |

这些数值与以下几何关系相符：

```text
SFA packed 页：1152 × 528 B = 608,256 B
BF16 Indexer 页：(1152/4) × 128 × 2 B = 73,728 B
```

Indexer 压缩比例为 4，向量维度为 128，缓存 spec 中 num_kv_heads=1，不能再乘查询头数 32。SFA 的 528 B 是 packed 内容字节数，不能当成 528 个 BF16 元素。

本地测试存在 head_size=528、dtype=int8、C8 主缓存的 spec，但未读取 PR 那次完整 A5 启动配置。因此上述分解解释数值来源，不据此断言当时所有量化与并行参数。

tail 原始页大小：

```text
2 × ring_capacity × 128 × 4 B
ring_capacity = 压缩比例 + speculative lookahead
```

示例 KDA 原始页 542,720 B 小于 608,256 B 时，补 65,536 B，使大槽物理页一致。其他配置下，KDA 未必小于 SFA。

## 7. group 与共享槽怎样对应

主干 34 个 KDA 层按最大连续 KDA 段长度 3 分为三个组，数量为 12、11、11：

```text
KDA 组0：0、4、8、…、40、44
KDA 组1：1、5、9、…、41
KDA 组2：2、6、10、…、42
Sparse 主干：3、7、11、…、43
```

历史组关联 SFA 主缓存和 Indexer K；tail 单独管理。MTP 等实际注册成员可能改变运行时成员数与槽配置。

分配器按成员序号建立共享大槽，例如槽0关联 Sparse 层3、KDA 层0、KDA 层1、KDA 层2。共享的是整份槽分配，不是把四层有效数据相加塞进同一页。

```text
同一大槽：
[页0][页1] … [页17：SFA层3] … [页42：KDA层0] …
```

各组有自己的 block 表，但共享物理槽的有效数据仍必须由统一分配规则避免 ID 冲突；独立 block 表不意味着可无约束重复分配同一个物理页。

## 8. block_pool 是否要求大小相同，一个 block 放几层

block_pool 主要管理空闲 block ID、引用计数和缓存映射。内存规划先固定每个槽的页容量和寻址规则，pool 再管理编号。

```text
大槽内：ID b → big_base   + b×608256
小槽内：ID b → small_base + b×73728
```

同一个槽内页大小必须符合固定步长；不同槽可以使用不同的页大小类别。不能把统一 pool 理解成所有 tensor 的页大小都相同。GLM-Ascend 使用专门规划逻辑支持这类共享布局，这不代表任意模型的混合缓存规划都没有统一页大小约束。

假设一个 KDA group 有 11 层，分配到 ID 42：

```text
层A槽：[0][1] … [42] …
层B槽：[0][1] … [42] …
……
层K槽：[0][1] … [42] …
```

逻辑上，这个 group 的 block 覆盖 11 层状态；物理上，是 11 个槽里的 11 页，不是一个 608,256 B 页里装 11 层。该组实际页容量为各成员页大小之和。

## 9. PR #1833 改了什么

设备布局由 vLLM/vLLM-Ascend 分配。PR 改变 UCM 的识别、寻址、复制和缓存格式隔离，没有重新分配显存，也没有对页内 N/H 维做转置。

旧 Ascend 路径支持 layer-major 变体，通常通过多层描述符 layer_stride > block_stride 识别。A5 描述符却使用 layer_stride=0，并可包含多个 group 的成员，旧路径无法注册。

新路径识别零步长别名，为各持久化成员建立复制列：

```text
复制地址 = 实际张量 block0 起点 + 所属组物理 block ID×block_stride
复制长度 = 该成员最终 spec.page_size_bytes
```

实际张量地址可以包含底层 storage 中的对齐偏移，不能仅凭描述符 offset 猜测。Indexer tail 属于请求局部环形状态，不进入外部前缀复制列。

CUDA BLHNC 的正层步长路径则可将同组连续层页合并成复制区间。Ascend BLNHC 零步长路径逐持久化成员处理，二者最终共用 HLA direct 按组传输。

最终版本还将 Ascend 持久化成员 dtype、页大小和复制顺序纳入落盘格式哈希，避免配置变化后误命中旧对象。

## 10. NPU → Cache → Posix 的布局与粒度

以下限定 HLA direct 和 Cache|Posix，其他 connector、layerwise 模式不能直接套用。

```text
NPU 各槽中的分散页
   ↓ 按地址矩阵与长度列表 gather
主机 Cache 中固定列布局的缓存对象
   ↓ pipeline 后端存储
Posix 文件

恢复方向：Posix/Cache → 按复制列 scatter → 新分配的 NPU 页
```

物理 block ID 是设备位置；外部对象使用前缀、组状态与格式信息生成的键。同一对象下次可以恢复到不同设备 ID。

地址矩阵每行对应一个传输对象，每列对应一个注册复制区间：

| 所属组 | SFA 列 | Indexer 列 | KDA组0列 | KDA组1列 |
|---|---|---|---|---|
| 历史注意力组 | 设备地址 | 设备地址 | 0 | 0 |
| KDA组0 | 0 | 0 | 设备地址 | 0 |
| KDA组1 | 0 | 0 | 0 | 设备地址 |

实际通常有多个层对应的列。tensor_size_list 固定每列长度；地址为 0 表示跳过设备复制，列大小仍保留。因此设备实际搬运字节数与整个对象的固定布局容量可能不同。空列不能理解成必然被清零。

```text
设备实际复制量 = 非零地址列长度之和
固定对象有效布局容量 = 全部列长度之和
物理 I/O 容量 = 按后端要求对齐后的对象容量
```

对象中的列偏移按列长度累计，不沿用设备 allocation 的间隙。页内原始字节顺序保持不变。

| 层次 | 粒度 |
|---|---|
| 设备基本复制区间 | 一个复制列；Ascend 别名路径通常对应单个持久化成员页 |
| 逻辑缓存单元 | 一个 group 的历史 block 或状态 checkpoint |
| HLA direct Store shard | 一个外部缓存对象，覆盖固定列布局 |
| task | 可批量包含多个对象 |
| Posix I/O | shard 对应的文件字节范围，底层可拆分 |

direct 注册使用 one shard per block，Store block_size == shard_size。这两个字段均以字节为单位。whole-block 不表示同时复制全部 group；只给当前组拥有的列填写设备地址。

Cache 命中可直接恢复；Posix 是后续存储层，落盘与淘汰时机由 pipeline 策略决定。Posix 使用 shard_size×shard.index 计算文件偏移。

## 11. 两种 padding 不要混淆

| padding | 位置 | 目的 |
|---|---|---|
| KDA/SFA 页统一 | 设备布局 | 统一共享物理槽规格 |
| Store I/O 对齐 | 主机及存储布局 | 满足后端对齐要求 |

PR 的一个 I/O 示例：

```text
列总长度 = 30,400,000 B
按4KiB对齐 = ceil(30,400,000/4096)×4096
            = 30,400,512 B
```

额外 512 B 不扩大从设备读取的列长度。这里的数值是 PR 的检视用例，不应直接当作 A5 所有 group 的固定对象大小。

## 12. 一次恢复的完整过程

1. 根据请求前缀、组类型和公共边界生成外部键。
2. 查询 Cache/Posix 中的对象。
3. vLLM 为各组分配目标物理 block ID。
4. HLA 根据 group ID、目标 block ID、列基址和 stride 生成地址矩阵。
5. 将当前组的非空列恢复到设备。
6. 等待必要传输完成，vLLM 使用恢复的缓存继续计算。

理解时始终区分 token 数、单成员页字节数、整对象字节数、物理 I/O 字节数。

## 13. 代码与参考资料

- [PR #1833](https://github.com/ModelEngine-Group/unified-cache-management/pull/1833)：A5 槽步长、布局前后对比、传输与测试说明。
- [官方模型配置](https://huggingface.co/zai-org/GLM-5.3-Flash/blob/main/config.json)：层分布、KDA heads/dim、Indexer 参数、MTP。
- [vLLM 平台默认值解析](https://docs.vllm.ai/en/stable/api/vllm/platforms/index.html)。
- 本地 `C:\github项目\lc-codebase\vllm\vllm\config\cache.py`：DEFAULT_BLOCK_SIZE。
- 本地 `vllm/vllm/model_executor/layers/mamba/mamba_utils.py`：kda_state_shape、kda_state_dtype。
- 本地 `vllm-ascend/vllm_ascend/models/glm5next/cache_config.py`：分组、页统一、共享槽描述符。
- 本地 `vllm-ascend/vllm_ascend/models/glm5next/kv_cache.py`：Indexer spec、tail 容量。
- 本地 `vllm-ascend/vllm_ascend/core/kv_cache_interface.py`：原始页字节公式。
- 本地 `unified-cache-management/ucm/integration/vllm/hla_connector.py`：_packed_descriptor_ranges、_build_packed_block_first_layout、extract_block_addrs、direct 注册。
- 本地 `unified-cache-management/ucm/store/posix/cc/trans_queue.cc`：文件读写与 shard 偏移。
- 同目录 `glm53-flash-kv-layout.html`：配套布局示意。

验证范围：代码静态阅读与 PR 资料核对，没有在本机执行 NPU 实验。A2/A5 精度验证属于 PR 作者报告；本地代码可能随仓库更新，与 PR head 不完全相同。
