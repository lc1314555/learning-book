# vLLM 0.34.0 → 0.35.0 变化与 UCM 适配分析

> 核对日期为 2026-12-14。vLLM 对比两个正式标签。vLLM Ascend 部分为开发主线预评估。本文基于源码静态分析，未运行 GPU 或 NPU 推理测试。

## 1. 结论与版本基线

**当前 UCM 的常规和 Lite Connector 路径无法直接使用原生 vLLM 0.35.0。** 两条路径都在选择模型对应的 Connector 前导入 HLA 模块。该模块引用了新版已经删除的类型，所以普通 Full Attention 模型也可能在初始化阶段失败。修复导入后，还要处理缓存组结构、Mamba 状态、Block ID 映射和投机推理哈希。

| 仓库 | 对比基线 | 范围 |
|---|---|---|
| vLLM | [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0)（`62d4bc3c`）→ [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)（`4cc0dd4c`） | [正式标签差异](https://github.com/vllm-project/vllm/compare/v0.34.0...v0.35.0) |
| vLLM Ascend | 本地 `origin/releases/v0.34.0` 与主线的共同祖先 `c8602a87` → [主线快照](https://github.com/vllm-project/vllm-ascend/tree/95a30ef09df6193e3cc301751151a22f527f7b21) `95a30ef09` | 上游只查到 `v0.34.0rc1` 和 0.34 发布分支，未查到 0.35 正式标签或发布分支。主线部分改动可能已回合到 0.34 |
| UCM | [0.11.0，提交 349e2a23](../../lc-codebase/unified-cache-management/version.ini) | 本地 version.ini 声明 vLLM 和 Ascend 均支持 0.30.0、0.32.0、0.34.0，尚未列入 0.35.0 |

本文 UCM 源码链接按本机 `learning-book` 与 `lc-codebase` 同级的目录结构编写，行号对应上述快照。

| Git 差异范围 | 文件数 | 新增行 | 删除行 |
|---|---:|---:|---:|
| vLLM 全仓库 | 5,217 | 520,479 | 111,354 |
| vLLM 的 `vllm/` | 2,559 | 236,606 | 57,771 |
| Ascend 分叉点至主线的 `vllm_ascend/` | 530 | 50,261 | 13,254 |

## 2. 升级范围与优先级

vLLM 0.35 还涉及模型增删、Attention 与 MoE 内核、量化、权重传输、启动性能、服务端 API 和可观测性。部署时注意 Mamba1 模型及 `--mamba-cache-mode`、`--disable-cascade-attn` 等参数已移除。PD 分离方面，NIXL 扩展了流水线并行 Prefill 拉取能力，Mooncake 改进了故障检测及传输引擎共享。完整清单见 [0.35 发布说明](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)。

| 优先级 | UCM 影响 | 判断依据 |
|---|---|---|
| P0 | HLA 导入、HMA/HLA 缓存组解析、Mamba 字段访问 | 已确认上游删除类型或字段，执行相关代码就会失败 |
| P0 | 传输组下标和原始 Group ID 对应关系 | 正确性风险，须逐个回调核实是否已过滤 |
| P1 | Lookahead Hash、最终缓存容量、调度器 Patch | 默认行为或生命周期发生变化，需回归 |
| P1 | Ascend 特殊布局、LayerWise 时序、并行分片 | 主线预评估，须在 NPU 上验证 |
| P2 | 异步轮询、Encoder Cache 新能力 | 可分阶段启用，新增接口本身不要求全部重写 |

## 3. KV Cache 结构重构

对照 [0.34 kv_cache_interface.py](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py) 和 [0.35 kv_cache_interface.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_interface.py)。该文件新增 269 行、删除 990 行。迁移重点是分别读取每层的物理布局和整组的 Block 分配策略。

### 3.1 导入阶段就会触发的问题

[hla_connector.py 第 23 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L23) 从 `vllm.v1.kv_cache_interface` 导入 `FullAttentionSpec` 和 `UniformTypeKVCacheSpecs`。新版该模块不再提供这两个名称，也移除了 `SlidingWindowSpec`。原生环境预计首先报 `ImportError`。

- [常规路径第 4290 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4290) 先导入 HLA 和 HMA，再调用 `can_handle_kv_cache_config()` 决定走哪条路径。
- [Lite 路径第 4253 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4253) 同样在分派前导入这些模块。
- 耗时监控分支在常规导入之前返回，不能用该分支启动成功证明普通 Connector 已兼容。

### 3.2 从单个 Spec 迁移到每层 Spec

| 关注点 | 0.34 | 0.35 |
|---|---|---|
| 缓存组 | `KVCacheGroupSpec` | `KVCacheGroup` |
| 层规格 | `group.kv_cache_spec`，可能包装多层 | `group.kv_cache_specs`，以层名为键的字典 |
| Block 大小 | 从旧 Spec 提取 | 组块表使用 `group.block_size` |
| 分配行为 | 依赖具体 Spec 类型推断 | `group.manager_config.manager_cls` 和 `params` |
| 布局与分片 | 依赖旧 Spec 字段 | 逐层 Spec、[KVCacheLayout](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/kv_cache_layout.py)、`dcp_sharded`、`host_resident` |

将单数属性改成复数后，返回值是字典。直接取首层可能丢失同组不同层的布局差异。将 `FullAttentionSpec` 别名设为 `AttentionSpec` 也无法区分不同分配策略。

| UCM 位置 | 要检查的逻辑 |
|---|---|
| [HLA 148](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L148)、[476](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L476) | 逐层解析规格，保留层名 |
| [HLA 377](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L377)、[1034](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L1034) | 状态组角色和前缀缓存资格 |
| [HLA 2119](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L2119)、[4689](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L4689) | 混合模型识别及 Block Size |
| [HMA 89](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L89)、[228](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L228) | Full Attention 与滑动窗口组的分类 |
| [cache_config.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/cache_config.py) | 最终容量、组大小与注册范围 |

### 3.3 Mamba 状态缓存

[上游 #63830](https://github.com/vllm-project/vllm/pull/63830) 移除旧模式参数。新版 `MambaSpec` 仍存在，但不再包含 `mamba_cache_mode`、`num_speculative_blocks`、`num_prefill_checkpoint_blocks` 和 `prefill_checkpoint_alignment`。

[HLA 第 166 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L166) 通过 `spec.mamba_cache_mode == "align"` 判断状态组。[公共 Patch 第 125 行](../../lc-codebase/unified-cache-management/ucm/integration/vllm/patch/common/kv_cache_get_free_block.py#L125) 也读取旧字段，需要确认新版本是否加载该补丁。

迁移时参照 [MambaManager](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/single_type_kv_cache_manager.py)，结合管理器、前缀缓存开关和实际 checkpoint 规则判断。保留 PLE、compressed、raw_key 等特殊角色的处理。不要给缺失字段统一补上 `"align"`，否则可能误用状态哈希或错误处理空块。测试时重点核对状态保存点、恢复位置和实际命中长度。

### 3.4 区分原始组、可传输组与可做前缀缓存的组

新版提供 `transfer_group_ids`、`transfer_groups`、`prefix_cacheable_group_ids`、`prefix_cacheable_groups`、`transfer_group_index_by_layer` 和 `select_transfer_block_ids()`。

假设原始组为 0、1、2，组 1 是无需外部传输的临时缓存。若回调已过滤，传入的两组 Block ID 对应原始组 0、2。直接用 `enumerate()` 得到的 0、1 索引全部组，会把原始组 2 的数据写到组 1。此例说明潜在风险，尚未在真实请求中复现。

逐个核对分配、加载、保存、结束回调的入参。全量输入只筛选一次，已筛选输入按传输组顺序映射回原始 ID。保留原始组 ID、传输下标、前缀缓存资格、层名、Block Size 的对应关系。用非连续组 ID 做单测，并验证重载后的输出 Token。

## 4. KV Connector 行为变化

对照 [0.34 基类](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py) 与 [0.35 基类](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)。`SupportsHMA`、`KVConnectorMetadata` 和 `get_finished()` 仍保留。

| 接口 | 变化 | UCM 建议 |
|---|---|---|
| `supports_lookahead_block_hashes` | 默认 False → True | 明确声明已验证的能力，核对投机解码哈希 |
| `on_kv_cache_ready()` | 新增，允许延后完成注册 | 对照最终容量检查 Store 注册 |
| `supports_transfer_polling` | 新增，默认 False | 初期关闭，单独做性能测试 |
| `only_restores_canonical_kv` | 新增，默认 False | 检查持久化数据能否完整恢复必要状态 |
| `requests_sliding_window_replay` | 新增，默认 False | 核对 SWA 恢复是否需要重放 |

### 4.1 Lookahead Hash

[request_hasher.py](../../lc-codebase/unified-cache-management/ucm/integration/vllm/request_hasher.py) 有独立的 Hash 生成逻辑。对 MTP、EAGLE 分别比较候选 Token 接受和拒绝后的哈希边界、已提交 Token 数、实际命中长度和多模态额外键。首轮可显式保持旧能力声明，验证正确性和投机接受率后再决定是否开启。

### 4.2 最终容量与内存注册

0.34 在 CUDA 和 ROCm 上默认启用可扩展 KV Cache。0.35 增加缓存最终定容后的回调。常见顺序为分配缓存、调用 `register_kv_caches()`、预热与图捕获、最终定容、调用 `on_kv_cache_ready()`、开始服务。Elastic EP 延迟预热场景顺序可能不同。

记录初次注册与最终定容时的地址、字节长度、Block 数和逐层范围。若发生变化，再决定是否延迟或更新 Store 和 RDMA 注册。回调必须在有限时间内返回，避免阻塞引擎启动。

### 4.3 异步传输轮询

[上游 #69701](https://github.com/vllm-project/vllm/pull/69701) 允许模型执行线程在 Step 之间高频查询传输结果。开启前核对 [普通 Connector](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L3251)、[HMA](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L3062)、[HLA](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L3797) 的完成上报路径。

验证空请求集合、重复轮询不重复上报、加载失败只报告一次、Worker Metadata 增量返回和线程非阻塞。测量传输完成至重新调度的等待时间、TTFT 和 CPU 占用，再判断收益。

## 5. 调度器与多模态缓存

[SchedulerOutput](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/sched/output.py) 将 `scheduled_encoder_input_stats` 替换为 `iteration_details`，移除该结构中的 `num_invalid_spec_tokens`，增加 `has_pending_kv_transfers`、`has_structured_output_spec_decode`、`encoder_cache_events` 和 `encoder_cache_epoch`。部分数据类启用 `slots=True`，应检查动态属性写入和依赖 `__dict__` 的代码。

检查 [补丁选择逻辑](../../lc-codebase/unified-cache-management/ucm/integration/vllm/patch/apply_patch.py)、[耗时监控 Connector](../../lc-codebase/unified-cache-management/ucm/integration/vllm/inference_duration_monitor_connector.py) 和指标补丁。旧版本 Patch 文件中出现旧字段并不代表新版会执行，需核对实际加载路径。

[EC Connector 基类](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/ec_transfer/ec_connector/base.py) 扩展了 `reset()`、`take_events()`、`on_new_request()`、`bind_encoder_cache_query()`、`requires_encoder_cache_readmission()`。结合 [UCM EC Connector](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_ec_connector.py)、[Worker](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ec/worker.py) 和 [指标](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ec/metrics.py)，验证多图请求、缓存复用与失效、重新入队、异步完成和事件统计。

## 6. Ascend 主线预评估

[Ascend 的 kv_cache_compat.py](https://github.com/vllm-project/vllm-ascend/blob/95a30ef09df6193e3cc301751151a22f527f7b21/vllm_ascend/core/kv_cache_compat.py) 为旧 Spec 提供兼容类型与转换逻辑。UCM 可以参考其设计，通用 Connector 应保持 GPU 环境可以独立加载。Ascend 自有兼容类不会自动修复 UCM 从原生 vLLM 模块导入旧名称的问题。

| 主线改动 | UCM 验证重点 |
|---|---|
| [#25285 共享布局注册](https://github.com/vllm-project/vllm-ascend/pull/25285)、[#25503 Prefill 命中边界](https://github.com/vllm-project/vllm-ascend/pull/25503) | 地址、注册长度、本地命中与外部命中是否重复计算 |
| [#24508 逐层写入分配](https://github.com/vllm-project/vllm-ascend/pull/24508)、[#25311 MLA 叠加 PCP 与 DCP](https://github.com/vllm-project/vllm-ascend/pull/25311) | 副本去重、写入 Rank、分片和 Block Size |
| [#25022 PP 层范围](https://github.com/vllm-project/vllm-ascend/pull/25022)、[#25870 PCPManager 与 Slot 类型](https://github.com/vllm-project/vllm-ascend/pull/25870) | 全局层号、本地层号、Slot 数据类型 |
| [#25614 QFA INT8 传输窗口](https://github.com/vllm-project/vllm-ascend/pull/25614) | Attention 前加载完成，计算后保存，跨 Stream 同步 |
| [#21643 Encoder Cache 分层卸载](https://github.com/vllm-project/vllm-ascend/pull/21643)、[#25842 设备与 HDK 条件](https://github.com/vllm-project/vllm-ascend/pull/25842) | 设备差异、延迟初始化和多模态缓存 |

在 NPU 上追踪 `start_load_kv()`、`wait_for_layer_load()`、`save_kv_layer()`、`wait_for_save()` 与 Attention 执行的先后关系。分别检查 Eager 和图模式，核实图捕获时的 IO、Tensor Shape、Stride、每块字节数和共享底层内存。待 [Ascend 正式标签](https://github.com/vllm-project/vllm-ascend/releases) 发布后重新比较，排除已回合到 0.34 的提交。

## 7. 建议实施顺序

1. **恢复启动。** 在 `ucm/integration/vllm/compat/` 集中封装不同版本的 Spec 访问，消除模块顶层对已删除类型的强依赖。先测试常规、Lite、Scheduler 和 Worker 初始化。
2. **恢复缓存语义。** 分开处理逐层布局、管理器分类、状态组和传输组索引。核对 Lookahead Hash、最终容量和旧补丁启用条件。
3. **验证设备与性能。** 完成 GPU/NPU 回归，再按实际通过的产品更新 `version.ini`。异步轮询和 EC 扩展单独评测。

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

## 8. 回归验收清单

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

