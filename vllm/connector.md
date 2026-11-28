# vLLM 中的 UCM Connector

本文基于本地 UCM 提交 `531f8084`。模型名用于举例，实际分派取决于 vLLM 生成的 `KVCacheConfig`、运行平台和 UCM 配置。

## 三个文件各管什么

| 文件 | 实际实现 | 负责的缓存类型 | 默认行为 |
| --- | --- | --- | --- |
| `ucm_connector.py` | `UCMConnector` 对外入口；`UCMLayerWiseConnector` 和 `UCMDirectConnector` 是通用实现 | 常规 GQA、普通 MLA，以及有专用布局处理的部分 Indexer 模型。通用实现也包含 Shared Indexer、MiniMax-M3 等布局适配。 | 普通路径默认尝试 layerwise。关闭后选择 Direct。已有的 CUDA Indexer 规则可覆盖这两个加载开关。 |
| `hla_connector.py` | `UCMHybridLinearAttentionConnector` 和 `UCMHybridLinearAttentionLayerWiseConnector` | 同一模型含 Full Attention 和 `MambaSpec(align)` 状态，例如兼容布局下的 GLM-5.3-Flash、部分 Qwen 混合线性注意力模型。两类缓存可以位于不同 tensor 分配。 | 满足两个 layerwise 开关时尝试 HLA layerwise。CUDA 类平台回退 HLA direct，Ascend 可走 HLA layerwise。HLA direct 默认同步，最终仍受 CUDA Indexer 规则和显式 async 配置影响。 |
| `hma_connector.py` | `UCMFAWAConnector` | DeepSeek-V4 类 Full Attention + Window Attention 混合缓存，包含长程缓存、SWA 和需按布局处理的附属状态。 | 匹配 FAWA 时优先选择它，按组整存整取。默认同步，可用请求级 async；已有 CUDA Indexer 规则也可能启用 async。 |

`SupportsHMA` 是 vLLM 的混合缓存管理能力接口；HLA 和 FAWA 都实现它。文件名 `hma_connector.py` 对应 UCM 的 FAWA 实现。

## 默认开关与分派顺序

| 开关 | 缺省值 | 作用 |
| --- | --- | --- |
| `use_layerwise` | `true` | 通用分支优先逐层；HLA 也用它决定是否尝试逐层。FAWA 始终用组级传输。 |
| `hybrid_linear_attention_layerwise` | `true` | HLA 的额外逐层开关，只有 `use_layerwise=true` 才参与分派。 |
| `use_request_async_load` | `false` | 在支持该能力的 Direct、HLA direct、FAWA 上启用请求级异步加载。具体请求还须有外部缓存命中。 |

普通生产分派先检查 FAWA，再检查 HLA，再走 CP 或通用路径。Lite、诊断和 mock 有各自分支。HLA 用 spec 判断 Full Attention 和 Mamba align；FAWA 的 GPU 探测识别 `SlidingWindowMLASpec`，Ascend 探测识别 `AscendSlidingWindowMLASpec`。因此 DeepSeek-V4.1 Flash 能否进入 FAWA，要看目标镜像生成的实际 spec。仅用 `MLAAttentionSpec` 加 window manager 表达滑窗的布局，不一定满足当前探测。

**CUDA Indexer 的基线例外**：`_apply_cuda_indexer_io_config()` 在分派前按层名的完整路径组件匹配 `indexer` 或 `index_cache`。命中时要求 PP=1，并把 `use_layerwise` 设为 `false`、`use_request_async_load` 设为 `true`。当前分支保留这条旧规则，未将检测扩大到所有多组缓存、所有 Mamba 状态或所有 SWA。使用 `UCM_CONFIG_FILE` 时，开关写在 YAML 顶层，与 `ucm_connectors` 同级。

## 数据怎样存取

### 通用 UCM

- **Layerwise**：前向前提交首层加载；模型的 `wait_for_layer_load()` 等待当前层并推进后续层加载；`save_kv_layer()` 提交逐层保存，`wait_for_save()` 收尾。适合能在读缓存前触发正确 hook 的模型路径。
- **Direct**：按 block 恢复缓存，不依赖逐层等待。同步模式在 `start_load_kv()` 内等待；异步模式先提交 I/O，通过完成通知让调度器恢复请求。
- Common connector 与 cache layout 是两层概念。相同 connector 可以根据模型和 KV 配置选用不同的布局实现。

### HLA

- **分组**：Full Attention 组用前缀块哈希；Mamba align 组按状态恢复边界保存和查找。请求局部的环形尾缓存不作为历史前缀恢复。Scheduler 生成每组的 block ID，worker 按对应布局生成地址。
- **HLA direct**：按请求的各组恢复。GLM-5.3-Flash 的 CUDA BLHNC 适配将每组实际复制字节和物理 block 步长分开，并检查地址及边界。MLA 和 Indexer 根据同一组的 block ID 恢复，KDA 按状态组恢复。
- **HLA layerwise**：当前逐层实现使用 Ascend 原生实名 wait hook，以深度 2 预取。保存按 Full Attention 检查点划分窗口，收尾时补齐遗漏窗口。CUDA 类平台统一回退 HLA direct。这个限制只作用于 HLA layerwise，通用 layerwise 有自己的分派逻辑。

### FAWA

- **分组**：长程组保存前缀，窗口组保存恢复所需的窗口尾部。被标记为不传输或按模型策略重放的临时组保留组编号，但不进入对应 Store 的恢复计划。
- **整组传输**：按 FA 和 WA 的组、块大小及对齐关系生成加载和保存计划。同步时在 forward 前等待；请求级异步时，等该请求的 Store 任务终止后向 vLLM 上报完成或失败。
- FAWA 的窗口范围和重放逻辑与 HLA 的线性状态边界不同，两个实现分别维护各自的组映射。

## 怎样看实际跑的是哪条路径

1. 看启动时的 `KVCacheConfig` 和具体 connector 类名。出现 `Layerwise mode is not supported on CUDA; falling back to direct mode` 就是 HLA 的 CUDA 门控。
2. 搜 `Request-async loading enabled for ...`，重点看 EngineCore 的日志。类名确认传输粒度，该日志确认请求级 async 开启。两条日志可以同时出现。
3. 看请求是否有 `hit external > 0`。外部查询命中只说明 Store 有记录。若引擎在 GPU 槽位分配时就失败，尚未验证实际恢复或精度。

## 源码入口

- [CUDA Indexer 选路和配置覆盖](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L102)
- [通用 Direct 与 HLA/FAWA 分派](../../lc-codebase/unified-cache-management/ucm/integration/vllm/ucm_connector.py#L4111)
- [HLA 布局识别](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L1802)
- [HLA layerwise 平台门控](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hla_connector.py#L3322)
- [FAWA 布局识别](../../lc-codebase/unified-cache-management/ucm/integration/vllm/hma_connector.py#L1073)
