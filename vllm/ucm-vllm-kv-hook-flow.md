# UCM ↔ vLLM / vLLM-Ascend：外部存储 KV 存取的 Hook 点与函数调用流程

本文以 `ucm/integration/vllm` 为中心，梳理 vLLM 与外部存储之间 **KV 读（Load）/ 写（Dump）** 的全部 hook 点、调用方、被调方与数据流。

## 0. 代码版本与路径约定

| 缩写 | 仓库 | 分支 / 提交 |
|---|---|---|
| `UCM/` | `C:\github项目\lc-codebase\unified-cache-management` | `develop_lc_fix_sglang` @ `575a6d4` |
| `VLLM/` | `C:\github项目\lc-codebase\vllm` | `main` @ `c4f6d8c`（2026-11-24） |
| `ASCEND/` | `C:\github项目\lc-codebase\vllm-ascend` | `main` @ `9e3cc3d`（2026-11-16） |

- vllm 仓库没有 tag，`vllm/_version.py` 也不存在，无法从 git 直接确认版本号；vllm-ascend 代码里同时有 `0.32.0` / `0.33.0` 的分支（`vllm_version_is`）。下文按 issue #1856 的环境（vLLM 0.32.0 + vLLM-Ascend 0.32.0rc1，MRV2）描述。
- 本文所有行号都来自上述三个本地仓库的当前工作区。
- UCM 侧主文件是 `UCM/ucm/integration/vllm/ucm_connector.py`（4597 行），下文简称 `ucm_connector.py`。

---

## 1. 角色、类层次与接入方式

### 1.1 两个进程里的连接器实例

| 进程 | 实例 | 创建位置 |
|---|---|---|
| Scheduler（EngineCore） | `Scheduler.connector` | `VLLM/vllm/v1/core/sched/scheduler.py:187` → `KVConnectorFactory.create_connector(role=SCHEDULER)` |
| Worker（每个 TP/PP rank） | `kv_transfer_state._KV_CONNECTOR_AGENT` | `ASCEND/vllm_ascend/worker/worker.py:1297` → `ensure_kv_transfer_initialized` → `VLLM/vllm/distributed/kv_transfer/kv_transfer_state.py:86` |

如何判断某个方法属于哪个进程，见附录 A.1；`base.py` 全部方法的功能说明见附录 A。

### 1.2 类层次

```text
KVConnectorBase_V1                       VLLM/vllm/distributed/kv_transfer/kv_connector/v1/base.py:182
├─ UCMConnector  (外观/分发器)            ucm_connector.py:4043
│   ├─ UCMLayerWiseConnector             ucm_connector.py:3192   use_layerwise=true（默认）
│   │   └─ UCMCPConnector                ucm_connector.py:3609   PCP×DCP > 1
│   ├─ UCMDirectConnector                ucm_connector.py:1658   use_layerwise=false
│   ├─ UCMFAWAConnector / UCMHybridLinearAttentionConnector / UCMHLALiteConnector / UCMFAWALiteConnector
│   ├─ UCMMockConnector（hit_ratio）      ucm_connector.py:3846
│   ├─ UCMPDConnector                    ucm_connector.py:3807
│   └─ UCMLiteConnector                  ucm_connector.py:3894
└─ UCMConnectorV1  (vllm-ascend 包装)     ASCEND/vllm_ascend/distributed/kv_transfer/kv_pool/ucm_connector/connector.py:37
    └─ self._ucm_engine = UCMConnector(...)   同文件 :47-48
```

`UCMConnector.__init__`（`ucm_connector.py:4052-4232`）按 `kv_connector_extra_config` 选内部实现：`use_lite` → `use_inference_duration_monitor` → FAWA / HLA / `hit_ratio` / CP / `use_layerwise`（默认 True）/ direct。

### 1.3 Ascend 上有两条接入路径（容易混淆）

`KVConnectorFactory.get_connector_class`（`VLLM/vllm/distributed/kv_transfer/kv_connector/factory.py:105-143`）的优先级：

1. **配置里带 `kv_connector_module_path`** → 直接 import 该模块取同名类（`factory.py:115-124`）。填 `ucm.integration.vllm.ucm_connector` 时，得到的是 UCM 自己的 `UCMConnector`，**不经过** vllm-ascend 的 `UCMConnectorV1`。
2. **不带 `kv_connector_module_path`** → 查注册表。vllm-ascend 把 `UCMConnector` 注册为 `UCMConnectorV1`（`ASCEND/vllm_ascend/distributed/kv_transfer/__init__.py:133-137`），再由它包一层 UCM 的 `UCMConnector`。

UCM 的 E2E 测试框架走的是第 1 条（`UCM/test/common/online_inference_utils.py:163-168` 里带 `kv_connector_module_path`）。两条路径的 hook 语义一致，只是多一层转发。

`UCMConnectorV1` 的转发规则（`connector.py:50-69`）：UCM 外观类自己声明的方法直接调外观类；否则回落到 `self._ucm_engine.connector`（内部实现）。

---

## 2. 启动期：注册 KV cache 与建 Store

```text
EngineCore
├─ Scheduler.__init__
│   └─ KVConnectorFactory.create_connector(SCHEDULER)        VLLM/.../scheduler.py:187
│       └─ UCMConnector.__init__ → 内部实现.__init__          ucm_connector.py:4052 / 1671
│           ├─ RequestHasher(build_kv_hash_meta)              ucm_connector.py:1750 / 1757
│           ├─ _create_store(None)  ← 只用于 lookup           ucm_connector.py:1755 / 1894
│           └─ RankConsistencyManager                         ucm_connector.py:1762
│   └─ connector.bind_kv_cache_manager(kv_cache_manager)      VLLM/.../scheduler.py:398
│
└─ NPUWorker.initialize_from_config                          ASCEND/.../worker/worker.py:1281
    ├─ ensure_kv_transfer_initialized                        worker.py:1297
    │   └─ create_connector(WORKER) → UCMConnectorV1 → UCMConnector → 内部实现
    └─ model_runner.initialize_kv_cache                       worker.py:1301
        └─ NPUModelRunner.initialize_kv_cache                 ASCEND/.../worker/v2/model_runner.py:442
            └─ _initialize_kv_cache_upstream → super()        v2/model_runner.py:411-429
                └─ GPUModelRunner.initialize_kv_cache（已被 Ascend 替换）
                                                              ASCEND/.../patch/worker/patch_model_runner.py:27, 237
                    ├─ init_kv_cache(...)  分配 KV cache       patch_model_runner.py:193-201
                    └─ get_kv_connector(vllm_config, kv_caches_dict)
                                                              patch_model_runner.py:214
                        └─ ActiveKVConnector.__init__         VLLM/vllm/v1/worker/gpu/kv_connector.py:66
                            └─ connector.register_kv_caches(kv_caches_dict)   同文件 :72
                                └─ UCMConnectorV1.register_kv_caches         ASCEND/.../ucm_connector/connector.py:85
                                    └─ UCMConnector.register_kv_caches       ucm_connector.py:4404
                                        └─ UCMDirectConnector.register_kv_caches  ucm_connector.py:2012
```

`UCMDirectConnector.register_kv_caches`（`ucm_connector.py:2012-2065`）做的事：

| 步骤 | 位置 | 说明 |
|---|---|---|
| 保存 `self.kv_caches` | 2013-2018 | 稀疏场景下 `kv_caches` 的值可能是 `(kv_cache, k_hash)` |
| 选布局类 | 2028-2033 | `MiniMaxM3KVCacheLayout` → `SharedIndexerKVCacheLayout` → `KVCacheLayout` |
| 构造布局 | 2034-2039 | 产出 `base_ptrs`、`block_stride_lists`、`buffer_sizes`、`tensor_size_lists` |
| `create_device()` | 2045 | NPU / CUDA 设备抽象 |
| `_create_store(kv_cache_layout=...)` | 2052 → 1894 | 把 `tensor_size_list`（1920）、`gpu_kv_buffer_addrs/sizes`（1946-1963）、`shard_size`、`block_size` 写进 Store 配置，再 `UcmConnectorFactoryV1.create_connector`（1994） |
| CPU 亲和性 | 2057-2062 | `os.sched_setaffinity` |

PP 场景还有一次握手：`EngineCore._set_kv_connector_handshake_metadata`（`VLLM/vllm/v1/engine/core.py:959-979`）→ `Worker.get_kv_connector_handshake_metadata`（`VLLM/vllm/v1/worker/gpu_worker.py:910-936`）→ `UCMConnector.get_handshake_metadata`（`ucm_connector.py:4584`，仅 `_is_pp` 时返回）→ scheduler 侧 `set_xfer_handshake_metadata_pp_aware`（4590）。

---

## 3. 每个 step 的总览时序

### 3.1 Layerwise 模式（`use_layerwise=true`，默认）：同步 Load + 逐层 Dump

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler 进程<br/>(UCMConnector SCHEDULER)
    participant X as Executor / KVOutputAggregator
    participant R as NPUModelRunner (MRV2)
    participant C as UCMConnector (WORKER)
    participant T as UcmKVStoreBaseV1

    Note over S: schedule()
    S->>T: lookup_on_prefix(block_ids)  [get_num_new_matched_tokens]
    S->>S: build_connector_meta() → UCMConnectorMetadata
    S->>X: SchedulerOutput(kv_connector_metadata, has_sync_kv_loads=True)
    X->>R: execute_model(scheduler_output)
    R->>C: handle_preemptions(metadata)
    R->>C: bind_connector_metadata(metadata)
    R->>C: start_load_kv(forward_context, **kwargs)
    C->>T: load_data(block_ids, shard=[L0], ptrs[L0])
    loop 每个 attention layer
        R->>C: wait_for_layer_load(layer_name)
        C->>T: wait(task[L_i])
        C->>T: load_data(block_ids, shard=[L_i+1], ptrs[L_i+1])
        R->>R: attention forward（读写 paged KV）
        R->>C: save_kv_layer(layer_name, kv_layer, attn_metadata)
        C->>T: dump_data(block_ids, shard=[L_i], ptrs[L_i], event)
    end
    R->>C: finish_forward()
    R->>C: post_forward(finished_req_ids)
    C->>T: check(task) / wait(task)   [wait_for_save]
    C-->>R: KVConnectorOutput
    R-->>X: ModelRunnerOutput
    X->>X: KVOutputAggregator.aggregate()
    X->>S: update_from_output()
    S->>S: update_connector_output() + _update_from_kv_xfer_finished()
```

### 3.2 Direct 模式（`use_layerwise=false`）：异步 Load + 步末一次性 Dump

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler 进程
    participant X as Executor
    participant R as NPUModelRunner
    participant C as UCMConnector (WORKER)
    participant T as UcmKVStoreBaseV1

    Note over S: schedule()
    S->>T: lookup_on_prefix()
    S->>S: get_num_new_matched_tokens() → (ext_tokens, load_async=True)
    S->>S: update_state_after_alloc() → _pending_async_load_dispatches
    S->>S: request.status = WAITING_FOR_REMOTE_KVS
    S->>X: SchedulerOutput（含异步 load 计划，has_sync_kv_loads=False）
    X->>R: execute_model()
    R->>C: handle_preemptions() / bind_connector_metadata()
    Note over R: 本 step 不为该请求做 forward
    R->>C: post_forward(finished_req_ids)
    R->>C: start_load_kv()   ← 在 forward 之后提交
    C->>T: load_data(block_ids, shard=[0], ptrs, prerequisite_handle=event)
    C->>T: check(task) → 完成则 wait(task)
    C-->>R: finished_recving
    R-->>X: ModelRunnerOutput
    X->>S: update_from_output()
    S->>S: _update_from_kv_xfer_finished() → finished_recving_kv_req_ids
    Note over S: 下一 step：_handle_blocked_waiting_request → _update_waiting_for_remote_kv → 重新调度
    S->>X: SchedulerOutput（need_load=False，只有新 token 的 dump）
    X->>R: execute_model()
    R->>C: bind → forward（wait_for_layer_load / save_kv_layer 均为空实现）
    R->>C: post_forward() → wait_for_save()
    C->>T: dump_data(全部层，shard=[0]) + check/wait
```

---

## 4. Scheduler 侧 hook 详解

| # | vLLM hook | vLLM 调用点 | UCM 入口 | UCM 内部实现 | 作用 |
|---|---|---|---|---|---|
| 1 | `get_num_new_matched_tokens(request, num_computed_tokens)` | `VLLM/vllm/v1/core/sched/scheduler.py:1160-1164` | `ucm_connector.py:4339` | `ucm_connector.py:2310-2461` | 算块 hash、向 Store 查询前缀命中、返回可加载 token 数 |
| 2 | `update_state_after_alloc(request, blocks, num_external_tokens)` | `scheduler.py:1536-1540`（首次）、`scheduler.py:3321-3323`（deferred load） | `ucm_connector.py:4395` | `ucm_connector.py:2463-2520` | direct 模式登记异步 load 的块映射；layerwise 直接 return（2466） |
| 3 | `build_connector_meta(scheduler_output)` | `scheduler.py:1789` → `scheduler.py:1821` | `ucm_connector.py:4415` | `ucm_connector.py:2581-2680` | 产出 `UCMConnectorMetadata`，把每个请求切成 load / dump 两组块 |
| 4 | `get_loaded_kv_cache_group_ids(request)` | `scheduler.py:1498`（`skip_zeroing_group_ids`） | 未实现 | 基类默认 `base.py:558-566` | UCM 用默认的 prefix-cacheable 组 |
| 5 | `get_external_cache_hit_sources(request, n)` | `scheduler.py:1554` | 未实现 | 基类默认 `base.py:603-619` | 命中来源统计 |
| 6 | `request_finished(request, block_ids)` / `request_finished_all_groups(...)` | `scheduler.py:3583` / `scheduler.py:3587` | `ucm_connector.py:4533` / `4521` | `ucm_connector.py:3076-3093` | 有未完成 dump 时返回 `True`，让 vLLM 延迟释放块 |
| 7 | `update_connector_output(kv_connector_output)` | `scheduler.py:2695` → `scheduler.py:3775` | `ucm_connector.py:4560` | `ucm_connector.py:3052-3074` | 处理 worker 上报的 load 失败：missing → 回退重算并补 dump；其他 → 放弃缓存该请求 |
| 8 | `get_kv_connector_stats()` / `take_events()` / `reset_cache()` / `shutdown()` | `scheduler.py:2707` / `2740` / `3427` / `3517` | `ucm_connector.py:4290`（stats） | — | stats 走 UCM 指标；events / reset / shutdown 走基类默认 |

### 4.1 `get_num_new_matched_tokens`（`ucm_connector.py:2310`）

```text
2317  清理上一次查询留下的异步状态
2331  ucm_block_ids = self.request_block_hasher(request)        # 每个 block 一个 bytes key
2355  persist_token_threshold 过滤
2369  计算 lookup 起点（支持从上次命中处续查）
2386  self._lookup_all_stages(external_block_ids)                 # → 2220 → _lookup_one_stage 2260
        └─ RankConsistencyManager.lookup_on_prefix                rank_consistency.py:115
            └─ store.lookup_on_prefix(block_ids)                  ucmstore_v1.py:81
2413  self._prefetch_direct_hit_key_hotness(...)                  # → store.prefetch  ucmstore_v1.py:122
2431  external_hit_tokens = external_hit_blocks * block_size
2437  _get_full_hit_recompute_tokens()：保证留出重算 token，避免 FULL cudagraph
2452  记录 RequestMeta(ucm_block_ids, hbm_hit_block_num, total_hit_block_num, ...)
2460  load_async = (not use_layerwise) and external_hit_tokens > 0
2461  return external_hit_tokens, load_async
```

vLLM 拿到返回值后（`scheduler.py:1168-1236`）：`ext_tokens is None` → 本轮跳过该请求；随后按 `load_kv_async` 决定同步（`has_sync_kv_loads = True`，`scheduler.py:1599-1601`）还是异步（`request.status = WAITING_FOR_REMOTE_KVS`，`scheduler.py:1568-1572`）。

### 4.2 `build_connector_meta`（`ucm_connector.py:2581`）

- 新请求（`scheduled_new_reqs`）：`_generate_dispatch_meta(..., need_load=request_id not in self._async_load_req_ids)`（2607-2612）。
- 已缓存请求（`scheduled_cached_reqs`）：分 chunked prefill（只 dump）、被抢占恢复（按新请求处理）。
- `_generate_dispatch_meta`（2522-2579）按注释里的三段布局切分：

  ```text
  | local_computed (HBM 命中) | external_computed (LOAD) | new_block (DUMP) |
  hbm_hit_block_num            total_hit_block_num          token_processed
  ```

- 异步 load 的计划在 2672 合并进来（`self._pending_async_load_dispatches`）。
- 返回 `UCMConnectorMetadata(requests_dispatch_meta, preempted_req_ids)`（2677）。

`RequestDispatchMeta`（`ucm_connector.py:444`）的字段：`load_block_ids=(ucm_ids, vllm_ids)`、`dump_block_ids=(ucm_ids, vllm_ids)`、`dump_block_start`、`load_async`。

---

## 5. Worker 侧 hook 详解

### 5.1 调用骨架

```text
NPUModelRunner.execute_model                          ASCEND/.../worker/v2/model_runner.py:660
├─ get_kv_transfer_group().handle_preemptions(meta)   v2/model_runner.py:676-679
└─ super().execute_model  = GPUModelRunner.execute_model
    ├─ kv_connector.pre_forward(...)                  VLLM/vllm/v1/worker/gpu/model_runner.py:2177 / 2201
    │   └─ ActiveKVConnector.pre_forward              VLLM/vllm/v1/worker/gpu/kv_connector.py:86
    │       ├─ handle_preemptions(meta)               :97   → ucm_connector.py:4443 → 2932
    │       ├─ bind_connector_metadata(meta)          :98   → ucm_connector.py:4430 → 2823（layerwise 3340）
    │       └─ if has_sync_kv_loads: _start_load_kv() :103-105
    │           └─ connector.start_load_kv(fwd_ctx, **kwargs)  :129-138 → ucm_connector.py:4456 → 2692 / 3356
    ├─ 模型前向（每个 attention layer 内部）
    │   ├─ connector.wait_for_layer_load(layer_name)  → ucm_connector.py:4474 → 2800 / 3386
    │   └─ connector.save_kv_layer(layer_name, kv_layer, attn_metadata)
    │                                                → ucm_connector.py:4488 → 2855 / 3450
    ├─ kv_connector.finish_forward()                  model_runner.py:2221（基类空实现）
    └─ kv_connector.post_forward(finished_req_ids, defer_finalize)
        │                                              model_runner.py:2317 / 2391 / 2515
        └─ ActiveKVConnector.post_forward             gpu/kv_connector.py:147
            ├─ if _pending_load_kwargs: _start_load_kv()   :153-154   ← 异步 load 在这里提交
            ├─ wait_for_save()                             :158  → ucm_connector.py:4510 → 2949 / 3497
            ├─ get_transfer_results(finished_req_ids)      :159  → ucm_connector.py:4547 → 基类 → get_finished 3155
            ├─ get_block_ids_with_load_errors()            :163  → ucm_connector.py:4573 → 3027
            ├─ get_kv_connector_stats()                    :164  → ucm_connector.py:4290
            ├─ get_kv_connector_kv_cache_events()          :165  → 基类 None
            ├─ build_connector_worker_meta()               :166  → ucm_connector.py:4556 → 3039
            └─ clear_connector_metadata()                  :173  → ucm_connector.py:4564 → 3023
```

补充：

- 有投机解码时 `defer_finalize=True`，`wait_for_save()` / `clear_connector_metadata()` 延后到 `finalize_step()`（`model_runner.py:2476`，`gpu/kv_connector.py:180-184`）。
- 本 step 没有 token 时走 `no_forward`（`model_runner.py:1896 / 1953` → `gpu/kv_connector.py:186-194`）：仍然 `pre_forward` + `post_forward`，只是不跑模型。
- `handle_preemptions` 在 MRV2 会被调用两次（Ascend 覆写里一次、`pre_forward` 里一次）。UCM 的实现（`ucm_connector.py:2932-2947`）只是 flush 被抢占请求的 pending dump 并 `finish_dump`，幂等。
- UCM 未实现 `finish_forward`、`on_kv_cache_ready`、`unregister_kv_caches`、`restore_kv_caches`、`set_host_xfer_buffer_ops`、`get_kv_connector_kv_cache_events`，全部走基类默认（空）。

### 5.2 attention 层里的 hook 点（三种来源）

| 路径 | hook 位置 | 说明 |
|---|---|---|
| vLLM 标准 `Attention` | `VLLM/vllm/model_executor/layers/attention/attention.py:603 / 623` → `unified_attention_with_output`（`:838-840` 上的 `@maybe_transfer_kv_layer`）→ `VLLM/vllm/model_executor/layers/attention/kv_transfer_utils.py:51 / 57` | 入口 `wait_for_layer_load(layer_name)`，出口 `save_kv_layer(layer_name, kv_cache, attn_metadata)`；`attn_metadata is None` 或 `not connector.has_connector_metadata()` 时跳过 |
| vLLM-Ascend 自研 attention（MLA / SFA / DSA） | `ASCEND/vllm_ascend/attention/utils.py:571`（`wait_for_kv_layer_from_connector`）、`:585`（`maybe_save_kv_layer_to_connector`）；调用点 `mla_v1.py:2415/3276/3428/3474`、`sfa_v1.py:2089/2146/2240`、`dsa_v1.py:2390/2407/2434` | 语义同上；`attn_metadata` 取自 `get_forward_context().attn_metadata` |
| MiniMax-M3 稀疏层 | `UCM/ucm/integration/vllm/patch/v0260/vllm_ascend/minimax_m3_kv_transfer_patch.py:30-53` | 包住 `MiniMaxM3SparseAttention._run_sparse_attention` 与 `_run_fused_sparse_attention`（`ASCEND/vllm_ascend/models/minimax_m3/minimax_m3.py:469 / 504`），先 wait 再跑、跑完再 save |

MiniMax-M3 的两类层走不同来源：

- Dense 层用 vLLM 标准 `Attention`（`minimax_m3.py:921`、`956`）→ `@maybe_transfer_kv_layer`。
- 稀疏层用 `MiniMaxM3SparseAttention`（`minimax_m3.py:208`），`forward`（`:545`）走 `torch.ops.vllm.minimax_m3_fused_sparse_forward` 或 `minimax_m3_sparse_forward` 两条自定义算子路径 → UCM patch 在算子内部包 hook。CUDA 侧对应 `UCM/ucm/integration/vllm/patch/v0271/vllm/minimax_m3_kv_transfer_patch.py`。

### 5.3 Layerwise 的三个核心 hook

**`start_load_kv`**（`ucm_connector.py:3356-3384`）

```text
3359  遍历 metadata.request_meta，取出 load 的 (ucm_block_ids, vllm_block_ids)
3367  非 rank0 且非 MLA：store_block_ids 用本 rank 的 hasher 重算
3371  total_ptrs = kv_cache_layout.extract_block_addrs(vllm_block_ids, layer_first=True)
        → 形状 (n_layers, n_blocks, n_ptrs)                ucm_connector.py:722-738
3379  只提交第 0 层：_submit_request_load_tasks_for_layer(first_layer_id, 0, ...)
        └─ RankConsistencyManager.submit_load               rank_consistency.py:153-190
            └─ store.load_data(block_ids, shard_indices, ptrs, prerequisite_handle=0)
                                                             ucmstore_v1.py:171
```

**`wait_for_layer_load(layer_name)`**（`ucm_connector.py:3386-3448`）

```text
3396  layer_tasks = self.load_tasks.pop(current_layer_id)   # 先 pop，避免 MTP/回滚重复 wait
3403  wait_load(task)  → store.wait(task)                   rank_consistency.py:192 / ucmstore_v1.py:216
3408  失败：_record_load_error + mark_failed + _failure_req_ids
3429  提交下一层 _submit_request_load_tasks_for_layer(next_layer_id, ...)
```

**`save_kv_layer(layer_name, kv_layer, attn_metadata)`**（`ucm_connector.py:3450-3495`）

```text
3464  同一 batch 内重复访问的层只 dump 一次（_dumped_layer_ids）
3471  收集 dump 的 (ucm_block_ids, vllm_block_ids)
3488  _submit_layerwise_dump_task(layer_id, ...)
        ├─ 首次调用时 extract_block_addrs(total_vllm_block_ids, layer_first=True)   3253
        ├─ layer_ptrs = dump_total_ptrs[local_layer_id]                              3259
        ├─ shard_indexs = [layer_id] * n_blocks（PP 时用 local row）                   3260-3261
        ├─ event_handle = _get_event_handle()                                        3262 → 2803
        └─ submit_dump → store.dump_data(block_ids, shard_indices, ptrs, event_handle)
                                                                 rank_consistency.py:247 / ucmstore_v1.py:194
```

**`wait_for_save`**（`ucm_connector.py:3497-3514`）：给每个 pending dump 任务补记起始时间，然后 `_poll_pending_dump_tasks()`（2891：`store.check(task)`，完成后再 `wait_dump`），并把本 step 有 dump 的请求记入 `_async_dump_req_ids`。

### 5.4 Direct 的三个核心 hook

| hook | 位置 | 行为 |
|---|---|---|
| `start_load_kv` | 2692-2798 | `extract_block_addrs(vllm_block_ids)`（2733）得到 `(n_blocks, n_ptrs)` → `submit_load`（2740）。同步 load 立即 `wait_load`（2782）；异步 load 记入 `_pending_load_tasks`（2752），等 `get_finished` 轮询 |
| `wait_for_layer_load` / `save_kv_layer` | 2800 / 2855 | 都是 `pass`，不做逐层流水 |
| `wait_for_save` | 2949-3014 | 一次性收集本 step 所有 dump 的块，`extract_block_addrs`（2985）+ `submit_dump`（2991），`shard_indexs` 全 0（2989）；随后 `_poll_pending_dump_tasks` |
| `get_finished` | 3155-3179 | `_poll_pending_load_tasks()`（3117）→ `_poll_load_task`（3095）→ `check_load` / `wait_load` → `finished_recving`；同时收尾已完成请求的 dump，返回 `finished_sending` |

### 5.5 Worker → Scheduler 的回传

```text
ActiveKVConnector.post_forward → KVConnectorOutput          gpu/kv_connector.py:156-174
  └─ ModelRunnerOutput.kv_connector_output
      └─ KVOutputAggregator.aggregate(outputs, output_rank)   VLLM/vllm/distributed/kv_transfer/kv_connector/utils.py:147-268
          ├─ finished_sending / finished_recving 需所有 rank 都报齐（_expected_finished_count）
          └─ kv_connector_worker_meta.aggregate(other)        utils.py:221-230 → UCMWorkerMetadata.aggregate  ucm_connector.py:1634
              └─ Scheduler.update_from_output                  VLLM/.../scheduler.py:2334
                  ├─ invalid_block_ids → _handle_invalid_blocks      scheduler.py:2375-2384
                  └─ _update_from_kv_xfer_finished                    scheduler.py:2695 → 3765
                      ├─ connector.update_connector_output(...)       scheduler.py:3775
                      ├─ finished_recving → finished_recving_kv_req_ids / _free_blocks
                      └─ finished_sending → _free_blocks
```

`UCMWorkerMetadata`（`ucm_connector.py:1613`）携带 `load_failed_reqs`、`missing_reqs`、`missing_blocks`、`dump_succeeded_blocks`、`pp_rank`。

---

## 6. 地址计算：Layout → Store

UCM 忽略 hook 传进来的 `kv_layer` 张量，所有地址都由布局元数据算出：

```text
KVCacheLayout.extract_block_addrs(vllm_block_ids, layer_first)   ucm_connector.py:722-738
├─ direct：   block_id * block_stride + base_ptr           → (n_blocks, n_ptrs)
└─ layerwise：block_stride[layer] * block_id + base_ptr[layer] → (n_layers, n_blocks, n_ptrs)
```

| 模式 | `shard_indexs` | 传入 Store 的 `ptrs` 形状 |
|---|---|---|
| direct | 全 0（`ucm_connector.py:2735 / 2989`） | `(n_blocks, n_ptrs)` |
| layerwise | `[layer_id] * n_blocks`（`3260-3261 / 3310-3311`） | `(n_blocks, n_ptrs)`，取自 layer-first 数组的某一行 |

Store 接口（`UCM/ucm/store/ucmstore_v1.py`）：

| 方法 | 行 | 用途 |
|---|---|---|
| `lookup_on_prefix` | 81 | scheduler 侧查前缀命中 |
| `prefetch` | 122 | 命中 key 的热度/预取 |
| `load_data(block_ids, shard_index, dst_addr, prerequisite_handle)` | 171 | 按设备指针 Load |
| `dump_data(block_ids, shard_index, src_addr, prerequisite_handle)` | 194 | 按设备指针 Dump |
| `check(task)` / `wait(task)` | 226 / 216 | 非阻塞轮询 / 阻塞等待 |

`RankConsistencyManager`（`UCM/ucm/integration/vllm/rank_consistency.py:89`）包在 Store 外面，负责跨 rank 一致性：`submit_load`（153）、`wait_load`（192）、`check_load`（205）、`submit_dump`（224）、`wait_dump`（254）、`finish_dump`（269）、`update_worker_meta`（290）、`apply_worker_meta`（301），并把 `StoreNotFoundError` 归类成 missing。

> issue #1856 的根因就在布局层：`MiniMaxM3KVCacheLayout._segment`（`ucm_connector.py:1372-1389`）把 `block_stride` 写成 `copy_size`，K/V 交错时算错块地址。

---

## 7. UCM 对 vLLM / vLLM-Ascend 的 patch（会改变 hook 时序）

入口：`UCM/ucm/integration/vllm/patch/boot_patch.py` 用 `VllmImportTrigger` 拦截 `import vllm`，模块执行完后调 `apply_all_patches()`（`boot_patch.py:13-21`）。`apply_patch.py:214` 要求环境变量 `ENABLE_UCM_PATCH=1`，否则全部跳过。

| patch 文件 | 目标 | 对存取流程的影响 |
|---|---|---|
| `v0230/vllm/v2_preemption_order_patch.py` | `GPUModelRunner.execute_model` | 在 `execute_model` 开头先调 `handle_preemptions`，早于 V2 改写 KV 块（清零 / CoW / Mamba copy） |
| `v0210/vllm_ascend/mamba_copy_order_patch.py` | `vllm.v1.worker.mamba_utils.preprocess_mamba` | 把 `do_mamba_copy_block` 提前到 `start_load_kv` 之前，避免覆盖刚 Load 的数据 |
| `v0300/vllm_ascend/balance_sync_kv_load_patch.py` | `vllm_ascend.patch.platform.patch_balance_schedule.BalanceScheduler.schedule` | metadata 里若有同步 load，把 `has_sync_kv_loads` 置 True，保证 `start_load_kv` 在 forward 之前 |
| `v0260/vllm_ascend/minimax_m3_kv_transfer_patch.py` | `MiniMaxM3SparseAttention._run_sparse_attention` / `_run_fused_sparse_attention` | 给 M3 稀疏层补上 `wait_for_layer_load` / `save_kv_layer` |
| `v0271/vllm/minimax_m3_kv_transfer_patch.py` | CUDA `MiniMaxM3SparseAttention.forward` | 同上（CUDA） |
| `load_failure_patch.py` | `Scheduler._handle_invalid_blocks` | 多 KV 组下按 fail 策略处理 load 失败 |
| `v0300/multi_connector_handshake_patch.py` | `MultiConnector` | 补齐子连接器的握手元数据 |
| `ucm_connector_registration_patch.py` | `vllm_ascend.distributed.kv_transfer.register_connector` | 补注册 `UCMConnectorV1` 类名别名（0.18–0.26） |
| `bind_memory_patch.py` / `cpu_binding_*` / `engine_core_startup_shutdown_patch.py` | — | 与存取时序无关 |

---

## 8. Hook 速查表（全部 hook 一览）

| 侧 | vLLM 接口（`base.py`） | vLLM 调用方 | UCM 外观 | UCM 内部实现 | 备注 |
|---|---|---|---|---|---|
| S | `get_num_new_matched_tokens` :568 | `scheduler.py:1160` | 4339 | 2310 | 查 Store 前缀 |
| S | `update_state_after_alloc` :621 | `scheduler.py:1536 / 3321` | 4395 | 2463 | direct 登记异步 load |
| S | `build_connector_meta` :647 | `scheduler.py:1821` | 4415 | 2581 | 生成 `UCMConnectorMetadata` |
| S | `request_finished` :696 | `scheduler.py:3583` | 4533 | 3076 | 返回 True = 延迟释放块 |
| S | `request_finished_all_groups` :109 | `scheduler.py:3587` | 4521 | 3086 | HMA 路径 |
| S | `update_connector_output` :686 | `scheduler.py:3775` | 4560 | 3052 | 处理 load 失败 |
| S | `get_kv_connector_stats` :506 | `scheduler.py:2707` | 4290 | — | UCM 指标 |
| W | `register_kv_caches` :333 | `gpu/kv_connector.py:72` | 4404 | 2012 | 建布局 + 建 Store |
| W | `handle_preemptions` :379 | `v2/model_runner.py:679`、`gpu/kv_connector.py:97` | 4443 | 2932 | flush 被抢占请求的 dump |
| W | `bind_connector_metadata` :290 | `gpu/kv_connector.py:98` | 4430 | 2823 / 3340 | 绑定 metadata，必要时记录 NPU event |
| W | `has_connector_metadata` :324 | `kv_transfer_utils.py:47` | 4447 | 基类 | attention hook 的开关 |
| W | `start_load_kv` :386 | `gpu/kv_connector.py:135 / 138` | 4456 | 2692 / 3356 | 提交 Load |
| W | `wait_for_layer_load` :403 | `kv_transfer_utils.py:51`；`attention/utils.py:582` | 4474 | 2800 / 3386 | 等本层 Load 完成 |
| W | `save_kv_layer` :417 | `kv_transfer_utils.py:57`；`attention/utils.py:599` | 4488 | 2855 / 3450 | 提交本层 Dump |
| W | `finish_forward` :371 | `gpu/kv_connector.py:142` | 未实现 | — | 空 |
| W | `wait_for_save` :439 | `gpu/kv_connector.py:158 / 183` | 4510 | 2949 / 3497 | 轮询 / 提交 Dump |
| W | `get_finished` :451 | `gpu/kv_connector.py:159`（经 `get_transfer_results` :469） | 4541 | 3155 | 上报收发完成 |
| W | `get_block_ids_with_load_errors` :479 | `gpu/kv_connector.py:163` | 4573 | 3027 | 失败块 id |
| W | `build_connector_worker_meta` :529 | `gpu/kv_connector.py:167` | 4556 | 3039 | `UCMWorkerMetadata` |
| W | `clear_connector_metadata` :303 | `gpu/kv_connector.py:173 / 184` | 4564 | 3023 | 解绑 + 释放 event |
| W | `shutdown` :499 | `kv_transfer_state.py:96` | 4550 | 3181 | 等完所有异步 load |

（S = Scheduler 侧，W = Worker 侧；UCM 列只写 `ucm_connector.py` 行号。）

---

## 9. 关键断点建议

| 想看什么 | 断点位置 |
|---|---|
| 是否命中外部缓存、命中多少 | `ucm_connector.py:2386`（`_lookup_all_stages`）、`scheduler.py:1160` |
| 同步还是异步加载 | `ucm_connector.py:2460`；`scheduler.py:1599`（`has_sync_kv_loads`） |
| 本 step 的 load / dump 计划 | `ucm_connector.py:2677`（`build_connector_meta` 返回处） |
| Load 提交与地址 | `ucm_connector.py:2733`、`3371`（`extract_block_addrs`）；`rank_consistency.py:179`（`load_data`） |
| Dump 提交与地址 | `ucm_connector.py:3259`、`2985`；`rank_consistency.py:247`（`dump_data`） |
| 每层 hook 是否被调用 | `kv_transfer_utils.py:51 / 57`；`attention/utils.py:582 / 599`；`minimax_m3_kv_transfer_patch.py:44 / 46` |
| 异步 load 何时完成 | `ucm_connector.py:3125`（`_poll_load_task`）、`3159`（`get_finished`） |
| 块延迟释放 | `ucm_connector.py:3081`（`request_finished`）、`scheduler.py:3789`（`_free_blocks`） |
| load 失败回退 | `ucm_connector.py:3059`（`update_connector_output`） |

---

## 10. 容易混淆的点

1. **两条接入路径**：`kv_connector_module_path` 决定是否经过 vllm-ascend 的 `UCMConnectorV1`（见 1.3）。
2. **`start_load_kv` 的时机**：layerwise 在 forward 之前（`pre_forward`），direct 在 forward 之后（`post_forward`）。开关是 `SchedulerOutput.has_sync_kv_loads`（`VLLM/vllm/v1/core/sched/output.py:305`，由 `scheduler.py:1599-1601` 设置）。
3. **`kv_layer` 参数不被使用**：`save_kv_layer` 收到的 `kv_layer` 只是占位，UCM 用布局元数据算地址，所以布局类算错就会读写错位置。
4. **`get_finished` vs `get_transfer_results`**：vLLM 调的是 `get_transfer_results`（`gpu/kv_connector.py:159`），默认实现内部再调 `get_finished`（`base.py:473`）。
5. **`request_finished` 返回 True**：表示 UCM 还在异步 dump，vLLM 暂不释放该请求的块，直到 `get_finished` 在 `finished_sending` 里报回该请求（`scheduler.py:3789-3792`）。
6. **`handle_preemptions` 可能被调两次**（MRV2 的 Ascend 覆写 + `pre_forward`），UCM 实现幂等。
7. **UCM 未实现的 hook**：`finish_forward`、`on_kv_cache_ready`、`unregister_kv_caches`、`restore_kv_caches`、`set_host_xfer_buffer_ops`、`get_kv_connector_kv_cache_events`、`take_events`、`on_new_request`、`may_load_async`、`has_pending_block_frees`、`reset_cache`，均走基类默认。

---

## 附录 A：`KVConnectorBase_V1` 接口全解

`VLLM/vllm/distributed/kv_transfer/kv_connector/v1/base.py` 共 870 行，核心是 `KVConnectorBase_V1`（`:182`）。同一个连接器类会在两个进程里各建一个实例，状态不共享：Scheduler 进程一个，Worker 进程（每个 TP/PP rank）一个。

第 8 节只列了 UCM 相关的 21 个 hook；本附录列出 `base.py` 的全部方法，以及各自的功能、调用方和所属进程。

### A.1 如何判断一个方法属于哪个进程

有四种办法，可靠性依次递增。

#### 1. 看文件里的分区注释（最快，但不完全准）

- 文件开头 docstring（`base.py:6-40`）分 "Scheduler-side" 和 "Worker-side" 两段列出了方法名。
- 类体内有两个横幅：`# Worker-side methods`（`base.py:279-281`）和 `# Scheduler-side methods`（`base.py:539-541`）。

这个分区只是约定，有例外：`shutdown`（`:499`）和 `get_kv_connector_stats`（`:506`）写在 Worker 区，但 Scheduler 也会调。

#### 2. 看 `KVConnectorRole` 和实例创建点

`KVConnectorRole`（`base.py:140-145`）的注释直接写明：

```python
class KVConnectorRole(enum.Enum):
    # Connector running in the scheduler process
    SCHEDULER = 0
    # Connector running in the worker process
    WORKER = 1
```

| 进程 | 创建点 | 存成 |
|---|---|---|
| Scheduler | `VLLM/vllm/v1/core/sched/scheduler.py:187-191` `create_connector(role=KVConnectorRole.SCHEDULER)` | `Scheduler.connector` |
| Worker | `VLLM/vllm/distributed/kv_transfer/kv_transfer_state.py:86-90` `create_connector(role=KVConnectorRole.WORKER)` | 进程级全局 `_KV_CONNECTOR_AGENT` |

Worker 侧实例由 `VLLM/vllm/v1/worker/gpu_worker.py:987` 或 `ASCEND/vllm_ascend/worker/worker.py:1297` 触发。工厂函数的注释（`VLLM/vllm/distributed/kv_transfer/kv_connector/factory.py:76-83`）也写了两类实例的职责边界。

#### 3. 看调用方代码在哪个目录（最可靠）

- **Scheduler 侧**：只有 `VLLM/vllm/v1/core/sched/scheduler.py` 里的 `self.connector.xxx(...)`，共 20 处。
- **Worker 侧**：`vllm/v1/worker/` 和 `vllm/model_executor/layers/attention/` 里的 `get_kv_transfer_group().xxx(...)`（8 处直接调用）或 `self.kv_connector.xxx(...)`（集中在 `VLLM/vllm/v1/worker/gpu/kv_connector.py`）。

一句话：**谁拿 `self.connector`，谁是 Scheduler；谁拿 `get_kv_transfer_group()`，谁是 Worker。**

#### 4. 运行时判断

`self._role`（`base.py:273`）和 `role` 属性（`base.py:276`）。UCM 里就有按角色分叉的例子：`UCMDirectConnector.__init__`（`ucm_connector.py:1749-1760`）在 Scheduler 侧建用于 lookup 的 Store，在 Worker 侧记录 device/rank 并建 `UCMWorkerMetadata`。

### A.2 Worker 侧方法

带 ★ 的是抽象方法，子类必须实现。`gpu/kv_connector.py` 指 `VLLM/vllm/v1/worker/gpu/kv_connector.py`，`kv_transfer_utils.py` 指 `VLLM/vllm/model_executor/layers/attention/kv_transfer_utils.py`，`attention/utils.py` 指 `ASCEND/vllm_ascend/attention/utils.py`。

| 方法 | 行 | 调用方 | 功能 |
|---|---|---|---|
| `get_mem_pool_context` | 283 | `gpu_worker.py:992` | 返回自定义内存池上下文；`None` 表示用引擎默认池 |
| `bind_connector_metadata` | 290 | `gpu/kv_connector.py:98` | 绑定 Scheduler 下发的本 step 元数据 |
| `clear_connector_metadata` | 303 | `gpu/kv_connector.py:173 / 184` | 前向结束后解绑 |
| `_get_connector_metadata` | 311 | 连接器内部 | 取当前绑定的元数据，未绑定则断言失败 |
| `has_connector_metadata` | 324 | `kv_transfer_utils.py:47`；`attention/utils.py:579 / 596` | attention 层 hook 的开关 |
| `register_kv_caches` | 333 | `gpu/kv_connector.py:72` | KV cache 分配完后注册（拿指针、建 Store） |
| `on_kv_cache_ready` | 343 | `VLLM/vllm/v1/worker/worker_base.py:163` | 延迟注册的收尾，必须在有限时间内返回 |
| `unregister_kv_caches` | 355 | `gpu_worker.py:375 / 421`；`extensible_kv_cache.py:793` | sleep 前撤销注册 |
| `restore_kv_caches` | 360 | `gpu_worker.py:410`；`extensible_kv_cache.py:760` | wake 后重做注册 |
| `set_host_xfer_buffer_ops` | 364 | `gpu/kv_connector.py:73` | 注入 host↔device 拷贝算子 |
| `finish_forward` | 371 | `gpu/kv_connector.py:142` | 通知"模型本 step 不再读 KV" |
| `reset_capture_state` | 375 | `gpu/kv_connector.py:145`；`gpu/model_runner.py:1231` | 重置 capture 图期间被改动的状态 |
| `handle_preemptions` | 379 | `gpu/kv_connector.py:97`；`ASCEND/.../worker/v2/model_runner.py:679` | 抢占或块被回收前，处理在途的异步 save |
| ★ `start_load_kv` | 386 | `gpu/kv_connector.py:135 / 138` | 开始加载 KV（可异步） |
| ★ `wait_for_layer_load` | 403 | `kv_transfer_utils.py:51`；`attention/utils.py:582` | 阻塞直到某层 Load 完成 |
| ★ `save_kv_layer` | 417 | `kv_transfer_utils.py:57`；`attention/utils.py:599` | 开始保存某层 KV（可异步） |
| ★ `wait_for_save` | 439 | `gpu/kv_connector.py:158 / 183` | 提交 save 并做必要同步，每 step 一次（含空 step） |
| `get_finished` | 451 | 经 `get_transfer_results` 间接调用 | 返回 (发送完成, 接收完成) 的请求 id |
| `get_transfer_results` | 469 | `gpu/kv_connector.py:159` | 一次性返回发送完成、接收完成、接收失败 |
| `get_block_ids_with_load_errors` | 479 | `gpu/kv_connector.py:163` | 上报加载失败的块 id |
| `shutdown` | 499 | `kv_transfer_state.py:96` | 进程退出时收尾（Scheduler 也调 `scheduler.py:3517`） |
| `get_kv_connector_stats` | 506 | `gpu/kv_connector.py:164` | 指标（Scheduler 也调 `scheduler.py:2707`） |
| `get_kv_connector_kv_cache_events` | 510 | `gpu/kv_connector.py:165` | 采集本区间的 KV cache 事件 |
| `get_handshake_metadata` | 517 | `gpu_worker.py:923` | Worker → Scheduler 的带外握手元数据 |
| `build_connector_worker_meta` | 529 | `gpu/kv_connector.py:167` | Worker → Scheduler 的本 step 元数据 |

**Worker 侧的功能**：拿 KV cache 指针做实际的搬运。前向开始前接收 Scheduler 的计划（bind），前向中按层做 Load 等待和 Dump 提交，前向结束后做同步并把结果报回 Scheduler。

### A.3 Scheduler 侧方法

| 方法 | 行 | 调用方 | 功能 |
|---|---|---|---|
| `bind_kv_cache_manager` | 543 | `scheduler.py:398` | 绑定 Scheduler 的 cache manager |
| `bind_gpu_block_pool` | 548 | `base.py:546` | 绑定 GPU block pool（引用计数、遍历前缀缓存） |
| `get_loaded_kv_cache_group_ids` | 558 | `scheduler.py:1498 / 3653` | 本次 Load 恢复了哪些 KV 组（用于跳过清零） |
| ★ `get_num_new_matched_tokens` | 569 | `scheduler.py:1161` | 外部缓存还能提供多少 token；返回 `None` 表示"还没查完，稍后再问" |
| `get_external_cache_hit_sources` | 603 | `scheduler.py:1554 / 3331` | 按来源（HOST/DISK/P2P）拆分命中数 |
| ★ `update_state_after_alloc` | 622 | `scheduler.py:1536 / 3321` | 块分配后更新状态；异步 Load 时可能被调两次 |
| ★ `build_connector_meta` | 648 | `scheduler.py:1821` | 生成本 step 下发给 Worker 的元数据；调用即重置内部状态 |
| `on_new_request` | 666 | `scheduler.py:3131` | 新请求进入时记账 |
| `may_load_async` | 674 | `scheduler.py:2837` | 该请求是否可能异步加载（需足够廉价） |
| `update_connector_output` | 686 | `scheduler.py:3775` | 消化 Worker 上报的结果 |
| `request_finished` | 696 | `scheduler.py:3583` | 请求结束、块释放前调一次；返回 `True` 表示由连接器接管块的异步释放 |
| `register_finished_partial_tail` | 717 | `scheduler.py:3571` | 结束时登记 partial tail 的来源 |
| `take_events` | 730 | `scheduler.py:2740` | 取走新产生的 KV cache 事件 |
| `has_pending_block_frees` | 739 | `scheduler.py:911` | 是否有待释放的块（影响抢占决策） |
| `has_pending_push_work` | 743 | `scheduler.py:3368` | 是否有 push 模式的工作需要引擎继续空转 |
| `get_finished_count` | 796 | `VLLM/vllm/distributed/kv_transfer/kv_connector/utils.py:145` | 期望的完成计数（默认 `world_size`） |
| `set_xfer_handshake_metadata` | 817 | `base.py:840` | Scheduler 接收 Worker 的握手元数据 |
| `set_xfer_handshake_metadata_pp_aware` | 828 | `VLLM/vllm/v1/engine/core.py:979` | 同上，键为 `(pp_rank, tp_rank)` |
| `reset_cache` | 858 | `scheduler.py:3427` | 重置连接器内部缓存 |

另有 `SupportsHMA.request_finished_all_groups`（`base.py:109`），由 `scheduler.py:3587` 调用，属于 Scheduler 侧。

**Scheduler 侧的功能**：只做决策，不碰 KV 张量。回答"外部缓存能命中多少"，决定加载哪些块、卸载哪些块，把计划打包成 `KVConnectorMetadata` 下发，再消化 Worker 报回的结果。

### A.4 不分侧或两边都会用到的

| 方法 | 行 | 说明 |
|---|---|---|
| `role` | 276 | 当前实例角色，两边都用 |
| `supports_divergent_local_hybrid_hits` | 190 | 能力声明，Scheduler 读（`scheduler.py:671`） |
| `requires_kv_delivery` | 217 | Scheduler 读（`scheduler.py:211`） |
| `supports_lookahead_block_hashes` | 199 | 类方法，创建 Scheduler 连接器时检查（`factory.py:64`） |
| `kv_cache_access` | 207 | 类方法，决定 KV cache 分配方式（`factory.py:150`、`config/kv_transfer.py:200`） |
| `supports_sleep_mode` | 229 | 类方法（`config/vllm.py:1352`） |
| `only_restores_canonical_kv` | 234 | 类方法（`kv_connector/utils.py:126`） |
| `requests_sliding_window_replay` | 244 | 类方法（`models/deepseek_v4/compressor.py:63`） |
| `get_required_kvcache_layout` | 756 | 类方法（`kv_connector/utils.py:109`） |
| `requires_piecewise_for_cudagraph` | 775 | 类方法（`config/vllm.py:2099`） |
| `build_kv_connector_stats` | 808 | 类方法，指标重建（`kv_connector/v1/metrics.py:72`） |
| `build_prom_metrics` | 845 | 类方法（`kv_connector/v1/metrics.py:167`） |

`@classmethod` 是在类上调用，不依赖实例，所以不属于任何一侧的"进程内状态"。

### A.5 文件里的其他类和辅助定义

| 定义 | 行 | 用途 |
|---|---|---|
| `CopyBlocksOp` | 75 | host↔device 拷贝算子的类型别名 |
| `KVConnectorTransferResults` | 90 | `get_transfer_results` 的返回值 |
| `SupportsHMA` | 102 | 混合内存分配器能力标记；`request_finished_all_groups`（109）是 Scheduler 侧抽象方法 |
| `KVConnectorRole` | 140 | 角色枚举 |
| `KVConnectorHandshakeMetadata` | 148 | 带外握手元数据基类 |
| `KVConnectorMetadata` | 156 | Scheduler → Worker 的元数据基类（UCM 的 `UCMConnectorMetadata` 继承它） |
| `KVConnectorWorkerMetadata` | 164 | Worker → Scheduler 的元数据基类；`aggregate`（175）在聚合各 rank 输出时调用 |

### A.6 必须实现的抽象方法

| 侧 | 方法 | 行 |
|---|---|---|
| Worker | `start_load_kv` | 386 |
| Worker | `wait_for_layer_load` | 403 |
| Worker | `save_kv_layer` | 417 |
| Worker | `wait_for_save` | 439 |
| Scheduler | `get_num_new_matched_tokens` | 569 |
| Scheduler | `update_state_after_alloc` | 622 |
| Scheduler | `build_connector_meta` | 648 |
| Scheduler（声明支持 HMA 时） | `request_finished_all_groups` | 109 |
| Worker（自定义 worker 元数据时） | `KVConnectorWorkerMetadata.aggregate` | 175 |

### A.7 一个 step 的调用顺序

**Scheduler 进程**：`get_num_new_matched_tokens`（新请求）→ `get_loaded_kv_cache_group_ids`（异步 Load 时）→ `update_state_after_alloc` → `get_external_cache_hit_sources` → `build_connector_meta` →（Worker 返回后）`update_connector_output` →（请求结束）`request_finished`。

**Worker 进程**：`handle_preemptions` → `bind_connector_metadata` → `start_load_kv` → 逐层 `wait_for_layer_load` / 前向 / `save_kv_layer` → `finish_forward` → `wait_for_save` → `get_transfer_results` → `build_connector_worker_meta` → `clear_connector_metadata`。

两个进程之间只靠两种对象通信：Scheduler → Worker 用 `KVConnectorMetadata`（放在 `SchedulerOutput.kv_connector_metadata`），Worker → Scheduler 用 `KVConnectorOutput`（放在 `ModelRunnerOutput.kv_connector_output`，由 `KVOutputAggregator` 聚合各 rank）。

### A.8 自己验证某个方法属于哪一侧

```powershell
# Scheduler 侧调用点
rg -n "self\.connector\.[a-z_]+\(" C:\github项目\lc-codebase\vllm\vllm\v1\core\sched\scheduler.py

# Worker 侧调用点
rg -n "get_kv_transfer_group\(\)\.[a-z_]+\(|self\.kv_connector\.[a-z_]+\(" `
   C:\github项目\lc-codebase\vllm\vllm\v1\worker `
   C:\github项目\lc-codebase\vllm\vllm\model_executor\layers\attention
```

如果某个方法在两边都搜得到（比如 `shutdown`、`get_kv_connector_stats`），说明两个进程都会调，实现时要按 `self._role` 区分。
