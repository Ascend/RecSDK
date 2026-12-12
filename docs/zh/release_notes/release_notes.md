# Rec SDK 26.3.0 版本说明书

## 关键特性

Rec SDK 26.3.0 版本核心要点如下：

- 要点1：tf_rec_v1、tf_rec_v2 组件发布至 PyPI 源，支持通过 pip 直接安装；
- 要点2：torch_rec_v2 新增 TorchRec v1.6.0/v1.7.0 适配，FBGEMM 算子改由 fbgemm-ascend 的 Python 侧 NPU 适配提供，移除 Rec SDK 原有 monkey patch 方式；
- 要点3：新增推荐推理组件 KVCacheManager（recsys_kvcache_manager），面向生成式推荐（如 HSTU）推理场景提供 KV Cache 的缓存、存储与查询能力；
- 要点4：构建基于统一内存池的稀疏训练框架，支持稀疏池构建、分布式训练与梯度校验、训推共享可见性及通信原语，支撑生成式推荐强化学习后训练；
- 要点5：《推荐全栈介绍》资料新增 ops-df 仓库说明；
- 要点6：配套 CANN 9.3.0、Ascend HDK 26.3.0、TorchNPU 26.3.0。

## 版本配套说明

### 产品版本信息

| 字段 | 取值 |
| --- | --- |
| 产品名称 | Rec SDK |
| 产品版本 | 26.3.0 |
| 版本类型 | Release版本 |
| 维护周期 | 参考[维护策略](https://gitcode.com/Ascend/RecSDK#torch_rec_v1-框架维护策略) |

### 相关产品版本配套说明

**表 1**  Rec SDK软件版本配套表

| Rec SDK | CANN版本 | Ascend HDK版本 | TorchNPU版本 |
| --- | --- | --- | --- |
| 26.3.0 | 9.3.0 | 26.3.0 | 26.3.0 |

### 与操作系统/数据库配套说明

Rec SDK 26.3.0 镜像支持操作系统：Ubuntu 22.04、openEuler 22.03（x86_64 / aarch64）。

## 版本兼容性说明

> [!NOTE]
>
> 本节表格中“/”表示不可配套，“Y”表示可配套。
>
> 软件版本兼容性是指产品软件版本升级时，其他关联软件不需要联动升级或打补丁，仍然可以支持已有功能。
>
> Rec SDK Torch（torch_rec_v1）：升级至 26.3.0 后需重新编译 torchrec_npu 和自定义算子相关包。
>
> Rec SDK Torch（torch_rec_v2）：升级至 26.3.0 后需重新编译 torchrec_npu（或安装 TorchRec v1.6.0/v1.7.0 适配包），并安装配套的 fbgemm-ascend。
>
> Rec SDK TensorFlow（tf_rec_v1/tf_rec_v2）：已发布至 PyPI 源，升级时可通过 pip 直接安装。

### Atlas A2/A3系列产品

**表 2**  Rec SDK与CANN版本兼容

<table style="table-layout: fixed; width: 611px"><colgroup>
<col style="width: 156px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Rec SDK</th>
    <th colspan="5">CANN版本</th>
  </tr>
  <tr>
    <th>8.5.0</th>
    <th>9.0.0</th>
    <th>9.1.0</th>
    <th>9.2.0</th>
    <th>9.3.0</th>
  </tr></thead>
<tbody>
  <tr><td>7.3.0</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.0.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.1.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.2.0</td><td>/</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.3.0</td><td>/</td><td>/</td><td>/</td><td>Y</td><td>Y</td></tr>
</tbody>
</table>

**表 3**  Rec SDK与Ascend HDK版本兼容

<table style="table-layout: fixed; width: 611px"><colgroup>
<col style="width: 156px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Rec SDK</th>
    <th colspan="5">Ascend HDK版本</th>
  </tr>
  <tr>
    <th>25.5.0</th>
    <th>26.0.RC1</th>
    <th>26.1.0</th>
    <th>26.2.0</th>
    <th>26.3.0</th>
  </tr></thead>
<tbody>
  <tr><td>7.3.0</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.0.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.1.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.2.0</td><td>/</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.3.0</td><td>/</td><td>/</td><td>/</td><td>Y</td><td>Y</td></tr>
</tbody>
</table>

**表 4**  Rec SDK与TorchNPU版本兼容

<table style="table-layout: fixed; width: 611px"><colgroup>
<col style="width: 156px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Rec SDK</th>
    <th colspan="5">TorchNPU版本</th>
  </tr>
  <tr>
    <th>7.3.0</th>
    <th>26.0.0</th>
    <th>26.1.0</th>
    <th>26.2.0</th>
    <th>26.3.0</th>
  </tr></thead>
<tbody>
  <tr><td>7.3.0</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.0.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.1.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.2.0</td><td>/</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.3.0</td><td>/</td><td>/</td><td>/</td><td>Y</td><td>Y</td></tr>
</tbody>
</table>

### Ascend 950PR&950DT系列产品

**表 5**  Rec SDK与CANN版本兼容

<table style="table-layout: fixed; width: 520px"><colgroup>
<col style="width: 156px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Rec SDK</th>
    <th colspan="4">CANN版本</th>
  </tr>
  <tr>
    <th>9.0.0</th>
    <th>9.1.0</th>
    <th>9.2.0</th>
    <th>9.3.0</th>
  </tr></thead>
<tbody>
  <tr><td>26.0.0</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.1.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.2.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.3.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
</tbody>
</table>

**表 6**  Rec SDK与Ascend HDK版本兼容

<table style="table-layout: fixed; width: 520px"><colgroup>
<col style="width: 156px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Rec SDK</th>
    <th colspan="3">Ascend HDK版本</th>
  </tr>
  <tr>
    <th>25.7.RC1</th>
    <th>26.2.0</th>
    <th>26.3.0</th>
  </tr></thead>
<tbody>
  <tr><td>26.0.0</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.1.0</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.2.0</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.3.0</td><td>Y</td><td>Y</td><td>Y</td></tr>
</tbody>
</table>

**表 7**  Rec SDK与TorchNPU版本兼容

<table style="table-layout: fixed; width: 520px"><colgroup>
<col style="width: 156px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
<col style="width: 91px">
</colgroup>
<thead>
  <tr>
    <th rowspan="2">Rec SDK</th>
    <th colspan="4">TorchNPU版本</th>
  </tr>
  <tr>
    <th>26.0.0</th>
    <th>26.1.0</th>
    <th>26.2.0</th>
    <th>26.3.0</th>
  </tr></thead>
<tbody>
  <tr><td>26.0.0</td><td>Y</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.1.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.2.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
  <tr><td>26.3.0</td><td>/</td><td>Y</td><td>Y</td><td>Y</td></tr>
</tbody>
</table>
<!-- end id2 -->

## 版本使用注意事项

- tf_rec_v1（包名 `mx_rec`）、tf_rec_v2（包名 `tf_rec_v2`）已发布至 PyPI 源，可通过 pip 直接安装；安装前需完成 CANN、TensorFlow 等基础环境准备。
- KVCacheManager 为 26.3.0 新增推理组件；环境要求 CANN 9.2.0 及以上、Python 3.9 及以上（推荐 3.11）、PyTorch 2.10.0+cpu、TorchNPU 2.10.0。
- KVCacheManager 为 Python 扩展组件，安装后需先 `import torch` 再导入 `kvcache_npu_cpp`，否则会因 torch 符号未解析导致导入失败。
- torch_rec_v2 使用 TorchRec v1.6.0/v1.7.0 适配包时，需安装对应版本的 torchrec、torch、fbgemm-gpu（v1.7.0：torchrec 1.7.0 + torch 2.12.0 + fbgemm-gpu 1.7.0；v1.6.0：torchrec 1.6.0 + torch 2.11.0 + fbgemm-gpu 1.6.0），并安装配套的 fbgemm-ascend（FBGEMM 算子由 fbgemm-ascend 的 Python 侧 NPU 适配提供，不再依赖 Rec SDK 的 monkey patch）。
- torch_rec_v1 自 26.2.0 起采用单一 `hybrid_torchrec` 包适配 TorchRec v1.2.0（配套 PyTorch 2.7.1 + fbgemm_gpu 1.2.0）与 TorchRec v1.5.0（配套 PyTorch 2.10.0 + fbgemm_gpu 1.5.0），26.3.0 延续该方式。
- 升级至 26.3.0 后需重新编译 torchrec_npu 及自定义算子相关包。

## 更新说明

### 新增特性说明

|特性名称|特性描述|配套产品型号|
|--|--|--|
|Rec SDK TensorFlow(tf_rec_v1)|<ul><li>新增 PyPI 源发布，支持通过 `pip install mx_rec` 直接安装，并跑通基本用例。</li><li>例行镜像、配套表更新。</li></ul>|Atlas A2训练系列产品<br>Atlas A3训练系列产品<br>Ascend 950PR&950DT系列产品|
|Rec SDK TensorFlow(tf_rec_v2)|<ul><li>新增 PyPI 源发布，支持通过 `pip install tf_rec_v2` 直接安装，并跑通基本用例。</li><li>例行镜像、配套表更新。</li></ul>|Ascend 950PR&950DT系列产品|
|Rec SDK Torch(torch_rec_v1)|<ul><li>配套版本升级至 CANN 9.3.0、Ascend HDK 26.3.0、TorchNPU 26.3.0，持续支持 TorchRec v1.2.0/v1.5.0 双版本。</li><li>自定义算子继续通过导入 `rec_cust_ops` + `fbgemm_ascend` 使用。</li></ul>|Atlas A2训练系列产品<br>Atlas A3训练系列产品<br>Ascend 950PR&950DT系列产品|
|Rec SDK Torch(torch_rec_v2)|<ul><li>新增 TorchRec v1.6.0/v1.7.0 版本适配及社区用例支持（配套 torchrec 1.7.0 + torch 2.12.0 + fbgemm-gpu 1.7.0；torchrec 1.6.0 + torch 2.11.0 + fbgemm-gpu 1.6.0）。</li><li>fbgemm-ascend 完成 Python 侧 NPU 适配，取代 Rec SDK 的 monkey patch 方式，torch_rec_v2 通过原生 `torch.ops.fbgemm.*` 调用 FBGEMM 算子。</li><li>例行镜像、配套表更新。</li></ul>|Atlas A2训练系列产品<br>Atlas A3训练系列产品<br>Ascend 950PR&950DT系列产品|
|Rec SDK 推理(KVCacheManager)|<ul><li>新增面向生成式推荐（如 HSTU）推理场景的 KV Cache 管理器 recsys_kvcache_manager，兼容 LLM 的 paged KV cache 格式，以 user ID 为粒度管理 KV Cache，支持同一用户历史 KV 跨请求复用。</li><li>提供 `lookup`、`allocate`、`onboard`/`offload`、`evict` 等接口，KV 数据在 NPU 显存与主机锁页内存两级存储间异步搬运，显存不足时按 LRU 回收。</li><li>提供基于 AscendC 的 `append_paged_kvcache`、`gather_paged_kvcache`、`scatter_paged_kvcache`、`get_paged_batch_indices_positions` 等分页算子。</li></ul>|Ascend 950PR&950DT系列产品|
|Rec SDK 训练(统一内存池稀疏训练框架)|<ul><li>构建基于统一内存池的稀疏训练框架，支持稀疏池构建、分布式训练与梯度校验、训推共享可见性及通信原语。</li><li>支撑生成式推荐强化学习后训练，训练与推理共享同一份池化稀疏参数。</li></ul>|Ascend 950PR&950DT系列产品|
|Rec SDK 资料(推荐全栈介绍)|推荐全栈介绍文档新增 ops-df 仓库介绍，用户可通过文档了解 ops-df 的定位与能力，并按指引跳转至 ops-df 仓库完成安装和上手使用。|不涉及|

### 关键特性变更

**Rec SDK**

- Rec SDK TensorFlow(tf_rec_v1)：新增 PyPI 源交付方式，支持 pip 直接安装。
- Rec SDK TensorFlow(tf_rec_v2)：新增 PyPI 源交付方式，支持 pip 直接安装。
- Rec SDK Torch(torch_rec_v2)：新增 TorchRec v1.6.0/v1.7.0 适配；FBGEMM 算子的 NPU 适配下沉至 fbgemm-ascend Python 侧，对上层 TorchRec 使用方式透明。
- Rec SDK 推理(KVCacheManager)：新增 KVCacheManager 推理组件，提供推荐场景 KV Cache 管理能力，不涉及存量接口变更。
- Rec SDK 训练(统一内存池稀疏训练框架)：新增基于统一内存池的稀疏训练框架，支撑生成式推荐强化学习后训练，不涉及存量接口变更。
- Rec SDK 资料(推荐全栈介绍)：新增 ops-df 仓库介绍，不涉及功能变更。
- Rec SDK Torch(torch_rec_v1)：不涉及关键特性变更。

### 业务接口变更

**Rec SDK**

- Rec SDK TensorFlow(tf_rec_v1)：新增 PyPI 安装方式（包名 `mx_rec`），Python API 保持不变。
- Rec SDK TensorFlow(tf_rec_v2)：新增 PyPI 安装方式（包名 `tf_rec_v2`），Python API 保持不变。
- Rec SDK Torch(torch_rec_v2)：对外 TorchRec API 保持不变；FBGEMM 算子改由 fbgemm-ascend 提供，需安装配套的 fbgemm-ascend 及对应版本的 torchrec、torch、fbgemm-gpu。
- Rec SDK 推理(KVCacheManager)：新增 `KVCacheManager`、`KVCacheConfig` 等 Python API，无存量接口变更。
- Rec SDK 训练(统一内存池稀疏训练框架)：新增稀疏池化训练相关接口（如 `EmbeddingPool`），无存量接口变更。
- Rec SDK 资料(推荐全栈介绍)：不涉及接口变更。
- Rec SDK Torch(torch_rec_v1)：不涉及接口变更。

### 已解决的问题

无

### 遗留问题

无

## 升级影响

### 升级过程对现行系统的影响

无

### 升级后对现行系统的影响

- 使用 26.3.0 版本需同步升级至 CANN 9.3.0、Ascend HDK 26.3.0、TorchNPU 26.3.0。
- tf_rec_v1、tf_rec_v2 可通过 pip 从 PyPI 源升级安装。
- 升级至 26.3.0 后需重新编译 torchrec_npu 及自定义算子相关包；torch_rec_v2 使用 TorchRec v1.6.0/v1.7.0 时还需安装配套的 fbgemm-ascend 及对应版本的 torchrec、torch、fbgemm-gpu。
- KVCacheManager 为新增组件；统一内存池稀疏训练框架为新增能力，均不影响存量训练业务。

## 版本配套文档

| 文档名称 | 内容简介 | 更新说明 |
| --- | --- | --- |
| [《Rec SDK 26.3.0 用户指南》](../README.md) | 主要包括 Rec SDK 的简介、软件安装部署、功能特性、模型适配和相关的 API 接口参考。 | 变更详见《Rec SDK 26.3.0 用户指南》。 |

## 病毒扫描结果

病毒扫描通过。

## 漏洞修补列表

详见《[RecSDK漏洞修补列表](<../resources/RecSDK 漏洞修补列表.xlsx>)》。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| --- | --- | --- |
| 01 | 2026-12-15 | 第一次正式发布。 |
