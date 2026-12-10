# 安装部署<a name="ZH-CN_TOPIC_0000002336148865"></a>

本文档介绍Rec SDK Torch的安装部署，涵盖配套版本与依赖软件说明、镜像安装、源码安装、离线安装、安装验证及环境变量配置，适用于需要在昇腾环境部署Rec SDK Torch的开发人员。

## 安装说明<a name="ZH-CN_TOPIC_0000002302229632"></a>

### 配套版本<a id="section146113514599"></a>

当前Rec SDK Torch支持两种配套版本，后续安装时请安装对应配套版本的软件包。

| 配套版本 | Python | PyTorch    | TorchNPU | fbgemm\_gpu | fbgemm\_ascend | rec\_cust\_ops | Rec SDK Torch |
| ---- | ------ | ---------- | -------- | ----------- | :------------- | :----------- | ------------- |
| 方案一  | 3.11+  | 2.7.1+cpu  | 2.7.1    | 1.2.0+cpu   | 1.2.0          | 2.7.1       | 1.2.0         |
| 方案二  | 3.11+  | 2.10.0+cpu | 2.10.0   | 1.5.0+cpu   | 1.5.0           | 2.10.0     | 1.5.0         |

> [!NOTE]
>
> - PyTorch：深度学习训练框架，相关资料请参见[PyTorch文档](https://docs.pytorch.org/docs/stable/index.html)。
> - TorchNPU：PyTorch框架适配NPU设备的扩展插件，相关资料请参见[TorchNPU](https://gitcode.com/Ascend/pytorch)。
> - fbgemm\_gpu：TorchRec框架依赖的加速库，相关资料请参见[fbgemm\_gpu](https://github.com/pytorch/FBGEMM)。该包1.5.0版本存在问题，运行时需安装fbgemm-gpu-cpu进行规避，详见[容器内训练加速库依赖](#section146113514600)。
> - fbgemm\_ascend：Ascend平台上的加速库，相关资料请参见[fbgemm\_ascend](https://gitcode.com/Ascend/fbgemm-ascend)。
> - rec\_cust\_ops：Ascend平台上的Rec SDK Torch自定义算子库，相关资料请参见[rec\_cust\_ops](https://gitcode.com/Ascend/RecSDK/blob/develop/cust_op/README.md)。

### 依赖软件说明

本章节提前声明依赖软件列表和安装方式，详细安装步骤请参见后续[安装Rec SDK Torch](#section182972951211)章节并按需选择。

**依赖关系介绍**

各层级软件依赖关系如下表（除宿主机层外，其他层级均在容器内）。

| 层级         | 组件名称            | 依赖项                                 | 说明               |
| ---------- | --------------- | ----------------------------------- | ---------------- |
| **应用层**    | Rec SDK Torch推荐算法框架包 | hybrid\_torchrec、torchrec\_embcache | Rec SDK Torch组件  |
| **自定义算子层** | 自定义算子相关包        | rec_cust_ops、fbgemm\_ascend             | 自定义算子实现          |
| **适配层**    | TorchRec昇腾注册包 | torchrec（NPU适配版）                       | TorchRec的适配NPU版本 |
| **依赖层**    | TorchRec依赖      | fbgemm\_gpu                         | TorchRec依赖的底层加速库 |
| **框架层**    | 训练框架            | PyTorch、TorchNPU                 | 深度学习训练框架         |
| **使能层**    | NPU使能           | CANN                                | 提供NPU底层支持        |
| **宿主机层**   | 宿主机依赖           | NPU固件、驱动、Device配置                   | 硬件层面的基础依赖        |

#### 宿主机依赖

Rec SDK Torch基于NPU环境运行，如下为宿主机依赖软件说明。若宿主机未安装相关软件，请根据说明安装。

| 依赖名称/操作               | 推荐版本                     | 获取方式/安装说明                                                                                                                                                                                                                                                            |
| --------------------- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 昇腾硬件产品驱动          | Ascend HDK 26.2.0 | 请参见《[CANN快速安装](https://www.hiascend.com/cann/download)》安装昇腾NPU驱动，并配置环境变量。         |
| Ascend Docker Runtime | MindCluster 7.3.0        | 若宿主机未安装Docker，请参见[Docker社区或官网](https://docs.docker.com/engine/install/)先安装Docker。请参见《MindCluster 集群调度用户指南》的“安装 > [安装部署](https://www.hiascend.com/document/detail/zh/mindcluster/730/clustersched/dlug/dlug_installation_009.html)”章节下载和安装`Ascend Docker Runtime`软件包。 |

#### 容器内训练框架依赖

| 依赖名称/操作            | 推荐版本        | 获取方式/安装说明                                                                                                                                                                                                                                                                                                                                    |
| ------------------ | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| CANN软件包            | CANN 9.2.0及以上 | 请参见《[CANN快速安装](https://www.hiascend.com/cann/download)》安装昇腾CANN软件包（包含Toolkit和算子包），并配置环境变量。                                                                                                                                                                                                                                                                                      |
| PyTorch和TorchNPU | 2.7.1/2.10.0 | 容器内依赖，若容器内未安装，请在容器内安装。<br>2.7.1/2.10.0版本：请前往[TorchNPU2.7.1/2.10.0下载](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download?versionId=175&ids=89dda9ba9de741349efa03687a487678%2C96%2C108%2C1%2C6%2C177%2C)页面获取。<br>安装时请根据PyTorch版本、Python版本（建议使用Python 3.11）、CPU架构选择对应的安装指令。<br>如需卸载，可通过`pip3 uninstall -y torch_npu torch`指令进行卸载。 |

> [!NOTE]
> 安装Rec SDK Torch前，建议先将pip升级到25.0.1版本，避免因pip版本过旧导致依赖安装失败。可使用如下命令升级pip：
>
> ```bash
> pip3 install pip==25.0.1
> ```

#### 容器内训练加速库依赖<a id="section146113514600"></a>

原生TorchRec框架依赖fbgemm\_gpu库。基于NPU环境运行时，需安装fbgemm\_gpu库的CPU版本。

由于其CPU版本无法通过requirements依赖安装，因此需手动安装并在安装时指定安装源。

根据[配套版本](#section146113514599)，安装对应版本的fbgemm\_gpu软件包。

| 软件版本      | 安装指令                                                                         |
| --------- | ---------------------------------------------------------------------------- |
| 1.2.0+cpu | `pip3 install fbgemm_gpu==1.2.0+cpu -i https://download.pytorch.org/whl/cpu` |
| 1.5.0+cpu | `pip3 install fbgemm_gpu==1.5.0+cpu -i https://download.pytorch.org/whl/cpu` |

> [!NOTE]
> 当前[https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)仓库中归档的fbgemm_gpu 1.5.0+cpu版本包和torch 2.10.0+cpu版本包搭配使用时存在冲突（fbgemm_gpu 1.2.0+cpu版本无问题，正常安装即可），在`import torchrec`时出现类似 `undefined symbol: _ZN3c1013MessageLoggerC1ENS_14SourceLocationEib` 错误。
>
> 解决方式：在安装依赖阶段，正常安装fbgemm_gpu 1.5.0+cpu版本（用于安装其他包时正常解析依赖）。在所有依赖和软件包安装完成后，运行样例/模型前，卸载已安装的fbgemm_gpu，并安装fbgemm-gpu-cpu的1.5.0版本包。流程/指令参考如下：
>
> ```bash
> # 1 安装fbgemm_gpu 1.5.0及其他依赖
> pip3 install fbgemm_gpu==1.5.0+cpu -i https://download.pytorch.org/whl/cpu
> # 2 安装Rec SDK Torch或torchrec等包，此处省略具体操作
> # 3 运行样例/模型前，卸载fbgemm_gpu并安装fbgemm-gpu-cpu包
> pip3 uninstall -y fbgemm_gpu
> pip3 install fbgemm-gpu-cpu==1.5.0 -i https://mirrors.aliyun.com/pypi/simple
> ```
>
> fbgemm-gpu-cpu包为FBGEMM项目官方发布，和fbgemm_gpu包cpu版本内容、导包路径均相同，仅包名差异，安装后可正常使用。
>
> 后续若重装Rec SDK Torch或torchrec包，先卸载fbgemm-gpu-cpu：`pip3 uninstall -y fbgemm-gpu-cpu`，再按照上述流程操作。

### Rec SDK Torch软件包说明

Rec SDK Torch软件包如下表：

| 名称                       | 说明                                       |
| ------------------------ | ---------------------------------------- |
| torch\_rec\_v1-\*.tar.gz | Rec SDK Torch一键安装部署软件包，同时包含Rec SDK Torch推荐算法框架包和TorchRec昇腾注册包 |
| rec_cust_ops             | Rec SDK Torch自定义算子包及PyTorch框架适配层                       |
| fbgemm\_ascend           | fbgemm自定义算子包及PyTorch框架适配层                |

> rec_cust_ops和fbgemm_ascend算子包使用时会自动探测NPU芯片版本并加载对应芯片版本的算子包，说明如下：
>
> - Release版本算子包（fbgemm\_ascend 1.2.0/1.5.0、rec\_cust\_ops 2.7.1/2.10.0）通过`npu-smi info -m`命令探测芯片版本。
> - 若运行环境中无npu-smi工具（如按本文档run\_docker.sh脚本启动的容器仅挂载了驱动目录，容器内无npu-smi），探测将失败，默认加载Ascend 950PR&950DT系列产品的算子包，并打印“npu-smi not found”“SOC not detected, defaulting to A5 variants”告警。
> - 探测失败时若当前环境非Ascend 950PR&950DT系列产品，未指定芯片版本会导致模型训练报类似“The binary\_info\_config.json of socVersion \[ascend910b\] does not support opType \[...\]”的错误，此时需通过设置环境变量`SOC_VERSION`指定NPU芯片版本。示例：`export SOC_VERSION=Ascend910B`。`SOC_VERSION`环境变量取值参考[配置环境变量](#配置环境变量)。

## 安装Rec SDK Torch<a id="section182972951211"></a>

可通过如下三种方案安装Rec SDK Torch软件包：

- 方案一：镜像安装
  - 基于宿主机配置、镜像制作，并在容器内安装Rec SDK Torch软件包。介绍宿主机环境配置、基础容器镜像制作、运行容器和安装Rec SDK Torch软件包的完整操作说明。
  - **推荐使用该方案**。
- 方案二：源码安装
  - 基于**容器内**安装Rec SDK Torch软件包，默认已配置完成宿主机环境并进入Docker容器内。介绍如何通过源码编译的方式安装Rec SDK Torch软件包。
  - 若使用的Docker容器镜像不是参考[基础镜像构建](../../../../../docker/OVERVIEW.zh.md#本地构建镜像)制作，**可能存在cmake、glibc等基础软件版本不兼容**的情况，需自行处理。
- 方案三：离线安装
  - 基于**容器内**安装Rec SDK Torch软件包，默认已配置完成宿主机环境并进入Docker容器内，介绍如何通过下载Release版本的二进制包安装Rec SDK Torch软件包及自定义算子包。
  - 若使用的Docker容器镜像不是参考[基础镜像构建](../../../../../docker/OVERVIEW.zh.md#本地构建镜像)制作，**可能存在cmake、glibc等基础软件版本不兼容**的情况，需自行处理。

如需查看Rec SDK Torch软件包的历史安装记录，请参见[查看Rec SDK Torch安装与卸载记录](../06_common_operations/common_operations.md)。

> \[!NOTE]
> 对于用户集成的开源和第三方软件，漏洞和问题请自行跟踪社区并及时进行修复；可以但不限于通过[CVE（通用漏洞字典）官网](https://www.cve.org/)确认对应开源软件版本的已知漏洞，并通过版本升级、使用patch补丁包更新等方式修复。

构建/安装前先安装如下Python构建工具包和tensordict包（最新版本tensordict依赖PyTorch 2.14版本，默认安装会导致PyTorch版本错误）：

```bash
pip3 install wheel "setuptools<70.0.0" scikit-build "tensordict<0.15"
```

### 镜像安装<a id="ZH-CN_TOPIC_0000002302389237"></a>

#### 简要步骤说明

1. 配置宿主机环境。
2. 构建基础镜像。
3. 启动Docker容器。
4. 安装Rec SDK Torch。

#### 操作流程图

基于容器部署Rec SDK Torch，操作流程图请参见[图1](#fig1345216415476)。

**图 1**  配置容器内的开发环境及训练镜像构建<a id="fig1345216415476"></a>

![](../../../figures/torch_rec_v1/配置容器内的开发环境及训练镜像构建.png "配置容器内的开发环境及训练镜像构建")

#### 详细操作步骤

1. 宿主机环境配置

   请参见[宿主机依赖](#宿主机依赖)章节完成宿主机环境配置。
2. 制作基础训练镜像<a id="section104919392501"></a>

   可直接下载已经制作好的基础训练镜像，请参见[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/66155ae6a2f34eff9142f069612da088)中的“镜像下载”标签页，下载**26.1.0及之后版本**的镜像。26.1.0及之后版本镜像中已安装Rec SDK Torch及相关依赖，若无需更新可跳过后续“安装Rec SDK Torch软件包”、“源码安装”和“离线安装”章节，直接执行“安装验证”章节。

   从[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/66155ae6a2f34eff9142f069612da088)获取镜像的Docker指令示例如下：

   - 获取Ubuntu镜像：`docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/recsdk:26.1.0-cann9.1.0-910b-ubuntu22.04-py3.11-pt`
   - 获取openEuler镜像：`docker pull swr.cn-south-1.myhuaweicloud.com/ascendhub/recsdk:26.1.0-cann9.1.0-910b-openeuler22.03-py3.11-pt`

   也可手动制作基础训练镜像，请参见[基础镜像构建](../../../../../docker/OVERVIEW.zh.md#本地构建镜像)中“PyTorch 镜像”章节制作镜像。

   制作基础镜像时，会同时安装[容器内训练框架依赖](#容器内训练框架依赖)和[容器内训练加速库依赖](#容器内训练加速库依赖)中的依赖软件（CANN、PyTorch、TorchNPU、fbgemm\_gpu）。后续安装Rec SDK Torch时可跳过`依赖软件安装`步骤。
3. 运行容器<a id="ZH-CN_TOPIC_0000002302389300"></a>

   创建启动脚本run\_docker.sh，参考如下：

   ```bash
   #!/bin/bash
   container_name=$1
   image_name=$2
   docker run \
   -it \
   --name ${container_name} \
   --shm-size="300g" \
   -m 300g \
   -v /etc/localtime:/etc/localtime:ro \
   -e ASCEND_VISIBLE_DEVICES=0-7 \
   -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
   -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
   ${image_name} \
   /bin/bash
   ```

   > \[!NOTE]
   > 部分参数含义：
   >
   > - -m 300g 表示设置容器内可以使用的内存大小上限为300GB，可根据实际情况进行配置。
   > - -e ASCEND\_VISIBLE\_DEVICES=0-7 表示将服务器上编号为device0\~device7的NPU设备挂载到容器内，可根据实际情况进行配置。
   > - image_name：镜像名称，该参数为`REPOSITORY:TAG`形式，例如[昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub/detail/66155ae6a2f34eff9142f069612da088)中26.1.0版本适用于Atlas A2训练系列产品的镜像名称为：`swr.cn-south-1.myhuaweicloud.com/ascendhub/recsdk:26.1.0-cann9.1.0-910b-ubuntu22.04-py3.11-pt`。

   执行如下命令新建容器并进入容器内：

   ```shell
   bash run_docker.sh 容器名 镜像名称
   ```

   > \[!NOTE]
   >
   > 1. 上述指令中Docker容器为前台运行，退出交互后容器将停止。更多Docker容器使用请参见[Docker社区文档](https://docs.docker.com/)。
   > 2. **刷新容器内环境变量**。若创建容器时使用的镜像是从昇腾镜像仓库下载（或参考[基础镜像构建](../../../../../docker/OVERVIEW.zh.md#本地构建镜像)手动制作）的26.1.0及之后的镜像版本，进入容器后需参考[刷新环境变量](../03_quick_start/quick_start.md#refresh_container_env)章节，手动刷新容器内环境变量。
   > 3. 如需更新容器内依赖软件版本，请参见[容器内训练框架依赖](#容器内训练框架依赖)和[容器内训练加速库依赖](#容器内训练加速库依赖)中的说明，卸载依赖软件后重新安装。
4. 安装Rec SDK Torch软件包

   安装Rec SDK Torch可参考后文中[源码安装](#源码安装)或者[离线安装](#离线安装)章节，并可跳过其中的`依赖软件安装`步骤（制作基础镜像时已安装容器内的相关依赖）。

### 源码安装

该方案默认已配置完成宿主机环境并进入Docker容器内。

1. 依赖软件安装

   请参见[容器内训练框架依赖](#容器内训练框架依赖)和[容器内训练加速库依赖](#容器内训练加速库依赖)完成容器内的依赖软件安装。
2. 安装TorchRec昇腾注册包<a id="source_build_torchrec_npu"></a>

   TorchRec昇腾注册包是基于TorchRec源码做的NPU设备适配。可通过Rec SDK Torch提供的patch文件和TorchRec源码的固定分支编译出该注册包。

   请参见[README](https://gitcode.com/Ascend/RecSDK/blob/develop/training/torch_rec_v1/torchrec_npu/README.md)进行源码编译和安装。
3. 安装Rec SDK Torch推荐算法框架包<a id="source_build_hybrid_torchrec"></a>

   请参见如下指令进行编译安装：

   ```bash
   git clone https://gitcode.com/ascend/RecSDK.git
   cd RecSDK/training/torch_rec_v1/hybrid_torchrec
   bash build_whl.sh
   cd dist
   pip3 uninstall -y hybrid_torchrec
   pip3 install hybrid_torchrec-*.whl
   pip3 install -r requirements.txt
   pip3 uninstall -y torchrec_embcache
   pip3 install torchrec_embcache-*-py3-none-linux*.whl
   ```

4. 安装自定义算子相关包<a id="install_custom_op"></a>

   **自定义算子包源码编译耗时较长，建议优先参考[离线安装自定义算子包](#install_custom_op_by_download)章节**安装算子包。若有修改对应算子代码，再参考本章节后续内容进行源码编译安装。

   1. **安装fbgemm_ascend算子包**

      fbgemm_ascend为Rec SDK Torch的三方依赖，请参见[fbgemm\_ascend编译](https://gitcode.com/Ascend/fbgemm-ascend/blob/main/README.md#源码编译与安装)进行源码编译和安装。

   2. **安装rec_cust_ops算子包**

      下载[RecSDK](https://gitcode.com/Ascend/RecSDK)源码，再按照如下指令进行算子相关包的编译和安装。

      ```bash
      # 配置CANN 环境变量
      source /usr/local/Ascend/ascend-toolkit/set_env.sh
      # 进入RecSDK源码目录（git submodule 需在仓库根目录执行）
      cd RecSDK
      # 拉取三方模块（部分算子依赖 CATLASS）
      git submodule update --init --recursive
      # 编译算子包
      cd cust_op
      RECSDK_BUILD_VERS=A2 bash build_whl.sh
      # 安装算子包
      pip3 uninstall -y rec_cust_ops
      cd dist
      pip3 install rec_cust_ops*.whl
      ```

   上述指令中编译rec_cust_ops算子包时仅编译Atlas A2训练系列产品对应算子包，若需编译其他昇腾硬件产品对应的算子包，请参见[rec_cust_ops编译安装](https://gitcode.com/Ascend/RecSDK/blob/develop/cust_op/README.md#build_recsdk_cust_ops)中`RECSDK_BUILD_VERS`参数说明。

### 离线安装

该方案默认已配置完成宿主机环境并进入Docker容器内。

该方案的安装步骤和[源码安装](#源码安装)章节类似。区别在于Rec SDK Torch一键安装部署软件包可直接从Release版本获取，无需从源码编译。

1. 依赖软件安装

   请参见[容器内训练框架依赖](#容器内训练框架依赖)和[容器内训练加速库依赖](#容器内训练加速库依赖)完成容器内的依赖软件安装。
2. 安装Rec SDK Torch一键安装部署软件包

   **下载软件包<a name="section1852417242717"></a>**

   请参考本章获取所需软件包。

   | 组件名称                   | 软件包                      | 获取链接                                               |
   | ---------------------- | ------------------------ | -------------------------------------------------- |
   | Rec SDK Torch一键安装部署软件包 | torch\_rec\_v1-\*.tar.gz | [Release下载页](https://gitcode.com/Ascend/RecSDK/releases) |

   > \[!NOTE]
   > 1. 当前提供的Rec SDK一键安装部署软件包基于Python 3.11版本编译，**请在相同的Python版本环境下安装使用**。若需在其他Python版本环境下安装使用，请参见[源码编译 - 安装Rec SDK Torch一键安装部署软件包](#source_build_hybrid_torchrec)进行源码编译。
   > 2. Rec SDK Torch一键安装部署软件包内包含了TorchRec昇腾注册包（torchrec NPU适配版）和Rec SDK Torch推荐算法框架包（hybrid_torchrec、torchrec_embcache）。使用该包时，torchrec/hybrid_torchrec/torchrec_embcache三个子包无法直接使用pip3指令进行查看，但可直接在Python脚本中进行import使用。
   > 3. Rec SDK Torch一键安装部署软件包同时支持PyTorch 2.7.1、2.10.0配套版本，安装时会根据当前环境中的PyTorch版本自动安装配套的软件包。
   > 4. 由于Rec SDK Torch一键安装部署软件包内同时打包了多种配套版本的软件包，因此软件包使用统一的Release版本号（即后续安装指令中的`{version}`），与[配套版本](#section146113514599)表格中“Rec SDK Torch”列的软件包版本号（如1.2.0、1.5.0）存在差异，属于正常现象。安装完成后，实际安装的Rec SDK Torch版本以[配套版本](#section146113514599)中当前环境PyTorch版本对应的版本为准。

   **软件包Hash值校验<a name="section10830205518487"></a>**

   为了防止软件包在传递过程中或存储期间被恶意篡改，请同时下载软件包和软件包对应的`.sha256`的文件到同一目录，并执行如下指令进行完整性校验：

   ```bash
   # FILE_NAME需替换为软件包文件名
   sha256sum -c FILE_NAME.sha256
   ```

   **安装软件包**

   将下载的软件包上传到Docker容器内，可参考以下实现方式。
   - 方式1：在启动容器时，指定一个宿主机目录挂载到容器内，并将下载的软件包放在其中，使容器可以访问到下载的软件包。

     将宿主机目录挂载到Docker容器内，在[启动容器](#ZH-CN_TOPIC_0000002302389300)时增加如下参数（`dir1`修改为需要挂载的目录）：

     ```bash
     -v /dir1:/dir1
     ```

   - 方式2：在宿主机上，使用**docker cp**指令将软件包拷贝到容器内。

     **docker cp**指令示例：

     ```bash
     docker cp host_file_path container_name:container_file_path
     ```

     其中，host\_file\_path为宿主机文件路径，container\_name为待拷入的Docker容器名称，container\_file\_path为待拷入的Docker容器内的文件路径。

   执行如下指令进行安装：

   ```shell
   # 如已安装，请先卸载
   pip3 uninstall -y torch_rec_v1
   # 安装软件包。-v 参数表示显示详细的安装信息，--no-build-isolation 表示禁用构建隔离，直接在当前环境安装
   pip3 install torch_rec_v1-{version}-{arch}.tar.gz -v --no-build-isolation
   ```

   安装指令中 `{version}` 代表版本号，`{arch}` 代表操作系统架构，请根据实际安装包名称进行替换。

   安装软件包时**会同时安装依赖包，请保持网络通畅**。若网络不通，可能导致安装依赖包时下载超时，从而导致安装失败。首次安装时，视环境中依赖包缺失数量的多少，可能耗时5~10min。

3. 安装自定义算子相关包<a id="install_custom_op_by_download"></a>

   请先根据[配套版本](#section146113514599)确定所选择的方案（方案一/方案二），并在容器内执行 `uname -m` 确认系统架构，再从下表下载对应的fbgemm_ascend与rec_cust_ops软件包并参考后续指令进行安装。

   | 配套版本 | 架构 | fbgemm_ascend下载链接 | rec_cust_ops下载链接 | 备注 |
   | -------- | ---- | ---------------------- | --------------------- | ---- |
   | 方案一 | x86_64 | [fbgemm_ascend-1.2.0-cp311-cp311-linux_x86_64.whl](https://gitcode.com/Ascend/fbgemm-ascend/releases/download/v26.1.0-1.2.0/fbgemm_ascend-1.2.0-cp311-cp311-linux_x86_64.whl) | [rec_cust_ops-2.7.1-cp311-cp311-linux_x86_64.whl](https://gitcode.com/Ascend/RecSDK/releases/download/v26.2.0-beta.1/rec_cust_ops-2.7.1-cp311-cp311-linux_x86_64.whl) | 配套 PyTorch 2.7.1 / fbgemm_gpu 1.2.0 |
   | 方案一 | aarch64 | [fbgemm_ascend-1.2.0-cp311-cp311-linux_aarch64.whl](https://gitcode.com/Ascend/fbgemm-ascend/releases/download/v26.1.0-1.2.0/fbgemm_ascend-1.2.0-cp311-cp311-linux_aarch64.whl) | [rec_cust_ops-2.7.1-cp311-cp311-linux_aarch64.whl](https://gitcode.com/Ascend/RecSDK/releases/download/v26.2.0-beta.1/rec_cust_ops-2.7.1-cp311-cp311-linux_aarch64.whl) | 配套 PyTorch 2.7.1 / fbgemm_gpu 1.2.0 |
   | 方案二 | x86_64 | [fbgemm_ascend-1.5.0-cp311-cp311-linux_x86_64.whl](https://gitcode.com/Ascend/fbgemm-ascend/releases/download/v26.1.0-1.5.0/fbgemm_ascend-1.5.0-cp311-cp311-linux_x86_64.whl) | [rec_cust_ops-2.10.0-cp311-cp311-linux_x86_64.whl](https://gitcode.com/Ascend/RecSDK/releases/download/v26.2.0-beta.1/rec_cust_ops-2.10.0-cp311-cp311-linux_x86_64.whl) | 配套 PyTorch 2.10.0 / fbgemm_gpu 1.5.0 |
   | 方案二 | aarch64 | [fbgemm_ascend-1.5.0-cp311-cp311-linux_aarch64.whl](https://gitcode.com/Ascend/fbgemm-ascend/releases/download/v26.1.0-1.5.0/fbgemm_ascend-1.5.0-cp311-cp311-linux_aarch64.whl) | [rec_cust_ops-2.10.0-cp311-cp311-linux_aarch64.whl](https://gitcode.com/Ascend/RecSDK/releases/download/v26.2.0-beta.1/rec_cust_ops-2.10.0-cp311-cp311-linux_aarch64.whl) | 配套 PyTorch 2.10.0 / fbgemm_gpu 1.5.0 |

   > 上述算子包均为基于Python 3.11版本编译，**请在相同的Python版本环境下安装使用**。若需在其他Python版本环境下安装使用，请参见[fbgemm\_ascend编译](https://gitcode.com/Ascend/fbgemm-ascend/blob/main/README.md#源码编译与安装)和[rec\_cust\_ops编译](https://gitcode.com/Ascend/RecSDK/blob/develop/cust_op/README.md#build_recsdk_cust_ops)进行源码编译。

   将下载的软件包传入容器（方式参见上一步），执行如下指令进行安装：

   ```shell
   # 卸载已安装的算子包
   pip3 uninstall -y fbgemm_ascend rec_cust_ops
   # 安装fbgemm_ascend算子包
   pip3 install fbgemm_ascend-*.whl
   # 安装rec_cust_ops算子包
   pip3 install rec_cust_ops*.whl
   ```

## 安装验证

可通过执行已有用例/模型验证Rec SDK Torch是否安装成功。

**UT验证**

下载RecSDK仓库源码后，进入`RecSDK/training/torch_rec_v1/hybrid_torchrec/test/dt`目录，执行`bash test_all.sh`进行验证。

`test_all.sh`依赖pytest与pytest-cov，若环境中未安装，请先执行如下指令安装前置依赖：

```bash
pip3 install pytest pytest-cov
```

UT验证需在已安装hybrid_torchrec及其依赖的环境中执行。

**模型单卡验证**

请参见[快速入门](../03_quick_start/quick_start.md#搭建模型)中“搭建模型”、“启动模型训练”章节，进行模型搭建及启动单卡训练。

**模型多卡验证**

请参见[快速入门](../03_quick_start/quick_start.md#搭建模型)中“搭建模型”、“启动模型训练”章节，进行模型搭建及启动多卡训练。

**框架ST用例验证（可选）**

> 框架ST用例为构建多个小模型进行验证，包括模型构建、数据集生成，耗时较长（30min+），可根据需要进行验证。

hybrid\_torchrec用例列表和运行方式请参见[README](../../../../../training/torch_rec_v1/hybrid_torchrec/test/st/README.md)。

torchrec\_embcache用例列表和运行方式请参见[README](../../../../../training/torch_rec_v1/torchrec_embcache/tests/acc_test/README.md)。

ST用例执行后，若显示`xx passed`且没有`xx failed`则说明用例执行通过。

## 配置环境变量<a name="ZH-CN_TOPIC_0000002336268805"></a>

Rec SDK Torch环境变量的说明如[表1](#table126401659163820)所示。

**表 1**  环境变量 <a id="table126401659163820"></a>

| 环境变量名                               | 含义                                                  | 可选/必选 | 说明                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------------------------- | --------------------------------------------------- | ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| INPUT\_DIST\_THREADS                | Rec SDK Torch使用分桶任务的线程池并发数量。                        | 可选    | 整数，默认为6，取值范围：\[1, 12]。                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| POST\_INPUT\_THREADS                | Rec SDK Torch使用哈希去重任务的线程池并发数量。                      | 可选    | 整数，默认为6，取值范围：\[1, 12]。                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| MASTER\_ADDR                        | 用于指定分布式训练中主节点的IP地址。                                 | 可选    | IPv4地址，单机时推荐使用127.0.0.1，多机时需修改为可进行多机通信的IPv4地址。                                                                                                                                                                                                                                                                                                                                                                                                           |
| MASTER\_PORT                        | 用于指定分布式训练中的侦听端口。                                    | 可选    | 整数，取值范围：\[0，65520]。                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| LOCAL\_RANK                         | 当前进程在本机上的NPU编号。                                     | 可选    | 整数，取值范围：\[0，world\_size -1]。                                                                                                                                                                                                                                                                                                                                                                                                                             |
| WORLD\_SIZE                         | 参与训练的device数量。                                      | 可选    | 整数，取值范围：\[1，8]。                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| ASCEND\_VISIBLE\_DEVICES            | 昇腾处理器可见的设备，来指定程序只使用其中的部分设备。                         | 必选    | 使用ASCEND\_VISIBLE\_DEVICES环境变量指定训练中的NPU设备（用户可执行ls /dev/ \| grep davinci\*命令查询宿主机的NPU设备），使用设备序号指定设备，支持单个和范围指定且支持混用。例如：<ul> <li>ASCEND\_VISIBLE\_DEVICES=0：表示将0号设备（/dev/davinci0）挂载入容器中。</li><li>ASCEND\_VISIBLE\_DEVICES=1,3：表示将1、3号设备挂载入容器中。</li><li>ASCEND\_VISIBLE\_DEVICES=0-2：表示将0号至2号设备（包含0号和2号）挂载入容器中，效果同ASCEND\_VISIBLE\_DEVICES=0,1,2。</li><li>ASCEND\_VISIBLE\_DEVICES=0-2,4：表示将0号至2号以及4号设备挂载入容器，效果同ASCEND\_VISIBLE\_DEVICES=0,1,2,4。</li></ul> |
| ASCEND\_OPP\_PATH                   | 算子库根目录。                                             | 必选    | 执行CANN环境变量配置脚本时设置，不建议用户修改。默认为/usr/local/Ascend/cann/opp。                                                                                                                                                                                                                                                                                                                                                                                                 |
| GLOO\_SOCKET\_IFNAME                | Gloo通信网卡配置。                                         | 可选    | 使用**ifconfig**或**ip a**命令查看服务器网卡名称，推荐配置为lo，多机时需改为可进行多机通信的网卡名称。                                                                                                                                                                                                                                                                                                                                                                                           |
| ENABLE\_FAST\_HASHMAP               | 是否启用快速哈希表                                           | 可选    | 字符串，支持"true"、"yes"、"1"表示启用，其他值表示不启用，默认为false。                                                                                                                                                                                                                                                                                                                                                                                                            |
| EMB\_MEMORY\_POOL\_SIZE             | 快速哈希表的embedding内存池大小                                | 可选    | 整数，默认为102400，取值范围：\[1, 200000]。                                                                                                                                                                                                                                                                                                                                                                                                                          |
| FAST\_HASHMAP\_RESERVE\_BUCKET\_NUM | 快速哈希表预留桶数量                                          | 可选    | 整数，默认为2097152，取值范围：\[128, 4294967291]。                                                                                                                                                                                                                                                                                                                                                                                                                   |
| EMB\_MEMORY\_POOL\_THREAD\_NUM      | 快速哈希表embedding内存池处理线程数                              | 可选    | 整数，默认为4，取值范围：\[1, 1024]。                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| EMBCACHE\_SIZE\_ON\_DEVICE\_MEM     | HBM embedding缓存大小（单位：字节）                            | 可选    | 整数，默认为17179869184（16GB），取值范围：\[1, 设备可用内存]。                                                                                                                                                                                                                                                                                                                                                                                                               |
| DO\_EC\_LOCAL\_UNIQUE               | 多级缓存是否启用EC local unique                             | 可选    | 字符串，支持"true"、"1"、"yes"表示启用，其他值表示不启用。默认为false。                                                                                                                                                                                                                                                                                                                                                                                                            |
| LOCAL\_UNIQUE\_PARALLEL\_BATCH\_NUM | EmbCacheTrainPipelineSparseDist中Local unique并行处理批次数 | 可选    | 整数，默认为2，取值范围：\[1, 24]。                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ENABLE\_PARALLEL\_GLOBAL\_UNIQUE    | 是否启用并行Global Unique处理                               | 可选    | 字符串，1表示启用，其他值表示不启用。默认为0，表示不启用。                                                                                                                                                                                                                                                                                                                                                                                                                           |
| GLOG\_stderrthreshold               | 设置多级缓存C++模块的日志级别。                                   | 可选    | 整数，默认为1（WARN）。取值范围：<ul><li>-2：TRACE</li><li>-1：DEBUG</li><li>0：INFO</li><li>1：WARN</li><li>2：ERROR</li></ul>                                                                                                                                                                                                                                                                                                                                                   |
| SOC_VERSION               | fbgemm_ascend和rec_cust_ops算子包加载时会自动探测环境上的NPU芯片版本并加载对应芯片版本的算子，自动探测失败时可通过设置该环境变量值来指定加载对应芯片版本的算子。                                   | 可选    | 字符串，无默认值。无固定取值范围，设置值时可参考：<ul><li>Ascend910B：设置算子包加载Atlas A2训练系列产品算子</li><li>Ascend910_93：设置算子包加载Atlas A3训练系列产品算子</li><li>Ascend950：设置算子包加载Ascend 950PR&950DT系列产品算子</li><li>其他值：设置算子包加载Ascend 950PR&950DT系列产品算子</li></ul>                                                                                                                                                                                                                                                                                                                                                   |

## 卸载<a name="ZH-CN_TOPIC_0000002302389376"></a>

用户如需移除Rec SDK Torch软件包和TorchRec昇腾注册包，可根据安装方式参考以下命令进行卸载。

- **基于一键安装部署软件包（离线安装）方式安装**：

    ```bash
    # 卸载Rec SDK Torch主包，并连带卸载TorchRec昇腾注册包
    pip3 uninstall torch_rec_v1 -y
    ```

- **基于源码编译方式安装**：

    ```bash
    # 卸载Rec SDK Torch推荐算法框架包
    pip3 uninstall hybrid_torchrec -y
    pip3 uninstall torchrec_embcache -y
    # 卸载TorchRec昇腾注册包
    pip3 uninstall torchrec -y
    ```

用户如需移除Rec SDK Torch自定义算子相关包，可参考以下命令进行卸载。其中：

- 自定义算子包（rec_cust_ops、fbgemm_ascend）实际安装在Python环境的site-packages目录下（rec_cust_ops/custom_opp/\<芯片变体\>、fbgemm_ascend/opp/\<芯片变体\>），运行时会通过ASCEND_CUSTOM_OPP_PATH注册；CANN的/usr/local/Ascend/cann/opp/vendors/下默认不会生成自定义算子目录。
- 卸载自定义算子时，执行`pip3 uninstall rec_cust_ops fbgemm_ascend`并删除site-packages下对应的custom_opp/opp目录即可。可以通过[ai_core_op](https://gitcode.com/Ascend/RecSDK/tree/develop/cust_op/ascendc_op/ai_core_op)查看Rec SDK的自定义算子目录。

```bash
# 卸载自定义算子相关包（源码编译安装与基于Release版本安装均适用）
pip3 uninstall rec_cust_ops -y
pip3 uninstall fbgemm_ascend -y

# 卸载fbgemm_ascend包内的PyTorch适配层动态库（以实际文件名卸载，如 fbgemm_ascend_py_a2a3.so、fbgemm_ascend_py_a5.so）
PACKAGE_PATH=$(python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))")
if [ -d "$PACKAGE_PATH/fbgemm_ascend" ]; then
  rm -rf "$PACKAGE_PATH/fbgemm_ascend"
else
  echo "no fbgemm_ascend package"
fi

# 若历史版本曾安装至CANN vendors目录，需一并删除对应文件夹（目录不存在时跳过）
rm -rf /usr/local/Ascend/cann/opp/vendors/asynchronous_complete_cumsum
rm -rf /usr/local/Ascend/cann/opp/vendors/backward_codegen_adagrad_unweighted_exact
rm -rf /usr/local/Ascend/cann/opp/vendors/permute2d_sparse_data
rm -rf /usr/local/Ascend/cann/opp/vendors/split_embedding_codegen_forward_unweighted
```

## 升级<a name="ZH-CN_TOPIC_0000002302389340"></a>

用户如需将当前版本的Rec SDK Torch升级至最新版本，可将最新的Rec SDK Torch软件包上传至安装环境后，在软件包所在目录下使用命令进行升级，具体命令如下。

1. 升级Rec SDK Torch新版本时，需要先手动卸载旧版本。具体操作请参考[卸载](#卸载)。
2. 参考[安装Rec SDK Torch](#section182972951211)重新安装Rec SDK Torch。
