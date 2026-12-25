/*
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "model_loader.h"

#include <iostream>
#include <limits>
#include <stdexcept>

#include <c10/core/DeviceType.h>

namespace dlrm_infer {

namespace {

// 注册 "npu" 设备名（PrivateUse1 别名）。
// torch_npu 在 Python 侧由 import 触发同一注册（rename_privateuse1_backend）；
// 纯 C++ 进程需显式注册，否则 c10::Device("npu:0") 解析失败。
void EnsureNpuDeviceRegistered()
{
    if (!c10::is_privateuse1_backend_registered()) {
        c10::register_privateuse1_backend("npu");
    }
}

// torch_npu 的 AOTIModelContainerRunnerNpu 是内部类（符号未导出），纯 C++ 无法直接
// 使用；这里定义公有转发子类，把 protected 的基类构造暴露出来，注册进 runner 工厂。
// 基类按包内设备串（"npu:0"）创建容器并执行，设备无关。
class NpuRunner : public torch::inductor::AOTIModelContainerRunner {
public:
    NpuRunner(const std::string& model_so_path, size_t num_models, const std::string& device_str,
              const std::string& cubin_dir, bool run_single_threaded)
        : torch::inductor::AOTIModelContainerRunner(model_so_path, num_models, device_str, cubin_dir,
                                                    run_single_threaded)
    {
    }
};

std::unique_ptr<torch::inductor::AOTIModelContainerRunner> CreateNpuRunner(const std::string& model_so_path,
                                                                           size_t num_models,
                                                                           const std::string& device_str,
                                                                           const std::string& bin_dir,
                                                                           const bool run_single_threaded)
{
    return std::make_unique<NpuRunner>(model_so_path, num_models, device_str, bin_dir, run_single_threaded);
}

// 注册 "npu" runner 工厂。
// 说明：torch_npu 的注册在 Python 侧由 initAOTIRunnerBindingsNpu() 完成；
// 纯 C++ 进程不会触发，因此这里显式注册（幂等）。
void EnsureNpuRunnerRegistered()
{
    static bool done = false;
    if (done)
        return;
    torch::inductor::getAOTIModelRunnerRegistry()["npu"] = &CreateNpuRunner;
    done = true;
}

}  // namespace

std::unique_ptr<AOTIModel> ModelLoader::Load(const std::string& package_path, int64_t device_id)
{
    // device_id 来自 CLI（--device），最终会窄化为 c10::DeviceIndex(int8_t)：
    // 先做范围校验，避免越界值截断后与 device_str 语义分叉。
    const int64_t kMaxDev = static_cast<int64_t>(std::numeric_limits<c10::DeviceIndex>::max());
    if (device_id < 0 || device_id > kMaxDev) {
        throw std::invalid_argument("device_id 越界: " + std::to_string(device_id) + "（合法范围 0~" +
                                    std::to_string(kMaxDev) + "）");
    }

    EnsureNpuDeviceRegistered();
    EnsureNpuRunnerRegistered();

    auto model = std::make_unique<AOTIModel>();
    model->device_id = device_id;
    model->device_str = "npu:" + std::to_string(device_id);

    // 构造函数（torch 2.10 实测头文件）:
    //   AOTIModelPackageLoader(package_path, model_name="model",
    //                          run_single_threaded=false, num_runners=1,
    //                          device_index=-1)
    model->loader = std::make_unique<torch::inductor::AOTIModelPackageLoader>(package_path, "model", false, 1,
                                                                              static_cast<c10::DeviceIndex>(device_id));

    // 元信息打印：get_call_spec() 返回 [输入规格, 输出规格]（本模型实测 2 条），
    // 仅作加载确认信息；读取失败降级为告警，不影响加载与推理（推理侧有形状校验兜底）。
    try {
        auto spec = model->loader->get_call_spec();
        std::cout << "[ModelLoader] 加载成功: " << package_path << '\n';
        std::cout << "[ModelLoader] device=" << model->device_str << " call_spec 条数=" << spec.size() << '\n';
    } catch (const std::exception& e) {
        std::cerr << "[ModelLoader] 元信息读取失败（不影响加载）: " << e.what() << '\n';
    }
    return model;
}

}  // namespace dlrm_infer
