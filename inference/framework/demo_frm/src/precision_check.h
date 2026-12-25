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

#pragma once

#include <string>
#include <vector>

#include "inference_service.h"

namespace dlrm_infer {

// 打印对拍报告表格；返回是否全部通过
bool PrintReports(const std::vector<BatchReport>& reports);

// 打印端到端指标报告；返回是否通过
bool PrintMetricReport(const MetricReport& report);

}  // namespace dlrm_infer
