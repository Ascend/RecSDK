# 版权头模板

以下模板是唯一合规写法。RecSDK 仓内现存的同类文件可能仍停留在旧写法（例如 `Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.`），不能作为模板依据；发现与模板不一致时按模板修正。

## 1. 纯华为文件

### C / C++ / Header

```cpp
/*
 * Copyright 2025 Huawei Technologies Co., Ltd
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
```

### Python

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
```

### Shell / CMake

```bash
# Copyright 2025 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
```

纯华为文件只有 `Copyright 2025 Huawei Technologies Co., Ltd` 一种合法写法：不带 `(c)`，不带 `All rights reserved.`。`Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.` 只允许作为派生文件里复制上游版权行后替换主体名的结果，不能用在纯华为文件的 Apache-2.0 头里；纯华为文件里出现该写法说明漏改，需替换为前者。

## 2. 南向（NVIDIA recsys-examples，Apache-2.0）

用于 `inference/`，以及 `training/torch_rec_v2/` 中派生自 NVIDIA 的文件。

C / C++：

```cpp
/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
* SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *        http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================*/
```

Python：

```python
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
```

## 3. FBGEMM（cust_op，BSD-style）

用于 `cust_op/` 下派生自 `fbgemm_gpu` 的文件。**保留上游版权头原样，把上游版权行复制一行，仅将 `Meta Platforms, Inc. and affiliates.` 替换为 `Huawei Technologies Co., Ltd.`，其余（`Copyright (c)`、`All rights reserved.` 和许可正文）保持不变；不新增 Apache 头，不改写上游许可**。

```cpp
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * Copyright (c) Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * <从 FBGEMM v1.5.0 对应文件原样复制的许可正文>
 */
```

现有 `cust_op/framework/torch_plugin/torch_library/split_embedding_codegen_forward_unweighted/` 下的文件把 Huawei 行写在了 Meta 行之前，属于 `UPSTREAM_ORDER`：把 Huawei 行移到 Meta 行正下方即可，其余内容一字不改。

## 4. TorchRec（training/torch_rec_v1，BSD-style）

Python：

```python
#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) Huawei Technologies Co., Ltd.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
```

C / C++：

```cpp
/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * Copyright (c) Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */
```

Meta 版权行复制一行后，仅把 `Meta Platforms, Inc. and affiliates.` 替换为 `Huawei Technologies Co., Ltd.`，即得到 `Copyright (c) Huawei Technologies Co., Ltd.`；不要改成 `Huawei Platforms, Inc. and affiliates.` 之类的变体。Huawei 行位置必须在 Meta 行之后；只要保留了 Meta 的 BSD 正文，就属于派生文件，需要登记 upstream。

## 5. 常见错误写法

| 错误 | 问题 | 修法 |
|---|---|---|
| 只有 `Copyright (c) Huawei ... All rights reserved.` | 缺许可正文 | 补 Apache-2.0 正文（纯华为）或补上游版权（派生） |
| 头部出现多个不同版权主体（混合版权头） | 来源不明，不能按头部推断或直接整改 | 先向用户询问并要求提供上游仓库 URL 与版本/commit，完成代码比对后再处理 |
| 纯华为文件写 `Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.` | 非规范写法，属于漏改 | 改为 `Copyright <年份> Huawei Technologies Co., Ltd`，去掉 `(c)` 和 `All rights reserved.` |
| Huawei 行在上、Meta/NVIDIA 行在下 | 顺序反了 | 把 Huawei 行移到 Meta/NVIDIA 版权行之后，许可正文不动 |
| 把上游 BSD 头整体换成 Apache 头 | 改写了上游许可 | 恢复上游版权与许可正文，复制 Meta/NVIDIA 版权行并仅把主体名替换为 Huawei |
| 保留 BSD/MIT 正文但无上游版权 | 来源不可追溯 | 补上游版权行并登记 upstream |
| 有上游版权但 layout 无记录 | upstream 未登记 | 追加 `type: upstream` |
| 自拟“华为版”许可正文 | 与上游不一致 | 从上游文件逐字复制 |
