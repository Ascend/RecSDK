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

#ifndef EMBEDDING_CACHE_CONSTANTS_H
#define EMBEDDING_CACHE_CONSTANTS_H

#include <cstdint>
#include <stddef.h>

namespace Embcache {

const int INVALID_EMB_SIZE = -1;

constexpr float CONSTANT_VALUE_MAX = 1e9;
constexpr float CONSTANT_VALUE_MIN = -1e9;

constexpr float NORMAL_MEAN_MAX = 1e9;
constexpr float NORMAL_MEAN_MIN = -1e9;

constexpr float NORMAL_STDDEV_MAX = 100;
constexpr float NORMAL_STDDEV_MIN = 0;

constexpr float INIT_K_MAX = 10000;
constexpr float INIT_K_MIN = -10000;

constexpr int64_t INVALID_KEY = -1;

const size_t MEMSET_S_MAX_SIZE = 2LL * 1024 * 1024 * 1024 - 1;  // 2GB - 1 bytes

struct EmbMemPoolConfigConstants {
    static constexpr uint64_t bufferSize = 1024;
    // 512 * 1024 * 1024 * 128 (emb_dim) * 4 (fp32) = 256 GB
    static constexpr uint64_t hostVocabSize = 512 * 1024 * 1024;
    static constexpr uint32_t refillThreadNum = 4;
};

constexpr uint64_t FAST_HASHMAP_RESERVE_BUCKET_NUM = 2 * 1024 * 1024;

constexpr float SHOWCLICK_OPEN_THRESHOLD = 0.0f;

}  // namespace Embcache
#endif  // EMBEDDING_CACHE_CONSTANTS_H
