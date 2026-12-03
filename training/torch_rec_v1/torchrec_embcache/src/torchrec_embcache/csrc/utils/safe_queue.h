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

#ifndef EMBEDDING_CACHE_UTILS_SAFE_QUEUE_H
#define EMBEDDING_CACHE_UTILS_SAFE_QUEUE_H

#include <queue>
#include <mutex>

namespace Embcache {

template <typename T>
class SafeQueue {
public:
    void push(const T& e)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        dataQueue_.push(e);
    }

    bool pop(T& e)
    {
        std::lock_guard<std::mutex> lk(mtx_);
        if (dataQueue_.empty()) {
            return false;
        }
        e = dataQueue_.front();
        dataQueue_.pop();
        return true;
    }

private:
    std::mutex mtx_;
    std::queue<T> dataQueue_;
};

}  // namespace Embcache
#endif  // EMBEDDING_CACHE_UTILS_SAFE_QUEUE_H
