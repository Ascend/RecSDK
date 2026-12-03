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

#ifndef EMBEDDING_CACHE_ASYNC_TASK_H
#define EMBEDDING_CACHE_ASYNC_TASK_H
#include <future>
#include <any>
#include <functional>
#include <thread>
#include <chrono>
#include <vector>

#include "thread_pool.h"

namespace Embcache {

template <typename T>
class AsyncTask {
public:
    template <typename Func>
    explicit AsyncTask(Func&& func)
    {
        auto task_ptr = std::make_shared<std::packaged_task<T()>>(std::forward<Func>(func));
        future_ = task_ptr->get_future();
        GetAsyncTaskPool().enqueue([task_ptr]() { (*task_ptr)(); });
    }

    T get()
    {
        return future_.get();
    }

private:
    std::future<T> future_;
};
}  // namespace Embcache

#endif  // EMBEDDING_CACHE_ASYNC_TASK_H
