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

#ifndef EMBEDDING_CACHE_UTILS_TIMECOST_H
#define EMBEDDING_CACHE_UTILS_TIMECOST_H

#include <chrono>

namespace Embcache {

class TimeCost {
public:
    TimeCost()
    {
        start_ = std::chrono::high_resolution_clock::now();
    }

    double ElapsedSec()
    {
        std::chrono::high_resolution_clock::time_point end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> d = std::chrono::duration_cast<std::chrono::duration<double>>(end - start_);
        return d.count();
    }

    size_t ElapsedMS()
    {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::milliseconds d = std::chrono::duration_cast<std::chrono::milliseconds>(end - start_);
        return d.count();
    }

    size_t ElapsedUS()
    {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::microseconds d = std::chrono::duration_cast<std::chrono::microseconds>(end - start_);
        return d.count();
    }

    size_t ElapsedNS()
    {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::nanoseconds d = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_);
        return d.count();
    }

private:
    std::chrono::high_resolution_clock::time_point start_;
};

}  // namespace Embcache
#endif  // EMBEDDING_CACHE_UTILS_TIMECOST_H
