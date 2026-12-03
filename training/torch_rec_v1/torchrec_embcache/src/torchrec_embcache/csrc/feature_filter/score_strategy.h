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

#ifndef SCORE_STRATEGY_H
#define SCORE_STRATEGY_H

#include <cstdint>
#include <cmath>
#include <limits>
#include "common/common.h"

namespace Embcache {

// 比较函数用于升序排序，score1 < score2 返回true，score相等时，按key升序排序
inline bool CompareShowClickEvictScore(const std::pair<int64_t, double>& a, const std::pair<int64_t, double>& b)
{
    // score相等时，按key升序排序，id小的先淘汰
    if (std::fabs(a.second - b.second) < std::numeric_limits<double>::epsilon()) {
        return a.first < b.first;  // 分数相等时，按key升序排序
    }
    // return IsFloatLess(a.second, b.second);  // 分数不等时，按分数升序排序
    return a.second < b.second;  // 分数不等时，按分数升序排序
}

// 计算准入分数 score = alpha * showCount + beta * clickCount
inline double ComputeShowClickAdmitScore(int64_t count, int64_t click, const ShowClickParams& config)
{
    return config.alpha * count + config.beta * click;
}

// 计算淘汰分数 score = (oldScore + alpha * count + beta * click) * scoreDecay
inline double ComputeShowClickEvictScore(double oldScore, int64_t count, int64_t click, const ShowClickParams& config)
{
    double new_score = oldScore + config.alpha * count + config.beta * click;
    new_score = new_score * config.scoreDecay;
    return new_score;
}

}  // namespace Embcache

#endif  // SCORE_STRATEGY_H
