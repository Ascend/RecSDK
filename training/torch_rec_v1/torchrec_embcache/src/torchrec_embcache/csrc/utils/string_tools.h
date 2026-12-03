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

#ifndef EMBEDDING_CACHE_UTILS_STRING_TOOLS_H
#define EMBEDDING_CACHE_UTILS_STRING_TOOLS_H

#include <vector>
#include <string>
#include <sstream>

namespace Embcache {

class StringTools {
public:
    template <typename K, typename V>
    static std::string ToString(std::vector<std::pair<K, V>>& items)
    {
        std::stringstream ss;
        ss << "[";
        for (size_t i = 0; i < items.size(); i++) {
            ss << items[i].first << ":" << items[i].second;
            if (i != items.size() - 1) {
                ss << ", ";
            }
        }
        ss << "]";
        return ss.str();
    }

    template <typename T>
    static std::string ToString(const std::vector<T>& items)
    {
        std::stringstream ss;
        ss << "[";
        for (size_t i = 0; i < items.size(); i++) {
            ss << items[i];
            if (i != items.size() - 1) {
                ss << ", ";
            }
        }
        ss << "]";
        return ss.str();
    }

    template <typename T>
    static std::string ToString(const T* data, size_t size)
    {
        if (data == nullptr || size == 0) {
            return "[]";
        }

        std::stringstream ss;
        ss << "[";
        for (size_t i = 0; i < size; ++i) {
            if (i != 0) {
                ss << ", ";
            }
            ss << data[i];
        }
        ss << "]";

        return ss.str();
    }
};

}  // namespace Embcache
#endif  // EMBEDDING_CACHE_UTILS_STRING_TOOLS_H
