/*
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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
#include "hash_bucket.h"

namespace Embcache {

FkvState NetHashBucket::Put(uint64_t key, uint64_t& value, const std::function<BeforePutFuncState()>& beforePutFunc)
{
    /* don't put them into loop, flat code is faster than loop */
    uint64_t oldKey = 0;
    if (keys[BUCKET_IDX_FIRST].load(std::memory_order_relaxed) == 0 &&
        keys[BUCKET_IDX_FIRST].compare_exchange_strong(oldKey, key)) {
        BeforePutFuncState ret = beforePutFunc();
        if (HM_UNLIKELY(ret == BeforePutFuncState::BEFORE_FAIL)) {
            keys[BUCKET_IDX_FIRST] = 0;
            return FkvState::FKV_BEFORE_PUT_FUNC_FAIL;
        }
        if (HM_UNLIKELY(ret == BeforePutFuncState::BEFORE_NO_SPACE)) {
            keys[BUCKET_IDX_FIRST] = 0;
            return FkvState::FKV_NO_SPACE;
        }
        values[BUCKET_IDX_FIRST] = value;
        return FkvState::FKV_NOT_EXIST;
    }

    if (HM_UNLIKELY(oldKey == key)) {
        return FkvState::FKV_KEY_CONFLICT;
    }

    oldKey = 0;
    if (keys[BUCKET_IDX_SECOND].load(std::memory_order_relaxed) == 0 &&
        keys[BUCKET_IDX_SECOND].compare_exchange_strong(oldKey, key)) {
        BeforePutFuncState ret = beforePutFunc();
        if (HM_UNLIKELY(ret == BeforePutFuncState::BEFORE_FAIL)) {
            keys[BUCKET_IDX_SECOND] = 0;
            return FkvState::FKV_BEFORE_PUT_FUNC_FAIL;
        }
        if (HM_UNLIKELY(ret == BeforePutFuncState::BEFORE_NO_SPACE)) {
            keys[BUCKET_IDX_SECOND] = 0;
            return FkvState::FKV_NO_SPACE;
        }
        values[BUCKET_IDX_SECOND] = value;
        return FkvState::FKV_NOT_EXIST;
    }

    if (HM_UNLIKELY(oldKey == key)) {
        return FkvState::FKV_KEY_CONFLICT;
    }

    oldKey = 0;
    if (keys[BUCKET_IDX_THIRD].load(std::memory_order_relaxed) == 0 &&
        keys[BUCKET_IDX_THIRD].compare_exchange_strong(oldKey, key)) {
        BeforePutFuncState ret = beforePutFunc();
        if (HM_UNLIKELY(ret == BeforePutFuncState::BEFORE_FAIL)) {
            keys[BUCKET_IDX_THIRD] = 0;
            return FkvState::FKV_BEFORE_PUT_FUNC_FAIL;
        }
        if (HM_UNLIKELY(ret == BeforePutFuncState::BEFORE_NO_SPACE)) {
            keys[BUCKET_IDX_THIRD] = 0;
            return FkvState::FKV_NO_SPACE;
        }
        values[BUCKET_IDX_THIRD] = value;
        return FkvState::FKV_NOT_EXIST;
    }

    if (HM_UNLIKELY(oldKey == key)) {
        return FkvState::FKV_KEY_CONFLICT;
    }

    return FkvState::FKV_FAIL;
}

bool NetHashBucket::Find(const uint64_t key, uint64_t& value)
{
    /*
     * expand the loop, instead of put them into a for/while loop for performance
     */
    if (key == keys[BUCKET_IDX_FIRST].load(std::memory_order_relaxed)) {
        value = values[BUCKET_IDX_FIRST];
        return true;
    }

    if (key == keys[BUCKET_IDX_SECOND].load(std::memory_order_relaxed)) {
        value = values[BUCKET_IDX_SECOND];
        return true;
    }

    if (key == keys[BUCKET_IDX_THIRD].load(std::memory_order_relaxed)) {
        value = values[BUCKET_IDX_THIRD];
        return true;
    }

    return false;
}

FkvState NetHashBucket::Remove(uint64_t key)
{
    /* don't put them into loop, flat code is faster than loop */
    uint64_t oldValue = key;
    if (keys[BUCKET_IDX_FIRST].load(std::memory_order_relaxed) == key &&
        keys[BUCKET_IDX_FIRST].compare_exchange_strong(oldValue, 0)) {
        values[BUCKET_IDX_FIRST] = 0;
        return FkvState::FKV_EXIST;
    }
    if (HM_UNLIKELY(oldValue == 0)) {
        return FkvState::FKV_EXIST;
    }
    oldValue = key;

    if (keys[BUCKET_IDX_SECOND].load(std::memory_order_relaxed) == key &&
        keys[BUCKET_IDX_SECOND].compare_exchange_strong(oldValue, 0)) {
        values[BUCKET_IDX_SECOND] = 0;
        return FkvState::FKV_EXIST;
    }
    if (HM_UNLIKELY(oldValue == 0)) {
        return FkvState::FKV_EXIST;
    }
    oldValue = key;

    if (keys[BUCKET_IDX_THIRD].load(std::memory_order_relaxed) == key &&
        keys[BUCKET_IDX_THIRD].compare_exchange_strong(oldValue, 0)) {
        values[BUCKET_IDX_THIRD] = 0;
        return FkvState::FKV_EXIST;
    }
    if (HM_UNLIKELY(oldValue == 0)) {
        return FkvState::FKV_EXIST;
    }

    return FkvState::FKV_NOT_EXIST;
}

FkvState NetHashBucket::Remove(uint64_t key, const std::function<BeforeRemoveFuncState(uint64_t)>& beforeRemoveFunc)
{
    /* don't put them into loop, flat code is faster than loop */
    uint64_t oldValue = key;
    if (keys[BUCKET_IDX_FIRST].load(std::memory_order_relaxed) == key &&
        keys[BUCKET_IDX_FIRST].compare_exchange_strong(oldValue, 0)) {
        if (HM_UNLIKELY(beforeRemoveFunc(values[BUCKET_IDX_FIRST]) == BeforeRemoveFuncState::BEFORE_FAIL)) {
            return FkvState::FKV_BEFORE_REMOVE_FUNC_FAIL;
        }

        values[BUCKET_IDX_FIRST] = 0;
        return FkvState::FKV_EXIST;
    }
    if (HM_UNLIKELY(oldValue == 0)) {
        return FkvState::FKV_EXIST;
    }
    oldValue = key;

    if (keys[BUCKET_IDX_SECOND].load(std::memory_order_relaxed) == key &&
        keys[BUCKET_IDX_SECOND].compare_exchange_strong(oldValue, 0)) {
        if (HM_UNLIKELY(beforeRemoveFunc(values[BUCKET_IDX_SECOND]) == BeforeRemoveFuncState::BEFORE_FAIL)) {
            return FkvState::FKV_BEFORE_REMOVE_FUNC_FAIL;
        }

        values[BUCKET_IDX_SECOND] = 0;
        return FkvState::FKV_EXIST;
    }
    if (HM_UNLIKELY(oldValue == 0)) {
        return FkvState::FKV_EXIST;
    }
    oldValue = key;

    if (keys[BUCKET_IDX_THIRD].load(std::memory_order_relaxed) == key &&
        keys[BUCKET_IDX_THIRD].compare_exchange_strong(oldValue, 0)) {
        if (HM_UNLIKELY(beforeRemoveFunc(values[BUCKET_IDX_THIRD]) == BeforeRemoveFuncState::BEFORE_FAIL)) {
            return FkvState::FKV_BEFORE_REMOVE_FUNC_FAIL;
        }

        values[BUCKET_IDX_THIRD] = 0;
        return FkvState::FKV_EXIST;
    }
    if (HM_UNLIKELY(oldValue == 0)) {
        return FkvState::FKV_EXIST;
    }

    return FkvState::FKV_NOT_EXIST;
}

}  // namespace Embcache
