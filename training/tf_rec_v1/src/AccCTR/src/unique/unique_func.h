/*
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#ifndef SRC_UTILS_UNIQUE_H
#define SRC_UTILS_UNIQUE_H

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <map>
#include <limits>
#include <unistd.h>

#include "securec.h"

#include "common/util/error_code.h"
#include "common/util/external_threader.h"
#include "common_exception.h"
#include "defines.h"
#include "external_logger.h"
#include "spinlock.h"
#include "factory.h"

namespace ock {
namespace ctr {
#ifndef LIKELY
#define LIKELY(x) __builtin_expect(!!(x), 1)
#endif

#ifndef UNLIKELY
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#endif

using UniqueOutSelf = struct UniqueSelf {
    void* uniqueId = nullptr;            // 去重分桶填充之后最终的的ids(需要用户申请)必选
    uint32_t* index = nullptr;           // 去重后id的索引位置(需要用户申请)必选
    void* uniqueIdInBucket = nullptr;    // 去重之后的分桶内的ids(需要用户申请) shard开启后必选
    int* uniqueIdCntInBucket = nullptr;  // 每个桶去重后的id个数(需要用户申请) shard开启后必选
    int* idCnt = nullptr;                // 每个id的重复次数(需要用户申请) idCnt开启后必选
    int* idCntFill = nullptr;  // 每个id的重复次数带了填充(需要用户申请) idCnt和padding开启后必选
    int uniqueIdCnt = 0;       // 每个桶去重后的id个数(需要用户申请)
};

constexpr int UNIQUE_MAX_BUCKET_WIDTH = 6;

template <DataType>
struct Map {};
template <>
struct Map<DataType::INT64> {
    using type = int64_t;
};

template <>
struct Map<DataType::INT32> {
    using type = int32_t;
};

template <DataType A>
typename Map<A>::type* TypeTrans(void* input)
{
    return reinterpret_cast<typename Map<A>::type*>(input);
}

using StrategyFun = int (*)(const uint64_t& val, const int& groupCount);

class BucketStrategies {
public:
    static int SimpleGroupFun(const uint64_t& val, const int& groupCount)
    {
        if (groupCount == 0) {
            throw std::invalid_argument("groupCount cannot be zero.");
        }
        return val % groupCount;
    }
};

class GroupMethod {
public:
    inline int GroupCount() const
    {
        return groupCount_;
    }

    inline int GroupId(uint64_t val)
    {
        return strategyFun_(val, groupCount_);
    }
    void SetGroupCount(int count)
    {
        groupCount_ = count;
    }

    void SetStrategyFun(StrategyFun strategyFun)
    {
        strategyFun_ = strategyFun;
    }

    void SetStrategyFunByConf(BucketStrategy bucketStrategy)
    {
        if (bucketStrategy == BucketStrategy::MODULO) {
            SetStrategyFun(BucketStrategies::SimpleGroupFun);
        }
    }

private:
    int groupCount_;
    StrategyFun strategyFun_;
};

class Dedup {
    static constexpr uint32_t K_MINIMAL_WORKLOAD_PER_WORKER = 1 << 12;
    static constexpr size_t K_ALIGNMENT = 64;
    static const int kDefaultBucketCount = 1 << 24;
    static const int8_t n = UNIQUE_MAX_BUCKET_WIDTH;

    template <int M>
    struct Meta {
        static_assert(M <= UNIQUE_MAX_BUCKET_WIDTH, "should be no larger than max bucket width");
        SpinLockG lock;
        volatile int8_t count{};
        uint32_t replaceBase{};
        volatile uint64_t data[M]{};
    } __attribute__((__aligned__(64)));

    struct Statistics {
        uint64_t totalUniques = 0;
        uint64_t totalOverflowUniques = 0;
    };

public:
    explicit Dedup(int bucketCountPower2, int groups, bool idCountEnable)
        : bucketCount_(bucketCountPower2),
          bucketCountMask_(bucketCountPower2 - 1),
          groupCount_(groups),
          idCountEnable_(idCountEnable)
    {
        bucketCount_ = static_cast<uint64_t>(bucketCountPower2);
        bucketCountMask_ = bucketCount_ - 1;
        groupCount_ = groups;
        InitTable();
        Clear(bucketCount_);
    }

    ~Dedup()
    {
        if (table_ != nullptr) {
            free(table_);
            table_ = nullptr;
        }
    }

public:
    void Insert(uint64_t val);
    int32_t GetReplaceOffsetUnsafe(uint64_t val);
    void InitTable();
    void Clear(uint64_t newBucketCountPowerOf2);
    void NewParameter();

    template <DataType T>
    uint32_t UniqueRaw(void* output, uint32_t priorTotal)
    {
        if (output == nullptr) {
            throw std::invalid_argument("Dedup::UniqueRaw get nullptr");
        }
        uint32_t total = priorTotal;
        uint32_t replaceOffset = priorTotal;
        auto out = TypeTrans<T>(output);
        for (uint64_t i = 0; i < bucketCount_; ++i) {
            Meta<n>* bucket = &table_[i];
            if (bucket->count == 0) {
                continue;
            }
            bucket->replaceBase = replaceOffset;
            for (int j = 0; j < bucket->count; ++j) {
                out[total] = static_cast<int64_t>(bucket->data[j]);
                ++total;
            }
            replaceOffset += bucket->count;
        }
        auto it = overflow_.begin();
        int32_t totalOverflow = 0;
        while (it != overflow_.end()) {
            out[total] = it->first;
            it->second = replaceOffset++;
            ++total;
            ++it;
            ++totalOverflow;
        }

        // set total overflow count
        stats_.totalUniques = static_cast<uint64_t>(total - priorTotal);
        stats_.totalOverflowUniques = static_cast<uint64_t>(totalOverflow);
        return total - priorTotal;
    }

private:
    uint64_t bucketCount_ = static_cast<uint64_t>(kDefaultBucketCount);
    uint64_t bucketCountMask_;
    int groupCount_ = 1;
    int largeCount_{0};
    Meta<n>* table_{};
    std::unordered_map<uint64_t, uint32_t> overflow_;
    SpinLockG overflowMutex_;
    Statistics stats_;
    bool idCountEnable_{false};

    static inline uint64_t Hash(uint64_t val)
    {
        return val ^ (val >> HASH_L_L) ^ (val >> HASH_L) ^ (val >> HASH_H);
    }

    void InsertOverflow(uint64_t val)
    {
        std::lock_guard<SpinLockG> lg(overflowMutex_);
        auto it = overflow_.find(val);
        if (it == overflow_.end()) {
            overflow_[val] = 0;
        }
    }

    int32_t GetReplaceOffsetFromOverflowUnsafe(uint64_t val)
    {
        auto it = overflow_.find(val);
        return (it != overflow_.end()) ? it->second : -1;
    }
};  // Dedup

class ShardedDedup {
    static constexpr uint32_t K_MINIMAL_WORKLOAD_PER_WORKER = 1 << 13;
    static constexpr int K_DEFAULT_DUPLICATE_RATIO = 4;
    static constexpr int K_BUCKET_WIDTH = 4;
    static constexpr int CLEAR_WAIT_TIME = 10;

public:
    using DedupT = Dedup;

    ShardedDedup(const GroupMethod& groupMethod, const UniqueConf& uniqueConf,
                 int estimatedDuplicateRatio = K_DEFAULT_DUPLICATE_RATIO)
        : groupMethod_(groupMethod),
          bucketCountPower2_(DEFAULT_NUM),
          conf(uniqueConf),
          partSize(0)
    {
        const int numOfGroupsInShard = groupMethod_.GroupCount();
        uint32_t totalSize = conf.desiredSize + (conf.desiredSize >> 1);
        while (static_cast<uint32_t>(bucketCountPower2_ * K_BUCKET_WIDTH * numOfGroupsInShard *
                                     estimatedDuplicateRatio) < totalSize) {
            bucketCountPower2_ <<= 1;
        }

        idCountEnable_ = (conf.outputType == OutputType::ENHANCED) && conf.useIdCount;
        for (int32_t i = 0; i < numOfGroupsInShard; ++i) {
            auto obj = new DedupT(bucketCountPower2_, numOfGroupsInShard, idCountEnable_);
            dedupShards_.emplace_back(obj);
        }
    }

    ~ShardedDedup() = default;

    int StartNewRound()
    {
        for (auto& s : dedupShards_) {
            s->NewParameter();
        }
        clearFinish_ = true;
        return 0;
    }

public:
    template <DataType T>
    int Compute(UniqueIn& uniqueIn, UniqueOutSelf& uniqueOut)
    {
        if (firstEnter_) {
            pool_.SetNumThreads(1);
            firstEnter_ = false;
        }

        while (!clearFinish_) {
            usleep(CLEAR_WAIT_TIME);
        }

        clearFinish_ = false;
        size_t threadNum = CalThreadNum();
        partSize = (uniqueIn.inputIdCnt + threadNum - 1) / threadNum;

        int ret = InsertVal<T>(uniqueIn, threadNum);
        if (ret != H_OK) {
            return ret;
        }

        DoUniqueRaw<T>(uniqueOut);

        partSize = CacheLineAlign(partSize);

        if (!IsPaddingValid(uniqueOut)) {
            return H_PADDING_SMALL;
        }

        std::vector<size_t> totalUniqueSize;
        totalUniqueSize.resize(conf.shardingNum);

        if (conf.outputType == OutputType::ENHANCED) {
            int totalNumber = 0;
            for (int i = 0; i < conf.shardingNum; i++) {
                totalUniqueSize[i] = static_cast<size_t>(totalNumber);
                if (conf.useSharding) {
                    totalNumber += uniqueOut.uniqueIdCntInBucket[i];
                }
            }
        }

        int size = 1;
        if (conf.useIdCount) {
            size = conf.usePadding ? conf.paddingSize * conf.shardingNum : uniqueOut.uniqueIdCnt;
        }
        std::vector<std::atomic<int32_t>> idCount(size);
        ret = CalUniqueOut<T>(uniqueIn, uniqueOut, totalUniqueSize, idCount);
        if (ret != H_OK) {
            ExternalLogger::PrintLog(LogLevel::ERROR, "CalUniqueOut ERROR");
            return ret;
        }

        if (conf.outputType == OutputType::ENHANCED) {
            HandleTileAndFill<T>(uniqueOut, idCount);
        }

        pool_.AddTask([this]() { return StartNewRound(); });
        return H_OK;
    }

private:
    template <typename T>
    T CacheLineAlign(T size) const
    {
        return (((size) + 63uL) & ~63uL);
    }

    bool IsPaddingValid(UniqueOutSelf& uniqueOut);

    size_t CalThreadNum() const;

    int32_t GetFillOffset(const std::vector<size_t>& totalUniqueSize, int64_t val, int32_t group);

    void GetIndexAndStart(const int32_t* uniqueSizeInBucket, bool usePadding, int shardingNumber, int& start,
                          int& index);

    int PrintMemCpyLog(int rc, const uint32_t dstSize, const std::string& logMsg) const;

    int HandleIdCountFill(std::vector<std::atomic<int32_t>>& idCount, UniqueOutSelf& uniqueOut);

    template <DataType T>
    int HandleTileAndFill(UniqueOutSelf& uniqueOut, std::vector<std::atomic<int32_t>>& idCount)
    {
        int ret = H_OK;
        if (conf.useSharding) {  // 使能shard
            ret = TileAndFill<T>(uniqueOut, uniqueOut.uniqueIdCntInBucket, idCount);
        } else if (!conf.useSharding && conf.useIdCount) {  // 不使能shard和使能特征计数
            std::vector<int32_t> count;
            count.emplace_back(uniqueOut.uniqueIdCnt);  // 记录去重后id个数
            ret = TileAndFill<T>(uniqueOut, count.data(), idCount);
        }

        if (ret != H_OK) {
            ExternalLogger::PrintLog(LogLevel::ERROR, "TileAndFill ERROR");
            return ret;
        }

        return H_OK;
    }

    template <DataType T>
    void DoUniqueRaw(UniqueOutSelf& uniqueOut)
    {
        // Collect Unique and base vectors
        int32_t total = 0;
        for (int j = 0; j < groupMethod_.GroupCount(); ++j) {
            uint64_t inGroupTotal;
            if (conf.outputType == OutputType::ENHANCED) {
                if (conf.useSharding && conf.useIdCount) {
                    inGroupTotal = dedupShards_[j]->UniqueRaw<T>(uniqueOut.uniqueIdInBucket,
                                                                 total);  // 特征计数使能和shard同时使能
                    uniqueOut.uniqueIdCntInBucket[j] = static_cast<int>(inGroupTotal);
                } else if (!conf.useSharding && conf.useIdCount) {
                    inGroupTotal =
                        dedupShards_[j]->UniqueRaw<T>(uniqueOut.uniqueId, total);  // 特征计数使能和shard不使能
                } else if (conf.useSharding && !conf.useIdCount) {
                    inGroupTotal =
                        dedupShards_[j]->UniqueRaw<T>(uniqueOut.uniqueIdInBucket, total);  // 特征计数使能和shard不使能
                    uniqueOut.uniqueIdCntInBucket[j] = static_cast<int>(inGroupTotal);
                } else {
                    inGroupTotal =
                        dedupShards_[j]->UniqueRaw<T>(uniqueOut.uniqueId,
                                                      total);  // 特征计数不使能和shard不使能，跟普通unique对等
                }
            } else {
                inGroupTotal = dedupShards_[j]->UniqueRaw<T>(uniqueOut.uniqueId, total);
            }
            total += static_cast<int32_t>(inGroupTotal);
        }
        uniqueOut.uniqueIdCnt = total;
    }

    template <DataType T>
    int TileAndFill(UniqueOutSelf& uniqueOut, const int32_t* uniqueSizeInBucket,
                    std::vector<std::atomic<int32_t>>& idCount)
    {
        int start = 0;
        int index = 0;

        auto uIdInBucket = TypeTrans<T>(conf.useSharding ? uniqueOut.uniqueIdInBucket : uniqueOut.uniqueId);
        auto uIds = TypeTrans<T>(uniqueOut.uniqueId);

        for (int i = 0; i < conf.shardingNum; i++) {
            GetIndexAndStart(uniqueSizeInBucket, conf.usePadding, i, start, index);

            uint32_t memSize = 0;
            if (T == DataType::INT64) {
                memSize = uniqueSizeInBucket[i] * sizeof(int64_t);
            } else if (T == DataType::INT32) {
                memSize = uniqueSizeInBucket[i] * sizeof(int32_t);
            }

            if (memSize == 0) {
                continue;
            }

            auto rc = memcpy_s(uIds + start, memSize, uIdInBucket + index, memSize);
            int ret = PrintMemCpyLog(rc, memSize, "[TileAndFill/uniqueIds]");
            if (ret != 0) {
                return ret;
            }

            if (conf.useIdCount && conf.usePadding) {
                memSize = uniqueSizeInBucket[i] * sizeof(int32_t);
                rc = memcpy_s(uniqueOut.idCnt + index, memSize,
                              static_cast<std::atomic<int32_t>*>(idCount.data()) + start, memSize);  // 填充idCount
                ret = PrintMemCpyLog(rc, memSize, "[TileAndFill/idCnt]");
            }

            if (ret != 0) {
                return ret;
            }
        }

        if (conf.useIdCount) {
            int ret = HandleIdCountFill(idCount, uniqueOut);
            if (ret != 0) {
                return ret;
            }
        }

        if (conf.usePadding) {
            HandleFill<T>(uIds, uniqueSizeInBucket);
        }

        return H_OK;
    }

    template <DataType T>
    void HandleFill(typename Map<T>::type* uIds, const int32_t* uniqueSizeInBucket)
    {
        int start = 0;
        int index = 0;

        for (int i = 0; i < conf.shardingNum; i++) {
            GetIndexAndStart(uniqueSizeInBucket, conf.usePadding, i, start, index);

            int fillLen = conf.paddingSize - uniqueSizeInBucket[i];
            for (int j = 0; j < fillLen; j++) {
                uIds[start + uniqueSizeInBucket[i] + j] = conf.paddingVal;  // padding填充
            }
        }
    }

    template <DataType T>
    int InsertVal(UniqueIn& uniqueIn, size_t threadNum)
    {
        auto val = TypeTrans<T>(uniqueIn.inputId);
        std::vector<std::function<void()>> tasks;
        int ret = H_OK;
        for (uint32_t i = 0; i < threadNum; ++i) {
            uint32_t start = i * partSize;
            uint32_t end = std::min(uniqueIn.inputIdCnt, (i + 1) * partSize);
            tasks.push_back([this, val, start, end, &ret]() {
                for (uint64_t j = start; j < end; ++j) {
                    auto value = val[j];
                    if (UNLIKELY(value > conf.maxIdVal)) {
                        ExternalLogger::PrintLog(LogLevel::ERROR, "id val is larger than maxIdVal");
                        ret = H_ID_LARGE;
                        break;
                    }

                    if (conf.performance) {
                        dedupShards_[static_cast<uint32_t>(value) & (static_cast<uint32_t>(conf.shardingNum) - 1)]
                            ->Insert(value);
                    } else {
                        auto group = groupMethod_.GroupId(value);
                        dedupShards_[group]->Insert(value);
                    }
                }
            });
        }

        try {
            if (!tasks.empty()) {
                auto threader = ExternalThreader::Instance();
                if (threader == nullptr) {
                    return H_ADDRESS_NULL;
                }
                threader->Run(tasks);
            }
        } catch (NullptrError&) {
            return H_ADDRESS_NULL;
        }

        return ret;
    }

    template <DataType T>
    int CalUniqueOut(UniqueIn& uniqueIn, UniqueOutSelf& uniqueOut, std::vector<size_t>& totalUniqueSize,
                     std::vector<std::atomic<int32_t>>& idCount)
    {
        uint32_t* beginPtr = uniqueOut.index;
        uint32_t* finishPtr = beginPtr + uniqueIn.inputIdCnt;
        uint32_t* partBeginPtr = beginPtr;
        auto* partEndPtr =
            reinterpret_cast<uint32_t*>(CacheLineAlign(reinterpret_cast<uintptr_t>(partBeginPtr + partSize)));
        std::vector<std::function<void()>> tasks;
        auto val = TypeTrans<T>(uniqueIn.inputId);
        while (partBeginPtr < finishPtr) {
            if (partEndPtr > finishPtr) {
                partEndPtr = finishPtr;
            }

            if (partBeginPtr >= partEndPtr) {
                partBeginPtr = partEndPtr;
                partEndPtr += partSize;
                continue;
            }

            // Due to cacheline alignment computation, the actual number of
            // threads created here may not match threadNum exactly but
            // should be +/-1 off.
            tasks.push_back([this, val, beginPtr, partBeginPtr, partEndPtr, totalUniqueSize, &idCount]() {
                for (uint32_t* ptr = partBeginPtr; ptr < partEndPtr; ++ptr) {
                    int32_t fillOffset;
                    if (conf.performance) {
                        uint32_t shardingNumUnsigned = static_cast<uint32_t>(conf.shardingNum);
                        fillOffset =
                            GetFillOffset(totalUniqueSize, val[ptr - beginPtr],
                                          static_cast<uint32_t>(val[ptr - beginPtr]) & (shardingNumUnsigned - 1));
                    } else {
                        auto group = groupMethod_.GroupId(val[ptr - beginPtr]);
                        fillOffset = GetFillOffset(totalUniqueSize, val[ptr - beginPtr], group);
                    }
                    *ptr = fillOffset;
                    if (LIKELY(conf.useIdCount)) {
                        idCount[fillOffset]++;
                    }
                }
            });
            partBeginPtr = partEndPtr;
            partEndPtr += partSize;
        }

        try {
            if (!tasks.empty()) {
                auto threader = ExternalThreader::Instance();
                if (threader == nullptr) {
                    return H_ADDRESS_NULL;
                }
                threader->Run(tasks);
            }
        } catch (NullptrError&) {
            return H_ADDRESS_NULL;
        }
        return H_OK;
    }

private:
    GroupMethod groupMethod_;
    uint32_t bucketCountPower2_;
    UniqueConf conf;
    std::vector<std::unique_ptr<DedupT>> dedupShards_{};
    uint32_t partSize;
    bool clearFinish_ = true;
    bool idCountEnable_{false};
    ThreadPoolAsync pool_;
    bool firstEnter_ = true;
};
}  // namespace ctr
}  // namespace ock
#endif
