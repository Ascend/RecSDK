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

import sys
from unittest.mock import MagicMock

sys.modules['torch_npu'] = MagicMock

import pytest  # noqa: E402
import torch  # noqa: E402
from hybrid_torchrec.distributed.sharding.hybrid_rw_sharding import bucketize_kjt_before_all2all  # noqa: E402
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor  # noqa: E402


class TestBucketizeKJTBeforeAll2All:
    @staticmethod
    def create_kjt(num_features: int = 2, num_lengths: int = 10, max_lengths: int = 10):
        keys = [f'feature_{i}' for i in range(num_features)]
        lengths = torch.randint(0, max_lengths, (num_features * num_lengths,))
        values = torch.randint(0, 10, size=(lengths.sum().tolist(),))
        kjt = KeyedJaggedTensor(keys=keys, values=values, lengths=lengths)
        return kjt

    @pytest.mark.parametrize("world_size", [1, 2, 3])
    def test_basic_bucketize(self, world_size):
        kjt = self.create_kjt()
        length = len(kjt.lengths()) // len(kjt.keys())
        block_sizes = [kjt.lengths()[i * length : i * length + length].sum() for i in range(len(kjt.keys()))]
        block_sizes = torch.tensor(block_sizes)
        bucketize_kjt_before_all2all(kjt, world_size, block_sizes)

    @pytest.mark.parametrize("world_size", [1, 2])
    def test_do_unique_without_admit(self, world_size):
        kjt = self.create_kjt()
        length = len(kjt.lengths()) // len(kjt.keys())
        block_sizes = [kjt.lengths()[i * length : i * length + length].sum() for i in range(len(kjt.keys()))]
        block_sizes = torch.tensor(block_sizes)

        bucketized, _ = bucketize_kjt_before_all2all(
            kjt,
            world_size,
            block_sizes,
            output_permute=True,
            do_unique=True,
        )

        assert isinstance(bucketized, KeyedJaggedTensor)
        # keys 应在分桶后按 bucket 重复
        assert len(bucketized.keys()) == len(kjt.keys()) * world_size

        # 校验：分桶且去重后，每个 key 段内不应存在重复值
        b_vals = bucketized.values()
        b_lens = bucketized.lengths().view(-1).tolist()
        pos = 0
        for length in b_lens:
            if length == 0:
                continue
            seg = b_vals[pos : pos + length]
            assert torch.unique(seg).numel() == seg.numel()
            pos += length
