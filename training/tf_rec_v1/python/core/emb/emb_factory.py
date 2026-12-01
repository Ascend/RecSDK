#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2023-2023 Huawei Technologies Co., Ltd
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

import abc

from mx_rec.core.emb.base_sparse_embedding import BaseSparseEmbedding
from mx_rec.core.emb.dynamic_sparse_embedding import HBMDynamicSparseEmbedding
from mx_rec.core.emb.sparse_embedding import (
    ExternalStorageSparseEmbedding,
    HBMSparseEmbedding,
)
from mx_rec.util.singleton import singleton


class BaseSparseEmbeddingFactory(metaclass=abc.ABCMeta):
    """
    Base class for sparse embedding table creation.
    """

    @abc.abstractmethod
    def create_embedding(self, config: dict) -> BaseSparseEmbedding:
        """Method used for the practical creation process.

        Args:
            config: Params for embedding table creation.

        Returns: Sparse embedding table.
        """
        pass


@singleton
class HBMDynamicSparseEmbeddingFactory(BaseSparseEmbeddingFactory):
    """
    Embedding table factory using pure HBM storage with dynamic expansion.
    """

    def create_embedding(self, config: dict) -> HBMDynamicSparseEmbedding:
        return HBMDynamicSparseEmbedding(config)


@singleton
class HBMSparseEmbeddingFactory(BaseSparseEmbeddingFactory):
    """
    Embedding table factory using pure HBM storage without dynamic expansion.
    """

    def create_embedding(self, config: dict) -> HBMSparseEmbedding:
        return HBMSparseEmbedding(config)


@singleton
class ExternalStorageSparseEmbeddingFactory(BaseSparseEmbeddingFactory):
    """
    Embedding table factory using DDR and SSD storage, which regrad HBM as high speed cache.
    """

    def create_embedding(self, config: dict) -> ExternalStorageSparseEmbedding:
        return ExternalStorageSparseEmbedding(config)
