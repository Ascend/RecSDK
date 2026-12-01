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
from typing import Union, Callable

import tensorflow as tf

from rec_sdk_common.log.log import LoggingProxy as logger
from mx_rec.constants.constants import (
    ASCEND_TABLE_NAME_MUST_CONTAIN,
    ASCEND_SPARSE_LOOKUP_LOCAL_EMB,
    ASCEND_SPARSE_LOOKUP_ID_OFFSET,
    ASCAnchorAttr,
)
from mx_rec.core.asc.feature_spec import FeatureSpec
from mx_rec.core.emb.base_sparse_embedding import BaseSparseEmbedding
from mx_rec.util.initialize import ConfigInitializer
from mx_rec.util.ops import import_host_pipeline_ops


class DynamicSparseEmbedding(BaseSparseEmbedding):
    """
    稀疏表，表的大小非固定，支持动态扩容
    """

    def capacity(self) -> int:
        return ConfigInitializer.get_instance().hybrid_manager_config.asc_manager.get_table_capacity(self._table_name)

    @abc.abstractmethod
    def _set_slice_vocab_size(self):
        pass

    def _get_update_grad(
        self, local_grad: tf.Tensor, result: dict, table: Union[tf.compat.v1.Variable, tf.Tensor]
    ) -> Union[tf.IndexedSlices, tf.Tensor]:
        return local_grad

    def _get_local_embeddings(
        self, table: Union[tf.compat.v1.Variable, tf.Tensor], result: dict, feature_spec: FeatureSpec, **kwargs
    ) -> tf.Tensor:
        return tf.identity(table, name="identity_local_emb")

    def _get_sparse_forward_result(
        self,
        sparse_forward_fn: Callable,
        table: Union[tf.compat.v1.Variable, tf.Tensor],
        result: dict,
        is_training: bool,
    ) -> tf.Tensor:
        local_embeddings = import_host_pipeline_ops().embedding_lookup_by_address(
            result.get(str(ASCAnchorAttr.ID_OFFSETS.value)), embedding_dim=self._emb_size, embedding_type=1
        )

        add_collection_condition = is_training and (
            ASCEND_TABLE_NAME_MUST_CONTAIN is None or ASCEND_TABLE_NAME_MUST_CONTAIN in self._table_name
        )
        logger.debug(
            "feature spec mode, table_name: %s, ASCEND_TABLE_NAME_MUST_CONTAIN: %s",
            self._table_name,
            ASCEND_TABLE_NAME_MUST_CONTAIN,
        )
        if not add_collection_condition:
            return sparse_forward_fn(local_embeddings)
        # 创建扩容查询tensor和table_instance的映射关系，以便优化器中使用
        ConfigInitializer.get_instance().sparse_embed_config.insert_table_instance_to_tensor_dict(
            result.get(str(ASCAnchorAttr.ID_OFFSETS.value)), self
        )
        tf.compat.v1.add_to_collection(ASCEND_SPARSE_LOOKUP_LOCAL_EMB, local_embeddings)
        tf.compat.v1.add_to_collection(ASCEND_SPARSE_LOOKUP_ID_OFFSET, result.get(str(ASCAnchorAttr.ID_OFFSETS.value)))
        return sparse_forward_fn(local_embeddings)


class HBMDynamicSparseEmbedding(DynamicSparseEmbedding):
    """
    稀疏表，表的大小非固定，支持动态扩容，HBM模式
    """

    def _set_slice_vocab_size(self):
        # pylint: disable=attribute-defined-outside-init
        # 动态扩容模式下，保留device侧variable，大小设置为1
        self._slice_device_vocabulary_size = 1
