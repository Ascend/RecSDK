#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2024 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import tensorflow as tf

from rec_sdk_common.log.log import LoggingProxy as logger
from rec_sdk_common.communication.hccl.hccl_info import get_rank_id, get_device_id, get_rank_size
from mxrec_pybind import (
    InitializeInfo,
    ConstantInitializerInfo,
    NormalInitializerInfo,
    EmbInfo,
    EmbInfoParams,
    ThresholdValue,
    HybridMgmt,
    RankInfo,
    USE_STATIC,
    USE_DYNAMIC_EXPANSION,
    USE_SUM_SAME_ID_GRADIENTS,
)
from mx_rec.util.initialize import ConfigInitializer
from mx_rec.core.asc.merge_table import should_skip, check_dangling_table
from mx_rec.core.emb.base_sparse_embedding import BaseSparseEmbedding
from mx_rec.validator.emb_validator import check_padding_keys_global_params


def generate_table_info_list():
    # table_name is corresponding to channel_name which is in used in operator gen_npu_ops.get_next
    table_info_list = []

    # check whether DDR is enabled or disabled for all tables.
    table_instance_dict = ConfigInitializer.get_instance().sparse_embed_config.table_instance_dict
    is_hbm_list = [table_instance.is_hbm for table_instance in table_instance_dict.values()]
    if len(set(is_hbm_list)) != 1:
        raise ValueError(
            f"The DDR mode of all tables must be used or not used at the same time. However, is_hbm "
            f"of each table `{table_instance_dict.keys()}` is `{is_hbm_list}`."
        )

    check_padding_keys_global_params()

    # 通过create_hash_optimizer创建optimizer_instance
    optimizer_instance = ConfigInitializer.get_instance().optimizer_config.optimizer_instance
    # generate table info
    dangling_table = check_dangling_table()

    for _, table_instance in ConfigInitializer.get_instance().sparse_embed_config.table_instance_dict.items():
        # FS模式扩容场景
        if ConfigInitializer.get_instance().use_dynamic_expansion and optimizer_instance:
            table_instance.ext_emb_size = table_instance.emb_size * (1 + optimizer_instance.slot_num)
            logger.info("ext_emb_size is reset to be %s in generate_table_info_list.", table_instance.ext_emb_size)
        skip = should_skip(table_instance.table_name)
        if table_instance.table_name in dangling_table or skip:
            logger.info(
                "Skip table %s: %s which does not need to be provided to the EmbInfo.", skip, table_instance.table_name
            )
            continue

        static_shape_rec_flag = ConfigInitializer.get_instance().use_static and table_instance.send_count > 0
        dynamic_shape_rec_flag = not ConfigInitializer.get_instance().use_static
        if static_shape_rec_flag or dynamic_shape_rec_flag:
            table_info = _generate_table_info(table_instance)
            table_info_list.append(table_info)

    return table_info_list


def _generate_table_info(table_instance: BaseSparseEmbedding) -> EmbInfo:
    params = EmbInfoParams(
        table_instance.table_name,
        table_instance.send_count,
        table_instance.emb_size,
        table_instance.ext_emb_size,
        table_instance.is_save,
        table_instance.is_grad,
        table_instance.is_dp,
        table_instance.padding_keys_mask,
    )
    table_info = EmbInfo(
        params,
        [
            table_instance.slice_device_vocabulary_size,
            table_instance.slice_host_vocabulary_size,
            table_instance.slice_ssd_vocabulary_size,
        ],
        [matched_emb_initializer(table_instance)] + matched_opt_slot_initializers(table_instance),
        table_instance.ssd_data_path,
        table_instance.padding_keys,
    )
    logger.info(
        "The following parameters are passed to the backend, the `table_name` is %s, the `send_count` is %s, "
        "the `emb_size` is %s, the `ext_emb_size` is %s, the `is_save` is %s, the `is_grad` is %s, the `is_dp` is %s, "
        "the `padding_keys_mask` is %s, the `padding_keys` is %s, the `padding_keys_len` is %s, "
        "the `slice_device_vocabulary_size` is %s, the `slice_host_vocabulary_size` is %s, "
        "the `slice_ssd_vocabulary_size` is %s, and the `ssd_data_path` is %s.",
        table_instance.table_name,
        table_instance.send_count,
        table_instance.emb_size,
        table_instance.ext_emb_size,
        table_instance.is_save,
        table_instance.is_grad,
        table_instance.is_dp,
        table_instance.padding_keys_mask,
        table_instance.padding_keys,
        table_instance.padding_keys_len,
        table_instance.slice_device_vocabulary_size,
        table_instance.slice_host_vocabulary_size,
        table_instance.slice_ssd_vocabulary_size,
        table_instance.ssd_data_path,
    )
    return table_info


def matched_constant_initializer(tabel_info):
    init_param = tabel_info.init_param
    logger.debug("In constant_initializer, tabel: %s, initK is %s.", tabel_info.table_name, init_param)
    return InitializeInfo(
        name="constant_initializer",
        start=0,
        len=tabel_info.emb_size,
        constant_initializer_info=ConstantInitializerInfo(
            constant_val=tabel_info.emb_initializer.value, initK=init_param
        ),
    )


def matched_random_normal_initializer(tabel_info):
    random_seed = 0 if tabel_info.emb_initializer.seed is None else tabel_info.emb_initializer.seed
    init_param = tabel_info.init_param
    logger.debug("In random_normal_initializer, tabel: %s, initK is %s.", tabel_info.table_name, init_param)
    return InitializeInfo(
        name="random_normal_initializer",
        start=0,
        len=tabel_info.emb_size,
        normal_initializer_info=NormalInitializerInfo(
            mean=tabel_info.emb_initializer.mean,
            stddev=tabel_info.emb_initializer.stddev,
            seed=random_seed,
            initK=init_param,
        ),
    )


def matched_truncated_normal_initializer(tabel_info):
    random_seed = 0 if tabel_info.emb_initializer.seed is None else tabel_info.emb_initializer.seed
    init_param = tabel_info.init_param
    logger.debug("In truncated_normal_initializer, tabel: %s, initK is %s.", tabel_info.table_name, init_param)
    return InitializeInfo(
        name="truncated_normal_initializer",
        start=0,
        len=tabel_info.emb_size,
        normal_initializer_info=NormalInitializerInfo(
            mean=tabel_info.emb_initializer.mean,
            stddev=tabel_info.emb_initializer.stddev,
            seed=random_seed,
            initK=init_param,
        ),
    )


def matched_emb_initializer(tabel_info):
    initializer_case_map = {
        "tf1/tf2_constant_initializer": isinstance(tabel_info.emb_initializer, tf.keras.initializers.Constant)  # pylint: disable=consider-merging-isinstance
        or isinstance(tabel_info.emb_initializer, tf.constant_initializer),
        "tf1/tf2_random_normal_initializer": isinstance(tabel_info.emb_initializer, tf.keras.initializers.RandomNormal)  # pylint: disable=consider-merging-isinstance
        or isinstance(tabel_info.emb_initializer, tf.random_normal_initializer),
        "tf1_truncated_normal_initializer": tf.__version__.startswith("1")
        and (
            isinstance(tabel_info.emb_initializer, tf.truncated_normal_initializer)  # pylint: disable=consider-merging-isinstance
            or isinstance(tabel_info.emb_initializer, tf.keras.initializers.TruncatedNormal)
        ),
        "tf2_truncated_normal_initializer": tf.__version__.startswith("2")
        and isinstance(tabel_info.emb_initializer, tf.keras.initializers.TruncatedNormal),
    }
    if initializer_case_map.get("tf1/tf2_constant_initializer"):
        initializer = matched_constant_initializer(tabel_info)
    elif initializer_case_map.get("tf1/tf2_random_normal_initializer"):
        initializer = matched_random_normal_initializer(tabel_info)
    elif initializer_case_map.get("tf1_truncated_normal_initializer") or initializer_case_map.get(
        "tf2_truncated_normal_initializer"
    ):
        initializer = matched_truncated_normal_initializer(tabel_info)
    else:
        initializer = InitializeInfo(
            name="truncated_normal_initializer",
            start=0,
            len=tabel_info.emb_size,
            normal_initializer_info=NormalInitializerInfo(mean=0.0, stddev=1.0, seed=0),
        )
    return initializer


def matched_opt_slot_initializers(table_instance):
    start_index = table_instance.emb_size
    slot_initializers = []

    optimizer = ConfigInitializer.get_instance().optimizer_config.optimizer_instance
    if not optimizer:
        return slot_initializers
    for slot_init_value in optimizer.get_slot_init_values():
        slot_initializer = InitializeInfo(
            name="constant_initializer",
            start=start_index,
            len=table_instance.emb_size,
            constant_initializer_info=ConstantInitializerInfo(constant_val=slot_init_value),
        )
        slot_initializers.append(slot_initializer)
        start_index += table_instance.emb_size

    logger.debug(
        "In matched_opt_slot_initializers, ext emb size:%s, slot_initializers size:%s.",
        table_instance.ext_emb_size,
        len(slot_initializers),
    )
    return slot_initializers


def generate_threshold_list():
    threshold_list = []

    for _, feature_spec in ConfigInitializer.get_instance().feature_spec_config.feature_spec_dict.items():
        coef = 1 if feature_spec.faae_coefficient is None else feature_spec.faae_coefficient
        if feature_spec.eviction_threshold:
            threshold = ThresholdValue(
                feature_spec.table_name, feature_spec.access_threshold, feature_spec.eviction_threshold, coef, True
            )
            threshold_list.append(threshold)
            continue
        if feature_spec.access_threshold:
            threshold = ThresholdValue(feature_spec.table_name, feature_spec.access_threshold, -1, coef, True)
            threshold_list.append(threshold)

    return threshold_list


def initialize_emb_cache(table_info_list, threshold_list):
    rank_id = get_rank_id()
    device_id = get_device_id()
    rank_size = get_rank_size()
    train_steps = ConfigInitializer.get_instance().train_steps
    eval_steps = ConfigInitializer.get_instance().eval_steps
    save_steps = ConfigInitializer.get_instance().save_steps
    max_train_steps = ConfigInitializer.get_instance().max_steps
    is_incremental_checkpoint = ConfigInitializer.get_instance().is_incremental_checkpoint
    use_lccl = ConfigInitializer.get_instance().use_lccl

    if_load = ConfigInitializer.get_instance().if_load
    option = 0
    if ConfigInitializer.get_instance().use_static:
        option = option | USE_STATIC
    if ConfigInitializer.get_instance().use_dynamic_expansion:
        option = option | USE_DYNAMIC_EXPANSION

    optimizer = ConfigInitializer.get_instance().optimizer_config.optimizer_instance
    if optimizer and optimizer.derivative == 2:
        option = option | USE_SUM_SAME_ID_GRADIENTS

    # pass step information to HybridMgmt for data process loop
    rank_info = RankInfo(rank_id, device_id, rank_size, option, [train_steps, eval_steps, save_steps, max_train_steps])

    emb_cache = HybridMgmt()

    is_initialized = emb_cache.initialize(
        rank_info=rank_info,
        emb_info=table_info_list,
        if_load=if_load,
        threshold_values=threshold_list,
        is_incremental_checkpoint=is_incremental_checkpoint,
        use_lccl=use_lccl,
    )

    if is_initialized is False:
        logger.error("Failed to init emb_cache!")
        raise RuntimeError("emb_cache has not been initialized successfully.")

    ConfigInitializer.get_instance().hybrid_manager_config.set_asc_manager(emb_cache)
    logger.info("Preprocessing has been sunk into the host pipeline.")
    logger.debug("Flag if load is %s.", if_load)
    logger.debug("train_steps is %s.", train_steps)
    logger.debug("eval_steps is %s.", eval_steps)
    logger.debug("threshold_values are %s.", threshold_list)
    logger.debug("use_lccl is %s.", use_lccl)


def start_asc_pipeline():
    table_info_list = generate_table_info_list()
    threshold_list = generate_threshold_list()

    if not table_info_list:
        logger.error("table_info_list is empty!")
        raise RuntimeError("table_info_list is empty!")

    if not ConfigInitializer.get_instance().hybrid_manager_config.asc_manager and table_info_list:
        initialize_emb_cache(table_info_list, threshold_list)
