#!/usr/bin/env python3
# coding: UTF-8
# Copyright 2025 Huawei Technologies Co., Ltd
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
# ==============================================================================
# pylint: disable=unnecessary-comprehension

import unittest
from unittest import mock

import numpy as np
import tensorflow as tf
from tensorflow.python.framework import ops

from mx_rec.optimizers.ftrl import create_hash_optimizer
from core.mock_class import MockConfigInitializer, MockSparseEmbedding


class TestCreateHashOptimizerFunc(unittest.TestCase):
    def tearDown(self):
        tf.compat.v1.reset_default_graph()

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_use_dynamic_expansion_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=True)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01)

        self.assertIn("The dynamic expansion mode is not compatible with the optimizer", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_lr_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate="xxx")

        self.assertIn("is not float", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_lr_max_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=10.1)

        self.assertIn("is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_lr_min_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=-0.01)

        self.assertIn("is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_initial_accumulator_value_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, initial_accumulator_value="0.2")

        self.assertIn("is not float", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_initial_accumulator_value_max_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, initial_accumulator_value=10.2)

        self.assertIn("is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_initial_accumulator_value_min_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, initial_accumulator_value=-0.1)

        self.assertIn("is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_learning_rate_power_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, learning_rate_power="0.2")

        self.assertIn("is not float", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_learning_rate_power_max_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, learning_rate_power=0.1)

        self.assertIn("is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_learning_rate_power_min_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, learning_rate_power=-np.iinfo(np.int32).max * 1.1)

        self.assertIn("is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l1_regularization_strength_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l1_regularization_strength="0.2")

        self.assertIn("is not float", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l1_regularization_strength_max_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l1_regularization_strength=1e5)

        self.assertIn("is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l1_regularization_strength_min_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l1_regularization_strength=-0.1)

        self.assertIn("is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l2_regularization_strength_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l2_regularization_strength="0.2")

        self.assertIn("is not float", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l2_regularization_strength_max_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l2_regularization_strength=1e5)

        self.assertIn("is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l2_regularization_strength_min_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l2_regularization_strength=-0.1)

        self.assertIn("is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l2_shrinkage_regularization_strength_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l2_shrinkage_regularization_strength="0.2")

        self.assertIn("is not float", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l2_shrinkage_regularization_strength_max_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l2_shrinkage_regularization_strength=1e5)

        self.assertIn("is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_l2_shrinkage_regularization_strength_min_value_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.1, l2_shrinkage_regularization_strength=-0.1)

        self.assertIn("is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_use_locking_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, use_locking="xxx")

        self.assertIn("Invalid parameter type of para", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_name_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, name=1)

        self.assertIn("is not str", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_name_min_len_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, name="")

        self.assertIn("length is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_name_max_len_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        name = "a" * 201
        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, name=name)

        self.assertIn("length is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_accum_name_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, accum_name=1)

        self.assertIn("is not str", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_accum_name_min_len_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, accum_name="")

        self.assertIn("length is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_accum_name_max_len_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        name = "a" * 256
        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, accum_name=name)

        self.assertIn("length is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_linear_name_type_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, linear_name=1)

        self.assertIn("is not str", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_linear_name_min_len_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, linear_name="")

        self.assertIn("length is less than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_linear_name_max_len_err(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)

        name = "a" * 256
        with self.assertRaises(ValueError) as e:
            create_hash_optimizer(learning_rate=0.01, linear_name=name)

        self.assertIn("length is bigger than", str(e.exception))

    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_get_slot_init_values(self, ftrl_config_initializer):
        mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False)
        ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)
        sparse_optimizer = create_hash_optimizer(learning_rate=0.01)
        self.assertIsInstance(sparse_optimizer.get_slot_init_values(), list)

    @mock.patch("mx_rec.optimizers.base.CustomizedOptimizer.sum_same_id_gradients")
    @mock.patch("mx_rec.optimizers.base.ConfigInitializer")
    @mock.patch("mx_rec.optimizers.ftrl.ConfigInitializer")
    def test_update_ok(self, ftrl_config_initializer, base_config_initializer, sum_same_id_gradients):
        with tf.compat.v1.Graph().as_default():
            dim = 8
            table = MockSparseEmbedding(
                table_name="test_table",
                embedding_size=dim,
                slice_device_vocabulary_size=2,
            )
            mock_config_initializer = MockConfigInitializer(use_dynamic_expansion=False, var=table)
            ftrl_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)
            base_config_initializer.get_instance = mock.Mock(return_value=mock_config_initializer)
            sparse_lookup_res = table.variable

            # Model forward.
            dense_tensor = tf.compat.v1.get_variable(
                "dense_var", shape=(dim, 1), initializer=tf.constant_initializer(1), dtype=tf.float32
            )
            logits = tf.matmul(sparse_lookup_res, dense_tensor)
            logits = tf.reshape(logits, (-1,))

            labels = tf.constant([0, 1], dtype=tf.float32)
            loss = tf.nn.sigmoid_cross_entropy_with_logits(logits=logits, labels=labels)
            loss = tf.reduce_mean(loss)

            sparse_optimizer = create_hash_optimizer(learning_rate=0.01)
            grads = tf.gradients(loss, [table.variable])
            sum_same_id_gradients.return_value = [
                tf.constant([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]),
                tf.constant([0, 1]),
            ]
            sparse_grads = [
                ops.IndexedSlices(
                    values=tf.constant(
                        [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]
                    ),
                    indices=tf.constant([0, 1]),
                    dense_shape=tf.shape(grads[0]),
                )
            ]
            grads_and_vars = [(grad, variable) for grad, variable in zip(sparse_grads, [table.variable])]
            res = sparse_optimizer.apply_gradients(grads_and_vars)
            self.assertIsInstance(res, tf.Operation)
