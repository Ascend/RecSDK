#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright 2026 Huawei Technologies Co., Ltd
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

"""rec_distill.signals.store 的最小粒度参数化单元测试。"""

import json
from pathlib import Path
from dataclasses import replace

import torch
import pytest

from rec_distill.signals import store as store_module
from rec_distill.core.errors import ConfigError, SignalError
from rec_distill.core.hashing import canonical_hash, compute_file_sha256


def make_committed_parquet_store(tmp_path, signal_record_factory, manifest=None):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    record = signal_record_factory()
    signal_store.write_partition((record,), "teacher/train")
    info = signal_store.commit("teacher/train", manifest or {"source": "test"})
    return signal_store, record, info


def rewrite_manifest_with_new_identity(signal_store, commit_id, **changes):
    commit_dir = signal_store._commit_dir(commit_id)
    manifest_path = commit_dir / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload.update(changes)
    base_payload = {
        key: value for key, value in payload.items() if key != "commit_id"
    }
    new_commit_id = canonical_hash(base_payload)
    payload["commit_id"] = new_commit_id
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")
    commit_dir.rename(signal_store._commit_dir(new_commit_id))
    return new_commit_id


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_copy_record_returns_independent_cpu_fp32_values(signal_record_factory, dtype):
    record = signal_record_factory(
        values=torch.tensor([1.0, 2.0], dtype=dtype)
    )

    copied = store_module._copy_record(record)
    copied.values[0] = 99.0

    assert copied is not record
    assert copied.values.dtype == torch.float32
    assert copied.values.device.type == "cpu"
    assert copied.values.tolist() == [99.0, 2.0]
    assert record.values.tolist() == [1.0, 2.0]
    assert record.commit_id == copied.commit_id


@pytest.mark.parametrize("manifest", [{}, {"source": "test"}, {"nested": {"v": 1}}])
def test_commit_identity_is_deterministic_and_excludes_self_hash(manifest):
    first_id, first_payload = store_module._commit_identity(
        partition="teacher/train",
        record_count=2,
        parquet_sha256="a" * 64,
        manifest=manifest,
    )
    second_id, second_payload = store_module._commit_identity(
        partition="teacher/train",
        record_count=2,
        parquet_sha256="a" * 64,
        manifest=manifest,
    )

    assert first_id == second_id == canonical_hash(first_payload)
    assert first_payload == second_payload
    assert set(first_payload) == {
        "partition",
        "record_count",
        "parquet_sha256",
        "manifest",
    }


@pytest.mark.parametrize("partition", ["", " ", None, 1])
def test_memory_store_rejects_invalid_partition_on_write(
    signal_record_factory,
    partition,
):
    memory = store_module.MemorySignalStore()

    with pytest.raises(SignalError, match="partition"):
        memory.write_partition((signal_record_factory(),), partition)


@pytest.mark.parametrize("commit_id", ["a" * 64, "f" * 64])
def test_memory_store_rejects_already_committed_input_record(
    signal_record_factory,
    commit_id,
):
    memory = store_module.MemorySignalStore()

    with pytest.raises(SignalError, match="commit_id=null"):
        memory.write_partition(
            (signal_record_factory(commit_id=commit_id),),
            "teacher/train",
        )


@pytest.mark.parametrize("partition", ["teacher/train", "teacher/validation"])
def test_memory_store_rejects_duplicate_uncommitted_partition(
    signal_record_factory,
    partition,
):
    memory = store_module.MemorySignalStore()
    memory.write_partition((signal_record_factory(),), partition)

    with pytest.raises(SignalError, match="未提交信号分区已存在"):
        memory.write_partition((signal_record_factory(),), partition)


@pytest.mark.parametrize(
    ("partition", "manifest", "expected_message"),
    [
        pytest.param("missing", {}, "未找到待提交信号分区", id="missing"),
        pytest.param("", {}, "partition", id="empty-partition"),
        pytest.param("teacher/train", [], "manifest 必须是 Mapping", id="list-manifest"),
        pytest.param("teacher/train", None, "manifest 必须是 Mapping", id="none-manifest"),
    ],
)
def test_memory_store_validates_commit_arguments(
    signal_record_factory,
    partition,
    manifest,
    expected_message,
):
    memory = store_module.MemorySignalStore()
    memory.write_partition((signal_record_factory(),), "teacher/train")

    with pytest.raises(SignalError, match=expected_message):
        memory.commit(partition, manifest)


@pytest.mark.parametrize("manifest", [{}, {"source": "test"}, {"epoch": 3}])
def test_memory_store_write_commit_and_open_round_trip(
    signal_record_factory,
    manifest,
):
    memory = store_module.MemorySignalStore()
    record = signal_record_factory()
    memory.write_partition((record,), "teacher/train")

    info = memory.commit("teacher/train", manifest)
    opened = memory.open_committed(info.commit_id)

    assert info.partition == "teacher/train"
    assert info.record_count == 1
    assert len(info.commit_id) == 64
    assert len(info.manifest_sha256) == 64
    assert len(opened) == 1
    assert opened[0].commit_id == info.commit_id
    assert opened[0].key == record.key
    assert opened[0].values.tolist() == record.values.tolist()
    assert memory.commit("teacher/train", manifest) == info


@pytest.mark.parametrize("mutated_value", [100.0, -100.0])
def test_memory_store_isolates_uncommitted_input_values(
    signal_record_factory,
    mutated_value,
):
    memory = store_module.MemorySignalStore()
    record = signal_record_factory()
    memory.write_partition((record,), "teacher/train")
    record.values.fill_(mutated_value)

    info = memory.commit("teacher/train", {})
    opened = memory.open_committed(info.commit_id)

    assert opened[0].values.tolist() == [0.25, -0.5]


@pytest.mark.parametrize("mutated_value", [100.0, -100.0])
def test_memory_store_isolates_each_opened_reader(
    signal_record_factory,
    mutated_value,
):
    memory = store_module.MemorySignalStore()
    memory.write_partition((signal_record_factory(),), "teacher/train")
    info = memory.commit("teacher/train", {})
    first = memory.open_committed(info.commit_id)
    first[0].values.fill_(mutated_value)

    second = memory.open_committed(info.commit_id)

    assert second[0].values.tolist() == [0.25, -0.5]
    assert first[0].values is not second[0].values


@pytest.mark.parametrize("manifest", [{"source": "a"}, {"source": "b"}])
def test_memory_commit_id_is_stable_across_store_instances(
    signal_record_factory,
    manifest,
):
    first = store_module.MemorySignalStore()
    second = store_module.MemorySignalStore()
    first.write_partition((signal_record_factory(),), "teacher/train")
    second.write_partition((signal_record_factory(),), "teacher/train")

    first_info = first.commit("teacher/train", manifest)
    second_info = second.commit("teacher/train", manifest)

    assert first_info == second_info


@pytest.mark.parametrize("commit_id", ["missing", "a" * 64])
def test_memory_store_rejects_unknown_commit_id(commit_id):
    with pytest.raises(SignalError, match="未找到已提交信号"):
        store_module.MemorySignalStore().open_committed(commit_id)


@pytest.mark.parametrize("record_count", [1, 2])
def test_parquet_store_round_trip_binds_commit_and_preserves_records(
    tmp_path,
    signal_record_factory,
    record_count,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    records = tuple(
        signal_record_factory(
            key=replace(signal_record_factory().key, event_id=f"event-{index}"),
            values=torch.tensor([float(index), float(index + 1)]),
        )
        for index in range(record_count)
    )
    signal_store.write_partition(records, "teacher/train")

    info = signal_store.commit("teacher/train", {"source": "test"})
    opened = signal_store.open_committed(info.commit_id)

    assert info.record_count == record_count
    assert len(opened) == record_count
    assert tuple(record.key.event_id for record in opened) == tuple(
        f"event-{index}" for index in range(record_count)
    )
    assert {record.commit_id for record in opened} == {info.commit_id}
    assert [record.values.tolist() for record in opened] == [
        [float(index), float(index + 1)] for index in range(record_count)
    ]
    commit_dir = signal_store._commit_dir(info.commit_id)
    assert (commit_dir / "data.parquet").is_file()
    assert (commit_dir / "manifest.json").is_file()
    assert info.manifest_sha256 == compute_file_sha256(commit_dir / "manifest.json")
    assert signal_store.commit("teacher/train", {"source": "test"}) == info


@pytest.mark.parametrize("partition", ["teacher/train", "other/partition"])
def test_parquet_store_rejects_duplicate_staging_partition(
    tmp_path,
    signal_record_factory,
    partition,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    signal_store.write_partition((signal_record_factory(),), partition)

    with pytest.raises(SignalError, match="未提交信号分区已存在"):
        signal_store.write_partition((signal_record_factory(),), partition)


@pytest.mark.parametrize(
    ("partition", "manifest", "expected_message"),
    [
        pytest.param("missing", {}, "未找到待提交信号分区", id="missing"),
        pytest.param("", {}, "partition", id="empty-partition"),
        pytest.param("teacher/train", [], "manifest 必须是 Mapping", id="invalid-manifest"),
    ],
)
def test_parquet_store_validates_commit_arguments(
    tmp_path,
    signal_record_factory,
    partition,
    manifest,
    expected_message,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    signal_store.write_partition((signal_record_factory(),), "teacher/train")

    with pytest.raises(SignalError, match=expected_message):
        signal_store.commit(partition, manifest)


@pytest.mark.parametrize(
    "commit_id",
    [None, "", "a" * 63, "A" * 64, "g" * 64, 1],
)
def test_parquet_store_rejects_malformed_commit_id(tmp_path, commit_id):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")

    with pytest.raises(SignalError, match="64 位小写 SHA256"):
        signal_store.open_committed(commit_id)


@pytest.mark.parametrize("commit_id", ["a" * 64, "b" * 64])
def test_parquet_store_reports_missing_manifest(tmp_path, commit_id):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")

    with pytest.raises(SignalError, match="无法读取信号 manifest"):
        signal_store.open_committed(commit_id)


@pytest.mark.parametrize("mutation", ["remove-field", "add-field", "not-a-dict"])
def test_parquet_store_rejects_invalid_manifest_fields(
    tmp_path,
    signal_record_factory,
    mutation,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    manifest_path = signal_store._commit_dir(info.commit_id) / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mutation == "remove-field":
        del payload["partition"]
    elif mutation == "add-field":
        payload["unknown"] = True
    else:
        payload = []
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SignalError, match="manifest 字段"):
        signal_store.open_committed(info.commit_id)


@pytest.mark.parametrize(
    ("mutation", "expected_message"),
    [
        pytest.param({"commit_id": "d" * 64}, "commit_id 与目录不一致", id="directory-id"),
        pytest.param({"partition": "other"}, "内容摘要与 commit_id 不一致", id="identity"),
    ],
)
def test_parquet_store_rejects_manifest_identity_mismatch(
    tmp_path,
    signal_record_factory,
    mutation,
    expected_message,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    manifest_path = signal_store._commit_dir(info.commit_id) / "manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload.update(mutation)
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SignalError, match=expected_message):
        signal_store.open_committed(info.commit_id)


@pytest.mark.parametrize(
    ("changes", "expected_message"),
    [
        pytest.param({"record_count": 0}, "record_count 非法", id="zero-count"),
        pytest.param({"record_count": 2}, "行数校验失败", id="wrong-count"),
        pytest.param({"parquet_sha256": "bad"}, "parquet_sha256 非法", id="bad-sha"),
        pytest.param({"parquet_sha256": "0" * 64}, "Parquet SHA256 校验失败", id="wrong-sha"),
    ],
)
def test_parquet_store_validates_manifest_values_after_identity_check(
    tmp_path,
    signal_record_factory,
    changes,
    expected_message,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    changed_commit_id = rewrite_manifest_with_new_identity(
        signal_store,
        info.commit_id,
        **changes,
    )

    with pytest.raises(SignalError, match=expected_message):
        signal_store.open_committed(changed_commit_id)


@pytest.mark.parametrize("content", [b"corrupt", b""])
def test_parquet_store_rejects_modified_commit_data(
    tmp_path,
    signal_record_factory,
    content,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    data_path = signal_store._commit_dir(info.commit_id) / "data.parquet"
    data_path.write_bytes(content)

    with pytest.raises(SignalError, match="Parquet SHA256 校验失败"):
        signal_store.open_committed(info.commit_id)


@pytest.mark.parametrize("expected_record_count", [1, None])
def test_cleanup_staging_is_verified_and_idempotent(
    tmp_path,
    signal_record_factory,
    expected_record_count,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    staging = signal_store._staging_path("teacher/train")
    assert staging.is_file()

    signal_store.cleanup_staging(
        "teacher/train",
        info.commit_id,
        expected_record_count=expected_record_count,
    )
    signal_store.cleanup_staging(
        "teacher/train",
        info.commit_id,
        expected_record_count=expected_record_count,
    )

    assert not staging.exists()
    assert len(signal_store.open_committed(info.commit_id)) == 1


@pytest.mark.parametrize("expected_record_count", [0, 2])
def test_cleanup_staging_rejects_record_count_mismatch(
    tmp_path,
    signal_record_factory,
    expected_record_count,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )

    with pytest.raises(SignalError, match="record_count 校验失败"):
        signal_store.cleanup_staging(
            "teacher/train",
            info.commit_id,
            expected_record_count=expected_record_count,
        )

    assert signal_store._staging_path("teacher/train").is_file()


@pytest.mark.parametrize("partition", ["other", "teacher/validation"])
def test_cleanup_staging_rejects_partition_mismatch(
    tmp_path,
    signal_record_factory,
    partition,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )

    with pytest.raises(SignalError, match="暂存分区与 commit 不一致"):
        signal_store.cleanup_staging(partition, info.commit_id)


@pytest.mark.parametrize("content", [b"tampered", b""])
def test_cleanup_staging_refuses_tampered_staging_file(
    tmp_path,
    signal_record_factory,
    content,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    staging = signal_store._staging_path("teacher/train")
    staging.write_bytes(content)

    with pytest.raises(SignalError, match="拒绝清理"):
        signal_store.cleanup_staging("teacher/train", info.commit_id)

    assert staging.is_file()
    assert len(signal_store.open_committed(info.commit_id)) == 1


@pytest.mark.parametrize("row", [{}, {"values": None}, {"values": [1.0]}])
def test_from_row_wraps_incomplete_parquet_rows(row):
    with pytest.raises(SignalError, match="行无法转换") as error:
        store_module.ParquetSignalStore._from_row(row)

    assert error.value.__cause__ is not None


@pytest.mark.parametrize(
    ("config", "expected_type"),
    [
        pytest.param({"store": "memory"}, store_module.MemorySignalStore, id="memory"),
        pytest.param(
            {"store": "parquet", "output_dir": "relative-output"},
            store_module.ParquetSignalStore,
            id="parquet",
        ),
        pytest.param(
            {"store": "parquet", "output_dir": Path("path-output")},
            store_module.ParquetSignalStore,
            id="path-output",
        ),
    ],
)
def test_signal_store_factory_creates_requested_store(config, expected_type):
    created = store_module.SignalStoreFactory.create(config)

    assert isinstance(created, expected_type)


@pytest.mark.parametrize(
    ("config", "expected_message"),
    [
        pytest.param(None, "必须是 Mapping", id="none"),
        pytest.param([], "必须是 Mapping", id="list"),
        pytest.param({}, "未知信号存储", id="missing-store"),
        pytest.param({"store": "unknown"}, "未知信号存储", id="unknown-store"),
        pytest.param({"store": "parquet"}, "output_dir", id="missing-output"),
        pytest.param({"store": "parquet", "output_dir": ""}, "output_dir", id="empty-output"),
        pytest.param({"store": "parquet", "output_dir": 1}, "output_dir", id="invalid-output"),
    ],
)
def test_signal_store_factory_rejects_invalid_config(config, expected_message):
    with pytest.raises(ConfigError, match=expected_message):
        store_module.SignalStoreFactory.create(config)


@pytest.mark.parametrize("opened_count", [0, 2])
def test_commit_rejects_existing_commit_with_different_record_count(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    opened_count,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    signal_store.write_partition((signal_record_factory(),), "teacher/train")
    staging = signal_store._staging_path("teacher/train")
    records = signal_store._read_parquet(staging)
    manifest = {"source": "test"}
    commit_id, _ = store_module._commit_identity(
        partition="teacher/train",
        record_count=len(records),
        parquet_sha256=compute_file_sha256(staging),
        manifest=manifest,
    )
    signal_store._commit_dir(commit_id).mkdir(parents=True)
    monkeypatch.setattr(
        signal_store,
        "open_committed",
        lambda _: (None,) * opened_count,
    )

    with pytest.raises(SignalError, match="已存在 commit 的行数不一致"):
        signal_store.commit("teacher/train", manifest)

    assert staging.is_file()


@pytest.mark.parametrize("trailing_content", [b"corrupt", b"\x00"])
def test_commit_rejects_copied_parquet_checksum_mismatch_and_cleans_temporary_dir(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    trailing_content,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    signal_store.write_partition((signal_record_factory(),), "teacher/train")
    original_copyfile = store_module.shutil.copyfile

    def corrupting_copyfile(source, destination):
        result = original_copyfile(source, destination)
        with Path(destination).open("ab") as handle:
            handle.write(trailing_content)
        return result

    monkeypatch.setattr(
        store_module.shutil,
        "copyfile",
        corrupting_copyfile,
    )

    with pytest.raises(SignalError, match="提交副本的 Parquet SHA256"):
        signal_store.commit("teacher/train", {"source": "test"})

    assert signal_store._staging_path("teacher/train").is_file()
    assert list(signal_store._commits.iterdir()) == []


@pytest.mark.parametrize(
    (
        "exception_type",
        "concurrent_publish",
        "expected_exception",
        "expected_message",
    ),
    [
        pytest.param(
            FileExistsError,
            False,
            SignalError,
            "原子发布信号 commit 失败",
            id="file-exists-without-final-dir",
        ),
        pytest.param(
            OSError,
            False,
            SignalError,
            "原子发布信号 commit 失败",
            id="os-error-without-final-dir",
        ),
        pytest.param(
            FileExistsError,
            True,
            None,
            None,
            id="file-exists-after-concurrent-publish",
        ),
        pytest.param(
            OSError,
            True,
            None,
            None,
            id="os-error-after-concurrent-publish",
        ),
    ],
)
def test_commit_handles_atomic_publish_races_and_cleans_temporary_dir(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    exception_type,
    concurrent_publish,
    expected_exception,
    expected_message,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    signal_store.write_partition((signal_record_factory(),), "teacher/train")

    def publish_or_fail(source, destination):
        if concurrent_publish:
            store_module.shutil.copytree(source, destination)
        raise exception_type("simulated publish race")

    monkeypatch.setattr(store_module.os, "replace", publish_or_fail)

    if expected_exception is None:
        info = signal_store.commit("teacher/train", {"source": "test"})
        assert info.record_count == 1
        assert len(signal_store.open_committed(info.commit_id)) == 1
    else:
        with pytest.raises(expected_exception, match=expected_message) as error:
            signal_store.commit("teacher/train", {"source": "test"})
        assert isinstance(error.value.__cause__, exception_type)

    assert all(
        not path.name.startswith(".")
        for path in signal_store._commits.iterdir()
    )


@pytest.mark.parametrize("exception_type", [FileExistsError, OSError])
def test_commit_revalidates_concurrently_published_commit(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    exception_type,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    signal_store.write_partition((signal_record_factory(),), "teacher/train")

    def publish_without_data(source, destination):
        store_module.shutil.copytree(source, destination)
        (Path(destination) / "data.parquet").unlink()
        raise exception_type("simulated publish race")

    monkeypatch.setattr(store_module.os, "replace", publish_without_data)

    with pytest.raises(SignalError, match="无法读取信号 Parquet"):
        signal_store.commit("teacher/train", {"source": "test"})

    assert all(
        not path.name.startswith(".")
        for path in signal_store._commits.iterdir()
    )


@pytest.mark.parametrize("error_message", ["permission denied", "missing data"])
def test_open_committed_wraps_parquet_checksum_read_error(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    error_message,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    data_path = signal_store._commit_dir(info.commit_id) / "data.parquet"
    original_compute = store_module.compute_file_sha256

    def fail_data_checksum(path):
        if Path(path) == data_path:
            raise OSError(error_message)
        return original_compute(path)

    monkeypatch.setattr(
        store_module,
        "compute_file_sha256",
        fail_data_checksum,
    )

    with pytest.raises(SignalError, match="无法读取信号 Parquet") as error:
        signal_store.open_committed(info.commit_id)

    assert isinstance(error.value.__cause__, OSError)
    assert error_message in str(error.value)


@pytest.mark.parametrize(
    ("failure", "expected_cause"),
    [
        pytest.param(OSError("read failed"), OSError, id="read-error"),
        pytest.param(UnicodeError("decode failed"), UnicodeError, id="decode-error"),
        pytest.param("{", json.JSONDecodeError, id="invalid-json"),
    ],
)
def test_cleanup_staging_wraps_manifest_reread_errors(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    failure,
    expected_cause,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    manifest_path = signal_store._commit_dir(info.commit_id) / "manifest.json"
    original_read_text = Path.read_text

    def fail_manifest_read_text(self, *args, **kwargs):
        if self == manifest_path:
            if isinstance(failure, Exception):
                raise failure
            return failure
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_manifest_read_text)

    with pytest.raises(SignalError, match="清理前无法重新读取信号 manifest") as error:
        signal_store.cleanup_staging("teacher/train", info.commit_id)

    assert isinstance(error.value.__cause__, expected_cause)
    assert signal_store._staging_path("teacher/train").is_file()


@pytest.mark.parametrize("with_child", [False, True])
def test_cleanup_staging_rejects_non_file_staging_path(
    tmp_path,
    signal_record_factory,
    with_child,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    staging = signal_store._staging_path("teacher/train")
    staging.unlink()
    staging.mkdir()
    if with_child:
        (staging / "child").write_text("keep", encoding="utf-8")

    with pytest.raises(SignalError, match="待清理暂存路径不是普通文件"):
        signal_store.cleanup_staging("teacher/train", info.commit_id)

    assert staging.is_dir()
    assert len(signal_store.open_committed(info.commit_id)) == 1


@pytest.mark.parametrize(
    ("exception", "expected_message"),
    [
        pytest.param(FileNotFoundError("concurrent cleanup"), None, id="concurrent-cleanup"),
        pytest.param(OSError("read failed"), "无法读取待清理暂存文件", id="read-error"),
    ],
)
def test_cleanup_staging_handles_checksum_read_races(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    exception,
    expected_message,
):
    signal_store, _, info = make_committed_parquet_store(
        tmp_path,
        signal_record_factory,
    )
    staging = signal_store._staging_path("teacher/train")
    original_compute = store_module.compute_file_sha256

    def fail_staging_checksum(path):
        if Path(path) == staging:
            raise exception
        return original_compute(path)

    monkeypatch.setattr(
        store_module,
        "compute_file_sha256",
        fail_staging_checksum,
    )

    if expected_message is None:
        assert signal_store.cleanup_staging("teacher/train", info.commit_id) is None
    else:
        with pytest.raises(SignalError, match=expected_message) as error:
            signal_store.cleanup_staging("teacher/train", info.commit_id)
        assert error.value.__cause__ is exception

    assert staging.is_file()


@pytest.mark.parametrize(
    "exception",
    [RuntimeError("write failed"), ValueError("invalid table")],
)
def test_write_partition_wraps_parquet_write_errors_and_cleans_temporary_file(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    exception,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")

    def fail_write(*args, **kwargs):
        raise exception

    monkeypatch.setattr(store_module.pq, "write_table", fail_write)

    with pytest.raises(SignalError, match="写入信号 Parquet 失败") as error:
        signal_store.write_partition((signal_record_factory(),), "teacher/train")

    assert error.value.__cause__ is exception
    assert not signal_store._staging_path("teacher/train").exists()
    assert list(signal_store._staging.iterdir()) == []


def test_write_partition_cleans_temporary_file_after_successful_link(
    tmp_path,
    signal_record_factory,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")

    signal_store.write_partition((signal_record_factory(),), "teacher/train")

    staging = signal_store._staging_path("teacher/train")
    assert staging.is_file()
    assert len(signal_store._read_parquet(staging)) == 1
    assert list(signal_store._staging.iterdir()) == [staging]


@pytest.mark.parametrize(
    ("exception", "concurrent_content", "expected_message"),
    [
        pytest.param(
            FileExistsError("simulated staging publish race"),
            b"concurrent staging content",
            "未提交信号分区已存在",
            id="concurrent-publish",
        ),
        pytest.param(
            OSError("simulated link failure"),
            None,
            "发布未提交信号分区失败",
            id="link-failure",
        ),
    ],
)
def test_write_partition_handles_link_races_and_cleans_temporary_file(
    tmp_path,
    signal_record_factory,
    monkeypatch,
    exception,
    concurrent_content,
    expected_message,
):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    staging = signal_store._staging_path("teacher/train")

    def fail_link(source, destination):
        if concurrent_content is not None:
            Path(destination).write_bytes(concurrent_content)
        raise exception

    monkeypatch.setattr(store_module.os, "link", fail_link)

    with pytest.raises(SignalError, match=expected_message) as error:
        signal_store.write_partition((signal_record_factory(),), "teacher/train")

    assert error.value.__cause__ is exception
    actual_content = staging.read_bytes() if staging.exists() else None
    assert actual_content == concurrent_content
    expected_paths = [staging] if concurrent_content is not None else []
    assert list(signal_store._staging.iterdir()) == expected_paths


@pytest.mark.parametrize(
    "exception",
    [RuntimeError("read failed"), ValueError("invalid parquet")],
)
def test_read_parquet_wraps_pyarrow_read_errors(tmp_path, monkeypatch, exception):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")

    def fail_read(*args, **kwargs):
        raise exception

    monkeypatch.setattr(store_module.pq, "read_table", fail_read)

    with pytest.raises(SignalError, match="读取信号 Parquet 失败") as error:
        signal_store._read_parquet(tmp_path / "broken.parquet")

    assert error.value.__cause__ is exception


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([{"event_id": "event-0"}], id="event-only"),
        pytest.param([{"schema_version": "signal_v1"}], id="schema-only"),
    ],
)
def test_read_parquet_rejects_inconsistent_arrow_schema(tmp_path, rows):
    signal_store = store_module.ParquetSignalStore(tmp_path / "signals")
    path = tmp_path / "wrong-schema.parquet"
    table = store_module.pa.Table.from_pylist(rows)
    store_module.pq.write_table(table, path)

    with pytest.raises(SignalError, match="Parquet schema 不一致"):
        signal_store._read_parquet(path)
