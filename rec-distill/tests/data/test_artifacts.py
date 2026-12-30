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

"""rec_distill.data.artifacts 的最小粒度单元测试。"""

import json
from pathlib import Path

import pytest
import pandas as pd

from rec_distill.data.utils import compute_dataframe_sha256
from rec_distill.data.artifacts import ArtifactCommitter, DataFiles
from rec_distill.core.hashing import canonical_hash, compute_file_sha256


def test_manifest_path_uses_fixed_filename(tmp_path):
    committer = ArtifactCommitter(tmp_path)

    assert committer.manifest_path == tmp_path / DataFiles.MANIFEST


def test_begin_clears_records_old_manifest_and_only_temp_files(tmp_path):
    committer = ArtifactCommitter(tmp_path)
    committer._records["old.json"] = {"path": "old.json"}
    committer.manifest_path.write_text("old", encoding="utf-8")
    temp_path = tmp_path / ".artifact.tmp"
    temp_path.write_text("temp", encoding="utf-8")
    formal_path = tmp_path / "formal.json"
    formal_path.write_text("formal", encoding="utf-8")

    committer.begin()

    assert committer._records == {}
    assert not committer.manifest_path.exists()
    assert not temp_path.exists()
    assert formal_path.read_text(encoding="utf-8") == "formal"


@pytest.mark.parametrize("name", ["../outside.json", "nested/data.json", ".", DataFiles.MANIFEST])
def test_resolve_path_rejects_non_fixed_or_reserved_names(tmp_path, name):
    committer = ArtifactCommitter(tmp_path)

    with pytest.raises(ValueError):
        committer._resolve_path(name)


def test_resolve_path_rejects_absolute_name(tmp_path):
    committer = ArtifactCommitter(tmp_path / "output")

    with pytest.raises(ValueError, match="固定文件名"):
        committer._resolve_path(str(tmp_path / "absolute.json"))


def test_resolve_path_accepts_single_regular_filename(tmp_path):
    committer = ArtifactCommitter(tmp_path)

    assert committer._resolve_path("data.json") == tmp_path / "data.json"


def test_json_bytes_are_canonical_utf8_with_trailing_newline():
    payload = ArtifactCommitter._json_bytes({"中文": "值", "a": [1, True]})

    assert payload == (
        '{\n  "a": [\n    1,\n    true\n  ],\n  "中文": "值"\n}\n'
    ).encode("utf-8")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_json_bytes_rejects_non_finite_numbers(value):
    with pytest.raises(ValueError):
        ArtifactCommitter._json_bytes({"value": value})


def test_write_bytes_persists_exact_payload(tmp_path):
    target = tmp_path / "payload.bin"

    ArtifactCommitter._write_bytes(target, b"\x00\x01payload")

    assert target.read_bytes() == b"\x00\x01payload"


@pytest.mark.parametrize("writer_fails", [False, True], ids=["success", "failure"])
def test_atomic_write_replaces_target_and_always_cleans_temp_files(
    tmp_path,
    writer_fails,
):
    target = tmp_path / "data.txt"
    target.write_text("old", encoding="utf-8")

    def writer(temp_path):
        temp_path.write_text("new", encoding="utf-8")
        if writer_fails:
            raise RuntimeError("write failed")

    if writer_fails:
        with pytest.raises(RuntimeError, match="write failed"):
            ArtifactCommitter._atomic_write(target, writer)
        assert target.read_text(encoding="utf-8") == "old"
    else:
        ArtifactCommitter._atomic_write(target, writer)
        assert target.read_text(encoding="utf-8") == "new"

    assert list(tmp_path.glob(".*.tmp")) == []


def test_write_json_atomically_persists_data_and_records_file_metadata(tmp_path):
    committer = ArtifactCommitter(tmp_path)
    data = {"item_ids": [2, 1], "中文": "值"}

    committer.write_json("items.json", data, schema_version="items_v1")

    target = tmp_path / "items.json"
    record = committer._records["items.json"]
    assert json.loads(target.read_text(encoding="utf-8")) == data
    assert record == {
        "path": "items.json",
        "format": "json",
        "schema_version": "items_v1",
        "content_hash_algorithm": "canonical-json-sha256",
        "content_sha256": canonical_hash(data),
        "file_hash_algorithm": "file-bytes-sha256",
        "file_sha256": compute_file_sha256(target),
        "size_bytes": target.stat().st_size,
    }


def test_write_dataframe_records_schema_shape_hashes_and_columns(tmp_path, monkeypatch):
    committer = ArtifactCommitter(tmp_path)
    frame = pd.DataFrame({"event_id": ["e1", "e2"], "item_id": [10, 20]})

    def fake_to_parquet(self, path, **kwargs):
        assert self is frame
        assert kwargs == {"index": False, "engine": "pyarrow"}
        Path(path).write_bytes(b"parquet-bytes")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", fake_to_parquet)

    committer.write_dataframe("events.parquet", frame, schema_version="events_v1")

    target = tmp_path / "events.parquet"
    record = committer._records["events.parquet"]
    assert target.read_bytes() == b"parquet-bytes"
    assert record == {
        "path": "events.parquet",
        "format": "parquet",
        "schema_version": "events_v1",
        "row_count": 2,
        "column_count": 2,
        "columns": ["event_id", "item_id"],
        "content_hash_algorithm": "dataframe-content-v1",
        "content_sha256": compute_dataframe_sha256(frame),
        "file_hash_algorithm": "file-bytes-sha256",
        "file_sha256": compute_file_sha256(target),
        "size_bytes": len(b"parquet-bytes"),
    }


def test_commit_writes_complete_manifest_last_and_returns_same_object(tmp_path):
    committer = ArtifactCommitter(tmp_path)
    committer.write_json("b.json", {"value": 2}, "b_v1")
    committer.write_json("a.json", {"value": 1}, "a_v1")

    manifest = committer.commit(
        dataset_version="dataset-v1",
        config_sha256="config-hash",
        required_files=["b.json", "a.json", "a.json"],
        summary={"event_count": 2},
    )

    assert committer.manifest_path.is_file()
    assert json.loads(committer.manifest_path.read_text(encoding="utf-8")) == manifest
    assert manifest["schema_version"] == "data_manifest_v1"
    assert manifest["status"] == "complete"
    assert manifest["dataset_version"] == "dataset-v1"
    assert manifest["config_sha256"] == "config-hash"
    assert manifest["artifact_count"] == 2
    assert [record["path"] for record in manifest["artifacts"]] == ["a.json", "b.json"]
    assert manifest["summary"] == {"event_count": 2}


def test_commit_rejects_required_file_not_registered_in_current_run(tmp_path):
    committer = ArtifactCommitter(tmp_path)

    with pytest.raises(RuntimeError, match="尚未通过当前提交器写入.*missing.json"):
        committer.commit("v1", "hash", ["missing.json"], {})


def test_commit_rejects_registered_file_missing_from_disk(tmp_path):
    committer = ArtifactCommitter(tmp_path)
    committer._records["missing.json"] = {"path": "missing.json"}

    with pytest.raises(RuntimeError, match="未实际落盘.*missing.json"):
        committer.commit("v1", "hash", ["missing.json"], {})


def test_abort_clears_state_manifest_and_temp_files_but_preserves_formal_files(tmp_path):
    committer = ArtifactCommitter(tmp_path)
    committer._records["data.json"] = {"path": "data.json"}
    committer.manifest_path.write_text("manifest", encoding="utf-8")
    formal = tmp_path / "data.json"
    formal.write_text("data", encoding="utf-8")
    temp = tmp_path / ".data.json.abc.tmp"
    temp.write_text("temp", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    nested_temp = nested / ".nested.tmp"
    nested_temp.write_text("keep", encoding="utf-8")

    committer.abort()

    assert committer._records == {}
    assert not committer.manifest_path.exists()
    assert not temp.exists()
    assert formal.read_text(encoding="utf-8") == "data"
    assert nested_temp.read_text(encoding="utf-8") == "keep"


def test_abort_skips_temp_named_directories_and_preserves_contents(tmp_path):
    committer = ArtifactCommitter(tmp_path)
    temp_dir = tmp_path / ".keep.tmp"
    temp_dir.mkdir()
    inner = temp_dir / "payload.txt"
    inner.write_text("keep", encoding="utf-8")
    temp_file = tmp_path / ".data.json.abc.tmp"
    temp_file.write_text("temp", encoding="utf-8")

    committer.abort()

    # 仅清理临时文件：匹配 .*.tmp 的目录不是文件，必须跳过且保留内容。
    assert not temp_file.exists()
    assert temp_dir.is_dir()
    assert inner.read_text(encoding="utf-8") == "keep"
