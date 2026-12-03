#!/usr/bin/env python3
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

import os
from pathlib import Path
from typing import List

_ABS_PATH_MIN_LEN = 1
_ABS_PATH_MAX_LEN = 1024
_FILE_NAME_MAX_LEN = 200  # max file name size is 255 bytes, reserve some bytes
_DIR_MODE = 0o750
_MAX_PATH_LOOP_TIMES = 500
_MAX_SINGLE_DIR_NAME_LEN = 255

_DEFAULT_BLACK_DIRS = ["/usr/bin", "/usr/bin", "/usr/sbin", "/etc", "/usr/lib", "/usr/lib64", "/usr/local"]
_DEFAULT_SENSITIVE_WORDS = ["Key", "password", "privatekey"]


def check_str_type(string_value: str) -> None:
    if not isinstance(string_value, str):
        raise TypeError(f"expected param type string but got {type(string_value)}")


def check_str_type_and_len(string_value: str, min_length: int, max_length: int) -> None:
    check_str_type(string_value)
    if len(string_value) < min_length or len(string_value) > max_length:
        raise ValueError(
            f"string param length is invalid, got param length:{len(string_value)},"
            f" length limit:[{min_length}, {max_length}]"
        )


def check_path_deep(value: str) -> None:
    path = Path(value).expanduser().resolve()
    if len(path.parts) > _MAX_PATH_LOOP_TIMES:
        raise ValueError(f"Path has too many components: {len(path.parts)} > {_MAX_PATH_LOOP_TIMES}. ")


def check_path(value: str, need_exist: bool = False, is_dir: bool = False, **kwargs) -> None:
    """
    Check path whether valid.

    Args:
        value (str): check path str.
        need_exist (bool): check path need exist if True, default is False.
        is_dir (bool): Check that the path needs to be a directory if True, default is False.
        **kwargs: other parameter dict.
            file_size_min: int = 0,
            file_size_max: int = 0,
            black_dirs: List[str] = None,
            sensitive_words: List[str] = None

    Returns:
        None.
    """
    file_size_min: int = kwargs.get("file_size_min", 0)
    file_size_max: int = kwargs.get("file_size_max", 0)
    black_dirs: List[str] = kwargs.get("black_dirs", [])
    sensitive_words: List[str] = kwargs.get("sensitive_words", [])

    check_str_type(value)
    if os.path.abspath(value) != os.path.realpath(value):
        raise ValueError("soft link or relative path can't be a path param")
    if not Path(value).is_absolute():
        check_str_type_and_len(value, 0, _FILE_NAME_MAX_LEN)
    check_str_type_and_len(os.path.abspath(value), _ABS_PATH_MIN_LEN, _ABS_PATH_MAX_LEN)
    check_path_deep(value)
    if need_exist and not os.path.exists(os.path.realpath(value)):
        raise ValueError("expected path exist")

    black_dirs = black_dirs or _DEFAULT_BLACK_DIRS
    is_start_with_black_dirs = any(os.path.realpath(value).startswith(item) for item in black_dirs)
    if is_start_with_black_dirs:
        raise ValueError("path can't start with black dirs")

    sensitive_words = sensitive_words or _DEFAULT_SENSITIVE_WORDS
    contains_sensitive_word = any(item in value for item in sensitive_words)
    if contains_sensitive_word:
        raise ValueError("path can't contains sensitive words")

    _check_path_permission(value)
    file_exist = os.path.exists(os.path.realpath(value))
    current_is_dir = file_exist and os.path.isdir(value)
    if is_dir and not current_is_dir:
        raise ValueError("expected path param is a directory, but file not exist or not a directory")

    if file_exist and not os.path.isdir(value):
        file_bytes = Path(value).stat().st_size
        if file_size_min and file_bytes < file_size_min:
            raise ValueError(f"file size:{file_bytes} in byte is slower than file min size:{file_size_min}")
        if file_size_max and file_bytes > file_size_max:
            raise ValueError(f"file size::{file_bytes} in byte exceeds file max size limit:{file_size_max}")


def _check_path_permission(file_path: str):
    original_path = Path(file_path)

    # check if the path itself is a symlink
    if original_path.is_symlink():
        raise ValueError("Path is a symbolic link, not allowed")

    path = Path(original_path)
    last_exist_parent = ""
    # check if any ancestor directories are symlinks and find the last existing parent
    for ancestor in sorted(path.parents, key=lambda x: len(x.parts)):
        if ancestor.exists():
            if ancestor.is_symlink():
                raise ValueError("Path contains a symbolic link in ancestor directories, not allowed")
            last_exist_parent = ancestor.absolute()

    if not last_exist_parent:
        raise ValueError("check path permission error, there is not exist at least one parent")

    # check write permission
    if not os.access(last_exist_parent, os.W_OK):
        raise ValueError("Current user does not have write permission for the path")

    stat_info = os.stat(last_exist_parent)

    file_mode = stat_info.st_mode & 0o777

    group_perm = (file_mode >> 3) & 0o7
    other_perm = file_mode & 0o7

    # check file permission(owener<=7, group<=5, other==0)
    if group_perm > 0o5 or other_perm > 0o0:
        raise ValueError(
            f"Path permissions are too permissive: {oct(file_mode)}, "
            "must satisfy: group <= 5 and other == 0 (e.g., 750, 740, 700, 640, etc.)"
        )

    # check UID/GID
    process_uid = os.geteuid()
    process_gid = os.getegid()
    stat_info = os.stat(last_exist_parent)
    file_uid = stat_info.st_uid
    file_gid = stat_info.st_gid
    if not (process_uid == file_uid or process_gid == file_gid):
        raise ValueError("current user don't have access permission for the path")


def safe_makedirs(path: str):
    path = Path(path).expanduser().resolve()

    current = Path("/") if path.is_absolute() else Path.cwd()

    for part in path.parts[1:] if path.is_absolute() else path.parts:
        if len(part) > _MAX_SINGLE_DIR_NAME_LEN:
            raise ValueError(f"Directory name too long: {len(part)} > {_MAX_SINGLE_DIR_NAME_LEN}. ")

        current = current / part
        if not current.exists():
            os.makedirs(current, mode=_DIR_MODE, exist_ok=True)
