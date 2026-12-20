# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# Copyright (c) 2024 Black Forest Labs, The HuggingFace Team and The InstantX Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


# Adapted from InfiniteYou aaa6ea5. Single static branch, no Flux pipeline.
def keep_step(i, steps, start=0., end=1.):
    if not (0 <= i < steps and 0 <= start <= end <= 1):
        raise ValueError("Invalid step or control interval")
    return 1.0 - float(i / steps < start or (i + 1) / steps > end)
