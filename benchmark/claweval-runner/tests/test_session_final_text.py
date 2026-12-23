# Copyright 2026 Alibaba Cloud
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

"""Final answers retain the visible text from the last nonempty response."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from ce_runner import session_trace_converter as converter
from ce_runner.session_trace_converter import convert_session_to_trace


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (
            [
                [{"type": "text", "text": "Earlier answer"}],
                [
                    {"type": "text", "text": "  Finding A"},
                    {"type": "thinking", "thinking": "private reasoning"},
                    {"type": "text", "text": "Finding B  "},
                ],
            ],
            "Finding A\nFinding B",
        ),
        (
            [
                [{"type": "text", "text": "Final answer"}],
                [{"type": "thinking", "thinking": "not an answer"}],
                [{"type": "text", "text": "  \n "}],
            ],
            "Final answer",
        ),
        (
            [[{"type": "text", "text": "first"}, {"type": "text", "text": ""},
              {"type": "text", "text": "third"}]],
            "first\n\nthird",
        ),
        ([[{"type": "thinking", "thinking": "not an answer"}]], ""),
        ([[{"type": "text", "text": " single response \n"}]], "single response"),
    ],
)
def test_final_text_uses_all_visible_blocks_of_last_nonempty_response(
    tmp_path: Path, messages: list[list[dict[str, str]]], expected: str
) -> None:
    session_path = tmp_path / "session.jsonl"
    output_path = tmp_path / "trace.jsonl"
    events = [
        {"type": "message", "message": {"role": "assistant", "content": content}}
        for content in messages
    ]
    session_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")

    convert_session_to_trace(
        str(session_path), {"task_id": "T001", "tools": [], "services": []},
        str(output_path), preloaded_audit_data={},
    )

    trace = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert trace[-1]["type"] == "trace_end"
    assert trace[-1]["final_text"] == expected


@pytest.mark.parametrize("hour", ["06", "08"])
def test_undated_earlier_draft_cannot_mask_terminal_error_across_clocks(
    tmp_path: Path, hour: str
) -> None:
    rows = [
        {"type": "message", "message": {"role": "assistant", "content": "draft", "stopReason": "stop"}},
        {
            "type": "message",
            "timestamp": "2026-05-20T07:00:00Z",
            "message": {"role": "assistant", "content": "", "stopReason": "error"},
        },
    ]
    session_path = tmp_path / "session.jsonl"
    output_path = tmp_path / f"trace-{hour}.jsonl"
    session_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    with (
        patch.object(converter, "now_iso", return_value=f"2026-05-20T{hour}:00:00+00:00"),
        pytest.raises(ValueError, match="stopReason=error"),
    ):
        converter.convert_session_to_trace(
            str(session_path), {"task_id": "T001"}, str(output_path), preloaded_audit_data={}
        )


@pytest.mark.parametrize("hour", ["06", "08"])
def test_undated_earlier_error_cannot_reject_later_retry_across_clocks(
    tmp_path: Path, hour: str
) -> None:
    rows = [
        {"type": "message", "message": {"role": "assistant", "content": "", "stopReason": "error"}},
        {
            "type": "message",
            "timestamp": "2026-05-20T07:00:00Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}], "stopReason": "stop"},
        },
    ]
    session_path = tmp_path / "session.jsonl"
    output_path = tmp_path / f"trace-{hour}.jsonl"
    session_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    with patch.object(converter, "now_iso", return_value=f"2026-05-20T{hour}:00:00+00:00"):
        converter.convert_session_to_trace(
            str(session_path), {"task_id": "T001"}, str(output_path), preloaded_audit_data={}
        )

    trace = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert trace[-1]["final_text"] == "ok"


@pytest.mark.parametrize("hour", ["06", "08"])
def test_undated_earlier_answer_does_not_override_later_answer_across_clocks(
    tmp_path: Path, hour: str
) -> None:
    rows = [
        {
            "type": "message",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "first"}], "stopReason": "stop"},
        },
        {
            "type": "message",
            "timestamp": "2026-05-20T07:00:00Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "second"}], "stopReason": "stop"},
        },
    ]
    session_path = tmp_path / "session.jsonl"
    output_path = tmp_path / f"trace-{hour}.jsonl"
    session_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    with patch.object(converter, "now_iso", return_value=f"2026-05-20T{hour}:00:00+00:00"):
        converter.convert_session_to_trace(
            str(session_path), {"task_id": "T001"}, str(output_path), preloaded_audit_data={}
        )

    trace = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert trace[-1]["final_text"] == "second"
