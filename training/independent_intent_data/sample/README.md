# Review sample

The full pilot generator writes deterministic JSONL samples beside the external
dataset. Reviewers should inspect those generated samples because their IDs,
splits, arguments, and hashes are computed from the pinned catalog. Large
JSONL and WAV files are intentionally not stored here.

Representative record shape:

```json
{
  "id": "txt_<stable-hash>",
  "semantic_parent_id": "par_<stable-hash>",
  "parent_group_id": "par_<stable-hash>",
  "split": "train",
  "query": "请控制车窗高度，参数function=set，position=driver，unit=percent，value=50。",
  "label": {
    "l0": "tool",
    "toolset_id": "toolset_a054c77fa1",
    "tool_id": "window_height",
    "args": {
      "function": "set",
      "position": "driver",
      "unit": "percent",
      "value": "50"
    }
  },
  "style": "direct",
  "source": "canonical_schema_deterministic_rule"
}
```

This example documents shape only; it is not consumed by training.
