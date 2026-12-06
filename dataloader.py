import json

from datasets import Dataset, load_dataset


class DataLoader:
    """Loads and formats xLAM function-calling datasets for TRL tool-call training."""

    def __init__(self, ds_name):
        """Initialize the loader with a Hugging Face dataset identifier."""
        self.ds_name = ds_name

    @staticmethod
    def _convert_xlam_tools(raw_tools_str: str) -> str:
        """Convert a JSON string of xLAM tool definitions to OpenAI-style function schemas."""
        converted = []
        for t in json.loads(raw_tools_str):
            props = {}
            required = []
            for param_name, spec in (t.get("parameters") or {}).items():
                param_type = str(spec.get("type", "string"))
                is_optional = "optional" in param_type.lower() or "default" in spec
                clean_type = param_type.split(",")[0].strip()
                props[param_name] = {
                    "type": clean_type,
                    "description": spec.get("description", ""),
                }
                if not is_optional:
                    required.append(param_name)
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": {
                            "type": "object",
                            "properties": props,
                            "required": required,
                        },
                    },
                }
            )
        return json.dumps(converted)

    @staticmethod
    def _preprocess_example(example: dict) -> dict:
        """Format a single xLAM example into prompt, completion, tools, and template kwargs."""
        return {
            "prompt": [{"role": "user", "content": example["query"]}],
            "completion": [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": a["name"],
                                "arguments": json.dumps(a["arguments"]),
                            },
                        }
                        for a in json.loads(example["answers"])
                    ],
                },
            ],
            "tools": DataLoader._convert_xlam_tools(example["tools"]),
            "chat_template_kwargs": {"enable_thinking": False},
        }

    def prepare_dataset(self) -> Dataset:
        """Map preprocessing over ``self.dataset`` and drop raw xLAM columns."""
        return self.dataset.map(
            DataLoader._preprocess_example,
            remove_columns=["id", "query", "answers", "tools"],
            load_from_cache_file=False,
        )

    def load_dataset(self, split="train[:200]") -> Dataset:
        """Load the configured dataset split from the Hub and return it preprocessed."""
        self.dataset = load_dataset(self.ds_name, split=split)
        self.dataset = self.prepare_dataset()

        return self.dataset
