# tool-call-posttraining

Post-training `Qwen3-4B-Base` for single-turn tool calling, starting from a base checkpoint with no tool-calling ability. The project trains with LoRA SFT on a tool-cluster-disjoint split of the Salesforce xLAM 60k dataset (with hard-negative irrelevance examples), then evaluates how much DPO on verifier-labelled pairs improves exact-match tool-call accuracy on held-out tools compared to a matched continuation-SFT control arm and the official `Qwen3-4B` Instruct model.
