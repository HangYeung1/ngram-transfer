# Transfer Learning with N-gram Memory

This study asks whether adding trainable memory during fine-tuning helps a language model answer new questions. Engram uses short token sequences to look up learned vectors. The experiments focus on closed-book question answering, where the model answers from what it has learned.

The experiments use Qwen3-0.6B-Base and Qwen3-1.7B-Base. Both models are adapted with full fine-tuning and LoRA. For each method, this study compares the original architecture with versions that add Engram or a feed-forward module. The feed-forward module is a control with about as many parameters as Engram. The experiments also measure how performance changes when the added module is switched off at inference.

This study measures recall of training questions, accuracy on new questions, transfer to another question-answering task, and performance on a task outside question answering. It asks whether Engram's effect varies by model size or adaptation method, and whether changing the memory table size or learning rates affects performance.
