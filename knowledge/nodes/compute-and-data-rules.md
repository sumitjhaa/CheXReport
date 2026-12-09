# Where each dataset may run, and the Kaggle limits (2026-12-08)

**MIMIC-CXR and MIMIC-IV: local or institutional hardware only.**
- The PhysioNet credentialed licence forbids giving third parties access to the data.
- PhysioNet's responsible-use post (physionet.org/news/post/llm-responsible-use/) says not to send the data to online services such as ChatGPT.
- The project's own rule is stricter: MIMIC text never goes to any cloud API.
- So MIMIC data never goes to Kaggle, Colab, or any cloud API. PhysioNet's own cloud route (its approved Google Cloud or AWS access, on the user's own project) is the exception to check.
- Unconfirmed: whether the user's institution offers a GPU cluster.

**IU-Xray (OpenI) is public**, so it can run on Kaggle; there it is the dataset "raddar/chest-xrays-indiana-university". `reproduce/rl_acrgnet.py` uses it.

**Kaggle (checked 2026-12-08 against kaggle.com/terms and quota write-ups):**
- One account per person. A second personal account to get more GPU quota breaks the terms and can get both accounts banned.
- Legitimate ways to get more compute:
  - teammates running the notebook on their own accounts (they become collaborators on the work);
  - Colab;
  - the Mac (CPU or MPS) for small steps;
  - a university cluster.
- About 30 GPU-hours a week, reset weekly; at most 12 h per session.
- Accelerators: 2×T4 (16 GB each, no bf16) or one P100.
- Ways to save quota:
  - cache frozen features once, as every `reproduce/` notebook does;
  - debug locally with `SMOKE=1`;
  - use "Save & Run All" background runs.

**Other datasets and routes (checked 2026-12-08):**
- **ReXGradient-160K:** gated on Hugging Face under a non-commercial agreement. It bars granting "access to the Data to any third party" and does not say whether cloud compute such as Kaggle counts. 156 GB of PNGs. Splits: 140k train / 10k valid / 10k public test, plus a private 10k test kept for ReXrank. Needs the user's signature and an answer from Harvard or the user's institution before any cloud use.
- **CheXpert Plus:** Stanford research-use agreement; no redistribution; cloud use not addressed.
- **ReXrank (rexrank.ai) takes outside submissions by email:** a model description, an `environment.yaml` and an `inference.py`. Its team runs them on MIMIC-CXR (official split), IU-Xray (R2Gen split), CheXpert Plus (valid) and the private ReXGradient test, scoring CRIMSON, 1/RadCliQ-v1, BLEU, BERTScore, SembScore, RadGraph, RaTEScore and GREEN. This is how a Kaggle-trained model gets MIMIC numbers without anyone handling MIMIC. Sending needs the user's OK.
- **IU-Xray next-step sentences:** 372 of 3,851 reports (9.7%) match a recommendation, follow-up, imaging, correlation or communication regex. That is an upper bound, from the script in the session scratchpad (not kept).

**Kaggle traps (found 2026-12-08):**
- cuDNN backpropagates RNNs only in train mode, so `model.eval()` before an RL backward crashes on the GPU but passes on the CPU. RL-ACRGNet v1 died on it. To turn off only dropout, keep the model in train mode and call `.eval()` on its `nn.Dropout` modules.
- The Kaggle CLI (2.2.5) needs `six` installed alongside it. Install both in a scratch venv; the token is `~/.kaggle/access_token`, account sumitjha57.
- vLLM runs on a T4 in fp16 only (no bf16), per third-party reports (github.com/kaggle-vllm/kaggle-vllm). Not needed for models under 1B.

Related: [[small-model-rl-study]], [[paper-draft]], [[decision-aware-thesis]].
