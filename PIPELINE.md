# GAN Final Project — Development Pipeline (study guide)

Deadline: **January 10, 23:59** (iCorsi, one zip with all notebooks/scripts).
Grading: (i) correct Python, (ii) quality of the exploratory analysis, (iii) quality of comments and findings, (iv) scientific correctness. **Final performance is not graded** — explanations and correct methodology are.

Each phase below follows the same pattern:

1. **Study** — which slides to read before coding. References are **PDF page numbers** (what your viewer shows: `StyleGANs.pdf` has pages 1–25), not the footer numbers of the full course deck (e.g. "91 / 112").
2. **Reuse** — which exercise notebook cells to copy and adapt.
3. **Build** — what to implement in the notebook.
4. **Discuss** — what the markdown comments must answer (this is where grade iii lives).
5. **Done when** — checklist.

---

## Rule of the project: only course material

Use only concepts from `Theory/` and code from `Exercices/`. If a technique is not on this list, don't use it (or, if you must, justify it explicitly and keep it optional).

**Allowed toolbox (seen at lecture / in exercises)**

| Area | Concepts | Source |
|---|---|---|
| GAN basics | generator/discriminator, two-phase training, `BCEWithLogitsLoss`, label 1 trick for G, freezing D, fixed noise monitoring, Nash equilibrium / `log 2` | `GANs.pdf` pp. 3–12, `GAN_solved` |
| GAN problems & fixes | mode collapse, oscillation, hyperparameter sensitivity, experience replay, mini-batch discrimination | `GANs.pdf` pp. 15–18 |
| Architectures | dense GAN, DCGAN (ConvTranspose2d, BatchNorm in G, LeakyReLU + Dropout in D, Adam lr 2e-4 β1=0.5) | `GANs.pdf` pp. 19–22, `GAN_solved` cells 9, 20 |
| Conditioning | cGAN: class as extra input to **both** G and D | `GANs.pdf` pp. 23–26 |
| Latent space | interpolation `z = (1-α) z1 + α z2`, semantic arithmetic on codings | `GANs.pdf` p. 25, `GAN_solved` cell 26, `VAE_solved` cell 39 |
| Evaluation | look at images; diversity vs quality; FID (distance between real/generated feature distributions computed with a NN); sliced Wasserstein idea | `GANs.pdf` pp. 31–35, `StyleGANs.pdf` p. 25 |
| Classifier tools | MLP, BatchNorm, Dropout, early stopping, checkpointing, train/val/test split, accuracy, confusion matrix, `classification_report` | `02-Regularization.pdf`, `BN_and_dropout_solved`, `Emojify_v2_solved`, `simple_pipeline_solved` |
| Visualization | PCA, t-SNE, UMAP (`n_neighbors`, `min_dist`), "separation on a map is evidence, not proof" | `visualization.pdf`, `UMAP.ipynb` |
| Style transfer | VGG feature extractor (frozen), content loss, Gram style loss, total variation loss, fast style transfer (TransformerNet) | `GANs.pdf` pp. 36–40, `StyleGANs.pdf` p. 1, `StyleTransferNetwork.ipynb` |
| AdaIN | `AdaIN(x,y) = σ(y)·(x−μ(x))/σ(x) + μ(y)`, no learnable affine params, fixed VGG encoder + trained decoder, Lc / Ls | `StyleGANs.pdf` pp. 4–9 |
| Normalization | BatchNorm vs InstanceNorm vs AdaIN (which statistics, learnable or not) | `02-Regularization.pdf`, `StyleGANs.pdf` p. 4 |

**Slides first, papers only if simple.** The `Theory/` folder also contains papers (`styleGAN.pdf`, `StyleGAN2.pdf`, `StyleGAN3.pdf`, `style_transfer_network.pdf`). Use them only to understand what a slide shows, not as a source of extra techniques. If a paper detail is needed (e.g. the FID formula, which the slide names but doesn't write out), keep it short and simple.

**Avoid (not seen at lecture)**: WGAN / WGAN-GP / hinge loss, spectral normalization, label smoothing tricks, TTUR, AC-GAN / projection discriminator, self-attention *inside a GAN* (attention is in the lectures, `Attention_and_Transformers_partII.pdf`, but only for translation, captioning and Transformers — never applied to GANs), Inception Score, ready-made FID packages (`torch-fidelity`, `pytorch-fid`, `torchmetrics` FID). Implement FID yourself with your own classifier's features.

---

## Phase 0 — Setup (½ day)

- **Study**: `GAN.pdf` (whole brief), `GANs.pdf` pp. 1–7 for the big picture.
- **Build**: `pip install umap-learn` if missing (everything else ships with Anaconda / Colab). Check `torch.cuda.is_available()` / MPS. Tasks 1–3 run fine on a laptop; Task 4 → Colab GPU.
- **Done when**: every notebook's first cell runs.

---

## Phase 1 — Task 1: data exploration → `01_task1_data_exploration.ipynb`

- **Study**: `GANs.pdf` p. 8 (data loading), `visualization.pdf` (PCA/t-SNE/UMAP), `UnbalancedData.pdf` (is mild imbalance a problem? here: no, but say why).
- **Reuse**: brief's loader code (verbatim); `GAN_solved` cells 2–7 (why scale to [-1, 1], `plot_multiple_images` with `vmin=-1, vmax=1`); `UMAP.ipynb` cells 26–30 (embedding of digits).
- **Build**:
  1. Load MNIST train split exactly as in the brief.
  2. Class counts (bar plot + table), image shape `[N,1,28,28]`, dtype, raw range `[0,255]` vs transformed `[-1,1]`, pixel histogram.
  3. Grid with examples from all 10 classes (one row per digit).
  4. Optional but valuable: mean image per class; 2D UMAP/PCA of a 5k subsample → reference picture for later comparing real vs generated.
- **Discuss**: why `[-1,1]` matches `Tanh`; why real and generated must share the scale (D could otherwise cheat on range); class balance; which digits look similar (4/9, 3/5/8, 1/7) → predicts cGAN failure modes later.
- **Done when**: brief's three checks (classes, counts, dims, range) are shown and commented.

---

## Phase 2 — Evaluation tools → `02_evaluator_classifier.ipynb`

The brief says: "use the metric you think is more appropriate among those we saw in the lectures". The lectures say evaluation is hard (`GANs.pdf` p. 31) and introduce **FID** (`StyleGANs.pdf` p. 25: distance between real and generated distributions, measured with a NN). The slide doesn't fix which network; the usual one is trained on ImageNet colour photos, unsuitable for 28×28 digits. So we build our own "judge" network on MNIST and use it for:

- **FID in the judge's feature space** (Tasks 2 & 3) — quality + diversity in one number.
- **Predicted-label histogram** of unconditional samples (Task 2) — detects mode collapse (`GANs.pdf` p. 16).
- **Label accuracy / confusion matrix** of conditional samples vs requested labels (Task 3).

- **Study**: `02-Regularization.pdf` (BN, dropout, early stopping), `01-ML_recap.pdf` (train/val/test split), `StyleGANs.pdf` p. 25 (FID).
- **Reuse**: `BN_and_dropout_solved` cell 36 (`make_loader`, `train_one_epoch`, `evaluate_model`, `predict_proba`, `History`), cell 48 (`fit` with early stopping), cell 64 (MLP + BN + Dropout); `Emojify_v2_solved` / `simple_pipeline_solved` (confusion matrix, `classification_report`).
- **Build**:
  1. Classifier trained on MNIST train (55k/5k train/val), evaluated on the **test split** (never seen by the GANs either) — inputs in `[-1,1]`, the same scale as generated images.
  2. `extract_features(model, X)` = penultimate layer activations.
  3. `frechet_distance(feat_real, feat_fake)` = `‖μr−μg‖² + Tr(Σr + Σg − 2(ΣrΣg)^½)`.
  4. **Sanity-check the metric**: FID(train vs test real) ≈ small baseline; FID grows when you add increasing Gaussian noise to real images; FID(real vs one repeated image) is large (simulated mode collapse).
- **Discuss**: why a domain-specific feature extractor; why test-split reals as the reference; FID depends on sample size → always use the same N (e.g. 10 000).
- **Done when**: test accuracy ≥ ~98%, checkpoint saved to `checkpoints/mnist_classifier.pt`, sanity checks behave monotonically.

---

## Phase 3 — Task 2: unconditional GAN → `03_task2_gan.ipynb`

- **Study**: `GANs.pdf` pp. 3–22 (all of it), `AutoEncoders.pdf` (G ≈ decoder), `VAE.pdf` (why sampling `z ~ N(0,I)` works).
- **Reuse**: `GAN_solved` cells 6 (plot helpers), 9 (dense GAN), 13 (`train_gan`), 17 (`plot_gan_losses` with `log 2` line), 20 (DCGAN), 26 (interpolation); `GANs.pdf` p. 12 (fixed-z snapshots).
- **Build**:
  1. Dense G (`z → … → 784 → Tanh → 1×28×28`) and D (`784 → … → 1 logit`, LeakyReLU 0.2).
  2. Training loop adapted to the brief's loader (it yields `(images, labels)`: ignore labels here). Record per-iteration `d_loss`, `g_loss`, and mean `D(x)`, `D(G(z))`.
  3. Snapshots with **one fixed `fixed_z`** at the beginning, middle and end.
  4. Loss plot. Final grid of **≥64 images from fresh `z`**, new seed, no cherry-picking.
  5. Evaluation with the judge: FID (vs real test), predicted-label histogram (mode collapse?), mean confidence.
  6. Optional: DCGAN comparison (same loop, compare FID & images); latent interpolation; UMAP of real vs generated features.
- **Discuss**: why losses don't decrease monotonically (zero-sum game); what `log 2` means; is there mode collapse (label histogram); oscillations between snapshots; typical artifacts (salt-and-pepper for dense G, checkerboard for ConvTranspose).
- **Done when**: all four brief requirements (loss plot, 3 snapshots w/ same z, 64-grid fresh z, comments) are present.

---

## Phase 4 — Task 3: conditional GAN → `04_task3_cgan.ipynb`

- **Study**: `GANs.pdf` pp. 23–26 (cGAN: class as extra input to both), 72 (semantic interpolation).
- **Reuse**: everything from Phase 3; one-hot encoding + `torch.cat` for conditioning (the slides' "extra input"); confusion-matrix code from Phase 2.
- **Build**:
  1. `G(z, y)`: concat `z` with one-hot(y). `D(x, y)`: concat flattened image with one-hot(y). (Conv variant: one-hot as 10 extra constant channels.)
  2. Training: D sees `(real, y_real)` → 1 and `(G(z,y_fake), y_fake)` → 0; G is trained so that `D(G(z,y), y)` → 1.
  3. Monitoring: **fixed `z` and fixed labels** (grid: rows = digits 0–9, columns = 8 fixed z), at beginning, middle, end + loss plot.
  4. Evaluation:
     - **label fidelity**: generate 1 000 per class → judge accuracy vs requested label, per-class accuracy, confusion matrix;
     - **within-class diversity**: many `z` per class; per-class FID; mean pairwise feature distance (generated vs real of the same class);
     - **style vs content**: same `z` across all 10 labels (does `z` encode slant/thickness?);
     - **failures**: show the misclassified and the lowest-confidence samples with requested vs predicted label.
  5. Compare with Task 2 (FID, label balance).
- **Discuss**: which classes fail and why (link to Task 1 similar digits); is diversity preserved or does each class collapse; ambiguous samples — is the judge wrong or the generator?
- **Done when**: loss plot, fixed-noise/fixed-label progress, label match + diversity analysis, **failed examples included**.

---

## Phase 5 — Task 4: AdaIN style transfer → `05_task4_adain_style_transfer.ipynb` (Colab GPU)

- **Study** (slides only): `GANs.pdf` pp. 36–40 (style transfer by optimization, content loss, Gram style loss), `StyleGANs.pdf` p. 1 (fast style transfer: frozen VGG measures the losses, a transform network is trained), `StyleGANs.pdf` pp. 4–9 (AdaIN formula, Lc / Ls, encoder → AdaIN → decoder diagram), `02-Regularization.pdf` (BatchNorm, for the comparison).
- **Reuse**: `StyleTransferNetwork.ipynb` almost entirely: `load_img`, `imshow`, `tensor_to_image`, `preprocess_input`, `vgg19_without_top`, `vgg_layers`, `gram_matrix` + style loss, `high_pass_x_y` / `total_variation_loss`, the optimization loop, `ConvLayer` / `UpsampleConvLayer` (for the decoder).
- **Build**:
  1. **Baseline**: run the class notebook's optimization with Gram matrices (reference image + time).
  2. **AdaIN operation** (`StyleGANs.pdf` p. 4): `calc_mean_std`, `adain(content_feat, style_feat)`; check numerically that the output has the style's per-channel mean/std.
  3. **Step A — minimal modification of the class notebook**: same loop and same losses, but the content target becomes `t = AdaIN(f(c), f(s))` at `block4_conv1` instead of `f(c)`.
  4. **Step B — the network of `StyleGANs.pdf` p. 7**: frozen VGG encoder (up to `block4_conv1`) → AdaIN → **trainable decoder** built from the class notebook's layers. `Lc` = MSE between `f(decoder(t))` and `t`; `Ls` = the class Gram style loss. Train on a set of content photos + a set of paintings; test on **unseen** pairs.
  5. Comparison table: class optimization vs Step A vs class fast style transfer (one network per style) vs Step B (any style, one forward pass): quality, speed, flexibility.
- **Discuss**: what the AdaIN content target changes; why changing only the mean/std of the feature maps changes the style but keeps the content (`StyleGANs.pdf` p. 5); why AdaIN has no learnable parameters (vs BatchNorm γ, β); failure cases.
- **Done when**: AdaIN implemented and verified, Step A results compared with the baseline, Step B trained and tested on unseen images.

---

## Phase 6 — Polish & submit (last 4–5 days)

- Restart kernel → *Run all* on each notebook; keep outputs (figures) in the saved `.ipynb`.
- Every code section has a markdown cell **before** it (what/why) and **after** it (what we observe).
- Fix seeds; list hyperparameters at the top of each notebook.
- Remove leftover TODO cells; delete `data/` and large checkpoints from the zip.
- Zip: `zip GAN_final_<surname>.zip *.ipynb README.md`

---

## Suggested schedule

| Week | Dates | Work |
|---|---|---|
| 1 | Nov 25 – Dec 1 | Phases 0, 1, 2 |
| 2 | Dec 2 – Dec 8 | Phase 3 (Task 2) |
| 3 | Dec 9 – Dec 15 | Phase 4 (Task 3) |
| 4–5 | Dec 16 – Dec 29 | Phase 5 (Task 4) |
| 6 | Dec 30 – Jan 5 | Optional extras (DCGAN, UMAP, ablations), re-runs |
| — | Jan 6 – Jan 10 | Phase 6, submit before Jan 10 23:59 |
