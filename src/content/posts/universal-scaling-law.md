---
title: 'Universal scaling law'
date: '2026-11-26T04:15:45.000Z'
section: paper-shorts
postSlug: universal-scaling-law
legacyPath: /paper shorts/2026/11/26/universal-scaling-law.html
tags: [Scaling Laws, Pretraining, Optimization]
field: 'Training Systems & Reliability'
summary: '2026 – Universal scaling law'
---

## 2026 – Universal scaling law

Zhiqi Bu, Junlin Han, Zeyuan Allen-Zhu, Ashok Cutkosky, Aaron Defazio, Mike Lewis, and Lin Xiao. [arXiv:2611.35517v1](https://arxiv.org/abs/2611.35517v1) · [Full text](https://arxiv.org/html/2611.35517v1)

## Summary

> Bu et al. combine a final-loss scaling law with a shared normalized training curve. Fitting five smaller Qwen3 mixture-of-experts runs predicts the held-out 7B validation trajectory within 0.5% after burn-in. The recipe also fits selected benchmark scores, parameter norms, and text and image losses in joint pretraining. Each application depends on finding a stable curve and a predictable endpoint for the observable and training family in question.

## Core Insights

### Fit the trajectory after burn-in

An endpoint power law estimates final validation loss from compute. The collapse transformation supplies the missing time dependence. Let $T$ be the planned step count, $t_0$ a fitted burn-in offset, and $x$ the fraction of the run completed after that offset. The authors measure loss at $t=t_0+x(T-t_0)$, subtract a fitted common level $L_0$, and divide by the run’s final loss minus $L_0$. They select the offsets to minimize the spread between normalized curves and use the mean curve as $\Phi(x)$. The shared endpoint gives $\Phi(1)=1$.

For a new run with planned compute $C$, they replace its unknown final loss with $L_*+\alpha C^\beta$, where $L_*$ is the asymptote of the endpoint law. Reversing the normalization gives

$$
\widehat L(t;C)=L_0+\Phi(x)\bigl(L_*+\alpha C^\beta-L_0\bigr).
$$

At a fixed $x$, the loss remains a power law in planned compute. Its floor and amplitude vary with progress and the exponent stays fixed. The authors use intermediate checkpoints to constrain that single exponent jointly with the endpoint-law coefficients. The fitted collapse level $L_0$ and endpoint asymptote $L_*$ have different roles and are estimated separately.

Qiu et al. and Bergsma et al. studied relative curve alignment with no fitted step offset. Here, a held-out forecast isolates the effect of the normalization. For the 7B Qwen3 mixture-of-experts run, the average relative validation-loss error is 0.16% with both offsets fitted, 0.71% when only the loss offset is fitted, and 1.06% when the step offset is zero and the loss offset is tied to the endpoint asymptote. The fit uses five smaller runs from 1.18B to 4.16B. The plot compares the resulting forecast directly with the unseen validation checkpoints. [Section 3.2 and Figure 4](https://arxiv.org/html/2611.35517v1#S3.SS2)

![Right panel of source Figure 4. The predicted 7B loss nearly overlaps the held-out validation curve, with training-loss samples scattered around both lines.](/assets/images/universal-scaling-law-source-figure-4.webp)
*Fig 1: The dashed forecast follows the held-out 7B validation loss across the plotted training steps. The noisy points are training loss. Cropped to the right panel. | source: [Universal scaling law, Figure 4](https://arxiv.org/html/2611.35517v1#S3.F4)*

### Keep the ladder comparable

The main text experiments use Qwen3 mixture-of-experts models on FineWeb-Edu, with 16 experts, top-two routing, roughly one million tokens per update, Muon with normalized stochastic gradient descent, and cross-entropy as the validation observable. The recipe holds the intended tokens-per-parameter ratio and learning-rate schedule shape fixed across runs. In this setup the peak learning rate and decoupled weight decay each scale with the inverse square root of the planned step count, keeping the product of peak learning rate, weight decay, and step count constant. The theory gives a convergence result under convex stochastic optimization assumptions. The analogous collapse in deep networks is measured experimentally. The paper’s closed-form curve also depends explicitly on the schedule shape. [Sections 2 and 4, Appendices A and D](https://arxiv.org/html/2611.35517v1#S2)

For a sparse model, tokens per parameter can count the active body, the full body, or all weights. Holding expert count and routing fixed keeps the active and full body ratios proportional in the authors’ mixture-of-experts ladder. Trials cover dense LLaMA-style models, mixture-of-experts models with and without embedding weight tying, and different aspect ratios. The appendix gives examples of scales where the curves align, including roughly 2B parameters at 20 tokens per parameter and 1B at 100. [Section 4 and Appendix A](https://arxiv.org/html/2611.35517v1#S4)

### Fit each observable on a scale that can collapse

The paper fits log perplexity on LAMBADA and an accuracy logit with a fitted floor on HellaSwag. Weight-norm curves subtract each run’s own initialization norm and divide by its final change in norm. Whole-model and hidden-layer norms show close agreement in the tested ladder. The mixture-of-experts router is an outlier, and query or key normalization weights can have a different curve shape from the whole model. [Section 5 and Appendix E](https://arxiv.org/html/2611.35517v1#S5)

The native multimodal study uses dense and modality-split Transfusion models with 1.5B to 8B active parameters, reaching 14B total parameters for the largest split model. They train on DCLM text and Shutterstock text-image pairs at 100 tokens per active parameter. A shared sequence carries text tokens and visual latents from a frozen SigLIP encoder. The training objective adds text cross-entropy to three times the image flow-matching loss. Each component, the total loss, and metrics including text accuracy and image generation scores show collapse in the reported runs. The appendix identifies exceptions such as ARC-Easy for the 1.5B split model. [Section 6 and Appendix F](https://arxiv.org/html/2611.35517v1#S6)

### Separate holdout forecasts from retrospective fits

The [Hitchhiker’s Guide to Scaling Law Estimation](/paper%20shorts/2024/10/15/a-hitchhikers-guide-to-scaling-law-estimation.html) found that intermediate checkpoints can improve endpoint estimates. Here the checkpoints also estimate the shape of a curve that can be projected onto a larger run. In the Microsoft MAI-Base-2 case, the authors use the published endpoint law and calibrate the trajectory on five smaller rungs plus the first three available target checkpoints. Across roughly 130-fold compute extrapolation, later held-out checkpoints deviate by 0.34% on average and at most 0.68%. The DataDecide analysis covers 2,750 trajectories across 25 datasets, 10 sizes, and 11 validation sets. Its Dolma 1.7 example uses checkpoints beyond halfway to fit the power law and reports fit errors, a different test from holding out a target model. [Section 7](https://arxiv.org/html/2611.35517v1#S7)

## High-Level Takeaways

- The same power-law exponent governs every fixed fraction of post-burn-in training when a shared normalized curve holds across the ladder.
- Fit the burn-in and loss offsets on small runs, then measure whether they improve the forecast for an unseen rung at the checkpoints where a training decision is due.
- Changing the schedule, routing regime, or observable gives a new transfer test. A persistent error during decay or on a specific benchmark can matter even when the endpoint fit looks good.
- The large Microsoft result is a forecast conditioned on early target measurements. Hold out every target checkpoint when evaluating a forecast meant to guide the decision to launch.
