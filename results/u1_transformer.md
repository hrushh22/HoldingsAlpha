# U1: cross-sectional transformer with pretraining

Walk-forward rank information coefficient over 16 test quarters on the holdings frame. Each cell
is the mean over test quarters with a Newey-West t statistic. The model sees price features for all
stocks and the holdings features through a branch that starts at zero. Pretraining uses monthly price
features of 4,090 tickers. Fine-tuning and testing use the holdings quarters with a two quarter embargo.
Models were trained on a free Kaggle GPU.

## Mean rank IC by size and variant

| size | pre_attn | pre_mlp | scratch_attn | scratch_mlp |
| --- | --- | --- | --- | --- |
| 32 | +0.0183 (t 1.03) | +0.0127 (t 0.72) | +0.0133 (t 0.85) | +0.0124 (t 0.99) |
| 64 | +0.0310 (t 1.88) | +0.0111 (t 0.69) | +0.0074 (t 0.49) | +0.0132 (t 0.92) |
| 128 | -0.0078 (t -0.33) | +0.0190 (t 1.48) | -0.0011 (t -0.07) | +0.0099 (t 0.64) |
| 256 | +0.0261 (t 1.13) | +0.0214 (t 1.77) | +0.0151 (t 1.19) | +0.0114 (t 0.73) |

## Paired differences

Mean IC difference with Newey-West t over the same test quarters.

| claim | size | comparison | mean | t |
| --- | --- | --- | --- | --- |
| U1-a | 32 | pre_attn minus scratch_attn | +0.0050 | 0.54 |
| U1-a | 32 | pre_mlp minus scratch_mlp | +0.0003 | 0.04 |
| U1-b | 32 | pre_attn minus pre_mlp | +0.0056 | 0.94 |
| U1-b | 32 | scratch_attn minus scratch_mlp | +0.0009 | 0.14 |
| U1-a | 64 | pre_attn minus scratch_attn | +0.0236 | 1.87 |
| U1-a | 64 | pre_mlp minus scratch_mlp | -0.0021 | -0.37 |
| U1-b | 64 | pre_attn minus pre_mlp | +0.0199 | 1.11 |
| U1-b | 64 | scratch_attn minus scratch_mlp | -0.0058 | -0.85 |
| U1-a | 128 | pre_attn minus scratch_attn | -0.0067 | -0.50 |
| U1-a | 128 | pre_mlp minus scratch_mlp | +0.0090 | 0.94 |
| U1-b | 128 | pre_attn minus pre_mlp | -0.0268 | -1.39 |
| U1-b | 128 | scratch_attn minus scratch_mlp | -0.0110 | -1.82 |
| U1-a | 256 | pre_attn minus scratch_attn | +0.0110 | 0.58 |
| U1-a | 256 | pre_mlp minus scratch_mlp | +0.0100 | 1.37 |
| U1-b | 256 | pre_attn minus pre_mlp | +0.0047 | 0.24 |
| U1-b | 256 | scratch_attn minus scratch_mlp | +0.0037 | 0.38 |

## Size trend (U1-c)

Mean IC of the pretrained attention model by size: 32: +0.0183, 64: +0.0310, 128: -0.0078, 256: +0.0261. Performance is not monotone in size.

## Pretraining

| model | parameters | validation IC | minutes |
| --- | --- | --- | --- |
| 32_attn | 25,985 | +0.1746 | 1.2 |
| 32_mlp | 19,649 | +0.1318 | 1.4 |
| 64_attn | 101,121 | +0.0960 | 2.5 |
| 64_mlp | 76,161 | +0.1322 | 2.7 |
| 128_attn | 795,393 | +0.1296 | 7.3 |
| 128_mlp | 597,249 | +0.1348 | 8.0 |
| 256_attn | 3,163,649 | +0.1185 | 15.0 |
| 256_mlp | 2,374,145 | +0.1164 | 17.1 |

## Reading

- A claim is supported only if the paired difference is positive with a t statistic above 2 and the pattern
  holds at more than one size. Each cell above is one of many tries so a t near 2 is weak evidence.
- Fine-tuning data is about 26 quarters of one universe. Small models and noisy labels make null results
  likely and they would not show that pretraining or attention are useless in general.
- The stock universe is survivor tilted. See coverage.md.

## Outcome

- U1-a is not supported. Pretraining helps in 5 of 8 paired comparisons but no difference has a t statistic above 2.
- U1-b is not supported. Attention beats the plain model in 5 of 8 comparisons and loses clearly at size 128.
- U1-c is not supported. Performance is not monotone in size.
- No cell has a mean IC with t above 2 and the largest is 0.031. The validation IC during pretraining is about 0.12 to 0.17 on price features alone so the price signal is learnable and the holdings signal adds little.
