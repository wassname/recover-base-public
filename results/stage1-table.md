| method | KL 0.25M↑ | KL 0.51M↑ | KL 1M↑ | KL 2M↑ | KL 4M↑ | hidden 4M↑ | perplexity 4M↓ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| full fine-tuning | 42.8% | 53.0% | **54.7%** | **53.5%** | **52.5%** | 17.3% | 16.16 |
| + L2, OLMo coefficient 0.1 (0.05% shrink) | 42.9% | 53.0% | 54.6% | 53.5% | 52.4% | 17.4% | 16.14 |
| + L2, 4% shrink | 44.0% | **53.5%** | 54.6% | 53.5% | 52.0% | 17.5% | 16.39 |
| + L2, 10% shrink | **48.8%** | 53.4% | 54.6% | 53.2% | 50.2% | 16.7% | 17.16 |
| + spike penalty, log σ₁²/‖W‖² | 42.9% | 52.7% | 54.2% | 52.8% | 51.5% | 16.7% | 16.52 |
| *Instruct at T=1.2, no training* | *14.7%* | | | | | | |
| *released base vs stage 1* | *63.0%* | | | | | *33.0%* | |

KL columns: share of Instruct's KL to stage 1 removed, at each training checkpoint (targets). WikiText test windows, T=1.
