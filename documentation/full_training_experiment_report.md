# Step 8.5: Full Training Experiment Report (EXP-01 to EXP-08)

- **Total Experiments Completed:** 8 / 8
- **Total Training Duration:** 702.61 minutes (42156.8s)

## Experiment Comparison (HAM10000 Validation Set)
| ID | Model | Strategy | Status | Epochs | Best Epoch | Val Macro F1 | Val Bal Acc | Val Acc | Val Prec | Val Rec | Duration (s) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXP-01 | efficientnet_b0 | baseline | completed | 16 | 9 | 0.6843 | 0.7042 | 0.8048 | 0.7207 | 0.7042 | 3154.4 |
| EXP-02 | efficientnet_b0 | class_weighted_loss | completed | 27 | 20 | 0.6821 | 0.7560 | 0.7853 | 0.6449 | 0.7560 | 4389.0 |
| EXP-03 | efficientnet_b0 | weighted_random_sampling | completed | 27 | 20 | 0.6996 | 0.7274 | 0.8074 | 0.6933 | 0.7274 | 4671.6 |
| EXP-04 | efficientnet_b0 | focal_loss | completed | 30 | 23 | 0.6704 | 0.7190 | 0.7873 | 0.6436 | 0.7190 | 4405.4 |
| EXP-05 | resnet50 | baseline | completed | 22 | 15 | 0.6912 | 0.6926 | 0.8009 | 0.7067 | 0.6926 | 5498.5 |
| EXP-06 | resnet50 | class_weighted_loss | completed | 30 | 24 | 0.6851 | 0.7286 | 0.8061 | 0.6807 | 0.7286 | 7814.2 |
| EXP-07 | resnet50 | weighted_random_sampling | completed | 26 | 19 | 0.6839 | 0.6897 | 0.8067 | 0.7077 | 0.6897 | 6804.0 |
| EXP-08 | resnet50 | focal_loss | completed | 21 | 14 | 0.6442 | 0.7047 | 0.7711 | 0.6184 | 0.7047 | 5419.7 |
